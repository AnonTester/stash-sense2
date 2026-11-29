"""
Funscript generation engine -- ported from the "Funscript Haven" Stash
plugin's own funscript_haven.py (optical-flow motion analysis -> funscript
actions), adapted to run inside this sidecar instead of as a Stash plugin
task.

Why this moved here rather than staying a Stash plugin: Funscript Haven's
own pinned dependencies (numpy, opencv-python, decord) cannot install at
all inside Stash's own official container (Alpine/musl -- decord in
particular has zero musllinux-compatible distributions, not just an
unlucky pin). This sidecar's own containers are glibc-based and already
carry numpy/opencv-python-headless/ffmpeg for the face pipeline, so the
same algorithm runs here instead, called per-scene from a small new
endpoint (funscript_router.py) rather than Stash's own tag-based batch
plugin-task workflow (no longer needed -- a caller always knows the exact
scene and options up front).

Dropped from the original: PythonDepManager (no dependency management
needed -- these are ordinary requirements.docker.txt pins), the decord
frame-reading path (decord is gone entirely; the plugin's own OpenCV
fallback path is now the only frame source), every Stash-tag-workflow
function (tag scenes, run a batch, remove the tag -- replaced by this
module's caller resolving one scene and calling generate_funscript()
directly), and all direct disk I/O: Funscript Haven read the video from
and wrote the funscript to the same local filesystem Stash itself saw,
since it ran as a Stash plugin task. This sidecar may run on a completely
different host than Stash (its own README documents this as a supported
deployment shape), so it can't assume that -- it reads frames over HTTP
instead, from Stash's own authenticated scene stream URL (the same
mechanism this codebase's own frame_extractor.py already uses for the face
pipeline), and generate_funscript() returns the computed funscript content
rather than writing it anywhere. Writing it to disk, next to the source
video, needs Stash's own filesystem view, which only the "Funscript Scene
Trigger" Stash plugin's own backend script (running inside Stash's own
plugin-exec context) is guaranteed to have -- see that script
(funscript_scene_trigger_backend.py) and generate_funscript()'s own
docstring.

Kept as-is: the optical-flow core, the OpenSimplex noise + multi-axis
generation, and the Intel Arc GPU hardware-accel detection -- this
sidecar's build matrix isn't NVIDIA/CPU-only (ROCm and ARM64 images are
also published), so hardware-accel decisions stay dynamic rather than
assuming one vendor. Added: a generic (non-Intel) VAAPI path for AMD/ROCm
hosts, and a dispatcher that honors the same FFMPEG_HWACCEL env var
identification_router.py already uses as its own hardware-accel ceiling
(set per deployment variant in every docker-compose*.yml: "none" for
CPU/CUDA/ARM64, "vaapi" for ROCm) -- so this never needs its own separate
per-variant configuration.

Process-isolation note (see funscript_router.py): the hardware-accel
functions below mutate os.environ *process-wide*. That's safe here only
because this module is always invoked as its own child process (the `if
__name__ == "__main__"` entrypoint at the bottom), never imported into and
run inside the main FastAPI server process -- doing that would race this
module's env mutations against identification_router.py's own concurrent
FFMPEG_HWACCEL reads for face-identification requests landing at the same
time.
"""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
import threading
from multiprocessing import Pool
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

# Capping OpenCV's own internal thread pool (parallel_for, auto-sized to
# every host core by default) to 1 is only needed inside each Pool WORKER
# process below -- that's where it stacks on top of the Pool's own
# process-level parallelism (confirmed live: the main process alone showed
# 21 OS threads with Pool size 8 on a 32-core host). The single main
# process never has that problem (there's only one of it), and capping it
# here too was an overcorrection: it also throttled fetch_frames()'s own
# decode work in the main process, which this function's existing
# prefetch-thread pipelining depends on keeping pace with the Pool's own
# compute phase -- throttling it below what the Pool phase needs widened
# the gap between "main process fetching" and "Pool computing" into a
# visible alternating burst pattern instead of the two overlapping.
# _pool_worker_init (passed as Pool's own initializer below) is the one
# that actually matters; the main process keeps OpenCV's own default.


def _pool_worker_init() -> None:
    """Runs once in each Pool worker process at startup (never in the main
    process) -- see the comment above on why only workers need this."""
    cv2.setNumThreads(1)

import funscript_defaults as defaults

# ----------------- Optical Flow Functions -----------------


def max_divergence(flow):
    """
    Computes the divergence of the optical flow over the whole image and
    returns the pixel (x, y) with the highest absolute divergence along
    with its value.
    """
    div = np.gradient(flow[..., 0], axis=0) + np.gradient(flow[..., 1], axis=1)
    y, x = np.unravel_index(np.argmax(np.abs(div)), div.shape)
    return x, y, div[y, x]


def radial_motion_weighted(flow, center, is_cut, pov_mode=False, balance_global=True):
    """
    Computes signed radial motion: positive for outward motion, negative
    for inward motion. Closer pixels have higher weight.
    """
    if is_cut:
        return 0.0
    h, w, _ = flow.shape
    y, x = np.indices((h, w))
    dx = x - center[0]
    dy = y - center[1]

    dot = flow[..., 0] * dx + flow[..., 1] * dy

    if pov_mode or not balance_global:
        return np.mean(dot)

    weighted_dot = np.where(x > center[0], dot * (w - x) / w, dot * x / w)
    weighted_dot = np.where(y > center[1], weighted_dot * (h - y) / h, weighted_dot * y / h)

    return np.mean(weighted_dot)


def precompute_flow_info(p0, p1, params):
    """Compute optical flow and extract relevant information for funscript generation."""
    cut_threshold = params.get("cut_threshold", 7)

    flow = cv2.calcOpticalFlowFarneback(p0, p1, None, 0.5, 3, 15, 3, 5, 1.2, 0)

    if params.get("pov_mode"):
        max_val = (p0.shape[1] // 2, p0.shape[0] - 1, 0)
    else:
        max_val = max_divergence(flow)

    pos_center = max_val[0:2]
    val_pos = max_val[2]

    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    mean_mag = np.mean(mag)
    is_cut = mean_mag > cut_threshold

    return {
        "flow": flow,
        "pos_center": pos_center,
        "neg_center": pos_center,
        "val_pos": val_pos,
        "val_neg": val_pos,
        "cut": is_cut,
        "cut_center": pos_center[0],
        "mean_mag": mean_mag,
    }


def precompute_wrapper(p, params):
    return precompute_flow_info(p[0], p[1], params)


# ----------------- Hardware Acceleration -----------------
#
# Three decode paths, in priority order once FFMPEG_HWACCEL allows hardware
# decode at all: Intel Arc (kept verbatim from upstream), generic VAAPI
# (new -- covers AMD/ROCm hosts), software (always-safe fallback).


def find_intel_arc_render_device() -> Optional[str]:
    """
    Find the render device path (/dev/dri/renderD*) for the Intel Arc GPU.
    Returns the device path or None if not found.
    """
    try:
        render_devices = []
        for item in os.listdir("/dev/dri/"):
            if item.startswith("renderD"):
                render_devices.append(f"/dev/dri/{item}")

        for render_dev in sorted(render_devices):
            try:
                result = subprocess.run(
                    ["vainfo", "--display", "drm", "--device", render_dev],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if result.returncode == 0 and "Intel" in result.stdout:
                    if "AV1" in result.stdout or "av1" in result.stdout.lower():
                        return render_dev
            except (FileNotFoundError, subprocess.TimeoutExpired, subprocess.SubprocessError):
                continue

        # Fallback: if we found Intel but no AV1, still return the first Intel device
        for render_dev in sorted(render_devices):
            try:
                result = subprocess.run(
                    ["vainfo", "--display", "drm", "--device", render_dev],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if result.returncode == 0 and "Intel" in result.stdout:
                    return render_dev
            except (FileNotFoundError, subprocess.TimeoutExpired, subprocess.SubprocessError):
                continue

        return None
    except Exception:
        return None


def find_vaapi_render_device() -> Optional[str]:
    """
    Find any working VAAPI render device, vendor-agnostic -- used for the
    generic (non-Intel-Arc) VAAPI path, e.g. an AMD iGPU/dGPU under the
    ROCm build.
    """
    try:
        render_devices = sorted(
            f"/dev/dri/{item}" for item in os.listdir("/dev/dri/") if item.startswith("renderD")
        )
        for render_dev in render_devices:
            try:
                result = subprocess.run(
                    ["vainfo", "--display", "drm", "--device", render_dev],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if result.returncode == 0:
                    return render_dev
            except (FileNotFoundError, subprocess.TimeoutExpired, subprocess.SubprocessError):
                continue
    except Exception:
        pass
    return None


def detect_intel_arc_gpu() -> Tuple[bool, Optional[str], Optional[str]]:
    """
    Detect if an Intel Arc GPU is available.
    Returns (is_available, device_name_or_error, render_device_path).
    """
    render_device: Optional[str] = None
    try:
        drm_path = "/sys/class/drm"
        if os.path.exists(drm_path):
            for item in os.listdir(drm_path):
                if item.startswith("card") and os.path.isdir(os.path.join(drm_path, item)):
                    device_path = os.path.join(drm_path, item, "device", "vendor")
                    if os.path.exists(device_path):
                        with open(device_path, "r") as f:
                            vendor_id = f.read().strip()
                            if vendor_id == "0x8086" or vendor_id == "8086":
                                uevent_path = os.path.join(drm_path, item, "device", "uevent")
                                if os.path.exists(uevent_path):
                                    with open(uevent_path, "r") as uf:
                                        uevent_data = uf.read()
                                        device_id_line = [
                                            line for line in uevent_data.split("\n") if "PCI_ID" in line
                                        ]
                                        if device_id_line:
                                            device_id = (
                                                device_id_line[0].split("=")[-1]
                                                if "=" in device_id_line[0]
                                                else ""
                                            )
                                            arc_detected = False
                                            if ":" in device_id:
                                                parts = device_id.split(":")
                                                for i, part in enumerate(parts):
                                                    if part.upper() == "8086" and i + 1 < len(parts):
                                                        device_part = parts[i + 1].upper()
                                                        if any(
                                                            arc_id in device_part
                                                            for arc_id in ["569", "56A", "56B"]
                                                        ):
                                                            arc_detected = True
                                                            break
                                            if not arc_detected:
                                                arc_detected = any(
                                                    arc_id in device_id.upper()
                                                    for arc_id in ["569", "56A", "56B"]
                                                )
                                            if arc_detected:
                                                render_device = find_intel_arc_render_device()
                                                return True, f"Intel Arc GPU (device: {device_id})", render_device

        try:
            result = subprocess.run(["lspci"], capture_output=True, text=True, timeout=5)
            if result.returncode == 0:
                for line in result.stdout.split("\n"):
                    if "VGA" in line or "Display" in line:
                        if "Intel" in line and (
                            "Arc" in line
                            or (
                                len(line.split("Intel")) > 1
                                and "A" in line.split("Intel")[-1].split()[0]
                            )
                        ):
                            render_device = find_intel_arc_render_device()
                            return True, f"Intel Arc GPU detected via lspci: {line.strip()}", render_device
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

        render_device = find_intel_arc_render_device()
        if render_device:
            try:
                result = subprocess.run(
                    ["vainfo", "--display", "drm", "--device", render_device],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if result.returncode == 0 and "Intel" in result.stdout:
                    if "AV1" in result.stdout or "av1" in result.stdout.lower():
                        return True, "Intel Arc GPU (VAAPI with AV1 support)", render_device
            except (FileNotFoundError, subprocess.TimeoutExpired):
                pass

        return False, "No Intel Arc GPU detected", None
    except Exception as e:
        return False, f"Error detecting GPU: {e}", None


def enable_intel_arc_hardware_acceleration(render_device: Optional[str] = None) -> None:
    """
    Enable Intel Arc GPU hardware acceleration via VAAPI. Sets process-wide
    environment variables that OpenCV's FFmpeg backend reads. See the
    module docstring's "Process-isolation note" -- this is only safe
    because this module always runs as its own child process.
    """
    os.environ.pop("FFMPEG_HWACCEL", None)
    os.environ.pop("AVCODEC_FORCE_SOFTWARE", None)

    # LIBVA_DRIVER_NAME=iHD forces libva to use the Intel HD Graphics
    # driver, which supports Intel Arc GPUs and AV1 hardware acceleration.
    os.environ["LIBVA_DRIVER_NAME"] = "iHD"
    os.environ.pop("LIBVA_DRIVERS_PATH", None)

    os.environ["FFMPEG_HWACCEL"] = "vaapi"

    if render_device:
        os.environ["LIBVA_DRIVER_DEVICE"] = render_device
        os.environ["VAAPI_DEVICE"] = render_device
    else:
        detected_device = find_intel_arc_render_device()
        if detected_device:
            os.environ["LIBVA_DRIVER_DEVICE"] = detected_device
            os.environ["VAAPI_DEVICE"] = detected_device

    os.environ["FFREPORT"] = "file=/dev/null:level=0"


def enable_vaapi_hardware_acceleration(render_device: Optional[str] = None) -> None:
    """
    Enable generic VAAPI hardware-accelerated decoding -- e.g. an AMD
    iGPU/dGPU under the ROCm build, where detect_intel_arc_gpu() correctly
    finds nothing. Same mechanism as enable_intel_arc_hardware_acceleration
    above, minus the forced LIBVA_DRIVER_NAME=iHD: Mesa's VAAPI driver
    (radeonsi/amdgpu) auto-selects correctly when that's left unset, the
    same way this sidecar's own Dockerfiles already document for the face
    pipeline's own VAAPI decode path.
    """
    os.environ.pop("FFMPEG_HWACCEL", None)
    os.environ.pop("AVCODEC_FORCE_SOFTWARE", None)
    os.environ.pop("LIBVA_DRIVER_NAME", None)
    os.environ.pop("LIBVA_DRIVERS_PATH", None)

    os.environ["FFMPEG_HWACCEL"] = "vaapi"

    if render_device:
        os.environ["LIBVA_DRIVER_DEVICE"] = render_device
        os.environ["VAAPI_DEVICE"] = render_device
    else:
        detected_device = find_vaapi_render_device()
        if detected_device:
            os.environ["LIBVA_DRIVER_DEVICE"] = detected_device
            os.environ["VAAPI_DEVICE"] = detected_device

    os.environ["FFREPORT"] = "file=/dev/null:level=0"


def enable_software_decoding() -> None:
    """
    Force software-only decoding by setting environment variables that
    take effect for this process, its FFmpeg child processes, and OpenCV's
    FFmpeg backend. Aggressively disables VAAPI/Intel Arc.
    """
    os.environ["FFMPEG_HWACCEL"] = "none"

    os.environ["LIBVA_DRIVERS_PATH"] = "/dev/null"  # invalid path disables VAAPI
    os.environ["LIBVA_DRIVER_NAME"] = ""
    os.environ.pop("LIBVA_DRIVER_DEVICE", None)
    os.environ.pop("VAAPI_DEVICE", None)

    os.environ["AVCODEC_FORCE_SOFTWARE"] = "1"

    os.environ["FFREPORT"] = "file=/dev/null:level=0"
    os.environ["FFMPEG_LOGLEVEL"] = "error"
    os.environ["FFMPEG_HWACCEL_DEVICE"] = ""
    os.environ["FFMPEG_HWACCEL_OUTPUT_FORMAT"] = ""


def disable_software_decoding() -> None:
    """Undo enable_software_decoding()'s environment overrides."""
    os.environ.pop("FFMPEG_HWACCEL", None)
    os.environ.pop("LIBVA_DRIVERS_PATH", None)
    os.environ.pop("LIBVA_DRIVER_NAME", None)
    os.environ.pop("AVCODEC_FORCE_SOFTWARE", None)
    os.environ.pop("FFREPORT", None)


def configure_hardware_acceleration(log_func: Callable[[str], None]) -> None:
    """
    Pick software / Intel Arc VAAPI / generic VAAPI decoding for this
    process. Honors the same FFMPEG_HWACCEL env var
    identification_router.py already uses as its own hardware-accel
    ceiling (set per deployment variant in every docker-compose*.yml:
    "none" for CPU/CUDA/ARM64, "vaapi" for ROCm) -- so a deployment that
    has already decided hardware decode isn't wanted here (or isn't safe
    on this host, e.g. ARM64 with no VAAPI device at all) short-circuits
    straight to software without any device probing.
    """
    ceiling = os.environ.get("FFMPEG_HWACCEL", "none").lower().strip()
    if ceiling in ("none", "", "cpu"):
        log_func("FFMPEG_HWACCEL=none -- using software decoding.")
        enable_software_decoding()
        return

    intel_detected, arc_info, render_device = detect_intel_arc_gpu()
    if intel_detected:
        log_func(f"Intel Arc GPU detected: {arc_info}")
        if render_device:
            log_func(f"Using render device: {render_device}")
        enable_intel_arc_hardware_acceleration(render_device)
        return

    vaapi_device = find_vaapi_render_device()
    if vaapi_device:
        log_func(f"Using generic VAAPI hardware decoding (device: {vaapi_device})")
        enable_vaapi_hardware_acceleration(vaapi_device)
        return

    log_func("FFMPEG_HWACCEL allows hardware decode but no working VAAPI device was found -- using software decoding.")
    enable_software_decoding()


def is_av1_hardware_error(error_msg: str) -> bool:
    """Check if error is related to AV1 hardware acceleration failure."""
    error_lower = error_msg.lower()
    return "av1" in error_lower and (
        "failed to get pixel format" in error_lower
        or "doesn't suppport hardware accelerated" in error_lower
        or "hardware accelerated" in error_lower
    )


def probe_video_streams(video_path: str) -> Tuple[bool, Optional[int], Optional[str]]:
    """Probe video file to find the correct video stream index via ffprobe."""
    try:
        cmd = [
            "ffprobe",
            "-v", "error",
            "-select_streams", "v",
            "-show_entries", "stream=index,codec_type",
            "-of", "json",
            video_path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)

        if result.returncode != 0:
            return False, None, f"ffprobe failed: {result.stderr}"

        data = json.loads(result.stdout)
        streams = data.get("streams", [])

        for stream in streams:
            if stream.get("codec_type") == "video":
                stream_index = stream.get("index")
                if stream_index is not None:
                    return True, int(stream_index), None

        return False, None, "No video stream found in file"
    except subprocess.TimeoutExpired:
        return False, None, "ffprobe timed out"
    except json.JSONDecodeError as e:
        return False, None, f"Failed to parse ffprobe output: {e}"
    except Exception as e:
        return False, None, f"Error probing video: {e}"


def is_remote_source(video_path: str) -> bool:
    return video_path.startswith("http://") or video_path.startswith("https://")


def validate_video_file(video_path: str) -> Tuple[bool, Optional[str]]:
    """
    Validate that a video source can be opened with OpenCV. video_path is
    normally an authenticated Stash stream URL (this sidecar may run on a
    different host than Stash, so it reads frames over HTTP rather than
    assuming a shared filesystem -- see generate_funscript()'s own
    docstring) -- a local path is also accepted (e.g. for local testing).
    """
    if not is_remote_source(video_path):
        if not os.path.exists(video_path):
            return False, f"Video file does not exist: {video_path}"
        if not os.path.isfile(video_path):
            return False, f"Path is not a file: {video_path}"

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        return False, f"OpenCV cannot open video source: {video_path}"

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    if frame_count <= 0:
        return False, f"Video source has no frames: {video_path}"
    if fps <= 0:
        return False, f"Video source has invalid FPS: {video_path}"

    return True, None


def fetch_frames(video_path: str, chunk: List[int], params: Dict[str, Any]) -> List[np.ndarray]:
    """
    Fetch and preprocess frames from video via OpenCV (the only frame
    source now -- this was Funscript Haven's own decord fallback path;
    there is no decord here at all). Software/hardware decoding is
    selected process-wide beforehand via configure_hardware_acceleration().

    FFmpeg has built-in automatic fallback to software decoding: it tries
    hardware acceleration first (if configured), and falls back to
    software automatically on failure, continuing successfully. The AV1
    hardware warnings this can produce are suppressed below as harmless.
    """
    frames_gray = []
    target_width = 512 if params.get("vr_mode") else 256
    target_height = 512 if params.get("vr_mode") else 256

    import io

    old_stderr = sys.stderr
    suppressed_stderr = io.StringIO()

    try:
        sys.stderr = suppressed_stderr

        cap = cv2.VideoCapture(video_path, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                sys.stderr = old_stderr
                suppressed_stderr.close()
                return frames_gray

        try:
            sorted_chunk = sorted(chunk)
            current_pos = -1

            # Below this gap, sequential reads are cheaper than a fresh
            # seek -- especially true for this function's normal source,
            # an HTTP-streamed video (see the docstring above): a seek
            # means finding a keyframe and decoding forward anyway, so for
            # a small gap plain sequential reads skip that overhead
            # entirely. A gap-of-exactly-1 check (right only for a dense,
            # every-frame chunk) silently fell back to seeking on EVERY
            # single frame once the caller's downsampling introduced a
            # step > 1 -- the overwhelmingly common case (any source
            # faster than the ~30fps target). Confirmed live: turned a
            # few-minutes-per-chunk job into many-minutes-per-chunk the
            # moment frame reads started going over HTTP instead of a
            # local file.
            SEEK_THRESHOLD = 30

            for frame_idx in sorted_chunk:
                gap = frame_idx - current_pos
                if current_pos == -1 or gap <= 0 or gap > SEEK_THRESHOLD:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                else:
                    for _ in range(gap - 1):
                        cap.read()  # discard frames between current_pos and frame_idx

                ret, frame = cap.read()
                current_pos = frame_idx

                if not ret or frame is None:
                    # Rare error path: re-seek to the start and read
                    # forward to the target frame.
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    for i in range(frame_idx + 1):
                        ret, frame = cap.read()
                        if not ret or frame is None:
                            break
                    if not ret or frame is None:
                        continue

                frame_resized = cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_LINEAR)

                if params.get("vr_mode"):
                    h, w = frame_resized.shape[:2]
                    gray = cv2.cvtColor(frame_resized[h // 2:, :w // 2], cv2.COLOR_BGR2GRAY)
                else:
                    gray = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2GRAY)

                frames_gray.append(gray)
        finally:
            cap.release()
    finally:
        sys.stderr = old_stderr
        suppressed_stderr.close()

    return frames_gray


# ----------------- OpenSimplex Noise Generator -----------------


class OpenSimplex:
    """OpenSimplex noise generator for smooth, natural random motion."""

    PSIZE = 2048
    PMASK = PSIZE - 1

    def __init__(self, seed=None):
        if seed is None:
            seed = random.randint(0, 2**63 - 1)

        self._perm = [0] * self.PSIZE
        self._grad = [(0.0, 0.0)] * self.PSIZE

        grad_base = [
            (0.130526192220052, 0.991444861373810),
            (0.382683432365090, 0.923879532511287),
            (0.608761429008721, 0.793353340291235),
            (0.793353340291235, 0.608761429008721),
            (0.923879532511287, 0.382683432365090),
            (0.991444861373810, 0.130526192220051),
            (0.991444861373810, -0.130526192220051),
            (0.923879532511287, -0.382683432365090),
            (0.793353340291235, -0.608761429008720),
            (0.608761429008721, -0.793353340291235),
            (0.382683432365090, -0.923879532511287),
            (0.130526192220052, -0.991444861373810),
            (-0.130526192220052, -0.991444861373810),
            (-0.382683432365090, -0.923879532511287),
            (-0.608761429008721, -0.793353340291235),
            (-0.793353340291235, -0.608761429008721),
            (-0.923879532511287, -0.382683432365090),
            (-0.991444861373810, -0.130526192220052),
            (-0.991444861373810, 0.130526192220051),
            (-0.923879532511287, 0.382683432365090),
            (-0.793353340291235, 0.608761429008721),
            (-0.608761429008721, 0.793353340291235),
            (-0.382683432365090, 0.923879532511287),
            (-0.130526192220052, 0.991444861373810),
        ]

        n = 0.05481866495625118
        self._grad_lookup = [(dx / n, dy / n) for dx, dy in grad_base]

        source = list(range(self.PSIZE))
        for i in range(self.PSIZE - 1, -1, -1):
            seed = (seed * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
            r = int((seed + 31) % (i + 1))
            if r < 0:
                r += i + 1
            self._perm[i] = source[r]
            self._grad[i] = self._grad_lookup[self._perm[i] % len(self._grad_lookup)]
            source[r] = source[i]

    def calculate_2d(self, x, y):
        s = 0.366025403784439 * (x + y)
        return self._calculate_2d_impl(x + s, y + s)

    def calculate_2d_octaves(self, x, y, octaves=1, persistence=1.0, lacunarity=1.0):
        frequency = 1.0
        amplitude = 1.0
        total_value = 0.0
        total_amplitude = 0.0

        for _ in range(octaves):
            total_value += self.calculate_2d(x * frequency, y * frequency) * amplitude
            total_amplitude += amplitude
            amplitude *= persistence
            frequency *= lacunarity

        return total_value / total_amplitude if total_amplitude > 0 else 0

    def _calculate_2d_impl(self, xs, ys):
        xsb = int(math.floor(xs))
        ysb = int(math.floor(ys))
        xsi = xs - xsb
        ysi = ys - ysb

        a = int(xsi + ysi)

        ssi = (xsi + ysi) * -0.211324865405187
        xi = xsi + ssi
        yi = ysi + ssi

        value = 0.0

        value += self._contribute(xsb, ysb, xi, yi)
        value += self._contribute(xsb + 1, ysb + 1, xi - 1 + 2 * 0.211324865405187, yi - 1 + 2 * 0.211324865405187)

        if a == 0:
            value += self._contribute(xsb + 1, ysb, xi - 1 + 0.211324865405187, yi + 0.211324865405187)
            value += self._contribute(xsb, ysb + 1, xi + 0.211324865405187, yi - 1 + 0.211324865405187)
        else:
            value += self._contribute(xsb + 2, ysb + 1, xi - 2 + 3 * 0.211324865405187, yi - 1 + 3 * 0.211324865405187)
            value += self._contribute(xsb + 1, ysb + 2, xi - 1 + 3 * 0.211324865405187, yi - 2 + 3 * 0.211324865405187)

        return value

    def _contribute(self, xsb, ysb, dx, dy):
        attn = 2.0 / 3.0 - dx * dx - dy * dy
        if attn <= 0:
            return 0

        pxm = xsb & self.PMASK
        pym = ysb & self.PMASK
        grad = self._grad[self._perm[pxm] ^ pym]
        extrapolation = grad[0] * dx + grad[1] * dy

        attn *= attn
        return attn * attn * extrapolation


# ----------------- Multi-Axis Generation -----------------

MULTI_AXIS_CONFIG = {
    "surge": {"name": "L1", "friendly_name": "Forward/Backward", "file_suffix": "surge", "default_value": 50, "phase_offset": 0.25},
    "sway": {"name": "L2", "friendly_name": "Left/Right", "file_suffix": "sway", "default_value": 50, "phase_offset": 0.5},
    "twist": {"name": "R0", "friendly_name": "Twist", "file_suffix": "twist", "default_value": 50, "phase_offset": 0.0},
    "roll": {"name": "R1", "friendly_name": "Roll", "file_suffix": "roll", "default_value": 50, "phase_offset": 0.33},
    "pitch": {"name": "R2", "friendly_name": "Pitch", "file_suffix": "pitch", "default_value": 50, "phase_offset": 0.66},
}


class MultiAxisGenerator:
    """Generates secondary axis funscripts from primary L0 (stroke) data."""

    def __init__(self, settings):
        self.settings = settings
        self.intensity = settings.get("multi_axis_intensity", 0.5)
        self.random_speed = settings.get("random_speed", 0.3)
        self.smart_limit = settings.get("smart_limit", True)
        self.auto_home_delay = settings.get("auto_home_delay", 1.0)
        self.auto_home_duration = settings.get("auto_home_duration", 0.5)

        self.noise_generators = {
            axis_name: OpenSimplex(seed=hash(axis_name) & 0xFFFFFFFF) for axis_name in MULTI_AXIS_CONFIG.keys()
        }

    def generate_all_axes(self, l0_actions, fps, log_func=None):
        if not l0_actions or len(l0_actions) < 2:
            return {}

        activity_data = self._analyze_activity(l0_actions)

        results = {}
        for axis_name, axis_config in MULTI_AXIS_CONFIG.items():
            if log_func:
                log_func(f"Generating {axis_config['friendly_name']} ({axis_config['name']}) axis...")

            axis_actions = self._generate_axis(axis_name, axis_config, l0_actions, activity_data, fps)
            axis_actions = self._apply_auto_home(axis_actions, activity_data, axis_config)
            results[axis_name] = axis_actions

            if log_func:
                log_func(f"  Generated {len(axis_actions)} actions for {axis_config['file_suffix']}")

        return results

    def _analyze_activity(self, l0_actions):
        velocities = []

        for i in range(len(l0_actions)):
            if i == 0:
                velocities.append(0)
            else:
                dt = (l0_actions[i]["at"] - l0_actions[i - 1]["at"]) / 1000.0
                if dt > 0:
                    dp = abs(l0_actions[i]["pos"] - l0_actions[i - 1]["pos"])
                    velocities.append(dp / dt)
                else:
                    velocities.append(0)

        max_vel = max(velocities) if velocities else 1
        if max_vel > 0:
            activity_levels = [min(1.0, v / max_vel) for v in velocities]
        else:
            activity_levels = [0] * len(velocities)

        window_size = min(5, len(activity_levels))
        smoothed_activity = []
        for i in range(len(activity_levels)):
            start = max(0, i - window_size // 2)
            end = min(len(activity_levels), i + window_size // 2 + 1)
            smoothed_activity.append(sum(activity_levels[start:end]) / (end - start))

        idle_periods = []
        idle_threshold = 0.1
        min_idle_duration_ms = self.auto_home_delay * 1000

        idle_start = None
        for action, activity in zip(l0_actions, smoothed_activity):
            if activity < idle_threshold:
                if idle_start is None:
                    idle_start = action["at"]
            else:
                if idle_start is not None:
                    idle_duration = action["at"] - idle_start
                    if idle_duration >= min_idle_duration_ms:
                        idle_periods.append((idle_start, action["at"]))
                    idle_start = None

        if idle_start is not None and l0_actions:
            idle_duration = l0_actions[-1]["at"] - idle_start
            if idle_duration >= min_idle_duration_ms:
                idle_periods.append((idle_start, l0_actions[-1]["at"]))

        return {"velocities": velocities, "activity_levels": smoothed_activity, "idle_periods": idle_periods}

    def _generate_axis(self, axis_name, axis_config, l0_actions, activity_data, fps):
        noise = self.noise_generators[axis_name]
        phase_offset = axis_config["phase_offset"]
        default_value = axis_config["default_value"]

        actions = []

        for i, l0_action in enumerate(l0_actions):
            timestamp_ms = l0_action["at"]
            time_sec = timestamp_ms / 1000.0

            noise_x = time_sec * self.random_speed + phase_offset * 10
            noise_y = time_sec * self.random_speed * 0.7 + phase_offset * 5

            noise_value = noise.calculate_2d_octaves(noise_x, noise_y, octaves=2, persistence=0.5, lacunarity=2.0)

            raw_pos = default_value + noise_value * 50 * self.intensity

            if self.smart_limit and i < len(activity_data["activity_levels"]):
                activity = activity_data["activity_levels"][i]
                deviation = raw_pos - default_value
                raw_pos = default_value + deviation * activity

            pos = int(round(max(0, min(100, raw_pos))))
            actions.append({"at": timestamp_ms, "pos": pos})

        return actions

    def _apply_auto_home(self, actions, activity_data, axis_config):
        if not actions or not activity_data["idle_periods"]:
            return actions

        default_value = axis_config["default_value"]
        home_duration_ms = self.auto_home_duration * 1000

        result_actions = []
        idle_periods = activity_data["idle_periods"]

        for action in actions:
            timestamp_ms = action["at"]

            in_idle = False
            for idle_start, idle_end in idle_periods:
                if idle_start <= timestamp_ms <= idle_end:
                    in_idle = True
                    idle_progress = (timestamp_ms - idle_start) / home_duration_ms
                    idle_progress = min(1.0, idle_progress)

                    ease = 1 - (1 - idle_progress) ** 2
                    current_pos = action["pos"]
                    homed_pos = int(round(current_pos + (default_value - current_pos) * ease))

                    result_actions.append({"at": timestamp_ms, "pos": homed_pos})
                    break

            if not in_idle:
                result_actions.append(action)

        return result_actions

    def build_axis_funscript(self, axis_name, actions):
        """Returns (file_suffix, funscript_dict) for this axis, or None for
        an unrecognized axis name. Content only -- writing it to disk, next
        to the source video, is the caller's job (see generate_funscript()'s
        own docstring on why that's a separate step from this sidecar)."""
        axis_config = MULTI_AXIS_CONFIG.get(axis_name)
        if not axis_config:
            return None
        funscript = {"version": "1.0", "inverted": False, "range": 100, "actions": actions}
        return axis_config["file_suffix"], funscript


# ----------------- Main Processing Function -----------------


def build_params(overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Build a full params dict from funscript_defaults, with per-call overrides."""
    return {
        "threads": overrides.get("threads", defaults.THREADS),
        "detrend_window": float(overrides.get("detrend_window", defaults.DETREND_WINDOW)),
        "norm_window": float(overrides.get("norm_window", defaults.NORM_WINDOW)),
        "batch_size": int(overrides.get("batch_size", defaults.BATCH_SIZE)),
        "keyframe_reduction": bool(overrides.get("keyframe_reduction", defaults.KEYFRAME_REDUCTION)),
        "vr_mode": bool(overrides.get("vr_mode", False)),
        "pov_mode": bool(overrides.get("pov_mode", defaults.POV_MODE)),
        "balance_global": bool(overrides.get("balance_global", defaults.BALANCE_GLOBAL)),
        "multi_axis": bool(overrides.get("multi_axis", defaults.MULTI_AXIS)),
        "multi_axis_intensity": float(overrides.get("multi_axis_intensity", defaults.MULTI_AXIS_INTENSITY)),
        "random_speed": float(overrides.get("random_speed", defaults.RANDOM_SPEED)),
        "auto_home_delay": float(overrides.get("auto_home_delay", defaults.AUTO_HOME_DELAY)),
        "auto_home_duration": float(overrides.get("auto_home_duration", defaults.AUTO_HOME_DURATION)),
        "smart_limit": bool(overrides.get("smart_limit", defaults.SMART_LIMIT)),
        "add_marker": bool(overrides.get("add_marker", defaults.ADD_MARKER)),
    }


def generate_funscript(
    video_path: str,
    params: Dict[str, Any],
    log_func: Callable[[str], None],
    progress_callback: Optional[Callable[[int], None]] = None,
    cancel_flag: Optional[Callable[[], bool]] = None,
    duration_sec: Optional[float] = None,
) -> Optional[Dict[str, Dict[str, Any]]]:
    """
    Process a video and compute its funscript. video_path is normally an
    authenticated Stash stream URL, not a local path -- this sidecar may
    run on a different host than Stash, so it reads frames over HTTP
    (same mechanism this codebase's own frame_extractor.py already uses
    for the face pipeline) rather than assuming a shared filesystem.

    duration_sec should be the file's own known duration (Stash's
    VideoFile.duration) when video_path is a *transcoded* stream (e.g. a
    resolution-capped sceneStreams entry, used to save bandwidth/decode
    cost since every frame gets downscaled to 256-512px here anyway): a
    live transcode's own CAP_PROP_FRAME_COUNT is unreliable (confirmed
    live: two separate opens of the same resolution-capped stream reported
    126 and 252 total frames for a real 2080-second file, while FPS was
    reported correctly both times) -- duration_sec * the probed fps is
    used for the true frame count instead when provided. Omit it (None)
    for a source whose own frame count is already trustworthy, e.g. a
    local file or the untranscoded "Direct stream".

    Returns None on error, otherwise a dict of {file_suffix: funscript} --
    "" for the primary funscript, one of MULTI_AXIS_CONFIG's own
    file_suffix values for each secondary axis when multi_axis is enabled.
    This is CONTENT ONLY: writing it to disk, next to the source video (the
    convention Stash's own scan uses to associate a funscript with a
    scene), needs Stash's own filesystem view, which this sidecar doesn't
    assume it has -- that happens as a separate step, through the
    "Funscript Scene Trigger" Stash plugin's own backend script
    (funscript_scene_trigger_backend.py), which runs inside Stash's own
    plugin-exec context and so already has it. "Already has a funscript,
    overwrite?" is also that script's concern, not this function's -- it's
    the one with filesystem visibility to check.
    """
    is_valid, validation_error = validate_video_file(video_path)
    if not is_valid:
        log_func(f"ERROR: Video validation failed: {validation_error}")
        return None

    log_func(f"Processing video: {video_path}")

    probe_success, video_stream_index, probe_error = probe_video_streams(video_path)
    if probe_success and video_stream_index is not None:
        log_func(f"Found video stream at index {video_stream_index}")

    configure_hardware_acceleration(log_func)

    import io

    old_stderr = sys.stderr
    suppressed_stderr = io.StringIO()
    try:
        sys.stderr = suppressed_stderr
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            sys.stderr = old_stderr
            suppressed_stderr.close()
            log_func(f"ERROR: OpenCV failed to open video: {video_path}")
            return None

        probed_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
    finally:
        sys.stderr = old_stderr
        suppressed_stderr.close()

    if fps <= 0:
        log_func(f"ERROR: Video has invalid FPS: {video_path}")
        return None

    if duration_sec and duration_sec > 0:
        total_frames = int(round(duration_sec * fps))
    else:
        total_frames = probed_frame_count

    if total_frames <= 0:
        log_func(f"ERROR: Video has no frames: {video_path}")
        return None

    step = max(1, int(math.ceil(fps / 30.0)))
    indices = list(range(0, total_frames, step))
    effective_fps = fps / step
    log_func(f"FPS: {fps:.2f}; downsampled to ~{effective_fps:.2f} fps; {len(indices)} frames selected.")

    bracket_size = int(params.get("batch_size", 3000))

    final_flow_list = []
    next_batch = None
    fetch_thread = None

    # One worker pool for the whole video, not one per chunk: spawning
    # `threads` fresh processes (confirmed live: a visible CPU/fan spike)
    # only to tear them down again a few seconds later, repeated once per
    # ~3000-frame chunk (~20+ times for a long video), was pure overhead --
    # the workers can stay warm across every chunk's phase-1 call instead.
    # Phase 2 (radial_motion_weighted) no longer gets its own second pool
    # at all: it needs phase 1's results for every pair in the chunk
    # first (final_centers averages each pair's own pos_center over its
    # ±6 neighbors), which is a real ordering dependency, but not a reason
    # for a second *process* pool -- it's cheap, vectorized numpy over one
    # already-in-memory flow field at a time, and shipping each flow array
    # (256x256x2 float32, ~512KB; up to ~1.5GB across a 3000-pair chunk)
    # out to a worker process and back is pure pickling overhead for work
    # fast enough to just do in this process.
    with Pool(processes=params["threads"], initializer=_pool_worker_init) as pool:
        for chunk_start in range(0, len(indices), bracket_size):
            if cancel_flag and cancel_flag():
                log_func("Processing cancelled by user.")
                return None

            chunk = indices[chunk_start:chunk_start + bracket_size]
            frame_indices = chunk[:-1]
            if len(chunk) < 2:
                continue

            if fetch_thread:
                fetch_thread.join()
                frames_gray = next_batch if next_batch is not None else fetch_frames(video_path, chunk, params)
                next_batch = None
            else:
                frames_gray = fetch_frames(video_path, chunk, params)

            if not frames_gray:
                log_func(f"ERROR: Unable to fetch frames for chunk {chunk_start} - skipping.")
                if len(final_flow_list) == 0 and chunk_start == 0:
                    log_func("ERROR: Failed to fetch initial frames - cannot continue processing")
                    return None
                continue

            if len(frames_gray) < 2:
                log_func(f"WARNING: Chunk {chunk_start} has insufficient frames ({len(frames_gray)}) - skipping.")
                continue

            if chunk_start + bracket_size < len(indices):
                next_chunk = indices[chunk_start + bracket_size:chunk_start + 2 * bracket_size]

                def fetch_and_store():
                    nonlocal next_batch
                    next_batch = fetch_frames(video_path, next_chunk, params)

                fetch_thread = threading.Thread(target=fetch_and_store)
                fetch_thread.start()

            pairs = list(zip(frames_gray[:-1], frames_gray[1:]))

            precomputed = pool.starmap(precompute_wrapper, [(p, params) for p in pairs])

            final_centers = []
            for j, info in enumerate(precomputed):
                center_list = [info["pos_center"]]
                for i in range(1, 7):
                    if j - i >= 0:
                        center_list.append(precomputed[j - i]["pos_center"])
                    if j + i < len(precomputed):
                        center_list.append(precomputed[j + i]["pos_center"])
                center_list = np.array(center_list)
                center = np.mean(center_list, axis=0)
                final_centers.append(center)

            for j, info in enumerate(precomputed):
                dot_val = radial_motion_weighted(
                    info["flow"],
                    final_centers[j],
                    info["cut"],
                    params.get("pov_mode", False),
                    params.get("balance_global", True),
                )
                final_flow_list.append((dot_val, info["cut"], frame_indices[j]))

            if progress_callback:
                prog = min(100, int(100 * (chunk_start + len(chunk)) / len(indices)))
                progress_callback(prog)

    if not final_flow_list:
        log_func("ERROR: No flow data computed - video processing failed completely")
        return None

    cum_flow = [0]
    time_stamps = [final_flow_list[0][2]]

    for i in range(1, len(final_flow_list)):
        flow_prev, cut_prev, t_prev = final_flow_list[i - 1]
        flow_curr, cut_curr, t_curr = final_flow_list[i]

        if cut_curr:
            cum_flow.append(0)
        else:
            mid_flow = (flow_prev + flow_curr) / 2
            cum_flow.append(cum_flow[-1] + mid_flow)

        time_stamps.append(t_curr)

    cum_flow = [(cum_flow[i] + cum_flow[i - 1]) / 2 if i > 0 else cum_flow[i] for i in range(len(cum_flow))]

    # Detrending & Normalization
    detrend_win = int(params["detrend_window"] * effective_fps)
    disc_threshold = 1000

    detrended_data = np.zeros_like(cum_flow)
    weight_sum = np.zeros_like(cum_flow)

    disc_indices = np.where(np.abs(np.diff(cum_flow)) > disc_threshold)[0] + 1
    segment_boundaries = [0] + list(disc_indices) + [len(cum_flow)]

    overlap = detrend_win // 2

    for i in range(len(segment_boundaries) - 1):
        seg_start = segment_boundaries[i]
        seg_end = segment_boundaries[i + 1]
        seg_length = seg_end - seg_start

        if seg_length < 5:
            detrended_data[seg_start:seg_end] = cum_flow[seg_start:seg_end] - np.mean(cum_flow[seg_start:seg_end])
            continue
        if seg_length <= detrend_win:
            segment = cum_flow[seg_start:seg_end]
            x = np.arange(len(segment))
            trend = np.polyfit(x, segment, 1)
            detrended_segment = segment - np.polyval(trend, x)
            weights = np.hanning(len(segment))
            detrended_data[seg_start:seg_end] += detrended_segment * weights
            weight_sum[seg_start:seg_end] += weights
        else:
            for start in range(seg_start, seg_end - overlap, overlap):
                end = min(start + detrend_win, seg_end)
                segment = cum_flow[start:end]
                x = np.arange(len(segment))
                trend = np.polyfit(x, segment, 1)
                detrended_segment = segment - np.polyval(trend, x)
                weights = np.hanning(len(segment))
                detrended_data[start:end] += detrended_segment * weights
                weight_sum[start:end] += weights

    detrended_data /= np.maximum(weight_sum, 1e-6)

    smoothed_data = np.convolve(detrended_data, [1 / 16, 1 / 4, 3 / 8, 1 / 4, 1 / 16], mode="same")

    norm_win = int(params["norm_window"] * effective_fps)
    if norm_win % 2 == 0:
        norm_win += 1
    half_norm = norm_win // 2
    norm_rolling = np.empty_like(smoothed_data)
    for i in range(len(smoothed_data)):
        start_idx = max(0, i - half_norm)
        end_idx = min(len(smoothed_data), i + half_norm + 1)
        local_window = smoothed_data[start_idx:end_idx]
        local_min = local_window.min()
        local_max = local_window.max()
        if local_max - local_min == 0:
            norm_rolling[i] = 50
        else:
            norm_rolling[i] = (smoothed_data[i] - local_min) / (local_max - local_min) * 100

    if params.get("keyframe_reduction", True):
        key_indices = [0]
        for i in range(1, len(norm_rolling) - 1):
            d1 = norm_rolling[i] - norm_rolling[i - 1]
            d2 = norm_rolling[i + 1] - norm_rolling[i]
            if (d1 < 0) != (d2 < 0):
                key_indices.append(i)
        key_indices.append(len(norm_rolling) - 1)
    else:
        key_indices = range(len(norm_rolling))

    actions = []
    for ki in key_indices:
        try:
            timestamp_ms = int(((time_stamps[ki]) / fps) * 1000)
            pos = int(round(norm_rolling[ki]))
            actions.append({"at": timestamp_ms, "pos": 100 - pos})
        except Exception as e:
            log_func(f"Error computing action at segment index {ki}: {e}")

    log_func(f"Keyframe reduction: {len(actions)} actions computed.")

    if not actions:
        log_func("ERROR: No actions computed - nothing to return")
        return None

    results: Dict[str, Dict[str, Any]] = {"": {"version": "1.0", "actions": actions}}

    if params.get("multi_axis", False):
        log_func("Generating multi-axis funscripts...")
        multi_gen = MultiAxisGenerator(params)
        secondary_axes = multi_gen.generate_all_axes(actions, fps, log_func)

        for axis_name, axis_actions in secondary_axes.items():
            built = multi_gen.build_axis_funscript(axis_name, axis_actions)
            if built:
                file_suffix, funscript = built
                results[file_suffix] = funscript

        log_func(f"Multi-axis generation complete: {len(secondary_axes)} additional axes created.")

    return results


# ----------------- Child-process entrypoint -----------------
#
# Invoked by funscript_router.py as `python -m funscript_generator
# <video_path> <params_json>` -- a dedicated child process, not a thread
# inside the main server (see the module docstring's "Process-isolation
# note"). Emits one JSON object per stdout line so the parent can tail
# progress without parsing arbitrary log text.


def _emit(obj: Dict[str, Any]) -> None:
    print(json.dumps(obj), flush=True)


def _main() -> None:
    if len(sys.argv) != 3:
        _emit({"type": "done", "error": True, "message": "usage: funscript_generator.py <video_path> <params_json>"})
        sys.exit(1)

    video_path = sys.argv[1]
    try:
        overrides = json.loads(sys.argv[2])
    except json.JSONDecodeError as e:
        _emit({"type": "done", "error": True, "message": f"invalid params JSON: {e}"})
        sys.exit(1)

    # Not a tunable (see build_params/funscript_defaults) -- a fact about
    # this one video, passed alongside the real params. See
    # generate_funscript()'s own docstring on why it's needed at all.
    duration_sec = overrides.pop("duration_sec", None)
    params = build_params(overrides)

    def log_func(message: str) -> None:
        _emit({"type": "log", "message": message})

    def progress_callback(percent: int) -> None:
        _emit({"type": "progress", "percent": percent})

    try:
        results = generate_funscript(video_path, params, log_func, progress_callback, duration_sec=duration_sec)
    except Exception as e:
        import traceback

        _emit({"type": "log", "message": f"Unhandled exception: {e}\n{traceback.format_exc()}"})
        results = None

    had_error = results is None
    _emit({"type": "done", "error": had_error, "funscripts": results})
    sys.exit(1 if had_error else 0)


if __name__ == "__main__":
    _main()
