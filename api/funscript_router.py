"""
Funscript Generation API Router

Triggers single-scene funscript generation (ported from the third-party
"Funscript Haven" Stash plugin -- see funscript_generator.py's own module
docstring for why that moved here) and tracks its progress. Deliberately
not wired into the existing JOB_REGISTRY/QueueManager (job_models.py) --
scheduled/bulk generation across many scenes is a separate, later task.
One generation at a time: a second request while one is running is
rejected with 409, not queued.
"""

import asyncio
import json
import logging
import os
import sys
import uuid
from typing import Any, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from stash_client_unified import StashClientUnified

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/funscript", tags=["funscript"])

stash_client: Optional[StashClientUnified] = None


def init_funscript(stash_url: str, stash_api_key: str) -> None:
    """Initialize the Stash client used to resolve a scene's video path."""
    global stash_client
    if stash_url:
        stash_client = StashClientUnified(stash_url, stash_api_key)


def get_stash_client() -> StashClientUnified:
    if stash_client is None:
        raise HTTPException(status_code=503, detail="Stash connection not configured. Set STASH_URL env var.")
    return stash_client


# Preference order for the stream to read frames from. generate_funscript()
# downscales every frame to 256-512px regardless of source resolution
# (cv2.resize always hits the exact target size, no aspect-preserving
# upscale-avoidance), so there's no quality lost by reading an
# already-reduced stream -- only bandwidth and this sidecar's own decode
# cost saved (confirmed real on a 4K source). 480p sits comfortably above
# both targets already (720p would just mean Stash transcoding -- and this
# sidecar decoding -- more pixels than ever get used); "MP4 HD (720p)" is
# only a fallback for a deployment that doesn't offer a 480p variant.
# Falls back to the untranscoded "Direct stream" only if no transcoded
# variant is offered at all.
_STREAM_LABEL_PREFERENCE = ("MP4 Standard (480p)", "MP4 HD (720p)", "Direct stream")


def _pick_stream_url(scene_streams: list[dict]) -> Optional[str]:
    by_label = {s["label"]: s["url"] for s in scene_streams if s.get("label") and s.get("url")}
    for label in _STREAM_LABEL_PREFERENCE:
        if label in by_label:
            return by_label[label]
    return next(iter(by_label.values()), None)


class GenerateRequest(BaseModel):
    scene_id: str
    pov_mode: Optional[bool] = None
    vr_mode: Optional[bool] = None
    multi_axis: Optional[bool] = None
    keyframe_reduction: Optional[bool] = None
    balance_global: Optional[bool] = None
    smart_limit: Optional[bool] = None
    add_marker: Optional[bool] = None
    threads: Optional[int] = None
    batch_size: Optional[int] = None
    detrend_window: Optional[float] = None
    norm_window: Optional[float] = None
    multi_axis_intensity: Optional[float] = None
    random_speed: Optional[float] = None
    auto_home_delay: Optional[float] = None
    auto_home_duration: Optional[float] = None


class TaskStatus(BaseModel):
    task_id: str
    status: str  # "running" | "completed" | "failed"
    progress: int
    error: Optional[str] = None
    log_tail: List[str] = []
    # {file_suffix: funscript_dict} once status == "completed" -- "" for
    # the primary funscript, one of MULTI_AXIS_CONFIG's own file_suffix
    # values for each secondary axis. Content only: writing these to disk
    # is the "Funscript Scene Trigger" plugin's own job (its backend script
    # has Stash's filesystem view; this sidecar may not), not this
    # sidecar's -- see funscript_generator.generate_funscript()'s docstring.
    funscripts: Optional[dict[str, Any]] = None


# Single in-memory task slot -- see the module docstring on why this isn't
# the full job queue. Replaced wholesale by each new /generate call once
# the previous one has finished (never while one is still "running").
_current_task: Optional[dict[str, Any]] = None
_lock = asyncio.Lock()


@router.post("/generate")
async def generate(req: GenerateRequest) -> dict:
    global _current_task

    async with _lock:
        if _current_task is not None and _current_task["status"] == "running":
            raise HTTPException(
                status_code=409,
                detail=(
                    f"A generation is already running (task {_current_task['task_id']}, "
                    f"scene {_current_task['scene_id']})"
                ),
            )

        client = get_stash_client()
        scene = await client.get_scene_for_funscript(req.scene_id)
        if not scene:
            raise HTTPException(status_code=404, detail=f"Scene {req.scene_id} not found")
        if not scene.get("files"):
            raise HTTPException(status_code=400, detail="Scene has no video file")
        stream_url = _pick_stream_url(scene.get("sceneStreams") or [])
        if not stream_url:
            raise HTTPException(status_code=400, detail="Scene has no stream URL")

        overrides = req.model_dump(exclude={"scene_id"}, exclude_none=True)
        # See generate_funscript()'s own docstring: a transcoded stream's
        # own frame count can't be trusted, so the file's real, known
        # duration goes along for the ride instead.
        duration = scene["files"][0].get("duration")
        if duration:
            overrides["duration_sec"] = duration

        task_id = str(uuid.uuid4())
        _current_task = {
            "task_id": task_id,
            "scene_id": req.scene_id,
            "status": "running",
            "progress": 0,
            "error": None,
            "log_tail": [],
            "funscripts": None,
        }

    asyncio.create_task(_run_generation(task_id, stream_url, overrides))
    return {"task_id": task_id}


async def _run_generation(task_id: str, stream_url: str, overrides: dict[str, Any]) -> None:
    """
    Runs funscript_generator.py as its own child process -- not a thread in
    this server process. See that module's docstring: its hardware-accel
    functions mutate os.environ process-wide, which would otherwise race
    identification_router.py's own concurrent FFMPEG_HWACCEL reads for
    face-identification requests landing at the same time.
    """
    module_dir = os.path.dirname(os.path.abspath(__file__))
    # Belt-and-suspenders alongside funscript_generator.py's own
    # cv2.setNumThreads(1): numpy's BLAS backend reads these at import
    # time to decide its own internal thread count, which -- same
    # oversubscription risk as OpenCV's own thread pool -- defaults to
    # every host core, stacking on top of (not sharing a budget with) the
    # Pool's own worker-process count.
    subprocess_env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "funscript_generator", stream_url, json.dumps(overrides),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=module_dir,
        env=subprocess_env,
        # The final "done" line carries the whole computed funscript (every
        # axis) as one JSON blob -- comfortably past asyncio's default 64KB
        # per-line stream limit for a long video (confirmed live: a
        # ~35-minute scene's ~6000 actions alone are already past it). Past
        # that limit, `async for line in proc.stdout` below silently never
        # completes that read -- not an exception, just a stall, which is
        # why this surfaced as "the process exited but status stayed
        # running forever" rather than a visible error. 64MB comfortably
        # covers even a very long multi-axis result.
        limit=64 * 1024 * 1024,
    )

    had_error = False
    error_message: Optional[str] = None
    funscripts: Optional[dict[str, Any]] = None

    assert proc.stdout is not None
    async for raw_line in proc.stdout:
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            logger.warning("funscript_generator emitted a non-JSON line: %s", line)
            continue

        task = _current_task
        if task is None or task["task_id"] != task_id:
            continue

        event_type = event.get("type")
        if event_type == "log":
            task["log_tail"].append(event.get("message", ""))
            task["log_tail"] = task["log_tail"][-20:]
        elif event_type == "progress":
            task["progress"] = event.get("percent", task["progress"])
        elif event_type == "done":
            had_error = bool(event.get("error"))
            error_message = event.get("message")
            funscripts = event.get("funscripts")

    returncode = await proc.wait()
    if returncode != 0:
        had_error = True

    if had_error and not error_message:
        # Prefer the generator's own last log line (usually the real
        # "ERROR: ..." reason, e.g. a validation failure) over a generic
        # exit-code message, and over stderr (a traceback from a genuinely
        # unhandled exception, the only case log_tail won't already cover).
        task = _current_task
        if task is not None and task["task_id"] == task_id and task["log_tail"]:
            error_message = task["log_tail"][-1]
        if not error_message:
            stderr_bytes = await proc.stderr.read() if proc.stderr else b""
            error_message = stderr_bytes.decode("utf-8", errors="replace")[-2000:] or f"exited with code {returncode}"

    task = _current_task
    if task is not None and task["task_id"] == task_id:
        task["status"] = "failed" if had_error else "completed"
        task["error"] = error_message if had_error else None
        task["funscripts"] = funscripts if not had_error else None


@router.get("/status/{task_id}")
async def status(task_id: str) -> TaskStatus:
    task = _current_task
    if task is None or task["task_id"] != task_id:
        raise HTTPException(status_code=404, detail="Unknown task id")
    return TaskStatus(
        task_id=task["task_id"],
        status=task["status"],
        progress=task["progress"],
        error=task["error"],
        log_tail=task["log_tail"],
        funscripts=task.get("funscripts"),
    )
