"""
Funscript Generation API Router

Triggers single-scene funscript generation (ported from the third-party
"Funscript Haven" Stash plugin -- see funscript_generator.py's own module
docstring for why that moved here) and tracks its progress. Deliberately
not wired into the existing JOB_REGISTRY/QueueManager (job_models.py) --
scheduled/bulk generation across many scenes is a separate, later task.
One generation runs at a time; further requests wait in a small in-memory
FIFO queue and start automatically once the running one finishes.
"""

import asyncio
import json
import logging
import os
import sys
import uuid
from collections import OrderedDict, deque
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


# Preference order for the stream to read frames from. "Direct stream" is
# first on purpose: it makes Stash just serve the file. Any transcoded
# variant ("MP4 Standard (480p)" etc.) makes Stash run a software ffmpeg
# transcode for the whole video -- confirmed live to pin ~10 of the Stash
# host's 16 cores for the entire run, starving Stash's own UI so that
# opening any other scene meanwhile failed with fetch errors. This
# sidecar's host does the decoding (and downscaling to 256-512px) instead.
# The transcoded variants remain only as fallbacks for a scene that offers
# no direct stream.
_STREAM_LABEL_PREFERENCE = ("Direct stream", "MP4 Standard (480p)", "MP4 HD (720p)")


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
    status: str  # "queued" | "running" | "completed" | "failed"
    progress: int
    # 1-based place in the wait queue while status == "queued", else None.
    queue_position: Optional[int] = None
    error: Optional[str] = None
    log_tail: List[str] = []
    # {file_suffix: funscript_dict} once status == "completed" -- "" for
    # the primary funscript, one of MULTI_AXIS_CONFIG's own file_suffix
    # values for each secondary axis. Content only: writing these to disk
    # is the "Funscript Scene Trigger" plugin's own job (its backend script
    # has Stash's filesystem view; this sidecar may not), not this
    # sidecar's -- see funscript_generator.generate_funscript()'s docstring.
    funscripts: Optional[dict[str, Any]] = None


# In-memory task book-keeping -- see the module docstring on why this isn't
# the full job queue. _tasks keeps recent tasks (any state) by id so status
# polls keep working after completion; _pending is the FIFO of task ids
# still waiting to run; one worker coroutine drains it, one task at a time.
_MAX_FINISHED_TASKS = 10
_tasks: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
_pending: "deque[str]" = deque()
_work_available = asyncio.Event()
_worker: Optional["asyncio.Task[None]"] = None


def _queue_position(task_id: str) -> Optional[int]:
    try:
        return list(_pending).index(task_id) + 1
    except ValueError:
        return None


def _prune_finished() -> None:
    finished = [tid for tid, t in _tasks.items() if t["status"] in ("completed", "failed")]
    for tid in finished[:-_MAX_FINISHED_TASKS]:
        del _tasks[tid]


def _ensure_worker() -> None:
    global _worker
    if _worker is None or _worker.done():
        _worker = asyncio.create_task(_worker_loop())


async def _worker_loop() -> None:
    while True:
        while not _pending:
            _work_available.clear()
            await _work_available.wait()
        task_id = _pending.popleft()
        task = _tasks.get(task_id)
        if task is None:
            continue
        task["status"] = "running"
        try:
            await _run_generation(task)
        except Exception as exc:  # never let one bad task kill the worker
            logger.exception("funscript generation crashed")
            task["status"] = "failed"
            task["error"] = str(exc) or exc.__class__.__name__
            task["funscripts"] = None


@router.post("/generate")
async def generate(req: GenerateRequest) -> dict:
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

    # No await between the duplicate check and the enqueue, so concurrent
    # requests can't both slip past it.
    for existing in _tasks.values():
        if existing["scene_id"] == req.scene_id and existing["status"] in ("queued", "running"):
            return {
                "task_id": existing["task_id"],
                "status": existing["status"],
                "queue_position": _queue_position(existing["task_id"]),
            }

    task_id = str(uuid.uuid4())
    _tasks[task_id] = {
        "task_id": task_id,
        "scene_id": req.scene_id,
        "status": "queued",
        "progress": 0,
        "error": None,
        "log_tail": [],
        "funscripts": None,
        "stream_url": stream_url,
        "overrides": overrides,
    }
    _pending.append(task_id)
    _prune_finished()
    _ensure_worker()
    _work_available.set()
    return {"task_id": task_id, "status": "queued", "queue_position": _queue_position(task_id)}


async def _run_generation(task: dict[str, Any]) -> None:
    """
    Runs funscript_generator.py as its own child process -- not a thread in
    this server process. See that module's docstring: its hardware-accel
    functions mutate os.environ process-wide, which would otherwise race
    identification_router.py's own concurrent FFMPEG_HWACCEL reads for
    face-identification requests landing at the same time.
    """
    stream_url = task["stream_url"]
    overrides = task["overrides"]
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
        if task["log_tail"]:
            error_message = task["log_tail"][-1]
        if not error_message:
            stderr_bytes = await proc.stderr.read() if proc.stderr else b""
            error_message = stderr_bytes.decode("utf-8", errors="replace")[-2000:] or f"exited with code {returncode}"

    task["status"] = "failed" if had_error else "completed"
    task["error"] = error_message if had_error else None
    task["funscripts"] = funscripts if not had_error else None
    # The stream URL/overrides aren't needed after the run.
    task.pop("stream_url", None)
    task.pop("overrides", None)


@router.get("/status/{task_id}")
async def status(task_id: str) -> TaskStatus:
    task = _tasks.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="Unknown task id")
    return TaskStatus(
        task_id=task["task_id"],
        status=task["status"],
        progress=task["progress"],
        queue_position=_queue_position(task_id),
        error=task["error"],
        log_tail=task["log_tail"],
        funscripts=task.get("funscripts"),
    )
