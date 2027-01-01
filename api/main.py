"""FastAPI sidecar for Stash Sense.

Provides REST API endpoints for:
- Face recognition (identify performers in images)
- Recommendations engine (library analysis and curation)
"""
import asyncio
import json
import logging
import os

from dotenv import load_dotenv
load_dotenv()

# Environment variables
STASH_URL = os.environ.get("STASH_URL", "").rstrip("/")
STASH_API_KEY = os.environ.get("STASH_API_KEY", "")
DATA_DIR = os.environ.get("DATA_DIR", "./data")

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import time

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware

from config import DatabaseConfig
from recognizer import FaceRecognizer
from recommendations_router import router as recommendations_router, init_recommendations, set_db_version
from identification_router import router as identification_router, init_identification_router, update_identification_globals
from stashbox_router import router as stashbox_router, init_stashbox_router
from database_health_router import router as database_health_router, init_database_health_router, update_database_health_globals
from funscript_router import router as funscript_router, init_funscript
import release_info
from database_updater import DatabaseUpdater
from hardware import init_hardware
from settings import init_settings, migrate_env_vars
from settings_router import router as settings_router, init_settings_router
from stashbox_connection_manager import init_connection_manager, get_connection_manager
from queue_router import router as queue_router
from model_manager import init_model_manager
from model_router import router as model_router, init_model_router
from identify_history import router as identify_history_router, init_identify_history
from resource_manager import ResourceManager, init_resource_manager, get_resource_manager

logger = logging.getLogger(__name__)


# Database self-updater
db_updater: Optional[DatabaseUpdater] = None

# Resource group name for face recognition resources
FACE_RECOGNITION_RESOURCE = "face_recognition"


def _load_face_recognition(data_dir: Path) -> dict:
    """Loader for face recognition resource group.

    Loads the face recognition database and returns it as a dict. This
    function is called by ResourceManager.require() on first access.

    Uses the model manager to resolve ONNX model paths, checking the
    data volume (DATA_DIR/models/) first and falling back to local
    ./models/ for development.

    Args:
        data_dir: Path to the data directory containing DB files.

    Returns:
        Dict with keys: recognizer, db_manifest.

    Raises:
        Exception: on any failure during loading.
    """
    from model_manager import get_model_manager

    print(f"Loading face database from {data_dir}...")

    db_config = DatabaseConfig(data_dir=data_dir)

    # Load manifest for database info
    db_manifest = {}
    if db_config.manifest_json_path.exists():
        with open(db_config.manifest_json_path) as f:
            db_manifest = json.load(f)

    # Determine models directory from model manager. buffalo_l_detection's
    # file path is "models/buffalo_l/det_10g.onnx" (insightface's own
    # nested layout convention, see embeddings.py) -- three .parent calls
    # walks back up to the root FaceEmbeddingGenerator(models_dir=...)
    # expects, matching what it'd pass as root= to FaceAnalysis.
    mgr = get_model_manager()
    buffalo_det_path = mgr.get_model_path("buffalo_l_detection")
    buffalo_rec_path = mgr.get_model_path("buffalo_l_recognition")

    if buffalo_det_path and buffalo_rec_path:
        models_dir = buffalo_det_path.parent.parent.parent
    else:
        # Not downloaded via the Settings UI -- embeddings.py's own
        # auto-detect (DATA_DIR/models, then ./models) still works,
        # falling back to insightface's own on-first-use download if
        # neither has the files yet either.
        models_dir = None

    recognizer = FaceRecognizer(db_config, models_dir=models_dir)
    print("Face database loaded successfully!")

    # Set DB version for fingerprint tracking
    if db_manifest.get("version"):
        set_db_version(db_manifest["version"])
        print(f"Face recognition DB version: {db_manifest['version']}")

    resources = {
        "recognizer": recognizer,
        "db_manifest": db_manifest,
    }

    # Update router globals so endpoints can use the loaded data
    update_identification_globals(
        recognizer=recognizer,
        db_manifest=db_manifest,
    )
    update_database_health_globals(
        recognizer=recognizer,
        db_manifest=db_manifest,
    )

    return resources


def _unload_face_recognition(data_dir: Path) -> None:
    """Unloader for face recognition resource group.

    Clears recognizer globals but preserves manifest so the database
    stats endpoint can still report version and counts while the heavy
    resources are unloaded.
    """
    db_config = DatabaseConfig(data_dir=data_dir)
    manifest = {}
    if db_config.manifest_json_path.exists():
        with open(db_config.manifest_json_path) as f:
            manifest = json.load(f)

    update_identification_globals(
        recognizer=None,
        db_manifest=manifest,
    )
    update_database_health_globals(
        recognizer=None,
        db_manifest=manifest,
    )


def reload_database(data_dir: Path) -> bool:
    """Reload the face recognition database via ResourceManager.

    Called by DatabaseUpdater after hot-swapping data files. Unloads the
    current face_recognition resource group so the next require() call
    reloads everything from disk.

    Args:
        data_dir: Path to the data directory containing DB files.

    Returns:
        True on success.
    """
    try:
        mgr = get_resource_manager()
        # Unload current resources (clears router globals)
        mgr.unload(FACE_RECOGNITION_RESOURCE)
        # Immediately reload so the hot-swap takes effect
        mgr.require(FACE_RECOGNITION_RESOURCE)
        return True
    except RuntimeError:
        # ResourceManager not initialized yet (shouldn't happen during
        # normal operation, but guard against it)
        logger.warning("ResourceManager not initialized, cannot reload database")
        return False


def refresh_local_performer_index() -> bool:
    """Reload just the local performer index on the already-loaded
    recognizer, in place -- called after a local performer sync (the
    auto-sync-on-performer-change hook, or the full local_performer_sync
    job) updates the on-disk local index files.

    Deliberately does NOT go through reload_database()'s
    unload()+require() -- that tears down and reloads the entire
    face_recognition resource group (buffalo_l models, the main
    multi-hundred-thousand-face DB index, *and* the local index), all to
    pick up a change that only ever touches the small local index.
    Confirmed live: with the auto-sync hook on, every single performer
    edit was paying a full model reload on the next identify request --
    see FaceRecognizer.reload_local_performer_index()'s own docstring.

    No-op (returns False) if face recognition isn't currently loaded --
    correct, not a missed update: the next real require() builds a fresh
    recognizer straight from the current on-disk state anyway, local index
    included.
    """
    try:
        mgr = get_resource_manager()
    except RuntimeError:
        logger.warning("ResourceManager not initialized, cannot refresh local performer index")
        return False

    data = mgr.get_data(FACE_RECOGNITION_RESOURCE)
    if data is None:
        return False

    data["recognizer"].reload_local_performer_index()
    return True


async def _idle_checker(resource_mgr: ResourceManager, interval: float = 60.0) -> None:
    """Background task that periodically checks for idle resource groups.

    Runs forever until cancelled. Every *interval* seconds, re-reads the
    live "idle_unload_minutes" Setting (so a change takes effect on the
    next poll, no restart needed -- 0 disables idle unloading entirely)
    and calls resource_mgr.check_idle() to unload resources idle beyond it.
    """
    while True:
        await asyncio.sleep(interval)
        try:
            from settings import get_setting
            minutes = get_setting("idle_unload_minutes")
            resource_mgr.set_idle_timeout(minutes * 60 if minutes else None)
        except RuntimeError:
            pass  # Settings not initialized yet (very early startup) -- keep the current timeout
        resource_mgr.check_idle()


async def _retry_stashbox_config() -> None:
    """Keep retrying the stash-box config load when Stash was unreachable at startup."""
    mgr = get_connection_manager()
    delay = 15
    while not mgr.loaded:
        await asyncio.sleep(delay)
        if await mgr.ensure_loaded(min_interval=0):
            logger.warning("StashBox connections loaded after retry")
            return
        delay = min(delay * 2, 300)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize services on startup, clean up on shutdown."""

    data_dir = Path(DATA_DIR)

    global db_updater

    # Detect hardware and classify tier
    hw_profile = init_hardware(str(data_dir))

    # Initialize model manager
    manifest_path = Path(__file__).parent / "models.json"
    models_dir = data_dir / "models"
    model_mgr = init_model_manager(manifest_path, models_dir)
    init_model_router(model_mgr)

    # Load manifest early so database stats are available before face
    # recognition finishes its own (eager, background) load below
    db_config = DatabaseConfig(data_dir=data_dir)
    startup_manifest = {}
    if db_config.manifest_json_path.exists():
        with open(db_config.manifest_json_path) as f:
            startup_manifest = json.load(f)
        print(f"Database manifest loaded: v{startup_manifest.get('version')}, "
              f"{startup_manifest.get('performer_count', 0):,} performers, "
              f"{startup_manifest.get('face_count', 0):,} faces")

    # Initialize resource manager for lazy loading of heavy resources.
    # 3600s (60min) matches the "idle_unload_minutes" setting's own
    # fallback -- this startup value only matters for the brief window
    # before _idle_checker's first poll re-reads the live setting (which
    # isn't available yet this early -- init_settings() runs later below).
    resource_mgr = init_resource_manager(idle_timeout_seconds=3600.0)
    resource_mgr.register(
        FACE_RECOGNITION_RESOURCE,
        loader=lambda: _load_face_recognition(data_dir),
        unloader=lambda: _unload_face_recognition(data_dir),
    )
    # Face recognition is now eager-loaded in the background once settings
    # are ready (see the require() call below, after init_settings()) --
    # only the *unload* side stays lazy, governed by idle_unload_minutes.
    print("Face recognition resource group registered (eager-loads once settings are ready)")

    # Initialize database self-updater
    db_updater = DatabaseUpdater(
        data_dir=data_dir,
        reload_fn=reload_database,
    )

    # Initialize identification router with runtime dependencies
    # recognizer starts as None -- set once the eager background load
    # (require() call below, after settings init) finishes
    init_identification_router(
        recognizer=None,
        db_manifest=startup_manifest,
        db_updater=db_updater,
        stash_url=STASH_URL,
        stash_api_key=STASH_API_KEY,
    )

    # Initialize stashbox router
    init_stashbox_router(
        stash_url=STASH_URL,
        stash_api_key=STASH_API_KEY,
    )

    # Initialize database health router
    init_database_health_router(
        recognizer=None,
        db_manifest=startup_manifest,
        db_updater=db_updater,
    )

    # Initialize funscript generation router
    init_funscript(
        stash_url=STASH_URL,
        stash_api_key=STASH_API_KEY,
    )

    # Initialize recommendations database
    rec_db_path = data_dir / "stash_sense.db"
    print(f"Initializing recommendations database at {rec_db_path}...")
    init_recommendations(
        db_path=str(rec_db_path),
        stash_url=STASH_URL,
        stash_api_key=STASH_API_KEY,
    )
    print("Recommendations database initialized!")

    # Set DB version from manifest so fingerprint stats are accurate before
    # face recognition's eager load finishes
    if startup_manifest.get("version"):
        set_db_version(startup_manifest["version"])

    # Initialize settings system (needs rec_db for persistence)
    from recommendations_router import get_rec_db
    settings_mgr = init_settings(get_rec_db(), hw_profile.tier)
    init_settings_router()
    init_identify_history(data_dir)

    # One-time background backfill of video-frame jump-to-frame timestamps
    # for scenes cached before this was tracked -- see
    # backfill_frame_timestamps.py's own docstring (the sprite-tile half of
    # the same fix is schema migration v18 above, already applied by the
    # time we get here; this half needs a live Stash call per scene so it
    # can't be a synchronous migration). Non-blocking, gated by a
    # user_settings flag so it only ever runs once per install.
    from backfill_frame_timestamps import run_video_timestamp_backfill_once
    asyncio.create_task(run_video_timestamp_backfill_once(get_rec_db(), STASH_URL, STASH_API_KEY))

    # Drop cached faces of scenes whose video was swapped/merged since they were cached, and record which file every
    # other scene's cache belongs to -- see scene_file_signature.py. Non-blocking, best effort.
    from scene_file_signature import reconcile_on_startup
    asyncio.create_task(reconcile_on_startup(get_rec_db(), STASH_URL, STASH_API_KEY))

    # Warm the face-recognition resource in the background now that
    # settings exist (idle_unload_minutes needs to be readable for
    # _idle_checker below, but the load itself doesn't depend on it).
    # Non-blocking -- startup/health responds immediately; the existing
    # "face_recognition_loading" flag (see database_health_router.py)
    # already covers the loading-in-progress UX, and require()'s own
    # per-group lock means a request arriving mid-load just waits on this
    # same in-flight load rather than double-loading.
    asyncio.create_task(asyncio.to_thread(resource_mgr.require, FACE_RECOGNITION_RESOURCE))

    # Repair performer_links.json / aliases.json if they do not match the release this database is at (updates used
    # to leave them behind -- see links_sync.py). After the load above finishes, so a changed file is never swapped
    # under a load in progress; reloads only if something changed. Never blocks or breaks startup.
    async def _links_repair_after_load() -> None:
        try:
            await asyncio.to_thread(resource_mgr.require, FACE_RECOGNITION_RESOURCE)
            await db_updater.sync_links_if_stale()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Link/alias repair at startup skipped: %s", exc)

    asyncio.create_task(_links_repair_after_load())

    # Load stash-box endpoint config from Stash
    if STASH_URL:
        try:
            conn_mgr = await init_connection_manager(STASH_URL, STASH_API_KEY)
            logger.warning(
                f"StashBox connections loaded: "
                f"{len(conn_mgr.get_connections())} endpoint(s)"
            )
        except Exception as e:
            logger.warning(f"Failed to load stash-box config from Stash: {e}")
            logger.warning("StashBox features will not work until config is available; retrying in the background")
            asyncio.create_task(_retry_stashbox_config())

    # Migrate deprecated env vars to settings on first run
    migrated = migrate_env_vars(settings_mgr)
    if migrated:
        logger.warning(f"Migrated {migrated} env var(s) to settings system")

    override_count = sum(
        1 for v in settings_mgr.get_all_with_metadata()['categories'].values()
        for s in v['settings'].values() if s['is_override']
    )
    logger.warning(f"Settings initialized: tier={hw_profile.tier}, overrides={override_count}")

    # Apply debug logging if enabled in settings
    from debug_logging import configure_debug_logging
    if settings_mgr.get("debug_logging_enabled"):
        configure_debug_logging(
            True, data_dir,
            anonymize=bool(settings_mgr.get("debug_logging_anonymize")),
            version=app.version,
        )

    # Initialize queue manager
    from queue_manager import QueueManager
    from queue_router import init_queue_router
    queue_mgr = QueueManager(get_rec_db())
    queue_mgr.recover_on_startup()
    queue_mgr.seed_default_schedules()
    init_queue_router(queue_mgr)
    await queue_mgr.start()
    logger.warning("Queue manager started")

    import signal
    def handle_sigterm(signum, frame):
        logger.warning("SIGTERM received, initiating graceful shutdown...")
        queue_mgr.request_shutdown()
    signal.signal(signal.SIGTERM, handle_sigterm)

    # Start background idle checker for resource manager
    idle_task = asyncio.create_task(_idle_checker(resource_mgr))

    # Start background release-info checker (latest sidecar/plugin
    # versions -- see release_info.py's own module docstring for why
    # this lives here rather than being checked per-request).
    release_info_task = asyncio.create_task(release_info.refresh_loop())

    if STASH_URL:
        print(f"Stash connection configured: {STASH_URL}")
    else:
        print("Warning: STASH_URL not set - recommendations analysis will not work")

    yield

    # Graceful shutdown — cancel idle checker
    idle_task.cancel()
    try:
        await idle_task
    except asyncio.CancelledError:
        pass

    # Graceful shutdown — cancel release-info checker
    release_info_task.cancel()
    try:
        await release_info_task
    except asyncio.CancelledError:
        pass

    # Graceful shutdown — wait for jobs to checkpoint
    await queue_mgr.stop(timeout=30.0)
    logger.warning("Queue manager stopped")

    # Unload all managed resources
    resource_mgr.unload_all()


app = FastAPI(
    title="Stash Sense API",
    description="Face recognition and recommendations engine for Stash",
    version="0.51.0",
    lifespan=lifespan,
)

# Enable CORS for Stash plugin
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Stash runs on various ports
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_access_log = logging.getLogger("access")

# Paths polled on a short interval — log at DEBUG only, not INFO-level noise
_NOISY_PATHS = frozenset({"/health", "/recommendations/counts"})


class _AccessLogMiddleware(BaseHTTPMiddleware):
    """Logs every incoming request at DEBUG level with method, path, status, and duration."""

    async def dispatch(self, request: Request, call_next):
        start = time.monotonic()
        response = await call_next(request)
        elapsed_ms = int((time.monotonic() - start) * 1000)
        path = request.url.path
        qs = f"?{request.url.query}" if request.url.query else ""
        _access_log.debug(
            "%s %s%s → %d (%dms)",
            request.method, path, qs, response.status_code, elapsed_ms,
        )
        return response


app.add_middleware(_AccessLogMiddleware)

# Include routers
app.include_router(identify_history_router)
app.include_router(identification_router)
app.include_router(stashbox_router)
app.include_router(database_health_router)
app.include_router(recommendations_router)
app.include_router(settings_router)
app.include_router(queue_router)
app.include_router(model_router)
app.include_router(funscript_router)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5000)
