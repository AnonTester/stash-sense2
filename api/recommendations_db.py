"""
SQLite Database Layer for Stash Sense Recommendations

Stores user-local recommendations, analysis state, and settings.
Separate from the distributed performers.db to allow independent updates.

See: docs/plans/2026-01-28-recommendations-engine-design.md
"""

import sqlite3
import json
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Iterator, Any


SCHEMA_VERSION = 25

# The recommendation type whose target_id is a scene PAIR "<a>:<b>" (a < b) -- see the
# "Duplicate-scene dismissals" section of RecommendationsDB.
DUPLICATE_SCENES_TYPE = "duplicate_scenes"

# Caches the DB-independent, expensive-to-recompute part of scene
# fingerprinting (frame extraction + face detection+embedding)
# so a performer-database version bump only has to redo the cheap
# DB-dependent matching/re-ranking step, not the whole pipeline. Keyed by
# stash_scene_id directly (not fingerprint_id) so it survives
# scene_fingerprints rows being replaced on refresh. Shared between
# _create_schema (fresh installs) and _migrate_schema (existing installs)
# so the DDL only needs to be written once.
SCENE_SIGNAL_CACHE_SCHEMA = """
    CREATE TABLE IF NOT EXISTS scene_signal_cache (
        stash_scene_id INTEGER PRIMARY KEY,
        num_frames INTEGER NOT NULL,
        min_face_size INTEGER NOT NULL,
        min_face_confidence REAL NOT NULL,
        start_offset_pct REAL NOT NULL,
        end_offset_pct REAL NOT NULL,
        frames_analyzed INTEGER NOT NULL,
        body_shoulder_hip_ratio REAL,
        body_leg_torso_ratio REAL,
        body_arm_span_height_ratio REAL,
        body_confidence REAL,
        tattoos_detected INTEGER NOT NULL DEFAULT 0,
        created_at TEXT DEFAULT (datetime('now'))
    );

    CREATE TABLE IF NOT EXISTS scene_face_embeddings (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        stash_scene_id INTEGER NOT NULL,
        frame_index INTEGER NOT NULL,
        bbox_json TEXT NOT NULL,
        confidence REAL NOT NULL,
        yaw REAL,
        embedding BLOB NOT NULL,
        is_sprite INTEGER NOT NULL DEFAULT 0,
        timestamp_sec REAL
    );
    CREATE INDEX IF NOT EXISTS idx_scene_face_emb_scene ON scene_face_embeddings(stash_scene_id);

    -- Presence of a row = this scene's sprite sheet has been successfully
    -- fetched and run through detection at least once (regardless of how
    -- many faces were found) -- the marker that lets sprite results be
    -- cached in scene_face_embeddings (is_sprite=1) the same way video-
    -- frame results already are. Separate from scene_signal_cache (which
    -- implies real ffmpeg extraction happened) because sprite processing
    -- can legitimately run before that (skip_frame_extraction's sprite-
    -- only identify) -- a scene can have this row without one there.
    CREATE TABLE IF NOT EXISTS scene_sprite_cache_status (
        stash_scene_id INTEGER PRIMARY KEY,
        checked_at TEXT DEFAULT (datetime('now'))
    );

    CREATE TABLE IF NOT EXISTS scene_tattoo_embeddings (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        stash_scene_id INTEGER NOT NULL,
        frame_index INTEGER NOT NULL,
        bbox_json TEXT NOT NULL,
        location_hint TEXT,
        confidence REAL NOT NULL,
        embedding BLOB NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_scene_tattoo_emb_scene ON scene_tattoo_embeddings(stash_scene_id);
"""

# Which video file a scene's cached faces were taken from (the primary file's Stash id and duration). A scene whose
# primary file is swapped or merged keeps its id, so without this the face caches (scene_signal_cache /
# scene_face_embeddings / sprite status) would keep describing the old video -- see scene_file_signature.py.
SCENE_FILE_SIGNATURE_SCHEMA = """
    CREATE TABLE IF NOT EXISTS scene_file_signature (
        stash_scene_id INTEGER PRIMARY KEY,
        file_id TEXT,
        duration_sec REAL,
        recorded_at TEXT DEFAULT (datetime('now'))
    );
"""


# Delta-scoped Refresh Outdated / Face Recommendations (see delta_scope.py
# and delta_applier.py's apply_delta_chain). Populated as a *side effect*
# of applying a delta package -- the only thing this database ever records
# about a main-database update, and purely additive bookkeeping, not
# recommendation/fingerprint content itself (see database_updater.py's own
# "stash_sense.db is never touched" guarantee for why that distinction
# matters).
#
# dirty_universal_ids: every universal_id (see scene_matcher.match_universal_id)
# whose underlying performer/face data changed since it was last consumed.
# `reason` is 'needs_rematch' (a face was added/changed/removed for this
# identity, or the performer itself was removed -- any scene currently
# showing this identity as a candidate must be re-matched) or
# 'metadata_only' (a performer field changed with no face change -- the
# denormalized name/country/image_url already stored in
# scene_fingerprint_matches/recommendations can just be patched in place,
# no rematch needed). A universal_id can appear under both reasons across
# a multi-hop chain; 'needs_rematch' always wins where both matter (see
# delta_applier._record_dirty_state).
#
# dirty_face_vectors: every NEW or CHANGED face embedding since it was
# last consumed, keyed by embedding_index -- the small "delta index"
# delta_scope.py checks already-cached scene face embeddings against to
# decide whether a delta could plausibly introduce a brand new candidate
# for a scene that doesn't currently reference any dirty universal_id at
# all. Deliberately excludes removed faces (nothing new to check a scene
# against for those; a removal only ever needs dirty_universal_ids).
#
# dirty_tracking_state: single-row marker recording the main-database
# version from which dirty_universal_ids/dirty_face_vectors have been
# CONTINUOUSLY populated (set once, the first time a delta is applied
# after this feature exists -- never overwritten after that). A scene
# whose own stored db_version predates this marker was last matched
# before tracking began, so the dirty tables cannot possibly hold its
# full history -- delta_scope.py falls back to the old always-rematch
# behavior for exactly those scenes, self-healing after one pass since a
# rematch (real or bumped) always advances db_version to current.
DELTA_SCOPE_SCHEMA = """
    CREATE TABLE IF NOT EXISTS dirty_universal_ids (
        universal_id TEXT NOT NULL,
        reason TEXT NOT NULL,
        since_version TEXT NOT NULL,
        PRIMARY KEY (universal_id, reason)
    );

    CREATE TABLE IF NOT EXISTS dirty_face_vectors (
        embedding_index INTEGER PRIMARY KEY,
        universal_id TEXT NOT NULL,
        embedding BLOB NOT NULL,
        since_version TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS dirty_tracking_state (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
    );
"""


@dataclass
class Recommendation:
    """A recommendation for user action."""
    id: int
    type: str
    status: str  # 'pending', 'dismissed', 'resolved'
    target_type: str  # 'scene', 'performer', 'studio', 'file'
    target_id: str
    details: dict
    resolution_action: Optional[str]
    resolution_details: Optional[dict]
    resolved_at: Optional[str]
    confidence: Optional[float]
    source_analysis_id: Optional[int]
    created_at: str
    updated_at: str


@dataclass
class AnalysisRun:
    """Record of an analysis run."""
    id: int
    type: str
    status: str  # 'running', 'completed', 'failed'
    started_at: str
    completed_at: Optional[str]
    items_total: Optional[int]
    items_processed: Optional[int]
    recommendations_created: int
    cursor: Optional[str]
    error_message: Optional[str]


@dataclass
class RecommendationSettings:
    """Settings for a recommendation type."""
    type: str
    enabled: bool
    auto_dismiss_threshold: Optional[float]
    notify: bool
    interval_hours: Optional[int]
    last_run_at: Optional[str]
    next_run_at: Optional[str]
    config: Optional[dict]


class RecommendationsDB:
    """
    SQLite database for recommendations and analysis state.

    Usage:
        db = RecommendationsDB("stash_sense.db")

        # Create a recommendation
        rec_id = db.create_recommendation(
            type="duplicate_performer",
            target_type="performer",
            target_id="123",
            details={"duplicate_ids": ["123", "456"], "suggested_keeper": "123"}
        )

        # Get pending recommendations
        recs = db.get_recommendations(status="pending", type="duplicate_performer")

        # Resolve a recommendation
        db.resolve_recommendation(rec_id, action="merged", details={"kept_id": "123"})
    """

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self._init_database()

    def _init_database(self):
        """Initialize database schema if needed."""
        with self._connection() as conn:
            cursor = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='schema_version'"
            )
            if cursor.fetchone() is None:
                self._create_schema(conn)
            else:
                version = conn.execute("SELECT version FROM schema_version").fetchone()[0]
                if version < SCHEMA_VERSION:
                    self._migrate_schema(conn, version)

    def _create_schema(self, conn: sqlite3.Connection):
        """Create the database schema."""
        conn.executescript(f"""
            -- Schema version tracking
            CREATE TABLE schema_version (
                version INTEGER PRIMARY KEY
            );
            INSERT INTO schema_version (version) VALUES ({SCHEMA_VERSION});

            -- Core recommendations table
            CREATE TABLE recommendations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                type TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                target_type TEXT NOT NULL,
                target_id TEXT NOT NULL,
                details JSON NOT NULL,
                resolution_action TEXT,
                resolution_details JSON,
                resolved_at TEXT,
                confidence REAL,
                source_analysis_id INTEGER REFERENCES analysis_runs(id),
                created_at TEXT DEFAULT (datetime('now')),
                updated_at TEXT DEFAULT (datetime('now')),
                UNIQUE(type, target_type, target_id)
            );
            CREATE INDEX idx_rec_status ON recommendations(status);
            CREATE INDEX idx_rec_type ON recommendations(type);
            CREATE INDEX idx_rec_target ON recommendations(target_type, target_id);

            -- Track analysis runs
            CREATE TABLE analysis_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                type TEXT NOT NULL,
                status TEXT NOT NULL,
                started_at TEXT NOT NULL,
                completed_at TEXT,
                items_total INTEGER,
                items_processed INTEGER,
                recommendations_created INTEGER DEFAULT 0,
                cursor TEXT,
                error_message TEXT
            );
            CREATE INDEX idx_analysis_type_status ON analysis_runs(type, status);

            -- User preferences per recommendation type
            CREATE TABLE recommendation_settings (
                type TEXT PRIMARY KEY,
                enabled INTEGER DEFAULT 1,
                auto_dismiss_threshold REAL,
                notify INTEGER DEFAULT 1,
                interval_hours INTEGER,
                last_run_at TEXT,
                next_run_at TEXT,
                config JSON
            );

            -- Dismissed targets (don't re-recommend)
            CREATE TABLE dismissed_targets (
                type TEXT NOT NULL,
                target_type TEXT NOT NULL,
                target_id TEXT NOT NULL,
                dismissed_at TEXT DEFAULT (datetime('now')),
                reason TEXT,
                permanent INTEGER DEFAULT 0,
                PRIMARY KEY (type, target_type, target_id)
            );

            -- Track analysis watermarks for incremental runs
            CREATE TABLE analysis_watermarks (
                type TEXT PRIMARY KEY,
                last_completed_at TEXT,
                last_cursor TEXT,
                last_stash_updated_at TEXT,
                logic_version INTEGER DEFAULT 1
            );

            -- Scene fingerprints for duplicate detection
            CREATE TABLE scene_fingerprints (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                stash_scene_id INTEGER NOT NULL UNIQUE,
                total_faces INTEGER NOT NULL DEFAULT 0,
                frames_analyzed INTEGER NOT NULL DEFAULT 0,
                fingerprint_status TEXT NOT NULL DEFAULT 'pending',
                db_version TEXT,  -- Face recognition DB version used to generate this fingerprint
                used_sprite INTEGER NOT NULL DEFAULT 0,  -- whether the identify that produced the current data included sprite-tile detection
                created_at TEXT DEFAULT (datetime('now')),
                updated_at TEXT DEFAULT (datetime('now'))
            );
            CREATE INDEX idx_scene_fp_stash_id ON scene_fingerprints(stash_scene_id);
            CREATE INDEX idx_scene_fp_status ON scene_fingerprints(fingerprint_status);
            CREATE INDEX idx_scene_fp_db_version ON scene_fingerprints(db_version);

            -- Full per-person candidate match list within scene fingerprints
            -- (every entry of PersonResult.all_matches, ranked) -- lets
            -- recommendation generation and the live Identify button be
            -- served from stored data instead of re-running detect+embed+match.
            CREATE TABLE scene_fingerprint_matches (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fingerprint_id INTEGER NOT NULL REFERENCES scene_fingerprints(id) ON DELETE CASCADE,
                person_id INTEGER NOT NULL,
                frame_count INTEGER NOT NULL,
                match_rank INTEGER NOT NULL,
                is_best_match INTEGER NOT NULL DEFAULT 0,
                universal_id TEXT NOT NULL,
                stashdb_id TEXT,
                name TEXT,
                confidence REAL,
                distance REAL,
                country TEXT,
                image_url TEXT,
                endpoint TEXT,
                already_tagged INTEGER NOT NULL DEFAULT 0,
                local_performer_id TEXT,
                source TEXT,
                catalogue_url TEXT,
                profile_url TEXT,
                top_timestamps_sec TEXT,
                original_name TEXT,
                top_boxes_json TEXT,
                top_embedding_indices_json TEXT,
                matched_embedding_index INTEGER,
                linked_universal_ids_json TEXT,
                UNIQUE(fingerprint_id, person_id, match_rank)
            );
            CREATE INDEX idx_sfm_fingerprint ON scene_fingerprint_matches(fingerprint_id);
            CREATE INDEX idx_sfm_universal_id ON scene_fingerprint_matches(universal_id);

            -- Image fingerprints for gallery/image identification
            CREATE TABLE image_fingerprints (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                stash_image_id TEXT NOT NULL UNIQUE,
                gallery_id TEXT,
                faces_detected INTEGER NOT NULL DEFAULT 0,
                db_version TEXT,
                created_at TEXT DEFAULT (datetime('now')),
                updated_at TEXT DEFAULT (datetime('now'))
            );
            CREATE INDEX idx_image_fp_gallery ON image_fingerprints(gallery_id);

            -- Face entries within image fingerprints
            CREATE TABLE image_fingerprint_faces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                stash_image_id TEXT NOT NULL REFERENCES image_fingerprints(stash_image_id) ON DELETE CASCADE,
                performer_id TEXT NOT NULL,
                confidence REAL,
                distance REAL,
                bbox_x REAL, bbox_y REAL, bbox_w REAL, bbox_h REAL,
                created_at TEXT DEFAULT (datetime('now')),
                UNIQUE(stash_image_id, performer_id)
            );
            CREATE INDEX idx_image_fp_faces_image ON image_fingerprint_faces(stash_image_id);
            CREATE INDEX idx_image_fp_faces_performer ON image_fingerprint_faces(performer_id);

            -- Upstream sync snapshots
            CREATE TABLE upstream_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                entity_type TEXT NOT NULL,
                local_entity_id TEXT NOT NULL,
                endpoint TEXT NOT NULL,
                stash_box_id TEXT NOT NULL,
                upstream_data JSON NOT NULL,
                upstream_updated_at TEXT NOT NULL,
                fetched_at TEXT DEFAULT (datetime('now')),
                UNIQUE(entity_type, endpoint, stash_box_id)
            );
            CREATE INDEX idx_upstream_entity ON upstream_snapshots(entity_type, endpoint);
            CREATE INDEX idx_upstream_stash_box_id ON upstream_snapshots(stash_box_id);

            -- Per-field monitoring configuration
            CREATE TABLE upstream_field_config (
                endpoint TEXT NOT NULL,
                entity_type TEXT NOT NULL,
                field_name TEXT NOT NULL,
                enabled INTEGER DEFAULT 1,
                PRIMARY KEY (endpoint, entity_type, field_name)
            );

            -- User settings (key-value store)
            CREATE TABLE user_settings (
                key TEXT PRIMARY KEY,
                value JSON NOT NULL,
                updated_at TEXT DEFAULT (datetime('now'))
            );

            -- Seed default settings
            INSERT INTO user_settings (key, value) VALUES ('normalize_enum_display', 'true');

            -- Duplicate scene candidates (work queue for scoring)
            CREATE TABLE duplicate_candidates (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scene_a_id INTEGER NOT NULL,
                scene_b_id INTEGER NOT NULL,
                source TEXT NOT NULL,
                run_id INTEGER REFERENCES analysis_runs(id),
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                UNIQUE(scene_a_id, scene_b_id)
            );
            CREATE INDEX idx_dup_candidates_run ON duplicate_candidates(run_id);
            CREATE INDEX idx_dup_candidates_run_id ON duplicate_candidates(run_id, id);

            -- Job queue
            CREATE TABLE IF NOT EXISTS job_queue (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                type TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'queued',
                priority INTEGER NOT NULL,
                cursor TEXT,
                items_total INTEGER,
                items_processed INTEGER DEFAULT 0,
                error_message TEXT,
                result_summary TEXT,
                progress_label TEXT,
                resource_used TEXT,
                triggered_by TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                started_at TEXT,
                completed_at TEXT,
                retried_as INTEGER
            );
            CREATE INDEX IF NOT EXISTS idx_job_queue_status ON job_queue(status);
            CREATE INDEX IF NOT EXISTS idx_job_queue_type_status ON job_queue(type, status);

            -- Job schedules
            CREATE TABLE IF NOT EXISTS job_schedules (
                type TEXT PRIMARY KEY,
                enabled INTEGER NOT NULL DEFAULT 0,
                interval_hours REAL NOT NULL,
                priority INTEGER NOT NULL,
                last_run_at TEXT,
                next_run_at TEXT
            );
        """)
        conn.executescript(SCENE_SIGNAL_CACHE_SCHEMA)
        conn.executescript(SCENE_FILE_SIGNATURE_SCHEMA)
        conn.executescript(DELTA_SCOPE_SCHEMA)

    def _migrate_schema(self, conn: sqlite3.Connection, from_version: int):
        """Migrate schema from older version."""
        if from_version < 2:
            # Add scene fingerprint tables
            conn.executescript("""
                -- Scene fingerprints for duplicate detection
                CREATE TABLE IF NOT EXISTS scene_fingerprints (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    stash_scene_id INTEGER NOT NULL UNIQUE,
                    total_faces INTEGER NOT NULL DEFAULT 0,
                    frames_analyzed INTEGER NOT NULL DEFAULT 0,
                    fingerprint_status TEXT NOT NULL DEFAULT 'pending',
                    db_version TEXT,
                    created_at TEXT DEFAULT (datetime('now')),
                    updated_at TEXT DEFAULT (datetime('now'))
                );
                CREATE INDEX IF NOT EXISTS idx_scene_fp_stash_id ON scene_fingerprints(stash_scene_id);
                CREATE INDEX IF NOT EXISTS idx_scene_fp_status ON scene_fingerprints(fingerprint_status);
                CREATE INDEX IF NOT EXISTS idx_scene_fp_db_version ON scene_fingerprints(db_version);

                -- Face entries within scene fingerprints
                CREATE TABLE IF NOT EXISTS scene_fingerprint_faces (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    fingerprint_id INTEGER NOT NULL REFERENCES scene_fingerprints(id) ON DELETE CASCADE,
                    performer_id TEXT NOT NULL,
                    face_count INTEGER NOT NULL DEFAULT 0,
                    avg_confidence REAL,
                    proportion REAL,
                    created_at TEXT DEFAULT (datetime('now')),
                    UNIQUE(fingerprint_id, performer_id)
                );
                CREATE INDEX IF NOT EXISTS idx_scene_fp_faces_fingerprint ON scene_fingerprint_faces(fingerprint_id);
                CREATE INDEX IF NOT EXISTS idx_scene_fp_faces_performer ON scene_fingerprint_faces(performer_id);

                -- Update schema version
                UPDATE schema_version SET version = 3;
            """)

        if from_version == 2:
            # Add db_version column to scene_fingerprints
            conn.executescript("""
                ALTER TABLE scene_fingerprints ADD COLUMN db_version TEXT;
                CREATE INDEX IF NOT EXISTS idx_scene_fp_db_version ON scene_fingerprints(db_version);
                UPDATE schema_version SET version = 3;
            """)

        if from_version < 4:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS upstream_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    entity_type TEXT NOT NULL,
                    local_entity_id TEXT NOT NULL,
                    endpoint TEXT NOT NULL,
                    stash_box_id TEXT NOT NULL,
                    upstream_data JSON NOT NULL,
                    upstream_updated_at TEXT NOT NULL,
                    fetched_at TEXT DEFAULT (datetime('now')),
                    UNIQUE(entity_type, endpoint, stash_box_id)
                );
                CREATE INDEX IF NOT EXISTS idx_upstream_entity ON upstream_snapshots(entity_type, endpoint);
                CREATE INDEX IF NOT EXISTS idx_upstream_stash_box_id ON upstream_snapshots(stash_box_id);

                CREATE TABLE IF NOT EXISTS upstream_field_config (
                    endpoint TEXT NOT NULL,
                    entity_type TEXT NOT NULL,
                    field_name TEXT NOT NULL,
                    enabled INTEGER DEFAULT 1,
                    PRIMARY KEY (endpoint, entity_type, field_name)
                );

                ALTER TABLE dismissed_targets ADD COLUMN permanent INTEGER DEFAULT 0;

                UPDATE schema_version SET version = 4;
            """)

        if from_version < 5:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS user_settings (
                    key TEXT PRIMARY KEY,
                    value JSON NOT NULL,
                    updated_at TEXT DEFAULT (datetime('now'))
                );

                INSERT OR IGNORE INTO user_settings (key, value) VALUES ('normalize_enum_display', 'true');

                UPDATE schema_version SET version = 5;
            """)

        if from_version < 6:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS image_fingerprints (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    stash_image_id TEXT NOT NULL UNIQUE,
                    gallery_id TEXT,
                    faces_detected INTEGER NOT NULL DEFAULT 0,
                    db_version TEXT,
                    created_at TEXT DEFAULT (datetime('now')),
                    updated_at TEXT DEFAULT (datetime('now'))
                );
                CREATE INDEX IF NOT EXISTS idx_image_fp_gallery ON image_fingerprints(gallery_id);

                CREATE TABLE IF NOT EXISTS image_fingerprint_faces (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    stash_image_id TEXT NOT NULL REFERENCES image_fingerprints(stash_image_id) ON DELETE CASCADE,
                    performer_id TEXT NOT NULL,
                    confidence REAL,
                    distance REAL,
                    bbox_x REAL, bbox_y REAL, bbox_w REAL, bbox_h REAL,
                    created_at TEXT DEFAULT (datetime('now')),
                    UNIQUE(stash_image_id, performer_id)
                );
                CREATE INDEX IF NOT EXISTS idx_image_fp_faces_image ON image_fingerprint_faces(stash_image_id);
                CREATE INDEX IF NOT EXISTS idx_image_fp_faces_performer ON image_fingerprint_faces(performer_id);

                UPDATE schema_version SET version = 6;
            """)

        if from_version < 7:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS duplicate_candidates (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    scene_a_id INTEGER NOT NULL,
                    scene_b_id INTEGER NOT NULL,
                    source TEXT NOT NULL,
                    run_id INTEGER REFERENCES analysis_runs(id),
                    created_at TEXT NOT NULL DEFAULT (datetime('now')),
                    UNIQUE(scene_a_id, scene_b_id)
                );
                CREATE INDEX IF NOT EXISTS idx_dup_candidates_run ON duplicate_candidates(run_id);
                CREATE INDEX IF NOT EXISTS idx_dup_candidates_run_id ON duplicate_candidates(run_id, id);

                UPDATE schema_version SET version = 7;
            """)

        if from_version < 8:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS job_queue (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    type TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'queued',
                    priority INTEGER NOT NULL,
                    cursor TEXT,
                    items_total INTEGER,
                    items_processed INTEGER DEFAULT 0,
                    error_message TEXT,
                    triggered_by TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT (datetime('now')),
                    started_at TEXT,
                    completed_at TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_job_queue_status ON job_queue(status);
                CREATE INDEX IF NOT EXISTS idx_job_queue_type_status ON job_queue(type, status);

                CREATE TABLE IF NOT EXISTS job_schedules (
                    type TEXT PRIMARY KEY,
                    enabled INTEGER NOT NULL DEFAULT 0,
                    interval_hours REAL NOT NULL,
                    priority INTEGER NOT NULL,
                    last_run_at TEXT,
                    next_run_at TEXT
                );

                UPDATE schema_version SET version = 8;
            """)

        if from_version < 9:
            conn.executescript("""
                ALTER TABLE analysis_watermarks ADD COLUMN logic_version INTEGER DEFAULT 1;

                UPDATE schema_version SET version = 9;
            """)

        if from_version < 10:
            conn.executescript("""
                ALTER TABLE job_queue ADD COLUMN result_summary TEXT;

                UPDATE schema_version SET version = 10;
            """)

        if from_version < 11:
            conn.executescript("""
                ALTER TABLE job_queue ADD COLUMN progress_label TEXT;

                UPDATE schema_version SET version = 11;
            """)

        if from_version < 12:
            conn.executescript(SCENE_SIGNAL_CACHE_SCHEMA + "UPDATE schema_version SET version = 12;")

        if from_version < 13:
            conn.executescript("""
                ALTER TABLE job_queue ADD COLUMN resource_used TEXT;

                UPDATE schema_version SET version = 13;
            """)

        if from_version < 14:
            # scene_face_embeddings was created (schema v12) with the old
            # dual facenet_vector/arcface_vector columns, sized for the
            # pre-buffalo_l dual-model pipeline, and was never actually
            # written to under v2 (the write path was disabled during the
            # buffalo_l migration -- see identification_router.py). Every
            # row in it predates buffalo_l and is in the wrong embedding
            # space regardless of db_version, so there's nothing worth
            # preserving -- drop and recreate with a single embedding
            # column instead of trying to convert existing rows.
            #
            # scene_signal_cache also gets wiped here even though its own
            # shape isn't changing: it's the "this scene was fully analyzed
            # and is safe to fast-path" signal consulted before ever
            # touching scene_face_embeddings (see is_scene_cache_compatible
            # callers), and every existing row was written while face-
            # embedding caching was disabled -- i.e. it would look
            # compatible while pointing at zero cached faces, which the
            # fast path can't distinguish from a scene that legitimately
            # has zero faces. Wiping both together forces exactly one real
            # pipeline run per scene going forward, after which both tables
            # populate together and stay consistent.
            conn.executescript("""
                DROP TABLE IF EXISTS scene_face_embeddings;
                DROP TABLE IF EXISTS scene_signal_cache;

                CREATE TABLE scene_signal_cache (
                    stash_scene_id INTEGER PRIMARY KEY,
                    num_frames INTEGER NOT NULL,
                    min_face_size INTEGER NOT NULL,
                    min_face_confidence REAL NOT NULL,
                    start_offset_pct REAL NOT NULL,
                    end_offset_pct REAL NOT NULL,
                    frames_analyzed INTEGER NOT NULL,
                    body_shoulder_hip_ratio REAL,
                    body_leg_torso_ratio REAL,
                    body_arm_span_height_ratio REAL,
                    body_confidence REAL,
                    tattoos_detected INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT DEFAULT (datetime('now'))
                );

                CREATE TABLE scene_face_embeddings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    stash_scene_id INTEGER NOT NULL,
                    frame_index INTEGER NOT NULL,
                    bbox_json TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    yaw REAL,
                    embedding BLOB NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_scene_face_emb_scene ON scene_face_embeddings(stash_scene_id);

                UPDATE schema_version SET version = 14;
            """)

        if from_version < 15:
            # scene_fingerprint_faces stored one row per (fingerprint,
            # performer) -- only ever the single best match, no room for
            # alternate candidates. Replaced with scene_fingerprint_matches,
            # which stores every entry of a person's all_matches (ranked),
            # so downstream consumers (recommendation generation, the live
            # Identify button) can be served from this stored data instead
            # of re-running the whole detect+embed+match pipeline. See
            # identification_router.py's save_scene_fingerprint.
            #
            # Existing scene_fingerprint_faces rows are dropped outright
            # rather than migrated -- they only ever held a best-match
            # summary, which is exactly the subset save_scene_fingerprint
            # will repopulate the first time each scene is next identified.
            # duplicate_scenes.py's coverage (via get_fingerprints_with_faces/
            # generate_face_candidates, both rewritten to read the new table)
            # drops to 0 until then and rebuilds as scenes get re-identified
            # -- same one-time-cost shape as the v14 migration above.
            conn.executescript("""
                DROP TABLE IF EXISTS scene_fingerprint_faces;

                CREATE TABLE scene_fingerprint_matches (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    fingerprint_id INTEGER NOT NULL REFERENCES scene_fingerprints(id) ON DELETE CASCADE,
                    person_id INTEGER NOT NULL,
                    frame_count INTEGER NOT NULL,
                    match_rank INTEGER NOT NULL,
                    is_best_match INTEGER NOT NULL DEFAULT 0,
                    universal_id TEXT NOT NULL,
                    stashdb_id TEXT,
                    name TEXT,
                    confidence REAL,
                    distance REAL,
                    country TEXT,
                    image_url TEXT,
                    endpoint TEXT,
                    already_tagged INTEGER NOT NULL DEFAULT 0,
                    local_performer_id TEXT,
                    source TEXT,
                    catalogue_url TEXT,
                    profile_url TEXT,
                    top_timestamps_sec TEXT,
                    UNIQUE(fingerprint_id, person_id, match_rank)
                );
                CREATE INDEX idx_sfm_fingerprint ON scene_fingerprint_matches(fingerprint_id);
                CREATE INDEX idx_sfm_universal_id ON scene_fingerprint_matches(universal_id);

                UPDATE schema_version SET version = 15;
            """)

        if from_version < 16:
            # Tracks whether the identify that produced a scene's *current*
            # stored data included sprite-tile detection. Needed so a bulk
            # Face Identification run (which defaults to sprites off, for
            # cost) never silently downgrades a scene Face Recommendations
            # already paid the sprite cost for -- see fingerprint_generator.py
            # (reads this to decide whether to preserve use_sprite=True on
            # a refresh) and scene_face_match.py (does an on-demand,
            # single-scene sprite top-up only for scenes still at 0).
            conn.executescript("""
                ALTER TABLE scene_fingerprints ADD COLUMN used_sprite INTEGER NOT NULL DEFAULT 0;

                UPDATE schema_version SET version = 16;
            """)

        if from_version < 17:
            # Sprite-tile embeddings used to be recomputed on every single
            # identify call (detect+embed is real, if smaller-than-video,
            # cost per call) and thrown away -- now cached the same way
            # video-frame embeddings already are, so that cost is paid once
            # per scene, ever. scene_sprite_cache_status distinguishes
            # "never checked yet" (retry live) from "checked, genuinely zero
            # sprite faces" (trust the cache) -- see its own comment above.
            conn.executescript("""
                ALTER TABLE scene_face_embeddings ADD COLUMN is_sprite INTEGER NOT NULL DEFAULT 0;
                ALTER TABLE scene_face_embeddings ADD COLUMN timestamp_sec REAL;

                CREATE TABLE IF NOT EXISTS scene_sprite_cache_status (
                    stash_scene_id INTEGER PRIMARY KEY,
                    checked_at TEXT DEFAULT (datetime('now'))
                );

                UPDATE schema_version SET version = 17;
            """)

        if from_version < 18:
            # Every sprite-tile face on a scene used to share one literal
            # frame_index=-2 sentinel (see identification_router.py's
            # _process_sprite_frames, fixed to assign each face its own
            # unique negative index going forward) -- each row's own
            # timestamp_sec was always stored correctly, but the shared key
            # meant only one timestamp per scene was ever resolvable
            # through the frame_index -> timestamp lookup the matching
            # pipeline builds, silently losing "jump to frame" data for
            # every sprite match but the last one written. Reassigns each
            # existing scene's sprite rows a distinct frame_index (by
            # insertion order via rowid -- the value only needs to be
            # unique, nothing reads it as a real position) so already-
            # cached scenes benefit immediately, with no re-detection.
            #
            # Video-frame rows have the same underlying gap (timestamp_sec
            # was never written for them at all pre-fix) but can't be
            # fixed here -- reconstructing them needs a live network call
            # to Stash per scene for its real duration, which a synchronous
            # schema migration can't do. See backfill_frame_timestamps.py's
            # run_video_timestamp_backfill_once(), launched once as a
            # background task at app startup instead (main.py) -- same
            # underlying math (uniform-interval sampling from num_frames/
            # start_offset_pct/end_offset_pct, already in scene_signal_cache).
            conn.executescript("""
                UPDATE scene_face_embeddings
                SET frame_index = (
                    SELECT -2 - (
                        (SELECT COUNT(*) FROM scene_face_embeddings AS earlier
                         WHERE earlier.stash_scene_id = scene_face_embeddings.stash_scene_id
                           AND earlier.is_sprite = 1
                           AND earlier.id < scene_face_embeddings.id)
                    )
                )
                WHERE is_sprite = 1;

                UPDATE schema_version SET version = 18;
            """)

        if from_version < 19:
            # Links a failed/cancelled job to the new job its Retry button
            # created, so the Operations history card can stop offering
            # Retry once it's already been used -- the old row otherwise
            # stayed status='failed' forever (retry only submits a new job,
            # never touches the old one), leaving a stale, still-clickable
            # Retry button next to the fresh retried job. See
            # queue_router.retry_job / QueueManager.mark_job_retried.
            #
            # Guarded rather than a bare ALTER TABLE: a real chain can never
            # hit either edge case (a fresh install gets job_queue, with
            # this column, straight from _create_schema and skips migration
            # entirely -- see _init_database), but test fixtures that build
            # a full current-schema db and then roll schema_version back to
            # simulate an older install do, and can do so from a version
            # where job_queue doesn't exist in that fixture at all.
            cols = {row[1] for row in conn.execute("PRAGMA table_info(job_queue)")}
            if not cols:
                conn.execute("""
                    CREATE TABLE job_queue (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        type TEXT NOT NULL,
                        status TEXT NOT NULL DEFAULT 'queued',
                        priority INTEGER NOT NULL,
                        cursor TEXT,
                        items_total INTEGER,
                        items_processed INTEGER DEFAULT 0,
                        error_message TEXT,
                        result_summary TEXT,
                        progress_label TEXT,
                        resource_used TEXT,
                        triggered_by TEXT NOT NULL,
                        created_at TEXT NOT NULL DEFAULT (datetime('now')),
                        started_at TEXT,
                        completed_at TEXT,
                        retried_as INTEGER
                    )
                """)
            elif "retried_as" not in cols:
                conn.execute("ALTER TABLE job_queue ADD COLUMN retried_as INTEGER")
            conn.execute("UPDATE schema_version SET version = 19")

        if from_version < 20:
            # The original (usually non-Latin-script) name a stored scene
            # fingerprint match's own "name" was swapped from -- only set
            # when settings.py's prefer_western_names was on at scan time
            # (see analyzers/scene_face_match.py's _make_details). Same
            # guard as v19's own migration -- a test fixture that builds a
            # full current-schema db then rolls schema_version back can
            # already have this column.
            cols = {row[1] for row in conn.execute("PRAGMA table_info(scene_fingerprint_matches)")}
            if cols and "original_name" not in cols:
                conn.execute("ALTER TABLE scene_fingerprint_matches ADD COLUMN original_name TEXT")
            conn.execute("UPDATE schema_version SET version = 20")

        if from_version < 21:
            # Delta-scoped Refresh Outdated / Face Recommendations -- see
            # DELTA_SCOPE_SCHEMA's own comment above for what these three
            # tables hold. IF NOT EXISTS guards each CREATE (same reasoning
            # as SCENE_SIGNAL_CACHE_SCHEMA being shared verbatim between
            # _create_schema and here): a test fixture that builds a full
            # current-schema db then rolls schema_version back can already
            # have them.
            conn.executescript(DELTA_SCOPE_SCHEMA)
            conn.execute("UPDATE schema_version SET version = 21")

        if from_version < 22:
            # top_boxes_json: same index/order as top_timestamps_sec (a
            # JSON list of {x,y,width,height,confidence} dicts, or nulls for
            # an entry with no drawable bbox -- see aggregate_matches' own
            # docstring in scene_matcher.py) -- the matched face's own box
            # on that timestamp's frame, for a "show me where" overlay next
            # to the scene player's jump-to-frame buttons. Purely additive:
            # an already-cached row with this column NULL just shows jump
            # buttons with no overlay, same as it did before this existed.
            cols = {row[1] for row in conn.execute("PRAGMA table_info(scene_fingerprint_matches)")}
            if cols and "top_boxes_json" not in cols:
                conn.execute("ALTER TABLE scene_fingerprint_matches ADD COLUMN top_boxes_json TEXT")
            conn.execute("UPDATE schema_version SET version = 22")

        if from_version < 23:
            # top_embedding_indices_json: same index/order as
            # top_timestamps_sec/top_boxes_json (a JSON list of ints or
            # nulls) -- the specific reference embedding_index that
            # timestamp's own frame nearest-matched against, letting a
            # caller jump straight to the exact reference face responsible
            # for one specific timestamp instead of just this match's one
            # representative matched_embedding_index. Purely additive, same
            # reasoning as top_boxes_json above.
            cols = {row[1] for row in conn.execute("PRAGMA table_info(scene_fingerprint_matches)")}
            if cols and "top_embedding_indices_json" not in cols:
                conn.execute("ALTER TABLE scene_fingerprint_matches ADD COLUMN top_embedding_indices_json TEXT")
            conn.execute("UPDATE schema_version SET version = 23")

        if from_version < 24:
            # matched_embedding_index: this match's own single, overall
            # reference embedding_index (PerformerMatchResponse's own field
            # of the same name) -- was never persisted here at all, unlike
            # every per-timestamp field above. Confirmed live 2026-10-01: a
            # frequency-mode-only candidate (no per-frame cluster, so
            # top_timestamps_sec/top_embedding_indices_json are genuinely
            # empty -- see frequency_based_matching's own docstring) still
            # resolves this one field, but Face Recommendations' own
            # stored details never carried it, so that candidate showed no
            # way at all to see which reference face it was even based on.
            cols = {row[1] for row in conn.execute("PRAGMA table_info(scene_fingerprint_matches)")}
            if cols and "matched_embedding_index" not in cols:
                conn.execute("ALTER TABLE scene_fingerprint_matches ADD COLUMN matched_embedding_index INTEGER")
            conn.execute("UPDATE schema_version SET version = 24")

        if from_version < 25:
            # scene_file_signature (see its schema's comment) and linked_universal_ids_json: every stash-box id a
            # stored match's person is known under, so the plugin can find an already-tagged / in-library performer
            # through any of them when it re-reads a stored result. Both purely additive; existing rows simply have
            # no signature yet / no linked ids until re-matched.
            conn.executescript(SCENE_FILE_SIGNATURE_SCHEMA)
            cols = {row[1] for row in conn.execute("PRAGMA table_info(scene_fingerprint_matches)")}
            if cols and "linked_universal_ids_json" not in cols:
                conn.execute("ALTER TABLE scene_fingerprint_matches ADD COLUMN linked_universal_ids_json TEXT")
            conn.execute("UPDATE schema_version SET version = 25")

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """Get a database connection with row factory."""
        # 30s, not sqlite3's 5s default: startup tasks (scene file check, link repair)
        # hold write locks for several seconds, and a job submitted meanwhile used to
        # fail with "database is locked" (HTTP 500).
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ==================== Recommendations ====================

    def create_recommendation(
        self,
        type: str,
        target_type: str,
        target_id: str,
        details: dict,
        confidence: Optional[float] = None,
        source_analysis_id: Optional[int] = None,
    ) -> Optional[int]:
        """
        Create a recommendation. Returns ID if created, None if duplicate.
        """
        with self._connection() as conn:
            try:
                cursor = conn.execute(
                    """
                    INSERT INTO recommendations (
                        type, target_type, target_id, details, confidence, source_analysis_id
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (type, target_type, target_id, json.dumps(details), confidence, source_analysis_id)
                )
                return cursor.lastrowid
            except sqlite3.IntegrityError:
                # Already exists
                return None

    def update_pending_recommendation_details(
        self, type: str, target_type: str, target_id: str, details: dict, confidence: Optional[float] = None,
    ) -> bool:
        """Refresh an EXISTING recommendation's own details/confidence in
        place -- for the case create_recommendation() above just returned
        None because this exact (type, target_type, target_id) already
        exists (its UNIQUE constraint has no status component, so this
        covers pending, resolved AND dismissed alike), and the caller has
        fresher data worth updating it with (e.g. a rescan recomputing
        scene_face_match's own top_timestamp_boxes -- see that analyzer's
        own module docstring for why an already-dismissed/resolved target_id
        otherwise never gets its stored details touched again, confirmed
        live 2026-09-30: a Face Recommendations full scan silently never
        refreshed ANY already-existing row, pending or not).

        Scoped to `status = 'pending'` ONLY -- a dismissed or resolved
        recommendation already has a human decision recorded against it;
        overwriting its details afterward would rewrite what that decision
        was actually made about, which is never appropriate regardless of
        what changed upstream. A still-pending one hasn't been acted on
        yet, so refreshing it with the latest computed data before someone
        actually looks at it is exactly what a rescan should do.

        Returns whether a row was actually updated (False if no pending
        row exists for this target at all, or it's already resolved/
        dismissed -- either is just as valid a "left alone" outcome)."""
        with self._connection() as conn:
            cursor = conn.execute(
                """
                UPDATE recommendations SET details = ?, confidence = ?, updated_at = datetime('now')
                WHERE type = ? AND target_type = ? AND target_id = ? AND status = 'pending'
                """,
                (json.dumps(details), confidence, type, target_type, target_id),
            )
            return cursor.rowcount > 0

    def get_recommendation(self, rec_id: int) -> Optional[Recommendation]:
        """Get a recommendation by ID."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM recommendations WHERE id = ?", (rec_id,)
            ).fetchone()
            if row:
                return self._row_to_recommendation(row)
        return None

    def delete_recommendation(self, rec_id: int) -> bool:
        """Delete a recommendation by ID. Returns True if a row was deleted."""
        with self._connection() as conn:
            cursor = conn.execute(
                "DELETE FROM recommendations WHERE id = ?",
                (rec_id,),
            )
            return bool(cursor.rowcount)

    def get_recommendations(
        self,
        status: Optional[str] = None,
        type: Optional[str] = None,
        target_type: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Recommendation]:
        """Get recommendations with optional filtering."""
        query = "SELECT * FROM recommendations WHERE 1=1"
        params = []

        if status:
            query += " AND status = ?"
            params.append(status)
        if type:
            query += " AND type = ?"
            params.append(type)
        if target_type:
            query += " AND target_type = ?"
            params.append(target_type)

        # Dismissed/resolved items are reviewed by recency, not confidence.
        # Pending items on confidence-ranked types are sorted by confidence.
        if status in ("dismissed", "resolved"):
            query += " ORDER BY COALESCE(resolved_at, updated_at) DESC, id DESC LIMIT ? OFFSET ?"
        elif type == "scene_fingerprint_match":
            # endpoint_priority (lower = more preferred, see
            # SceneFingerprintMatchAnalyzer.run()) is sorted ahead of raw
            # confidence: when the same local scene has a high-confidence
            # candidate on more than one endpoint, the user's configured
            # preferred endpoint must win both the list view and
            # _accept_all_fingerprint_matches' bulk-accept selection (which
            # just takes whichever pending rec per scene this ordering hands
            # it first) -- not whichever endpoint happened to score a
            # fractionally higher percentage or get processed later in the
            # scan. Confirmed live 2026-11-22: a tied 100%/high-confidence
            # StashDB match lost to TPDB's because created_at DESC alone
            # broke the tie by scan order, not by configured priority.
            query += (
                " ORDER BY COALESCE(json_extract(details, '$.high_confidence'), 0) DESC, "
                "COALESCE(json_extract(details, '$.endpoint_priority'), 999) ASC, "
                "COALESCE(confidence, 0) DESC, created_at DESC, id DESC LIMIT ? OFFSET ?"
            )
        elif type == "duplicate_scenes":
            query += (
                " ORDER BY COALESCE("
                "confidence, "
                "CAST(json_extract(details, '$.confidence') AS REAL) / 100.0, "
                "0"
                ") DESC, created_at DESC, id DESC LIMIT ? OFFSET ?"
            )
        else:
            # id DESC tiebreak matters here, not just cosmetically: this
            # branch backs _load_all_recommendations' OFFSET-paginated full-
            # tab fetch (scene_face_match's grouping, among others), and
            # created_at has only 1-second resolution (datetime('now')) --
            # a batch analyzer run inserts many rows within the same
            # second, so without a unique secondary key, tied rows have no
            # guaranteed stable order across separate queries. That let two
            # consecutive full-tab fetches (e.g. before/after an unrelated
            # accept/dismiss elsewhere) hand back a different row for the
            # same OFFSET window, which surfaced as pending cards appearing
            # to shuffle or swap between renders.
            query += " ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])

        with self._connection() as conn:
            rows = conn.execute(query, params).fetchall()
            return [self._row_to_recommendation(row) for row in rows]

    def count_recommendations(self, status=None, type=None, target_type=None) -> int:
        """Count recommendations with optional filtering (for pagination totals)."""
        query = "SELECT COUNT(*) FROM recommendations WHERE 1=1"
        params = []
        if status:
            query += " AND status = ?"
            params.append(status)
        if type:
            query += " AND type = ?"
            params.append(type)
        if target_type:
            query += " AND target_type = ?"
            params.append(target_type)
        with self._connection() as conn:
            return conn.execute(query, params).fetchone()[0]

    def get_recommendation_by_target(
        self,
        type: str,
        target_type: str,
        target_id: str,
        status: Optional[str] = None,
    ) -> Optional[Recommendation]:
        """Get a recommendation by target (uses idx_rec_target index). Returns first match or None."""
        query = "SELECT * FROM recommendations WHERE type = ? AND target_type = ? AND target_id = ?"
        params: list = [type, target_type, target_id]
        if status:
            query += " AND status = ?"
            params.append(status)
        query += " LIMIT 1"

        with self._connection() as conn:
            row = conn.execute(query, params).fetchone()
            if row:
                return self._row_to_recommendation(row)
        return None

    def get_recommendation_counts(self) -> dict[str, dict[str, int]]:
        """Get counts by type and status."""
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT type, status, COUNT(*) as count FROM recommendations GROUP BY type, status"
            ).fetchall()

            counts = {}
            for row in rows:
                if row['type'] not in counts:
                    counts[row['type']] = {}
                counts[row['type']][row['status']] = row['count']
            return counts

    def resolve_recommendation(
        self,
        rec_id: int,
        action: str,
        details: Optional[dict] = None,
    ) -> bool:
        """Mark a recommendation as resolved. Returns True if updated."""
        with self._connection() as conn:
            cursor = conn.execute(
                """
                UPDATE recommendations
                SET status = 'resolved',
                    resolution_action = ?,
                    resolution_details = ?,
                    resolved_at = datetime('now'),
                    updated_at = datetime('now')
                WHERE id = ?
                """,
                (action, json.dumps(details) if details else None, rec_id)
            )
            return cursor.rowcount > 0

    def dismiss_recommendation(self, rec_id: int, reason: Optional[str] = None, permanent: bool = False) -> bool:
        """Dismiss a recommendation and add to dismissed_targets."""
        with self._connection() as conn:
            # Get the recommendation first
            row = conn.execute(
                "SELECT type, target_type, target_id FROM recommendations WHERE id = ?",
                (rec_id,)
            ).fetchone()

            if not row:
                return False

            # Mark as dismissed
            conn.execute(
                """
                UPDATE recommendations
                SET status = 'dismissed', updated_at = datetime('now')
                WHERE id = ?
                """,
                (rec_id,)
            )

            # Add to dismissed_targets to prevent re-recommendation
            try:
                conn.execute(
                    """
                    INSERT INTO dismissed_targets (type, target_type, target_id, reason, permanent)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (row['type'], row['target_type'], row['target_id'], reason, int(permanent))
                )
            except sqlite3.IntegrityError:
                pass  # Already dismissed

            return True

    def add_recommendation_target_dismissal(
        self,
        rec_id: int,
        reason: Optional[str] = None,
        permanent: bool = False,
    ) -> bool:
        """Add a recommendation's target to dismissed_targets without changing status."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT type, target_type, target_id FROM recommendations WHERE id = ?",
                (rec_id,),
            ).fetchone()

            if not row:
                return False

            try:
                conn.execute(
                    """
                    INSERT INTO dismissed_targets (type, target_type, target_id, reason, permanent)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (row['type'], row['target_type'], row['target_id'], reason, int(permanent))
                )
            except sqlite3.IntegrityError:
                pass

            return True

    def batch_dismiss_by_type(self, rec_type: str, permanent: bool = False, reason: Optional[str] = None) -> int:
        """Dismiss all pending recommendations of a given type. Returns count dismissed."""
        with self._connection() as conn:
            # Get all pending recs of this type
            rows = conn.execute(
                "SELECT id, type, target_type, target_id FROM recommendations WHERE type = ? AND status = 'pending'",
                (rec_type,)
            ).fetchall()

            if not rows:
                return 0

            rec_ids = [row['id'] for row in rows]

            # Mark all as dismissed
            conn.execute(
                f"UPDATE recommendations SET status = 'dismissed', updated_at = datetime('now') WHERE id IN ({','.join('?' * len(rec_ids))})",
                rec_ids
            )

            # Add to dismissed_targets
            for row in rows:
                try:
                    conn.execute(
                        "INSERT INTO dismissed_targets (type, target_type, target_id, reason, permanent) VALUES (?, ?, ?, ?, ?)",
                        (row['type'], row['target_type'], row['target_id'], reason, int(permanent))
                    )
                except sqlite3.IntegrityError:
                    pass  # Already dismissed

            if rec_type == DUPLICATE_SCENES_TYPE:
                self._record_scene_pair_closure(
                    conn, self._scene_pairs_of(rows), reason, permanent
                )

            return len(rec_ids)

    # ==================== Duplicate-scene dismissals ====================
    #
    # A duplicate_scenes recommendation is one scene PAIR, keyed "<a>:<b>" (a < b). Dismissing it means
    # "these two scenes do not match" -- a manual verdict that must stand no matter how the scores move later
    # (a database update that identifies performers better, a changed threshold, new phash/stash-box data).
    #
    # Recording only the pairs that happened to be on screen leaves a hole: a pair that scored just under
    # the threshold when a group was dismissed has no recommendation row and so no dismissal, and surfaces
    # as "new" the day its score crosses the line. So whenever duplicate scenes are dismissed together
    # (one group, several selected groups, "Dismiss All") the verdict is extended to every pair among the
    # scenes they connect. This is specific to duplicate_scenes: face-match recommendations are meant to
    # resurface when new faces are identified and keep their per-target behaviour.

    @staticmethod
    def _scene_pairs_of(rows) -> list[tuple[int, int]]:
        """(a, b) scene ids of duplicate_scenes recommendation rows; malformed targets are ignored."""
        pairs = []
        for row in rows:
            if row['type'] != DUPLICATE_SCENES_TYPE:
                continue
            try:
                a, b = (int(part) for part in str(row['target_id']).split(":"))
            except ValueError:
                continue
            pairs.append((a, b))
        return pairs

    @staticmethod
    def _scene_pair_closure(pairs) -> set[str]:
        """Every pair key "<a>:<b>" among the scenes of each connected component of `pairs`.

        Dismissed groups overlap and chain (A with B, C; B with A, D...), so components -- not single
        groups -- are the unit: scenes reviewed and dismissed together are mutually "not duplicates"."""
        parent: dict[int, int] = {}

        def find(x: int) -> int:
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for a, b in pairs:
            parent[find(a)] = find(b)
        components: dict[int, list[int]] = {}
        for scene in list(parent):
            components.setdefault(find(scene), []).append(scene)
        keys = set()
        for members in components.values():
            members.sort()
            for i, a in enumerate(members):
                for b in members[i + 1:]:
                    keys.add(f"{a}:{b}")
        return keys

    def _record_scene_pair_closure(
        self, conn: sqlite3.Connection, pairs, reason: Optional[str], permanent: bool,
    ) -> int:
        """Record a dismissal for every pair among the scenes of `pairs` that has no recommendation row yet.

        A pair that already has a row keeps it: pending ones stay visible for the user to judge, dismissed
        and resolved ones are already settled. Returns the number of dismissals recorded."""
        keys = self._scene_pair_closure(pairs)
        if not keys:
            return 0
        known = {
            r[0] for r in conn.execute(
                "SELECT target_id FROM recommendations WHERE type = ? AND target_type = 'scene'",
                (DUPLICATE_SCENES_TYPE,),
            )
        }
        recorded = 0
        for key in sorted(keys - known):
            recorded += conn.execute(
                "INSERT OR IGNORE INTO dismissed_targets (type, target_type, target_id, reason, permanent) "
                "VALUES (?, 'scene', ?, ?, ?)",
                (DUPLICATE_SCENES_TYPE, key, reason, int(permanent)),
            ).rowcount
        return recorded

    def dismiss_duplicate_scene_group(
        self, rec_ids: list[int], reason: Optional[str] = None, permanent: bool = False,
    ) -> dict:
        """Dismiss duplicate_scenes recommendations reviewed together (one group, or several selected groups)
        AND record the same verdict for every other pair among their scenes -- see the section note above.

        Returns {"dismissed_count": recommendations dismissed, "extra_pairs_recorded": dismissals recorded
        for pairs that had no recommendation row}."""
        if not rec_ids:
            return {"dismissed_count": 0, "extra_pairs_recorded": 0}
        with self._connection() as conn:
            rows = conn.execute(
                f"SELECT id, type, target_type, target_id FROM recommendations WHERE id IN ({','.join('?' * len(rec_ids))})",
                list(rec_ids),
            ).fetchall()
            for row in rows:
                conn.execute(
                    "UPDATE recommendations SET status = 'dismissed', updated_at = datetime('now') WHERE id = ?",
                    (row['id'],),
                )
                conn.execute(
                    "INSERT OR IGNORE INTO dismissed_targets (type, target_type, target_id, reason, permanent) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (row['type'], row['target_type'], row['target_id'], reason, int(permanent)),
                )
            extra = self._record_scene_pair_closure(conn, self._scene_pairs_of(rows), reason, permanent)
        return {"dismissed_count": len(rows), "extra_pairs_recorded": extra}

    def backfill_duplicate_scene_dismissals(
        self, dry_run: bool = True, reason: str = "Group dismissal (backfilled)",
    ) -> dict:
        """One-time repair for dismissals made before group dismissals extended their verdict.

        Two scenes that were each dismissed against the same third scene were reviewed in that scene's
        group, so the pair between them is dismissed too: a pending recommendation for it is dismissed,
        and a pair with no row at all gets a dismissal so it can never surface. Pairs with a resolved
        recommendation are left alone. `dry_run` only counts. Returns the counts.

        Only the user's own dismissals decide which scenes were reviewed together: the rows this method
        writes (recognised by `reason`) are ignored when working that out, so running it again changes
        nothing instead of widening the set step by step."""
        with self._connection() as conn:
            neighbours: dict[int, set[int]] = {}
            dismissed_keys = set()
            for r in conn.execute(
                "SELECT target_id, reason FROM dismissed_targets WHERE type = ? AND target_type = 'scene'",
                (DUPLICATE_SCENES_TYPE,),
            ):
                dismissed_keys.add(r[0])
                if r[1] == reason:
                    continue   # written by an earlier run of this backfill, not a review decision
                try:
                    a, b = (int(p) for p in r[0].split(":"))
                except ValueError:
                    continue
                neighbours.setdefault(a, set()).add(b)
                neighbours.setdefault(b, set()).add(a)

            wanted = set()
            for scenes in neighbours.values():
                ordered = sorted(scenes)
                for i, a in enumerate(ordered):
                    for b in ordered[i + 1:]:
                        wanted.add(f"{a}:{b}")
            wanted -= dismissed_keys

            status_of = {
                r[0]: (r[1], r[2]) for r in conn.execute(
                    "SELECT target_id, status, id FROM recommendations WHERE type = ? AND target_type = 'scene'",
                    (DUPLICATE_SCENES_TYPE,),
                )
            }
            pending = {k: status_of[k][1] for k in wanted if k in status_of and status_of[k][0] == 'pending'}
            without_row = {k for k in wanted if k not in status_of}
            counts = {
                "dismissed_pairs": len(dismissed_keys),
                "pairs_to_dismiss": len(wanted),
                "pending_recommendations": len(pending),
                "pairs_without_recommendation": len(without_row),
                "pairs_left_alone": len(wanted) - len(pending) - len(without_row),
                "applied": False,
            }
            if dry_run:
                return counts

            for key, rec_id in pending.items():
                conn.execute(
                    "UPDATE recommendations SET status = 'dismissed', updated_at = datetime('now') WHERE id = ?",
                    (rec_id,),
                )
            for key in sorted(set(pending) | without_row):
                conn.execute(
                    "INSERT OR IGNORE INTO dismissed_targets (type, target_type, target_id, reason, permanent) "
                    "VALUES (?, 'scene', ?, ?, 0)",
                    (DUPLICATE_SCENES_TYPE, key, reason),
                )
            counts["applied"] = True
            return counts

    def get_scene_face_match_performer_counts(self, limit: int = 20, offset: int = 0) -> list[dict]:
        """Top performers by pending scene_face_match candidate count --
        for the "Custom Bulk Dismiss" tool (a performer with poor/generic
        embedding data can match a large number of scenes incorrectly;
        dismissing each one individually doesn't scale). universal_id is
        the same identity key used throughout this codebase (matching.py,
        settings.py's prefer_western_names); rows with no universal_id
        (shouldn't happen in practice -- scene_face_match's own
        _make_details always sets it) are excluded rather than lumped
        into one misleading "unknown" bucket.

        `offset` pages through the list; ties on count are ordered by
        name then universal_id so consecutive pages never repeat or skip a
        performer."""
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT
                    json_extract(details, '$.universal_id') AS universal_id,
                    json_extract(details, '$.name') AS name,
                    COUNT(*) AS count
                FROM recommendations
                WHERE type = 'scene_face_match' AND status = 'pending'
                    AND json_extract(details, '$.universal_id') IS NOT NULL
                GROUP BY universal_id
                ORDER BY count DESC, name, universal_id
                LIMIT ? OFFSET ?
                """,
                (limit, offset)
            ).fetchall()
            return [dict(r) for r in rows]

    def count_scene_face_match_performers(self) -> int:
        """Number of performers with at least one pending scene_face_match
        candidate -- the page count behind get_scene_face_match_performer_counts."""
        with self._connection() as conn:
            return conn.execute(
                """
                SELECT COUNT(DISTINCT json_extract(details, '$.universal_id'))
                FROM recommendations
                WHERE type = 'scene_face_match' AND status = 'pending'
                    AND json_extract(details, '$.universal_id') IS NOT NULL
                """
            ).fetchone()[0]

    def batch_dismiss_scene_face_match_by_performers(
        self, universal_ids: list[str], reason: Optional[str] = None,
    ) -> int:
        """Dismiss every pending scene_face_match candidate for the given
        performers (by universal_id), across every scene -- the bulk
        counterpart to dismiss_scene_face_match (one candidate at a time).
        Same shape as batch_dismiss_by_type: bulk status UPDATE, then a
        dismissed_targets row per dismissed recommendation so a future
        scan skips these exact (scene, performer) pairs too, same as
        every other dismiss path. Returns the count dismissed."""
        if not universal_ids:
            return 0
        with self._connection() as conn:
            placeholders = ",".join("?" * len(universal_ids))
            rows = conn.execute(
                f"""
                SELECT id, type, target_type, target_id FROM recommendations
                WHERE type = 'scene_face_match' AND status = 'pending'
                    AND json_extract(details, '$.universal_id') IN ({placeholders})
                """,
                universal_ids,
            ).fetchall()

            if not rows:
                return 0

            rec_ids = [row["id"] for row in rows]
            conn.execute(
                f"UPDATE recommendations SET status = 'dismissed', updated_at = datetime('now') "
                f"WHERE id IN ({','.join('?' * len(rec_ids))})",
                rec_ids,
            )

            for row in rows:
                try:
                    conn.execute(
                        "INSERT INTO dismissed_targets (type, target_type, target_id, reason, permanent) VALUES (?, ?, ?, ?, ?)",
                        (row["type"], row["target_type"], row["target_id"], reason, 0),
                    )
                except sqlite3.IntegrityError:
                    pass  # Already dismissed

            return len(rec_ids)

    def delete_pending_recommendations_by_type(self, rec_type: str) -> int:
        """Delete all pending recommendations for a type. Returns deleted row count."""
        with self._connection() as conn:
            cursor = conn.execute(
                "DELETE FROM recommendations WHERE type = ? AND status = 'pending'",
                (rec_type,),
            )
            return cursor.rowcount or 0

    def dismiss_pending_scene_fingerprint_for_scene(
        self,
        scene_id: str,
        reason: Optional[str] = None,
        exclude_rec_id: Optional[int] = None,
    ) -> list[int]:
        """
        Dismiss pending scene_fingerprint_match recommendations for one local scene.

        Matches by target_id prefix: "<scene_id>|...".
        Returns the ids of the recommendations dismissed -- the caller needs
        these (not just a count) to tell an API client which *other*
        recommendations silently changed status as a side effect of this
        call, so a client-side list cache can drop them too instead of
        going on showing them as pending until some unrelated full refetch.
        """
        scene_prefix = f"{str(scene_id)}|%"

        with self._connection() as conn:
            query = (
                "SELECT id, type, target_type, target_id "
                "FROM recommendations "
                "WHERE type = 'scene_fingerprint_match' "
                "AND target_type = 'scene' "
                "AND status = 'pending' "
                "AND target_id LIKE ?"
            )
            params: list[Any] = [scene_prefix]
            if exclude_rec_id is not None:
                query += " AND id != ?"
                params.append(exclude_rec_id)

            rows = conn.execute(query, params).fetchall()
            if not rows:
                return []

            rec_ids = [row["id"] for row in rows]
            conn.execute(
                f"UPDATE recommendations SET status = 'dismissed', updated_at = datetime('now') WHERE id IN ({','.join('?' * len(rec_ids))})",
                rec_ids,
            )

            # Keep dismissed_targets in sync with normal dismiss behavior.
            for row in rows:
                try:
                    conn.execute(
                        "INSERT INTO dismissed_targets (type, target_type, target_id, reason, permanent) VALUES (?, ?, ?, ?, ?)",
                        (row["type"], row["target_type"], row["target_id"], reason, 0),
                    )
                except sqlite3.IntegrityError:
                    pass

            return rec_ids

    def dismiss_pending_scene_face_match_for_scene(
        self,
        scene_id: str,
        reason: Optional[str] = None,
        exclude_rec_ids: Optional[list[int]] = None,
    ) -> int:
        """
        Dismiss pending scene_face_match recommendations for one local scene.

        Matches by target_id prefix: "<scene_id>|...". Like
        dismiss_pending_scene_fingerprint_for_scene, but takes a list of ids
        to exclude (not just one) -- needed for "accept selected candidates,
        dismiss the rest of this scene's pending candidates" in one call.
        Returns number of recommendations dismissed.
        """
        scene_prefix = f"{str(scene_id)}|%"
        exclude_ids = [int(i) for i in (exclude_rec_ids or [])]

        with self._connection() as conn:
            query = (
                "SELECT id, type, target_type, target_id "
                "FROM recommendations "
                "WHERE type = 'scene_face_match' "
                "AND target_type = 'scene' "
                "AND status = 'pending' "
                "AND target_id LIKE ?"
            )
            params: list[Any] = [scene_prefix]
            if exclude_ids:
                query += f" AND id NOT IN ({','.join('?' * len(exclude_ids))})"
                params.extend(exclude_ids)

            rows = conn.execute(query, params).fetchall()
            if not rows:
                return 0

            rec_ids = [row["id"] for row in rows]
            conn.execute(
                f"UPDATE recommendations SET status = 'dismissed', updated_at = datetime('now') WHERE id IN ({','.join('?' * len(rec_ids))})",
                rec_ids,
            )

            for row in rows:
                try:
                    conn.execute(
                        "INSERT INTO dismissed_targets (type, target_type, target_id, reason, permanent) VALUES (?, ?, ?, ?, ?)",
                        (row["type"], row["target_type"], row["target_id"], reason, 0),
                    )
                except sqlite3.IntegrityError:
                    pass

            return len(rec_ids)

    def delete_pending_scene_fingerprint_for_scene(
        self,
        scene_id: str,
        exclude_rec_id: Optional[int] = None,
    ) -> int:
        """
        Delete pending scene_fingerprint_match recommendations for one local scene.

        Matches by target_id prefix: "<scene_id>|...".
        Returns number of deleted recommendations.
        """
        scene_prefix = f"{str(scene_id)}|%"

        with self._connection() as conn:
            query = (
                "DELETE FROM recommendations "
                "WHERE type = 'scene_fingerprint_match' "
                "AND target_type = 'scene' "
                "AND status = 'pending' "
                "AND target_id LIKE ?"
            )
            params: list[Any] = [scene_prefix]
            if exclude_rec_id is not None:
                query += " AND id != ?"
                params.append(exclude_rec_id)

            cursor = conn.execute(query, params)
            return cursor.rowcount or 0

    def delete_pending_duplicate_scene_recommendations_for_scene(
        self,
        scene_id: str,
    ) -> int:
        """
        Delete pending duplicate-scene recommendations involving a local scene.

        Covers:
        - duplicate_scene_files where target_id == scene_id
        - duplicate_scenes where target_id encodes "<scene_a_id>:<scene_b_id>"
          and legacy/details-based rows via details.scene_a_id/scene_b_id
        """
        scene_id_str = str(scene_id).strip()
        if not scene_id_str:
            return 0

        with self._connection() as conn:
            cursor = conn.execute(
                """
                DELETE FROM recommendations
                WHERE status = 'pending'
                  AND (
                    (
                      type = 'duplicate_scene_files'
                      AND target_type = 'scene'
                      AND target_id = ?
                    )
                    OR
                    (
                      type = 'duplicate_scenes'
                      AND target_type = 'scene'
                      AND (
                        target_id LIKE ?
                        OR target_id LIKE ?
                        OR CAST(json_extract(details, '$.scene_a_id') AS TEXT) = ?
                        OR CAST(json_extract(details, '$.scene_b_id') AS TEXT) = ?
                      )
                    )
                  )
                """,
                (
                    scene_id_str,
                    f"{scene_id_str}:%",
                    f"%:{scene_id_str}",
                    scene_id_str,
                    scene_id_str,
                ),
            )
            return cursor.rowcount or 0

    def is_dismissed(self, type: str, target_type: str, target_id: str) -> bool:
        """Check if a target has been dismissed."""
        with self._connection() as conn:
            row = conn.execute(
                """
                SELECT 1 FROM dismissed_targets
                WHERE type = ? AND target_type = ? AND target_id = ?
                """,
                (type, target_type, target_id)
            ).fetchone()
            return row is not None

    def is_permanently_dismissed(self, type: str, target_type: str, target_id: str) -> bool:
        """Check if a target has been permanently dismissed."""
        with self._connection() as conn:
            row = conn.execute(
                """
                SELECT 1 FROM dismissed_targets
                WHERE type = ? AND target_type = ? AND target_id = ? AND permanent = 1
                """,
                (type, target_type, target_id)
            ).fetchone()
            return row is not None

    def undismiss(self, type: str, target_type: str, target_id: str):
        """Remove soft dismissals for a target (does not remove permanent dismissals)."""
        with self._connection() as conn:
            conn.execute(
                """
                DELETE FROM dismissed_targets
                WHERE type = ? AND target_type = ? AND target_id = ? AND permanent = 0
                """,
                (type, target_type, target_id)
            )

    def update_recommendation_details(self, rec_id: int, details: dict) -> bool:
        """Update details on a pending recommendation. Returns True if updated."""
        with self._connection() as conn:
            cursor = conn.execute(
                """
                UPDATE recommendations
                SET details = ?, updated_at = datetime('now')
                WHERE id = ? AND status = 'pending'
                """,
                (json.dumps(details), rec_id)
            )
            return cursor.rowcount > 0

    def reopen_recommendation(self, rec_id: int, details: dict) -> bool:
        """Reopen a dismissed recommendation with new details. Returns True if updated."""
        with self._connection() as conn:
            cursor = conn.execute(
                """
                UPDATE recommendations
                SET status = 'pending', details = ?,
                    resolution_action = NULL, resolution_details = NULL,
                    resolved_at = NULL, updated_at = datetime('now')
                WHERE id = ? AND status = 'dismissed'
                """,
                (json.dumps(details), rec_id)
            )
            return cursor.rowcount > 0

    def _row_to_recommendation(self, row: sqlite3.Row) -> Recommendation:
        """Convert a database row to a Recommendation object."""
        return Recommendation(
            id=row['id'],
            type=row['type'],
            status=row['status'],
            target_type=row['target_type'],
            target_id=row['target_id'],
            details=json.loads(row['details']),
            resolution_action=row['resolution_action'],
            resolution_details=json.loads(row['resolution_details']) if row['resolution_details'] else None,
            resolved_at=row['resolved_at'],
            confidence=row['confidence'],
            source_analysis_id=row['source_analysis_id'],
            created_at=row['created_at'],
            updated_at=row['updated_at'],
        )

    # ==================== Analysis Runs ====================

    def start_analysis_run(self, type: str, items_total: Optional[int] = None) -> int:
        """Start a new analysis run. Returns run ID."""
        with self._connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO analysis_runs (type, status, started_at, items_total)
                VALUES (?, 'running', datetime('now'), ?)
                """,
                (type, items_total)
            )
            return cursor.lastrowid

    def update_analysis_progress(
        self,
        run_id: int,
        items_processed: int,
        recommendations_created: int,
        cursor: Optional[str] = None,
    ):
        """Update analysis run progress."""
        with self._connection() as conn:
            conn.execute(
                """
                UPDATE analysis_runs
                SET items_processed = ?, recommendations_created = ?, cursor = ?
                WHERE id = ?
                """,
                (items_processed, recommendations_created, cursor, run_id)
            )

    def fail_stale_analysis_runs(self) -> int:
        """Mark any 'running' analysis runs as failed (e.g. after sidecar restart). Returns count."""
        with self._connection() as conn:
            cursor = conn.execute(
                """
                UPDATE analysis_runs
                SET status = 'failed', completed_at = datetime('now'),
                    error_message = 'Sidecar restarted while analysis was running'
                WHERE status = 'running'
                """
            )
            return cursor.rowcount

    def update_analysis_items_total(self, run_id: int, items_total: int):
        """Update the total items count for an analysis run."""
        with self._connection() as conn:
            conn.execute(
                "UPDATE analysis_runs SET items_total = ? WHERE id = ?",
                (items_total, run_id)
            )

    def complete_analysis_run(self, run_id: int, recommendations_created: int):
        """Mark an analysis run as completed."""
        with self._connection() as conn:
            conn.execute(
                """
                UPDATE analysis_runs
                SET status = 'completed', completed_at = datetime('now'), recommendations_created = ?
                WHERE id = ?
                """,
                (recommendations_created, run_id)
            )

    def fail_analysis_run(self, run_id: int, error_message: str):
        """Mark an analysis run as failed."""
        with self._connection() as conn:
            conn.execute(
                """
                UPDATE analysis_runs
                SET status = 'failed', completed_at = datetime('now'), error_message = ?
                WHERE id = ?
                """,
                (error_message, run_id)
            )

    def get_analysis_run(self, run_id: int) -> Optional[AnalysisRun]:
        """Get an analysis run by ID."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM analysis_runs WHERE id = ?", (run_id,)
            ).fetchone()
            if row:
                return AnalysisRun(**dict(row))
        return None

    def get_recent_analysis_runs(self, type: Optional[str] = None, limit: int = 20) -> list[AnalysisRun]:
        """Get recent analysis runs."""
        query = "SELECT * FROM analysis_runs"
        params = []

        if type:
            query += " WHERE type = ?"
            params.append(type)

        query += " ORDER BY started_at DESC LIMIT ?"
        params.append(limit)

        with self._connection() as conn:
            rows = conn.execute(query, params).fetchall()
            return [AnalysisRun(**dict(row)) for row in rows]

    # ==================== Settings ====================

    def get_settings(self, type: str) -> Optional[RecommendationSettings]:
        """Get settings for a recommendation type."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM recommendation_settings WHERE type = ?", (type,)
            ).fetchone()
            if row:
                return RecommendationSettings(
                    type=row['type'],
                    enabled=bool(row['enabled']),
                    auto_dismiss_threshold=row['auto_dismiss_threshold'],
                    notify=bool(row['notify']),
                    interval_hours=row['interval_hours'],
                    last_run_at=row['last_run_at'],
                    next_run_at=row['next_run_at'],
                    config=json.loads(row['config']) if row['config'] else None,
                )
        return None

    def get_all_settings(self) -> list[RecommendationSettings]:
        """Get all recommendation settings."""
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM recommendation_settings").fetchall()
            return [
                RecommendationSettings(
                    type=row['type'],
                    enabled=bool(row['enabled']),
                    auto_dismiss_threshold=row['auto_dismiss_threshold'],
                    notify=bool(row['notify']),
                    interval_hours=row['interval_hours'],
                    last_run_at=row['last_run_at'],
                    next_run_at=row['next_run_at'],
                    config=json.loads(row['config']) if row['config'] else None,
                )
                for row in rows
            ]

    def upsert_settings(
        self,
        type: str,
        enabled: Optional[bool] = None,
        auto_dismiss_threshold: Optional[float] = None,
        notify: Optional[bool] = None,
        interval_hours: Optional[int] = None,
        config: Optional[dict] = None,
    ):
        """Create or update settings for a recommendation type."""
        with self._connection() as conn:
            # Check if exists
            existing = conn.execute(
                "SELECT 1 FROM recommendation_settings WHERE type = ?", (type,)
            ).fetchone()

            if existing:
                updates = []
                params = []
                if enabled is not None:
                    updates.append("enabled = ?")
                    params.append(int(enabled))
                if auto_dismiss_threshold is not None:
                    updates.append("auto_dismiss_threshold = ?")
                    params.append(auto_dismiss_threshold)
                if notify is not None:
                    updates.append("notify = ?")
                    params.append(int(notify))
                if interval_hours is not None:
                    updates.append("interval_hours = ?")
                    params.append(interval_hours)
                if config is not None:
                    updates.append("config = ?")
                    params.append(json.dumps(config))

                if updates:
                    params.append(type)
                    conn.execute(
                        f"UPDATE recommendation_settings SET {', '.join(updates)} WHERE type = ?",
                        params
                    )
            else:
                conn.execute(
                    """
                    INSERT INTO recommendation_settings (type, enabled, auto_dismiss_threshold, notify, interval_hours, config)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (type, int(enabled) if enabled is not None else 1,
                     auto_dismiss_threshold, int(notify) if notify is not None else 1,
                     interval_hours, json.dumps(config) if config else None)
                )

    # ==================== Watermarks ====================

    def get_watermark(self, type: str) -> Optional[dict]:
        """Get analysis watermark for incremental runs."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM analysis_watermarks WHERE type = ?", (type,)
            ).fetchone()
            if row:
                return dict(row)
        return None

    def set_watermark(
        self,
        type: str,
        last_cursor: Optional[str] = None,
        last_stash_updated_at: Optional[str] = None,
        logic_version: Optional[int] = None,
    ):
        """Update analysis watermark."""
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO analysis_watermarks (type, last_completed_at, last_cursor, last_stash_updated_at, logic_version)
                VALUES (?, datetime('now'), ?, ?, COALESCE(?, 1))
                ON CONFLICT(type) DO UPDATE SET
                    last_completed_at = datetime('now'),
                    last_cursor = COALESCE(?, last_cursor),
                    last_stash_updated_at = COALESCE(?, last_stash_updated_at),
                    logic_version = COALESCE(?, logic_version)
                """,
                (type, last_cursor, last_stash_updated_at, logic_version,
                 last_cursor, last_stash_updated_at, logic_version)
            )

    def delete_watermark(self, type: str):
        """Delete a watermark entry."""
        with self._connection() as conn:
            conn.execute(
                "DELETE FROM analysis_watermarks WHERE type = ?", (type,)
            )

    # ==================== Upstream Snapshots ====================

    def upsert_upstream_snapshot(
        self,
        entity_type: str,
        local_entity_id: str,
        endpoint: str,
        stash_box_id: str,
        upstream_data: dict,
        upstream_updated_at: str,
    ) -> int:
        """
        Create or update an upstream snapshot. Returns the snapshot ID.
        Uses upsert on the unique constraint (entity_type, endpoint, stash_box_id).
        """
        with self._connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO upstream_snapshots (
                    entity_type, local_entity_id, endpoint, stash_box_id,
                    upstream_data, upstream_updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(entity_type, endpoint, stash_box_id) DO UPDATE SET
                    local_entity_id = excluded.local_entity_id,
                    upstream_data = excluded.upstream_data,
                    upstream_updated_at = excluded.upstream_updated_at,
                    fetched_at = datetime('now')
                RETURNING id
                """,
                (entity_type, local_entity_id, endpoint, stash_box_id,
                 json.dumps(upstream_data), upstream_updated_at)
            )
            return cursor.fetchone()[0]

    def get_upstream_snapshot(
        self,
        entity_type: str,
        endpoint: str,
        stash_box_id: str,
    ) -> Optional[dict]:
        """Get an upstream snapshot by its unique key. Returns dict with parsed upstream_data, or None."""
        with self._connection() as conn:
            row = conn.execute(
                """
                SELECT * FROM upstream_snapshots
                WHERE entity_type = ? AND endpoint = ? AND stash_box_id = ?
                """,
                (entity_type, endpoint, stash_box_id)
            ).fetchone()
            if row:
                result = dict(row)
                result["upstream_data"] = json.loads(result["upstream_data"])
                return result
        return None

    def delete_snapshots_for_endpoint(self, entity_type: str, endpoint: str) -> int:
        """Delete all upstream snapshots for an entity type + endpoint. Returns count deleted."""
        with self._connection() as conn:
            cursor = conn.execute(
                "DELETE FROM upstream_snapshots WHERE entity_type = ? AND endpoint = ?",
                (entity_type, endpoint)
            )
            return cursor.rowcount

    # ==================== Upstream Field Config ====================

    def get_enabled_fields(self, endpoint: str, entity_type: str) -> Optional[set[str]]:
        """
        Get the set of enabled field names for an endpoint/entity_type.
        Returns None if no config exists (caller should use defaults).
        """
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT field_name, enabled FROM upstream_field_config
                WHERE endpoint = ? AND entity_type = ?
                """,
                (endpoint, entity_type)
            ).fetchall()
            if not rows:
                return None
            return {row["field_name"] for row in rows if row["enabled"]}

    def set_field_config(self, endpoint: str, entity_type: str, field_configs: dict[str, bool]):
        """
        Set field monitoring configuration for an endpoint/entity_type.
        Replaces all existing config for this endpoint/entity_type.
        field_configs maps field_name -> enabled bool.
        """
        with self._connection() as conn:
            # Delete existing config for this endpoint/entity_type
            conn.execute(
                """
                DELETE FROM upstream_field_config
                WHERE endpoint = ? AND entity_type = ?
                """,
                (endpoint, entity_type)
            )
            # Insert new config rows
            for field_name, enabled in field_configs.items():
                conn.execute(
                    """
                    INSERT INTO upstream_field_config (endpoint, entity_type, field_name, enabled)
                    VALUES (?, ?, ?, ?)
                    """,
                    (endpoint, entity_type, field_name, int(enabled))
                )

    # ==================== User Settings ====================

    def get_user_setting(self, key: str) -> Optional[Any]:
        """Get a user setting by key. Returns the parsed JSON value, or None if not found."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT value FROM user_settings WHERE key = ?", (key,)
            ).fetchone()
            if row:
                val = row["value"]
                # SQLite NUMERIC affinity may auto-convert JSON numbers from
                # str to int/float. Return those directly; parse strings as JSON.
                if not isinstance(val, str):
                    return val
                return json.loads(val)
        return None

    def set_user_setting(self, key: str, value: Any):
        """Set a user setting. Creates or updates."""
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO user_settings (key, value, updated_at)
                VALUES (?, ?, datetime('now'))
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = datetime('now')
                """,
                (key, json.dumps(value))
            )

    def get_all_user_settings(self) -> dict[str, Any]:
        """Get all user settings as a dict."""
        with self._connection() as conn:
            rows = conn.execute("SELECT key, value FROM user_settings").fetchall()
            result = {}
            for row in rows:
                val = row["value"]
                result[row["key"]] = val if not isinstance(val, str) else json.loads(val)
            return result

    def delete_user_setting(self, key: str):
        """Delete a user setting by key."""
        with self._connection() as conn:
            conn.execute("DELETE FROM user_settings WHERE key = ?", (key,))

    # ==================== Endpoint Priorities ====================

    def get_endpoint_priorities(self) -> list[str]:
        """Get the ordered list of endpoint URLs, highest priority first.

        Returns empty list if no priorities are configured.
        """
        result = self.get_user_setting("endpoint_priorities")
        if isinstance(result, list):
            return result
        return []

    def set_endpoint_priorities(self, endpoints: list[str]):
        """Set the endpoint priority order. Index 0 = highest priority."""
        self.set_user_setting("endpoint_priorities", endpoints)

    # ==================== Disabled Endpoints ====================

    def get_disabled_endpoints(self) -> list[str]:
        """Get the list of disabled endpoint URLs."""
        result = self.get_user_setting("disabled_endpoints")
        if isinstance(result, list):
            return result
        return []

    def set_disabled_endpoints(self, endpoints: list[str]):
        """Set the list of disabled endpoint URLs."""
        self.set_user_setting("disabled_endpoints", endpoints)

    def is_endpoint_enabled(self, endpoint: str) -> bool:
        """Check if an endpoint is enabled (not in disabled list)."""
        return endpoint not in self.get_disabled_endpoints()

    # ==================== Scene Fingerprints ====================

    def create_scene_fingerprint(
        self,
        stash_scene_id: int,
        total_faces: int,
        frames_analyzed: int,
        fingerprint_status: str = "pending",
        db_version: Optional[str] = None,
        used_sprite: bool = False,
    ) -> int:
        """
        Create or update a scene fingerprint. Returns the fingerprint ID.
        Uses upsert - if fingerprint exists for scene, updates it.

        Args:
            stash_scene_id: The Stash scene ID
            total_faces: Total faces detected in the scene
            frames_analyzed: Number of frames analyzed
            fingerprint_status: Status ('pending', 'complete', 'error')
            db_version: Face recognition DB version used for this fingerprint
            used_sprite: Whether the identify producing this data included
                sprite-tile detection. Callers doing a pre-emptive "error"
                status write (see fingerprint_generator.py's _mark_scene_started)
                should leave this at the default -- it only matters once a
                fingerprint_status='complete' save reflects what actually ran.
        """
        with self._connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO scene_fingerprints (stash_scene_id, total_faces, frames_analyzed, fingerprint_status, db_version, used_sprite)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(stash_scene_id) DO UPDATE SET
                    total_faces = excluded.total_faces,
                    frames_analyzed = excluded.frames_analyzed,
                    fingerprint_status = excluded.fingerprint_status,
                    db_version = excluded.db_version,
                    used_sprite = excluded.used_sprite,
                    updated_at = datetime('now')
                RETURNING id
                """,
                (stash_scene_id, total_faces, frames_analyzed, fingerprint_status, db_version, int(used_sprite))
            )
            return cursor.fetchone()[0]

    def get_scene_fingerprint(self, stash_scene_id: int) -> Optional[dict]:
        """Get a scene fingerprint by stash scene ID."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM scene_fingerprints WHERE stash_scene_id = ?",
                (stash_scene_id,)
            ).fetchone()
            if row:
                return dict(row)
        return None

    def get_all_scene_fingerprints(self, status: Optional[str] = None) -> list[dict]:
        """Get all scene fingerprints, optionally filtered by status."""
        with self._connection() as conn:
            if status is not None:
                rows = conn.execute(
                    "SELECT * FROM scene_fingerprints WHERE fingerprint_status = ?",
                    (status,)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM scene_fingerprints").fetchall()
            return [dict(row) for row in rows]

    def replace_fingerprint_matches(self, fingerprint_id: int, matches: list[dict]) -> None:
        """Clear and bulk-insert the full candidate match list for a scene
        fingerprint -- every entry of every detected person's all_matches,
        not just the best one. Replaces the old add_fingerprint_face (which
        stored one best-match-only row per performer).

        Each dict in `matches`: person_id, frame_count, match_rank,
        is_best_match (bool), universal_id, stashdb_id, name, confidence,
        distance, country, image_url, endpoint, already_tagged (bool),
        local_performer_id, source, catalogue_url, profile_url,
        top_timestamps_sec (list[float], stored as JSON), original_name
        (set only when prefer_western_names swapped the stored name),
        top_timestamp_boxes (same length/order as top_timestamps_sec, each
        entry a {x,y,width,height,confidence} dict or None -- see
        aggregate_matches' own docstring in scene_matcher.py -- stored as
        JSON in top_boxes_json), top_timestamp_embedding_indices (same
        length/order too, each entry an int reference embedding_index or
        None -- stored as JSON in top_embedding_indices_json),
        matched_embedding_index (this match's own single, overall
        reference embedding_index -- the only one a frequency-mode-only
        match, with no per-timestamp data at all, ever resolves),
        linked_universal_ids (list of "<domain>:<id>", stored as JSON).
        """
        with self._connection() as conn:
            conn.execute("DELETE FROM scene_fingerprint_matches WHERE fingerprint_id = ?", (fingerprint_id,))
            conn.executemany(
                """
                INSERT INTO scene_fingerprint_matches (
                    fingerprint_id, person_id, frame_count, match_rank, is_best_match,
                    universal_id, stashdb_id, name, confidence, distance, country,
                    image_url, endpoint, already_tagged, local_performer_id,
                    source, catalogue_url, profile_url, top_timestamps_sec, original_name,
                    top_boxes_json, top_embedding_indices_json, matched_embedding_index, linked_universal_ids_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        fingerprint_id, m["person_id"], m["frame_count"], m["match_rank"],
                        int(bool(m["is_best_match"])), m["universal_id"], m.get("stashdb_id"),
                        m.get("name"), m.get("confidence"), m.get("distance"), m.get("country"),
                        m.get("image_url"), m.get("endpoint"), int(bool(m.get("already_tagged"))),
                        m.get("local_performer_id"), m.get("source"), m.get("catalogue_url"),
                        m.get("profile_url"), json.dumps(m.get("top_timestamps_sec") or []),
                        m.get("original_name"),
                        json.dumps(m.get("top_timestamp_boxes") or []),
                        json.dumps(m.get("top_timestamp_embedding_indices") or []),
                        m.get("matched_embedding_index"),
                        json.dumps(m["linked_universal_ids"]) if m.get("linked_universal_ids") else None,
                    )
                    for m in matches
                ],
            )

    def get_fingerprint_matches(self, fingerprint_id: int) -> list[dict]:
        """Get all stored candidate matches for a scene fingerprint, ordered
        by person then rank -- ready to be grouped back into per-person
        match lists by the caller."""
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM scene_fingerprint_matches WHERE fingerprint_id = ? ORDER BY person_id, match_rank",
                (fingerprint_id,)
            ).fetchall()
            results = []
            for row in rows:
                d = dict(row)
                d["top_timestamps_sec"] = json.loads(d["top_timestamps_sec"]) if d.get("top_timestamps_sec") else []
                d["top_timestamp_boxes"] = json.loads(d["top_boxes_json"]) if d.get("top_boxes_json") else []
                d["top_timestamp_embedding_indices"] = (
                    json.loads(d["top_embedding_indices_json"]) if d.get("top_embedding_indices_json") else []
                )
                d["linked_universal_ids"] = (
                    json.loads(d["linked_universal_ids_json"]) if d.get("linked_universal_ids_json") else []
                )
                d["is_best_match"] = bool(d["is_best_match"])
                d["already_tagged"] = bool(d["already_tagged"])
                results.append(d)
            return results

    def get_fingerprinted_scene_ids(self) -> set[int]:
        """Scene IDs with a complete fingerprint.

        Used against Stash's own current scene ID list to find orphans --
        rows left behind for scenes since deleted from Stash -- which
        inflate this count if never cleaned up.
        """
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT stash_scene_id FROM scene_fingerprints WHERE fingerprint_status = 'complete'"
            ).fetchall()
            return {row[0] for row in rows}

    def get_all_fingerprint_scene_ids(self) -> set[int]:
        """Scene IDs with any scene_fingerprints row, regardless of status.

        Orphan detection needs this (not just the 'complete' subset above)
        -- a scene deleted from Stash mid-error-retry leaves an orphaned
        'error' row just as easily as a 'complete' one.
        """
        with self._connection() as conn:
            rows = conn.execute("SELECT stash_scene_id FROM scene_fingerprints").fetchall()
            return {row[0] for row in rows}

    def delete_fingerprints_for_scenes(self, scene_ids: list[int]) -> int:
        """Delete all fingerprint and signal-cache data for scenes that no
        longer exist in Stash. Returns the number of scene_fingerprints
        rows deleted.
        """
        if not scene_ids:
            return 0
        deleted = 0
        with self._connection() as conn:
            # Chunk to stay under SQLite's default ~999-variable-per-statement limit.
            for i in range(0, len(scene_ids), 500):
                chunk = scene_ids[i:i + 500]
                placeholders = ",".join("?" * len(chunk))
                fp_ids = [
                    row[0] for row in conn.execute(
                        f"SELECT id FROM scene_fingerprints WHERE stash_scene_id IN ({placeholders})", chunk
                    ).fetchall()
                ]
                if fp_ids:
                    fp_placeholders = ",".join("?" * len(fp_ids))
                    conn.execute(
                        f"DELETE FROM scene_fingerprint_matches WHERE fingerprint_id IN ({fp_placeholders})", fp_ids
                    )
                cursor = conn.execute(
                    f"DELETE FROM scene_fingerprints WHERE stash_scene_id IN ({placeholders})", chunk
                )
                deleted += cursor.rowcount
                conn.execute(f"DELETE FROM scene_signal_cache WHERE stash_scene_id IN ({placeholders})", chunk)
                conn.execute(f"DELETE FROM scene_face_embeddings WHERE stash_scene_id IN ({placeholders})", chunk)
                conn.execute(f"DELETE FROM scene_sprite_cache_status WHERE stash_scene_id IN ({placeholders})", chunk)
                conn.execute(f"DELETE FROM scene_tattoo_embeddings WHERE stash_scene_id IN ({placeholders})", chunk)
                conn.execute(f"DELETE FROM scene_file_signature WHERE stash_scene_id IN ({placeholders})", chunk)
        return deleted

    # ==================== Scene signal cache (face) ====================
    # body_*/tattoos_detected columns and the scene_tattoo_embeddings table
    # (schema above) are no longer written -- body/tattoo identification
    # signals were removed. Left in the schema unused/NULL rather than
    # migrated away, since SQLite migrations on already-deployed databases
    # aren't worth the risk for dead columns.
    #
    # Caches the DB-independent, expensive part of scene analysis (frame
    # extraction + detection + embedding) separately from the match
    # results in scene_fingerprint_matches, so a performer-database version
    # bump can re-run just the cheap matching/re-ranking step instead of
    # the whole pipeline. See identification_router.py's /identify/scene.

    def get_scene_signal_cache(self, stash_scene_id: int) -> Optional[dict]:
        """Cache-meta row for a scene, or None if never cached."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM scene_signal_cache WHERE stash_scene_id = ?",
                (stash_scene_id,),
            ).fetchone()
            return dict(row) if row else None

    def save_scene_signal_cache(
        self, stash_scene_id: int, *, num_frames: int, min_face_size: int,
        min_face_confidence: float, start_offset_pct: float, end_offset_pct: float,
        frames_analyzed: int,
    ) -> None:
        """Upsert the cache-meta row (detection params). body_*/tattoos_detected
        columns are no longer written (body/tattoo signals were removed) but
        stay in the schema as unused/NULL-or-default for existing rows."""
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO scene_signal_cache (
                    stash_scene_id, num_frames, min_face_size, min_face_confidence,
                    start_offset_pct, end_offset_pct, frames_analyzed
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(stash_scene_id) DO UPDATE SET
                    num_frames=excluded.num_frames, min_face_size=excluded.min_face_size,
                    min_face_confidence=excluded.min_face_confidence,
                    start_offset_pct=excluded.start_offset_pct, end_offset_pct=excluded.end_offset_pct,
                    frames_analyzed=excluded.frames_analyzed,
                    created_at=datetime('now')
                """,
                (
                    stash_scene_id, num_frames, min_face_size, min_face_confidence,
                    start_offset_pct, end_offset_pct, frames_analyzed,
                ),
            )

    def get_face_embeddings(self, stash_scene_id: int, is_sprite: Optional[bool] = None) -> list[dict]:
        """is_sprite=None returns both video-frame and sprite-tile rows;
        True/False filters to just one source."""
        query = "SELECT * FROM scene_face_embeddings WHERE stash_scene_id = ?"
        params: list = [stash_scene_id]
        if is_sprite is not None:
            query += " AND is_sprite = ?"
            params.append(1 if is_sprite else 0)
        with self._connection() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(row) for row in rows]

    def replace_face_embeddings(self, stash_scene_id: int, faces: list[dict], is_sprite: bool = False) -> None:
        """Clear and bulk-insert cached face detections for a scene, scoped
        to one source at a time -- video-frame and sprite-tile results are
        computed/cached independently (see identification_router.py), so a
        write for one source must never delete the other's rows.

        Each dict: frame_index, bbox (dict), confidence, yaw, embedding
        (bytes, buffalo_l's single embedding vector), timestamp_sec
        (sprite tiles only -- the same "which frame did this come from"
        role frame_index plays for video, since sprite tiles don't have a
        meaningful ordinal index of their own).
        """
        with self._connection() as conn:
            conn.execute(
                "DELETE FROM scene_face_embeddings WHERE stash_scene_id = ? AND is_sprite = ?",
                (stash_scene_id, 1 if is_sprite else 0),
            )
            conn.executemany(
                """
                INSERT INTO scene_face_embeddings (
                    stash_scene_id, frame_index, bbox_json, confidence, yaw, embedding, is_sprite, timestamp_sec
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (stash_scene_id, f["frame_index"], json.dumps(f["bbox"]), f["confidence"],
                     f.get("yaw"), f["embedding"], 1 if is_sprite else 0, f.get("timestamp_sec"))
                    for f in faces
                ],
            )

    def is_sprite_cache_checked(self, stash_scene_id: int) -> bool:
        """True once this scene's sprite sheet has been successfully
        fetched and run through detection at least once (even if zero
        faces were found) -- see scene_sprite_cache_status's own comment."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT 1 FROM scene_sprite_cache_status WHERE stash_scene_id = ?",
                (stash_scene_id,),
            ).fetchone()
            return row is not None

    def mark_sprite_cache_checked(self, stash_scene_id: int) -> None:
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO scene_sprite_cache_status (stash_scene_id, checked_at)
                VALUES (?, datetime('now'))
                ON CONFLICT(stash_scene_id) DO UPDATE SET checked_at = excluded.checked_at
                """,
                (stash_scene_id,),
            )

    # ---- scene file signature (see SCENE_FILE_SIGNATURE_SCHEMA) ----

    def get_scene_file_signature(self, stash_scene_id: int) -> Optional[dict]:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT file_id, duration_sec FROM scene_file_signature WHERE stash_scene_id = ?", (stash_scene_id,),
            ).fetchone()
            return dict(row) if row else None

    def get_all_scene_file_signatures(self) -> dict[int, dict]:
        with self._connection() as conn:
            rows = conn.execute("SELECT stash_scene_id, file_id, duration_sec FROM scene_file_signature").fetchall()
            return {r["stash_scene_id"]: {"file_id": r["file_id"], "duration_sec": r["duration_sec"]} for r in rows}

    def set_scene_file_signatures(self, signatures: dict[int, tuple[Optional[str], Optional[float]]]) -> None:
        """Records {scene_id: (file_id, duration_sec)} in one transaction."""
        if not signatures:
            return
        with self._connection() as conn:
            conn.executemany(
                """
                INSERT INTO scene_file_signature (stash_scene_id, file_id, duration_sec) VALUES (?, ?, ?)
                ON CONFLICT(stash_scene_id) DO UPDATE SET
                    file_id = excluded.file_id, duration_sec = excluded.duration_sec, recorded_at = datetime('now')
                """,
                [(sid, fid, dur) for sid, (fid, dur) in signatures.items()],
            )

    def purge_scene_face_caches(self, scene_ids: list[int]) -> None:
        """Drops every cached face of these scenes (video frames and sprite tiles, plus the markers saying they were
        extracted) so the next identify extracts them again. Stored match results are left to that identify."""
        for i in range(0, len(scene_ids), 500):
            chunk = scene_ids[i:i + 500]
            placeholders = ",".join("?" * len(chunk))
            with self._connection() as conn:
                for table in ("scene_signal_cache", "scene_face_embeddings", "scene_sprite_cache_status",
                              "scene_tattoo_embeddings"):
                    conn.execute(f"DELETE FROM {table} WHERE stash_scene_id IN ({placeholders})", chunk)

    def mark_fingerprints_stale(self, scene_ids: list[int], marker: str) -> None:
        """Sets db_version of these scenes' fingerprints to `marker`, so Refresh Outdated picks them up."""
        for i in range(0, len(scene_ids), 500):
            chunk = scene_ids[i:i + 500]
            placeholders = ",".join("?" * len(chunk))
            with self._connection() as conn:
                conn.execute(
                    f"UPDATE scene_fingerprints SET db_version = ? WHERE stash_scene_id IN ({placeholders})",
                    [marker, *chunk],
                )

    def get_cached_video_extents(self) -> dict[int, tuple[float, float]]:
        """{scene_id: (latest video-frame timestamp in seconds, end_offset_pct)} for every scene with cached video
        frames -- what an old cache (before file signatures) reveals about the length of the video it came from."""
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT e.stash_scene_id, MAX(e.timestamp_sec) AS max_ts, c.end_offset_pct
                FROM scene_face_embeddings e JOIN scene_signal_cache c ON c.stash_scene_id = e.stash_scene_id
                WHERE e.is_sprite = 0 AND e.timestamp_sec IS NOT NULL
                GROUP BY e.stash_scene_id
                """
            ).fetchall()
            return {r["stash_scene_id"]: (r["max_ts"], r["end_offset_pct"]) for r in rows}

    def get_cached_video_extent(self, stash_scene_id: int) -> Optional[tuple[float, float]]:
        """get_cached_video_extents() for one scene."""
        with self._connection() as conn:
            row = conn.execute(
                """
                SELECT MAX(e.timestamp_sec) AS max_ts, c.end_offset_pct
                FROM scene_face_embeddings e JOIN scene_signal_cache c ON c.stash_scene_id = e.stash_scene_id
                WHERE e.stash_scene_id = ? AND e.is_sprite = 0 AND e.timestamp_sec IS NOT NULL
                """, (stash_scene_id,),
            ).fetchone()
            return (row["max_ts"], row["end_offset_pct"]) if row and row["max_ts"] is not None else None

    def get_scene_ids_with_face_cache(self) -> set[int]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT stash_scene_id FROM scene_signal_cache UNION SELECT stash_scene_id FROM scene_sprite_cache_status"
            ).fetchall()
            return {r[0] for r in rows}

    def get_fingerprints_needing_refresh(self, current_db_version: str) -> list[dict]:
        """Get fingerprints that were generated with an older DB version."""
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM scene_fingerprints
                WHERE db_version IS NULL OR db_version != ?
                ORDER BY stash_scene_id
                """,
                (current_db_version,)
            ).fetchall()
            return [dict(row) for row in rows]

    def get_scene_ids_without_fingerprints(self, scene_ids: list[int]) -> list[int]:
        """Given a list of scene IDs, return those without fingerprints."""
        if not scene_ids:
            return []
        with self._connection() as conn:
            placeholders = ",".join("?" * len(scene_ids))
            rows = conn.execute(
                f"""
                SELECT stash_scene_id FROM scene_fingerprints
                WHERE stash_scene_id IN ({placeholders})
                """,
                scene_ids
            ).fetchall()
            existing = {row[0] for row in rows}
            return [sid for sid in scene_ids if sid not in existing]

    def get_fingerprint_stats(self, current_db_version: Optional[str] = None) -> dict:
        """Get fingerprint coverage statistics."""
        with self._connection() as conn:
            stats = {}
            stats['total_fingerprints'] = conn.execute(
                "SELECT COUNT(*) FROM scene_fingerprints"
            ).fetchone()[0]
            stats['complete_fingerprints'] = conn.execute(
                "SELECT COUNT(*) FROM scene_fingerprints WHERE fingerprint_status = 'complete'"
            ).fetchone()[0]
            stats['pending_fingerprints'] = conn.execute(
                "SELECT COUNT(*) FROM scene_fingerprints WHERE fingerprint_status = 'pending'"
            ).fetchone()[0]
            stats['error_fingerprints'] = conn.execute(
                "SELECT COUNT(*) FROM scene_fingerprints WHERE fingerprint_status = 'error'"
            ).fetchone()[0]

            if current_db_version:
                stats['current_version_count'] = conn.execute(
                    "SELECT COUNT(*) FROM scene_fingerprints WHERE db_version = ?",
                    (current_db_version,)
                ).fetchone()[0]
                stats['needs_refresh_count'] = conn.execute(
                    "SELECT COUNT(*) FROM scene_fingerprints WHERE db_version IS NULL OR db_version != ?",
                    (current_db_version,)
                ).fetchone()[0]
                # Distinct from needs_refresh_count, which also counts rows
                # that were never completed at all (status='error' with a
                # stale/NULL db_version) -- this is specifically "already-
                # identified scenes whose db_version is stale," the set a
                # "refresh outdated" action should touch, as opposed to
                # "missing" (total_scenes - complete_fingerprints, computed
                # by the caller) which a "fingerprint missing" action should
                # touch. See recommendations_router.py's fingerprint status/
                # generate endpoints.
                stats['outdated_count'] = conn.execute(
                    "SELECT COUNT(*) FROM scene_fingerprints "
                    "WHERE fingerprint_status = 'complete' AND (db_version IS NULL OR db_version != ?)",
                    (current_db_version,)
                ).fetchone()[0]

            return stats

    def mark_fingerprints_for_refresh(self, scene_ids: Optional[list[int]] = None) -> int:
        """
        Mark fingerprints for refresh by clearing their db_version.
        If scene_ids is None, marks all fingerprints.
        Returns count of fingerprints marked.
        """
        with self._connection() as conn:
            if scene_ids is None:
                cursor = conn.execute(
                    "UPDATE scene_fingerprints SET db_version = NULL, updated_at = datetime('now')"
                )
            else:
                placeholders = ",".join("?" * len(scene_ids))
                cursor = conn.execute(
                    f"""
                    UPDATE scene_fingerprints
                    SET db_version = NULL, updated_at = datetime('now')
                    WHERE stash_scene_id IN ({placeholders})
                    """,
                    scene_ids
                )
            return cursor.rowcount

    # ------------------------------------------------------------------
    # Delta-scoped Refresh Outdated / Face Recommendations (see
    # DELTA_SCOPE_SCHEMA's own comment and delta_scope.py). Writers here
    # are delta_applier.py (as a side effect of applying a delta) and the
    # bump path below; readers/drainers are delta_scope.py, consumed by
    # fingerprint_generator.py and analyzers/scene_face_match.py.
    # ------------------------------------------------------------------

    def record_dirty_universal_id(self, universal_id: str, reason: str, since_version: str) -> None:
        """Mark `universal_id` as changed as of `since_version`. Idempotent
        across a multi-hop delta chain (INSERT OR IGNORE) -- the first hop
        to touch an identity wins the since_version stamp, which is
        correct: it's been dirty since that point regardless of how many
        later hops also touch it."""
        with self._connection() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO dirty_universal_ids (universal_id, reason, since_version) VALUES (?, ?, ?)",
                (universal_id, reason, since_version),
            )

    def record_dirty_face_vector(self, embedding_index: int, universal_id: str, embedding: bytes, since_version: str) -> None:
        """Record `embedding_index`'s current vector as new/changed as of
        `since_version`. REPLACE (not IGNORE) -- if the same index is
        touched more than once across a chain, only the final vector
        matters for the Tier-3 "could this newly match a scene" check."""
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO dirty_face_vectors (embedding_index, universal_id, embedding, since_version)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(embedding_index) DO UPDATE SET
                    universal_id = excluded.universal_id,
                    embedding = excluded.embedding,
                    since_version = excluded.since_version
                """,
                (embedding_index, universal_id, embedding, since_version),
            )

    def record_dirty_universal_ids(self, rows: "list[tuple[str, str, str]]") -> None:
        """Bulk form of record_dirty_universal_id: `rows` = (universal_id, reason, since_version), all in ONE
        transaction. A delta chain records tens of thousands of these; one connection + commit (fsync) per row
        took ~8 minutes for a 50 MB delta."""
        if not rows:
            return
        with self._connection() as conn:
            conn.executemany(
                "INSERT OR IGNORE INTO dirty_universal_ids (universal_id, reason, since_version) VALUES (?, ?, ?)",
                rows,
            )

    def record_dirty_face_vectors(self, rows: "list[tuple[int, str, bytes, str]]") -> None:
        """Bulk form of record_dirty_face_vector: `rows` = (embedding_index, universal_id, embedding, since_version),
        one transaction, same replace-on-conflict semantics."""
        if not rows:
            return
        with self._connection() as conn:
            conn.executemany(
                """
                INSERT INTO dirty_face_vectors (embedding_index, universal_id, embedding, since_version)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(embedding_index) DO UPDATE SET
                    universal_id = excluded.universal_id,
                    embedding = excluded.embedding,
                    since_version = excluded.since_version
                """,
                rows,
            )

    def get_dirty_universal_ids(self, reasons: Optional[list[str]] = None) -> list[str]:
        """Distinct universal_ids currently marked dirty, optionally
        filtered to specific reasons (see DELTA_SCOPE_SCHEMA's comment)."""
        with self._connection() as conn:
            if reasons is None:
                rows = conn.execute("SELECT DISTINCT universal_id FROM dirty_universal_ids").fetchall()
            else:
                placeholders = ",".join("?" * len(reasons))
                rows = conn.execute(
                    f"SELECT DISTINCT universal_id FROM dirty_universal_ids WHERE reason IN ({placeholders})",
                    reasons,
                ).fetchall()
            return [row[0] for row in rows]

    def get_dirty_face_vectors(self) -> list[dict]:
        """Every currently-dirty (embedding_index, universal_id, embedding
        bytes) row -- the small "delta index" delta_scope.py matches
        already-cached scene embeddings against."""
        with self._connection() as conn:
            rows = conn.execute("SELECT embedding_index, universal_id, embedding FROM dirty_face_vectors").fetchall()
            return [dict(row) for row in rows]

    def clear_dirty_state(self, up_to_version: str) -> None:
        """Drop every dirty_universal_ids/dirty_face_vectors row with
        since_version <= up_to_version -- called after a full Refresh
        Outdated pass completes cleanly at that version, having consumed
        everything up to it. Plain string comparison is correct here: main
        database versions are zero-padded YYYY.MM.DD release tags (see
        stash-sense2-data-gen's build/manifest.py), which sort
        lexicographically in chronological order -- unlike the semver
        sidecar/plugin versions elsewhere in this codebase, this never
        needs release_info.compare_versions()."""
        with self._connection() as conn:
            conn.execute("DELETE FROM dirty_universal_ids WHERE since_version <= ?", (up_to_version,))
            conn.execute("DELETE FROM dirty_face_vectors WHERE since_version <= ?", (up_to_version,))

    def get_dirty_tracking_marker(self) -> Optional[str]:
        """The main-database version dirty tracking has been continuously
        active since, or None if no delta has ever been applied under this
        feature's own capture code yet (see DELTA_SCOPE_SCHEMA's comment)."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT value FROM dirty_tracking_state WHERE key = 'tracking_active_since_version'"
            ).fetchone()
            return row[0] if row else None

    def set_dirty_tracking_marker_if_unset(self, version: str) -> None:
        """Stamp the tracking-active-since marker the first time it's ever
        written -- never overwritten afterward (INSERT OR IGNORE)."""
        with self._connection() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO dirty_tracking_state (key, value) VALUES ('tracking_active_since_version', ?)",
                (version,),
            )

    def push_dirty_tracking_marker_forward(self, version: str) -> None:
        """Move the tracking-active-since marker forward to `version` if
        it's currently unset or older -- never backward. Used only when a
        delta chain's own dirty-state recording fails partway (see
        delta_applier.apply_delta_chain's own except block around
        _record_dirty_state): that chain's changes are now of UNKNOWN
        dirty status, so every scene whose db_version predates `version`
        must stop being trusted for the bump-without-rematch path until it
        naturally catches up via a real rematch -- the same safe fallback
        delta_scope.py already applies to a scene older than the marker
        for any other reason. Plain string comparison is correct for the
        same reason clear_dirty_state's docstring explains."""
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO dirty_tracking_state (key, value) VALUES ('tracking_active_since_version', ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                WHERE excluded.value > dirty_tracking_state.value
                """,
                (version,),
            )

    def get_scene_ids_with_dirty_matches(self, universal_ids: list[str]) -> set[int]:
        """Every stash_scene_id whose CURRENT scene_fingerprint_matches
        already lists one of `universal_ids` as a candidate -- delta_scope.py's
        Tier 2 (identity) check: a scene's own stored candidates reference
        a performer/face the delta touched, so it needs a real rematch
        regardless of what Tier 3's vector check finds."""
        if not universal_ids:
            return set()
        scene_ids: set[int] = set()
        with self._connection() as conn:
            for chunk in (universal_ids[i:i + 400] for i in range(0, len(universal_ids), 400)):
                placeholders = ",".join("?" * len(chunk))
                rows = conn.execute(
                    f"""
                    SELECT DISTINCT sf.stash_scene_id
                    FROM scene_fingerprint_matches sfm
                    JOIN scene_fingerprints sf ON sf.id = sfm.fingerprint_id
                    WHERE sfm.universal_id IN ({placeholders})
                    """,
                    chunk,
                ).fetchall()
                scene_ids.update(row[0] for row in rows)
        return scene_ids

    def bump_fingerprint_db_version(self, stash_scene_id: int, db_version: str) -> None:
        """Mark a scene's existing fingerprint current at `db_version`
        without touching its stored matches -- the "safe to bump" outcome
        of delta_scope.scenes_needing_rematch: this delta provably cannot
        have changed anything this scene's stored candidates depend on, so
        there's nothing to recompute, only the version stamp itself is
        stale."""
        with self._connection() as conn:
            conn.execute(
                "UPDATE scene_fingerprints SET db_version = ?, updated_at = datetime('now') WHERE stash_scene_id = ?",
                (db_version, stash_scene_id),
            )

    def bump_fingerprint_db_versions(self, stash_scene_ids, db_version: str) -> None:
        """Bulk form of bump_fingerprint_db_version: one transaction instead of a connection + commit per scene
        (thousands of fsyncs, on the event loop, at the start of every scoped Refresh Outdated run)."""
        ids = [(db_version, int(i)) for i in stash_scene_ids]
        if not ids:
            return
        with self._connection() as conn:
            conn.executemany(
                "UPDATE scene_fingerprints SET db_version = ?, updated_at = datetime('now') WHERE stash_scene_id = ?", ids)

    def reset_scene_fingerprints_with_backup(self) -> dict:
        """Back up scene_fingerprints + scene_fingerprint_matches to
        timestamped tables, then mark every fingerprint for refresh (same
        effect as mark_fingerprints_for_refresh(None), so the next
        fingerprint generation run fully reprocesses every scene).

        For a detection-affecting settings change (e.g. detection_size) --
        existing fingerprints were computed under the old setting and
        won't reflect the new one until reprocessed; this gives a safety
        copy of the pre-change data before kicking that off. The backup
        tables are plain SQLite tables left in the same database (not
        automatically pruned) -- old ones accumulate if this is used
        repeatedly and would need manual cleanup.
        """
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        backup_fp_table = f"scene_fingerprints_backup_{timestamp}"
        backup_faces_table = f"scene_fingerprint_matches_backup_{timestamp}"
        with self._connection() as conn:
            conn.execute(f"CREATE TABLE {backup_fp_table} AS SELECT * FROM scene_fingerprints")
            conn.execute(f"CREATE TABLE {backup_faces_table} AS SELECT * FROM scene_fingerprint_matches")
            fingerprints_backed_up = conn.execute(f"SELECT COUNT(*) FROM {backup_fp_table}").fetchone()[0]
            faces_backed_up = conn.execute(f"SELECT COUNT(*) FROM {backup_faces_table}").fetchone()[0]
            cursor = conn.execute(
                "UPDATE scene_fingerprints SET db_version = NULL, updated_at = datetime('now')"
            )
            marked_for_refresh = cursor.rowcount

        return {
            "backup_fingerprints_table": backup_fp_table,
            "backup_faces_table": backup_faces_table,
            "fingerprints_backed_up": fingerprints_backed_up,
            "faces_backed_up": faces_backed_up,
            "marked_for_refresh": marked_for_refresh,
        }

    # ==================== Image Fingerprints ====================

    def create_image_fingerprint(
        self,
        stash_image_id: str,
        gallery_id: Optional[str] = None,
        faces_detected: int = 0,
        db_version: Optional[str] = None,
    ) -> int:
        """
        Create or update an image fingerprint. Returns the fingerprint ID.
        Uses upsert - if fingerprint exists for image, updates it.

        Args:
            stash_image_id: The Stash image ID
            gallery_id: The gallery this image belongs to (optional)
            faces_detected: Number of faces detected in the image
            db_version: Face recognition DB version used for this fingerprint
        """
        with self._connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO image_fingerprints (stash_image_id, gallery_id, faces_detected, db_version)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(stash_image_id) DO UPDATE SET
                    gallery_id = COALESCE(excluded.gallery_id, gallery_id),
                    faces_detected = excluded.faces_detected,
                    db_version = excluded.db_version,
                    updated_at = datetime('now')
                RETURNING id
                """,
                (stash_image_id, gallery_id, faces_detected, db_version)
            )
            return cursor.fetchone()[0]

    def get_image_fingerprint(self, stash_image_id: str) -> Optional[dict]:
        """Get an image fingerprint by stash image ID."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM image_fingerprints WHERE stash_image_id = ?",
                (stash_image_id,)
            ).fetchone()
            if row:
                return dict(row)
        return None

    def get_gallery_image_fingerprints(self, gallery_id: str) -> list[dict]:
        """Get all image fingerprints for a gallery."""
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM image_fingerprints WHERE gallery_id = ?",
                (gallery_id,)
            ).fetchall()
            return [dict(row) for row in rows]

    def add_image_fingerprint_face(
        self,
        stash_image_id: str,
        performer_id: str,
        confidence: Optional[float] = None,
        distance: Optional[float] = None,
        bbox_x: Optional[float] = None,
        bbox_y: Optional[float] = None,
        bbox_w: Optional[float] = None,
        bbox_h: Optional[float] = None,
    ) -> int:
        """Add or update a face entry in an image fingerprint. Returns the face entry ID."""
        with self._connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO image_fingerprint_faces (
                    stash_image_id, performer_id, confidence, distance,
                    bbox_x, bbox_y, bbox_w, bbox_h
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(stash_image_id, performer_id) DO UPDATE SET
                    confidence = excluded.confidence,
                    distance = excluded.distance,
                    bbox_x = excluded.bbox_x,
                    bbox_y = excluded.bbox_y,
                    bbox_w = excluded.bbox_w,
                    bbox_h = excluded.bbox_h
                RETURNING id
                """,
                (stash_image_id, performer_id, confidence, distance,
                 bbox_x, bbox_y, bbox_w, bbox_h)
            )
            return cursor.fetchone()[0]

    def get_image_fingerprint_faces(self, stash_image_id: str) -> list[dict]:
        """Get all face entries for an image fingerprint."""
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM image_fingerprint_faces WHERE stash_image_id = ?",
                (stash_image_id,)
            ).fetchall()
            return [dict(row) for row in rows]

    def delete_image_fingerprint_faces(self, stash_image_id: str) -> int:
        """Delete all face entries for an image fingerprint. Returns count deleted."""
        with self._connection() as conn:
            cursor = conn.execute(
                "DELETE FROM image_fingerprint_faces WHERE stash_image_id = ?",
                (stash_image_id,)
            )
            return cursor.rowcount

    # ==================== Statistics ====================

    def get_stats(self) -> dict:
        """Get database statistics."""
        with self._connection() as conn:
            stats = {}
            stats['total_recommendations'] = conn.execute(
                "SELECT COUNT(*) FROM recommendations"
            ).fetchone()[0]
            stats['pending_recommendations'] = conn.execute(
                "SELECT COUNT(*) FROM recommendations WHERE status = 'pending'"
            ).fetchone()[0]
            stats['dismissed_count'] = conn.execute(
                "SELECT COUNT(*) FROM dismissed_targets"
            ).fetchone()[0]
            stats['analysis_runs_today'] = conn.execute(
                "SELECT COUNT(*) FROM analysis_runs WHERE date(started_at) = date('now')"
            ).fetchone()[0]
            return stats

    # ==================== Duplicate Candidates ====================

    def insert_candidate(
        self,
        scene_a_id: int,
        scene_b_id: int,
        source: str,
        run_id: int,
    ) -> Optional[int]:
        """Insert a candidate pair. Enforces canonical order (a < b). Returns ID or None if duplicate."""
        a, b = (min(scene_a_id, scene_b_id), max(scene_a_id, scene_b_id))
        with self._connection() as conn:
            try:
                cursor = conn.execute(
                    """
                    INSERT INTO duplicate_candidates (scene_a_id, scene_b_id, source, run_id)
                    VALUES (?, ?, ?, ?)
                    """,
                    (a, b, source, run_id),
                )
                return cursor.lastrowid
            except sqlite3.IntegrityError:
                return None

    def insert_candidates_batch(
        self,
        candidates: list[tuple[int, int, str]],
        run_id: int,
    ) -> int:
        """Batch insert candidate pairs. Each tuple is (scene_a_id, scene_b_id, source).
        Enforces canonical order. Returns count inserted."""
        if not candidates:
            return 0
        rows = [(min(a, b), max(a, b), source, run_id) for a, b, source in candidates]
        with self._connection() as conn:
            conn.executemany(
                """
                INSERT OR IGNORE INTO duplicate_candidates (scene_a_id, scene_b_id, source, run_id)
                VALUES (?, ?, ?, ?)
                """,
                rows,
            )
            return conn.execute(
                "SELECT COUNT(*) FROM duplicate_candidates WHERE run_id = ?", (run_id,)
            ).fetchone()[0]

    def get_candidates_batch(
        self,
        run_id: int,
        after_id: int = 0,
        limit: int = 100,
    ) -> list[dict]:
        """Get a batch of candidates using cursor-based pagination."""
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM duplicate_candidates
                WHERE run_id = ? AND id > ?
                ORDER BY id
                LIMIT ?
                """,
                (run_id, after_id, limit),
            ).fetchall()
            return [dict(row) for row in rows]

    def count_candidates(self, run_id: int) -> int:
        """Count candidates for a run."""
        with self._connection() as conn:
            return conn.execute(
                "SELECT COUNT(*) FROM duplicate_candidates WHERE run_id = ?",
                (run_id,),
            ).fetchone()[0]

    def clear_candidates(self, run_id: int) -> int:
        """Delete all candidates for a run. Returns count deleted."""
        with self._connection() as conn:
            cursor = conn.execute(
                "DELETE FROM duplicate_candidates WHERE run_id = ?",
                (run_id,),
            )
            return cursor.rowcount

    def clear_all_candidates(self) -> int:
        """Delete ALL candidates from all runs. The candidates table is an
        ephemeral work queue — old rows block new inserts due to the
        UNIQUE(scene_a_id, scene_b_id) constraint which doesn't include run_id."""
        with self._connection() as conn:
            cursor = conn.execute("DELETE FROM duplicate_candidates")
            return cursor.rowcount

    def clear_orphaned_candidates(self) -> int:
        """Delete candidates with NULL run_id (from broken runs that passed run_id=None).
        Returns count deleted."""
        with self._connection() as conn:
            cursor = conn.execute(
                "DELETE FROM duplicate_candidates WHERE run_id IS NULL"
            )
            return cursor.rowcount

    def get_candidate_scene_ids(self, run_id: int) -> set[int]:
        """Get all distinct scene IDs that appear in candidates for a run."""
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT scene_a_id AS sid FROM duplicate_candidates WHERE run_id = ?
                UNION
                SELECT scene_b_id AS sid FROM duplicate_candidates WHERE run_id = ?
                """,
                (run_id, run_id),
            ).fetchall()
            return {row[0] for row in rows}

    def get_fingerprints_with_faces(
        self,
        scene_ids: Optional[set[int]] = None,
    ) -> dict:
        """
        Load all complete fingerprints with their best-match performers in a
        single JOIN query, derived from scene_fingerprint_matches (which
        holds every candidate match, not just the best one -- filtered here
        to is_best_match=1 to reproduce the old scene_fingerprint_faces
        "one best match per performer" shape duplicate_scenes.py depends on).
        Returns dict keyed by str(stash_scene_id) with structure:
        {stash_scene_id, total_faces, frames_analyzed, faces: {performer_id -> {face_count, avg_confidence, proportion}}}
        Optionally filtered to specific scene IDs.

        A performer can legitimately be the best match for more than one
        detected person in the same scene (e.g. clustering imperfectly split
        one real person into two groups) -- grouped here by summing
        frame_count and taking a frame_count-weighted average confidence,
        rather than the old table's silent last-write-wins (it upserted one
        row per performer per save, so an earlier person's row was simply
        overwritten by a later one with the same best match).
        """
        query = """
            SELECT sf.stash_scene_id, sf.total_faces, sf.frames_analyzed,
                   sfm.universal_id AS performer_id, sfm.frame_count, sfm.confidence
            FROM scene_fingerprints sf
            LEFT JOIN scene_fingerprint_matches sfm
                ON sf.id = sfm.fingerprint_id AND sfm.is_best_match = 1
            WHERE sf.fingerprint_status = 'complete'
        """
        with self._connection() as conn:
            if scene_ids:
                placeholders = ",".join("?" for _ in scene_ids)
                rows = conn.execute(
                    f"{query} AND sf.stash_scene_id IN ({placeholders}) ORDER BY sf.stash_scene_id",
                    list(scene_ids),
                ).fetchall()
            else:
                rows = conn.execute(f"{query} ORDER BY sf.stash_scene_id").fetchall()

        # Group by scene, then by performer within scene (summing across
        # persons that best-matched the same performer).
        result = {}
        for row in rows:
            scene_id = str(row["stash_scene_id"])
            if scene_id not in result:
                result[scene_id] = {
                    "stash_scene_id": row["stash_scene_id"],
                    "total_faces": row["total_faces"],
                    "frames_analyzed": row["frames_analyzed"],
                    "faces": {},
                }
            if row["performer_id"] is not None:
                faces = result[scene_id]["faces"]
                pid = row["performer_id"]
                if pid not in faces:
                    faces[pid] = {"performer_id": pid, "face_count": 0, "_confidence_weighted_sum": 0.0}
                faces[pid]["face_count"] += row["frame_count"]
                if row["confidence"] is not None:
                    faces[pid]["_confidence_weighted_sum"] += row["confidence"] * row["frame_count"]

        for scene in result.values():
            total_faces = scene["total_faces"] or 0
            for face in scene["faces"].values():
                face_count = face.pop("face_count")
                weighted_sum = face.pop("_confidence_weighted_sum")
                face["face_count"] = face_count
                face["avg_confidence"] = (weighted_sum / face_count) if face_count else None
                face["proportion"] = (face_count / total_faces) if total_faces else 0

        return result

    def generate_face_candidates(self) -> list[tuple[int, int]]:
        """
        Find all scene pairs that share an identified performer via SQL self-join
        on scene_fingerprint_matches (best matches only). Returns list of
        (scene_a_id, scene_b_id) tuples in canonical order (a < b).
        """
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT DISTINCT sfa.stash_scene_id AS scene_a_id,
                                sfb.stash_scene_id AS scene_b_id
                FROM scene_fingerprint_matches fa
                JOIN scene_fingerprint_matches fb ON fa.universal_id = fb.universal_id
                JOIN scene_fingerprints sfa ON fa.fingerprint_id = sfa.id
                JOIN scene_fingerprints sfb ON fb.fingerprint_id = sfb.id
                WHERE fa.is_best_match = 1 AND fb.is_best_match = 1
                  AND sfa.fingerprint_status = 'complete'
                  AND sfb.fingerprint_status = 'complete'
                  AND sfa.stash_scene_id < sfb.stash_scene_id
                  AND fa.universal_id != 'unknown'
                """
            ).fetchall()
            return [(row[0], row[1]) for row in rows]

    def store_scene_phashes(self, phashes: list[tuple[int, str]]) -> int:
        """
        Store scene phashes in memory for duplicate candidate generation.
        Input: list of (stash_scene_id, phash_hex) tuples.
        Stores parsed data in self._phash_data for generate_phash_candidates().
        Returns count stored.
        """
        self._phash_data: list[tuple[int, int]] = []
        for scene_id, phash_hex in phashes:
            try:
                self._phash_data.append((scene_id, int(phash_hex, 16)))
            except (ValueError, TypeError):
                continue
        return len(self._phash_data)

    def generate_phash_candidates(self, max_distance: int = 10) -> list[tuple[int, int, int]]:
        """
        Find all scene pairs with phash Hamming distance <= max_distance.
        Uses data stored by store_scene_phashes().
        Returns list of (scene_a_id, scene_b_id, hamming_distance) in canonical order.
        """
        data = getattr(self, "_phash_data", None)
        if not data:
            return []

        candidates = []
        for i in range(len(data)):
            for j in range(i + 1, len(data)):
                xor = data[i][1] ^ data[j][1]
                dist = bin(xor).count("1")
                if dist <= max_distance:
                    a, b = data[i][0], data[j][0]
                    if a > b:
                        a, b = b, a
                    candidates.append((a, b, dist))

        return candidates

    # ========================================================================
    # Job Queue CRUD
    # ========================================================================

    def submit_job(
        self, type: str, priority: int, triggered_by: str,
        cursor: Optional[str] = None, items_total: Optional[int] = None,
    ) -> Optional[int]:
        """Submit a job to the queue. Returns job ID, or None if duplicate queued."""
        with self._connection() as conn:
            existing = conn.execute(
                "SELECT id FROM job_queue WHERE type = ? AND status IN ('queued', 'running', 'stopping')",
                (type,)
            ).fetchone()
            if existing:
                return None
            cursor_obj = conn.execute(
                """
                INSERT INTO job_queue (type, status, priority, cursor, items_total, triggered_by)
                VALUES (?, 'queued', ?, ?, ?, ?)
                """,
                (type, priority, cursor, items_total, triggered_by)
            )
            return cursor_obj.lastrowid

    def get_job(self, job_id: int) -> Optional[dict]:
        """Get a single job by ID."""
        with self._connection() as conn:
            row = conn.execute("SELECT * FROM job_queue WHERE id = ?", (job_id,)).fetchone()
            return dict(row) if row else None

    def get_jobs(self, status: Optional[str] = None, type: Optional[str] = None, limit: int = 50) -> list[dict]:
        """Get jobs with optional filters."""
        query = "SELECT * FROM job_queue WHERE 1=1"
        params = []
        if status:
            query += " AND status = ?"
            params.append(status)
        if type:
            query += " AND type = ?"
            params.append(type)
        query += " ORDER BY created_at DESC, id DESC LIMIT ?"
        params.append(limit)
        with self._connection() as conn:
            return [dict(r) for r in conn.execute(query, params).fetchall()]

    def get_queued_jobs(self) -> list[dict]:
        """Get all queued jobs ordered by priority (lowest number = highest priority)."""
        with self._connection() as conn:
            return [dict(r) for r in conn.execute(
                "SELECT * FROM job_queue WHERE status = 'queued' ORDER BY priority ASC, created_at ASC"
            ).fetchall()]

    def start_job(self, job_id: int, resource_used: Optional[str] = None):
        """Mark a job as running. `resource_used` records which device
        ("gpu"/"cpu") this specific run actually used, for job types whose
        resource classification (GPU) doesn't pin down the real device --
        it depends on the gpu_enabled setting and actual GPU availability
        at the moment the job started. Frozen at start time so history
        reflects what a job actually ran with even if settings change
        later (see embeddings.effective_device)."""
        with self._connection() as conn:
            conn.execute(
                "UPDATE job_queue SET status = 'running', started_at = datetime('now'), "
                "resource_used = COALESCE(?, resource_used) WHERE id = ?",
                (resource_used, job_id)
            )

    def complete_job(self, job_id: int, result_summary: Optional[str] = None):
        """Mark a job as completed, storing an optional human-readable result summary."""
        with self._connection() as conn:
            conn.execute(
                """UPDATE job_queue
                   SET status = 'completed', completed_at = datetime('now'),
                       result_summary = COALESCE(?, result_summary)
                   WHERE id = ?""",
                (result_summary, job_id)
            )

    def fail_job(self, job_id: int, error_message: str):
        """Mark a job as failed."""
        with self._connection() as conn:
            conn.execute(
                "UPDATE job_queue SET status = 'failed', completed_at = datetime('now'), error_message = ? WHERE id = ?",
                (error_message, job_id)
            )

    def cancel_job(self, job_id: int):
        """Cancel a queued job."""
        with self._connection() as conn:
            conn.execute(
                "UPDATE job_queue SET status = 'cancelled', completed_at = datetime('now') WHERE id = ?",
                (job_id,)
            )

    def set_job_status(self, job_id: int, status: str):
        """Set job status directly."""
        with self._connection() as conn:
            conn.execute("UPDATE job_queue SET status = ? WHERE id = ?", (status, job_id))

    def mark_job_retried(self, job_id: int, new_job_id: int):
        """Record that a failed/cancelled job was retried as new_job_id, so
        its history card stops offering Retry (see queue_router.retry_job)."""
        with self._connection() as conn:
            conn.execute(
                "UPDATE job_queue SET retried_as = ? WHERE id = ?",
                (new_job_id, job_id)
            )

    def update_job_progress(self, job_id: int, items_processed: Optional[int] = None,
                            items_total: Optional[int] = None, cursor: Optional[str] = None,
                            label: Optional[str] = None):
        """Update job progress fields. Only updates non-None fields."""
        updates = []
        params = []
        if items_processed is not None:
            updates.append("items_processed = ?")
            params.append(items_processed)
        if items_total is not None:
            updates.append("items_total = ?")
            params.append(items_total)
        if cursor is not None:
            updates.append("cursor = ?")
            params.append(cursor)
        if label is not None:
            updates.append("progress_label = ?")
            params.append(label)
        if not updates:
            return
        params.append(job_id)
        with self._connection() as conn:
            conn.execute(f"UPDATE job_queue SET {', '.join(updates)} WHERE id = ?", params)

    def requeue_interrupted_jobs(self) -> int:
        """Re-queue jobs left as running/stopping after a crash. Returns count.

        Clears stale progress fields so re-queued jobs don't appear already-finished.
        """
        with self._connection() as conn:
            cursor = conn.execute(
                """UPDATE job_queue
                SET status = 'queued', started_at = NULL, completed_at = NULL,
                    items_processed = 0, items_total = NULL
                WHERE status IN ('running', 'stopping')"""
            )
            return cursor.rowcount

    def delete_terminal_jobs(self) -> int:
        """Delete all completed/failed/cancelled jobs. Returns count deleted."""
        with self._connection() as conn:
            cursor = conn.execute(
                "DELETE FROM job_queue WHERE status IN ('completed', 'failed', 'cancelled')"
            )
            return cursor.rowcount

    # ========================================================================
    # Job Schedules CRUD
    # ========================================================================

    def upsert_job_schedule(self, type: str, enabled: bool, interval_hours: float, priority: int):
        """Insert or update a job schedule.

        When enabling, sets next_run_at = now + interval to prevent immediate fire.
        When disabling, clears next_run_at.
        """
        with self._connection() as conn:
            if enabled:
                next_run_expr = "datetime('now', '+' || CAST(? * 3600 AS INTEGER) || ' seconds')"
                conn.execute(
                    f"""
                    INSERT INTO job_schedules (type, enabled, interval_hours, priority, next_run_at)
                    VALUES (?, 1, ?, ?, {next_run_expr})
                    ON CONFLICT(type) DO UPDATE SET
                        enabled = 1,
                        interval_hours = excluded.interval_hours,
                        priority = excluded.priority,
                        next_run_at = CASE
                            WHEN job_schedules.enabled = 1 THEN job_schedules.next_run_at
                            ELSE {next_run_expr}
                        END
                    """,
                    (type, interval_hours, priority, interval_hours, interval_hours)
                )
            else:
                conn.execute(
                    """
                    INSERT INTO job_schedules (type, enabled, interval_hours, priority, next_run_at)
                    VALUES (?, 0, ?, ?, NULL)
                    ON CONFLICT(type) DO UPDATE SET
                        enabled = 0,
                        interval_hours = excluded.interval_hours,
                        priority = excluded.priority,
                        next_run_at = NULL
                    """,
                    (type, interval_hours, priority)
                )

    def get_job_schedule(self, type: str) -> Optional[dict]:
        """Get schedule for a job type."""
        with self._connection() as conn:
            row = conn.execute("SELECT * FROM job_schedules WHERE type = ?", (type,)).fetchone()
            return dict(row) if row else None

    def get_all_job_schedules(self) -> list[dict]:
        """Get all job schedules."""
        with self._connection() as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM job_schedules ORDER BY type").fetchall()]

    def update_schedule_last_run(self, type: str):
        """Update last_run_at to now and calculate next_run_at from interval."""
        with self._connection() as conn:
            conn.execute(
                """
                UPDATE job_schedules
                SET last_run_at = datetime('now'),
                    next_run_at = datetime('now', '+' || CAST(interval_hours * 3600 AS INTEGER) || ' seconds')
                WHERE type = ?
                """,
                (type,)
            )

    def get_due_schedules(self) -> list[dict]:
        """Get enabled schedules that are past their next_run_at."""
        with self._connection() as conn:
            return [dict(r) for r in conn.execute(
                """
                SELECT * FROM job_schedules
                WHERE enabled = 1 AND (next_run_at IS NULL OR next_run_at <= datetime('now'))
                """
            ).fetchall()]


# Convenience function
def open_recommendations_db(path: str | Path) -> RecommendationsDB:
    """Open or create a recommendations database."""
    return RecommendationsDB(path)
