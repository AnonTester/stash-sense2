"""Analyzer: match local scenes to stash-box entries via fingerprints.

Extends BaseAnalyzer (not BaseUpstreamAnalyzer) because this finds
unlinked scenes rather than diffing already-linked entities.
"""

import logging
from typing import Optional

from .base import BaseAnalyzer, AnalysisResult
from name_script import resolve_display_name
from scene_fingerprint_scoring import score_match, is_high_confidence
from stashbox_client import StashBoxClient

logger = logging.getLogger(__name__)

# Max scenes per stash-box batch query (matches Stash tagger batching)
BATCH_SIZE = 40


class SceneFingerprintMatchAnalyzer(BaseAnalyzer):
    type = "scene_fingerprint_match"

    async def run(self, incremental: bool = True) -> AnalysisResult:
        connections = await self.stash.get_stashbox_connections()
        if not connections:
            return AnalysisResult(items_processed=0, recommendations_created=0)

        # Sort by the user's configured endpoint priority (same setting/pattern
        # as every upstream_* analyzer -- see base_upstream.py's run()). When
        # that's NOT explicitly set (get_endpoint_priorities() == [], the
        # common case -- confirmed live 2026-11-22 this system has never set
        # it), fall back to the connections' own natural order --
        # get_stashbox_connections() already returns Stash's own Settings >
        # Stash-boxes list order, which is what a user without this extra
        # setting actually means by "my first configured stash-box" (e.g.
        # StashDB listed first there). Without this fallback every endpoint
        # would tie at the same default rank and the fix below would do
        # nothing for exactly the system it was built for.
        priority_order = self.rec_db.get_endpoint_priorities()
        if priority_order:
            priority_map = {ep: i for i, ep in enumerate(priority_order)}
            connections = sorted(
                connections,
                key=lambda c: priority_map.get(c["endpoint"], len(priority_order)),
            )
        else:
            priority_map = {c["endpoint"]: i for i, c in enumerate(connections)}

        # Manual/full scans should rebuild pending recommendations from scratch
        # so stale entries (e.g. scenes linked after previous runs) disappear.
        if not incremental:
            cleared_raw = self.rec_db.delete_pending_recommendations_by_type(self.type)
            try:
                cleared = int(cleared_raw or 0)
            except Exception:
                cleared = 0
            if cleared > 0:
                logger.warning(
                    "[%s] Cleared %d stale pending recommendations before full scan",
                    self.type, cleared,
                )

        # Collapse any local scene with more than one PENDING match across
        # endpoints down to just the best-priority endpoint's -- confirmed
        # live 2026-11-29: endpoint_priority (0.49.0/0.49.1) only ever
        # controlled sort order and the bulk-accept tiebreak, never whether
        # a worse endpoint's match got its own separate recommendation row
        # in the first place (unlike duplicate_scenes/scene_face_match,
        # this analyzer has no equivalent grouping step in
        # recommendations_router.py) -- a scene matched on both StashDB and
        # TPDB produced two independent, both fully-actionable pending
        # cards (e.g. StashDB rank 0 + TPDB rank 1 for the same scene,
        # found live as recs 42715/42791 and 42712/42788). Per the user:
        # a worse-priority endpoint's match should never surface at all
        # once a better one already covers that scene, period -- not a
        # quality/confidence judgment, a source-preference one. This is a
        # pure DB operation over already-created rows (no stash-box calls),
        # so it runs on every scan including incremental ones -- otherwise
        # a stale duplicate from before this fix, or from before the better
        # endpoint had a chance to match (e.g. a transient stash-box
        # outage), would never get revisited by a future incremental run
        # that only looks at scenes updated after its own watermark. Runs
        # after the full-scan clear above so it has nothing to do on a
        # manual/full run (everything was just wiped) and only matters for
        # the incremental case it's actually needed for. Dismissed rows are
        # untouched (status="pending" only below): a user who dismissed the
        # preferred endpoint's match for a scene must still be able to see/
        # accept a worse endpoint's match for it.
        scene_best_rank, surviving_recs_by_scene = self._dedupe_lower_priority_pending_matches(priority_map)

        # Load user-configurable thresholds
        min_count = self._get_setting("scene_fp_min_count", 2)
        min_percentage = self._get_setting("scene_fp_min_percentage", 66)

        total_processed = 0
        total_created = 0

        for conn in connections:
            if self.is_stop_requested():
                logger.warning("Stop requested, halting scene fingerprint scan before next endpoint")
                break

            endpoint = conn["endpoint"]
            api_key = conn.get("api_key", "")
            endpoint_name = conn.get("name", endpoint)
            endpoint_priority = priority_map.get(endpoint, 999)

            processed, created = await self._process_endpoint(
                endpoint, api_key, endpoint_name, endpoint_priority,
                incremental, min_count, min_percentage,
                scene_best_rank, surviving_recs_by_scene,
            )
            total_processed += processed
            total_created += created

        return AnalysisResult(
            items_processed=total_processed,
            recommendations_created=total_created,
        )

    def _dedupe_lower_priority_pending_matches(
        self, priority_map: dict[str, int],
    ) -> tuple[dict[str, int], dict[str, list[tuple[str, int]]]]:
        """Collapse existing PENDING scene_fingerprint_match recommendations
        down to at most one per local scene, deleting every one that isn't
        from the best-priority (lowest rank) endpoint matching that scene.
        See the long comment at this method's call site in run() for why
        this exists and why it's safe to run unconditionally.

        Returns (scene_best_rank, surviving_recs_by_scene):
        - scene_best_rank: {local_scene_id: best_rank_seen}, so
          _process_endpoint can carry it forward and keep later (worse)
          endpoints in *this* run from recreating what was just removed.
        - surviving_recs_by_scene: {local_scene_id: [(endpoint, rec_id)]}
          for whatever's left after the collapse above (normally just the
          one current-best row per scene, if any) -- covers the case this
          collapse alone can't: an existing row is already the *only* (and
          therefore "best") pending match for a scene, but a strictly
          better endpoint matches it fresh later in *this* run (e.g. a
          stale TPDB row survives because StashDB never had a pending match
          for that scene at all yet, until this run's own StashDB fetch
          creates one) -- _process_endpoint uses this to delete that now-
          superseded survivor at the moment the better one is created.
        """
        existing = self.rec_db.get_recommendations(
            status="pending", type=self.type, limit=100000, offset=0,
        )

        best_rank_by_scene: dict[str, int] = {}
        rec_ids_by_scene_endpoint: dict[tuple[str, str], list[int]] = {}
        for rec in existing:
            details = rec.details or {}
            scene_id = str(details.get("local_scene_id") or "")
            endpoint = details.get("endpoint")
            if not scene_id or not endpoint:
                continue
            rank = priority_map.get(endpoint, 999)
            rec_ids_by_scene_endpoint.setdefault((scene_id, endpoint), []).append(rec.id)
            if scene_id not in best_rank_by_scene or rank < best_rank_by_scene[scene_id]:
                best_rank_by_scene[scene_id] = rank

        removed = 0
        surviving_recs_by_scene: dict[str, list[tuple[str, int]]] = {}
        for (scene_id, endpoint), rec_ids in rec_ids_by_scene_endpoint.items():
            if priority_map.get(endpoint, 999) > best_rank_by_scene.get(scene_id, 999):
                for rec_id in rec_ids:
                    self.rec_db.delete_recommendation(rec_id)
                    removed += 1
            else:
                for rec_id in rec_ids:
                    surviving_recs_by_scene.setdefault(scene_id, []).append((endpoint, rec_id))

        if removed:
            logger.warning(
                "[%s] Removed %d pending recommendation(s) superseded by a "
                "higher-priority stash-box endpoint's match for the same scene",
                self.type, removed,
            )

        return best_rank_by_scene, surviving_recs_by_scene

    async def _process_endpoint(
        self,
        endpoint: str,
        api_key: str,
        endpoint_name: str,
        endpoint_priority: int,
        incremental: bool,
        min_count: int,
        min_percentage: int,
        scene_best_rank: dict[str, int],
        surviving_recs_by_scene: dict[str, list[tuple[str, int]]],
    ) -> tuple[int, int]:
        """Process one stash-box endpoint. Returns (processed, created).

        scene_best_rank tracks, across every endpoint processed so far in
        this same run (connections are iterated best-priority-first), the
        best endpoint_priority rank already covering each local scene --
        shared/mutated across all _process_endpoint calls in this run so a
        later (worse) endpoint never creates a recommendation this run just
        collapsed or already satisfied. surviving_recs_by_scene is the
        companion structure for the opposite direction: an existing pending
        row that's still the best *known* match for a scene, until a
        strictly better endpoint matches it fresh later in this same run --
        see both structures' own docstring on _dedupe_lower_priority_
        pending_matches, and run()'s own comment, for why this exists.
        """
        watermark_key = f"scene_fp_match_{endpoint}"

        # Get watermark for incremental mode
        watermark_ts = None
        if incremental:
            wm = self.rec_db.get_watermark(watermark_key)
            if wm:
                watermark_ts = wm.get("last_stash_updated_at")

        # Fetch all local scenes with fingerprint data
        scenes_needing_match = []
        offset = 0
        latest_updated = watermark_ts
        fetched_scenes = 0
        skipped_with_links = 0
        skipped_without_fingerprints = 0
        stale_deleted = 0
        linked_scene_ids: set[str] = set()

        while True:
            if self.is_stop_requested():
                logger.warning("[%s] Stop requested while fetching local scenes", endpoint_name)
                break

            scenes, total = await self.stash.get_scenes_with_fingerprints(
                updated_after=watermark_ts, limit=100, offset=offset,
            )
            if not scenes:
                break
            fetched_scenes += len(scenes)

            for scene in scenes:
                # Track latest updated_at for watermark
                updated_at = scene.get("updated_at")
                if updated_at and (latest_updated is None or updated_at > latest_updated):
                    latest_updated = updated_at

                # Skip scenes that already have any stash-box link.
                # Scene Stash-Box Tagger should only work on completely unlinked scenes.
                existing_stash_ids = scene.get("stash_ids") or []
                if existing_stash_ids:
                    skipped_with_links += 1
                    linked_scene_ids.add(str(scene["id"]))
                    continue

                # Collect fingerprints from all files
                fingerprints = []
                duration = None
                for f in scene.get("files") or []:
                    if duration is None and f.get("duration"):
                        duration = f["duration"]
                    for fp in f.get("fingerprints") or []:
                        fingerprints.append({
                            "hash": fp["value"],
                            "algorithm": fp["type"].upper(),
                        })

                if fingerprints:
                    scenes_needing_match.append({
                        "scene": scene,
                        "fingerprints": fingerprints,
                        "duration": duration,
                    })
                else:
                    skipped_without_fingerprints += 1

            offset += len(scenes)
            if offset >= total:
                break

        # Clean up stale pending recommendations for scenes that are now linked.
        # This keeps Scene Stash-Box Tagger results limited to truly unlinked scenes.
        for linked_scene_id in linked_scene_ids:
            stale_deleted += self.rec_db.delete_pending_scene_fingerprint_for_scene(
                scene_id=linked_scene_id
            )

        logger.warning(
            "[%s] Scene fingerprint scan summary: fetched=%d, candidates=%d, "
            "skipped_linked=%d, skipped_no_fingerprints=%d, stale_deleted=%d, "
            "incremental=%s, watermark=%s",
            endpoint_name,
            fetched_scenes,
            len(scenes_needing_match),
            skipped_with_links,
            skipped_without_fingerprints,
            stale_deleted,
            incremental,
            watermark_ts or "-",
        )

        if not scenes_needing_match:
            if latest_updated:
                self.rec_db.set_watermark(watermark_key, last_stash_updated_at=latest_updated)
            self.update_progress(0, 0)
            return 0, 0

        # Batch query stash-box
        stashbox = StashBoxClient(endpoint, api_key)

        # settings.py's prefer_western_names, for the matched scene's own
        # studio name -- read once per endpoint (this run's own scope),
        # same convention as this analyzer's other per-run setting reads.
        # stash-box's Studio type has no alias field at all, so the only
        # source of a western name is a local studio already stash_id-
        # linked to this endpoint -- fetched once here, not per candidate.
        try:
            from settings import get_setting
            prefer_western_names = bool(get_setting("prefer_western_names"))
        except RuntimeError:
            prefer_western_names = False
        local_studio_aliases_by_stashbox_id: dict[str, list[str]] = {}
        if prefer_western_names:
            try:
                for local_studio in await self.stash.get_studios_for_endpoint(endpoint):
                    for sid in local_studio.get("stash_ids") or []:
                        if sid.get("endpoint") == endpoint and sid.get("stash_id"):
                            local_studio_aliases_by_stashbox_id[sid["stash_id"]] = local_studio.get("aliases") or []
            except Exception as e:
                logger.warning("[%s] Could not load local studios for name preference: %s", endpoint_name, e)

        self.set_items_total(len(scenes_needing_match), label=endpoint_name)
        logger.warning(
            "[%s] Starting scan of %d scenes with fingerprints",
            endpoint_name, len(scenes_needing_match),
        )
        created = 0

        for batch_start in range(0, len(scenes_needing_match), BATCH_SIZE):
            if self.is_stop_requested():
                logger.warning(
                    "[%s] Stop requested after %d/%d scenes scanned",
                    endpoint_name, batch_start, len(scenes_needing_match),
                )
                break

            batch = scenes_needing_match[batch_start:batch_start + BATCH_SIZE]
            fp_sets = [item["fingerprints"] for item in batch]

            results = await stashbox.find_scenes_by_fingerprints(fp_sets)

            for i, matches in enumerate(results):
                item = batch[i]
                scene = item["scene"]
                scene_id_str = str(scene["id"])

                # A better-priority endpoint already covers this scene --
                # either confirmed still-pending from before this call (the
                # dedupe pass above, or an earlier endpoint this same run),
                # or an earlier endpoint already created a fresh match for
                # it a moment ago in this very loop (see the update after
                # create_recommendation below). Skip this endpoint's match
                # for it entirely -- see run()'s own comment on why.
                existing_best = scene_best_rank.get(scene_id_str)
                if existing_best is not None and existing_best < endpoint_priority:
                    continue

                local_fps = item["fingerprints"]
                local_duration = item["duration"]
                is_ambiguous = len(matches) > 1
                local_hashes_norm = {
                    str(fp.get("hash", "")).strip().lower()
                    for fp in local_fps
                    if fp.get("hash")
                }

                for match in matches:
                    # Build composite target_id for pair-based dismissal
                    target_id = f"{scene['id']}|{endpoint}|{match['id']}"

                    if self.is_dismissed("scene", target_id):
                        continue

                    # Find which local fingerprints matched this stash-box scene
                    matching_fps = [
                        fp for fp in match.get("fingerprints", [])
                        if str(fp.get("hash", "")).strip().lower() in local_hashes_norm
                    ]

                    # Defensive filter: if stash-box returned a candidate but no
                    # overlapping fingerprints remain after normalization, skip it.
                    # This avoids suggestions with effectively no shared signal.
                    if not matching_fps:
                        continue

                    score_result = score_match(
                        matching_fingerprints=matching_fps,
                        total_local_fingerprints=len(local_fps),
                        local_duration=local_duration or 0,
                        all_remote_fingerprints=match.get("fingerprints") or [],
                        remote_scene_duration=match.get("duration"),
                    )

                    high_conf = (
                        not is_ambiguous
                        and is_high_confidence(
                            score_result["match_count"],
                            score_result["match_percentage"],
                            min_count=min_count,
                            min_percentage=min_percentage,
                            duration_mismatch=score_result["duration_mismatch"],
                        )
                    )

                    performer_links = []
                    for p in (match.get("performers") or []):
                        perf = p.get("performer")
                        if not perf:
                            continue
                        performer_links.append({
                            "id": str(perf.get("id")) if perf.get("id") is not None else None,
                            "name": perf.get("name"),
                        })
                    performers = [p["name"] for p in performer_links if p.get("name")]
                    studio = match.get("studio")
                    images = match.get("images") or []

                    stashbox_studio_name = studio.get("name") if studio else None
                    stashbox_studio_original_name = None
                    if prefer_western_names and studio and studio.get("id"):
                        stashbox_studio_name, stashbox_studio_original_name = resolve_display_name(
                            str(studio["id"]), stashbox_studio_name,
                            local_studio_aliases_by_stashbox_id, prefer_western_names,
                        )

                    details = {
                        "local_scene_id": scene["id"],
                        "local_scene_title": scene.get("title") or f"Scene {scene['id']}",
                        "endpoint": endpoint,
                        "endpoint_name": endpoint_name,
                        "endpoint_priority": endpoint_priority,
                        "stashbox_scene_id": match["id"],
                        "stashbox_scene_title": match.get("title"),
                        "stashbox_studio": stashbox_studio_name,
                        "stashbox_studio_original": stashbox_studio_original_name,
                        "stashbox_studio_id": str(studio.get("id")) if studio and studio.get("id") is not None else None,
                        "stashbox_performers": performers,
                        "stashbox_performer_links": performer_links,
                        # release_date is the canonical StashBox field; date kept as legacy fallback
                        "stashbox_date": match.get("release_date") or match.get("date"),
                        "stashbox_cover_url": images[0]["url"] if images else None,
                        "matching_fingerprints": matching_fps,
                        "total_local_fingerprints": len(local_fps),
                        "match_count": score_result["match_count"],
                        "match_percentage": score_result["match_percentage"],
                        "has_exact_hash": score_result["has_exact_hash"],
                        "duration_local": local_duration,
                        "duration_remote": match.get("duration"),
                        "duration_agreement": score_result["duration_agreement"],
                        "duration_diff": score_result["duration_diff"],
                        "total_submissions": score_result["total_submissions"],
                        "canonical_duration_remote": score_result["canonical_duration_remote"],
                        "canonical_duration_submissions": score_result["canonical_duration_submissions"],
                        "canonical_duration_diff": score_result["canonical_duration_diff"],
                        "duration_mismatch": score_result["duration_mismatch"],
                        "high_confidence": high_conf,
                    }

                    confidence = score_result["match_percentage"] / 100.0

                    rec_id = self.create_recommendation(
                        target_type="scene",
                        target_id=target_id,
                        details=details,
                        confidence=confidence,
                    )
                    if rec_id:
                        created += 1
                        current_best = scene_best_rank.get(scene_id_str)
                        if current_best is not None and endpoint_priority < current_best:
                            # This endpoint beats whatever previously covered
                            # this scene -- a surviving existing row from a
                            # worse endpoint that matched before this one got
                            # the chance to (see surviving_recs_by_scene's own
                            # docstring). It's now superseded; remove it.
                            for old_endpoint, old_rec_id in surviving_recs_by_scene.pop(scene_id_str, []):
                                if old_endpoint != endpoint:
                                    self.rec_db.delete_recommendation(old_rec_id)
                        scene_best_rank[scene_id_str] = (
                            endpoint_priority if current_best is None
                            else min(current_best, endpoint_priority)
                        )

            batch_end = min(batch_start + BATCH_SIZE, len(scenes_needing_match))
            logger.warning(
                "[%s] Processed %d/%d scenes, %d matches found",
                endpoint_name, batch_end, len(scenes_needing_match), created,
            )
            self.update_progress(batch_end, created)

        processed = len(scenes_needing_match)

        logger.warning(
            "[%s] Complete: %d matches found from %d scenes",
            endpoint_name, created, len(scenes_needing_match),
        )

        if latest_updated:
            self.rec_db.set_watermark(watermark_key, last_stash_updated_at=latest_updated)

        return processed, created

    def _get_setting(self, key: str, default):
        """Read a user setting with fallback."""
        val = self.rec_db.get_user_setting(key)
        if val is None:
            return default
        try:
            return int(val)
        except (ValueError, TypeError):
            return default
