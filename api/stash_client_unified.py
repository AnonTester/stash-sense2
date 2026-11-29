"""
Unified Stash GraphQL Client

Combines functionality from:
- duplicate-performer-finder/stash_client.py
- scene-file-deduper/stash_client.py
- Additional queries for recommendations engine

Supports both sync and async operations.
All async requests go through the rate limiter to prevent overwhelming Stash.
"""

import httpx
import json
import logging
from typing import Optional

from rate_limiter import RateLimiter, Priority

logger = logging.getLogger(__name__)


class StashClientUnified:
    """
    Unified client for Stash GraphQL API.

    Provides all queries needed for the recommendations engine.
    """

    def __init__(self, url: str, api_key: str = ""):
        self.base_url = url.rstrip("/")
        self.graphql_url = f"{self.base_url}/graphql"
        self.api_key = api_key
        self.headers = {
            "Content-Type": "application/json",
        }
        if api_key:
            self.headers["ApiKey"] = api_key

    def _execute_sync(self, query: str, variables: dict | None = None) -> dict:
        """Execute a GraphQL query synchronously."""
        payload = {"query": query}
        if variables:
            payload["variables"] = variables

        with httpx.Client(timeout=60.0) as client:
            response = client.post(self.graphql_url, json=payload, headers=self.headers)
            response.raise_for_status()

            result = json.loads(response.content.decode("utf-8", errors="replace"))
            if "errors" in result:
                raise RuntimeError(f"GraphQL error: {result['errors']}")

            return result["data"]

    async def _execute(
        self,
        query: str,
        variables: dict | None = None,
        priority: Priority = Priority.NORMAL,
        skip_rate_limit: bool = False,
    ) -> dict:
        """
        Execute a GraphQL query asynchronously.

        Args:
            query: GraphQL query string
            variables: Query variables
            priority: Request priority for rate limiting (default: NORMAL)
            skip_rate_limit: Skip rate limiting (for health checks, etc.)
        """
        payload = {"query": query}
        if variables:
            payload["variables"] = variables

        # Apply rate limiting unless skipped
        if not skip_rate_limit:
            limiter = await RateLimiter.get_instance()
            async with limiter.acquire(priority):
                return await self._do_request(payload)
        else:
            return await self._do_request(payload)

    async def _do_request(self, payload: dict) -> dict:
        """Execute the actual HTTP request."""
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(self.graphql_url, json=payload, headers=self.headers)

            if not response.is_success:
                # Include response body in error for debugging
                try:
                    body = json.loads(response.content.decode("utf-8", errors="replace"))
                except Exception:
                    body = response.content.decode("utf-8", errors="replace")
                raise RuntimeError(
                    f"Stash API error (HTTP {response.status_code}): {body}"
                )

            # Decode with errors='replace' so non-UTF-8 bytes in file paths
            # (e.g. Latin-1 filenames like 0xe9 for 'é') don't crash the client.
            result = json.loads(response.content.decode("utf-8", errors="replace"))
            if "errors" in result:
                raise RuntimeError(f"GraphQL error: {result['errors']}")

            return result["data"]

    # ==================== Connection ====================

    async def test_connection(self) -> bool:
        """Test connection to Stash. Returns True if successful."""
        query = "query { systemStatus { databaseSchema databasePath } }"
        await self._execute(query, skip_rate_limit=True)
        return True

    def test_connection_sync(self) -> bool:
        """Test connection synchronously."""
        query = "query { systemStatus { databaseSchema databasePath } }"
        self._execute_sync(query)
        return True

    # ==================== Performers ====================

    async def get_all_performers(self) -> list[dict]:
        """Fetch all performers with stash_ids."""
        query = """
        query AllPerformersWithStashIDs {
          findPerformers(filter: { per_page: -1 }) {
            performers {
              id
              name
              alias_list
              disambiguation
              birthdate
              favorite
              gender
              country
              scene_count
              image_count
              gallery_count
              image_path
              urls
              stash_ids {
                endpoint
                stash_id
              }
            }
          }
        }
        """
        data = await self._execute(query)
        return data["findPerformers"]["performers"]

    async def get_performer(self, performer_id: str) -> dict:
        """Get a performer by ID with full details."""
        query = """
        query GetPerformer($id: ID!) {
          findPerformer(id: $id) {
            id
            name
            alias_list
            disambiguation
            birthdate
            favorite
            gender
            country
            scene_count
            image_count
            gallery_count
            image_path
            urls
            stash_ids {
              endpoint
              stash_id
            }
          }
        }
        """
        data = await self._execute(query, {"id": performer_id})
        return data["findPerformer"]

    async def destroy_performer(self, performer_id: str) -> bool:
        """Delete a performer by ID. Returns True if successful."""
        query = """
        mutation PerformerDestroy($id: ID!) {
          performerDestroy(input: { id: $id })
        }
        """
        data = await self._execute(query, {"id": performer_id})
        return data.get("performerDestroy", False)

    async def merge_performers(self, source_ids: list[str], destination_id: str) -> dict:
        """
        Merge source performers into destination performer.

        Reassigns all scenes/images/galleries and merges aliases.
        """
        # Get destination performer info
        dest = await self.get_performer(destination_id)
        dest_aliases = set(dest.get("alias_list") or [])

        for source_id in source_ids:
            source = await self.get_performer(source_id)
            source_name = source.get("name", "")
            source_aliases = source.get("alias_list") or []

            # Add source name and aliases to destination aliases
            if source_name and source_name != dest["name"]:
                dest_aliases.add(source_name)
            dest_aliases.update(source_aliases)

            # Reassign scenes
            scenes = await self.get_performer_scenes(source_id)
            for scene in scenes:
                current_performer_ids = [p["id"] for p in scene["performers"]]
                new_performer_ids = [pid for pid in current_performer_ids if pid != source_id]
                if destination_id not in new_performer_ids:
                    new_performer_ids.append(destination_id)
                if set(new_performer_ids) != set(current_performer_ids):
                    await self.update_scene_performers(scene["id"], new_performer_ids)

            # Reassign images
            images = await self.get_performer_images(source_id)
            for image in images:
                current_performer_ids = [p["id"] for p in image["performers"]]
                new_performer_ids = [pid for pid in current_performer_ids if pid != source_id]
                if destination_id not in new_performer_ids:
                    new_performer_ids.append(destination_id)
                if set(new_performer_ids) != set(current_performer_ids):
                    await self.update_image_performers(image["id"], new_performer_ids)

            # Reassign galleries
            galleries = await self.get_performer_galleries(source_id)
            for gallery in galleries:
                current_performer_ids = [p["id"] for p in gallery["performers"]]
                new_performer_ids = [pid for pid in current_performer_ids if pid != source_id]
                if destination_id not in new_performer_ids:
                    new_performer_ids.append(destination_id)
                if set(new_performer_ids) != set(current_performer_ids):
                    await self.update_gallery_performers(gallery["id"], new_performer_ids)

        # Update destination performer's aliases
        dest_aliases.discard(dest["name"])
        if dest_aliases:
            await self.update_performer_aliases(destination_id, list(dest_aliases))

        return {"id": destination_id, "name": dest["name"]}

    async def get_performer_scenes(self, performer_id: str) -> list[dict]:
        """Get all scenes for a performer."""
        query = """
        query GetPerformerScenes($id: ID!) {
          findScenes(scene_filter: { performers: { value: [$id], modifier: INCLUDES } }, filter: { per_page: -1 }) {
            scenes {
              id
              performers { id }
            }
          }
        }
        """
        data = await self._execute(query, {"id": performer_id})
        return data["findScenes"]["scenes"]

    async def get_performer_images(self, performer_id: str) -> list[dict]:
        """Get all images for a performer."""
        query = """
        query GetPerformerImages($id: ID!) {
          findImages(image_filter: { performers: { value: [$id], modifier: INCLUDES } }, filter: { per_page: -1 }) {
            images {
              id
              performers { id }
            }
          }
        }
        """
        data = await self._execute(query, {"id": performer_id})
        return data["findImages"]["images"]

    async def get_performer_galleries(self, performer_id: str) -> list[dict]:
        """Get all galleries for a performer."""
        query = """
        query GetPerformerGalleries($id: ID!) {
          findGalleries(gallery_filter: { performers: { value: [$id], modifier: INCLUDES } }, filter: { per_page: -1 }) {
            galleries {
              id
              performers { id }
            }
          }
        }
        """
        data = await self._execute(query, {"id": performer_id})
        return data["findGalleries"]["galleries"]

    async def update_performer_aliases(self, performer_id: str, aliases: list[str]) -> None:
        """Update the aliases for a performer."""
        query = """
        mutation UpdatePerformer($id: ID!, $alias_list: [String!]) {
          performerUpdate(input: { id: $id, alias_list: $alias_list }) {
            id
          }
        }
        """
        await self._execute(query, {"id": performer_id, "alias_list": aliases}, priority=Priority.CRITICAL)

    async def get_performers_for_endpoint(self, endpoint: str) -> list[dict]:
        """Query local Stash for all performers linked to a specific stash-box endpoint."""
        query = """
        query PerformersForEndpoint($performer_filter: PerformerFilterType) {
          findPerformers(performer_filter: $performer_filter, filter: { per_page: -1 }) {
            performers {
              id
              name
              disambiguation
              alias_list
              gender
              birthdate
              death_date
              ethnicity
              country
              eye_color
              hair_color
              height_cm
              measurements
              fake_tits
              career_length
              tattoos
              piercings
              details
              urls
              favorite
              image_path
              stash_ids {
                endpoint
                stash_id
              }
            }
          }
        }
        """
        variables = {
            "performer_filter": {
                "stash_id_endpoint": {
                    "endpoint": endpoint,
                    "modifier": "NOT_NULL",
                }
            }
        }
        data = await self._execute(query, variables)
        return data["findPerformers"]["performers"]

    async def update_performer(self, performer_id: str, **fields) -> dict:
        """
        Generic performer update via PerformerUpdateInput mutation.

        Args:
            performer_id: The ID of the performer to update.
            **fields: Arbitrary performer fields to update (e.g. name, height_cm, country).

        Returns:
            The performerUpdate result dict.
        """
        query = """
        mutation PerformerUpdate($input: PerformerUpdateInput!) {
          performerUpdate(input: $input) {
            id
          }
        }
        """
        input_dict = {"id": performer_id, **fields}
        data = await self._execute(query, {"input": input_dict}, priority=Priority.CRITICAL)
        return data["performerUpdate"]

    async def create_performer(self, **fields) -> dict:
        """Create a new performer in Stash.

        If an `image` field is a URL Stash's own server-side fetch can't
        reach, retries once without it rather than failing the whole
        creation -- a missing photo is recoverable (can be added by hand
        later), a failed create isn't. Confirmed live: a catalogue match's
        own image_url (e.g. iafd.com, which sits behind Cloudflare) gets
        passed straight through as `image` by both recommendations_router.py's
        _do_create_performer and stashbox_router.py's
        create_performer_from_catalogue -- Stash's performerCreate mutation
        fetches that URL itself, with no browser UA or Cloudflare-challenge
        handling, and returns `processing image: http error 403`."""
        query = """
        mutation PerformerCreate($input: PerformerCreateInput!) {
          performerCreate(input: $input) {
            id
            name
          }
        }
        """
        try:
            data = await self._execute(query, {"input": fields}, priority=Priority.CRITICAL)
        except RuntimeError as exc:
            if "image" not in fields or "processing image" not in str(exc).lower():
                raise
            logger.warning(
                "performerCreate failed fetching image %r, retrying without it: %s",
                fields.get("image"), exc,
            )
            fallback_fields = {k: v for k, v in fields.items() if k != "image"}
            data = await self._execute(query, {"input": fallback_fields}, priority=Priority.CRITICAL)
        return data["performerCreate"]

    # ==================== Scenes ====================

    async def get_multi_file_scenes(self, exclude_tag_ids: list[str] | None = None) -> list[dict]:
        """Fetch all scenes with more than one file."""
        query = """
        query MultiFileScenes($scene_filter: SceneFilterType) {
          findScenes(scene_filter: $scene_filter, filter: { per_page: -1 }) {
            scenes {
              id
              title
              files {
                id
                path
                basename
                size
                duration
                video_codec
                audio_codec
                width
                height
                frame_rate
                bit_rate
              }
              performers {
                id
                name
              }
              studio {
                id
                name
              }
              tags {
                id
                name
              }
            }
          }
        }
        """
        scene_filter: dict = {"file_count": {"value": 1, "modifier": "GREATER_THAN"}}
        if exclude_tag_ids:
            scene_filter["tags"] = {"value": exclude_tag_ids, "modifier": "EXCLUDES"}

        data = await self._execute(query, {"scene_filter": scene_filter})
        return data["findScenes"]["scenes"]

    async def get_scenes_with_sprites(
        self,
        updated_after: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[dict], int]:
        """
        Get scenes that have sprites generated.
        Returns (scenes, total_count).
        """
        query = """
        query ScenesWithSprites($filter: FindFilterType, $scene_filter: SceneFilterType) {
          findScenes(filter: $filter, scene_filter: $scene_filter) {
            count
            scenes {
              id
              title
              updated_at
              paths {
                sprite
              }
              performers {
                id
                name
                gender
                stash_ids {
                  endpoint
                  stash_id
                }
              }
              scene_markers {
                id
              }
            }
          }
        }
        """
        # Explicit stable sort is required here: these results are walked
        # page-by-page across multiple separate requests (sometimes minutes
        # or hours apart, e.g. resuming a fingerprint job after a restart).
        # Without a deterministic order, Stash's default ordering can shift
        # between requests (ties broken differently, scenes updated mid-walk),
        # causing the same scene to appear on more than one page -- which
        # silently inflates a caller's processed-count past its own total.
        filter_input = {"per_page": limit, "page": (offset // limit) + 1, "sort": "id", "direction": "ASC"}
        scene_filter = {}

        if updated_after:
            scene_filter["updated_at"] = {"value": updated_after, "modifier": "GREATER_THAN"}

        data = await self._execute(query, {"filter": filter_input, "scene_filter": scene_filter})
        return data["findScenes"]["scenes"], data["findScenes"]["count"]

    async def update_scene_performers(self, scene_id: str, performer_ids: list[str]) -> None:
        """Update the performers for a scene."""
        query = """
        mutation UpdateScene($id: ID!, $performer_ids: [ID!]) {
          sceneUpdate(input: { id: $id, performer_ids: $performer_ids }) {
            id
          }
        }
        """
        await self._execute(query, {"id": scene_id, "performer_ids": performer_ids}, priority=Priority.CRITICAL)

    async def update_image_performers(self, image_id: str, performer_ids: list[str]) -> None:
        """Update the performers for an image."""
        query = """
        mutation UpdateImage($id: ID!, $performer_ids: [ID!]) {
          imageUpdate(input: { id: $id, performer_ids: $performer_ids }) {
            id
          }
        }
        """
        await self._execute(query, {"id": image_id, "performer_ids": performer_ids}, priority=Priority.CRITICAL)

    async def update_gallery_performers(self, gallery_id: str, performer_ids: list[str]) -> None:
        """Update the performers for a gallery."""
        query = """
        mutation UpdateGallery($id: ID!, $performer_ids: [ID!]) {
          galleryUpdate(input: { id: $id, performer_ids: $performer_ids }) {
            id
          }
        }
        """
        await self._execute(query, {"id": gallery_id, "performer_ids": performer_ids}, priority=Priority.CRITICAL)

    async def get_scenes_for_endpoint(self, endpoint: str) -> list[dict]:
        """Query local Stash for all scenes linked to a specific stash-box endpoint."""
        query = """
        query ScenesForEndpoint($scene_filter: SceneFilterType) {
          findScenes(scene_filter: $scene_filter, filter: { per_page: -1 }) {
            scenes {
              id
              title
              date
              details
              director
              code
              urls
              studio {
                id
                name
                stash_ids {
                  endpoint
                  stash_id
                }
              }
              performers {
                id
                name
                stash_ids {
                  endpoint
                  stash_id
                }
              }
              tags {
                id
                name
                stash_ids {
                  endpoint
                  stash_id
                }
              }
              stash_ids {
                endpoint
                stash_id
              }
            }
          }
        }
        """
        variables = {
            "scene_filter": {
                "stash_id_endpoint": {
                    "endpoint": endpoint,
                    "modifier": "NOT_NULL",
                }
            }
        }
        data = await self._execute(query, variables)
        return data["findScenes"]["scenes"]

    async def get_scene_for_upstream_sync(self, scene_id: str) -> Optional[dict]:
        """Get one scene in the same full shape get_scenes_for_endpoint() returns
        (performers/tags/studio each with their own stash_ids) -- unlike
        get_scene_by_id(), which is a lighter player/display query missing
        details/director/code/urls and the nested stash_ids UpstreamSceneAnalyzer's
        _build_local_data() needs. Used to sync full metadata onto a scene right
        after a Scene Stash-Box Tagger (fingerprint match) accept links it, via
        the same diff/apply pipeline upstream_scene_changes recommendations use."""
        query = """
        query SceneForUpstreamSync($id: ID!) {
          findScene(id: $id) {
            id
            title
            date
            details
            director
            code
            urls
            studio {
              id
              name
              stash_ids {
                endpoint
                stash_id
              }
            }
            performers {
              id
              name
              stash_ids {
                endpoint
                stash_id
              }
            }
            tags {
              id
              name
              stash_ids {
                endpoint
                stash_id
              }
            }
            stash_ids {
              endpoint
              stash_id
            }
          }
        }
        """
        data = await self._execute(query, {"id": scene_id})
        return data.get("findScene")

    async def get_scene_for_funscript(self, scene_id: str) -> Optional[dict]:
        """Get the one scene shape funscript generation needs: an
        authenticated HTTP stream URL to read frames from (sceneStreams,
        not paths.stream -- the latter is a raw, untranscoded passthrough
        of the original file; a resolution-capped sceneStreams entry (e.g.
        "MP4 HD (720p)") gets Stash's own hardware-accelerated transcoder
        to scale it down before it ever reaches this sidecar, which may
        run on a different host than Stash, so it reads frames over HTTP
        rather than assuming a shared filesystem. generate_funscript()
        downscales every frame to 256-512px either way, so there's no
        quality lost -- only network bandwidth and this sidecar's own
        decode cost saved, confirmed real on a 4K source. Writing the
        resulting .funscript back, which DOES need Stash's own filesystem
        view, is a separate step the caller does through the "Funscript
        Scene Trigger" plugin's own backend instead, see that plugin's
        funscript_scene_trigger_backend.py) and whether the scene already
        has a funscript (Scene.interactive, a derived field Stash computes
        from a same-basename file found during a scan -- not something a
        mutation can set directly). Also fetches the file's own known
        duration: a live-transcoded sceneStreams entry's own
        CAP_PROP_FRAME_COUNT is unreliable (confirmed live: two separate
        opens of the same resolution-capped stream reported 126 and 252
        total frames for a real 2080-second file) -- duration * the
        (correctly-reported) fps is what generate_funscript() actually
        uses instead."""
        query = """
        query SceneForFunscript($id: ID!) {
          findScene(id: $id) {
            id
            title
            interactive
            tags {
              id
              name
            }
            files {
              path
              duration
            }
            sceneStreams {
              url
              label
            }
          }
        }
        """
        data = await self._execute(query, {"id": scene_id})
        return data.get("findScene")

    async def update_scene(self, scene_id: str, **fields) -> dict:
        """Generic scene update via SceneUpdateInput mutation."""
        query = """
        mutation SceneUpdate($input: SceneUpdateInput!) {
          sceneUpdate(input: $input) {
            id
          }
        }
        """
        input_dict = {"id": scene_id, **fields}
        data = await self._execute(query, {"input": input_dict}, priority=Priority.CRITICAL)
        return data["sceneUpdate"]

    # ==================== Files ====================

    async def set_scene_primary_file(self, scene_id: str, file_id: str) -> None:
        """Set the primary file for a scene."""
        query = """
        mutation SetPrimaryFile($id: ID!, $primary_file_id: ID!) {
          sceneUpdate(input: { id: $id, primary_file_id: $primary_file_id }) {
            id
          }
        }
        """
        await self._execute(query, {"id": scene_id, "primary_file_id": file_id}, priority=Priority.CRITICAL)

    async def delete_files(self, file_ids: list[str]) -> bool:
        """Delete files by ID. Returns True if successful."""
        query = """
        mutation DeleteFiles($ids: [ID!]!) {
          deleteFiles(ids: $ids)
        }
        """
        data = await self._execute(query, {"ids": file_ids}, priority=Priority.CRITICAL)
        return data["deleteFiles"]

    async def delete_scene_files(
        self,
        scene_id: str,
        file_ids_to_delete: list[str],
        keep_file_id: str,
        all_file_ids: list[str],
    ) -> bool:
        """
        Delete specified files from a scene, handling primary file logic.
        """
        primary_file_id = all_file_ids[0] if all_file_ids else None

        # If we're deleting the primary file, set the keep file as primary first
        if primary_file_id in file_ids_to_delete:
            await self.set_scene_primary_file(scene_id, keep_file_id)

        return await self.delete_files(file_ids_to_delete)

    # ==================== Tags ====================

    async def get_all_tags(self) -> list[dict]:
        """Fetch all tags."""
        query = """
        query AllTags {
          allTags {
            id
            name
          }
        }
        """
        data = await self._execute(query)
        return data["allTags"]

    async def get_all_tags_with_aliases(self) -> list[dict]:
        """Fetch all tags including aliases and stash_ids."""
        query = """
        query AllTagsWithAliases {
          findTags(filter: { per_page: -1 }) {
            tags {
              id
              name
              aliases
              stash_ids {
                endpoint
                stash_id
              }
            }
          }
        }
        """
        data = await self._execute(query)
        return data["findTags"]["tags"]

    async def search_performers(self, query: str, limit: int = 10) -> list[dict]:
        """Search performers by name/alias using text search."""
        gql = """
        query SearchPerformers($filter: FindFilterType!) {
          findPerformers(filter: $filter) {
            performers {
              id
              name
              disambiguation
              alias_list
              image_path
              urls
              stash_ids {
                endpoint
                stash_id
              }
            }
          }
        }
        """
        variables = {"filter": {"q": query, "per_page": limit}}
        data = await self._execute(gql, variables)
        return data["findPerformers"]["performers"]

    async def search_tags(self, query: str, limit: int = 10) -> list[dict]:
        """Search tags by name using text search."""
        gql = """
        query SearchTags($filter: FindFilterType!) {
          findTags(filter: $filter) {
            tags {
              id
              name
              aliases
              stash_ids {
                endpoint
                stash_id
              }
            }
          }
        }
        """
        variables = {"filter": {"q": query, "per_page": limit}}
        data = await self._execute(gql, variables)
        return data["findTags"]["tags"]

    async def search_studios(self, query: str, limit: int = 10) -> list[dict]:
        """Search studios by name using text search."""
        gql = """
        query SearchStudios($filter: FindFilterType!) {
          findStudios(filter: $filter) {
            studios {
              id
              name
              aliases
              stash_ids {
                endpoint
                stash_id
              }
            }
          }
        }
        """
        variables = {"filter": {"q": query, "per_page": limit}}
        data = await self._execute(gql, variables)
        return data["findStudios"]["studios"]

    async def get_tags_for_endpoint(self, endpoint: str) -> list[dict]:
        """Query local Stash for all tags linked to a specific stash-box endpoint."""
        query = """
        query TagsForEndpoint($tag_filter: TagFilterType) {
          findTags(tag_filter: $tag_filter, filter: { per_page: -1 }) {
            tags {
              id
              name
              description
              aliases
              stash_ids {
                endpoint
                stash_id
              }
            }
          }
        }
        """
        variables = {
            "tag_filter": {
                "stash_id_endpoint": {
                    "endpoint": endpoint,
                    "modifier": "NOT_NULL",
                }
            }
        }
        data = await self._execute(query, variables)
        return data["findTags"]["tags"]

    async def update_tag(self, tag_id: str, **fields) -> dict:
        """
        Generic tag update via TagUpdateInput mutation.

        Args:
            tag_id: The ID of the tag to update.
            **fields: Arbitrary tag fields to update (e.g. name, description, aliases).

        Returns:
            The tagUpdate result dict.
        """
        query = """
        mutation TagUpdate($input: TagUpdateInput!) {
          tagUpdate(input: $input) {
            id
          }
        }
        """
        input_dict = {"id": tag_id, **fields}
        data = await self._execute(query, {"input": input_dict}, priority=Priority.CRITICAL)
        return data["tagUpdate"]

    async def create_tag(self, **fields) -> dict:
        """Create a new tag in Stash."""
        query = """
        mutation TagCreate($input: TagCreateInput!) {
          tagCreate(input: $input) {
            id
            name
          }
        }
        """
        data = await self._execute(query, {"input": fields}, priority=Priority.CRITICAL)
        return data["tagCreate"]

    # ==================== Studios ====================

    async def get_all_studios(self) -> list[dict]:
        """Fetch all studios."""
        query = """
        query AllStudios {
          findStudios(filter: { per_page: -1 }) {
            studios {
              id
              name
              aliases
            }
          }
        }
        """
        data = await self._execute(query)
        return data["findStudios"]["studios"]

    async def get_studios_for_endpoint(self, endpoint: str) -> list[dict]:
        """Query local Stash for all studios linked to a specific stash-box endpoint."""
        query = """
        query StudiosForEndpoint($studio_filter: StudioFilterType) {
          findStudios(studio_filter: $studio_filter, filter: { per_page: -1 }) {
            studios {
              id
              name
              aliases
              urls
              parent_studio {
                id
                name
                stash_ids {
                  endpoint
                  stash_id
                }
              }
              stash_ids {
                endpoint
                stash_id
              }
            }
          }
        }
        """
        variables = {
            "studio_filter": {
                "stash_id_endpoint": {
                    "endpoint": endpoint,
                    "modifier": "NOT_NULL",
                }
            }
        }
        data = await self._execute(query, variables)
        return data["findStudios"]["studios"]

    async def update_studio(self, studio_id: str, **fields) -> dict:
        """Generic studio update via StudioUpdateInput mutation."""
        query = """
        mutation StudioUpdate($input: StudioUpdateInput!) {
          studioUpdate(input: $input) {
            id
          }
        }
        """
        input_dict = {"id": studio_id, **fields}
        data = await self._execute(query, {"input": input_dict}, priority=Priority.CRITICAL)
        return data["studioUpdate"]

    async def create_studio(
        self,
        name: str,
        stash_ids: list[dict],
        urls: list[str] | None = None,
        url: str | None = None,
        parent_id: str | None = None,
    ) -> dict:
        """Create a new studio in Stash."""
        query = """
        mutation StudioCreate($input: StudioCreateInput!) {
          studioCreate(input: $input) {
            id
            name
          }
        }
        """
        input_dict: dict = {"name": name, "stash_ids": stash_ids}
        if urls:
            input_dict["urls"] = urls
        elif url:
            input_dict["url"] = url
        if parent_id:
            input_dict["parent_id"] = parent_id
        data = await self._execute(query, {"input": input_dict}, priority=Priority.CRITICAL)
        return data["studioCreate"]

    # ==================== Configuration ====================

    async def get_stashbox_connections(self) -> list[dict]:
        """Get configured stash-box connections."""
        query = """
        query StashBoxConnections {
          configuration {
            general {
              stashBoxes {
                endpoint
                api_key
                name
                max_requests_per_minute
              }
            }
          }
        }
        """
        data = await self._execute(query)
        return data["configuration"]["general"]["stashBoxes"]

    # ==================== Scene Query Methods ====================

    async def get_scenes_for_fingerprinting(
        self,
        updated_after: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[dict], int]:
        """
        Get scenes with full metadata for fingerprinting.
        Returns (scenes, total_count).
        """
        query = """
        query ScenesForFingerprinting($filter: FindFilterType, $scene_filter: SceneFilterType) {
          findScenes(filter: $filter, scene_filter: $scene_filter) {
            count
            scenes {
              id
              title
              date
              updated_at
              studio {
                id
                name
              }
              performers {
                id
                name
              }
              files {
                id
                path
                duration
                width
                height
              }
              stash_ids {
                endpoint
                stash_id
              }
            }
          }
        }
        """
        # Explicit stable sort is required here: these results are walked
        # page-by-page across multiple separate requests (sometimes minutes
        # or hours apart, e.g. resuming a fingerprint job after a restart).
        # Without a deterministic order, Stash's default ordering can shift
        # between requests (ties broken differently, scenes updated mid-walk),
        # causing the same scene to appear on more than one page -- which
        # silently inflates a caller's processed-count past its own total.
        filter_input = {"per_page": limit, "page": (offset // limit) + 1, "sort": "id", "direction": "ASC"}
        scene_filter = {}

        if updated_after:
            scene_filter["updated_at"] = {"value": updated_after, "modifier": "GREATER_THAN"}

        data = await self._execute(query, {"filter": filter_input, "scene_filter": scene_filter})
        return data["findScenes"]["scenes"], data["findScenes"]["count"]

    async def get_all_scene_ids(self) -> set[int]:
        """Get the set of every scene ID currently in Stash.

        IDs only, in a single request -- cheap enough to call on every
        fingerprint-status check, used to detect scene_fingerprints rows
        that have gone orphaned (their scene was deleted from Stash) rather
        than trusting a raw count that orphans would inflate.
        """
        query = """
        query AllSceneIds($filter: FindFilterType) {
          findScenes(filter: $filter) {
            scenes { id }
          }
        }
        """
        data = await self._execute(query, {"filter": {"per_page": -1}})
        return {int(s["id"]) for s in data["findScenes"]["scenes"]}

    async def get_all_scene_file_signatures(self) -> dict:
        """{scene id: FileSignature of its primary file} for every scene, in a single request -- what
        scene_file_signature.reconcile_scene_signatures compares the cached faces against."""
        from scene_file_signature import signature_from_scene
        query = """
        query AllSceneFiles($filter: FindFilterType) {
          findScenes(filter: $filter) {
            scenes { id files { id duration } }
          }
        }
        """
        data = await self._execute(query, {"filter": {"per_page": -1}})
        out = {}
        for scene in data["findScenes"]["scenes"]:
            sig = signature_from_scene(scene)
            if sig is not None:
                out[int(scene["id"])] = sig
        return out

    async def get_scenes_with_fingerprints(
        self,
        updated_after: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[dict], int]:
        """
        Get scenes with file fingerprint hashes for stash-box matching.
        Returns (scenes, total_count).

        Each scene includes files[].fingerprints with type (md5/oshash/phash)
        and value, plus stash_ids showing which endpoints are already linked.
        """
        query = """
        query ScenesWithFingerprints($filter: FindFilterType, $scene_filter: SceneFilterType) {
          findScenes(filter: $filter, scene_filter: $scene_filter) {
            count
            scenes {
              id
              title
              updated_at
              files {
                id
                duration
                fingerprints {
                  type
                  value
                }
              }
              stash_ids {
                endpoint
                stash_id
              }
            }
          }
        }
        """
        # Explicit stable sort is required here: these results are walked
        # page-by-page across multiple separate requests (sometimes minutes
        # or hours apart, e.g. resuming a fingerprint job after a restart).
        # Without a deterministic order, Stash's default ordering can shift
        # between requests (ties broken differently, scenes updated mid-walk),
        # causing the same scene to appear on more than one page -- which
        # silently inflates a caller's processed-count past its own total.
        filter_input = {"per_page": limit, "page": (offset // limit) + 1, "sort": "id", "direction": "ASC"}
        scene_filter = {}

        if updated_after:
            scene_filter["updated_at"] = {"value": updated_after, "modifier": "GREATER_THAN"}

        data = await self._execute(query, {"filter": filter_input, "scene_filter": scene_filter})
        return data["findScenes"]["scenes"], data["findScenes"]["count"]

    async def get_scenes_without_performers(
        self,
        updated_after: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[dict], int]:
        """
        Get scenes with zero performers assigned, for Scene Face Matches.
        Returns (scenes, total_count).
        """
        query = """
        query ScenesWithoutPerformers($filter: FindFilterType, $scene_filter: SceneFilterType) {
          findScenes(filter: $filter, scene_filter: $scene_filter) {
            count
            scenes {
              id
              title
              updated_at
              files {
                id
                duration
                width
                height
              }
            }
          }
        }
        """
        # Same stable-sort rationale as get_scenes_with_fingerprints: this is
        # walked page-by-page across separate requests, so a deterministic
        # order is required to avoid a scene appearing on more than one page.
        filter_input = {"per_page": limit, "page": (offset // limit) + 1, "sort": "id", "direction": "ASC"}
        scene_filter = {"performer_count": {"value": 0, "modifier": "EQUALS"}}

        if updated_after:
            scene_filter["updated_at"] = {"value": updated_after, "modifier": "GREATER_THAN"}

        data = await self._execute(query, {"filter": filter_input, "scene_filter": scene_filter})
        return data["findScenes"]["scenes"], data["findScenes"]["count"]

    async def get_scene_stream_url(self, scene_id: str) -> Optional[str]:
        """Get the stream URL for a scene."""
        query = """
        query SceneStream($id: ID!) {
          findScene(id: $id) {
            id
            sceneStreams {
              url
              label
            }
          }
        }
        """
        data = await self._execute(query, {"id": scene_id})
        scene = data.get("findScene")
        if not scene or not scene.get("sceneStreams"):
            return None

        # Return first available stream
        streams = scene["sceneStreams"]
        return streams[0]["url"] if streams else None

    async def get_scene_by_id(self, scene_id: str) -> Optional[dict]:
        """Get a scene by ID with full metadata.

        Includes `sceneStreams` (multiple negotiated stream variants --
        direct file, HLS, WEBM/lower-res transcodes) alongside the single
        `paths.stream` direct-file URL -- Stash's own native player only
        ever uses `sceneStreams`, letting the browser fall back to a
        transcoded variant when the source codec (e.g. HEVC) isn't
        natively decodable. A consumer that renders `paths.stream` alone
        as a single `<video src>` will fail with "No video with
        supported format" on exactly the scenes Stash's own player
        transcodes around -- confirmed live via the Recommendations
        tab's scene-face-match detail view (see stash-sense-
        recommendations.js's renderSceneFaceMatchDetail)."""
        query = """
        query GetScene($id: ID!) {
          findScene(id: $id) {
            id
            title
            date
            updated_at
            paths {
              screenshot
              preview
              stream
            }
            sceneStreams {
              url
              mime_type
              label
            }
            studio {
              id
              name
            }
            performers {
              id
              name
            }
            files {
              id
              path
              size
              duration
              video_codec
              width
              height
              fingerprints {
                type
                value
              }
            }
            stash_ids {
              endpoint
              stash_id
            }
          }
        }
        """
        data = await self._execute(query, {"id": scene_id})
        return data.get("findScene")

    async def merge_scenes(
        self, source_ids: list[str], destination_id: str,
    ) -> dict:
        """Merge source scenes into destination scene via Stash's sceneMerge mutation."""
        query_count = """
        mutation SceneMerge($input: SceneMergeInput!) {
          sceneMerge(input: $input) {
            count
          }
        }
        """
        query_scene = """
        mutation SceneMerge($input: SceneMergeInput!) {
          sceneMerge(input: $input) {
            id
          }
        }
        """

        async def _execute_scene_merge(query: str, include_play_history: bool = True) -> dict:
            payload = {
                "source": source_ids,
                "destination": destination_id,
            }
            if include_play_history:
                payload["play_history"] = True
            variables = {"input": payload}
            return await self._execute(query, variables, priority=Priority.CRITICAL)

        # Try count-based response shape first; older/newer Stash schemas differ.
        try:
            data = await _execute_scene_merge(query_count, include_play_history=True)
        except RuntimeError as exc:
            msg = str(exc).lower()
            # Compatibility fallback: older schemas may not support play_history.
            if "play_history" in msg:
                logger.warning(
                    "sceneMerge rejected play_history; retrying without optional fields: %s",
                    exc,
                )
                try:
                    data = await _execute_scene_merge(query_count, include_play_history=False)
                except RuntimeError as exc_no_hist:
                    msg_no_hist = str(exc_no_hist).lower()
                    if "cannot query field" in msg_no_hist and "count" in msg_no_hist:
                        logger.warning(
                            "sceneMerge does not expose count after play_history fallback; "
                            "retrying with scene return type: %s",
                            exc_no_hist,
                        )
                        data = await _execute_scene_merge(query_scene, include_play_history=False)
                    else:
                        raise
            # Some schemas return a Scene from sceneMerge (no `count` field).
            elif "cannot query field" in msg and "count" in msg:
                logger.warning(
                    "sceneMerge does not expose count; retrying with scene return type: %s",
                    exc,
                )
                try:
                    data = await _execute_scene_merge(query_scene, include_play_history=True)
                except RuntimeError as exc_scene:
                    msg_scene = str(exc_scene).lower()
                    if "play_history" in msg_scene:
                        logger.warning(
                            "sceneMerge(scene return type) rejected play_history; retrying without it: %s",
                            exc_scene,
                        )
                        data = await _execute_scene_merge(query_scene, include_play_history=False)
                    else:
                        raise
            else:
                raise

        # Return whatever shape this Stash schema emits for sceneMerge.
        if not data.get("sceneMerge"):
            return {}
        return data.get("sceneMerge", {})

    async def destroy_scene(
        self, scene_id: str, delete_file: bool = False, delete_generated: bool = True,
    ) -> bool:
        """Delete a scene. Optionally deletes the underlying file."""
        query = """
        mutation SceneDestroy($input: SceneDestroyInput!) {
          sceneDestroy(input: $input)
        }
        """
        variables = {
            "input": {
                "id": scene_id,
                "delete_file": delete_file,
                "delete_generated": delete_generated,
            }
        }
        data = await self._execute(query, variables)
        return data.get("sceneDestroy", False)

    # ==================== Images ====================

    async def get_image_by_id(self, image_id: str) -> Optional[dict]:
        """Get an image by ID with paths and performers."""
        query = """
        query GetImage($id: ID!) {
          findImage(id: $id) {
            id
            title
            paths {
              image
              thumbnail
            }
            performers {
              id
              name
              image_path
            }
          }
        }
        """
        data = await self._execute(query, {"id": image_id})
        return data.get("findImage")

    # ==================== Galleries ====================

    async def get_gallery_by_id(self, gallery_id: str) -> Optional[dict]:
        """Get a gallery by ID with all images and performers."""
        # Gallery metadata
        gallery_query = """
        query GetGallery($id: ID!) {
          findGallery(id: $id) {
            id
            title
            image_count
            performers {
              id
              name
              image_path
            }
          }
        }
        """
        data = await self._execute(gallery_query, {"id": gallery_id})
        gallery = data.get("findGallery")
        if not gallery:
            return None

        # Fetch all images in this gallery via findImages with gallery filter
        image_count = gallery.get("image_count", 0)
        images_query = """
        query GetGalleryImages($gallery_id: [ID!]!, $per_page: Int!) {
          findImages(
            image_filter: { galleries: { value: $gallery_id, modifier: INCLUDES } }
            filter: { per_page: $per_page }
          ) {
            images {
              id
              title
              paths {
                image
                thumbnail
              }
              performers {
                id
                name
              }
            }
          }
        }
        """
        images_data = await self._execute(
            images_query,
            {"gallery_id": [gallery_id], "per_page": max(image_count, 100)},
        )
        gallery["images"] = images_data.get("findImages", {}).get("images", [])
        return gallery
