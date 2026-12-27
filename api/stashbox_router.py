"""StashBox and Stash performer management API endpoints.

Provides routes for fetching performer data from StashBox, searching
local Stash performers, creating performers from StashBox data, and
linking performers to scenes.
"""

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from stashbox_utils import _get_stashbox_client, _get_endpoint_url
from stashbox_connection_manager import get_connection_manager

logger = logging.getLogger(__name__)

router = APIRouter(tags=["stashbox"])

# Module-level globals set by init
_stash_url = ""
_stash_api_key = ""


def init_stashbox_router(stash_url: str, stash_api_key: str):
    """Initialize the stashbox router with runtime dependencies."""
    global _stash_url, _stash_api_key
    _stash_url = stash_url
    _stash_api_key = stash_api_key


# ==================== Pydantic Models ====================


class StashBoxPerformerResponse(BaseModel):
    """Performer data from StashBox, mapped to Stash's PerformerCreateInput field names."""
    name: str
    disambiguation: Optional[str] = None
    alias_list: list[str] = []
    gender: Optional[str] = None
    birthdate: Optional[str] = None
    death_date: Optional[str] = None
    ethnicity: Optional[str] = None
    country: Optional[str] = None
    eye_color: Optional[str] = None
    hair_color: Optional[str] = None
    height_cm: Optional[int] = None
    measurements: Optional[str] = None
    fake_tits: Optional[str] = None
    career_length: Optional[str] = None
    tattoos: Optional[str] = None
    piercings: Optional[str] = None
    details: Optional[str] = None
    urls: list[str] = []
    image: Optional[str] = None
    weight: Optional[int] = None
    stash_ids: list[dict] = []


class SearchPerformersRequest(BaseModel):
    query: str


class StashIdResult(BaseModel):
    endpoint: str
    stash_id: str


class SearchPerformerResult(BaseModel):
    id: str
    name: str
    disambiguation: Optional[str] = None
    alias_list: list[str] = []
    image_path: Optional[str] = None
    stash_ids: list[StashIdResult] = []


class CreatePerformerRequest(BaseModel):
    # Optional: omitted (or empty) when the caller is staging the performer
    # into an already-open edit form instead of assigning it to the scene
    # or image directly -- see the "Add performer to scene/image" guard
    # below. At most one of scene_id/image_id is set by any caller.
    scene_id: Optional[str] = None
    image_id: Optional[str] = None
    endpoint: str
    stashdb_id: str


class CreatePerformerResponse(BaseModel):
    performer_id: str
    name: str
    success: bool


class CreatePerformerFromCatalogueRequest(BaseModel):
    """Create a Stash performer from a non-stash-box catalogue match (e.g.
    seekfans) -- there's no GraphQL API to re-fetch full metadata from like
    the stashbox flow above, so the caller (plugin JS, which already has
    this match's data from the identify response) sends along what little
    the database actually has: name/country/image_url plus the catalogue
    site's own page and, when the source has one, a link to the actual
    external content site (e.g. onlyfans.com)."""
    scene_id: Optional[str] = None
    image_id: Optional[str] = None
    source: str = Field(description="Catalogue source name, e.g. 'seekfans'")
    name: str
    country: Optional[str] = None
    image_url: Optional[str] = Field(None, description="Cover image URL, downloaded by Stash itself on create")
    catalogue_url: Optional[str] = Field(None, description="The catalogue site's own profile page, e.g. seekfans.com/onlyfans/<user>")
    profile_url: Optional[str] = Field(None, description="Link to the actual external content site, e.g. onlyfans.com/<user> -- not every source has one")
    original_name: Optional[str] = Field(None, description="Set only when settings.py's prefer_western_names swapped `name` for a western alias -- the original (usually non-Latin-script) name, added as an alias on create so it isn't lost.")


class LinkPerformerRequest(BaseModel):
    # Optional: same reasoning as CreatePerformerRequest.scene_id/image_id above.
    scene_id: Optional[str] = None
    image_id: Optional[str] = None
    performer_id: str
    stash_ids: list[dict] = []
    update_metadata: bool = False


class LinkPerformerResponse(BaseModel):
    success: bool


# ==================== Helper Functions ====================


def _map_stashbox_to_stash(performer: dict, endpoint_url: str, stashdb_id: str) -> StashBoxPerformerResponse:
    """Map StashBox performer fields to Stash's PerformerCreateInput field names."""
    # breast_type mapping
    breast_type = performer.get("breast_type")
    fake_tits = None
    if breast_type:
        fake_tits = {"NATURAL": "Natural", "FAKE": "Augmented"}.get(breast_type.upper())

    # measurements: "{band}{cup}-{waist}-{hip}"
    cup = performer.get("cup_size")
    band = performer.get("band_size")
    waist = performer.get("waist_size")
    hip = performer.get("hip_size")
    measurements = None
    if any([cup, band, waist, hip]):
        bust = f"{band or ''}{cup or ''}"
        parts = [bust, str(waist) if waist else "", str(hip) if hip else ""]
        measurements = "-".join(parts).strip("-") or None

    # career_length: "YYYY-YYYY" or "YYYY-"
    start = performer.get("career_start_year")
    end = performer.get("career_end_year")
    career_length = None
    if start:
        career_length = f"{start}-{end}" if end else f"{start}-"

    # tattoos/piercings: "location: description" semicolon-separated
    def _format_body_mods(mods):
        if not mods:
            return None
        parts = []
        for mod in mods:
            loc = mod.get("location", "")
            desc = mod.get("description", "")
            if loc and desc:
                parts.append(f"{loc}: {desc}")
            elif loc:
                parts.append(loc)
            elif desc:
                parts.append(desc)
        return "; ".join(parts) if parts else None

    # urls: extract URL strings
    url_list = [u.get("url") for u in (performer.get("urls") or []) if u.get("url")]

    # image: first image URL
    images = performer.get("images") or []
    image_url = images[0].get("url") if images else None

    return StashBoxPerformerResponse(
        name=performer.get("name", ""),
        disambiguation=performer.get("disambiguation"),
        alias_list=performer.get("aliases") or [],
        gender=performer.get("gender"),
        birthdate=performer.get("birth_date"),
        death_date=performer.get("death_date"),
        ethnicity=performer.get("ethnicity"),
        country=performer.get("country"),
        eye_color=performer.get("eye_color"),
        hair_color=performer.get("hair_color"),
        height_cm=performer.get("height"),
        measurements=measurements,
        fake_tits=fake_tits,
        career_length=career_length,
        tattoos=_format_body_mods(performer.get("tattoos")),
        piercings=_format_body_mods(performer.get("piercings")),
        urls=url_list,
        image=image_url,
        stash_ids=[{"endpoint": endpoint_url, "stash_id": stashdb_id}],
    )



async def _raise_if_name_taken(stash_client, name: str, exc: RuntimeError) -> None:
    """Turn Stash's "performer with name 'X' already exists" create error into a 409 whose message says
    which performer is in the way and what to do, so the plugin can show it instead of a bare "Failed"
    (the old behaviour was an unhandled 500). Any other error is left to the caller to re-raise."""
    if "already exists" not in str(exc):
        return
    existing = None
    try:
        data = await stash_client._execute(
            """
            query FindByName($f: PerformerFilterType) {
                findPerformers(performer_filter: $f, filter: {per_page: 5}) {
                    performers { id name disambiguation stash_ids { endpoint } }
                }
            }
            """,
            {"f": {"name": {"value": name, "modifier": "EQUALS"}}},
        )
        found = data.get("findPerformers", {}).get("performers", [])
        existing = next((p for p in found if p.get("name") == name), found[0] if found else None)
    except Exception:
        logger.warning("Could not look up the performer blocking the create of %r", name, exc_info=True)
    where = f" (id {existing['id']})" if existing else ""
    raise HTTPException(
        status_code=409,
        detail=(
            f"A performer named '{name}' already exists in Stash{where}. "
            "Use \"Add as...\" to link this match to that performer, or rename or merge it first."
        ),
    )


async def _ensure_stashbox_connections() -> None:
    """Retry the stash-box config load if the sidecar started while Stash was unreachable."""
    try:
        await get_connection_manager().ensure_loaded()
    except RuntimeError:
        pass  # manager never initialised (no STASH_URL): the caller reports the endpoint as unknown


# ==================== Route Handlers ====================


@router.get("/stashbox/performer/{endpoint}/{stashdb_id}", response_model=StashBoxPerformerResponse)
async def get_stashbox_performer(endpoint: str, stashdb_id: str):
    """Get performer from StashBox, mapped to Stash field names."""
    await _ensure_stashbox_connections()
    client = _get_stashbox_client(endpoint)
    if not client:
        raise HTTPException(status_code=400, detail=f"Unknown or unconfigured endpoint: {endpoint}")

    performer = await client.get_performer(stashdb_id)
    if not performer:
        raise HTTPException(status_code=404, detail="Performer not found on StashBox")

    endpoint_url = _get_endpoint_url(endpoint)
    if not endpoint_url:
        raise HTTPException(status_code=400, detail=f"Unknown endpoint: {endpoint}")
    return _map_stashbox_to_stash(performer, endpoint_url, stashdb_id)


@router.post("/stash/search-performers", response_model=list[SearchPerformerResult])
async def search_stash_performers(request: SearchPerformersRequest):
    """Search performers in local Stash library."""
    if not _stash_url:
        raise HTTPException(status_code=400, detail="STASH_URL not configured")

    from stash_client_unified import StashClientUnified
    stash_client = StashClientUnified(_stash_url, _stash_api_key)

    query = """
    query FindPerformers($filter: FindFilterType) {
        findPerformers(filter: $filter) {
            performers {
                id name disambiguation alias_list image_path
                stash_ids { endpoint stash_id }
            }
        }
    }
    """
    data = await stash_client._execute(query, {
        "filter": {"q": request.query, "per_page": 10, "sort": "name", "direction": "ASC"}
    })
    performers = data.get("findPerformers", {}).get("performers", [])
    return [SearchPerformerResult(**p) for p in performers]


@router.post("/stash/create-performer", response_model=CreatePerformerResponse)
async def create_performer_from_stashbox(request: CreatePerformerRequest):
    """Create a performer in Stash from StashBox data, then add to scene."""
    if not _stash_url:
        raise HTTPException(status_code=400, detail="STASH_URL not configured")

    # 1. Fetch performer data from StashBox
    await _ensure_stashbox_connections()
    client = _get_stashbox_client(request.endpoint)
    if not client:
        raise HTTPException(status_code=400, detail=f"Unknown or unconfigured endpoint: {request.endpoint}")

    performer = await client.get_performer(request.stashdb_id)
    if not performer:
        raise HTTPException(status_code=404, detail="Performer not found on StashBox")

    endpoint_url = _get_endpoint_url(request.endpoint)
    if not endpoint_url:
        raise HTTPException(status_code=400, detail=f"Unknown endpoint: {request.endpoint}")
    mapped = _map_stashbox_to_stash(performer, endpoint_url, request.stashdb_id)

    # 2. Create performer in Stash
    from stash_client_unified import StashClientUnified
    stash_client = StashClientUnified(_stash_url, _stash_api_key)

    create_input = {
        "name": mapped.name,
        "stash_ids": mapped.stash_ids,
    }
    # Add optional fields
    if mapped.disambiguation:
        create_input["disambiguation"] = mapped.disambiguation
    if mapped.alias_list:
        create_input["alias_list"] = mapped.alias_list
    if mapped.gender:
        create_input["gender"] = mapped.gender
    if mapped.birthdate:
        create_input["birthdate"] = mapped.birthdate
    if mapped.death_date:
        create_input["death_date"] = mapped.death_date
    if mapped.ethnicity:
        create_input["ethnicity"] = mapped.ethnicity
    if mapped.country:
        create_input["country"] = mapped.country
    if mapped.eye_color:
        create_input["eye_color"] = mapped.eye_color
    if mapped.hair_color:
        create_input["hair_color"] = mapped.hair_color
    if mapped.height_cm is not None:
        create_input["height_cm"] = mapped.height_cm
    if mapped.measurements:
        create_input["measurements"] = mapped.measurements
    if mapped.fake_tits:
        create_input["fake_tits"] = mapped.fake_tits
    if mapped.career_length:
        create_input["career_length"] = mapped.career_length
    if mapped.tattoos:
        create_input["tattoos"] = mapped.tattoos
    if mapped.piercings:
        create_input["piercings"] = mapped.piercings
    if mapped.image:
        create_input["image"] = mapped.image
    if mapped.urls:
        create_input["url"] = mapped.urls[0]  # Stash only accepts single URL on create

    create_query = """
    mutation PerformerCreate($input: PerformerCreateInput!) {
        performerCreate(input: $input) {
            id name
        }
    }
    """
    from rate_limiter import Priority
    try:
        data = await stash_client._execute(create_query, {"input": create_input}, priority=Priority.CRITICAL)
    except RuntimeError as exc:
        await _raise_if_name_taken(stash_client, mapped.name, exc)
        raise
    new_performer = data["performerCreate"]

    # 3. Add performer to scene/image, unless the caller is staging it into
    # an already-open edit form instead (scene_id/image_id omitted then).
    if request.scene_id:
        get_query = """
        query GetScene($id: ID!) {
            findScene(id: $id) { performers { id } }
        }
        """
        scene_data = await stash_client._execute(get_query, {"id": request.scene_id})
        current_ids = [p["id"] for p in scene_data["findScene"]["performers"]]
        if new_performer["id"] not in current_ids:
            current_ids.append(new_performer["id"])
            await stash_client.update_scene_performers(request.scene_id, current_ids)
    elif request.image_id:
        get_query = """
        query GetImage($id: ID!) {
            findImage(id: $id) { performers { id } }
        }
        """
        image_data = await stash_client._execute(get_query, {"id": request.image_id})
        current_ids = [p["id"] for p in image_data["findImage"]["performers"]]
        if new_performer["id"] not in current_ids:
            current_ids.append(new_performer["id"])
            await stash_client.update_image_performers(request.image_id, current_ids)

    return CreatePerformerResponse(
        performer_id=new_performer["id"],
        name=new_performer["name"],
        success=True,
    )


@router.post("/stash/create-performer-from-catalogue", response_model=CreatePerformerResponse)
async def create_performer_from_catalogue(request: CreatePerformerFromCatalogueRequest):
    """Create a performer in Stash from a non-stash-box catalogue match's
    limited metadata, then add to scene/image. Mirrors
    create_performer_from_stashbox's shape but has no external API to
    re-fetch full details from -- everything comes from the request
    itself (see CreatePerformerFromCatalogueRequest)."""
    if not _stash_url:
        raise HTTPException(status_code=400, detail="STASH_URL not configured")

    from stash_client_unified import StashClientUnified
    stash_client = StashClientUnified(_stash_url, _stash_api_key)

    # profile_url's path is the source account's own username/handle --
    # e.g. "https://onlyfans.com/trippie_bri" -> "trippie_bri" -- a much
    # more useful alias than the internal database id.
    alias_list = []
    if request.profile_url:
        handle = request.profile_url.rstrip("/").rsplit("/", 1)[-1]
        if handle:
            alias_list.append(handle)
    # The name this match's own display was swapped FROM (prefer_western_names)
    # -- kept as an alias so it isn't lost when the western name becomes
    # this new performer's main name.
    if request.original_name:
        alias_list.append(request.original_name)

    create_input = {
        "name": request.name,
        # No surrounding brackets -- Stash's own UI already wraps
        # disambiguation in round brackets for display, so a literal
        # "(Pornbox)" here renders as "((Pornbox))".
        "disambiguation": request.source.capitalize(),
    }
    if request.country:
        create_input["country"] = request.country
    if alias_list:
        create_input["alias_list"] = alias_list
    if request.image_url:
        create_input["image"] = request.image_url

    try:
        new_performer = await stash_client.create_performer(**create_input)
    except RuntimeError as exc:
        await _raise_if_name_taken(stash_client, request.name, exc)
        raise

    urls = [u for u in (request.profile_url, request.catalogue_url) if u]
    if urls:
        await stash_client.update_performer(new_performer["id"], urls=urls)

    if request.scene_id:
        get_query = """
        query GetScene($id: ID!) {
            findScene(id: $id) { performers { id } }
        }
        """
        scene_data = await stash_client._execute(get_query, {"id": request.scene_id})
        current_ids = [p["id"] for p in scene_data["findScene"]["performers"]]
        if new_performer["id"] not in current_ids:
            current_ids.append(new_performer["id"])
            await stash_client.update_scene_performers(request.scene_id, current_ids)
    elif request.image_id:
        get_query = """
        query GetImage($id: ID!) {
            findImage(id: $id) { performers { id } }
        }
        """
        image_data = await stash_client._execute(get_query, {"id": request.image_id})
        current_ids = [p["id"] for p in image_data["findImage"]["performers"]]
        if new_performer["id"] not in current_ids:
            current_ids.append(new_performer["id"])
            await stash_client.update_image_performers(request.image_id, current_ids)

    return CreatePerformerResponse(
        performer_id=new_performer["id"],
        name=new_performer["name"],
        success=True,
    )


@router.post("/stash/link-performer", response_model=LinkPerformerResponse)
async def link_performer_to_scene(request: LinkPerformerRequest):
    """Add an existing Stash performer to a scene. Optionally update stash_ids."""
    if not _stash_url:
        raise HTTPException(status_code=400, detail="STASH_URL not configured")

    from stash_client_unified import StashClientUnified
    stash_client = StashClientUnified(_stash_url, _stash_api_key)

    # Add performer to scene/image, unless the caller is staging it into an
    # already-open edit form instead (scene_id/image_id omitted then).
    if request.scene_id:
        get_query = """
        query GetScene($id: ID!) {
            findScene(id: $id) { performers { id } }
        }
        """
        scene_data = await stash_client._execute(get_query, {"id": request.scene_id})
        current_ids = [p["id"] for p in scene_data["findScene"]["performers"]]
        if request.performer_id not in current_ids:
            current_ids.append(request.performer_id)
            await stash_client.update_scene_performers(request.scene_id, current_ids)
    elif request.image_id:
        get_query = """
        query GetImage($id: ID!) {
            findImage(id: $id) { performers { id } }
        }
        """
        image_data = await stash_client._execute(get_query, {"id": request.image_id})
        current_ids = [p["id"] for p in image_data["findImage"]["performers"]]
        if request.performer_id not in current_ids:
            current_ids.append(request.performer_id)
            await stash_client.update_image_performers(request.image_id, current_ids)

    # Optionally update performer's stash_ids
    if request.update_metadata and request.stash_ids:
        # Get current stash_ids
        perf_query = """
        query GetPerformer($id: ID!) {
            findPerformer(id: $id) { stash_ids { endpoint stash_id } }
        }
        """
        perf_data = await stash_client._execute(perf_query, {"id": request.performer_id})
        current_stash_ids = perf_data["findPerformer"]["stash_ids"]

        # Merge new stash_ids (avoid duplicates)
        existing = {(s["endpoint"], s["stash_id"]) for s in current_stash_ids}
        merged = list(current_stash_ids)
        for new_sid in request.stash_ids:
            key = (new_sid["endpoint"], new_sid["stash_id"])
            if key not in existing:
                merged.append(new_sid)

        if len(merged) > len(current_stash_ids):
            await stash_client.update_performer(request.performer_id, stash_ids=merged)

    return LinkPerformerResponse(success=True)
