"""Server-side history for the dashboard's photo Identify page.

Every photo identified there is kept with its source, a small thumbnail, the reduced-size picture and the
result, so the history is the same on every device that opens the dashboard. It lives in its own SQLite file
(identify_history.db in the data directory) so it is independent of stash_sense.db and its schema versions.

The picture travels as base64 inside JSON because the plugin's proxy to this sidecar only carries JSON.
"""

import base64
import binascii
import contextlib
import json
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter(tags=["identify-history"])

MAX_ENTRIES = 1000
MAX_ENTRY_BYTES = 512 * 1024          # entry json: result + thumbnail
MAX_IMAGE_BYTES = 8 * 1024 * 1024
_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS entries (
    id TEXT PRIMARY KEY,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    entry TEXT NOT NULL,
    image BLOB,
    image_type TEXT
);
CREATE INDEX IF NOT EXISTS idx_entries_created ON entries(created_at DESC);
"""


class HistoryStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    @contextlib.contextmanager
    def _connect(self):
        """A connection that commits on success, rolls back on error, and is always closed."""
        conn = sqlite3.connect(str(self.path), timeout=10)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            with conn:
                yield conn
        finally:
            conn.close()

    def list(self) -> tuple[list[dict], int]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT id, created_at, updated_at, entry, COALESCE(LENGTH(image), 0) "
                "FROM entries ORDER BY created_at DESC"
            ).fetchall()
        out, total = [], 0
        for id_, created, updated, entry_json, image_len in rows:
            try:
                entry = json.loads(entry_json)
            except ValueError:
                continue
            entry.update({"id": id_, "createdAt": int(created), "updatedAt": int(updated), "storedBytes": image_len})
            out.append(entry)
            total += image_len
        return out, total

    def image(self, id_: str) -> Optional[tuple[str, bytes]]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT image_type, image FROM entries WHERE id = ?", (id_,)).fetchone()
        if not row or row[1] is None:
            return None
        return row[0] or "image/jpeg", bytes(row[1])

    def save(self, id_: str, entry: dict, image: Optional[bytes], image_type: str) -> int:
        """Insert or update. An update without an image keeps the stored picture."""
        now = int(time.time() * 1000)
        created = int(entry.get("createdAt") or now)
        blob = json.dumps(entry, separators=(",", ":"))
        with self._lock, self._connect() as conn:
            exists = conn.execute("SELECT 1 FROM entries WHERE id = ?", (id_,)).fetchone()
            if not exists:
                count = conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0]
                if count >= MAX_ENTRIES:
                    raise HistoryFull()
                conn.execute(
                    "INSERT INTO entries (id, created_at, updated_at, entry, image, image_type) VALUES (?,?,?,?,?,?)",
                    (id_, created, now, blob, image, image_type if image else None),
                )
            elif image is not None:
                conn.execute(
                    "UPDATE entries SET updated_at=?, entry=?, image=?, image_type=? WHERE id=?",
                    (now, blob, image, image_type, id_),
                )
            else:
                conn.execute("UPDATE entries SET updated_at=?, entry=? WHERE id=?", (now, blob, id_))
        return now

    def delete(self, id_: str) -> bool:
        with self._lock, self._connect() as conn:
            return conn.execute("DELETE FROM entries WHERE id = ?", (id_,)).rowcount > 0

    def clear(self) -> int:
        with self._lock:
            with self._connect() as conn:
                n = conn.execute("DELETE FROM entries").rowcount
            # Give the space back; VACUUM cannot run inside a transaction.
            vac = sqlite3.connect(str(self.path), timeout=10, isolation_level=None)
            try:
                vac.execute("VACUUM")
            finally:
                vac.close()
            return n


class HistoryFull(Exception):
    pass


_store: Optional[HistoryStore] = None


def init_identify_history(data_dir) -> None:
    global _store
    _store = HistoryStore(Path(data_dir) / "identify_history.db")


def _get() -> HistoryStore:
    if _store is None:
        raise HTTPException(status_code=503, detail="Identify history is not initialised")
    return _store


def _check_id(id_: str) -> str:
    if not _ID_RE.match(id_ or ""):
        raise HTTPException(status_code=400, detail="Invalid history id")
    return id_


class SaveRequest(BaseModel):
    entry: dict[str, Any] = Field(description="Entry metadata: source, status, result, thumbnail, timestamps")
    image_base64: Optional[str] = Field(None, description="Reduced-size picture; omit to keep the stored one")
    image_type: str = Field("image/jpeg", max_length=40)


@router.get("/identify/history")
def list_history():
    entries, total = _get().list()
    return {"entries": entries, "count": len(entries), "total_bytes": total, "max_entries": MAX_ENTRIES}


@router.get("/identify/history/{entry_id}/image")
def get_history_image(entry_id: str):
    found = _get().image(_check_id(entry_id))
    if not found:
        raise HTTPException(status_code=404, detail="No stored image for this entry")
    content_type, data = found
    return {"content_type": content_type, "image_base64": base64.b64encode(data).decode("ascii")}


@router.put("/identify/history/{entry_id}")
def save_history_entry(entry_id: str, request: SaveRequest):
    _check_id(entry_id)
    if not isinstance(request.entry, dict):
        raise HTTPException(status_code=400, detail="entry must be an object")
    if len(json.dumps(request.entry)) > MAX_ENTRY_BYTES:
        raise HTTPException(status_code=413, detail="Entry is too large")
    image = None
    if request.image_base64:
        try:
            image = base64.b64decode(request.image_base64, validate=True)
        except (binascii.Error, ValueError):
            raise HTTPException(status_code=400, detail="image_base64 is not valid base64")
        if len(image) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail="Image is too large")
        if not request.image_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="image_type must be an image type")
    try:
        updated = _get().save(entry_id, request.entry, image, request.image_type)
    except HistoryFull:
        raise HTTPException(status_code=409, detail=f"History is full ({MAX_ENTRIES} entries); delete some first")
    return {"id": entry_id, "updated_at": updated}


@router.delete("/identify/history/{entry_id}")
def delete_history_entry(entry_id: str):
    # Deleting something already gone is fine: the goal state is reached.
    return {"deleted": _get().delete(_check_id(entry_id))}


@router.delete("/identify/history")
def clear_history():
    return {"deleted": _get().clear()}
