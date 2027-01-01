"""Tests for the server-side Identify history."""
import base64

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import identify_history as ih


@pytest.fixture
def client(tmp_path):
    ih.init_identify_history(tmp_path)
    app = FastAPI()
    app.include_router(ih.router)
    return TestClient(app)


def _entry(created=1000, **kw):
    return {"source": {"kind": "upload", "name": "a.jpg"}, "status": "done", "createdAt": created, "thumb": "data:image/jpeg;base64,AA==", "result": {"faces": [], "face_count": 0}, **kw}


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def test_empty_list(client):
    r = client.get("/identify/history")
    assert r.status_code == 200
    assert r.json()["entries"] == [] and r.json()["total_bytes"] == 0


def test_save_list_and_image_roundtrip(client):
    r = client.put("/identify/history/abc-123", json={"entry": _entry(), "image_base64": _b64(b"JPEGDATA")})
    assert r.status_code == 200 and r.json()["updated_at"] > 0
    listed = client.get("/identify/history").json()
    assert listed["count"] == 1 and listed["total_bytes"] == 8
    e = listed["entries"][0]
    assert e["id"] == "abc-123" and e["status"] == "done" and e["storedBytes"] == 8 and e["updatedAt"] > 0
    img = client.get("/identify/history/abc-123/image").json()
    assert base64.b64decode(img["image_base64"]) == b"JPEGDATA" and img["content_type"] == "image/jpeg"


def test_list_is_newest_first(client):
    client.put("/identify/history/old-one", json={"entry": _entry(created=1000)})
    client.put("/identify/history/new-one", json={"entry": _entry(created=2000)})
    assert [e["id"] for e in client.get("/identify/history").json()["entries"]] == ["new-one", "old-one"]


def test_update_without_image_keeps_stored_image(client):
    client.put("/identify/history/abc-123", json={"entry": _entry(status="running"), "image_base64": _b64(b"PIC")})
    client.put("/identify/history/abc-123", json={"entry": _entry(status="done")})
    e = client.get("/identify/history").json()["entries"][0]
    assert e["status"] == "done"
    assert base64.b64decode(client.get("/identify/history/abc-123/image").json()["image_base64"]) == b"PIC"


def test_update_replaces_image_when_given(client):
    client.put("/identify/history/abc-123", json={"entry": _entry(), "image_base64": _b64(b"ONE")})
    client.put("/identify/history/abc-123", json={"entry": _entry(), "image_base64": _b64(b"TWO!"), "image_type": "image/png"})
    img = client.get("/identify/history/abc-123/image").json()
    assert base64.b64decode(img["image_base64"]) == b"TWO!" and img["content_type"] == "image/png"


def test_missing_image_is_404(client):
    client.put("/identify/history/abc-123", json={"entry": _entry()})
    assert client.get("/identify/history/abc-123/image").status_code == 404
    assert client.get("/identify/history/nope-nope/image").status_code == 404


def test_delete_one_and_all(client):
    for i in ("aaaa", "bbbb", "cccc"):
        client.put(f"/identify/history/{i}", json={"entry": _entry(), "image_base64": _b64(b"x")})
    assert client.delete("/identify/history/aaaa").json() == {"deleted": True}
    assert client.delete("/identify/history/aaaa").json() == {"deleted": False}   # idempotent
    assert client.get("/identify/history").json()["count"] == 2
    assert client.delete("/identify/history").json() == {"deleted": 2}
    assert client.get("/identify/history").json()["count"] == 0
    assert client.get("/identify/history/bbbb/image").status_code == 404


@pytest.mark.parametrize("bad", ["abc", "a" * 65, "has space", "semi;colon", "dot.dot"])
def test_invalid_ids_rejected(client, bad):
    assert client.put(f"/identify/history/{bad}", json={"entry": _entry()}).status_code in (400, 404)
    assert client.delete(f"/identify/history/{bad}").status_code in (400, 404)


def test_bad_payloads(client):
    assert client.put("/identify/history/abc-123", json={"entry": _entry(), "image_base64": "!!notbase64"}).status_code == 400
    assert client.put("/identify/history/abc-123", json={"entry": _entry(), "image_base64": _b64(b"x"), "image_type": "text/html"}).status_code == 400
    assert client.put("/identify/history/abc-123", json={"entry": "nope"}).status_code == 422
    big = _entry(result={"blob": "x" * (ih.MAX_ENTRY_BYTES + 1)})
    assert client.put("/identify/history/abc-123", json={"entry": big}).status_code == 413


def test_image_too_large(client, monkeypatch):
    monkeypatch.setattr(ih, "MAX_IMAGE_BYTES", 10)
    assert client.put("/identify/history/abc-123", json={"entry": _entry(), "image_base64": _b64(b"x" * 11)}).status_code == 413


def test_history_full_blocks_new_but_not_updates(client, monkeypatch):
    monkeypatch.setattr(ih, "MAX_ENTRIES", 2)
    client.put("/identify/history/aaaa", json={"entry": _entry()})
    client.put("/identify/history/bbbb", json={"entry": _entry()})
    assert client.put("/identify/history/cccc", json={"entry": _entry()}).status_code == 409
    assert client.put("/identify/history/aaaa", json={"entry": _entry(status="error")}).status_code == 200


def test_persists_across_store_instances(tmp_path):
    ih.init_identify_history(tmp_path)
    ih._store.save("abc-123", _entry(), b"PIC", "image/jpeg")
    ih.init_identify_history(tmp_path)
    assert ih._store.image("abc-123") == ("image/jpeg", b"PIC")
