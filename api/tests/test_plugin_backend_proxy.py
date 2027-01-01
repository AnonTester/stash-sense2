"""The plugin backend's generic sidecar passthrough (used by the Next UI)."""

import importlib.util
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

BACKEND = Path(__file__).resolve().parents[2] / "plugin" / "stash_sense_backend.py"


@pytest.fixture(scope="module")
def backend():
    spec = importlib.util.spec_from_file_location("stash_sense_backend", BACKEND)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _resp(status=200, payload=None, text=""):
    r = MagicMock()
    r.status_code = status
    r.text = text
    r.json.return_value = payload if payload is not None else {}
    return r


def test_get_passes_through_status_and_json(backend):
    with patch.object(backend.requests, "request", return_value=_resp(200, {"total": 3})) as req:
        out = backend.proxy_request("http://sidecar:5000", "GET", "/recommendations/counts?x=1")
    assert out == {"status": 200, "data": {"total": 3}}
    assert req.call_args.args[:2] == ("GET", "http://sidecar:5000/recommendations/counts?x=1")
    assert "json" not in req.call_args.kwargs


def test_error_status_and_detail_are_preserved(backend):
    with patch.object(backend.requests, "request", return_value=_resp(409, {"detail": "already exists"})):
        out = backend.proxy_request("http://s", "POST", "/stash/create-performer", {"a": 1})
    assert out == {"status": 409, "data": {"detail": "already exists"}}


def test_post_sends_json_body(backend):
    with patch.object(backend.requests, "request", return_value=_resp(200, {})) as req:
        backend.proxy_request("http://s", "POST", "/queue", {"type": "x"})
    assert req.call_args.kwargs["json"] == {"type": "x"}


@pytest.mark.parametrize("path", [
    "http://evil/x", "//evil/x", "/recommendations/../etc", "relative", "/unknown/route", "/settings\\x", None, "",
])
def test_disallowed_paths_never_reach_the_network(backend, path):
    with patch.object(backend.requests, "request") as req:
        out = backend.proxy_request("http://s", "GET", path)
    assert out["status"] == 400
    req.assert_not_called()


def test_disallowed_method(backend):
    with patch.object(backend.requests, "request") as req:
        assert backend.proxy_request("http://s", "PATCH", "/health")["status"] == 405
    req.assert_not_called()


def test_connection_error_maps_to_502(backend):
    with patch.object(backend.requests, "request", side_effect=backend.requests.ConnectionError()):
        assert backend.proxy_request("http://s", "GET", "/health")["status"] == 502


def test_non_json_body_becomes_detail(backend):
    r = _resp(502, text="Bad gateway")
    r.json.side_effect = ValueError()
    with patch.object(backend.requests, "request", return_value=r):
        out = backend.proxy_request("http://s", "GET", "/health")
    assert out == {"status": 502, "data": {"detail": "Bad gateway"}}
