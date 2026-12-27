"""Funscript generation requests queue (FIFO, one at a time) instead of being rejected."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

import funscript_router as fr


@pytest.fixture(autouse=True)
def reset_state(monkeypatch):
    fr._tasks.clear()
    fr._pending.clear()
    fr._worker = None
    fr._work_available = asyncio.Event()

    client = MagicMock()
    client.get_scene_for_funscript = AsyncMock(
        side_effect=lambda sid: {
            "files": [{"duration": 60}],
            "sceneStreams": [{"label": "Direct stream", "url": f"http://stash/{sid}.mp4"}],
        }
    )
    monkeypatch.setattr(fr, "stash_client", client)
    yield
    if fr._worker is not None:
        fr._worker.cancel()


def _gated_run(monkeypatch):
    """Replace the subprocess run with one that blocks until released."""
    gates = {}
    order = []

    async def fake_run(task):
        order.append(task["scene_id"])
        gate = gates.setdefault(task["scene_id"], asyncio.Event())
        await gate.wait()
        task["status"] = "completed"
        task["funscripts"] = {"": {}}

    monkeypatch.setattr(fr, "_run_generation", fake_run)
    return gates, order


async def _settle():
    for _ in range(5):
        await asyncio.sleep(0)


async def test_second_request_is_queued_not_rejected(monkeypatch):
    gates, order = _gated_run(monkeypatch)

    first = await fr.generate(fr.GenerateRequest(scene_id="1"))
    second = await fr.generate(fr.GenerateRequest(scene_id="2"))
    third = await fr.generate(fr.GenerateRequest(scene_id="3"))
    await _settle()

    assert (await fr.status(first["task_id"])).status == "running"
    s2 = await fr.status(second["task_id"])
    s3 = await fr.status(third["task_id"])
    assert (s2.status, s2.queue_position) == ("queued", 1)
    assert (s3.status, s3.queue_position) == ("queued", 2)
    assert order == ["1"]

    gates.setdefault("1", asyncio.Event()).set()
    await _settle()
    assert (await fr.status(first["task_id"])).status == "completed"
    assert (await fr.status(second["task_id"])).status == "running"
    assert (await fr.status(third["task_id"])).queue_position == 1

    gates.setdefault("2", asyncio.Event()).set()
    gates.setdefault("3", asyncio.Event()).set()
    await _settle()
    assert order == ["1", "2", "3"]
    assert (await fr.status(third["task_id"])).status == "completed"


async def test_same_scene_requested_twice_reuses_the_task(monkeypatch):
    _gated_run(monkeypatch)

    first = await fr.generate(fr.GenerateRequest(scene_id="1"))
    again = await fr.generate(fr.GenerateRequest(scene_id="1"))

    assert again["task_id"] == first["task_id"]
    assert len(fr._tasks) == 1


async def test_crashed_task_does_not_stop_the_queue(monkeypatch):
    done = []

    async def fake_run(task):
        if task["scene_id"] == "1":
            raise RuntimeError("boom")
        task["status"] = "completed"
        done.append(task["scene_id"])

    monkeypatch.setattr(fr, "_run_generation", fake_run)

    first = await fr.generate(fr.GenerateRequest(scene_id="1"))
    second = await fr.generate(fr.GenerateRequest(scene_id="2"))
    await _settle()

    s1 = await fr.status(first["task_id"])
    assert s1.status == "failed" and "boom" in s1.error
    assert (await fr.status(second["task_id"])).status == "completed"
    assert done == ["2"]
