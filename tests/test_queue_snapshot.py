"""Queue visibility through public APIs with real persisted queue state."""

import asyncio
import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from server.models import TaskType
from server.queue_manager import QueueManager


@pytest.fixture
def queue_api(tmp_path, monkeypatch):
    import server.app as app_module
    import server.routes as routes

    queue = QueueManager(tmp_path / "queue.json")
    monkeypatch.setattr(app_module, "queue_manager", queue)
    monkeypatch.setattr(routes, "get_queue_manager", app_module.get_queue_manager)
    shutdown = asyncio.Event()
    shutdown.set()  # Finish streams after their initial snapshot; no worker/model startup.
    monkeypatch.setattr(app_module, "shutdown_event", shutdown)
    monkeypatch.setattr(routes, "get_shutdown_event", app_module.get_shutdown_event)
    app = FastAPI()
    app.include_router(routes.router)
    with TestClient(app) as client:
        yield queue, client


def test_status_lists_running_and_fifo_waiting_jobs_without_internal_payloads(queue_api):
    queue, client = queue_api
    running = queue.add_task(TaskType.GENERATE_ALL_IMAGES, {
        "run_id": "gallery-a", "images_per_prompt": 2, "max_prompts": 5,
        "grammar": "PRIVATE GRAMMAR", "internal_path": "/private/model",
    })
    queue.get_next_task()
    queue.update_task_pid(running.id, 987654)
    first = queue.add_task(TaskType.GENERATE_PIPELINE, {
        "prompt": "A red fox beside a river", "count": 7, "seed": 0,
        "grammar": "PRIVATE GRAMMAR",
    })
    second = queue.add_task(TaskType.ENHANCE_IMAGE, {
        "run_id": "gallery-b", "prompt_idx": 2, "image_idx": 0, "softness": 0.5,
    })

    response = client.get("/api/status")
    assert response.status_code == 200
    status = response.json()
    assert [task["id"] for task in status["pending"]] == [first.id, second.id]
    assert status["current_task"]["id"] == running.id
    assert status["current_task"]["run_id"] == "gallery-a"
    assert status["current_task"]["settings"] == {"images_per_prompt": 2, "max_prompts": 5}
    assert status["pending"][0]["preview"] == "A red fox beside a river"
    assert status["pending"][0]["settings"] == {"count": 7, "seed": 0}
    assert status["pending"][1]["preview"] == "Prompt 3 · image 1"
    assert (status["queue_length"], status["pending_count"], status["completed_count"]) == (3, 2, 0)
    assert "PRIVATE GRAMMAR" not in response.text
    assert "/private/model" not in response.text
    assert "987654" not in response.text
    assert "params" not in status["current_task"]


def test_initial_sse_snapshot_matches_rest_including_pending_jobs(queue_api):
    queue, client = queue_api
    queue.add_task(TaskType.GENERATE_PIPELINE, {"prompt": "A fox", "count": 7})
    queue.get_next_task()
    queue.add_task(TaskType.GENERATE_FROM_GRAMMAR, {
        "title": "Moonlit lake", "grammar": "DO NOT EXPOSE GRAMMAR",
    })
    expected = client.get("/api/status").json()
    with client.stream("GET", "/api/events") as response:
        assert response.status_code == 200
        payloads = [json.loads(line[6:]) for line in response.iter_lines()
                    if line.startswith("data: ")]
    assert payloads == [expected]


def test_reading_queue_state_returns_a_detached_consistent_snapshot(queue_api):
    queue, client = queue_api
    task = queue.add_task(TaskType.GENERATE_PIPELINE, {"prompt": "Original prompt"})
    snapshot = queue.get_state()
    queue.get_next_task()
    assert len(snapshot.pending) == 1
    assert snapshot.pending[0].status == "pending"
    assert snapshot.current_task is None

    snapshot.pending[0].params["prompt"] = "Changed outside the queue"
    snapshot.pending[0].progress.current = 99
    current = client.get("/api/status").json()["current_task"]
    assert current["id"] == task.id
    assert current["preview"] == "Original prompt"
    assert current["progress"]["current"] == 0


def test_clear_waiting_jobs_keeps_current_job_visible_then_returns_empty_state(queue_api):
    queue, client = queue_api
    running = queue.add_task(TaskType.GENERATE_ALL_IMAGES, {"run_id": "gallery-a"})
    queue.get_next_task()
    queue.add_task(TaskType.ENHANCE_ALL_IMAGES, {"run_id": "gallery-a"})
    queue.add_task(TaskType.GENERATE_PIPELINE, {"prompt": "Another scene"})

    assert client.post("/api/queue/clear").status_code == 200
    status = client.get("/api/status").json()
    assert status["current_task"]["id"] == running.id
    assert status["current_task"]["status"] == "running"
    assert status["pending"] == []
    assert (status["queue_length"], status["pending_count"]) == (1, 0)

    queue.complete_task(running.id)
    assert client.get("/api/status").json() == {
        "queue_length": 0, "current_task": None, "pending": [],
        "pending_count": 0, "completed_count": 1,
    }


@pytest.mark.parametrize("terminal", ["complete", "fail", "cancel"])
def test_terminal_jobs_leave_snapshot_and_next_waiting_job_becomes_current(queue_api, terminal):
    queue, client = queue_api
    running = queue.add_task(TaskType.GENERATE_PIPELINE, {"prompt": "First"})
    queue.get_next_task()
    next_job = queue.add_task(TaskType.GENERATE_PIPELINE, {"prompt": "Second"})
    last_job = queue.add_task(TaskType.GENERATE_PIPELINE, {"prompt": "Third"})
    if terminal == "complete":
        queue.complete_task(running.id)
    elif terminal == "fail":
        queue.fail_task(running.id, "Synthetic failure")
    else:
        queue.cancel_task(running.id)
    queue.get_next_task()

    status = client.get("/api/status").json()
    assert status["current_task"]["id"] == next_job.id
    assert [task["id"] for task in status["pending"]] == [last_job.id]
    assert status["completed_count"] == 1
