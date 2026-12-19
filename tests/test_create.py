import json
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from server import app, routes
from server.queue_manager import QueueManager


@pytest.fixture
def studio(tmp_path, monkeypatch):
    queue = QueueManager(tmp_path / "queue.json")
    paths = SimpleNamespace(prompts_dir=tmp_path / "prompts", generated_dir=tmp_path)
    paths.prompts_dir.mkdir()
    monkeypatch.setattr(routes, "get_queue_manager", lambda: queue)
    monkeypatch.setattr(routes, "paths", paths)
    app = FastAPI()
    app.include_router(routes.router)
    with TestClient(app) as client:
        yield client, queue, paths


def test_direct_job_preserves_literal_prompt_and_validates_settings(studio):
    client, queue, _ = studio
    data = {"prompt": " #sky#\n[blue] ", "images_per_prompt": 4, "seed": 0}
    for bad in [{"prompt": "  "}, {"images_per_prompt": 0}, {"width": 513}, {"temperature": 1}]:
        assert client.post("/api/generate-direct", json=data | bad).status_code in (400, 422)
    assert client.post("/api/generate-direct", json=data).status_code == 200
    job, = queue.get_state().pending
    assert job.type == "generate_direct"
    assert job.params == data | {"width": 864, "height": 1152}
    assert client.get("/api/status").json()["pending"][0]["settings"]["images_per_prompt"] == 4


def test_recent_shows_individual_images_newest_first(studio):
    import os
    client, _, paths = studio
    run = paths.prompts_dir / "20261219_111111_test"
    run.mkdir()
    (run / "image.metaprompt.json").write_text(json.dumps({"prefix": "image"}))
    for i in [1, 0]:
        path = run / f"image_0_{i}.png"
        path.touch()
        os.utime(path, (100 + i, 100 + i))
    (run / "preview.png").touch()
    response = client.get("/api/recent-images")
    assert response.status_code == 200
    assert [(item["run_id"], item["filename"]) for item in response.json()] == [
        (run.name, "image_0_1.png"), (run.name, "image_0_0.png")
    ]


def test_grammar_preview_without_queue_and_optional_render(studio):
    client, queue, _ = studio
    grammar = '{"origin":["A red kite."]}'
    assert client.post("/api/grammar-preview", json={"grammar": "{}"}).status_code == 400
    assert client.post("/api/grammar-preview", json={"grammar": grammar}).json() == ["A red kite."] * 3
    assert not queue.get_state().pending
    response = client.post("/api/generate-from-grammar", json={
        "grammar": grammar, "generate_images": True, "count": 3,
    })
    assert response.status_code == 200
    assert queue.get_state().pending[0].params["generate_images"]


def test_gallery_keeps_prompt_numbers_for_large_batches(studio):
    client, _, paths = studio
    run = paths.prompts_dir / "20261219_111111_batch"
    run.mkdir()
    (run / "image.metaprompt.json").write_text(json.dumps({"prefix": "image", "count": 12}))
    for i in range(12):
        (run / f"image_{i}.txt").write_text(f"Caption {i}!")
    gallery = client.get("/gallery/" + run.name).text
    assert gallery.index("Caption 2!") < gallery.index("Caption 10!")


def test_variations_render_fails_before_inkling_if_checkpoint_missing(studio, monkeypatch):
    from dataclasses import replace
    from config import settings
    from pipeline import PipelineExecutor

    _, _, paths = studio
    missing = paths.generated_dir / "missing"
    monkeypatch.setattr(settings, "image_generation", replace(settings.image_generation, model_path=missing))
    def unexpected_request(*args, **kwargs):
        pytest.fail("Contacted LM Studio before validating the image model")
    monkeypatch.setattr("requests.get", unexpected_request)
    monkeypatch.setattr("requests.post", unexpected_request)
    result = PipelineExecutor().run_full_pipeline("Tea", generate_images=True, no_cache=True)
    assert not result.success and str(missing) in result.error
