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


def test_studio_install_manifest_and_png_icons(studio):
    from io import BytesIO
    from PIL import Image

    client, _, _ = studio
    page = client.get("/index").text
    assert 'rel="manifest" href="/manifest.webmanifest"' in page
    assert 'href="/studio-180.png"' in page
    response = client.get("/manifest.webmanifest")
    assert response.headers["content-type"] == "application/manifest+json"
    manifest = response.json()
    assert manifest["start_url"] == "/index"
    assert manifest["display"] == "standalone"
    icons = {icon["sizes"]: icon["src"] for icon in manifest["icons"]}
    icons["180x180"] = "/studio-180.png"
    for size in (180, 192, 512):
        response = client.get(icons[f"{size}x{size}"])
        assert response.headers["content-type"] == "image/png"
        with Image.open(BytesIO(response.content)) as icon:
            assert icon.size == (size, size)
            icon.verify()
    assert client.get("/studio-99999.png").status_code == 404


def test_gallery_favorite_survives_app_restart_and_can_be_removed(studio):
    client, _, paths = studio
    run = paths.prompts_dir / "20261219_111111_batch"
    run.mkdir()
    (run / "image_0_0.png").touch()
    (run / "image_0_1.png").touch()
    url = f"/api/images/{run.name}/image_0_0.png"
    assert client.put(url + "/favorite", json=True).status_code == 200
    restarted = FastAPI()
    restarted.include_router(routes.router)
    with TestClient(restarted) as other:
        assert other.get(url).json()["favorite"] is True
        items = other.get("/api/images?favorites=true").json()["items"]
        assert [(i["filename"], i["favorite"]) for i in items] == [("image_0_0.png", True)]
        assert other.put(url + "/favorite", json=False).status_code == 200
        assert other.get("/api/images?favorites=true").json()["items"] == []
        assert other.put(url.replace("_0.png", "_9.png") + "/favorite", json=True).status_code == 404


def test_gallery_filters_intersect_before_pagination(studio):
    import os
    client, _, paths = studio
    for name in ["20261219_111111_batch", "20261219_111112_other"]:
        run = paths.prompts_dir / name
        run.mkdir()
        for i, (prompt, height) in enumerate([
            ("Blue sky", 512), ("Blue SKY", 512), ("Blue lake", 512),
            ("Blue sky", 768), ("Blue sky", 1024), ("Blue sky", 512),
        ]):
            image = run / f"image_{i}_0.png"
            image.touch()
            os.utime(image, (100+i, 100+i))
            image.with_suffix(".generation.json").write_text(json.dumps({
                "prompt": prompt, "width": 768, "height": height,
            }))
            if i != 5:
                client.put(f"/api/images/{name}/{image.name}/favorite", json=True)
    filters = dict(collection=name, q=" sky ", orientation="landscape", favorites=True, limit=1)
    first = client.get("/api/images", params=filters).json()
    assert first["collections"] == ["20261219_111112_other", "20261219_111111_batch"]
    second = client.get("/api/images", params=filters | {"cursor": first["next_cursor"]}).json()
    assert [(i["run_id"], i["filename"]) for i in first["items"] + second["items"]] == [
        (name, "image_1_0.png"), (name, "image_0_0.png")]
    assert second["next_cursor"] is None
    for orientation, index in [("portrait", 4), ("square", 3)]:
        page = client.get("/api/images", params=filters | {"orientation": orientation}).json()
        assert [i["filename"] for i in page["items"]] == [f"image_{index}_0.png"]


def test_sensitive_collection_covers_future_images_and_preserves_individual_marks(studio):
    client, _, paths = studio
    run = paths.prompts_dir / "20261219_111111_batch"
    run.mkdir()
    (run / "image_0_0.png").touch()
    image = f"/api/images/{run.name}/image_0_0.png"
    album = f"/api/gallery/{run.name}/sensitive"
    assert client.put(image + "/sensitive", json=True).status_code == 200
    assert client.put(album, json=True).status_code == 200
    (run / "image_0_1.png").touch()
    other = image.replace("_0.png", "_1.png")
    assert client.put(other + "/sensitive", json=False).status_code == 409
    restarted = FastAPI()
    restarted.include_router(routes.router)
    with TestClient(restarted) as second:
        assert second.get(other).json()["collection_sensitive"]
        assert [i["sensitive"] for i in second.get("/api/recent-images").json()] == [True, True]
        assert second.put(album, json=False).status_code == 200
        assert not second.get(other).json()["sensitive"]
        assert second.get(image).json()["sensitive"]
        assert second.put(image + "/sensitive", json=False).status_code == 200
        assert not second.get(image).json()["sensitive"]
        assert second.put("/api/gallery/missing/sensitive", json=True).status_code == 404


@pytest.mark.parametrize("route,body", [
    ("generate-direct", {"prompt": "private text"}),
    ("generate", {"prompt": "private text"}),
    ("generate-from-grammar", {"title": "private text", "grammar": '{"origin":["sky"]}'}),
])
def test_sensitive_creation_does_not_preview_prompt(studio, route, body):
    client, queue, _ = studio
    assert client.post("/api/" + route, json=body | {"sensitive": True}).status_code == 200
    assert "private text" not in client.get("/api/status").text
    assert queue.get_state().pending[0].params["sensitive"]


def test_gallery_visibility_filters_before_oldest_first_cursor(studio):
    import os
    client, _, paths = studio
    for i in range(3):
        run = paths.prompts_dir / f"20261219_11111{i}_test"
        run.mkdir()
        image = run / "image_0_0.png"
        image.touch()
        os.utime(image, (101, 101))
        if i == 0:
            client.put(f"/api/images/{run.name}/{image.name}/sensitive", json=True)
        if i == 2:
            client.put(f"/api/gallery/{run.name}/sensitive", json=True)
    filters = dict(visibility="sensitive", sort="oldest", limit=1)
    first = client.get("/api/images", params=filters).json()
    assert first["items"][0]["run_id"] == "20261219_111110_test"
    second = client.get("/api/images", params=filters | {"cursor": first["next_cursor"]}).json()
    assert second["items"][0]["run_id"] == "20261219_111112_test"
    assert second["next_cursor"] is None
    safe = client.get("/api/images?visibility=safe").json()
    assert [i["run_id"] for i in safe["items"]] == ["20261219_111111_test"]


def test_gallery_source_and_inclusive_local_dates(studio):
    import os
    from datetime import datetime
    client, _, paths = studio
    for i, meta in enumerate([{"source": "direct"}, {"source": "from_grammar_text"},
                              {"prompt_model": "local"}, {"source": "from_grammar"}]):
        run = paths.prompts_dir / f"2026121{i}_111111_test"
        run.mkdir()
        (run / "image.metaprompt.json").write_text(json.dumps(meta))
        image = run / "image_0_0.png"
        image.touch()
        stamp = datetime(2026, 12, 10+i, 23, 59, 59).timestamp()
        os.utime(image, (stamp, stamp))
    for source, day in [("direct", 10), ("grammar", 11), ("variations", 12)]:
        result = client.get("/api/images", params=dict(source=source, start="2026-12-10", end="2026-12-12"))
        assert [i["run_id"] for i in result.json()["items"]] == [f"202612{day}_111111_test"]
    assert client.get("/api/images?start=2026-12-13&end=2026-12-10").status_code == 422


def test_gallery_enhancement_is_per_image_not_a_run_setting(studio):
    from PIL import Image
    client, _, paths = studio
    run = paths.prompts_dir / "20261219_111111_batch"
    run.mkdir()
    (run / "image.metaprompt.json").write_text('{"image_generation":{"enhance":true}}')
    for i, size in enumerate([(16, 8), (32, 16), (64, 32), (33, 17), (32, 16)]):
        image = run / f"image_{i}_0.png"
        Image.new("RGB", size).save(image)
        if i != 4:
            image.with_suffix(".generation.json").write_text('{"width":16,"height":8}')
    (run / "image_5_0.png").touch()
    for kind, expected in [("original", [0]), ("enhanced", [1, 2])]:
        page = client.get("/api/images", params={"render": kind}).json()
        assert sorted(i["filename"] for i in page["items"]) == [f"image_{i}_0.png" for i in expected]


def test_collection_filters_include_mixed_runs_and_exclude_empty_sensitive_runs(studio):
    client, _, paths = studio
    for i, title in enumerate(["Blue coast", "Blue hills", "Secret draft", "Green valley"]):
        run = paths.prompts_dir / f"2026121{i}_111111_test"
        run.mkdir()
        (run / "image_gallery.html").touch()
        (run / "image.metaprompt.json").write_text(json.dumps({
            "display_title": title, "source": "direct" if i != 3 else "from_grammar_text",
        }))
        if i == 2:
            client.put(f"/api/gallery/{run.name}/sensitive", json=True)
            continue
        (run / "image_0_0.png").touch()
        if i == 1:
            (run / "image_0_1.png").touch()
            url = f"/api/images/{run.name}/image_0_1.png"
            client.put(url + "/sensitive", json=True)
            client.put(url + "/favorite", json=True)

    def titles(**params):
        import re
        html = client.get("/api/collections", params=params).text
        return re.findall(r'class="prompt" title="([^"]+)"', html)

    assert titles(visibility="safe") == ["Green valley", "Blue coast"]
    assert titles(visibility="sensitive") == ["Secret draft", "Blue hills"]
    assert titles(has_sensitive=True) == ["Blue hills"]
    assert titles(favorites=True) == ["Blue hills"]
    assert titles(contents="empty") == ["Secret draft"]
    assert titles(contents="images", source="direct", sort="oldest") == ["Blue coast", "Blue hills"]
    assert titles(q=" BLUE ", start="2026-12-11", end="2026-12-12") == ["Blue hills"]
    assert titles(source="grammar") == ["Green valley"]


def test_collection_filters_cover_both_archive_formats(studio):
    from PIL import Image
    from utils import backup_run
    client, _, paths = studio
    saved = paths.generated_dir / "saved"
    legacy = saved / "20261210_121212_old"
    legacy.mkdir(parents=True)
    (legacy / "image.metaprompt.json").write_text('{"user_prompt":"Legacy album"}')
    (legacy / "image_gallery.html").touch()
    run = paths.prompts_dir / "20261211_121212_active"
    run.mkdir()
    (run / "image_gallery.html").touch()
    (run / "image.metaprompt.json").write_text('{"user_prompt":"Red bird","source":"direct","prefix":"image"}')
    Image.new("RGB", (16, 16)).save(run / "image_0_0.png")
    client.put(f"/api/gallery/{run.name}/sensitive", json=True)
    backup_run(run, saved)
    archives = client.get("/api/collections?scope=archived").text
    assert "Legacy album" in archives and "Red bird" in archives and "/gallery/" not in archives
    filtered = client.get("/api/collections?scope=archived&source=direct&visibility=sensitive").text
    assert "Red bird" in filtered and "Legacy album" not in filtered
    assert "Legacy album" not in client.get("/api/collections?scope=active").text
    assert client.get("/api/collections?scope=all").text.count('class="prompt"') == 3


def test_bulk_favorites_skip_replaced_images_and_reject_invalid_paths(studio):
    import os
    client, queue, paths = studio
    run = paths.prompts_dir / "20261219_111111_batch"
    run.mkdir()
    for i in range(3):
        (run / f"image_{i}_0.png").touch()
    items = [{k: item[k] for k in ("run_id", "filename", "version")}
             for item in client.get("/api/images").json()["items"]]
    os.utime(run / items[1]["filename"], (101, 101))
    url = "/api/images/bulk"
    body = {"action": "favorite", "items": items}
    for bad in [{"run_id": run.name + "/.."}, {"filename": "../image_0_0.png"}]:
        assert client.post(url, json=body | {"items": [items[0], items[1] | bad]}).status_code == 422
    assert client.get("/api/images?favorites=true").json()["items"] == []
    result = client.post(url, json=body)
    assert result.status_code == 200
    assert result.json()["failed"] == [{"index": 1, "reason": "Image changed"}]
    assert {i["filename"] for i in client.get("/api/images?favorites=true").json()["items"]} == {
        items[0]["filename"], items[2]["filename"]}
    client.post(url, json=body | {"action": "unfavorite"})
    assert client.get("/api/images?favorites=true").json()["items"] == []
    assert not queue.get_state().pending


def test_bulk_sensitivity_preserves_individual_marks_and_skips_archives(studio):
    client, _, paths = studio
    runs = [f"20261219_11111{i}_test" for i in range(3)]
    for name in runs:
        run = paths.prompts_dir / name
        run.mkdir()
        (run / "image_0_0.png").touch()
    (run / "image.metaprompt.json").write_text('{"backup_info":{"is_backup":true}}')
    images = [{k: item[k] for k in ("run_id", "filename", "version")}
              for item in client.get("/api/images").json()["items"]]
    albums = [{"run_id": name} for name in runs]
    def apply(kind, action, items):
        response = client.post(f"/api/{kind}/bulk", json={"action": action, "items": items})
        assert response.status_code == 200
        return [error["index"] for error in response.json()["failed"]]

    assert apply("images", "sensitive", images) == []
    assert apply("collections", "sensitive", albums) == [2]
    assert apply("collections", "safe", albums[:1]) == []
    failures = apply("images", "safe", images)
    assert [images[i]["run_id"] for i in failures] == [runs[1]]
    assert apply("collections", "safe", albums) == [2]
    remaining = client.get("/api/images?visibility=sensitive").json()["items"]
    assert [i["run_id"] for i in remaining] == [runs[1]]


def test_direct_job_preserves_literal_prompt_and_validates_settings(studio):
    client, queue, _ = studio
    data = {"prompt": " #sky#\n[blue] ", "images_per_prompt": 4, "seed": 0}
    for bad in [{"prompt": "  "}, {"images_per_prompt": 0}, {"width": 513}, {"temperature": 1}]:
        assert client.post("/api/generate-direct", json=data | bad).status_code in (400, 422)
    assert client.post("/api/generate-direct", json=data).status_code == 200
    job, = queue.get_state().pending
    assert job.type == "generate_direct"
    assert job.params == data | {"width": 864, "height": 1152, "sensitive": False}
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


@pytest.mark.parametrize("incomplete", [False, True])
def test_variations_render_fails_before_inkling_if_checkpoint_invalid(studio, monkeypatch, incomplete):
    from dataclasses import replace
    from config import settings
    from pipeline import PipelineExecutor

    _, _, paths = studio
    missing = paths.generated_dir / "missing"
    if incomplete:
        missing.mkdir()
    monkeypatch.setattr(settings, "image_generation", replace(settings.image_generation, model_path=missing))
    def unexpected_request(*args, **kwargs):
        pytest.fail("Contacted LM Studio before validating the image model")
    monkeypatch.setattr("requests.get", unexpected_request)
    monkeypatch.setattr("requests.post", unexpected_request)
    result = PipelineExecutor().run_full_pipeline("Tea", generate_images=True, no_cache=True)
    assert not result.success and str(missing) in result.error


def test_gallery_pages_are_stable_across_new_arrivals(studio):
    import os
    client, _, paths = studio
    run = paths.prompts_dir / "20261219_111111_batch"
    run.mkdir()
    for i in range(3):
        file = run / f"blue_sky_{i}_0.png"
        file.touch()
        os.utime(file, (101, 101))
    page = client.get("/api/images?limit=2")
    assert page.status_code == 200
    first = page.json()
    (run / "blue_sky_3_0.png").touch()
    second = client.get("/api/images", params={"cursor": first["next_cursor"]}).json()
    assert [i["filename"] for i in first["items"] + second["items"]] == [
        "blue_sky_2_0.png", "blue_sky_1_0.png", "blue_sky_0_0.png"]
    assert second["next_cursor"] is None
    assert client.get("/api/images?cursor=oops").status_code == 400


def test_gallery_details_use_exact_render_then_fall_back_to_indexed_text(studio):
    client, _, paths = studio
    run = paths.prompts_dir / "20261219_111111_batch"
    run.mkdir()
    (run / "art_test.metaprompt.json").write_text(json.dumps({
        "user_prompt": "Original idea", "prefix": "art_test",
        "image_generation": {"width": 512, "height": 768},
    }))
    (run / "art_test_10.txt").write_text("Saved prompt")
    image = run / "art_test_10_2.png"
    image.touch()
    url = f"/api/images/{run.name}/{image.name}"
    sidecar = image.with_suffix(".generation.json")
    sidecar.write_text(json.dumps({
        "prompt": "Literal #10", "seed": 0, "width": 768, "height": 512,
        "checkpoint": "private path", "model": "qwen-image-2.1-turbo",
    }))
    detail = client.get(url)
    assert detail.status_code == 200
    assert detail.json() == {"prompt": "Literal #10", "seed": 0, "width": 768, "height": 512,
                             "model": "qwen-image-2.1-turbo", "favorite": False,
                             "sensitive": False, "collection_sensitive": False}
    sidecar.write_text("invalid")
    fallback = client.get(url).json()
    assert fallback["prompt"] == "Saved prompt" and fallback["width"] == 512
    assert fallback["seed"] is None
    image.unlink()
    assert client.get(url).status_code == 404


def test_gallery_does_not_claim_reproducibility_from_partial_sidecar(studio):
    client, _, paths = studio
    run = paths.prompts_dir / "20261219_111111_partial"
    run.mkdir()
    image = run / "image_0_0.png"
    image.touch()
    (run / "image_0.txt").write_text("Edited later")
    image.with_suffix(".generation.json").write_text('{"seed":0,"model":"qwen-image-2.1-turbo"}')
    response = client.get(f"/api/images/{run.name}/{image.name}").json()
    assert response["prompt"] == "Edited later"
    assert response["seed"] is None
