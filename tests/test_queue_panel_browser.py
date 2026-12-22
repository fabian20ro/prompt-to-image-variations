"""Real generated pages + real HTTP/SSE queue; no inference or production data.

Run: RUN_BROWSER_TESTS=1 uv run pytest tests/test_queue_panel_browser.py
Install Chromium first with: uv run playwright install chromium
Or use installed Chrome: PLAYWRIGHT_CHANNEL=chrome
"""

import asyncio
import os
import re
import socket
import threading
import time
from unittest.mock import patch

import pytest
import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, Response
from playwright.sync_api import expect, sync_playwright

from gallery import create_gallery
from gallery_index import generate_master_index
from server.queue_manager import QueueManager
from server.models import TaskProgress, TaskType
from server.worker import Worker


pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_BROWSER_TESTS") != "1", reason="opt-in real browser checks"
)


@pytest.fixture
def queue_site(tmp_path, monkeypatch):
    import server.app as server_app
    import server.routes as routes

    from types import SimpleNamespace
    routes.get_gallery_service.cache_clear()
    monkeypatch.setattr(routes, "paths", SimpleNamespace(
        prompts_dir=tmp_path / "prompts", generated_dir=tmp_path, saved_dir=tmp_path / "saved"))
    queue = QueueManager(tmp_path / "queue.json")
    shutdown = threading.Event()
    monkeypatch.setattr(server_app, "shutdown_event", shutdown)
    monkeypatch.setattr(server_app, "queue_manager", queue)
    monkeypatch.setattr(routes, "get_queue_manager", server_app.get_queue_manager)
    monkeypatch.setattr(routes, "get_worker", server_app.get_worker)
    monkeypatch.setattr(server_app, "worker", None)
    (tmp_path / "prompts").mkdir()
    gallery = create_gallery(
        tmp_path, "test", ["A test prompt"], 1,
        interactive=True, run_id="test-run",
    ).read_text()
    app = FastAPI()
    faults = {}

    @app.post("/_test/fault")
    async def fault(body: dict):
        faults[body["path"]] = body
        return {}

    @app.middleware("http")
    async def transport_fault(request, call_next):
        fault = faults.get(request.url.path, {})
        if fault.get("status"):
            return Response(status_code=fault["status"])
        response = await call_next(request)
        if request.url.path == "/api/events":
            original = response.body_iterator

            async def delayed_events():
                async for chunk in original:
                    delay = faults.get("/api/events", {}).get("delay", 0)
                    if delay and b"event: task_progress" in chunk:
                        app.state.progress_delayed = True
                        await asyncio.sleep(delay)
                    yield chunk

            response.body_iterator = delayed_events()
            return response
        if fault.get("delay"):
            faults.pop(request.url.path, None)
            app.state.delayed = True
            await asyncio.sleep(fault["delay"])
        return response

    @app.get("/_test/delayed")
    async def delayed():
        return {
            "delayed": getattr(app.state, "delayed", False),
            "progress_delayed": getattr(app.state, "progress_delayed", False),
        }

    @app.get("/index", response_class=HTMLResponse)
    async def index_page():
        return generate_master_index(tmp_path, interactive=True).read_text()

    @app.get("/gallery/test-run", response_class=HTMLResponse)
    async def gallery_page():
        return gallery

    @app.post("/_test/progress")
    async def progress(body: dict):
        queue.update_progress(body.pop("task_id"), TaskProgress(**body))
        return {}

    @app.post("/_test/disconnect")
    async def disconnect():
        shutdown.set()
        queue.emit_log("test", "Disconnecting test stream")
        asyncio.get_running_loop().call_later(0.5, shutdown.clear)
        return {}

    @app.post("/_test/log")
    async def log():
        queue.emit_log("test", "Log after reconnection")
        return {}

    @app.post("/_test/complete")
    async def complete(body: dict):
        queue.complete_task(body["task_id"], body.get("result"))
        return {}

    @app.post("/_test/terminal")
    async def terminal(body: dict):
        if body["terminal"] == "fail":
            queue.fail_task(body["task_id"], "Synthetic failure <b>not markup</b>")
        else:
            queue.cancel_task(body["task_id"])
        return {}

    @app.post("/_test/start-worker")
    async def start_worker():
        # Only the external inference process is replaced; real Worker.run/kill_current.
        from test_worker_lifecycle import ChildProcess

        child = ChildProcess()
        worker = Worker(queue, tmp_path)
        server_app.worker = worker

        async def spawn(*args, **kwargs):
            child.started.set()
            return child

        def finished(event, _data):
            if event in {"task_cancelled", "task_failed", "task_completed"}:
                worker.stop()

        queue.add_listener(finished)
        with patch("asyncio.create_subprocess_exec", spawn):
            app.state.worker_task = asyncio.create_task(worker.run())
            await asyncio.wait_for(child.started.wait(), 2)
        return {}

    app.include_router(routes.router)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started and thread.is_alive() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert server.started
    try:
        yield f"http://127.0.0.1:{port}", queue
    finally:
        shutdown.set()
        server.should_exit = True
        thread.join(timeout=10)
        sock.close()
        routes.get_gallery_service.cache_clear()


@pytest.fixture
def browser_page(request):
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=os.environ.get("PLAYWRIGHT_CHANNEL") or None)
        page = browser.new_context(**getattr(request, "param", {})).new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        yield page
        browser.close()
        assert errors == []


@pytest.mark.parametrize("path", ["/index", "/gallery/test-run"])
def test_studio_favicon_decodes_in_browser(queue_site, browser_page, path):
    url, _ = queue_site
    browser_page.goto(url + path)
    icon = browser_page.locator('head link[rel="icon"]')
    icon.evaluate("""async link => {
        const image = new Image(16, 16);
        image.src = link.href;
        await image.decode();
    }""")


@pytest.mark.parametrize("path", ["/index", "/gallery/test-run"])
def test_empty_queue_is_discoverable_and_keyboard_expandable(queue_site, browser_page, path):
    url, _ = queue_site
    page = browser_page
    page.goto(url + path)
    panel = page.locator("#queue-status")
    expect(panel).to_be_visible()
    summary = panel.locator(":scope > summary")
    expect(summary).to_contain_text("Queue · Empty")
    summary.focus()
    page.keyboard.press("Enter")
    expect(panel.get_by_text("No waiting jobs", exact=True)).to_be_visible()
    expect(panel.get_by_role("button", name="Stop current", exact=True)).to_be_disabled()
    expect(panel.get_by_role("button", name="Clear waiting jobs", exact=True)).to_be_disabled()
    page.keyboard.press("Enter")
    expect(panel.get_by_text("No waiting jobs", exact=True)).not_to_be_visible()


@pytest.mark.parametrize("path", ["/index", "/gallery/test-run"])
def test_queue_shows_current_and_fifo_jobs_with_safe_details(queue_site, browser_page, path):
    url, queue = queue_site
    current = queue.add_task(TaskType.GENERATE_ALL_IMAGES, {
        "run_id": "test-run", "images_per_prompt": 2, "width": 864,
    })
    queue.get_next_task()
    queue.update_progress(current.id, TaskProgress(stage="image", current=4, total=50))
    queue.add_task(TaskType.GENERATE_PIPELINE, {"prompt": '<img src=x onerror="alert(1)"> 🌈'})
    queue.add_task(TaskType.ENHANCE_IMAGE, {"run_id": "test-run", "prompt_idx": 2, "image_idx": 0})
    page = browser_page
    page.goto(url + path)
    panel = page.locator("#queue-status")
    expect(panel.locator(":scope > summary")).to_contain_text("Queue · 1 running · 2 waiting")
    expect(panel.locator("#progress-text")).to_contain_text("4/50")
    panel.locator(":scope > summary").click()
    running = panel.locator("#queue-running")
    expect(running).to_contain_text("Generate images")
    expect(running.get_by_role("link", name="test-run")).to_have_attribute("href", "/gallery/test-run")
    running.get_by_text("Requested settings", exact=True).click()
    expect(running).to_contain_text("Images per prompt: 2")
    waiting = panel.locator("#queue-waiting > li")
    expect(waiting).to_have_count(2)
    expect(waiting.nth(0)).to_contain_text('<img src=x onerror="alert(1)"> 🌈')
    expect(waiting.nth(0).locator("img")).to_have_count(0)
    expect(waiting.nth(1)).to_contain_text("Enhance image")
    expect(waiting.nth(1)).to_contain_text("Prompt 3 · image 1")
    expect(panel.get_by_role("button", name="Stop current", exact=True)).to_be_enabled()
    expect(panel.get_by_role("button", name="Clear waiting jobs", exact=True)).to_be_enabled()
    if os.environ.get("QUEUE_SCREENSHOT_DIR"):
        page.screenshot(path=os.path.join(os.environ["QUEUE_SCREENSHOT_DIR"], "queue-desktop-" + path.rsplit("/", 1)[-1] + ".png"))


@pytest.mark.parametrize("path", ["/index", "/gallery/test-run"])
def test_live_progress_preserves_expansion_focus_and_ignores_other_jobs(queue_site, browser_page, path):
    url, queue = queue_site
    current = queue.add_task(TaskType.GENERATE_ALL_IMAGES, {"width": 864})
    queue.get_next_task()
    page = browser_page
    page.goto(url + path)
    panel = page.locator("#queue-status")
    expect(panel).to_contain_text("1 running")
    panel.locator(":scope > summary").click()
    settings = panel.get_by_text("Requested settings", exact=True)
    settings.click()
    settings.focus()
    page.request.post(url + "/_test/progress", data={
        "task_id": current.id, "stage": "image", "current": 7, "total": 50,
    })
    expect(panel.locator("#progress-text")).to_have_text("image · 7/50")

    expect(settings).to_be_focused()
    expect(panel.locator(".queue-settings")).to_be_visible()
    expect(panel.locator(".queue-settings")).to_be_visible()
    page.request.post(url + "/_test/progress", data={
        "task_id": "previous-job", "stage": "image", "current": 99, "total": 100,
    })
    page.request.post(url + "/_test/progress", data={
        "task_id": current.id, "stage": "heartbeat", "current": 0, "total": 0,
    })
    expect(panel.locator("#progress-text")).to_have_text("image · 7/50")

@pytest.mark.parametrize("path", ["/index", "/gallery/test-run"])
def test_clear_waiting_jobs_keeps_current_visible_and_running(queue_site, browser_page, path):
    url, queue = queue_site
    current = queue.add_task(TaskType.GENERATE_ALL_IMAGES, {})
    queue.get_next_task()
    queue.update_progress(current.id, TaskProgress(stage="image", current=4, total=50))
    queue.add_task(TaskType.ENHANCE_ALL_IMAGES, {"run_id": "test-run"})
    page = browser_page
    page.goto(url + path)
    panel = page.locator("#queue-status")
    expect(panel).to_contain_text("1 waiting")
    panel.locator(":scope > summary").click()
    panel.get_by_role("button", name="Clear waiting jobs", exact=True).click()
    expect(panel).to_contain_text("1 running · 0 waiting")
    expect(panel.locator("#progress-text")).to_have_text("image · 4/50")
    expect(panel.get_by_role("button", name="Stop current", exact=True)).to_be_enabled()
    expect(panel.get_by_role("button", name="Clear waiting jobs", exact=True)).to_be_disabled()
    status = page.request.get(url + "/api/status").json()
    assert status["current_task"]["id"] == current.id
    assert status["pending"] == []


@pytest.mark.parametrize("path", ["/index", "/gallery/test-run"])
def test_reconnect_restores_queue_and_page_listeners(queue_site, browser_page, path):
    url, queue = queue_site
    queue.add_task(TaskType.GENERATE_ALL_IMAGES, {"width": 864})
    queue.get_next_task()
    page = browser_page
    page.goto(url + path)
    panel = page.locator("#queue-status")
    expect(panel).to_contain_text("1 running")
    panel.locator(":scope > summary").click()
    panel.get_by_text("Requested settings", exact=True).click()
    page.request.post(url + "/_test/disconnect")
    expect(panel).to_contain_text("Reconnecting")
    page.request.post(url + "/api/generate", data={"prompt": "Queued while disconnected"})
    expect(panel).to_contain_text("Queued while disconnected", timeout=10000)
    expect(panel.locator("#queue-connection")).to_have_text("")
    expect(panel.locator("#queue-running .queue-settings")).to_be_visible()
    page.request.post(url + "/_test/log")
    expect(page.locator("#log-content")).to_contain_text("Log after reconnection")


@pytest.mark.parametrize("path", ["/index", "/gallery/test-run"])
def test_stop_current_uses_worker_termination_and_preserves_waiting(queue_site, browser_page, path):
    url, queue = queue_site
    current = queue.add_task(TaskType.GENERATE_ALL_IMAGES, {})
    waiting = queue.add_task(TaskType.ENHANCE_ALL_IMAGES, {"run_id": "test-run"})
    page = browser_page
    page.request.post(url + "/_test/start-worker")
    page.goto(url + path)
    panel = page.locator("#queue-status")
    expect(panel).to_contain_text("1 running · 1 waiting")
    panel.locator(":scope > summary").click()
    panel.get_by_role("button", name="Stop current", exact=True).click()
    expect(panel).to_contain_text("0 running · 1 waiting")
    assert queue.get_task(current.id).status == "cancelled"
    assert page.request.get(url + "/api/status").json()["pending"][0]["id"] == waiting.id
    expect(panel.get_by_role("button", name="Stop current", exact=True)).to_be_disabled()


@pytest.mark.parametrize("path", ["/index", "/gallery/test-run"])
def test_completion_offers_explicit_refresh_without_losing_queue_focus(queue_site, browser_page, path):
    url, queue = queue_site
    current = queue.add_task(TaskType.REGENERATE_PROMPTS, {"run_id": "test-run"})
    queue.get_next_task()
    queue.add_task(TaskType.GENERATE_ALL_IMAGES, {"width": 864})
    page = browser_page
    page.goto(url + path)
    panel = page.locator("#queue-status")
    expect(panel).to_contain_text("1 running")
    panel.locator(":scope > summary").click()
    settings = panel.locator("#queue-waiting").get_by_text("Requested settings", exact=True)
    settings.click()
    settings.focus()
    page.request.post(url + "/_test/complete", data={
        "task_id": current.id,
        "result": {"run_id": "test-run", "task_type": "regenerate_prompts"},
    })
    expect(panel.get_by_role("link", name="Open completed gallery")).to_be_visible()
    expect(panel.get_by_role("button", name="Refresh this page")).to_be_visible()
    expect(settings).to_be_focused()
    # Guard the former delayed automatic reload, not just the immediate DOM update.
    page.wait_for_timeout(1500)
    expect(panel.locator(".queue-settings")).to_be_visible()
    expect(settings).to_be_focused()


@pytest.mark.parametrize("path", ["/index", "/gallery/test-run"])
@pytest.mark.parametrize("browser_page", [{
    "viewport": {"width": 375, "height": 812}, "is_mobile": True, "has_touch": True,
}], indirect=True)
def test_mobile_queue_is_bounded_and_scrollable_with_long_jobs(queue_site, browser_page, path):
    url, queue = queue_site
    current = queue.add_task(TaskType.GENERATE_ALL_IMAGES, {"run_id": "test-run"})
    queue.get_next_task()
    queue.update_progress(current.id, TaskProgress(
        stage="image", current=4, total=8, message="A long progress message " * 80,
    ))
    for n in range(20):
        queue.add_task(TaskType.GENERATE_PIPELINE, {"prompt": f"Scene {n}: " + "longword" * 60})
    page = browser_page
    page.goto(url + path)
    panel = page.locator("#queue-status")
    expect(panel).to_contain_text("20 waiting")
    assert page.evaluate("window.innerWidth") == 375
    assert panel.bounding_box()["height"] <= 180
    panel.locator(":scope > summary").click()
    assert panel.bounding_box()["height"] < 812 * 0.75
    assert panel.locator("#progress-fill").bounding_box()["width"] > 100
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    panel.get_by_role("button", name="Clear waiting jobs", exact=True).scroll_into_view_if_needed()
    assert panel.locator(".queue-body").evaluate("el => el.scrollTop > 0")
    expect(panel.locator(":scope > summary")).to_be_in_viewport()
    if os.environ.get("QUEUE_SCREENSHOT_DIR"):
        page.screenshot(path=os.path.join(os.environ["QUEUE_SCREENSHOT_DIR"], path.rsplit("/", 1)[-1] + ".png"))


def test_status_failure_is_not_empty_and_can_be_retried(queue_site, browser_page):
    url, queue = queue_site
    queue.add_task(TaskType.GENERATE_PIPELINE, {"prompt": "Still waiting"})
    page = browser_page
    page.request.post(url + "/_test/fault", data={"path": "/api/status", "status": 503})
    page.goto(url + "/index")
    panel = page.locator("#queue-status")
    expect(panel.locator("#queue-text")).to_have_text("Queue · Unavailable")
    panel.locator(":scope > summary").click()
    expect(panel.get_by_text("No waiting jobs", exact=True)).not_to_be_visible()
    expect(panel.get_by_role("button", name="Clear waiting jobs", exact=True)).to_be_disabled()
    page.request.post(url + "/_test/fault", data={"path": "/api/status"})
    panel.get_by_role("button", name="Retry queue status", exact=True).click()
    expect(panel).to_contain_text("Still waiting")
    expect(panel.get_by_role("button", name="Clear waiting jobs", exact=True)).to_be_enabled()


@pytest.mark.parametrize("terminal, message", [
    ("fail", "Failed: Synthetic failure <b>not markup</b>"), ("cancel", "Queue job cancelled"),
])
def test_removed_job_reports_outcome_and_restores_keyboard_focus(queue_site, browser_page, terminal, message):
    url, queue = queue_site
    current = queue.add_task(TaskType.GENERATE_ALL_IMAGES, {"width": 864})
    queue.get_next_task()
    page = browser_page
    page.goto(url + "/index")
    panel = page.locator("#queue-status")
    expect(panel).to_contain_text("1 running")
    summary = panel.locator(":scope > summary")
    summary.click()
    panel.get_by_text("Requested settings", exact=True).focus()
    page.request.post(url + "/_test/terminal", data={"task_id": current.id, "terminal": terminal})
    expect(panel.locator("#queue-outcome")).to_have_text(message)
    expect(panel.locator("#queue-outcome b")).to_have_count(0)
    expect(page.locator("#queue-announcement")).to_have_text(message)
    expect(panel).to_contain_text("Queue · Empty")
    expect(summary).to_be_focused()


def test_delayed_snapshot_never_rolls_back_newer_progress(queue_site, browser_page):
    url, queue = queue_site
    current = queue.add_task(TaskType.GENERATE_ALL_IMAGES, {})
    queue.get_next_task()
    queue.update_progress(current.id, TaskProgress(stage="image", current=2, total=50))
    page = browser_page
    page.goto(url + "/index")
    progress = page.locator("#progress-text")
    expect(progress).to_have_text("image · 2/50")
    page.request.post(url + "/_test/fault", data={"path": "/api/status", "delay": 1})
    page.request.post(url + "/api/generate", data={"prompt": "A later job"})
    page.wait_for_function("async () => (await (await fetch('/_test/delayed')).json()).delayed")
    page.request.post(url + "/_test/progress", data={
        "task_id": current.id, "stage": "image", "current": 7, "total": 50,
    })
    expect(progress).to_have_text("image · 7/50")

    page.evaluate("""() => {
        window.progressHistory = [];
        new MutationObserver(() => progressHistory.push(document.getElementById('progress-text').textContent))
          .observe(document.getElementById('progress-text'), {childList: true});
    }""")
    page.wait_for_timeout(1500)  # Let the deliberately delayed older HTTP response arrive.
    expect(progress).to_have_text("image · 7/50")
    assert "image · 2/50" not in page.evaluate("progressHistory")
    page.locator("#queue-status > summary").click()
    expect(page.locator("#queue-waiting")).to_contain_text("A later job")


def test_reconnect_keeps_actions_disabled_until_fresh_status_arrives(queue_site, browser_page):
    url, queue = queue_site
    current = queue.add_task(TaskType.GENERATE_ALL_IMAGES, {})
    queue.get_next_task()
    page = browser_page
    page.add_init_script("""
        window.streamOpens = 0;
        const NativeEventSource = window.EventSource;
        window.EventSource = class extends NativeEventSource {
            constructor(...args) {
                super(...args);
                this.addEventListener('open', () => window.streamOpens++);
            }
        };
    """)
    page.goto(url + "/index")
    panel = page.locator("#queue-status")
    expect(panel).to_contain_text("1 running")
    panel.locator(":scope > summary").click()
    page.request.post(url + "/_test/disconnect")
    expect(panel).to_contain_text("Reconnecting")
    page.request.post(url + "/_test/complete", data={"task_id": current.id})
    page.request.post(url + "/_test/fault", data={"path": "/api/status", "delay": 2})
    page.wait_for_function("window.streamOpens >= 2")
    page.wait_for_function("async () => (await (await fetch('/_test/delayed')).json()).delayed")
    # At this instant the stream reopened but its authoritative HTTP snapshot is held.
    assert panel.get_by_role("button", name="Stop current", exact=True).is_disabled()
    expect(panel).to_contain_text("Queue · Empty", timeout=10000)


def test_failed_clear_leaves_jobs_and_shows_error(queue_site, browser_page):
    url, queue = queue_site
    job = queue.add_task(TaskType.GENERATE_PIPELINE, {"prompt": "Keep me"})
    page = browser_page
    page.goto(url + "/index")
    panel = page.locator("#queue-status")
    expect(panel).to_contain_text("1 waiting")
    panel.locator(":scope > summary").click()
    page.request.post(url + "/_test/fault", data={"path": "/api/queue/clear", "status": 503})
    panel.get_by_role("button", name="Clear waiting jobs", exact=True).click()
    expect(page.locator("#toast-region")).to_contain_text("Clear waiting jobs failed")
    expect(panel).to_contain_text("Keep me")
    expect(panel.get_by_role("button", name="Clear waiting jobs", exact=True)).to_be_enabled()
    assert page.request.get(url + "/api/status").json()["pending"][0]["id"] == job.id


def test_delayed_sse_cannot_roll_back_a_newer_status_snapshot(queue_site, browser_page):
    url, queue = queue_site
    current = queue.add_task(TaskType.GENERATE_ALL_IMAGES, {})
    queue.get_next_task()
    queue.update_progress(current.id, TaskProgress(stage="image", current=2, total=50))
    queue.add_task(TaskType.GENERATE_PIPELINE, {"prompt": "Waiting"})
    page = browser_page
    page.goto(url + "/index")
    panel = page.locator("#queue-status")
    progress = panel.locator("#progress-text")
    expect(progress).to_have_text("image · 2/50")
    panel.locator(":scope > summary").click()
    page.request.post(url + "/_test/fault", data={"path": "/api/events", "delay": 1})
    page.request.post(url + "/_test/progress", data={"task_id": current.id, "stage": "image", "current": 3, "total": 50})
    page.wait_for_function("async () => (await (await fetch('/_test/delayed')).json()).progress_delayed")
    page.request.post(url + "/_test/progress", data={"task_id": current.id, "stage": "image", "current": 7, "total": 50})
    # Clear triggers a fresh REST snapshot while old SSE progress remains in transit.
    panel.get_by_role("button", name="Clear waiting jobs", exact=True).click()
    expect(progress).to_have_text("image · 7/50")
    page.evaluate("""() => {
        window.progressHistory = [];
        new MutationObserver(() => progressHistory.push(document.getElementById('progress-text').textContent))
          .observe(document.getElementById('progress-text'), {childList: true});
    }""")
    page.wait_for_timeout(2500)
    assert "image · 3/50" not in page.evaluate("progressHistory")
    expect(progress).to_have_text("image · 7/50")

def test_deleted_gallery_completion_never_links_to_missing_gallery(queue_site, browser_page):
    url, queue = queue_site
    current = queue.add_task(TaskType.DELETE_GALLERY, {"run_id": "test-run"})
    queue.get_next_task()
    page = browser_page
    page.goto(url + "/index")
    panel = page.locator("#queue-status")
    expect(panel).to_contain_text("1 running")
    panel.locator(":scope > summary").click()
    page.request.post(url + "/_test/complete", data={
        "task_id": current.id, "result": {"run_id": "test-run", "deleted": True},
    })
    expect(panel.locator("#queue-outcome")).to_contain_text("Gallery deleted")
    expect(panel.get_by_role("link", name="Open completed gallery")).to_have_count(0)
    expect(panel.get_by_role("button", name="Refresh this page")).to_be_visible()
    expect(panel).to_contain_text("Queue · Empty")


def test_studio_installable(queue_site, tmp_path):
    url, _ = queue_site
    # Chrome refuses installation in the default incognito test context.
    with sync_playwright() as p:
        context = p.chromium.launch_persistent_context(
            tmp_path / "profile", channel=os.environ.get("PLAYWRIGHT_CHANNEL") or None,
        )
        try:
            page = context.new_page()
            page.goto(url + "/index")
            page.wait_for_function("navigator.serviceWorker.ready.then(() => true)", timeout=5000)
            session = context.new_cdp_session(page)
            assert not session.send("Page.getInstallabilityErrors")["installabilityErrors"]
        finally:
            context.close()


def test_studio_offline_recovery(queue_site, browser_page):
    url, queue = queue_site
    page = browser_page
    page.goto(url + "/index")
    page.wait_for_function("navigator.serviceWorker.ready.then(() => true)", timeout=5000)
    page.reload()
    assert page.evaluate("!!navigator.serviceWorker.controller")
    page.locator("#prompt").fill("Private draft")
    page.context.set_offline(True)
    try:
        page.reload()
        expect(page.get_by_text("Studio unavailable")).to_be_visible(timeout=3000)
        assert "Private draft" not in page.content()
        assert page.evaluate("caches.keys()") == []
    finally:
        page.context.set_offline(False)
    page.get_by_text("Retry").click()
    expect(page.locator("#prompt")).to_have_value("Private draft")
    assert not queue.get_state().pending


@pytest.mark.parametrize("browser_page", [{}, {"viewport": {"width": 390, "height": 844}}], indirect=True)
def test_studio_ratio_resolution(queue_site, browser_page):
    url, _ = queue_site
    page = browser_page
    page.goto(url + "/index")
    legend = page.locator("#ratios legend")
    expect(legend).to_contain_text("720 × 1280 px", timeout=1500)
    wide = page.get_by_role("button", name="16:9", exact=True)
    wide.hover()
    expect(wide).to_have_attribute("title", "1280 × 720 px")
    expect(legend).to_contain_text("720 × 1280 px")
    wide.press("Space")
    expect(legend).to_contain_text("1280 × 720 px")
    page.set_viewport_size({"width": 360, "height": 740})
    page.get_by_role("button", name="9:16", exact=True).click()
    expect(legend).to_contain_text("720 × 1280 px")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def test_studio_direct_form_and_live_grid(queue_site, browser_page, tmp_path):
    url, queue = queue_site
    page = browser_page
    page.goto(url + "/index")
    expect(page.get_by_role("button", name="Generate 1 image")).to_be_visible(timeout=1500)
    prompt = page.get_by_label("Prompt", exact=True)
    prompt.fill("Rain\n#one#")
    page.get_by_label("Mark generated content as sensitive").uncheck()
    page.get_by_role("button", name="4", exact=True).click()
    page.get_by_role("button", name="1:1", exact=True).click()
    page.get_by_role("button", name="Generate 4 images").click()
    expect(page.locator("#queue-text")).to_contain_text("1 waiting")
    task, = queue.get_state().pending
    assert task.type == "generate_direct"
    assert task.params == {"prompt": "Rain\n#one#", "width": 1024, "height": 1024,
                           "images_per_prompt": 4, "seed": None, "sensitive": False}
    run = tmp_path / "prompts" / "20261219_111111_live"
    run.mkdir()
    (run / "image.metaprompt.json").write_text('{"prefix":"image"}')
    (run / "image_0_0.png").touch()
    queue.notify_image_ready(run.name, "image_0_0.png")
    expect(page.locator("#recent img")).to_have_count(1)
    expect(prompt).to_have_value("Rain\n#one#")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.get_by_role("link", name="Gallery", exact=True).click()
    expect(prompt).to_be_hidden()
    page.get_by_role("link", name="Create", exact=True).click()
    expect(prompt).to_have_value("Rain\n#one#")


def test_studio_variations_review_and_render(queue_site, browser_page):
    url, queue = queue_site
    page = browser_page
    page.goto(url + "/index")
    page.get_by_label("Prompt", exact=True).fill("Winter sunrise")
    page.get_by_role("button", name="Show sensitive").click()
    page.get_by_role("button", name="Variations", exact=True).click(timeout=1500)
    page.get_by_role("button", name="Create 50 prompts").click()
    expect(page.locator("#queue-text")).to_contain_text("1 waiting")
    page.get_by_label("Prompt count").fill("3")
    page.get_by_label("Generate images automatically").check()
    page.get_by_role("button", name="2", exact=True).click()
    page.get_by_role("button", name="Generate 6 images").click()
    expect(page.locator("#queue-text")).to_contain_text("2 waiting")
    first, second = queue.get_state().pending
    assert first.params["generate_images"] is False
    assert first.params["sensitive"] and second.params["sensitive"]
    assert second.params["generate_images"] is True
    assert second.params["count"] == 3 and second.params["images_per_prompt"] == 2
    assert second.params["prompt"] == "Winter sunrise"
    page.get_by_role("button", name="Direct", exact=True).click()
    expect(page.get_by_label("Prompt", exact=True)).to_have_value("Winter sunrise")


def test_studio_grammar_preview_and_submit(queue_site, browser_page):
    url, queue = queue_site
    page = browser_page
    page.goto(url + "/index")
    page.get_by_role("button", name="Grammar", exact=True).click(timeout=1500)
    page.get_by_label("Tracery grammar").fill('{"origin":["<b>Sunset</b>"]}')
    page.get_by_role("button", name="Preview").click()
    expect(page.locator("#preview li")).to_have_count(3)
    expect(page.locator("#preview li").first).to_have_text("<b>Sunset</b>")
    assert not queue.get_state().pending
    page.get_by_label("Generate images automatically").check()
    page.get_by_role("button", name="Generate 50 images").click()
    expect(page.locator("#queue-text")).to_contain_text("1 waiting")
    task, = queue.get_state().pending
    assert task.type == "generate_from_grammar" and task.params["generate_images"]
    assert task.params["sensitive"]


def test_studio_import_existing_gallery_and_mobile_layout(queue_site, browser_page, tmp_path):
    url, queue = queue_site
    page = browser_page
    page.set_viewport_size({"width": 375, "height": 812})
    page.goto(url + "/index")
    page.get_by_role("button", name="Grammar", exact=True).click()
    page.get_by_role("button", name="Show sensitive").click()
    run = tmp_path / "prompts" / "20261219_111111_import"
    run.mkdir()
    (run / "image.metaprompt.json").write_text('{"prefix":"image","user_prompt":"Quiet train"}')
    grammar = '{"origin":["Night train"]}'
    (run / "image_grammar.json").write_text(grammar)
    (run / "image_gallery.html").touch()
    page.request.post(url + "/api/generate", data={"prompt": "Queued"})
    task = queue.get_next_task()
    page.request.post(url + "/_test/complete", data={"task_id": task.id, "result": {"run_id": run.name}})
    picker = page.get_by_label("Import from gallery")
    expect(picker).to_be_visible(timeout=2000)
    expect(picker).to_contain_text("Quiet train")
    picker.select_option(run.name)
    expect(page.get_by_label("Tracery grammar")).to_have_value(grammar)
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.get_by_role("link", name="Gallery", exact=True).click()
    page.get_by_role("button", name="Collections").click()
    expect(page.locator("#gallery .prompt")).to_have_text("Quiet train")


def test_studio_keeps_batch_counts_separate_and_restores_draft(queue_site, browser_page):
    url, queue = queue_site
    page = browser_page
    page.goto(url + "/index")
    page.get_by_label("Prompt", exact=True).fill("Fog over the canal")
    page.get_by_label("Mark generated content as sensitive").uncheck()
    page.get_by_role("button", name="8", exact=True).click()
    page.get_by_role("button", name="Variations", exact=True).click()
    page.get_by_label("Generate images automatically").check()
    expect(page.locator("#generate-form [type=submit]")).to_have_text("Generate 50 images", timeout=1000)
    page.get_by_role("button", name="Direct", exact=True).click()
    expect(page.locator("#generate-form [type=submit]")).to_have_text("Generate 8 images")
    page.reload()
    expect(page.get_by_label("Mark generated content as sensitive")).not_to_be_checked()
    expect(page.get_by_label("Prompt", exact=True)).to_have_value("Fog over the canal")
    assert not queue.get_state().pending


def test_studio_keeps_composer_accessible_while_browsing(queue_site, browser_page, tmp_path):
    url, _ = queue_site
    page = browser_page
    run = tmp_path / "prompts" / "20261219_111111_scroll"
    run.mkdir()
    (run / "image.metaprompt.json").write_text('{"prefix":"image"}')
    for index in range(24):
        (run / f"image_0_{index}.png").touch()
    page.goto(url + "/index")
    expect(page.locator("#recent img")).to_have_count(24)
    page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
    expect(page.get_by_label("Prompt", exact=True)).to_be_in_viewport(timeout=1000)
    page.set_viewport_size({"width": 390, "height": 844})
    page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
    link = page.get_by_role("link", name="Create", exact=True)
    expect(link).to_be_in_viewport(timeout=1000)
    link.click()
    expect(page.get_by_label("Prompt", exact=True)).to_be_in_viewport()


@pytest.fixture
def image_collection(tmp_path, queue_site):
    import json
    from PIL import Image

    run = tmp_path / "prompts" / "20261219_111111_test"
    run.mkdir()
    (run / "image.metaprompt.json").write_text(json.dumps({
        "user_prompt": "Blue hour", "prefix": "image", "count": 1, "source": "direct",
    }))
    (run / "image_gallery.html").touch()
    image = run / "image_0_0.png"
    Image.new("RGB", (16, 16)).save(image)
    image.with_suffix(".generation.json").write_text(json.dumps({
        "prompt": "#Blue <hour>", "width": 768, "height": 512, "seed": 0,
        "model": "qwen-image-2.1-turbo",
    }))
    return run


@pytest.mark.parametrize("browser_page", [{}, {"viewport": {"width": 375, "height": 812}}], indirect=True)
def test_gallery_views_and_details(queue_site, browser_page, image_collection):
    url, queue = queue_site
    page = browser_page
    page.goto(url + "/index#gallery")
    expect(page.get_by_role("button", name="Images", exact=True)).to_be_visible(timeout=1500)
    tile = page.locator("#image-grid button").first
    tile.click()
    dialog = page.get_by_role("dialog")
    expect(dialog).to_contain_text("#Blue <hour>")
    expect(dialog).to_contain_text("Seed 0")
    expect(dialog).to_contain_text("768 × 512")
    assert dialog.evaluate("d => d.scrollWidth <= d.clientWidth")
    page.keyboard.press("Escape")
    expect(tile).to_be_focused()
    page.get_by_role("button", name="Collections").click()
    expect(page.locator("#collections .prompt")).to_have_text("Blue hour")
    expect(tile).to_be_hidden()
    assert not queue.get_state().pending


@pytest.mark.parametrize("browser_page", [{}, {"viewport": {"width": 375, "height": 812}}], indirect=True)
def test_gallery_favorite_flow(queue_site, image_collection, browser_page):
    url, queue = queue_site
    page = browser_page
    page.goto(url + "/index#gallery")
    tile = page.locator("#image-grid button").first
    tile.click()
    favorite = page.get_by_role("button", name="Favorite", exact=True)
    expect(favorite).to_have_attribute("aria-pressed", "false", timeout=1500)
    favorite.click()
    expect(favorite).to_have_attribute("aria-pressed", "true")
    page.keyboard.press("Escape")
    page.reload()
    expect(tile).to_have_accessible_name(re.compile("Favorite"))
    only = page.get_by_role("button", name="Favorites", exact=True)
    only.click()
    tile.click()
    favorite.click()
    expect(favorite).to_have_attribute("aria-pressed", "false")
    expect(tile).to_have_count(0)
    page.keyboard.press("Escape")
    expect(only).to_be_focused()
    expect(page.locator("#image-status")).to_contain_text("No matching images")
    only.click()
    expect(tile).to_be_visible()
    assert not queue.get_state().pending


@pytest.mark.parametrize("browser_page", [{}, {"viewport": {"width": 375, "height": 812}}], indirect=True)
def test_gallery_search_and_reset(queue_site, image_collection, browser_page):
    url, queue = queue_site
    page = browser_page
    other = image_collection.parent / "20261219_111112_another"
    other.mkdir()
    (other / "image_0_0.png").write_bytes((image_collection / "image_0_0.png").read_bytes())
    (other / "image_0.txt").write_text("Sunrise")
    page.goto(url + "/index#gallery")
    tiles = page.locator("#image-grid button")
    expect(tiles).to_have_count(2)
    query = page.get_by_role("searchbox", name="Search prompts")
    expect(query).to_be_visible(timeout=1200)
    query.fill("SUNRISE")
    expect(tiles).to_have_count(1)
    expect(tiles.first).to_have_accessible_name(re.compile(other.name))
    page.locator("#image-list").get_by_text("More filters", exact=True).click()
    collection = page.get_by_role("combobox", name="Collection", exact=True)
    collection.select_option(image_collection.name)
    expect(tiles).to_have_count(0)
    query.fill("blue")
    expect(tiles).to_have_count(1)
    orientation = page.get_by_role("combobox", name="Orientation")
    orientation.select_option("portrait")
    expect(tiles).to_have_count(0)
    orientation.select_option("landscape")
    expect(tiles).to_have_count(1)
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.get_by_role("button", name="Reset filters").click()
    expect(tiles).to_have_count(2)
    expect(query).to_have_value("")
    expect(collection).to_have_value("")
    expect(orientation).to_have_value("")
    assert not queue.get_state().pending


@pytest.mark.parametrize("browser_page", [{}, {"viewport": {"width": 375, "height": 812}}], indirect=True)
def test_privacy_image_and_persistent_reveal(queue_site, image_collection, browser_page):
    url, queue = queue_site
    page = browser_page
    page.goto(url + "/index#gallery")
    tile = page.locator("#image-grid img")
    tile.click()
    dialog = page.get_by_role("dialog")
    mark = dialog.get_by_role("button", name="Mark sensitive", exact=True)
    expect(mark).to_be_visible(timeout=1200)
    mark.click()
    expect(dialog.locator("img")).to_have_css("filter", re.compile("blur"))
    expect(dialog.locator("#render-prompt")).to_be_hidden()
    dialog.get_by_role("button", name="Show sensitive").click()
    expect(dialog.locator("#render-prompt")).to_be_visible()
    page.reload()
    expect(tile).to_have_css("filter", "none")
    page.get_by_role("button", name="Hide sensitive").click()
    expect(tile).to_have_css("filter", re.compile("blur"))
    page.get_by_role("link", name="Create", exact=True).click()
    expect(page.locator("#recent img")).to_have_css("filter", re.compile("blur"))
    page.reload()
    expect(page.locator("#recent img")).to_have_css("filter", re.compile("blur"))
    page.locator("#recent img").click()
    dialog.get_by_role("button", name="Mark safe").click()
    expect(dialog.locator("#render-prompt")).to_be_visible()
    assert not queue.get_state().pending


def test_privacy_collection_and_import(queue_site, image_collection, browser_page):
    url, queue = queue_site
    page = browser_page
    (image_collection / "image_0.txt").write_text("Private caption")
    (image_collection / "image_grammar.json").write_text('{"origin":["Secret"]}')
    page.goto(url + "/index#gallery")
    page.get_by_role("button", name="Collections").click()
    card = page.locator("#collections .card")
    expect(card).to_be_visible()
    mark = card.get_by_role("button", name="Mark collection sensitive")
    expect(mark).to_be_visible(timeout=1200)
    mark.click()
    expect(card.locator("img")).to_have_css("filter", re.compile("blur"))
    expect(card.locator(".prompt")).to_be_hidden()
    expect(page.locator("#import")).not_to_contain_text("Blue hour")
    page.get_by_role("button", name="Show sensitive").click()
    expect(page.locator("#import")).to_contain_text("Blue hour")
    page.get_by_role("button", name="Hide sensitive").click()
    card.locator("img").click()
    expect(page.locator(".original-prompt")).to_be_hidden()
    expect(page.locator("#grammar-editor")).to_be_hidden()
    expect(page.locator(".card .prompt")).to_be_hidden()
    expect(page.locator(".card img")).to_have_css("filter", re.compile("blur"))
    page.get_by_role("button", name="Show sensitive").click()
    expect(page.locator(".original-prompt")).to_be_visible()
    expect(page.locator(".card img")).to_have_css("filter", "none")
    page.get_by_role("button", name="Mark collection safe").click()
    page.get_by_role("button", name="Hide sensitive").click()
    expect(page.locator(".card .prompt")).to_be_visible()
    expect(page.locator(".card img")).to_have_css("filter", "none")
    assert not queue.get_state().pending


def test_privacy_individual_inside_collection(queue_site, image_collection, browser_page):
    url, queue = queue_site
    page = browser_page
    (image_collection / "image_0.txt").write_text("Private caption")
    (image_collection / "image_1.txt").write_text("Normal")
    (image_collection / "image_1_0.png").touch()
    page.goto(url + "/gallery/" + image_collection.name)
    first, second = page.locator(".card").all()[:2]
    control = first.get_by_role("button", name="Mark sensitive")
    expect(control).to_be_visible(timeout=1200)
    control.click()
    expect(first.locator("img")).to_have_css("filter", re.compile("blur"))
    expect(first.locator(".prompt")).to_be_hidden()
    expect(second.locator("img")).to_have_css("filter", "none")
    expect(second.locator(".prompt")).to_be_visible()
    expect(page.locator(".original-prompt")).to_be_hidden()
    page.reload()
    expect(first.locator("img")).to_have_css("filter", re.compile("blur"))
    first.get_by_role("button", name="Mark safe").click()
    expect(first.locator(".prompt")).to_be_visible()


def test_privacy_archive_retains_label(queue_site, image_collection, browser_page):
    url, _ = queue_site
    page = browser_page
    album = url + "/api/gallery/" + image_collection.name
    assert page.request.put(album + "/sensitive", data="true", headers={"Content-Type": "application/json"}).ok
    assert page.request.post(album + "/archive").ok
    assert page.request.put(album + "/sensitive", data="false", headers={"Content-Type": "application/json"}).ok
    page.goto(url + "/index#gallery")
    page.get_by_role("button", name="Collections").click()
    archive = page.locator(".flat-archive")
    expect(archive.locator("img")).to_have_css("filter", re.compile("blur"), timeout=1500)
    expect(archive.locator(".prompt")).to_be_hidden()
    page.get_by_role("button", name="Show sensitive").click()
    expect(archive.locator(".prompt")).to_be_visible()
    expect(archive.locator("img")).to_have_css("filter", "none")


def test_privacy_create_and_rerender(queue_site, image_collection, browser_page):
    url, queue = queue_site
    page = browser_page
    page.goto(url + "/index")
    toggle = page.get_by_role("checkbox", name="Mark generated content as sensitive")
    expect(toggle).to_be_visible(timeout=1200)
    expect(toggle).to_be_checked()
    page.locator("#prompt").fill("Private text")
    page.get_by_role("button", name="Generate 1 image", exact=True).click()
    expect(page.locator("#queue-text")).to_contain_text("1 waiting")
    assert queue.get_state().pending[0].params["sensitive"]
    params = queue.get_state().pending[0].params
    assert (params["width"], params["height"]) == (720, 1280)
    page.locator("#recent img").click()
    dialog = page.get_by_role("dialog")
    dialog.get_by_role("button", name="Mark sensitive", exact=True).click()
    expect(dialog.locator("#render-prompt")).to_be_hidden()
    dialog.get_by_role("button", name="Reproduce").click()
    expect(page.locator("#queue-text")).to_contain_text("2 waiting")
    assert queue.get_state().pending[-1].params["sensitive"]
    page.reload()
    expect(page.locator("#prompt")).to_be_hidden()
    page.locator("#recent img").click()
    dialog.get_by_role("button", name="Show sensitive").click()
    dialog.get_by_role("button", name="Reuse prompt").click()
    dialog.get_by_role("button", name="Replace draft").click()
    expect(toggle).to_be_checked()
    expect(page.locator("#prompt")).to_have_value("#Blue <hour>")
    page.get_by_role("button", name="Hide sensitive").click()
    expect(page.locator("#prompt")).to_be_hidden()
    page.get_by_role("button", name="Show sensitive").click()
    expect(page.locator("#prompt")).to_have_value("#Blue <hour>")


def test_privacy_updates_open_tabs_without_discarding_drafts(queue_site, image_collection, browser_page):
    url, _ = queue_site
    page = browser_page
    page.goto(url + "/index")
    page.locator("#prompt").fill("Unsaved work")
    other = page.context.new_page()
    other.goto(url + "/index#gallery")
    other.locator("#image-grid img").click()
    other.get_by_role("button", name="Mark sensitive", exact=True).click()
    expect(page.locator("#recent img")).to_have_css("filter", re.compile("blur"), timeout=1800)
    expect(page.locator("#prompt")).to_have_value("Unsaved work")
    page.get_by_role("button", name="Show sensitive").click()
    expect(other.locator("#render-prompt")).to_be_visible()
    page.get_by_role("button", name="Hide sensitive").click()
    expect(other.locator("#render-prompt")).to_be_hidden()


def test_privacy_legacy_archive_reveals_working_preview(queue_site, image_collection, browser_page):
    import shutil
    url, _ = queue_site
    page = browser_page
    (image_collection / "image_0.txt").write_text("Private caption")
    album = url + "/api/gallery/" + image_collection.name
    assert page.request.put(album + "/sensitive", data="true", headers={"Content-Type": "application/json"}).ok
    shutil.copytree(image_collection, image_collection.parent.parent / "saved" / "old")
    page.goto(url + "/archive/old")
    image = page.locator(".card img")
    expect(image).to_have_css("filter", re.compile("blur"))
    expect(page.locator(".original-prompt")).to_be_hidden()
    page.get_by_role("button", name="Show sensitive").click()
    expect(image).to_have_css("filter", "none")
    expect(image).to_have_js_property("naturalWidth", 16, timeout=1200)


@pytest.mark.parametrize("browser_page", [{}, {"viewport": {"width": 375, "height": 812}}], indirect=True)
def test_extended_images_visibility_sort_and_reset(queue_site, image_collection, browser_page):
    url, queue = queue_site
    page = browser_page
    from PIL import Image
    from datetime import datetime
    stamp = datetime(2026, 12, 12, 15).timestamp()
    for i in range(3):
        file = image_collection / f"image_{i}_0.png"
        Image.new("RGB", (32 if i else 16, 16 if i else 8)).save(file)
        file.with_suffix(".generation.json").write_text('{"prompt":"Blue","width":16,"height":8}')
        os.utime(file, (stamp + i, stamp + i))
        if i:
            assert page.request.put(f"{url}/api/images/{image_collection.name}/{file.name}/sensitive",
                                    data="true", headers={"Content-Type": "application/json"}).ok
    page.goto(url + "/index#gallery")
    tiles = page.locator("#image-grid button")
    expect(tiles).to_have_count(3)
    visibility = page.get_by_role("combobox", name="Visibility", exact=True)
    expect(visibility).to_be_visible(timeout=1200)
    visibility.select_option("sensitive")
    expect(tiles).to_have_count(2)
    expect(tiles.first.locator("img")).to_have_css("filter", re.compile("blur"))
    page.get_by_role("button", name="Show sensitive").click()
    expect(tiles.first.locator("img")).to_have_css("filter", "none")
    expect(tiles).to_have_count(2)
    page.get_by_role("combobox", name="Sort", exact=True).select_option("oldest")
    expect(tiles.first).to_have_accessible_name(re.compile("image_1_0"))
    page.get_by_text("More filters", exact=False).first.click()
    page.get_by_role("combobox", name="Source", exact=True).select_option("grammar")
    expect(tiles).to_have_count(0)
    page.get_by_role("combobox", name="Source", exact=True).select_option("direct")
    page.get_by_role("combobox", name="Render", exact=True).select_option("original")
    expect(tiles).to_have_count(0)
    page.get_by_role("combobox", name="Render", exact=True).select_option("enhanced")
    expect(tiles).to_have_count(2)
    page.locator("#image-list").get_by_label("From", exact=True).fill("2026-12-13")
    expect(tiles).to_have_count(0)
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.get_by_role("button", name="Reset filters").click()
    expect(tiles).to_have_count(3)
    expect(page.get_by_role("button", name="Hide sensitive")).to_be_visible()
    assert not queue.get_state().pending


@pytest.mark.parametrize("browser_page", [{}, {"viewport": {"width": 375, "height": 812}}], indirect=True)
def test_extended_collections_filters_preserve_grammar_import(queue_site, image_collection, browser_page):
    url, queue = queue_site
    page = browser_page
    run = image_collection.parent / "20261218_111111_import"
    run.mkdir()
    (run / "image.metaprompt.json").write_text('{"source":"from_grammar_text","user_prompt":"Quiet train"}')
    (run / "image_grammar.json").write_text('{"origin":["train"]}')
    (run / "image_gallery.html").touch()
    image = url + f"/api/images/{image_collection.name}/image_0_0.png"
    for label in ["favorite", "sensitive"]:
        assert page.request.put(image + "/" + label, data="true", headers={"Content-Type": "application/json"}).ok
    assert page.request.post(url + f"/api/gallery/{image_collection.name}/archive").ok
    page.goto(url + "/index#gallery")
    page.get_by_role("button", name="Collections").click()
    panel = page.locator("#collection-list")
    search = panel.get_by_role("searchbox", name="Search collections")
    expect(search).to_be_visible(timeout=1200)
    cards = panel.locator(".card")
    expect(cards).to_have_count(3)
    panel.get_by_role("combobox", name="Sort").select_option("oldest")
    expect(cards.first).to_contain_text("Quiet train")
    search.fill("train")
    expect(cards).to_have_count(1)
    search.fill("")
    panel.get_by_role("combobox", name="Visibility").select_option("sensitive")
    expect(cards).to_have_count(2)
    panel.get_by_text("More filters").click()
    panel.get_by_role("combobox", name="Scope").select_option("archived")
    expect(cards).to_have_count(1)
    expect(panel.locator(".flat-archive img")).to_have_css("filter", re.compile("blur"))
    panel.get_by_role("combobox", name="Scope").select_option("active")
    panel.get_by_label("Has favorites").check()
    panel.get_by_label("Has sensitive images").check()
    expect(panel.locator("a.card")).to_have_count(1)
    panel.get_by_role("combobox", name="Contents").select_option("empty")
    expect(cards).to_have_count(0)
    expect(panel).to_contain_text("No matching collections")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.get_by_role("link", name="Create", exact=True).click()
    page.get_by_role("button", name="Grammar", exact=True).click()
    expect(page.get_by_label("Import from gallery")).to_contain_text("Quiet train")
    page.get_by_role("link", name="Gallery", exact=True).click()
    expect(cards).to_have_count(0)
    panel.get_by_role("button", name="Reset filters").click()
    expect(cards).to_have_count(3)
    assert not queue.get_state().pending


def test_filtered_collections_update_on_first_image(queue_site, image_collection, browser_page):
    url, queue = queue_site
    page = browser_page
    run = image_collection.parent / "20261218_111111_pending"
    run.mkdir()
    (run / "image.metaprompt.json").write_text('{"user_prompt":"Quiet train"}')
    (run / "image_gallery.html").touch()
    page.goto(url + "/index#gallery")
    page.get_by_role("button", name="Collections").click()
    panel = page.locator("#collection-list")
    panel.get_by_text("More filters").click()
    panel.get_by_role("combobox", name="Contents").select_option("images")
    expect(panel.locator(".card")).to_have_count(1)
    (run / "image_0_0.png").touch()
    queue.notify_image_ready(run.name, "image_0_0.png")
    expect(panel.locator(".card")).to_have_count(2, timeout=2200)
    expect(panel.get_by_role("combobox", name="Contents")).to_have_value("images")


@pytest.mark.parametrize("browser_page", [{}, {"viewport": {"width": 375, "height": 812}}], indirect=True)
def test_bulk_image_selection_favorites_and_keyboard(queue_site, image_collection, browser_page):
    url, queue = queue_site
    page = browser_page
    for i in range(1, 5):
        (image_collection / f"image_{i}_0.png").touch()
    page.goto(url + "/index#gallery")
    tiles = page.locator("#image-grid button")
    expect(tiles).to_have_count(5)
    select = page.get_by_role("button", name="Select", exact=True)
    expect(select).to_be_visible(timeout=1200)
    select.click()
    bar = page.get_by_role("group", name="Selection")
    favorite = bar.get_by_role("button", name="Add favorites")
    expect(favorite).to_be_disabled()
    tiles.nth(1).click()
    tiles.nth(3).click(modifiers=["Shift"])
    expect(bar).to_contain_text("3 selected")
    tiles.nth(2).press("Space")
    expect(tiles.nth(2)).to_have_attribute("aria-pressed", "false")
    expect(bar).to_contain_text("2 selected")
    expect(page.get_by_role("dialog")).to_have_count(0)
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    favorite.click()
    expect(select).to_be_visible()
    page.get_by_role("button", name="Favorites", exact=True).click()
    expect(tiles).to_have_count(2)
    select.click()
    tiles.first.press("Enter")
    expect(bar).to_contain_text("1 selected")
    page.keyboard.press("Escape")
    expect(select).to_be_focused()
    select.click()
    bar.get_by_role("button", name="Select loaded").click()
    bar.get_by_role("button", name="Remove favorites").click()
    expect(tiles).to_have_count(0)
    assert not queue.get_state().pending


def test_bulk_loaded_pagination_and_live_changes(queue_site, image_collection, browser_page):
    url, queue = queue_site
    page = browser_page
    for i in range(1, 42):
        (image_collection / f"image_{i}_0.png").touch()
    page.goto(url + "/index#gallery")
    tiles = page.locator("#image-grid button")
    page.get_by_role("button", name="Select", exact=True).click()
    bar = page.get_by_role("group", name="Selection")
    bar.get_by_role("button", name="Select loaded").click()
    expect(bar).to_contain_text("40 selected")
    page.get_by_role("button", name="Load more").click()
    expect(tiles).to_have_count(42)
    expect(bar).to_contain_text("40 selected")
    file = image_collection / "image_42_0.png"
    file.touch()
    queue.notify_image_ready(image_collection.name, file.name)
    expect(tiles).to_have_count(43)
    expect(tiles.first).to_have_attribute("aria-pressed", "false")
    expect(bar).to_contain_text("40 selected")
    selected = image_collection / "image_30_0.png"
    os.utime(selected, (101, 101))
    queue.notify_image_ready(image_collection.name, selected.name)
    expect(bar).to_contain_text("39 selected")
    page.get_by_role("searchbox", name="Search prompts").fill("Blue")
    expect(bar).to_be_hidden(timeout=1200)
    expect(tiles).to_have_count(1)
    page.get_by_role("button", name="Select", exact=True).click()
    tiles.first.press("Control+a")
    expect(bar).to_contain_text("1 selected")
    page.get_by_role("button", name="Collections").click()
    expect(bar).to_be_hidden()
    assert not queue.get_state().pending


def test_bulk_partial_label_failure_can_be_retried(queue_site, image_collection, browser_page):
    url, queue = queue_site
    page = browser_page
    run = image_collection.parent / "20261218_111111_private"
    run.mkdir()
    (run / "image_0_0.png").touch()
    album = url + f"/api/gallery/{run.name}/sensitive"
    headers = {"Content-Type": "application/json"}
    assert page.request.put(album, data="true", headers=headers).ok
    page.goto(url + "/index#gallery")
    page.get_by_role("button", name="Select", exact=True).click()
    bar = page.get_by_role("group", name="Selection")
    bar.get_by_role("button", name="Select loaded").click()
    sensitive = bar.get_by_role("button", name="Mark sensitive", exact=True)
    expect(sensitive).to_be_visible(timeout=1200)
    sensitive.click()
    expect(bar).to_contain_text("1 selected")
    expect(bar).to_contain_text("1 updated")
    expect(bar).to_contain_text("controlled by the collection")
    expect(page.locator('#image-grid [aria-pressed=true]')).to_have_accessible_name(re.compile(run.name))
    expect(page.locator('#image-grid [aria-pressed=false] img')).to_have_css("filter", re.compile("blur"))
    assert page.request.put(album, data="false", headers=headers).ok
    sensitive.click()
    expect(bar).to_be_hidden()
    assert len(page.request.get(url + "/api/images?visibility=sensitive").json()["items"]) == 2
    page.get_by_role("button", name="Select", exact=True).click()
    bar.get_by_role("button", name="Select loaded").click()
    bar.get_by_role("button", name="Mark safe").click()
    expect(bar).to_be_hidden()
    expect(page.locator("#image-grid img").first).to_have_css("filter", "none")
    expect(page.locator("#recent img").first).to_have_css("filter", "none")
    assert not queue.get_state().pending


@pytest.mark.parametrize("browser_page", [{}, {"viewport": {"width": 375, "height": 812}}], indirect=True)
def test_bulk_collections_exclude_archive_and_keep_private_images(queue_site, image_collection, browser_page):
    url, queue = queue_site
    page = browser_page
    run = image_collection.parent / "20261218_111111_other"
    run.mkdir()
    (run / "image.metaprompt.json").write_text('{"user_prompt":"Other"}')
    (run / "image_gallery.html").touch()
    (run / "image_0_0.png").touch()
    image = url + f"/api/images/{image_collection.name}/image_0_0.png"
    assert page.request.put(image + "/sensitive", data="true", headers={"Content-Type": "application/json"}).ok
    assert page.request.post(url + f"/api/gallery/{image_collection.name}/archive").ok
    page.goto(url + "/index#gallery")
    page.get_by_role("button", name="Collections").click()
    cards = page.locator("#collections .card")
    expect(cards).to_have_count(3)
    select = page.get_by_role("button", name="Select", exact=True)
    expect(select).to_be_visible(timeout=1200)
    select.click()
    bar = page.get_by_role("group", name="Selection")
    expect(bar.get_by_role("button", name="Add favorites")).to_have_count(0)
    expect(page.get_by_role("button", name="Delete gallery")).to_have_count(0)
    active = page.locator("#collections .card:not(.archive)")
    active.first.click()
    expect(bar).to_contain_text("1 selected")
    active.last.press("Space")
    expect(bar).to_contain_text("2 selected")
    expect(page.locator("#collections .archive")).not_to_have_attribute("aria-pressed", "true")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    bar.get_by_role("button", name="Mark sensitive").click()
    expect(select).to_be_visible()
    expect(active.locator("img").last).to_have_css("filter", re.compile("blur"))
    assert page.request.get(image).json()["collection_sensitive"]
    select.click()
    bar.get_by_role("button", name="Select loaded").click()
    expect(bar).to_contain_text("2 selected")
    bar.get_by_role("button", name="Mark safe").click()
    expect(select).to_be_visible()
    detail = page.request.get(image).json()
    assert detail["sensitive"] and not detail["collection_sensitive"]
    expect(active.locator("img").last).to_have_css("filter", "none")
    expect(page.locator("#collections .archive img")).to_have_css("filter", re.compile("blur"))
    assert not queue.get_state().pending


def test_bulk_first_page_keeps_selected_tail_on_arrival(queue_site, image_collection, browser_page):
    url, queue = queue_site
    page = browser_page
    for i in range(1, 40):
        (image_collection / f"image_{i}_0.png").touch()
    page.goto(url + "/index#gallery")
    tiles = page.locator("#image-grid button")
    expect(tiles).to_have_count(40)
    page.get_by_role("button", name="Select", exact=True).click()
    tiles.last.click()
    newcomer = image_collection / "image_40_0.png"
    newcomer.touch()
    queue.notify_image_ready(image_collection.name, newcomer.name)
    expect(tiles.first).to_have_accessible_name(re.compile(newcomer.name))
    expect(tiles.last).to_have_attribute("aria-pressed", "true", timeout=1200)
    expect(tiles).to_have_count(41)


def test_bulk_network_error_preserves_retry_and_cross_tab_privacy(queue_site, image_collection, browser_page):
    url, queue = queue_site
    page = browser_page
    page.goto(url + "/index#gallery")
    other = page.context.new_page()
    other.goto(url + "/index")
    expect(other.locator("#recent img")).to_have_css("filter", "none")
    page.get_by_role("button", name="Select", exact=True).click()
    bar = page.get_by_role("group", name="Selection")
    page.locator("#image-grid button").click()
    action = bar.get_by_role("button", name="Mark sensitive", exact=True)
    path = "/api/images/bulk"
    page.request.post(url + "/_test/fault", data={"path": path, "status": 503})
    action.click()
    expect(bar).to_contain_text("Try again")
    expect(bar).to_contain_text("1 selected")
    page.request.post(url + "/_test/fault", data={"path": path})
    action.click()
    expect(bar).to_be_hidden()
    expect(other.locator("#recent img")).to_have_css("filter", re.compile("blur"))
    assert not queue.get_state().pending


def test_bulk_cannot_target_previous_filter_while_results_pending(queue_site, image_collection, browser_page):
    url, queue = queue_site
    page = browser_page
    page.goto(url + "/index#gallery")
    select = page.get_by_role("button", name="Select", exact=True)
    expect(select).to_be_visible()
    page.request.post(url + "/_test/fault", data={"path": "/api/images", "delay": 1})
    page.get_by_role("searchbox", name="Search prompts").fill("Unknown")
    expect(select).to_be_hidden(timeout=500)
    expect(page.locator("#image-status")).to_contain_text("No matching images")
    page.get_by_role("button", name="Reset filters").click()
    expect(select).to_be_visible()


@pytest.mark.parametrize("target", ["Reuse prompt", "Create variations"])
def test_gallery_reuse_is_an_editable_draft(queue_site, image_collection, browser_page, target):
    url, queue = queue_site
    page = browser_page
    page.goto(url + "/index")
    page.get_by_label("Prompt", exact=True).fill("Work in progress")
    page.get_by_role("button", name="Show sensitive").click()
    page.get_by_role("button", name="8", exact=True).click()
    page.get_by_role("link", name="Gallery", exact=True).click()
    page.locator("#image-grid button").first.click()
    action = page.get_by_role("button", name=target)
    action.click(timeout=1700)
    page.get_by_role("button", name="Cancel", exact=True).click()
    expect(page.get_by_label("Prompt", exact=True)).to_have_value("Work in progress")
    action.click()
    page.get_by_role("button", name="Replace draft").click()
    expect(page.get_by_label("Prompt", exact=True)).to_have_value("#Blue <hour>")
    assert not queue.get_state().pending
    if target == "Reuse prompt":
        page.get_by_role("button", name="Generate 1 image").click()
        expect(page.locator("#queue-text")).to_contain_text("1 waiting")
        job, = queue.get_state().pending
        assert job.params == {"prompt": "#Blue <hour>", "width": 768, "height": 512,
                              "seed": None, "images_per_prompt": 1, "sensitive": True}
    else:
        expect(page.get_by_role("button", name="Create 50 prompts")).to_be_visible()


@pytest.mark.parametrize("action,seed", [("Regenerate", None), ("Reproduce", 0)])
def test_gallery_rerender_queues_direct_without_mutating_source(queue_site, image_collection, browser_page, action, seed):
    url, queue = queue_site
    page = browser_page
    original = {p.name: p.read_bytes() for p in image_collection.iterdir()}
    page.goto(url + "/index#gallery")
    page.locator("#image-grid button").first.click()
    page.get_by_role("button", name=action, exact=True).click(timeout=1500)
    expect(page.locator("#queue-text")).to_contain_text("1 waiting")
    task, = queue.get_state().pending
    assert task.type == "generate_direct"
    assert task.params == {"prompt": "#Blue <hour>", "width": 768, "height": 512,
                           "seed": seed, "images_per_prompt": 1, "sensitive": False}
    assert original == {p.name: p.read_bytes() for p in image_collection.iterdir()}


def test_gallery_load_more_keeps_selection_when_new_images_arrive(queue_site, image_collection, browser_page):
    url, queue = queue_site
    page = browser_page
    for i in range(1, 42):
        (image_collection / f"image_{i}_0.png").touch()
    page.goto(url + "/index#gallery")
    tiles = page.locator("#image-grid button")
    expect(tiles).to_have_count(40)
    page.get_by_role("button", name="Load more").click()
    expect(tiles).to_have_count(42)
    tiles.last.click()
    dialog = page.get_by_role("dialog")
    expect(dialog).to_contain_text("#Blue <hour>")
    new_image = image_collection / "image_42_0.png"
    new_image.touch()
    queue.notify_image_ready(image_collection.name, new_image.name)
    expect(tiles).to_have_count(43, timeout=2500)
    expect(tiles.first.locator("img")).to_have_attribute("alt", f"View image_42_0.png in {image_collection.name}")
    expect(dialog).to_contain_text("#Blue <hour>")
    page.keyboard.press("Escape")
    expect(tiles.last).to_be_focused()


def test_gallery_controls_from_recent_and_collection(queue_site, image_collection, browser_page):
    url, queue = queue_site
    page = browser_page
    (image_collection / "image_0.txt").write_text("Prompt")
    page.goto(url + "/index")
    page.locator("#recent img").first.click()
    expect(page.get_by_role("dialog")).to_contain_text("#Blue <hour>", timeout=1800)
    page.get_by_role("link", name="Open collection").click()
    expect(page.get_by_role("button", name="Generate copy")).to_be_visible(timeout=1800)
    assert not queue.get_state().pending
