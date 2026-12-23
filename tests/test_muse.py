import json
from unittest.mock import Mock

import pytest
import requests

from grammar_generator import ensure_lm_model_loaded, generate_grammar

BASE = "http://localhost:1234/v1"
MODEL = "meta/muse-glimmer-1.5"
READY = {"id": MODEL, "config": {"context_length": 8192}}


def inventory(*instances):
    response = Mock()
    response.json.return_value = {"models": [
        {"key": "other", "loaded_instances": [{"id": "untouched"}]},
        {"key": MODEL, "loaded_instances": list(instances)},
    ]}
    return response


@pytest.fixture
def lm(tmp_path, monkeypatch):
    monkeypatch.setattr("grammar_generator.CACHE_DIR", tmp_path)
    monkeypatch.setattr("grammar_generator.time.sleep", Mock())
    get, post = Mock(return_value=inventory(READY)), Mock()
    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(requests, "post", post)
    return get, post


def test_timeout_without_confirmed_inventory_does_not_issue_second_load(lm):
    get, post = lm
    get.return_value = inventory()
    post.side_effect = requests.ReadTimeout()
    with pytest.raises(requests.ReadTimeout):
        ensure_lm_model_loaded(BASE)
    assert post.call_count == 1
    assert get.call_count > 1


def test_replace_wrong_context_only_after_confirming_unload(lm):
    get, post = lm
    large = {"id": "large", "config": {"context_length": 61696}}
    get.side_effect = [inventory(large), inventory(large), inventory()]
    def respond(url, **kwargs):
        if url.endswith("/load"):
            assert get.call_count == 3
        reply = Mock()
        reply.json.return_value = {"status": "loaded"}
        return reply
    post.side_effect = respond
    ensure_lm_model_loaded(BASE)
    assert [(call.args[0].split("/")[-1], call.kwargs["json"]) for call in post.call_args_list] == [
        ("unload", {"instance_id": "large"}), ("load", {"model": MODEL, "context_length": 8192})]
    get.side_effect = [inventory({"id": "no-config"})]
    post.reset_mock()
    ensure_lm_model_loaded(BASE)
    post.assert_not_called()


def test_concurrent_inventory_and_load_are_serialized(lm):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    get, post = lm
    started, release, loaded = Event(), Event(), Event()
    def check(*args, **kwargs):
        return inventory(READY) if loaded.is_set() else inventory()
    def load(*args, **kwargs):
        started.set()
        release.wait(2)
        loaded.set()
        reply = Mock()
        reply.json.return_value = {"status": "loaded"}
        return reply
    get.side_effect = check
    post.side_effect = load
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(ensure_lm_model_loaded, BASE)
        assert started.wait(1)
        second = pool.submit(ensure_lm_model_loaded, BASE)
        try:
            second.result(timeout=0.15)
        except TimeoutError:
            pass
        release.set()
        first.result()
        second.result()
    assert post.call_count == 1


@pytest.mark.parametrize("instances", [[READY, {"id": "second"}], [None], [{}]])
def test_ambiguous_instances_stop_without_loading_or_unloading(lm, instances):
    get, post = lm
    get.return_value = inventory(*instances)
    with pytest.raises(ValueError, match="instance"):
        ensure_lm_model_loaded(BASE)
    post.assert_not_called()


@pytest.mark.parametrize("tail,reason", [
    ([], "interrupted"),
    ([b'data: {"error":{"message":"secret brief"}}'], "server error"),
    ([b'event: error', b'data: {}'], "server error"),
    ([b'data: broken'], "invalid"),
    ([b'data: {"type":"message.delta","content":null}'], "invalid"),
    ([b'data: {"type":"chat.end","result":{"output":[{"type":"reasoning","content":"secret brief"}],"stats":{"total_output_tokens":30}}}'], "without a message"),
    ([b'data: {"type":"chat.end","result":{"stats":{"total_output_tokens":4096},"output":[]}}'], "token limit"),
])
def test_bad_stream_never_repairs_or_caches_partial_grammar(lm, tmp_path, tail, reason):
    from muse_stream import completion
    _, post = lm
    text = '{"origin":["#a#"],"a":["A","B","C","D","E"]}'
    post.return_value.iter_lines.return_value = completion(text)[:-1] + tail
    with pytest.raises(ValueError, match=reason) as error:
        generate_grammar("secret brief")
    assert "secret brief" not in str(error.value)
    post.assert_called_once()
    post.return_value.close.assert_called_once()
    assert not list(tmp_path.glob("*.json"))


@pytest.mark.parametrize("line,step,reason", [
    (b": heartbeat", 301, "600"),
    (b'data: {"type":"reasoning.delta","content":"thinking"}', 301, "600"),
    (b'data: {"type":"message.delta","content":"  "}', 301, "600"),
    (b'data: {"type":"message.delta","content":"x"}', 400, "1800"),
])
def test_keepalives_and_endless_text_are_bounded(lm, monkeypatch, line, step, reason):
    _, post = lm
    now = 0

    def stream():
        nonlocal now
        for _ in range(6):
            now += step
            yield line
        pytest.fail("Stream should have stopped")

    monkeypatch.setattr("grammar_generator.time.monotonic", lambda: now)
    post.return_value.iter_lines.return_value = stream()
    with pytest.raises(TimeoutError, match=reason):
        generate_grammar("Tea", use_cache=False)
    post.return_value.close.assert_called_once()


def test_only_final_muse_message_reaches_raw_cache(lm, tmp_path):
    from muse_stream import completion

    _, post = lm
    grammar = '{"origin":["#a#"],"a":["A","B","C","D","E"]}'
    stream = completion(grammar)
    end = json.loads(stream[-1].removeprefix(b"data: "))
    end["result"]["output"].insert(1, {"type": "message", "content": "intermediate commentary"})
    stream[-1] = b"data: " + json.dumps(end).encode()
    post.return_value.iter_lines.return_value = stream
    _, cached, raw = generate_grammar("Tea")
    assert not cached and raw == grammar
    _, cached, raw = generate_grammar("Tea")
    assert cached and raw == grammar
    post.assert_called_once()
    for path in tmp_path.glob("*.txt"):
        assert path.read_text() == grammar


def test_completion_targets_loaded_instance_instead_of_triggering_auto_load(lm):
    from muse_stream import completion
    get, post = lm
    get.return_value = inventory(READY | {"id": "muse-session-2"})
    post.return_value.iter_lines.return_value = completion('{"origin":["#a#"],"a":["A","B","C","D","E"]}')
    generate_grammar("Tea", use_cache=False)
    post.assert_called_once()
    assert post.call_args.kwargs["json"]["model"] == "muse-session-2"


def test_isolated_worker_reports_progress_without_prompt(lm, tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace
    from server import worker_subprocess as worker
    from muse_stream import completion

    paths = SimpleNamespace(generated_dir=tmp_path, prompts_dir=tmp_path / "prompts")
    monkeypatch.setattr(worker, "paths", paths)
    monkeypatch.setattr("pipeline.paths", paths)
    _, post = lm
    grammar = json.dumps({"origin": ["#a#"], "a": [f"private variation {i}" for i in range(7)]})
    post.return_value.iter_lines.return_value = completion(*grammar)
    try:
        worker.run_generate_pipeline({"prompt": "private brief", "count": 2, "no_cache": True, "sensitive": True})
    finally:
        worker.close_log_file()
    output = capsys.readouterr()
    assert json.loads(output.out.splitlines()[-1])["success"]
    assert "Muse: received 100 text fragments" in output.err
    assert "private" not in output.err


@pytest.mark.parametrize("context", [0, "8192", "unknown"])
def test_uncertain_context_never_triggers_unload(lm, context):
    get, post = lm
    get.return_value = inventory({"id": "manual", "config": {"context_length": context}})
    assert ensure_lm_model_loaded(BASE) == "manual"
    post.assert_not_called()


def test_ambiguous_load_checks_inventory_without_reposting(lm):
    get, post = lm
    get.side_effect = [inventory(), inventory(READY)]
    post.side_effect = requests.ReadTimeout()
    ensure_lm_model_loaded(BASE)
    assert post.call_count == 1
