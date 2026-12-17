"""Renderer input failures; full lifecycle exercised at the migration seam."""

from dataclasses import replace
import json
import sys
import weakref
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from config import settings
from image_generator import generate_image


@pytest.fixture
def renderer(monkeypatch, tmp_path):
    """Fake only the external mflux, MLX and LM Studio boundaries."""
    from image_generator import clear_model_cache
    from PIL import Image
    checkpoint = tmp_path / "model"
    for name in ("transformer", "text_encoder", "vae"):
        directory = checkpoint / name
        directory.mkdir(parents=True)
        (directory / "weights.safetensors").write_bytes(b"fake weights")
        (directory / "model.safetensors.index.json").write_text(json.dumps({
            "metadata": {"quantization_level": "4"},
            "weight_map": {"weight": "weights.safetensors"},
        }))
    (checkpoint / "model_index.json").write_text(json.dumps({
        "_class_name": "QwenImage21Pipeline", "sample_sigmas": [1.0] * 8,
    }))
    (checkpoint / "processor").mkdir()
    for name in ("tokenizer_config.json", "tokenizer.json", "chat_template.jinja"):
        (checkpoint / "processor" / name).write_text("{}")
    monkeypatch.setattr(settings, "image_generation", replace(settings.image_generation,
                       model_path=checkpoint, default_width=256, default_height=256))
    class RenderCalls(list):
        pass
    calls = RenderCalls()
    embeddings = weakref.WeakValueDictionary()
    model_loads = []
    class Embedding:
        pass
    class Qwen:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.prompt_cache = {}
            model_loads.append(self)
        def generate_image(self, **kwargs):
            prompt = kwargs["prompt"]
            if prompt not in self.prompt_cache:
                self.prompt_cache[prompt] = Embedding()
                embeddings[prompt] = self.prompt_cache[prompt]
            calls.append(kwargs)
            return SimpleNamespace(save=lambda **save: Image.new("RGB", (kwargs["width"], kwargs["height"])).save(save["path"]))
    calls.embeddings = embeddings
    calls.model_loads = model_loads
    monkeypatch.setitem(sys.modules, "mlx.core", SimpleNamespace(clear_cache=lambda: None))
    monkeypatch.setitem(sys.modules, "mflux.models.common.config", SimpleNamespace(
        ModelConfig=SimpleNamespace(qwen_image_21_turbo=lambda: "turbo")))
    monkeypatch.setitem(sys.modules, "mflux.models.qwen21.variants.txt2img.qwen_image_21", SimpleNamespace(QwenImage21=Qwen))
    monkeypatch.setattr("shutil.which", lambda _: "/fake/lms")
    process = Mock(return_value=SimpleNamespace(returncode=0))
    monkeypatch.setattr("subprocess.run", process)
    clear_model_cache()
    yield calls, process
    clear_model_cache()


def test_generate_image_requires_provisioned_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "image_generation", replace(
        settings.image_generation, model_path=tmp_path / "missing"))
    with pytest.raises(FileNotFoundError, match="Qwen-Image 2.1 Turbo q4 model not found"):
        generate_image("Photograph of a cup", tmp_path / "image.png")


@pytest.mark.parametrize("quantization_level", ["8", 8])
def test_checkpoint_rejects_wrong_quantization_level_before_loading(monkeypatch, tmp_path, quantization_level):
    from image_generator import validate_checkpoint
    checkpoint = tmp_path / "model"
    for name in ("transformer", "text_encoder", "vae"):
        directory = checkpoint / name
        directory.mkdir(parents=True)
        (directory / "weights.safetensors").write_bytes(b"fake weights")
        (directory / "model.safetensors.index.json").write_text(json.dumps({
            "metadata": {"quantization_level": quantization_level},
            "weight_map": {"weight": "weights.safetensors"},
        }))
    (checkpoint / "model_index.json").write_text(json.dumps({
        "_class_name": "QwenImage21Pipeline", "sample_sigmas": [1.0] * 8,
    }))
    (checkpoint / "processor").mkdir()
    for name in ("tokenizer_config.json", "tokenizer.json", "chat_template.jinja"):
        (checkpoint / "processor" / name).write_text("{}")
    monkeypatch.setattr(settings, "image_generation", replace(settings.image_generation,
                       model_path=checkpoint))
    with pytest.raises(ValueError, match="Expected quantization_level 4"):
        validate_checkpoint()


@pytest.mark.parametrize("width,height", [(-1, 512), (512, 0), (511, 512), (512, 513)])
def test_generate_image_rejects_invalid_dimensions(tmp_path, width, height):
    with pytest.raises(ValueError):
        generate_image("Photograph of a cup", tmp_path / "image.png", width=width, height=height)


def test_generate_image_rejects_negative_seed_before_inference(tmp_path):
    with pytest.raises(ValueError, match="Seed must be non-negative"):
        generate_image("Cup", tmp_path / "image.png", seed=-5)


@pytest.mark.parametrize("width,height", [(64, 64), (256, 256), (864, 1152)])
def test_generate_image_accepts_valid_dimensions(renderer, tmp_path, width, height):
    from PIL import Image
    output = generate_image("Cup", tmp_path / "image.png", seed=1, width=width, height=height)
    assert Image.open(output).size == (width, height)


def test_generate_image_uses_settings_defaults_and_creates_parent(renderer, tmp_path):
    from PIL import Image
    output = generate_image("Cup", tmp_path / "nested" / "deep" / "image.png")
    assert Image.open(output).size == (256, 256)


def test_generate_image_uses_fixed_sampling_and_explicit_seed(renderer, tmp_path):
    calls, process = renderer
    output = generate_image("Cup", tmp_path / "image.png", seed=9876, width=512, height=768)
    assert calls == [{"prompt": "Cup", "seed": 9876, "num_inference_steps": 8, "guidance": 1.0, "width": 512, "height": 768}]
    assert json.loads(output.with_suffix(".generation.json").read_text())["seed"] == 9876
    assert process.call_args.args[0][-2:] == ["unload", "--all"]


@pytest.mark.parametrize("manifest", [None, {"source_revision": "turbo-test-revision"}])
def test_generation_sidecar_records_renderer_provenance(renderer, tmp_path, monkeypatch, manifest):
    from importlib import metadata
    original = metadata.version
    monkeypatch.setattr(metadata, "version",
                        lambda name: "0.24.0" if name == "mflux" else original(name))
    if manifest is not None:
        (tmp_path / "model" / "provenance.json").write_text(json.dumps(manifest))
    output = generate_image("Cup", tmp_path / "image.png", seed=7, width=128, height=128)
    saved = json.loads(output.with_suffix(".generation.json").read_text())
    assert saved["model"] == "qwen-image-2.1-turbo"
    assert saved["steps"] == 8
    assert saved["guidance"] == 1.0
    assert saved["quantize"] == 4
    assert saved["variant"] == "turbo"
    assert saved["checkpoint"] == str(tmp_path / "model")
    assert saved["mflux_version"] == "0.24.0"
    expected_revision = manifest["source_revision"] if manifest is not None else None
    assert saved["source_revision"] == expected_revision


def test_generate_image_random_seed_uses_full_uint32_range(renderer, tmp_path, monkeypatch):
    random = Mock(return_value=123)
    monkeypatch.setattr("image_generator.random.randint", random)
    output = generate_image("", tmp_path / "image.png")
    random.assert_called_once_with(0, 2**32 - 1)
    assert json.loads(output.with_suffix(".generation.json").read_text())["seed"] == 123
    assert renderer[0][0]["prompt"] == ""


def test_distinct_prompts_release_old_embeddings_without_reloading_weights(renderer, tmp_path):
    calls, _ = renderer
    for index, prompt in enumerate(("Cup", "Fox", "Mountain")):
        generate_image(prompt, tmp_path / f"image-{index}.png", seed=42)
        assert set(calls.embeddings) == {prompt}
    assert len(calls.model_loads) == 1


@pytest.mark.parametrize("fail", [False, True])
def test_turbo_restores_mlx_cache_limit_after_render(renderer, tmp_path, monkeypatch, fail):
    limits = []
    def set_limit(limit):
        previous = limits[-1] if limits else 8 * 1024**3
        limits.append(limit)
        return previous
    monkeypatch.setattr(sys.modules["mlx.core"], "set_cache_limit", set_limit, raising=False)
    target = tmp_path / "example.png"
    if fail:
        target.mkdir()
        with pytest.raises(IsADirectoryError):
            generate_image("A cup", target)
    else:
        generate_image("A cup", target)
    assert limits == [1024**3, 8 * 1024**3]


def test_failed_save_releases_prompt_embeddings_and_preserves_error(renderer, tmp_path):
    output = tmp_path / "image.png"
    output.mkdir()
    with pytest.raises(IsADirectoryError):
        generate_image("Cup", output, seed=42)
    assert not renderer[0].embeddings


@pytest.mark.parametrize("fail", [False, True])
def test_generation_logs_memory_before_and_after_each_image(renderer, tmp_path, monkeypatch, capsys, fail):
    mx = sys.modules["mlx.core"]
    monkeypatch.setattr(mx, "get_active_memory", lambda: 1024, raising=False)
    monkeypatch.setattr(mx, "get_cache_memory", lambda: 512, raising=False)
    monkeypatch.setattr(mx, "get_peak_memory", lambda: 4096, raising=False)
    output = tmp_path / "image.png"
    if fail:
        output.mkdir()
        with pytest.raises(IsADirectoryError):
            generate_image("Private prompt, not for diagnostic logs", output, seed=42)
    else:
        generate_image("Private prompt, not for diagnostic logs", output, seed=42)
    records = [json.loads(line.removeprefix("[image-memory] "))
               for line in capsys.readouterr().err.splitlines() if line.startswith("[image-memory] ")]
    assert records == [
        {"operation": "generate", "phase": "before", "image": "image.png",
         "active_bytes": 1024, "cache_bytes": 512, "process_peak_bytes": 4096},
        {"operation": "generate", "phase": "failed" if fail else "after", "image": "image.png",
         "active_bytes": 1024, "cache_bytes": 512, "process_peak_bytes": 4096},
    ]
