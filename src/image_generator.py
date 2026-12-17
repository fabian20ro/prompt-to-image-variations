"""Local distilled Qwen-Image 2.1 Turbo q4 generation."""

import gc
import json
import logging
import random
import sys
from contextlib import contextmanager
from pathlib import Path
from importlib import metadata

from config import settings
from image_memory import image_memory
from lm_studio import unload_all_models

logger = logging.getLogger(__name__)

MODEL_NAME = "qwen-image-2.1-turbo"
INFERENCE_STEPS = 8
GUIDANCE = 1.0
QUANTIZATION = 4

_model_cache: dict[Path, object] = {}


def generation_settings() -> dict:
    """Renderer provenance shared by run metadata and individual image sidecars."""
    path = settings.image_generation.model_path.expanduser()
    try:
        mflux_version = metadata.version("mflux")
    except metadata.PackageNotFoundError:
        mflux_version = None
    provenance = path / "provenance.json"
    source = json.loads(provenance.read_text()) if provenance.is_file() else {}
    return {
        "model": MODEL_NAME, "steps": INFERENCE_STEPS, "guidance": GUIDANCE,
        "quantize": QUANTIZATION, "variant": "turbo",
        "checkpoint": str(path), "mflux_version": mflux_version,
        "source_revision": source.get("source_revision"),
    }


def validate_dimensions(width: int, height: int) -> None:
    if not (64 <= width <= 4096 and 64 <= height <= 4096):
        raise ValueError("Width and height must be between 64 and 4096.")
    if width % 16 or height % 16:
        raise ValueError("Width and height must be multiples of 16.")


def validate_checkpoint() -> Path:
    """Fail before MLX import when the saved local q4 checkpoint is incomplete."""
    path = settings.image_generation.model_path.expanduser()
    if not path.is_dir():
        raise FileNotFoundError(f"Qwen-Image 2.1 Turbo q4 model not found: {path}. Download mflux-community/qwen-image-2-1-turbo-mflux-q4.")
    try:
        model_index = json.loads((path / "model_index.json").read_text())
        if (model_index.get("_class_name") != "QwenImage21Pipeline"
                or len(model_index.get("sample_sigmas", [])) != INFERENCE_STEPS):
            raise ValueError("Expected Qwen-Image 2.1 Turbo schedule")
        for component in ("transformer", "text_encoder", "vae"):
            directory = path / component
            index = json.loads((directory / "model.safetensors.index.json").read_text())
            if str(index["metadata"]["quantization_level"]) != "4" or not index["weight_map"]:
                raise ValueError("Expected quantization_level 4 and nonempty weights")
            for shard in set(index["weight_map"].values()):
                file = (directory / shard).resolve()
                if not file.is_relative_to(path.resolve()) or not file.is_file() or not file.stat().st_size:
                    raise ValueError(f"Missing shard {file}")
        for name in ("tokenizer_config.json", "tokenizer.json", "chat_template.jinja"):
            if not (path / "processor" / name).is_file():
                raise ValueError(f"Missing processor/{name}")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"Invalid Qwen-Image 2.1 Turbo q4 checkpoint at {path}: {exc}") from exc
    return path


def clear_model_cache() -> None:
    """Release the cached image model."""
    _model_cache.clear()
    gc.collect()
    if mx := sys.modules.get("mlx.core"):
        mx.clear_cache()


def _get_model():
    """Load the fixed local Qwen-Image 2.1 Turbo q4 model."""
    model_path = validate_checkpoint()
    if model_path in _model_cache:
        return _model_cache[model_path]

    logger.info("Loading Qwen-Image 2.1 Turbo q4 from %s", model_path)

    try:
        from mflux.models.common.config import ModelConfig
        from mflux.models.qwen21.variants.txt2img.qwen_image_21 import QwenImage21
    except ImportError as exc:
        raise ImportError(
            "mflux 0.24.0 is required for Qwen-Image 2.1 Turbo image generation. "
            "Install with: uv sync --extra images"
        ) from exc

    instance = QwenImage21(
        model_config=ModelConfig.qwen_image_21_turbo(),
        model_path=str(model_path),
        quantize=None,
    )

    _model_cache[model_path] = instance
    return instance


@contextmanager
def _render_cache_limit():
    """Bound reusable MLX buffers during Turbo inference, not active weights."""
    mx = sys.modules.get("mlx.core")
    if not hasattr(mx, "set_cache_limit"):
        yield
        return
    previous = mx.set_cache_limit(1024**3)
    try:
        yield
    finally:
        mx.set_cache_limit(previous)


def generate_image(
    prompt: str,
    output_path: Path,
    seed: int | None = None,
    width: int | None = None,
    height: int | None = None,
) -> Path:
    """Generate one image with fixed distilled Qwen-Image 2.1 Turbo q4 settings."""
    width = width if width is not None else settings.image_generation.default_width
    height = height if height is not None else settings.image_generation.default_height
    validate_dimensions(width, height)

    if seed is not None and seed < 0:
        raise ValueError(f"Seed must be non-negative, got {seed}.")

    if seed is None:
        seed = random.randint(0, 2**32 - 1)

    validate_checkpoint()
    from image_enhancer import clear_enhancer_cache
    clear_enhancer_cache()
    logger.info("Generating image with seed %d", seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    unload_all_models()
    model = _get_model()
    # mflux retains every distinct prompt indefinitely on a reused model.
    # Keep only the current embedding, without reloading model weights.
    prompt_cache = getattr(model, "prompt_cache", {})
    stale_prompts = [cached for cached in prompt_cache if cached != prompt]
    for cached in stale_prompts:
        del prompt_cache[cached]
    if stale_prompts:
        gc.collect()
        if mx := sys.modules.get("mlx.core"):
            mx.clear_cache()
    with _render_cache_limit(), image_memory("generate", output_path):
        try:
            image = model.generate_image(
                seed=seed,
                prompt=prompt,
                num_inference_steps=INFERENCE_STEPS,
                guidance=GUIDANCE,
                height=height,
                width=width,
            )
            image.save(path=str(output_path), overwrite=True)
        except BaseException:
            prompt_cache.clear()
            gc.collect()
            if mx := sys.modules.get("mlx.core"):
                mx.clear_cache()
            raise
    output_path.with_suffix(".generation.json").write_text(json.dumps({
        **generation_settings(), "seed": seed, "prompt": prompt,
        "width": width, "height": height,
    }, indent=2, ensure_ascii=False))
    logger.info(
        "Image saved to %s (%dx%d, seed %d)", output_path, width, height, seed
    )
    return output_path
