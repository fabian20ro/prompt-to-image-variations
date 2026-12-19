"""Read the actual render settings, even after a collection has been edited."""

import json
from pathlib import Path


def render_info(image: Path) -> dict:
    run = image.parent
    prefix, index, _ = image.stem.rsplit("_", 2)

    def read(path):
        try:
            return path.read_text() if not path.is_symlink() else ""
        except (OSError, UnicodeError):
            return ""

    def record(path):
        try:
            obj = json.loads(read(path))
            return obj if isinstance(obj, dict) else {}
        except ValueError:
            return {}

    saved = record(image.with_suffix(".generation.json"))
    meta = record(run / f"{prefix}.metaprompt.json") or record(run / f"{prefix}_metadata.json")
    defaults = meta.get("image_generation")
    settings = defaults if isinstance(defaults, dict) else {}
    prompt = saved.get("prompt")
    # A later edit to a numbered prompt cannot reproduce an earlier render.
    seed = saved.get("seed") if all(saved.get(k) for k in ("width", "height", "model")) else None
    if not isinstance(prompt, str) or not prompt.strip():
        prompt = read(run / f"{prefix}_{index}.txt")
        seed = None
    return {
        "prompt": prompt,
        "seed": seed,
        "width": saved.get("width", settings.get("width")),
        "height": saved.get("height", settings.get("height")),
        "model": saved.get("model") or settings.get("model") or meta.get("model"),
    }
