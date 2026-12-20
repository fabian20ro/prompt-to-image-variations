"""Shared definitions for image and collection filtering."""
import json
from pathlib import Path

from PIL import Image


def favorite_marker(image: Path, version: int) -> Path:
    return image.with_suffix(f".{version}.favorite")


def is_favorite(image: Path) -> bool:
    try:
        return favorite_marker(image, image.stat().st_mtime_ns).is_file()
    except FileNotFoundError:
        return False


def render_kind(image: Path, detail: dict) -> str:
    width, height = detail["width"], detail["height"]
    if not all(type(n) is int and n > 0 for n in (width, height)):
        return ""
    try:
        with Image.open(image) as png:
            actual = png.size
    except (OSError, ValueError, Image.DecompressionBombError):
        return ""
    if actual == (width, height):
        return "original"
    # Each successful SeedVR2 pass doubles both axes in place.
    while width < actual[0]:
        width *= 2
        height *= 2
    return "enhanced" if actual == (width, height) else ""


def source_name(metadata: dict) -> str:
    source = metadata.get("source")
    if source in ("from_grammar", "from_grammar_text", "grammar"):
        return "grammar"
    if source == "direct":
        return "direct"
    if source == "variations" or metadata.get("prompt_model") or "grammar_cached" in metadata:
        return "variations"
    return ""


def run_source(run: Path) -> str:
    for pattern in ("*.metaprompt.json", "*_metadata.json"):
        for path in run.glob(pattern):
            if path.is_symlink():
                continue
            try:
                data = json.loads(path.read_text())
                if isinstance(data, dict):
                    return source_name(data)
            except (OSError, ValueError):
                continue
    return ""
