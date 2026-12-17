"""Download the pinned mflux Turbo Q4 export once, without a second hub cache."""

import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import settings
from image_generator import validate_checkpoint

REPO = "mflux-community/qwen-image-2-1-turbo-mflux-q4"
REVISION = "84970354375db04f65d3cd23ee7890ca11956e37"


def download(root: Path, entry: dict) -> None:
    name = entry["rfilename"]
    target = root / name
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Outside checkpoint: {name}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists() or target.stat().st_size != entry["size"]:
        subprocess.run([
            "curl", "-fsSL", "--retry", "3", "-C", "-", "-o", str(target),
            f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}",
        ], check=True)
    if target.stat().st_size != entry["size"]:
        raise ValueError(f"Incomplete file: {target}")
    if "lfs" in entry:
        with target.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != entry["lfs"]["sha256"]:
            raise ValueError(f"SHA-256 mismatch; remove {target} and retry")
    print(f"Verified {name}", flush=True)


def main() -> None:
    root = settings.image_generation.model_path.expanduser()
    response = requests.get(
        f"https://huggingface.co/api/models/{REPO}/revision/{REVISION}?blobs=true", timeout=30
    )
    response.raise_for_status()
    metadata = response.json()
    if metadata["sha"] != REVISION:
        raise ValueError("Unexpected checkpoint revision")
    entries = [item for item in metadata["siblings"]
               if item["rfilename"] not in {".gitattributes", "README.md"}]
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda item: download(root, item), entries))
    validate_checkpoint()
    (root / "provenance.json").write_text(json.dumps({
        "source_repo": REPO, "source_revision": REVISION,
    }, indent=2))


if __name__ == "__main__":
    main()
