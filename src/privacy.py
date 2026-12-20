"""Visual sensitivity labels live beside their collection or image, not in the PNG."""

from pathlib import Path
from html import escape


def privacy_head() -> str:
    return (Path(__file__).resolve().parents[1] / "templates/privacy.html").read_text()


def collection_button(run_id: str, enabled: bool) -> str:
    label = "Mark collection safe" if enabled else "Mark collection sensitive"
    return (f'<button type="button" data-mark data-collection="{escape(run_id)}" '
            f'data-enabled="{str(enabled).lower()}">{label}</button>')


def collection_sensitive(run: Path) -> bool:
    return (run / ".sensitive").is_file()


def sensitive(image: Path) -> bool:
    return collection_sensitive(image.parent) or image.with_suffix(".sensitive").is_file()


def mark(path: Path, enabled: bool) -> None:
    marker = path / ".sensitive" if path.is_dir() else path.with_suffix(".sensitive")
    if not enabled:
        marker.unlink(missing_ok=True)
        return
    try:
        marker.touch(exist_ok=False)
    except FileExistsError:
        if marker.is_symlink() or not marker.is_file():
            raise
