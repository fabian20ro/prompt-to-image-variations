"""Master gallery index generation for all prompt runs."""

import html
import json
import re
from pathlib import Path

from utils import scan_flat_archives, get_flat_archive_metadata, format_run_timestamp
from html_components import (
    STUDIO_FAVICON,
    STUDIO_PWA,
    LogPanel,
    QueueStatusBar,
    Buttons,
    FormStyles,
    IndexStyles,
    SSEClient,
    Notifications,
)


from privacy import collection_button, collection_sensitive, privacy_head, sensitive
from gallery_filters import source_name


def active_collections(prompts_dir: Path) -> list[dict]:
    # Scan active runs
    active_runs = []
    if prompts_dir.exists():
        for run_dir in prompts_dir.iterdir():
            if run_dir.is_symlink() or not run_dir.is_dir():
                continue

            # Check if directory name matches timestamp pattern
            if not re.match(r'^\d{8}_\d{6}_', run_dir.name):
                continue

            run_info = _extract_run_info(run_dir, is_archive=False)
            if run_info:
                active_runs.append(run_info)

    return sorted(active_runs, key=lambda x: x["timestamp"], reverse=True)


def collection_cards(runs: list[dict], interactive: bool = True) -> str:
    return "\n".join(
        _build_flat_archive_card_html(run, interactive) if run.get("is_flat_archive")
        else _build_card_html(run, interactive, run.get("is_archive", False))
        for run in runs
    ) or (
        '<p class="empty">No galleries found. Generate some images first!</p>'
    )


def archive_collections(saved_dir: Path) -> tuple[list[dict], list[dict]]:
    legacy = []
    if not saved_dir.is_dir():
        return legacy, []
    for folder in saved_dir.iterdir():
        if folder.is_dir() and not folder.is_symlink():
            info = _extract_run_info(folder, is_archive=True)
            if info:
                legacy.append(info)
    return legacy, _extract_flat_archive_infos(saved_dir)


def generate_master_index(generated_dir: Path, interactive: bool = False) -> Path:
    """
    Scan generated/prompts/ for all run directories and create
    a master index.html linking to all gallery.html files.

    Args:
        generated_dir: Path to the generated/ directory
        interactive: If True, include generation form and SSE support

    Returns:
        Path to the created index.html file
    """
    prompts_dir = generated_dir / "prompts"
    saved_dir = generated_dir / "saved"
    index_path = generated_dir / "index.html"

    active_runs = active_collections(prompts_dir)

    archived_runs, flat_archives = archive_collections(saved_dir)

    # Sort by timestamp (newest first)
    archived_runs.sort(key=lambda x: x["timestamp"], reverse=True)
    flat_archives.sort(key=lambda x: x["timestamp"], reverse=True)

    # Generate index HTML
    index_html = _build_index_html(
        active_runs, archived_runs, flat_archives, interactive=interactive
    )
    index_path.write_text(index_html)

    return index_path


def _extract_run_info(run_dir: Path, is_archive: bool = False) -> dict | None:
    """
    Extract information about a run directory.

    Args:
        run_dir: Path to a run directory
        is_archive: Whether this is an archived run

    Returns:
        Dictionary with run info, or None if not a valid run
    """
    # Find metadata file - prefer {prefix}.metaprompt.json pattern
    meta_files = list(run_dir.glob("*.metaprompt.json")) + list(
        run_dir.glob("*_metadata.json")
    )

    if not meta_files:
        return None

    # Prefer files matching common prefix patterns when multiple exist
    preferred = [f for f in meta_files if "image" in f.name or "prefix" in f.name]
    chosen_file = preferred[0] if preferred else meta_files[0]

    try:
        metadata = json.loads(chosen_file.read_text())
    except (json.JSONDecodeError, IOError):
        return None

    prefix = metadata.get("prefix", "image")

    # Find gallery file
    gallery_file = run_dir / f"{prefix}_gallery.html"
    if not gallery_file.exists():
        return None

    # Find first image for thumbnail using glob (more efficient)
    thumbnail = None
    thumbnail_file = None
    images = sorted(run_dir.glob(f"{prefix}_*_*.png"))
    if images:
        thumbnail = images[0].relative_to(run_dir.parent.parent)
        thumbnail_file = images[0].name

    # Extract timestamp from directory name
    dir_parts = run_dir.name.split("_")
    if len(dir_parts) >= 2:
        timestamp = f"{dir_parts[0]}_{dir_parts[1]}"
    else:
        timestamp = run_dir.name

    # Format timestamp for display
    display_time = format_run_timestamp(timestamp)

    # Get image count
    image_count = len(images)

    # Get prompt count
    prompt_count = metadata.get("count", 0)

    # Count grammar revisions (1 when no history file was written)
    grammar_revisions = 1
    history_path = run_dir / f"{prefix}_grammar_history.json"
    if history_path.exists():
        try:
            history_data = json.loads(history_path.read_text())
            if isinstance(history_data, list):
                grammar_revisions = len(history_data)
        except (json.JSONDecodeError, IOError):
            pass

    # Build paths based on whether this is an archive
    if is_archive:
        gallery_path = f"saved/{run_dir.name}/{prefix}_gallery.html"
    else:
        gallery_path = f"prompts/{run_dir.name}/{prefix}_gallery.html"

    # Get backup info if available
    backup_info = metadata.get("backup_info", {})
    backup_reason = backup_info.get("backup_reason", "")

    return {
        "dir_name": run_dir.name,
        "images": images,
        "source": source_name(metadata),
        "sensitive": collection_sensitive(run_dir),
        "private_cover": bool(images and sensitive(images[0])),
        "private_text": any(run_dir.glob("*.sensitive")),
        "timestamp": timestamp,
        "display_time": display_time,
        "user_prompt": metadata.get("display_title") or metadata.get("user_prompt", "Unknown prompt"),
        "prefix": prefix,
        "gallery_path": gallery_path,
        "thumbnail": str(thumbnail) if thumbnail else None,
        "thumbnail_file": thumbnail_file,
        "image_count": image_count,
        "prompt_count": prompt_count,
        "has_grammar": (run_dir / f"{prefix}_grammar.json").is_file(),
        "grammar_revisions": 0 if metadata.get("source") == "direct" else grammar_revisions,
        "model": metadata.get("model") or metadata.get("image_generation", {}).get("model") or "N/A",
        "is_archive": is_archive,
        "backup_reason": backup_reason,
    }


def _extract_flat_archive_infos(saved_dir: Path, interactive: bool = False) -> list[dict]:
    """Extract information about flat archived images.

    Args:
        saved_dir: Path to saved/ directory
        interactive: Whether running in interactive mode

    Returns:
        List of dictionaries with archive info for display
    """
    archives = scan_flat_archives(saved_dir)
    result = []

    for archive in archives:
        prefix = archive["prefix"]
        timestamp = archive["timestamp"]
        first_image = archive["first_image"]

        # Count unique prompts by extracting prompt indices from image filenames
        import re as _re
        prompt_idx_pattern = _re.compile(rf'^{re.escape(prefix)}_\d+_(\d+)_.+\.png$')
        prompt_indices = set()
        for img_path in archive.get("images", []):
            match = prompt_idx_pattern.match(img_path.name)
            if match:
                prompt_indices.add(match.group(1))

        # Format timestamp for display
        display_time = format_run_timestamp(timestamp)

        # Get metadata from first image (gracefully handle extraction errors)
        metadata = {}
        if first_image:
            try:
                metadata = get_flat_archive_metadata(first_image)
            except (RuntimeError, IOError, OSError):
                # Corrupted or unreadable metadata - use defaults
                pass

        # Get backup reason from embedded metadata
        backup_reason = metadata.get("backup_reason", "archived")

        result.append({
            "prefix": prefix,
            "timestamp": timestamp,
            "display_time": display_time,
            "user_prompt": metadata.get("display_title") or metadata.get("user_prompt", "Archived images"),
            "image_count": archive["image_count"],
            "prompt_count": len(prompt_indices),
            "model": metadata.get("model", "N/A"),
            "first_image": first_image,
            "backup_reason": backup_reason,
            "is_flat_archive": True,
            "images": archive["images"],
            "source": source_name(metadata),
            "private_text": any(sensitive(image) for image in archive.get("images", [])),
        })

    return result


def _studio_asset(name: str) -> str:
    return (Path(__file__).resolve().parents[1] / "templates" / name).read_text()


def _build_generation_form() -> str:
    return _studio_asset("create.html")


def _build_queue_status_bar() -> str:
    """Build the queue status bar HTML."""
    return QueueStatusBar.html()


def _build_log_panel() -> str:
    """Build the collapsible log panel HTML."""
    return LogPanel.html()


def _build_notifications() -> str:
    """Build toast + confirm dialog markup."""
    return Notifications.html()


def _build_interactive_js() -> str:
    """Build the JavaScript for form submission and SSE."""
    log_js = LogPanel.js()
    sse_js = SSEClient.js()
    notify_js = Notifications.js()
    queue_js = QueueStatusBar.js()

    return f'''
<script>
document.addEventListener('DOMContentLoaded', function() {{
  // Shared notification helpers
{notify_js}

  // Shared log panel functions
{log_js}

  // Shared SSE connection logic
{sse_js}
{queue_js}

  async function withButtonBusy(btn, busyText, fn) {{
    if (!btn) return fn();
    const original = btn.dataset.originalText || btn.textContent;
    btn.dataset.originalText = original;
    btn.disabled = true;
    btn.textContent = busyText;
    try {{
      return await fn();
    }} finally {{
      btn.disabled = false;
      btn.textContent = original;
    }}
  }}

  async function postJson(url, data) {{
    const resp = await fetch(url, {{
      method: 'POST',
      headers: {{'Content-Type': 'application/json'}},
      body: JSON.stringify(data),
    }});
    if (!resp.ok) {{
      let detail = 'Unknown error';
      try {{
        const err = await resp.json();
        detail = err.detail || detail;
      }} catch (_e) {{}}
      throw new Error(detail);
    }}
    return await resp.json();
  }}

{_studio_asset('create.js')}
{_studio_asset('gallery.js')}
{_studio_asset('bulk.js')}
}});

// Delete gallery function (global so onclick can access it)
window.deleteGallery = async function(runId) {{
  const confirmed = await confirmAction('Delete this gallery and all its images? This cannot be undone.', {{
    confirmText: 'Delete',
    cancelText: 'Cancel'
  }});
  if (!confirmed) {{
    return;
  }}

  try {{
    const resp = await fetch(`/api/gallery/${{runId}}`, {{ method: 'DELETE' }});
    if (!resp.ok) {{
      let detail = 'Unknown error';
      try {{
        const err = await resp.json();
        detail = err.detail || detail;
      }} catch (_e) {{}}
      showToast('Delete failed: ' + detail, 'error', 4200);
      return;
    }}
    showToast('Delete queued', 'success');
    // Reload page to reflect deletion
    location.reload();
  }} catch (err) {{
    showToast('Delete failed: ' + err.message, 'error', 4200);
  }}
}};
</script>
'''


def _build_interactive_styles() -> str:
    """Build additional CSS for interactive mode."""
    return (
        FormStyles.css() +
        Buttons.css() +
        Notifications.css() +
        QueueStatusBar.css() +
        '''
    /* Adjust container padding for status bar */
''' +
        LogPanel.css() +
        IndexStyles.css() + _studio_asset('create.css') + _studio_asset('gallery.css')
    )


def _build_card_html(run: dict, interactive: bool, is_archive: bool = False) -> str:
    """Build HTML for a single gallery card."""
    escaped_prompt = html.escape(run["user_prompt"])
    truncated_prompt = (escaped_prompt[:100] + "...") if len(escaped_prompt) > 100 else escaped_prompt

    if run["thumbnail_file"] and interactive:
        # In interactive mode, use the gallery route for images
        if is_archive:
            thumbnail_src = f'/archive/{run["dir_name"]}/{run["thumbnail_file"]}'
        else:
            thumbnail_src = f'/gallery/{run["dir_name"]}/{run["thumbnail_file"]}'
        thumbnail_html = f'<img src="{thumbnail_src}" loading="lazy">'
    elif run["thumbnail"]:
        # In static mode, use relative path
        thumbnail_html = f'<img src="{run["thumbnail"]}" loading="lazy">'
    else:
        thumbnail_html = '<div class="no-thumbnail">No images</div>'

    # Use gallery route in interactive mode, relative path in static mode
    if interactive:
        gallery_href = f'/archive/{run["dir_name"]}' if is_archive else f'/gallery/{run["dir_name"]}'
    else:
        gallery_href = run["gallery_path"]

    card_class = "card archive" if is_archive else "card"

    # Add archive badge if this is an archive
    badge_html = ""
    if is_archive:
        reason = run.get("backup_reason", "archived")
        reason_label = {
            "pre_regenerate": "Pre-Regen",
            "pre_enhance": "Pre-Enhance",
            "manual_archive": "Saved",
        }.get(reason, "Backup")
        badge_html = f'<span class="archive-badge">{reason_label}</span>'

    # Add delete button for active galleries in interactive mode
    delete_btn_html = ""
    if interactive and not is_archive:
        # JSON-escape the gallery id so quotes/backslashes cannot break the
        # inline JS, and neutralize "</" so the id cannot terminate the
        # enclosing <script> block.
        delete_id = json.dumps(run["dir_name"]).replace("</", "<\\/")
        delete_btn_html = f'''
      <button class="btn-delete" onclick="event.preventDefault(); event.stopPropagation(); deleteGallery({delete_id});" title="Delete gallery">
        <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <polyline points="3 6 5 6 21 6"></polyline>
          <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"></path>
        </svg>
      </button>'''

    revisions = run.get("grammar_revisions", 1)
    revision_label = ("Direct" if not revisions else
                      f"{revisions} grammar revision{'s' if revisions != 1 else ''}")
    source = ' data-importable' if interactive and not is_archive and run.get("has_grammar") else ''
    control = ""
    if interactive and not is_archive:
        control = collection_button(run["dir_name"], run.get("sensitive", False))
    if run.get("sensitive") or run.get("private_cover"):
        source += ' data-sensitive="true"'
    if run.get("private_text"):
        source += ' data-private-text'
    return f'''    <a href="{gallery_href}" class="{card_class}"{source}>
      <div class="thumbnail">
        {thumbnail_html}{badge_html}{delete_btn_html}
      </div>
      <div class="info">
        <div class="prompt" title="{escaped_prompt}">{truncated_prompt}</div>
        <div class="meta">
          <span class="time">{run["display_time"]}</span>
          <span class="stats">{run["image_count"]} {'image' if run['image_count'] == 1 else 'images'} | {run["prompt_count"]} {'prompt' if run['prompt_count'] == 1 else 'prompts'}</span>
          <span class="grammar-revisions">{revision_label}</span>
          <span class="model">{run["model"]}</span>
          {control}
        </div>
      </div>
    </a>'''


def _build_flat_archive_card_html(archive: dict, interactive: bool) -> str:
    """Build HTML for a flat archive card."""
    escaped_prompt = html.escape(archive["user_prompt"])
    truncated_prompt = (escaped_prompt[:100] + "...") if len(escaped_prompt) > 100 else escaped_prompt

    first_image = archive.get("first_image")
    if first_image and interactive:
        # In interactive mode, use the saved route for images
        thumbnail_src = f'/saved/{first_image.name}'
        thumbnail_html = f'<img src="{thumbnail_src}" loading="lazy">'
    elif first_image:
        # In static mode, use relative path
        thumbnail_html = f'<img src="saved/{first_image.name}" loading="lazy">'
    else:
        thumbnail_html = '<div class="no-thumbnail">No images</div>'

    # Flat archives don't have gallery pages - they just display in the grid
    reason = archive.get("backup_reason", "archived")
    reason_label = {
        "pre_regenerate": "Pre-Regen",
        "pre_enhance": "Pre-Enhance",
        "manual_archive": "Saved",
    }.get(reason, "Backup")

    badge_html = f'<span class="archive-badge">{reason_label}</span>'

    flags = ' data-private-text' if archive.get("private_text") else ''
    if first_image and sensitive(first_image):
        flags += ' data-sensitive="true"'
    return f'''    <div class="card archive flat-archive"{flags}>
      <div class="thumbnail">
        {thumbnail_html}{badge_html}
      </div>
      <div class="info">
        <div class="prompt" title="{escaped_prompt}">{truncated_prompt}</div>
        <div class="meta">
          <span class="time">{archive["display_time"]}</span>
          <span class="stats">{archive["image_count"]} {'image' if archive['image_count'] == 1 else 'images'}</span>
          <span class="model">{archive["model"]}</span>
        </div>
      </div>
    </div>'''


def _build_index_html(
    active_runs: list[dict],
    archived_runs: list[dict] = None,
    flat_archives: list[dict] = None,
    interactive: bool = False,
) -> str:
    """Build the master index HTML document."""
    if archived_runs is None:
        archived_runs = []
    if flat_archives is None:
        flat_archives = []

    active_cards_joined = collection_cards(active_runs, interactive)
    run_count = len(active_runs)

    # Build archived run cards (legacy directory-based)
    archived_section = ""
    if archived_runs:
        archived_cards_html = []
        for run in archived_runs:
            card = _build_card_html(run, interactive, is_archive=True)
            archived_cards_html.append(card)
        archived_cards_joined = "\n".join(archived_cards_html)
        archived_section = f'''
    <h2 class="section-title">Saved Archives ({len(archived_runs)})</h2>
    <div class="grid">
{archived_cards_joined}
    </div>'''

    # Build flat archive cards (new format)
    flat_archive_section = ""
    if flat_archives:
        flat_cards_html = []
        for archive in flat_archives:
            card = _build_flat_archive_card_html(archive, interactive)
            flat_cards_html.append(card)
        flat_cards_joined = "\n".join(flat_cards_html)
        flat_archive_section = f'''
    <h2 class="section-title">Archived Images ({len(flat_archives)} sets, {sum(a["image_count"] for a in flat_archives)} images)</h2>
    <div class="grid">
{flat_cards_joined}
    </div>'''

    # Build interactive sections
    form_html = _build_generation_form() if interactive else ""
    log_panel_html = _build_log_panel() if interactive else ""
    notifications_html = _build_notifications() if interactive else ""
    queue_html = _build_queue_status_bar() if interactive else ""
    js_html = _build_interactive_js() if interactive else ""
    extra_styles = _build_interactive_styles() if interactive else ""

    return f'''<!DOCTYPE html>
<html>
<head>
  {STUDIO_FAVICON}
  {STUDIO_PWA if interactive else ""}
  <title>Image Prompt Generator - Gallery Index</title>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <style>
    body {{ font-family: system-ui; padding: 20px; background: #1a1a1a; color: #fff; margin: 0; }}
    .container {{ max-width: 1400px; margin: 0 auto; }}
    h1 {{ margin-bottom: 8px; }}
    .subtitle {{ color: #888; margin-bottom: 24px; }}
    .section-title {{ margin: 32px 0 16px; font-size: 16px; color: #888; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap: 20px; }}
    .card {{ background: #2a2a2a; border-radius: 12px; overflow: hidden; text-decoration: none; color: inherit; transition: transform 0.2s, box-shadow 0.2s; display: block; }}
    .card:hover {{ transform: translateY(-4px); box-shadow: 0 8px 24px rgba(0,0,0,0.4); }}
    .card.archive {{ border: 2px solid #665500; }}
    .card.archive:hover {{ border-color: #997700; }}
    .card.flat-archive {{ cursor: default; }}
    .card.flat-archive:hover {{ transform: none; box-shadow: none; }}
    .thumbnail {{ aspect-ratio: 3/4; background: #333; overflow: hidden; position: relative; }}
    .thumbnail img {{ width: 100%; height: 100%; object-fit: cover; }}
    .no-thumbnail {{ width: 100%; height: 100%; display: flex; align-items: center; justify-content: center; color: #666; }}
    .archive-badge {{ position: absolute; top: 8px; right: 8px; background: #665500; color: #fff; font-size: 10px; padding: 2px 8px; border-radius: 4px; }}
    .info {{ padding: 16px; }}
    .prompt {{ font-size: 13px; color: #ddd; margin-bottom: 12px; line-height: 1.4; height: calc(1.4em * 3); overflow: hidden; word-wrap: break-word; overflow-wrap: break-word; display: -webkit-box; -webkit-line-clamp: 3; -webkit-box-orient: vertical; }}
    .meta {{ display: flex; flex-direction: column; gap: 4px; font-size: 12px; color: #888; }}
    .meta .time {{ color: #6af; }}
    .meta .stats {{ color: #aaa; }}
    .meta .model {{ color: #8f8; }}
    .empty {{ color: #666; text-align: center; padding: 60px 20px; }}
{extra_styles}
  </style>
  {privacy_head()}
</head>
<body>
{notifications_html}
  <div class="container">
{form_html}
    {'' if interactive else '<button data-reveal>Show sensitive</button>'}
  <section id="gallery" {'hidden' if interactive else ''}>
    <h1>{'Gallery' if interactive else 'Image Prompt Generator'}</h1>
    {_studio_asset('gallery.html') if interactive else ''}
    <div id="collection-list" {'hidden' if interactive else ''}>
    <p class="subtitle">{run_count} generation runs</p>

    <div class="grid" id="collections">
{active_cards_joined}
    </div>{'<noscript>' if interactive else ''}{archived_section}{flat_archive_section}{'</noscript>' if interactive else ''}
    </div>
  </section>
{log_panel_html}
  </div>
{queue_html}
{js_html}
</body>
</html>
'''
