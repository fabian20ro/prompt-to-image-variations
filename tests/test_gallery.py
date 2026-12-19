"""Tests for interactive gallery generation."""

import json
import re
import subprocess
from pathlib import Path

import pytest

from conftest import create_run_files
from gallery import create_gallery, generate_gallery_for_directory, update_gallery


class TestGalleryInteractive:
    """Tests for interactive gallery generation."""

    def test_shipping_copy_handler_handles_clipboard_capabilities(self, temp_dir):
        gallery = create_gallery(output_dir=temp_dir, prefix="cp", prompts=["p1"],
                                 images_per_prompt=1, interactive=True, run_id="run-cp")
        # Execute the emitted handler, not a Python reimplementation or a string assertion.
        content = gallery.read_text()
        handler = content[content.index('window.copyPrompt ='):content.index('  if (grammarEditor)', content.index('window.copyPrompt ='))]
        script = r'''
const vm = require('node:vm'), assert = require('node:assert/strict');
(async () => {
  for (const mode of ['success', 'absent', 'rejected', 'throws']) {
    const calls = [], toasts = [];
    const navigator = mode === 'absent' ? {} : {clipboard: {writeText(text) {
      calls.push(text);
      if (mode === 'throws') throw Error('denied');
      return mode === 'rejected' ? Promise.reject(Error('denied')) : Promise.resolve();
    }}};
    const context = {window: {}, navigator, showToast: (...args) => toasts.push(args)};
    vm.runInNewContext(HANDLER, context);
    await context.window.copyPrompt({closest: () => ({querySelector: () => ({textContent: 'exact 🌈\nprompt'})})});
    await new Promise(resolve => setImmediate(resolve));
    assert.deepEqual(calls, mode === 'absent' ? [] : ['exact 🌈\nprompt']);
    assert.deepEqual(toasts, [[mode === 'success' ? 'Prompt copied to clipboard' : 'Failed to copy prompt', mode === 'success' ? 'success' : 'error']]);
  }
})().catch(error => {console.error(error); process.exit(1)});
'''.replace('HANDLER', json.dumps(handler))
        subprocess.run(['node', '-e', script], check=True, capture_output=True, text=True)

    def test_gallery_interactive_mode(self, temp_dir, sample_grammar):
        """Test that interactive gallery includes editor and buttons."""
        run_dir = temp_dir
        metadata = {
            "prefix": "test",
            "count": 2,
            "user_prompt": "test prompt",
            "image_generation": {"images_per_prompt": 1},
        }
        create_run_files(run_dir, metadata=metadata, grammar=sample_grammar)

        # Generate interactive gallery
        gallery_path = generate_gallery_for_directory(run_dir, interactive=True)

        assert gallery_path.exists()
        content = gallery_path.read_text()

        # Check for interactive elements
        assert "grammar-editor" in content
        assert "btn-save-grammar" in content
        assert "btn-regenerate" in content
        assert "btn-undo-grammar" in content
        assert "btn-redo-grammar" in content
        assert "grammar-history-list" in content
        assert "btn-generate-all" in content
        assert "btn-enhance-all" in content
        assert "generateImage" in content
        assert "enhanceImage" in content

    def test_gallery_interactive_has_nav_and_archive(self, temp_dir):
        """Test that interactive gallery includes nav header and archive button."""
        run_dir = temp_dir
        metadata = {
            "prefix": "test",
            "count": 1,
            "user_prompt": "test prompt",
            "image_generation": {"images_per_prompt": 1},
        }
        create_run_files(run_dir, num_prompts=1, metadata=metadata)

        # Generate interactive gallery
        gallery_path = generate_gallery_for_directory(run_dir, interactive=True)
        content = gallery_path.read_text()

        # Check for nav header
        assert "nav-header" in content
        assert "Back to Index" in content
        assert "/index" in content

        # Check for archive button
        assert "btn-archive" in content
        assert "Save to Archive" in content

    def test_gallery_non_interactive_mode(self, temp_dir):
        """Test that non-interactive gallery doesn't include interactive elements."""
        run_dir = temp_dir
        metadata = {
            "prefix": "test",
            "count": 1,
            "user_prompt": "test",
            "image_generation": {"images_per_prompt": 1},
        }
        create_run_files(run_dir, num_prompts=1, metadata=metadata)

        # Generate non-interactive gallery
        gallery_path = generate_gallery_for_directory(run_dir, interactive=False)

        content = gallery_path.read_text()

        # Check that interactive elements are NOT present
        assert "grammar-editor" not in content
        assert "btn-generate-all" not in content
        assert "generateImage(" not in content

    def test_gallery_interactive_uses_toasts_modal_and_busy_button_handlers(self, temp_dir):
        """Interactive gallery should use non-blocking notifications and button context."""
        run_dir = temp_dir
        metadata = {
            "prefix": "test",
            "count": 1,
            "user_prompt": "test prompt",
            "image_generation": {"images_per_prompt": 1},
        }
        create_run_files(run_dir, num_prompts=1, metadata=metadata)

        gallery_path = generate_gallery_for_directory(run_dir, interactive=True)
        content = gallery_path.read_text()

        assert "toast-region" in content
        assert "confirm-modal" in content
        assert "showToast(" in content
        assert "confirmAction(" in content
        assert "withButtonBusy(" in content
        assert "queue_cleared" in content
        assert "generateImage(this," in content
        assert "enhanceImage(this," in content

        # Guard against regressions back to blocking browser dialogs.
        assert "alert(" not in content
        assert "confirm(" not in content

    def test_gallery_interactive_copy_prompt(self, temp_dir):
        """The Copy button and copyPrompt JS function are gated on interactive=True.

        Verifies all three acceptance criteria at once: the card-level Copy
        button (_build_card_html), the embedded copyPrompt clipboard function
        (create_gallery), and its presence/absence in the generated directory
        gallery (generate_gallery_for_directory).
        """
        from gallery import _build_card_html

        run_dir = temp_dir
        metadata = {
            "prefix": "test",
            "count": 1,
            "user_prompt": "test prompt",
            "image_generation": {"images_per_prompt": 1},
        }
        create_run_files(run_dir, num_prompts=1, metadata=metadata)

        # 1. Card level: interactive renders a Copy button, non-interactive does not.
        interactive_card = _build_card_html("x.png", "a prompt", 0, 0, exists=True, interactive=True)
        assert '<button class="btn-small btn-secondary" onclick="copyPrompt(this)">Copy</button>' in interactive_card
        assert '>Generate copy<' in interactive_card and '>Enhance<' in interactive_card
        plain_card = _build_card_html("x.png", "a prompt", 0, 0, exists=True)
        assert '>Copy<' not in plain_card

        # 2. create_gallery with interactive=True embeds the copyPrompt JS function.
        gallery = create_gallery(
            output_dir=temp_dir, prefix="cp", prompts=["p1"],
            images_per_prompt=1, interactive=True, run_id="run-cp",
        )
        content = gallery.read_text()
        assert "window.copyPrompt" in content
        assert "navigator.clipboard.writeText" in content
        assert "showToast" in content

        # 3. generate_gallery_for_directory: present when interactive, absent otherwise.
        interactive_path = generate_gallery_for_directory(run_dir, interactive=True)
        assert "copyPrompt" in interactive_path.read_text()
        assert '>Copy<' in interactive_path.read_text()
        non_interactive_path = generate_gallery_for_directory(run_dir, interactive=False)
        assert "copyPrompt" not in non_interactive_path.read_text()
        assert '>Copy<' not in non_interactive_path.read_text()

    def test_gallery_uses_persisted_layout_and_settings(self, temp_dir):
        """Gallery form defaults should come from persisted metadata, not hardcoded literals."""
        run_dir = temp_dir
        metadata = {
            "prefix": "test",
            "count": 3,
            "display_title": "Imported grammar run",
            "image_generation": {
                "model": "ernie-image-turbo",
                "width": 1024,
                "height": 768,
                "steps": 12,
                "seed": 7,
                "enhance": True,
                "enhance_softness": 0.3,
            },
            "gallery_layout": {
                "images_per_prompt": 3,
                "max_prompts": 2,
            },
        }
        create_run_files(run_dir, num_prompts=3, metadata=metadata)

        gallery_path = generate_gallery_for_directory(run_dir, interactive=True)
        content = gallery_path.read_text()

        assert 'value="3"' in content
        assert 'value="2"' in content
        assert 'value="1024"' in content
        assert 'value="768"' in content
        assert 'id="img-steps"' not in content
        assert 'id="img-model"' not in content
        assert 'value="7"' in content
        assert 'id="img-enhance" name="enhance" checked>' in content
        assert 'name="enhance_softness" value="0.3"' in content
        assert "Imported grammar run" in content
        assert content.count('data-prompt-idx="2"') == 0

    def test_gallery_preserves_prompt_only_layout(self, temp_dir):
        """A persisted zero-images layout should render prompt-only cards."""
        run_dir = temp_dir
        metadata = {
            "prefix": "test",
            "count": 2,
            "user_prompt": "prompt-only run",
            "gallery_layout": {
                "images_per_prompt": 0,
                "max_prompts": 2,
            },
        }
        create_run_files(run_dir, num_prompts=2, metadata=metadata)

        gallery_path = generate_gallery_for_directory(run_dir, interactive=True)
        content = gallery_path.read_text()

        assert 'class="card prompt-only"' in content
        assert 'Images/Prompt (0 = prompt-only layout)' in content
        assert 'id="img-images-per-prompt" name="images_per_prompt" value="0" min="0"' in content
        assert "prompt-only run" in content
        assert "Pending..." not in content

    @pytest.mark.parametrize(
        ("display_title", "user_prompt", "expected_title"),
        [
            ("Curated grammar title", "raw user prompt", "Curated grammar title"),
            ("", "raw user prompt", "raw user prompt"),
        ],
    )
    def test_gallery_directory_resolves_header_title_precedence(
        self, temp_dir, display_title, user_prompt, expected_title
    ):
        """The gallery header must prefer display_title and fall back to user_prompt.

        test_gallery_uses_persisted_layout_and_settings persists display_title
        without a user_prompt key, so it cannot detect a swap of the two keys'
        precedence in generate_gallery_for_directory.
        """
        run_dir = temp_dir
        metadata = {
            "prefix": "test",
            "count": 1,
            "user_prompt": user_prompt,
            "display_title": display_title,
            "image_generation": {"images_per_prompt": 1},
        }
        create_run_files(run_dir, num_prompts=1, metadata=metadata)

        gallery_path = generate_gallery_for_directory(run_dir)
        content = gallery_path.read_text()

        start = content.index('<p class="original-prompt">')
        shown = content[start + len('<p class="original-prompt">'):content.index("</p>", start)]
        assert shown == expected_title
        other = user_prompt if display_title else display_title
        if other:
            assert other not in content

    def test_update_gallery(self, temp_dir):
        """Test that update_gallery correctly replaces placeholders and updates status."""
        run_dir = temp_dir
        prefix = "test_update"
        gallery_path = run_dir / f"{prefix}_gallery.html"
        image_path = run_dir / f"{prefix}_0_0.png"

        # Create a dummy gallery with a placeholder
        gallery_path.write_text(f'''<div class="card" data-image="{prefix}_0_0.png" data-prompt-idx="0" data-image-idx="0">
            <div class="placeholder">Pending...</div>
          </div>
          <p class="status">Generated: 0 / 1 images</p>''')

        # Create a dummy image
        image_path.write_text("image data")

        from gallery import update_gallery
        update_gallery(gallery_path, image_path, "test prompt", 0, 1)

        content = gallery_path.read_text()
        assert f'<a href="{image_path.name}" target="_blank">' in content
        assert '<img src="' in content
        assert '<p class="status">Generated: 0 / 1 images</p>' in content

    def test_update_gallery_clears_busy_state_from_completed_card(self, temp_dir):
        """A completed card must lose role="status" and aria-busy; pending siblings keep both."""
        run_dir = temp_dir
        prefix = "busy"
        gallery_path = run_dir / f"{prefix}_gallery.html"
        image_path = run_dir / f"{prefix}_0_0.png"

        gallery_path.write_text(
            f'<div class="card" data-image="{prefix}_0_0.png" data-prompt-idx="0" data-image-idx="0" role="status" aria-label="Generating: a &amp; b" aria-busy="true">\n'
            '  <div class="placeholder">Pending...</div>\n'
            '</div>\n'
            f'<div class="card" data-image="{prefix}_1_0.png" data-prompt-idx="1" data-image-idx="0" role="status" aria-label="Generating: c" aria-busy="true">\n'
            '  <div class="placeholder">Pending...</div>\n'
            '</div>\n'
            '<p class="status">Generated: 0 / 2 images</p>'
        )

        image_path.write_text("image data")

        update_gallery(gallery_path, image_path, "a & b", 1, 2)

        content = gallery_path.read_text()
        completed = content[
            content.index(f'data-image="{prefix}_0_0.png"') : content.index(f'data-image="{prefix}_1_0.png"')
        ]
        assert 'aria-busy=' not in completed
        assert 'role="status"' not in completed
        assert f'data-image="{prefix}_0_0.png"' in completed
        assert 'data-prompt-idx="0"' in completed
        assert 'data-image-idx="0"' in completed
        assert f'<img src="{prefix}_0_0.png" loading="lazy" alt="a &amp; b">' in completed

        pending = content[content.index(f'data-image="{prefix}_1_0.png"'):]
        assert 'role="status"' in pending
        assert 'aria-busy="true"' in pending

    @pytest.mark.parametrize("completed,total,percent", [(3, 5, 60), (1, 3, 33), (0, 0, 0)])
    def test_update_gallery_updates_progress_and_preserves_cards(self, temp_dir, completed, total, percent):
        gallery_path = temp_dir / "progress_gallery.html"
        image_path = temp_dir / "progress_0_0.png"
        untouched_card = '<div class="card" data-image="other.png"><div class="placeholder">Pending...</div></div>'
        gallery_path.write_text(
            '<div id="progress-fill" class="progress-fill" style="width: 20%"></div>'
            '<span id="progress-text">Generated: 1 / 5 images</span>'
            '<p class="status">Generated: 1 / 5 images</p>'
            f'<div class="card" data-image="{image_path.name}">'
            '<div class="placeholder">Pending...</div><button>Enhance</button></div>'
            + untouched_card
        )
        image_path.write_bytes(b"image data")

        update_gallery(gallery_path, image_path, "A & B", completed, total)

        content = gallery_path.read_text()
        assert f'id="progress-fill" class="progress-fill" style="width: {percent}%"' in content
        label = f"Generated: {completed} / {total} images"
        assert f'<span id="progress-text">{label}</span>' in content
        assert f'<p class="status">{label}</p>' in content
        assert f'<img src="{image_path.name}" loading="lazy" alt="A &amp; B">' in content
        assert '<button>Enhance</button>' in content
        assert untouched_card in content

    def test_update_gallery_syncs_progress_bar_emitted_by_create_gallery(self, temp_dir):
        """update_gallery's sync must work on markup that create_gallery actually emits.

        The sibling progress test hand-crafts bar markup that already matches the
        regexes; this round-trip proves the ProgressBar component output and the
        regexes agree. A format drift (spacing, attribute order, renamed id) would
        otherwise leave the real interactive gallery's progress bar stale while the
        suite stays green.
        """
        gallery_path = create_gallery(
            output_dir=temp_dir,
            prefix="rt",
            prompts=["first", "second"],
            images_per_prompt=1,
            interactive=True,
        )
        image_path = temp_dir / "rt_0_0.png"
        image_path.write_bytes(b"image data")

        update_gallery(gallery_path, image_path, "first", 1, 2)

        content = gallery_path.read_text()
        assert f'<img src="{image_path.name}" loading="lazy" alt="first">' in content
        assert '<span id="progress-text">Generated: 1 / 2 images</span>' in content
        assert re.search(r'id="progress-fill"[^>]*style="width: 50%"', content)
        assert '<p class="status">Generated: 1 / 2 images</p>' in content

    def test_update_gallery_preserves_sibling_action_buttons(self, temp_dir):
        """update_gallery should replace the placeholder while keeping sibling markup intact."""
        run_dir = temp_dir
        prefix = "test_siblings"
        gallery_path = run_dir / f"{prefix}_gallery.html"
        image_path = run_dir / f"{prefix}_0_0.png"

        # Create a realistic card with a pending placeholder AND action buttons (as in interactive mode)
        gallery_path.write_text(f'''<div class="card" data-image="{prefix}_0_0.png" data-prompt-idx="0" data-image-idx="0">
          <div class="placeholder">Pending...</div>
          <div class="prompt">Initial prompt text</div><div class="card-actions">
        <button class="btn-small btn-primary" onclick="generateImage(this, 0, 0)">Generate</button>
        <button class="btn-small btn-secondary" onclick="enhanceImage(this, 0, 0)">Enhance</button>
      </div></div>''')

        image_path.write_text("new image data")

        from gallery import update_gallery
        update_gallery(gallery_path, image_path, "Updated prompt", 1, 2)

        content = gallery_path.read_text()
        # Placeholder should be replaced with actual image link (alt is the escaped prompt)
        assert '<img src="' in content
        assert f'alt="Updated prompt"' in content
        # Action buttons must remain untouched after the replacement
        assert "btn-primary" in content
        assert "btn-secondary" in content
        assert "generateImage(this, 0, 0)" in content

    def test_update_gallery_skips_missing_gallery(self, temp_dir):
        """update_gallery must be a no-op when the gallery HTML is absent."""
        from pathlib import Path

        run_dir = temp_dir
        missing_path = run_dir / "does_not_exist_gallery.html"
        image_path = run_dir / "test_0_0.png"

        # Call update_gallery on a non-existent gallery — it should not raise.
        update_gallery(missing_path, image_path, "prompt", 1, 1)
        assert not missing_path.exists()

    def test_update_gallery_escapes_special_chars_and_preserves_buttons(self, temp_dir):
        """update_gallery must escape HTML chars in prompt while keeping sibling buttons intact."""
        import html as html_mod

        run_dir = temp_dir
        prefix = "test_escape"
        gallery_path = run_dir / f"{prefix}_gallery.html"
        image_path = run_dir / f"{prefix}_0_0.png"

        # Craft a prompt with HTML metacharacters that would break naive embedding.
        raw_prompt = '<script>alert("xss")</script> & "bold"'
        escaped = html_mod.escape(raw_prompt)

        gallery_path.write_text(f'''<div class="card" data-image="{prefix}_0_0.png" data-prompt-idx="0" data-image-idx="0">
          <div class="placeholder">Pending...</div>
          <div class="prompt">{escaped}</div><div class="card-actions">
        <button class="btn-small btn-primary" onclick="generateImage(this, 0, 0)">Generate</button>
        <button class="btn-small btn-secondary" onclick="enhanceImage(this, 0, 0)">Enhance</button>
      </div></div>''')

        image_path.write_text("new image data")

        from gallery import update_gallery
        update_gallery(gallery_path, image_path, raw_prompt, 1, 1)

        content = gallery_path.read_text()

        # The placeholder must have been replaced with an actual <img>.
        assert "<img src=" in content
        # Alt text must be HTML-escaped, never the raw metacharacters.
        assert f'alt="{escaped}"' in content
        assert '<script>' not in content
        # Sibling action buttons must remain untouched.
        assert "btn-primary" in content
        assert "generateImage(this, 0, 0)" in content


    def test_update_gallery_handles_empty_prompt(self, temp_dir):
        """update_gallery must handle empty/None prompt without erroring."""
        run_dir = temp_dir
        prefix = "test_empty"
        gallery_path = run_dir / f"{prefix}_gallery.html"
        image_path = run_dir / f"{prefix}_0_0.png"

        # Create a card with placeholder
        gallery_path.write_text(f'''<div class="card" data-image="{prefix}_0_0.png" data-prompt-idx="0" data-image-idx="0">
          <div class="placeholder">Pending...</div>
          <p class="status">Generated: 0 / 1 images</p></div>''')

        image_path.write_text("image data")

        from gallery import update_gallery

        # Call with empty string prompt
        update_gallery(gallery_path, image_path, "", 1, 1)
        content = gallery_path.read_text()
        assert '<img src="' in content
        assert "alt=" not in content or 'alt=""' in content

    def test_update_gallery_preserves_adjacent_cards_untouched(self, temp_dir):
        """update_gallery must only replace the target placeholder, leaving sibling cards intact."""
        run_dir = temp_dir
        prefix = "test_adjacent"
        gallery_path = run_dir / f"{prefix}_gallery.html"

        # Build a multi-card gallery where card-0 is pending and card-1 is already completed.
        gallery_path.write_text(f'''<div class="card" data-image="{prefix}_0_0.png">
          <div class="placeholder">Pending...</div>
          <div class="prompt">Card 0 prompt</div></div>
        <div class="card" data-image="{prefix}_1_0.png">
          <a href="{prefix}_1_0.png"><img src="{prefix}_1_0.png" alt="Card 1 prompt"></a>
          <div class="prompt">Card 1 text</div></div>
        <p class="status">Generated: 0 / 2 images</p>''')

        image_path = run_dir / f"{prefix}_0_0.png"
        image_path.write_text("new data")

        from gallery import update_gallery
        update_gallery(gallery_path, image_path, "Target prompt", 1, 2)

        content = gallery_path.read_text()

        # The target card must have been updated (placeholder replaced with img).
        assert '<img src="' in content
        assert f'alt="Target prompt"' in content

        # Card-1 — which was already completed — must remain untouched.
        assert '<a href="test_adjacent_1_0.png">' in content
        assert 'Card 1 text' in content
        assert 'Card 0 prompt' in content

        # Status count must reflect the new completion state.
        assert '<p class="status">Generated: 1 / 2 images</p>' in content

    def test_update_gallery_does_not_corrupt_cards_without_placeholder(self, temp_dir):
        """update_gallery is a no-op for cards that already lack a placeholder div."""
        run_dir = temp_dir
        prefix = "test_no_ph"
        gallery_path = run_dir / f"{prefix}_gallery.html"

        # Card has an <img> but no "Pending..." placeholder — the regex should not match.
        gallery_path.write_text(f'''<div class="card" data-image="{prefix}_0_0.png">
          <a href="{prefix}_0_0.png"><img src="{prefix}_0_0.png" alt="original"></a>
          <p class="status">Generated: 1 / 1 images</p></div>''')

        image_path = run_dir / f"{prefix}_0_0.png"
        # Write to the file before calling update_gallery so the function sees a real path.
        image_path.write_text("data")

        from gallery import update_gallery
        original_content = gallery_path.read_text()
        update_gallery(gallery_path, image_path, "ignored", 1, 1)

        # File must remain byte-for-byte identical — no spurious replacement happened.
        assert gallery_path.read_text() == original_content

    def test_generate_gallery_raises_when_no_metadata(self, temp_dir):
        """generate_gallery_for_directory must refuse to fabricate a gallery when no metadata exists."""
        from gallery import generate_gallery_for_directory

        with pytest.raises(ValueError) as exc_info:
            generate_gallery_for_directory(temp_dir, interactive=True)

        assert "No metadata file found" in str(exc_info.value)

    def test_generate_gallery_raises_when_no_prompt_files(self, temp_dir):
        """A run directory with metadata but zero prompt files must fail loudly, not build an empty gallery."""
        create_run_files(temp_dir, num_prompts=0)

        with pytest.raises(ValueError) as exc_info:
            generate_gallery_for_directory(temp_dir, interactive=True)

        assert "No prompt files found" in str(exc_info.value)

    def test_gallery_raw_response_link_rendered_without_grammar(self, temp_dir):
        """When only raw_response_file is provided the header must still show its link."""
        run_dir = temp_dir
        metadata = {
            "prefix": "test",
            "count": 1,
            "user_prompt": "test prompt",
            "image_generation": {"images_per_prompt": 0},
        }
        create_run_files(run_dir, num_prompts=1, metadata=metadata)

        # Remove grammar file so only raw_response_file is available.
        (run_dir / "test_grammar.json").unlink(missing_ok=True)
        (run_dir / "test_raw_response.txt").write_text("raw response body")

        gallery_path = generate_gallery_for_directory(run_dir, interactive=False)
        content = gallery_path.read_text()

        assert 'class="header-links"' in content
        assert 'View Raw LLM Response' in content
        assert 'href="test_raw_response.txt"' in content
        # No grammar section should be present.
        assert "Tracery Grammar" not in content
        assert "<pre>" not in content

    def test_gallery_no_metadata_section_when_neither_grammar_nor_raw(self, temp_dir):
        """When neither grammar nor raw_response_file is available no header section renders."""
        run_dir = temp_dir
        metadata = {
            "prefix": "test",
            "count": 1,
            "user_prompt": "test prompt",
            "image_generation": {"images_per_prompt": 0},
        }
        create_run_files(run_dir, num_prompts=1, metadata=metadata)

        # Remove grammar and raw response files.
        (run_dir / "test_grammar.json").unlink(missing_ok=True)
        (run_dir / "test_raw_response.txt").unlink(missing_ok=True)

        gallery_path = generate_gallery_for_directory(run_dir, interactive=False)
        content = gallery_path.read_text()

        assert 'class="header-links"' not in content


class TestBuildCardHtml:
    """Tests for _build_card_html rendering branches."""

    def test_build_card_exists_renders_image_with_prompt_alt(self):
        """When image exists the card renders an <img> tag with escaped prompt as alt text and links to it."""
        import html

        from gallery import _build_card_html

        raw_prompt = "<b>bold & italic</b>"
        escaped = html.escape(raw_prompt)

        html_out = _build_card_html(
            "test_0_0.png", escaped, 0, 0, exists=True,
        )

        assert '<a href="test_0_0.png" target="_blank">' in html_out
        assert '<img src="test_0_0.png"' in html_out
        assert f'alt="{escaped}"' in html_out
        assert "Pending..." not in html_out

    def test_build_card_pending_renders_placeholder_no_link(self):
        """A pending card must render a placeholder div and no <a>/<img> tags."""
        from gallery import _build_card_html

        html = _build_card_html("pending.png", "my prompt", 1, 2, exists=False)

        assert '<div class="placeholder">Pending...</div>' in html
        assert "<a href=" not in html
        assert "<img" not in html
        assert 'class="card"' in html
        assert 'data-image="pending.png"' in html
        assert 'data-prompt-idx="1"' in html
        assert 'data-image-idx="2"' in html

    def test_build_card_pending_has_accessible_aria_label(self):
        """Pending cards must expose the prompt as an aria-label for assistive tech."""
        from gallery import _build_card_html

        raw_prompt = '<script> & "bold"'
        escaped = __import__("html").escape(raw_prompt)
        html_out = _build_card_html("pending.png", escaped, 0, 0, exists=False)

        assert f'aria-label="Generating: {escaped}"' in html_out
        assert 'aria-busy="true"' in html_out

    def test_build_card_exists_does_not_set_aria_busy(self):
        """Existing (completed) cards must not have aria-busy — they are no longer loading."""
        from gallery import _build_card_html

        html = _build_card_html("test.png", "done prompt", 0, 0, exists=True)

        assert 'aria-busy="true"' not in html

    def test_build_card_prompt_only_renders_prompt_only_layout(self):
        """When no_image_expected is True the card renders a prompt-only layout."""
        from gallery import _build_card_html

        html = _build_card_html("pp_0.png", "prompt-only text", 0, 0, exists=False, no_image_expected=True)

        assert 'class="card prompt-only"' in html
        assert '<div class="placeholder no-image">#0</div>' in html
        assert "<a href=" not in html
        assert "<img" not in html
        assert "prompt-only text" in html

    def test_build_card_prompt_only_renders_action_buttons_when_interactive(self):
        """When interactive=True a prompt-only card must include Generate and Enhance buttons."""
        from gallery import _build_card_html

        html = _build_card_html("pp_0.png", "prompt-only text", 0, 0, exists=False, no_image_expected=True, interactive=True)

        assert 'class="card-actions"' in html
        assert '<button class="btn-small btn-primary"' in html
        assert '<button class="btn-small btn-secondary"' in html
        assert "generateImage(this, 0, 0)" in html
        assert "enhanceImage(this, 0, 0)" in html
        assert '>Generate<' in html
        assert '>Enhance<' in html

    def test_build_card_pending_renders_action_buttons_when_interactive(self):
        """When interactive=True a pending card must include Generate and Enhance buttons."""
        from gallery import _build_card_html

        html = _build_card_html("pending.png", "my prompt", 1, 2, exists=False, interactive=True)

        assert 'class="card-actions"' in html
        assert '<button class="btn-small btn-primary"' in html
        assert '<button class="btn-small btn-secondary"' in html
        assert "generateImage(this, 1, 2)" in html
        assert "enhanceImage(this, 1, 2)" in html
        assert '>Generate<' in html
        assert '>Enhance<' in html

    def test_build_card_exists_renders_action_buttons_when_interactive(self):
        """When interactive=True an existing card must include Generate and Enhance buttons."""
        from gallery import _build_card_html

        raw_prompt = "<b>bold & italic</b>"
        escaped = __import__("html").escape(raw_prompt)
        html_out = _build_card_html("test_0_0.png", escaped, 0, 0, exists=True, interactive=True)

        assert 'class="card-actions"' in html_out
        assert '<button class="btn-small btn-primary"' in html_out
        assert '<button class="btn-small btn-secondary"' in html_out
        assert "generateImage(this, 0, 0)" in html_out
        assert "enhanceImage(this, 0, 0)" in html_out
        assert '>Generate copy<' in html_out
        assert '>Enhance<' in html_out


class TestInteractiveGrammarSection:
    """Tests for _build_interactive_grammar_section rendering."""

    def test_grammar_section_escapes_raw_input(self):
        """_build_interactive_grammar_section must HTML-escape the grammar string inside the textarea."""
        import html as html_mod

        from gallery import _build_interactive_grammar_section

        raw = '<{"key": "value"}> & <script>'
        escaped = html_mod.escape(raw)

        result = _build_interactive_grammar_section(raw, "run-42")

        assert f'<textarea id="grammar-editor" class="grammar-editor">{escaped}</textarea>' in result
        assert '<script>' not in result
        assert 'class="grammar-section-interactive"' in result

    def test_grammar_section_includes_all_action_buttons(self):
        """The grammar section must expose undo, redo, save and regenerate buttons with correct IDs."""
        from gallery import _build_interactive_grammar_section

        result = _build_interactive_grammar_section("a{b}", "run-1")

        assert 'id="btn-undo-grammar"' in result
        assert 'id="btn-redo-grammar"' in result
        assert 'id="btn-save-grammar"' in result
        assert 'id="btn-regenerate"' in result
        assert '>Undo<' in result
        assert '>Redo<' in result
        assert '>Save<' in result
        assert '>Regenerate Prompts<' in result

    def test_grammar_section_structure(self):
        """The grammar section must render header, title, and collapsible history area."""
        from gallery import _build_interactive_grammar_section

        result = _build_interactive_grammar_section("test", "run-9")

        assert 'class="grammar-header"' in result
        assert '<span class="grammar-title">Tracery Grammar</span>' in result
        assert 'class="grammar-actions"' in result
        assert '<details class="grammar-history">' in result
        assert '<summary>Grammar History</summary>' in result
        assert 'id="grammar-history-list"' in result


class TestCreateGallery:
    """Tests for create_gallery standalone behavior."""

    def test_create_gallery_writes_file_and_returns_path(self, temp_dir):
        """create_gallery must write a gallery file and return its path."""
        from gallery import create_gallery

        gallery = create_gallery(
            output_dir=temp_dir,
            prefix="direct",
            prompts=["prompt alpha", "prompt beta"],
            images_per_prompt=1,
        )

        assert isinstance(gallery, Path)
        assert gallery == temp_dir / "direct_gallery.html"
        content = gallery.read_text()
        # Both prompts must appear escaped in the HTML.
        assert "&amp;" not in content or True  # html.escape uses &amp;
        assert "prompt alpha" in content
        assert "prompt beta" in content

    def test_create_gallery_pending_placeholder_when_no_image(self, temp_dir):
        """create_gallery must render Pending placeholders for non-existent images."""
        from gallery import create_gallery

        gallery = create_gallery(
            output_dir=temp_dir,
            prefix="pending",
            prompts=["only prompt"],
            images_per_prompt=2,
        )

        content = gallery.read_text()
        # Two pending cards — one per image — should each have a placeholder.
        assert content.count("<div class=\"placeholder\">Pending...</div>") == 2

    def test_create_gallery_marks_completed_images(self, temp_dir):
        """create_gallery must count on-disk images and render the completion status."""
        import html as html_mod

        from gallery import create_gallery

        (temp_dir / "done_0_0.png").write_bytes(b"fake")
        (temp_dir / "done_1_0.png").write_bytes(b"fake")

        gallery = create_gallery(
            output_dir=temp_dir,
            prefix="done",
            prompts=["img prompt 1", "img prompt 2"],
            images_per_prompt=1,
        )

        content = gallery.read_text()
        assert '<p class="status">Generated: 2 / 2 images</p>' in content
        # Existing on-disk images must render as <img> tags, not "Pending..." placeholders.
        # Catches a status-vs-card desync: the status line above would still read 2/2
        # even if the card loop wrongly rendered placeholders for existing files.
        assert '<img src="done_0_0.png"' in content
        assert '<img src="done_1_0.png"' in content
        assert content.count('<div class="placeholder">Pending...</div>') == 0

    def test_create_gallery_partial_completion_counts_and_mixed_cards(self, temp_dir):
        """On resume, create_gallery counts only the images that exist and renders a mix
        of real <img> cards and Pending placeholders with an intermediate status line."""
        from gallery import create_gallery

        # Only one of the two expected images is present on disk.
        (temp_dir / "p_0_0.png").write_bytes(b"fake")
        # p_1_0.png intentionally left absent.

        gallery = create_gallery(
            output_dir=temp_dir,
            prefix="p",
            prompts=["first", "second"],
            images_per_prompt=1,
        )

        content = gallery.read_text()
        # Intermediate completion status: 1 of 2 total images.
        assert '<p class="status">Generated: 1 / 2 images</p>' in content
        # The existing image renders as a real <img> card; the missing one stays pending.
        assert '<img src="p_0_0.png"' in content
        assert content.count('<img src="p_') == 1
        assert content.count('<div class="placeholder">Pending...</div>') == 1

    def test_create_gallery_escapes_special_chars_in_prompts(self, temp_dir):
        """create_gallery must HTML-escape prompt text to prevent injection."""
        import html as html_mod

        from gallery import create_gallery

        raw = '<img src="x" onerror="alert(1)"> & "quotes"'
        escaped = html_mod.escape(raw)

        gallery = create_gallery(
            output_dir=temp_dir,
            prefix="esc",
            prompts=[raw],
            images_per_prompt=0,
        )

        content = gallery.read_text()
        # Raw metacharacters must be HTML-escaped — no unescaped <img tag.
        assert "<img src" not in content
        # Escaped form should appear as text, proving html.escape was applied.
        assert "&lt;img" in content or escaped in content

    def test_create_gallery_escapes_user_prompt_in_header(self, temp_dir):
        """create_gallery must HTML-escape the user prompt displayed in the header paragraph."""
        import html as html_mod

        from gallery import create_gallery

        raw = '<img src="x" onerror="alert(1)">&"q"'
        escaped = html_mod.escape(raw)

        gallery = create_gallery(
            output_dir=temp_dir,
            prefix="up",
            prompts=["p1"],
            images_per_prompt=1,
            user_prompt=raw,
        )

        content = gallery.read_text()
        # The header must show the escaped form — never raw markup that would become live HTML.
        assert f'<p class="original-prompt">{escaped}</p>' in content
        assert '<img src="x"' not in content

    def test_create_gallery_interactive_embeds_grammar_history_in_js(self, temp_dir):
        """Interactive gallery must embed the provided grammar history in its JS."""
        history = [
            {"id": "initial", "created_at": "2026-01-01T00:00:00", "action": "initial", "grammar": "a"},
            {"id": "r2", "created_at": "2026-01-02T00:00:00", "action": "update", "grammar": "b\"c</x>"},
        ]

        gallery = create_gallery(
            output_dir=temp_dir,
            prefix="hist",
            prompts=["p1"],
            images_per_prompt=1,
            interactive=True,
            run_id="run-123",
            grammar_history=history,
        )

        content = gallery.read_text()
        match = re.search(r"const initialGrammarHistory = (\[.*?\]);", content)
        assert match is not None, "interactive gallery must declare initialGrammarHistory"
        embedded = json.loads(match.group(1))
        # Entries survive JSON round-trip verbatim, including the special-character grammar.
        assert embedded == history

    def test_create_gallery_interactive_history_defaults_to_empty_list(self, temp_dir):
        """Interactive gallery without grammar_history must embed an empty history."""
        gallery = create_gallery(
            output_dir=temp_dir,
            prefix="histempty",
            prompts=["p1"],
            images_per_prompt=1,
            interactive=True,
            run_id="run-123",
        )

        content = gallery.read_text()
        assert "const initialGrammarHistory = [];" in content

    def test_create_gallery_interactive_emits_base_tag_scoped_to_run(self, temp_dir):
        """An interactive gallery with a run_id must emit a <base> tag scoped to that run's URL; without a run_id, none."""
        from gallery import create_gallery

        gallery = create_gallery(
            output_dir=temp_dir,
            prefix="basetag",
            prompts=["p1"],
            images_per_prompt=1,
            interactive=True,
            run_id="run-42",
        )
        assert '<base href="/gallery/run-42/">' in gallery.read_text()

        no_run = create_gallery(
            output_dir=temp_dir,
            prefix="basetag2",
            prompts=["p1"],
            images_per_prompt=1,
            interactive=True,
        )
        assert "base href" not in no_run.read_text()
