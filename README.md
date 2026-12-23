# Prompt to Image Variations

Local procedural prompt generation and image rendering for Qwen-Image 2.1 Turbo on Apple Silicon.

The application asks a local Muse Glimmer 1.5 model in LM Studio to create a Qwen-Image-oriented Tracery grammar, expands that grammar into prompt variations, and optionally renders them with a persistent 4-bit Qwen-Image 2.1 Turbo checkpoint through mflux. SeedVR2 2× enhancement is available as a second local stage.

No paid or hosted inference API is used.

## Requirements

- macOS on Apple Silicon
- Python 3.11+
- [uv](https://docs.astral.sh/uv/)
- LM Studio with `meta/muse-glimmer-1.5`
- LM Studio CLI (`lms`) on `PATH`
- Enough free disk space to download the source checkpoint and save the approximately 5 GB q4 checkpoint

## Installation

```bash
uv sync --group dev
uv sync --extra images --group dev
```

Start the LM Studio local server at `http://localhost:1234/v1`. The configured model ID is:

```text
meta/muse-glimmer-1.5
```

Override it when necessary:

```bash
export PROMPT_GEN_LM_STUDIO_MODEL=meta/muse-glimmer-1.5
```

## Provision Qwen-Image 2.1 Turbo q4

The application intentionally loads only a previously saved 4-bit checkpoint. Default location:

```text
~/Library/Application Support/mflux/models/qwen-image-2.1-turbo-q4
```

Download the [prequantized mflux bundle](https://huggingface.co/mflux-community/qwen-image-2-1-turbo-mflux-q4) directly (~10 GB). No full-precision source checkpoint is needed.

```bash
uv run python scripts/download_qwen_image.py
```

Requires curl. Re-run to resume interrupted transfers and verify SHA-256 for large files. For a custom location, set this before downloading and launching:

```bash
export PROMPT_GEN_IMAGE_MODEL_PATH=/absolute/path/to/qwen-image-2.1-turbo-q4
```

## Memory handoff

Grammar inference and image inference do not coexist in unified memory. Immediately before loading Qwen-Image 2.1 Turbo or SeedVR2, the application runs:

```bash
lms unload --all
```

Image generation fails closed if the CLI is missing, times out, or cannot unload the models. Qwen-Image is released before SeedVR2; image models are released before Muse Glimmer 1.5.

On a grammar cache miss, workers serialize the LM Studio inventory check and load. For localhost, 127.0.0.1 and ::1, Studio compares the HTTP inventory with `lms ps --json` before loading or reusing Muse, after loading and before grammar repair. A matching instance with 8192 tokens or unknown context is reused. A different context requires an idle instance with no queued requests before replacement. A load timeout triggers inventory checks, not another load request.

If the CLI is unavailable, inventories disagree or Muse has multiple instances, generation stops. Check both `modelKey` and `identifier` in `lms ps --json`: an uninstalled model may still hold the Muse identifier. Resolve the conflict in LM Studio before retrying. Remote servers use their own HTTP inventory only.

Muse uses LM Studio’s native streaming chat with low reasoning and conversation storage disabled. Only the final message is used for grammar validation and caching. Generation Logs report fragment counts, not generated text. `PROMPT_GEN_LM_STUDIO_TIMEOUT` defaults to 600 seconds without useful text. Incoming lines also trigger a 30-minute check per attempt. A completed but invalid grammar gets one repair; interrupted streams and token-limit failures are never cached.

Within a batch, Qwen-Image weights stay loaded but only the current prompt's embeddings are retained. Failed inference/image saves clear those embeddings. Other LM Studio clients can still reload Muse Glimmer 1.5 during image work: unloading is not an exclusive memory reservation.

Generation and enhancement stream `[image-memory]` JSON records to stderr before and after each image (or `failed` on an ordinary exception). Records contain the output filename and MLX `active_bytes`, `cache_bytes`, and `process_peak_bytes`, without prompt text. The peak is the process-wide high-water mark, not a reset per-image peak; these are MLX allocations, not total system memory. Native aborts cannot emit the final snapshot. Web workers forward these records to the live log stream.

## CLI

Generate prompts:

```bash
uv run python src/cli.py \
  --prompt "a barn owl on a mossy branch" \
  --count 20
```

Generate prompts and Qwen-Image 2.1 Turbo images:

```bash
uv run python src/cli.py \
  --prompt "a bilingual science museum poster" \
  --count 4 \
  --generate-images \
  --images-per-prompt 1 \
  --width 1024 \
  --height 1024
```

Generate and enhance:

```bash
uv run python src/cli.py \
  --prompt "a cinematic mountain observatory" \
  --count 2 \
  --generate-images \
  --enhance \
  --enhance-after
```

Enhance existing images:

```bash
uv run python src/cli.py --enhance-images path/to/image.png
uv run python src/cli.py --enhance-images path/to/folder/
uv run python src/cli.py --enhance-images "generated/prompts/*/*.png"
```

Resume from existing artifacts:

```bash
uv run python src/cli.py --from-grammar generated/grammars/example.tracery.json --count 50
uv run python src/cli.py --from-prompts generated/prompts/run-id --generate-images --resume
```

`--from-prompts` bypasses Muse and processes numbered prompts in numeric order. Add `--resume` to skip existing images without shifting their indices.

Important options:

| Option | Purpose |
|---|---|
| `--prompt TEXT` | Source image idea |
| `--count INT` | Number of Tracery expansions |
| `--generate-images` | Render expanded prompts |
| `--images-per-prompt INT` | Images per prompt; `0` keeps a prompt-only layout |
| `--width`, `--height` | Output dimensions; multiples of 16 |
| `--seed INT` | Reproducible starting seed |
| `--max-prompts INT` | Limit prompts rendered as images |
| `--no-enhance-tiled-vae` | Disable SeedVR2 tiling; does not affect the image generator |
| `--enhance` | Apply SeedVR2 2× enhancement |
| `--enhance-softness FLOAT` | SeedVR2 softness from 0 to 1 |
| `--enhance-after` | Release Qwen-Image 2.1 Turbo before batch enhancement |
| `--dry-run` | Print grammar without rendering |
| `--serve` | Start the web UI |

Model architecture, quantization, inference steps, and guidance are deliberately not configurable. Generation always uses distilled Qwen-Image 2.1 Turbo q4, 8 inference steps, and guidance 1.0. Dimensions must be 64–4096, divisible by 16. Legacy/unknown-model runs cannot be rendered in place; import their grammar into a new run instead. Historical galleries remain readable.

## Web UI

```bash
uv run python src/cli.py --serve
```

Open `http://localhost:8000`. To install **Studio** in its own window, use Chrome's install option on `/index`, or **Share → Add to Home Screen** in Safari on iPhone. Use a normal browser window, not private browsing. On another device, including over Tailscale, use an HTTPS address for the app; a plain HTTP network IP does not provide the [required secure context](https://developer.mozilla.org/en-US/docs/Web/Progressive_web_apps/Guides/Making_PWAs_installable#https_localhost_or_loopback_are_required).

Studio still needs the Mac server for generation and browsing. Once activated, the service worker offers **Retry** when a page cannot connect. It never caches prompts, images or galleries, and never queues or retries generation requests.

**Create** starts in Direct mode:

- **Direct** sends the exact prompt to Qwen Turbo. Choose 1–100 images, a ratio and optionally a starting seed. The worker saves one prompt and a separate image and seed record for each result. It never loads Muse or expands a grammar. The existing `lms unload --all` memory handoff still runs before rendering.
- **Variations** uses Muse and Tracery. Review the prompts in a gallery first (default), or check **Generate images automatically**. The submit button shows the total number of images.
- **Grammar** accepts pasted JSON or imports a grammar from an existing gallery. Preview three sample expansions without queueing work. Rendering is optional.

Create shows the 40 newest images. **Gallery → Images** shows the newest images first, with **Load more** for older results. **Collections** lists runs and archives. Both views share the queue.

Both Gallery tabs have independent filters. Search prompts in **Images** or titles in **Collections**, ignoring case. Choose **Safe only** or **Sensitive only**, then sort newest or oldest first. Filtering never reveals masked content. **Reset filters** resets only the current tab and does not change Show/Hide.

Open **More filters** for source (Direct, Variations or Grammar) and inclusive dates in the server's local time. Images use file modification time; collections use their timestamp. Unknown sources, including some older archives, appear under **All sources**.

- **Images**: combine Favorites, collection, orientation and render type. Orientation uses saved dimensions. Original matches the saved size; Enhanced is inferred from one or more exact 2× increases on both axes. Files with missing or inconsistent dimensions appear under **All renders**.
- **Collections**: choose active runs, archives or both, and filter by empty/with images, favorites and sensitive images. **Sensitive only** includes mixed collections and marked empty runs. **Has sensitive images** requires at least one actual sensitive image. Filtering this list does not limit grammar imports in Create.

Open an image from either grid to inspect its prompt and render settings or jump to its collection. Toggle **Favorite** to add or remove a star. Favorites are shared across browsers and survive restarts. A small `.favorite` file beside the image tracks that version without modifying the PNG.

**Reuse prompt** opens Direct and **Create variations** opens Variations. Neither queues a job. Drafts stay in the browser tab; replacing a different prompt requires confirmation.

**Regenerate** uses a random seed. **Reproduce** reuses the saved seed when the original Turbo prompt, model, size and seed are available. Both queue one image in a new collection, leaving the original untouched. If an older image lacks a saved prompt, Gallery shows the collection's numbered prompt when available and disables Reproduce.

### Select and update multiple results

Choose **Select** in Gallery. Click or tap tiles to toggle them, or Shift+click a second tile to add a range in the current order. **Select loaded** includes only the currently loaded results, not later pages or new arrivals. Use **Load more** to extend the grid. Changing filters, sort or tabs ends selection.

- **Images**: add or remove favorites, or mark images sensitive or safe. Change a sensitive collection's label first if it controls the image.
- **Collections**: mark active collections sensitive or safe. Archives stay read-only. Marking a collection safe preserves individual image labels.
- **Keyboard**: Enter or Space toggles a focused tile. Cmd+A / Ctrl+A selects loaded results when focus is on a tile or the selection bar. Escape cancels selection.

Actions apply immediately. If only some updates succeed, the remaining eligible items stay selected for retry. A replaced image must be selected again. Bulk actions never delete files or submit generation jobs.

### Visual privacy

Use **Mark sensitive** in image details or inside a collection. **Mark collection sensitive** covers every current and future image in that run. **Mark collection safe** removes only the collection label; previously marked individual images stay sensitive. Labels are shared across browsers and stored as small `.sensitive` files alongside the results. Archived copies keep the labels they had when saved.

By default, sensitive images are blurred and their captions hidden. A collection with any marked image also hides its shared title and grammar. **Show sensitive** reveals everything until you choose **Hide sensitive**. This preference persists without a timer and syncs across tabs for the same browser profile and site address. A different browser or address (for example, Tailscale instead of localhost) starts hidden.

Create defaults to **9:16 (720 × 1280 px)** with **Mark generated content as sensitive** checked. Hover over a ratio to preview its dimensions. Uncheck the box to opt out for the tab session. Sensitive drafts are masked after submission; use **Show sensitive** to resume editing. Regenerate, Reproduce and Generate copy inherit the source label.

This is visual masking, not access control. Original files, direct URLs, API responses and page source remain accessible. Previously exported pages are snapshots; reopen the collection in the app for current labels.

On macOS, move any existing Turbo folder from `~/Library/Caches/mflux/models/` into the Application Support location above or set `PROMPT_GEN_IMAGE_MODEL_PATH`. Image batches check the checkpoint before requesting a new grammar.

Gallery features:

- queued grammar and prompt generation
- direct Tracery grammar import
- prompt-only gallery layouts
- per-prompt or batch image generation
- SeedVR2 enhancement
- live progress through server-sent events
- editable grammar history
- galleries and archived images

Expand **Queue** at the bottom of the index or an interactive gallery to see the running job and waiting jobs in execution order. Rows include gallery links, prompt previews, and expandable requested settings. A batch is one job with its own progress—not separately queued images.

**Stop current** terminates the active worker; **Clear waiting jobs** leaves it running. The panel stays available when empty, preserves expansion during updates, and marks disconnected/stale state. **Retry queue status** recovers failed status requests. Completion provides a gallery link and an explicit refresh button instead of reloading away unsaved edits. Static exported galleries remain offline-only.

## Prompt format

Muse Glimmer 1.5 returns strict Tracery JSON. Each expansion is a continuous English caption for [Qwen-Image 2.1 Turbo](https://huggingface.co/mflux-community/qwen-image-2-1-turbo-mflux-q4). Lead with the main subject or artifact and the chosen visual treatment. Bind exact quoted text to its surface and describe layouts in reading order. Preserve explicit constraints and keep unspecified traits variable.

Muse Glimmer 1.5 treats the input as a creative brief, not an exhaustive list of allowed details. Relevant unspecified traits—appearance, clothing, pose, materials, setting, light, palette, composition and typography—are creative axes. Open briefs usually use 2–5 meaningful variation groups, within eight rules total; dependent choices stay bundled to avoid contradictory combinations. A specified photograph stays photographic, but an unspecified medium can explore photography, painting, illustration, print, collage and renders.

Cache keys include schema, template contents, prompt model, canvas, temperature and input, so edited instructions automatically select a new cache key. Cache hits are revalidated. Invalid fresh output receives one repair attempt before a clear error. The example in `templates/system_prompt.txt` keeps its requested ceramic canister and exact headline fixed, with seven alternatives each for medium/treatment, layout/viewpoint/typography, vessel appearance, and setting/light.

## Output

```text
generated/
├── grammars/                 # Cached Tracery grammars and raw LM responses
├── prompts/<run-id>/         # Prompt text, metadata, gallery, images, worker log
├── saved/                    # Archived PNG images with embedded metadata
├── queue.json
└── index.html
```

Generation metadata always records:

```json
{
  "model": "qwen-image-2.1-turbo",
  "steps": 8,
  "guidance": 1.0,
  "quantize": 4
}
```

Run metadata also records the checkpoint path, mflux version, distilled variant, prompt schema/model, and source revision when a checkpoint provenance manifest is available (otherwise `null`, never guessed). Each rendered PNG has a `.generation.json` sidecar with its actual seed, exact caption and original dimensions. Enhancement leaves that generation record intact.

## Verification

```bash
uv run ruff check src tests
uv run pytest -q
```

Tests mock LM Studio and mflux. Hardware smoke tests require the provisioned checkpoint and working Metal access.

Queue browser checks use real generated pages, HTTP/SSE endpoints, and a temporary queue; only the inference child is replaced. No live queue or models are touched:

```bash
uv run playwright install chromium
RUN_BROWSER_TESTS=1 uv run pytest tests/test_queue_panel_browser.py -q
```

To use installed Google Chrome instead of downloading Chromium, set `PLAYWRIGHT_CHANNEL=chrome`. Browser checks are opt-in; normal `pytest` runs skip them.

```bash
uv run python scripts/verify_qwen_image.py --mode checkpoint
uv run python scripts/verify_qwen_image.py --mode corpus
uv run python scripts/verify_qwen_image.py --mode e2e
```

The corpus generates 12 requests twice; inspect its saved samples for semantic coherence. E2E runs two uncached Muse Glimmer 1.5 → Qwen-Image 2.1 Turbo q4 → SeedVR2 cycles at 864×1152, recording dimensions, memory and LM Studio state. Outputs are in `generated/verification/`. These checks are opt-in and use local inference. Worker heartbeats keep long tasks observable; `PROMPT_GEN_WORKER_TIMEOUT` controls process-polling intervals, not a generation deadline. Web and CLI batches have no overall time limit by default. Cancel stuck work from the queue; heartbeats do not prove useful inference progress. Callers that explicitly supply a finite `Worker(task_timeout=...)` still get a deadline, reported as a timeout failure rather than user cancellation.

Worker failures retain the exit code/signal, any reported task error, and a bounded stderr tail (20 entries, up to 1024 characters each). Progress output, oversized lines and invalid UTF-8 cannot hide the final native error. Process termination and stderr-reader cleanup use bounded waits.

Turbo Q4 on M4 Max / 36 GiB (2026-12-17): one 864×1152 image took 57.8 s, including model loading, with a 23.50 GB MLX active peak. The renderer temporarily targets 1 GiB of reusable MLX cache (not a cap on active memory). Long batches and combined SeedVR2 operation were not benchmarked. Historical FLUX results only: [verification report](docs/flux3-verification.md).

## Troubleshooting

**LM Studio unreachable** — Start its local server and ensure the base URL is `http://localhost:1234/v1`.

**Muse Glimmer 1.5 not available** — Install/load `meta/muse-glimmer-1.5`. Confirm with `lms ps`.

**Image generation refuses to start** — Confirm `lms` is on `PATH` and `lms unload --all` succeeds.

**Qwen-Image 2.1 Turbo checkpoint missing** — Run the q4 provisioning command or set `PROMPT_GEN_IMAGE_MODEL_PATH`.

**Out of memory** — Reduce dimensions and enable deferred enhancement. SeedVR2 tiling affects enhancement only.

**Leaked semaphore warning** — Indicates shutdown cleanup, not proof of a GPU memory leak. Inspect the task's exit code/signal, recent stderr and `[image-memory]` records. Also check whether another LM Studio client reloaded Muse Glimmer 1.5 during image work.

**Invalid grammar JSON** — Retry with `--no-cache`; inspect the cached raw LM response.

## Credits

- [Qwen-Image 2.1 Turbo](https://huggingface.co/mflux-community/qwen-image-2-1-turbo-mflux-q4) (mflux q4 checkpoint)
- [mflux](https://github.com/filipstrand/mflux) by Filip Strand
- [Tracery](https://github.com/galaxykate/tracery)
