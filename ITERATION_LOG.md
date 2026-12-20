# Iteration Log

> Append-only journal of AI agent work sessions on this project.
> **Add an entry at the end of every iteration.**
> When patterns emerge (same issue 2+ times), promote to `LESSONS_LEARNED.md`.

## Format

Each entry should follow this structure:

---

### [YYYY-MM-DD] Brief Description of Work Done

**Context:** What was the goal / what triggered this work
**What happened:** Key actions taken, decisions made
**Outcome:** Result - success, partial, or failure
**Insight:** (optional) What would you tell the next agent about this?
**Promoted to Lessons Learned:** Yes/No

---

### [2026-07-12] Corrected default-branch CI trigger

**Context:** Compound base-health evidence found that this repository's default branch is `master`, while CI push runs targeted `main`.
**What happened:** Changed the CI push trigger to `master`; pull-request coverage remains unchanged.
**Outcome:** Success — ruff passed, all 555 project tests passed, and the parent Hermes stack restarted healthy on 0.18.2.
**Insight:** Base-branch automation must be checked against the repository's actual default branch, not a conventional branch name.
**Promoted to Lessons Learned:** No

---

### [2026-05-15] Added the shared HTML components test file to the test codemap

**Context:** The test codemap and README coverage summary listed most major test surfaces, but they did not call out `tests/test_html_components.py`, which covers the shared CSS/JS building blocks used by the gallery and index pages.
**What happened:** Added `tests/test_html_components.py` to `docs/codemaps/testing.md` and the README's test coverage list so the shared UI component tests are easier to find.
**Outcome:** Success — docs now reflect the full test surface visible in the current checkout.
**Insight:** Small codemap omissions are easiest to catch when the test file list is compared directly against the current collected suite.
**Promoted to Lessons Learned:** No

---

### [2026-04-04] Added revision-safe grammar regeneration, layout persistence, and grammar-import galleries

**Context:** User reported that regenerating prompts after pasting a new grammar kept stale images attached to changed prompts, and that gallery canvas size could drift from selected `images per prompt` / `max prompts`. User also requested grammar undo/history and a way to create a gallery directly from pasted Tracery grammar.
**What happened:** Added persisted `gallery_layout` metadata with fallback for older runs; changed gallery rendering to respect persisted layout instead of hardcoded form defaults; added per-run persisted grammar history (`*_grammar_history.json`) plus gallery UI controls for undo/redo and revision restore; added local draft persistence so layout-triggered reloads do not drop unsaved grammar edits; changed regenerate flow to auto-save posted grammar, archive existing PNGs, delete active PNGs only after successful backup, and rebuild the gallery from the new prompts/layout; added `/api/generate-from-grammar` for grammar-first gallery creation; updated index UI with a grammar-import form; extended worker/task plumbing and route models; added regression tests for layout persistence, history, safe regeneration, and grammar-import queueing.
**Outcome:** Success — targeted suite passed (`158 passed`) and full suite passed (`324 passed`).
**Insight:** If a route both persists a file and records a revision snapshot, revision capture must happen before overwriting the file or the history bootstrap path will misclassify the first saved revision as the current baseline.
**Promoted to Lessons Learned:** No

---

### [2026-04-03] Migrated pip/venv workflow to uv

**Context:** User requested full migration from `pip` + `venv` to `uv`, with the legacy setup removed rather than kept for compatibility.
**What happened:** Added `pyproject.toml` and committed `uv.lock`; moved runtime/dev deps into `uv` metadata; made `mflux` an optional `images` extra; deleted `requirements.txt` and `requirements-dev.txt`; removed the local `venv/` directory; updated `.gitignore` to `.venv/`; rewrote README, AGENTS, codemaps, repo-local Claude skills/settings, runtime error messages, and CLI help text to use `uv sync` / `uv run`; refreshed the README test-count note after verification.
**Outcome:** Success — `uv lock`, `uv sync --group dev`, and `uv sync --group dev --extra images` all completed successfully; `uv run python src/cli.py --help` worked; full test suite passed under `uv` (`313 passed`).
**Insight:** For this repo’s current flat-import layout, `uv` works cleanly with `tool.uv.package = false`; switching to package/module entrypoints would be a separate refactor.
**Promoted to Lessons Learned:** Yes


---

### [2026-02-24] AI Agent Configuration Restructuring

**Context:** Applied standardized AI agent config guide (informed by "Evaluating AGENTS.md" and "SkillsBench" research) to restructure all agent configuration files.
**What happened:** Rewrote AGENTS.md to remove discoverable content (Quick Start, Project Maps, general coding rules), keeping only non-discoverable constraints (LM Studio, mflux, venv). Migrated two project-specific patterns ("mock external services", "prefer MetadataManager") from AGENTS.md Core Rules to LESSONS_LEARNED.md. Created four sub-agent files in `.claude/agents/` (architect, planner, agent-creator, ux-expert). Simplified CLAUDE.md pointer. Added SETUP_AI_AGENT_CONFIG.md for periodic maintenance.
**Outcome:** Success — AGENTS.md is now lean bootstrap context (~40 lines vs ~70), sub-agents are defined, learning system references are consolidated.
**Insight:** Keeping AGENTS.md small and non-discoverable makes it age better; discoverable instructions drift as code changes but non-discoverable constraints (external services, venv) remain stable.
**Promoted to Lessons Learned:** No

---

### [2026-02-15] Merged CLAUDE instructions into AGENTS and reversed link direction

**Context:** User requested AGENTS as the single instruction source, with CLAUDE reduced to a pointer.
**What happened:** Moved actionable guidance from `CLAUDE.md` into `AGENTS.md` (quick start, core rules, session checklist, dependencies, doc map), and replaced `CLAUDE.md` contents with a one-line instruction to read `AGENTS.md`.
**Outcome:** Success - AGENTS is now the canonical instruction file and CLAUDE is a redirect.
**Insight:** Keeping one canonical instruction file reduces drift between agent entrypoints.
**Promoted to Lessons Learned:** No

---

### [2026-02-15] Added project memory system files and wiring

**Context:** User requested a persistent AI-agent memory system with curated lessons, an append-only iteration log, and AGENTS workflow wiring.
**What happened:** Replaced `LESSONS_LEARNED.md` with a structured curated template, migrated existing validated lessons into categories, created `ITERATION_LOG.md` with required format, and updated `AGENTS.md` with mandatory read/write workflow rules.
**Outcome:** Success - memory system is now present and referenced from `AGENTS.md`.
**Insight:** Keep `LESSONS_LEARNED.md` high-signal and concise; put session detail in the log and only promote repeated/validated patterns.
**Promoted to Lessons Learned:** No

---

### [2026-05-08] Clarified dry-run CLI help and added regression coverage

**Context:** The CLI `--dry-run` option had stale help text and lacked a direct regression test.
**What happened:** Reworded the `--dry-run` help text to say it previews grammar without generating images, and added a CLI test that mocks grammar generation, verifies the preview output, and confirms the full pipeline is not constructed in dry-run mode.
**Outcome:** Success — focused CLI test file passed and the full suite stayed green.
**Insight:** Small CLI text tweaks are worth pinning with a behavior test when they describe a distinct execution path.
**Promoted to Lessons Learned:** No

---

### [2026-05-11] Corrected LM Studio base URL docs

**Context:** The project README and generate skill still pointed at the LM Studio host without the `/v1` API suffix, even though the code and other instructions use the full base URL.
**What happened:** Updated `README.md` and `.claude/skills/generate/SKILL.md` so the documented default matches `http://localhost:1234/v1`.
**Outcome:** Success — documentation now aligns with the configured default base URL.
**Insight:** When a tool-specific skill mirrors README setup instructions, keep both in sync with the actual configured API path.
**Promoted to Lessons Learned:** No

---

### [2026-05-12] Synced README test-suite count with collected tests

**Context:** The README’s development section listed an outdated test-suite count.
**What happened:** Ran `uv run pytest --collect-only -q` to verify the current collection count, then updated the README to say the suite currently collects 330 tests.
**Outcome:** Success — documentation now matches the observed test collection output.
**Insight:** Small maintenance docs can drift quietly; a quick collect-only check is enough to confirm the current count before editing.
**Promoted to Lessons Learned:** No

---
### [2026-05-13] Clarified zero-value prompt-only layout in CLI help

**Context:** The CLI already accepted `--images-per-prompt 0` as a prompt-only layout, but the `--help` text only mentioned the default and did not surface that contract.
**What happened:** Updated `src/cli.py` so the `--images-per-prompt` help string now says `0 = prompt-only layout`, and added a focused CLI test that asserts `--help` includes that wording.
**Outcome:** Success — `uv run pytest tests/test_cli.py -q` passed with 14 tests.
**Insight:** When the code treats `0` as a real sentinel, the CLI help should name that behavior explicitly so users do not assume it is invalid.
**Promoted to Lessons Learned:** No

---

### [2026-05-13] Synced README test-suite count with current collection

**Context:** The README’s development section had drifted from the live test collection count.
**What happened:** Ran `uv run pytest --collect-only -q` and confirmed the suite currently collects 331 tests, then updated the README to match.
**Outcome:** Success — documentation now matches the observed collection output.
**Insight:** Collect-only verification is the cheapest way to keep count-based docs honest.
**Promoted to Lessons Learned:** No

---

### [2026-05-13] Synced stale image-generator codemap note

**Context:** The testing codemap still claimed `tests/test_image_generator.py` aborted because of native MLX/mflux import behavior, but the current checkout had already passed the full suite.
**What happened:** Ran `uv run pytest -q` and `uv run pytest tests/test_image_generator.py -q` to verify the current state, then updated `docs/codemaps/testing.md` to say the image-generator test file runs cleanly and the suite passes.
**Outcome:** Success — the codemap now reflects the live verification result.
**Insight:** When a maintenance note mentions an environment-specific failure, re-run the narrow test before preserving the warning; stale caveats can survive long after the underlying issue is fixed.
**Promoted to Lessons Learned:** Yes

---

### [2026-05-14] Synced prompt-only gallery labels across UI surfaces

**Context:** The interactive gallery and index forms still used the shorter `Images/Prompt (0 = prompt-only)` label, while the CLI help and README already spelled out `0 = prompt-only layout`.
**What happened:** Updated the gallery and gallery index form labels to say `Images/Prompt (0 = prompt-only layout)`, and aligned the focused gallery/index tests with the new wording.
**Outcome:** Success — `uv run pytest tests/test_gallery.py tests/test_gallery_index.py -q` passed (11 tests).
**Insight:** Small copy syncs are easier to keep consistent when the exact runtime label is asserted in the tests that render the surface.
**Promoted to Lessons Learned:** No

---

### [2026-05-14] Clarified shared quantize behavior in CLI help and README

**Context:** The CLI `--quantize` flag already defaulted to 8 and was used by both prompt generation and standalone image enhancement, but the user-facing docs did not say that clearly.
**What happened:** Updated `src/cli.py` help text, the README options table, and the standalone enhancement section to note that `--quantize` applies to generation and enhancement and defaults to 8 when omitted; added a CLI help regression that asserts the new wording appears in `--help` output.
**Outcome:** Success — `uv run pytest tests/test_cli.py -q` passed (14 tests).
**Insight:** When one flag feeds multiple execution paths, the help text should name every path so users do not assume it is generation-only.
**Promoted to Lessons Learned:** Yes

---

### [2026-05-14] Exposed LM Studio base URL default in CLI help

**Context:** The CLI `--base-url` option already defaulted to `http://localhost:1234/v1`, but the help text did not surface that default for users scanning `--help` output.
**What happened:** Updated the `--base-url` help string to include the default URL and added a CLI help regression that asserts the base URL default is visible alongside the existing prompt-only layout/help coverage.
**Outcome:** Success — focused CLI tests passed (`14 passed`).
**Insight:** Click help output can wrap long option descriptions, so tests should assert stable substrings rather than a single exact line when a default is embedded in a long help string.
**Promoted to Lessons Learned:** Yes

### [2026-05-15] Noted benign uv environment warning during test-count verification

**Context:** While checking the live test collection count to keep docs honest, `uv run` emitted a `VIRTUAL_ENV` mismatch warning from the Hermes environment.
**What happened:** Ran `uv run pytest --collect-only -q`, confirmed the suite still collects 331 tests, and recorded that the warning did not block the repo-local command.
**Outcome:** Success — the docs count remains current and the environment quirk is now captured for future runs.
**Insight:** When `uv run` warns about `VIRTUAL_ENV` drift in this checkout, the repo command can still be trusted if the focused verification completes cleanly.
**Promoted to Lessons Learned:** Yes

### [2026-05-15] Documented grammar revision history in the gallery README

**Context:** The gallery now persists grammar revision history and exposes it in the UI, but the README only described the edit/regenerate path and did not mention the restore surface or the on-disk history file.
**What happened:** Updated the README gallery section to mention grammar-history review/restore and added `dragon_grammar_history.json` to the example output structure so the persisted revision file is discoverable.
**Outcome:** Success — user-facing docs now describe the grammar history capability that already exists in the app.
**Insight:** Small persistence features are easier to find later when the README names both the UI affordance and the file written to disk.
**Promoted to Lessons Learned:** No

### [2026-05-15] Documented benign Hermes uv warning in the README test notes

**Context:** `uv run pytest --collect-only -q` still completed successfully, but the shell emitted a recurring `VIRTUAL_ENV` mismatch warning under Hermes that can distract future maintainers during test runs.
**What happened:** Added a short note in the README's testing section explaining that the warning is benign when `uv run` finishes successfully and the repo environment is still used.
**Outcome:** Success — the warning is now documented alongside the test commands that can surface it.
**Insight:** Small environment quirks are easier to remember when they live next to the command that triggers them.
**Promoted to Lessons Learned:** No

### [2026-05-16] Documented prompt-only gallery layout in the README

**Context:** The gallery already supported the `Images/Prompt (0 = prompt-only layout)` control on per-gallery forms, but the README only said image settings were configured per-gallery and did not name the prompt-only affordance.
**What happened:** Added one README sentence under the Web UI section to call out the prompt-only layout control explicitly.
**Outcome:** Success — the user-facing docs now mention the shipped prompt-only gallery behavior in the place readers look for gallery setup details.
**Insight:** When a form exposes a useful zero-value sentinel, the README should name the exact control label so users can find it without hunting through the UI.
**Promoted to Lessons Learned:** No

---

### [2026-05-16] Added missing CLI and gallery-index test surfaces to the README coverage list

**Context:** The README’s development section listed the live 331-test collection count, but its coverage bullet list omitted `tests/test_cli.py` and `tests/test_gallery_index.py` even though both files are part of the current suite.
**What happened:** Ran `uv run pytest --collect-only -q` to verify the live test surface, then updated the README coverage list to include CLI help/validation and gallery index rendering.
**Outcome:** Success — the user-facing test summary now matches the collected suite more completely.
**Insight:** When a README summarizes test coverage, it should name the top-level test modules that users are most likely to search for, not just the broad subsystems.
**Promoted to Lessons Learned:** No

---

### [2026-05-17] Rejected invalid CLI counts before pipeline execution

**Context:** The CLI accepted integer options for prompt count and images per prompt, but the contract only makes sense for positive prompt counts and non-negative images-per-prompt values (`0` is the documented prompt-only layout).
**What happened:** Changed `--count` to `click.IntRange(min=1)` and `--images-per-prompt` to `click.IntRange(min=0)`, added CLI validation regressions for `--count 0` and `--images-per-prompt -1`, and refreshed the README test count after the suite grew by two tests.
**Outcome:** Success — focused CLI tests passed (`16 passed`) and the full suite passed (`333 passed`).
**Insight:** Click's `IntRange` gives early, consistent validation for numeric CLI contracts while preserving documented sentinel values like zero.
**Promoted to Lessons Learned:** No

---

### [2026-06-20] Planned ERNIE-Image-Turbo q4-only migration

**Context:** Requested a thorough plan to replace Z-Image and FLUX support with ERNIE-Image-Turbo at 4-bit quantization and add its Prompt Enhancer.
**What happened:** Audited model coupling across generation, pipeline, CLI, API, worker, HTML forms, metadata, templates, tests, dependencies, and README. Verified mflux 0.18.0 adds ERNIE-Image-Turbo with q4 support but explicitly omits Baidu's Prompt Enhancer; Baidu documents the PE as a separate causal-LM stage receiving prompt, width, and height.
**Outcome:** Planning in progress — ERNIE-only simplification is clear; Prompt Enhancer runtime and persistence behavior require product decisions before implementation.
**Insight:** mflux model support and official ERNIE Prompt Enhancer support are separate integrations; treating PE as part of the mflux generator would hide a required runtime boundary.
**Promoted to Lessons Learned:** No

---

### [2026-06-20] Reviewed ERNIE prompt-engineering guide

**Context:** The user supplied a third-party ERNIE Image prompt-engineering guide while refining the q4-only migration plan.
**What happened:** Compared its recommendations with Baidu's official Prompt Enhancer contract and mflux limitations.
**Outcome:** The guide informs the ERNIE-specific Tracery template and supports optional PE bypass, but does not provide a Prompt Enhancer runtime.
**Insight:** Separate prompt-authoring guidance from PE execution: the former shapes grammar output; the latter is a resolution-aware causal-LM rewrite stage returning structured JSON.
**Promoted to Lessons Learned:** No

---

### [2026-06-20] Removed retired model-family caches

**Context:** After selecting ERNIE-Image-Turbo q4 as the sole generator, the user requested removal of obsolete models and LoRAs from disk.
**What happened:** Removed the cached FLUX.2 Klein 9B model, Z-Image Turbo q4 model, their Hugging Face lock directories, and two Z-Image LoRAs with their locks. Left unrelated FLUX.1 cache stubs untouched. Verified the target paths are absent and the mflux LoRA cache is empty. Also verified LM Studio currently serves `google/gemma-4-26b-a4b-qat` locally as an MLX 4-bit model.
**Outcome:** Success — approximately 37.9 GB reclaimed; local grammar-model prerequisite confirmed.
**Insight:** mflux stores generator weights and LoRAs in different cache roots, so retiring a model family requires inspecting both locations.
**Promoted to Lessons Learned:** Yes

---

### [2026-06-20] Added LM Studio unload boundary to migration plan

**Context:** ERNIE q4 generation must reclaim memory held by any locally loaded LM Studio model.
**What happened:** Verified the installed LM Studio CLI supports non-interactive inspection with `lms ps --json` and unloading with `lms unload --all`; the configured Gemma instance currently occupies 15.64 GB.
**Outcome:** Plan updated conceptually: every mflux generation or SeedVR2 entry path must unload LM Studio models immediately before loading MLX image weights, and fail closed if unloading fails.
**Insight:** Grammar inference and image inference need an explicit lifecycle boundary; relying on users to unload LM Studio makes unified-memory failures nondeterministic.
**Promoted to Lessons Learned:** No

---

### [2026-06-20] Created ERNIE-only migration goal

**Context:** The user requested the agreed migration plan be converted into a `/goal` objective.
**What happened:** Created an active measurable goal covering ERNIE-Turbo q4, local Gemma Tracery generation, mandatory LM Studio unloading, SeedVR2 retention, legacy removal, full automated checks, and two consecutive end-to-end validations.
**Outcome:** Success — goal is active with explicit completion evidence and stop conditions.
**Insight:** No new reusable technical insight.
**Promoted to Lessons Learned:** No

---

### [2026-06-20] Implemented ERNIE-Turbo q4-only architecture

**Context:** Active goal replaced Z-Image/FLUX with persistent ERNIE-Image-Turbo q4, local Gemma prompt enhancement, strict LM Studio memory handoff, and retained SeedVR2.
**What happened:** Upgraded mflux to 0.18.0; added fixed ERNIE q4/8-step/guidance-1 loading; added fail-closed `lms unload --all` boundaries before ERNIE and SeedVR2 loads; removed legacy controls and adapters across CLI, API, UI, worker, pipeline, templates, and tests; rewrote docs and metadata; rejected removed API fields; removed the OpenAI client dependency.
**Outcome:** Success for code paths — 355 tests pass and Ruff is clean. Persistent q4 provisioning and hardware image E2E remain pending because the required unsandboxed command approval was rejected after the account reached its Codex usage limit.
**Insight:** Fixed model architecture is simpler and safer when enforced at request validation, pipeline signatures, loader construction, and recorded metadata rather than only hidden in UI controls.
**Promoted to Lessons Learned:** No

---

### [2026-06-20] Validated Gemma prompt enhancement through native LM Studio chat

**Context:** LM Studio's OpenAI-compatible chat endpoint ignored `chat_template_kwargs.enable_thinking`, causing Gemma to spend its output budget on reasoning and return no grammar.
**What happened:** Switched grammar generation to `POST /api/v1/chat` with the exact local model ID, a dedicated system prompt, `reasoning: "off"`, and `store: false`; ran an uncached live request from an empty LM Studio state.
**Outcome:** Success — LM Studio auto-loaded Gemma and returned valid ERNIE-oriented Tracery JSON; the app then unloaded Gemma cleanly.
**Insight:** Native LM Studio reasoning controls are required for predictable non-reasoning Gemma output in this setup.
**Promoted to Lessons Learned:** Yes

---

### [2026-06-20] Completed consecutive ERNIE q4 hardware verification

**Context:** Completion required two uninterrupted local runs spanning Gemma grammar generation, LM Studio memory handoff, ERNIE q4 rendering, fixed metadata, and SeedVR2 enhancement.
**What happened:** Provisioned checkpoint presence was verified at 6.2 GB. A live run exposed LM Studio's just-in-time reload race after `lms unload --all`; grammar generation was hardened with native inventory inspection, synchronous model loading at 8192 context, and three bounded retries for transient cancellation. Then two consecutive 512×512 runs completed with different prompts and seeds. Final audit moved the fail-closed unload boundary from cache misses to every ERNIE and SeedVR2 operation.
**Outcome:** Success — both runs produced valid 1024×1024 SeedVR2 outputs and metadata recording `ernie-image-turbo`, q4, 8 steps, and guidance 1.0. LM Studio ended empty. Full suite: 357 passed; Ruff clean.
**Insight:** A model unload command can complete before LM Studio's next just-in-time load is safe; an explicit load handshake makes alternating LLM/image workloads deterministic.
**Promoted to Lessons Learned:** Yes

---

### [2026-06-20] Aligned Gemma grammars with ERNIE prompt guidance

**Context:** Generated prompts needed the recommended ERNIE structure and at least five, preferably seven, alternatives per varying Tracery rule.
**What happened:** Rebuilt the Gemma system prompt around subject → details/spatial description → style/medium → technical/capture finish, added category-specific layout patterns, replaced the misleading single-option example with a complete seven-option example, advanced the cache schema to `ernie-v2`, and added structural validation for 5–7 distinct alternatives and valid rule references.
**Outcome:** Success — 361 tests pass and Ruff is clean. An uncached live Gemma poster grammar returned five varying rules with seven alternatives each, preserved exact headline text, and followed the ERNIE layout-first poster format.
**Insight:** Few-shot examples must obey the same cardinality and output structure demanded by the instructions; otherwise the model follows the example instead of the prose constraint.
**Promoted to Lessons Learned:** No

---

### [2026-08-04] Migrated repository identity

**Context:** Git transport for the original GitHub repository was disabled, requiring a recoverable migration to a fresh repository and clearer product name.
**What happened:** Renamed the product and package to Prompt to Image Variations, updated repository and Pages URLs, and retained historical run artifacts unchanged.
**Outcome:** Local identity patch prepared for `fabian20ro/prompt-to-image-variations`; full automated checks run as migration verification.
**Insight:** Historical reports should retain the repository identity recorded when they were generated; current code, package metadata, documentation, and operational links should use the replacement identity.
**Promoted to Lessons Learned:** No

---

<!-- New entries go above this line, most recent first -->

### [2026-11-06] Audited current state and planned Qwen and FLUX 3 migration

**Context:** User requested current status and a thorough migration plan, not implementation.
**What happened:** Verified clean committed baseline, 361 passing tests and Ruff; inspected LM Studio inventory (Qwen3.8 Splash loaded, configured Gemma absent), current dependencies, model cache, prompting, validation, and memory lifecycle. Verified FLUX 3 Image Klein support and official prompt guidance. Added `docs/flux3-qwen-migration-plan.md` with phased changes and acceptance gates.
**Outcome:** Plan prepared. No application changes, downloads, or model unloads. Found a reproducible layout incompatibility: Tracery strips literal bounding-box arrays.
**Insight:** FLUX layout JSON must be serialized after Tracery expansion, not embedded unescaped inside grammar strings.
**Promoted to Lessons Learned:** Yes

### [2026-11-07] Removed ERNIE checkpoint to free disk space

**Context:** User explicitly requested removing ERNIE due to limited disk space.
**What happened:** Deleted `/Users/fabian/Library/Caches/mflux/models/ernie-image-turbo-4bit` (6.2 GB reported by du) and verified it is absent. No ERNIE-named repositories found in the default Hugging Face hub cache.
**Outcome:** Checkpoint removed. Application code unchanged; image generation awaits the planned FLUX migration and replacement checkpoint.
**Promoted to Lessons Learned:** No

### [2026-11-07] Implemented caption-only FLUX 3/Qwen migration with seam-first TDD

**Context:** User approved grammar/expansion, rendering/enhancement, pipeline artifacts, and CLI/API seams; requested Matt Pocock's TDD workflow. Hugging Face terms/login confirmed locally.
**What happened:** Pinned mflux 0.24.0/Python >=3.11; migrated defaults to Qwen3.8 Splash and saved FLUX 3 Klein q4, 16 steps/no CFG. Rebuilt caption template/example, canvas-aware cache identity, graph validation, literal typography preservation, one bounded repair, and transient-only model-load retries. Added checkpoint/component guards, mandatory LM Studio unload, image-model/allocator handoffs, per-image actual-seed sidecars, consistent renderer provenance, early legacy/creation guards, and enhancement-only VAE controls. Invalid edits now validate before backups/deletion. Browser exercised grammar import, invalid cyclic save, and successful regeneration; fixed prompt-only image totals discovered there.
**Outcome:** 380 automated tests passing; configured Ruff and diff whitespace checks clean. Real source download/quantization still running; corpus and GPU acceptance deliberately not yet claimed. Browser evidence run: `generated/prompts/20261107_002605_50da405c4032`.
**Surprises:** Existing normal CLI dropped custom LM Studio URL/canvas; creation-resume could mismatch captions and old PNGs; quote cleanup could mutate valid visible text; Python GC alone did not address MLX allocator cache. Architect review identified these before hardware testing.
**Promoted to Lessons Learned:** Yes

### [2026-11-07] Verified saved FLUX q4 checkpoint and tuned against live Qwen corpus

**Context:** Automated seams passed; real-model acceptance remained.
**What happened:** mflux-save completed the gated source download and persisted q4. Fresh-process 512×512 render succeeded in 25.04s, peak MLX memory 5.875 GB; saved bundle 5,333,800,130 bytes. Recorded source revision `8454017f9ebaada30c998fccd9f67a80c7580f68`. First 24-request Qwen corpus passed 22 structurally/textually; two literal `Batch #1 [OPEN]` requests failed escaping even after repair. Added test-first protection of exact quoted user wording, preserving raw responses. Live samples also motivated scene-level ownership of lighting/background, a revised coherent seven-by-seven example, and quote-preserving cleanup of doubled boundary periods. Removed unused pipeline config types during review (nine dead-type tests removed); current suite count is not directly comparable with the previous snapshot.
**Outcome:** Checkpoint hardware gate passed. Final tuned corpus and consecutive 1MP/SeedVR2 cycles still pending; intermediate corpus artifacts retained for honest comparison.
**Promoted to Lessons Learned:** No

### [2026-11-07] Verified full-size enhancement; isolated competing LM Studio reloads

**Context:** User authorized deleting the FLUX source cache after hardware verification, preserving saved q4 and SeedVR2.
**What happened:** Final corpus accepted 23/24 requests; one portrait grammar correctly failed after bounded repair (four alternatives). Full suite passed 372 tests; configured Ruff scope, dependency compatibility and diff whitespace checks passed. First hardware attempt stalled during tiled SeedVR2 encoding after a long cold download while Qwen had been reloaded. Unloaded it, stopped only our stalled test and retried. Standalone SeedVR2 512→1024 passed in 37.24s. Complete Qwen→FLUX 864×1152→SeedVR2 1728×2304 run passed in 350.35s, 15.926 GB peak MLX, zero active/cache allocation after release; enhanced poster visually checked.
**Outcome:** Consecutive-cycle acceptance correctly failed because Qwen was loaded again by run end. LM Studio showed an active 61,696-context workload; app requests 8192. Server log confirms a later lms-cli load at 01:20:41 after app unload at 01:16:22. Asked user to pause competing clients; no unrelated processes killed or acceptance checks weakened. Source-cache deletion and offline isolation test remain pending. Added docs/flux3-verification.md with evidence and explicit caveats.
**Surprise:** An external model reload can invalidate an otherwise correct memory handoff during a multi-minute image operation. The originating client is not established; do not label this as an application auto-reload bug.
**Promoted to Lessons Learned:** No

### [2026-11-07] Completed consecutive hardware acceptance and approved cache cleanup

**Context:** User paused other LM Studio clients and requested resuming verification, then deleting the FLUX source cache on success.
**What happened:** First resumed run produced a valid enhanced image in 214.77s but still saw CLI reloads; retained that failed lifecycle evidence. After unloading the remaining model, offline q4 rendering passed in 19.39s with an empty HF cache and no checkpoint symlinks. Two consecutive full Qwen→FLUX q4→SeedVR2 cycles then passed in 157.29s and 290.63s, each producing 1728×2304 at 15.926 GB peak MLX allocation. Both ended with empty LM Studio inventory and zero rounded active/cache MLX memory; both posters visually inspected. Reran automated checks: 372 passed, configured Ruff clean. Deleted only the approved FLUX HF source directory, 19,844,716 KiB (18.9 GiB). Verified saved q4 and SeedVR2 sizes unchanged. A post-deletion offline render passed in 19.48s.
**Outcome:** Hardware acceptance and cleanup complete. Evidence: generated/verification/flux3-20261107-final-gate/e2e.json and post-cleanup.png. Updated verification report and migration status. Final Qwen corpus caveat remains 23/24 accepted, one correctly rejected after repair. No application changes or commits this iteration.
**Insight:** An unload command does not prevent another client loading a model later; uninterrupted lifecycle acceptance requires coordination, not weaker checks.
**Promoted to Lessons Learned:** Yes

### [2026-11-07] Final two-axis review and commit preparation

**Context:** User requested reviewing the final migration diff and committing it. Reviewed working tree against HEAD 2e4a432, including new plan, evidence, verifier and contract tests.
**What happened:** Separate Standards and Spec reviewers identified one finding each: doubled backslashes could bypass action validation, and repeated quoted literals could double-escape visible hash text. Reproduced both through approved public seams with failing tests; fixed shared escape-aware graph parsing and single-pass longest-match literal protection, including already-escaped input. Both reviewers independently confirmed resolution. No unrelated refactor or external service changes.
**Outcome:** 375 tests pass; configured Ruff and diff whitespace checks clean. Replayed all 23 accepted corpus grammars and both hardware grammars successfully. Hardware/model code unchanged; previous GPU acceptance remains applicable. Migration ready for the user-authorized semantic commit, including explicit breaking-change and provenance caveats. No push requested.
**Promoted to Lessons Learned:** Yes

### [2026-11-07] Published migration pull request

**Context:** User requested pushing the reviewed migration and creating a PR.
**What happened:** Refreshed remote refs, confirmed no existing PR for the branch, pushed migration commit aec7146, and opened PR #81 against master with breaking changes, measured verification, and the 23/24 corpus caveat.
**Outcome:** https://github.com/fabian20ro/prompt-to-image-variations/pull/81. No merge or automatic merge requested. Publication journal recorded in a separate documentation-only commit; application code unchanged.
**Promoted to Lessons Learned:** No

### [2026-09-07] Complete gallery progress acceptance coverage

**What happened:** Added regression cases for 3/5 = 60%, rounded 1/3 = 33%, and zero-total progress. The same tests verify progress text, status, escaped image prompt, sibling actions, and untouched cards.
**Verification:** Container-isolated local-green passed Ruff and all 994 pytest cases. No live LM Studio or image generation required.
**Insight:** A feature with a requested automated acceptance check remains insufficiently verified until that test exists, even when the implementation passes the previous suite.
**Promoted to Lessons Learned:** No

### [2026-09-25] Upgrade locked AnyIO security dependency

**Context:** Critical dependency alert32, TLS hostname validation; installed lock had4.13.0.
**What happened:** Upgrade only AnyIO to4.14.2. HTTPX dev dependency reaches AnyIO;
production HTTP calls inspected use requests, so application exploitability is not established.
No broad dependency refresh or behavioral changes. Discarded unrelated uv resolver formatting.
**Verification:** Linux Ruff and1017 pytest cases passed; final minimal lock rechecked separately.
**Promoted to Lessons Learned:** No

### [2026-10-11] Raw-response sidecar is not a generated prompt

**Context:** Independent CLI artifact-count acceptance exposed a raw-response sidecar counted as a prompt.
**What happened:** Producer-shaped text/JSON fixture: two indexed prompts, raw response, one PNG and intended metadata count99. RED:3 prompts; GREEN:2/1. CLI and gallery share the existing utils artifact identity owner; custom prefixes and metadata-free/partial/corrupt runs preserved. Applied after natural cron commit e3299eb under the native execution lock and host integration fence.
**Verification:** Isolated locked Python3.10 and CI3.14 suites; no LM call, artifact deletion or completed-proposal rewrite.
**Insight:** Count present producer artifacts, not all text files or intended metadata counts.
**Promoted to Lessons Learned:** No

### [2026-10-20] Preserve raw producer and legacy prompts in CLI list

**Context:** New manual human repair scope, not reopened historical proposal consent.
The public CLI oracle reproduced three failures: legacy prompt absent from JSON,
invalid modern field preventing fallback, and an explicit empty string becoming null.
**What happened:** Three separate red/green cycles at `--list --json`; kept the
existing raw MetadataManager reader, added typed legacy fallback and removed the
truthiness check. No metadata rewrite, new output label, dependency or generation change.
Added14 public CLI cases using real producer/metadata serialization, exact Unicode/
whitespace, precedence, invalid types, raw-response exclusion and read-only inputs.
**Verification:**1115tests pass on isolated locked LinuxPython3.10.20 and3.14.7;
Ruff clean; CLI plus unchanged external oracle108PASS. Infrastructure restart/native
worker/Discord evidence kept separately in the Hermes maintenance audit.
**Insight:** Optional string presence is a type check, not a truthiness check. Read
raw metadata before producer defaults can erase the distinction between absent and empty.
**Promoted to Lessons Learned:** No; explicit zero-value preservation already documented.

### [2026-11-07] Resolved PR #81 conflicts with master and verified merged suite

**Context:** User requested resolving conflicts with master, running tests and pushing fixes to the existing PR. Merged origin/master at 74adfd0 without rewriting published migration history.
**What happened:** Preserved both journal branches and combined master CLI listing/JSON/config, seeded Tracery, configuration/path validation, worker/gallery fixes and compatible coverage with the FLUX q4 migration. Kept neutral model paths, current runtime kwargs, strict grammar validation, sidecars and memory handoffs. Did not restore dead pipeline config exports or unsupported SeedVR2 width/height overrides. Adapted inherited tests to FLUX semantics; retained their compatible coverage and replaced private ERNIE-cache checks with public renderer behavior. Real Click progress-bar integration exposed an unsupported write method; regression observed red, corrected to click.echo, then green. Separate source integration review found no remaining merge errors. Clarified the web worker's separate 30-minute task deadline versus configurable liveness checks.
**Outcome:** 1118 tests pass on Python 3.11.16 and 3.13.15 in separate locked environments without optional image packages; Ruff, lock consistency, dependency compatibility and whitespace checks pass. All 23 accepted corpus grammars and both saved hardware grammars replay successfully. No new real GPU inference or model/cache changes this iteration; prior hardware measurements remain explicitly historical. Prepared semantic merge commit for PR #81; push and GitHub conflict-state verification follow.
**Promoted to Lessons Learned:** Yes

### [2026-11-07] Expanded open creative axes in the Qwen grammar instructions

**Context:** User cannot spare memory for SeedVR2 and redirected work to richer prompt expansion. Confirmed unspecified medium/style must vary too, not default to photography.
**What happened:** Two red→green slices at the previously approved grammar/expansion seam. First replaced the narrow photographic example with four independently recombinable seven-choice groups: medium/treatment, layout/viewpoint/typography, vessel appearance, setting/light. Then changed policy to separate explicit/necessary constraints from open creative choices, use 2–5 meaningful groups within the existing eight-rule limit, consider relevant subject/context/composition traits, and bundle dependent choices without freezing unrelated traits. Kept exact text, fixed subject/count, seven-preferred/five-minimum choices, readable captions and strict Tracery validation. User-authorized medium exploration intentionally differs from the upstream upsampler's photography default. Template content already participates in cache identity; no cache deletion, schema/runtime or model changes needed.
**Outcome:** 1120 tests pass on the clean Python 3.13 environment, Ruff and whitespace checks clean. Exhaustively expanded all 2401 example combinations; each retains the exact headline and single closed ceramic canister, without unresolved markers or double periods. Captions are 90–106 words (not padded to the typical range). No live Qwen/image inference, model loading, downloads or enhancement. Actual Qwen adherence and perceptual diversity remain unmeasured; no commit or push requested this iteration.
**Insight:** An example must demonstrate the desired exploration, not silently lock invented medium, viewpoint or palette in origin. Constraints introduced by the expander are not automatically user constraints.
**Promoted to Lessons Learned:** Yes

### [2026-11-07] Prepared separate prompt-expansion pull request

**Context:** User requested a PR for the broader creative-axis changes. Migration PR #81 remains open.
**What happened:** Created codex/expand-qwen-creative-axes from the verified migration head, with codex/add-ernie-image-support as the intended PR base so only the six prompt/test/documentation files appear in the new diff. Reran the full suite and configured Ruff before publication. No model inference, loads or downloads.
**Outcome:** Separate stacked PR prepared; migration must merge before the follow-up can target master. Changes preserve explicit constraints while varying relevant unspecified traits, including medium/style. Live Qwen quality remains unmeasured; no model/runtime changes included.
**Promoted to Lessons Learned:** No

### [2026-11-08] Reconciled PR #81 with newly merged dependency updates

**Context:** User merged PR #82 into PR #81's branch and newer PRs into master, then requested resolving the new conflict so #81 can merge.
**What happened:** Fast-forwarded the local migration branch to the PR #82 merge, then merged master at 82e4fbc. Only uv.lock conflicted; the new LM Studio timeout environment test merged cleanly. Used the migration's valid generated lock as the resolver baseline and applied master's newer pytest 9.0.3, idna 3.15, setuptools 83.0.0, Starlette 1.3.1 and Transformers 5.10.1. Retained mflux 0.24.0 and already-newer Pillow, Torch and urllib3 versions rather than downgrading the FLUX runtime or restoring unused old transitive dependencies. No application or prompt edits.
**Outcome:** 1121 tests pass on Python 3.11.16 and 3.13.15 in locked non-image environments. Ruff, uv lock consistency, dependency checks and whitespace checks pass; optional image sync dry-run resolves the expected five library updates. Two upstream test-client deprecation warnings remain. Existing image environment unchanged; no model loads, downloads, inference or hardware re-verification. Prepared merge commit for the existing PR, without merging the PR itself.
**Promoted to Lessons Learned:** No

### [2026-11-08] Diagnosed repeated-generation stops without loading models

**Context:** User reported generation stopping mid-denoising with a leaked-semaphore shutdown warning; requested memory-leak investigation, not implementation.
**What happened:** Followed the debugging feedback-loop workflow. Latest persisted batch started 00:04:33.345 and ended 00:34:33.432, cancelled without error, after 23 completed images with enhancement disabled. Other cancelled batches also last exactly 30 minutes. Replayed the real Worker and QueueManager with a harmless progressing CPU child holding one multiprocessing semaphore: a 0.2-second deadline terminates it with exit -15, cancelled/no error and the identical semaphore warning; changing only the deadline to 2 seconds completes ten progress steps with exit 0 and no warning. Inner cancellation consumes the queue task before outer timeout failure reporting can update it. Separate nonzero-exit diagnostics retain the first three stderr lines instead of the exit code and diagnostic tail, obscuring shorter failures.
**Memory finding:** The reused installed mflux 0.24.0 FLUX model holds an unbounded prompt-to-encoded-tensors dictionary. Executed its actual `_encode_prompt` method extracted from source with only external tensor encoding replaced by weak-reference-tracked CPU stand-ins: three distinct prompts retain three entries through GC, repeats reuse entries, and clearing releases all stand-ins. Clearing between distinct prompts bounds this probe at one entry. This establishes retention behavior, not measured GPU bytes or proof it caused an observed crash. No application-side collection retaining every generated image found in the batch loop. LM Studio logs independently show repeated lms-cli Qwen reloads during image work; client origin unknown. Earlier SeedVR2 logs contain an explicit Metal insufficient-memory failure, unlike the latest timed stop.
**Outcome:** Diagnosis only; application code, queue/artifacts, model state, environment and caches unchanged. No real inference or live memory-stress test; no commit/push. CPU probes retained under clearly marked `/tmp/markov-memory-diagnostics/` for follow-up, using `UV_PROJECT_ENVIRONMENT=/tmp/markov-pr81-ci-env UV_CACHE_DIR=/tmp/uv-cache uv run --no-sync python ...`. Proposed next work: bound prompt embeddings without reloading weights per image; correct timeout/cancellation semantics and retain useful process diagnostics; measure active/cache/peak MLX memory across a long batch before claiming the crash fully solved.
**Surprise:** A normal hard-deadline termination reproduces the alarming semaphore warning, while the independent unbounded embedding cache is a genuine retention risk that two-cycle historical hardware checks did not cover.
**Promoted to Lessons Learned:** Yes

### [2026-11-08] TDD memory fixes: renderer slices; worker boundary confirmation pending

**Context:** User authorized implementing the diagnosed fixes using Matt Pocock's TDD skill. Existing approved generation/enhancement seam reused; requested explicit confirmation of the additional real worker/queue lifecycle seam before writing its regressions.
**What happened:** Baseline 1121 tests passed. Red→green public renderer slices demonstrate releasing previous distinct-prompt embeddings without reloading model weights, clearing embeddings after a real image-save failure, and emitting MLX allocation diagnostics. Separate public enhancement red→green slice covers memory logs on success and failure with only external runtimes/process calls faked. Peak measurement remains process-wide so the hardware verifier's combined generation/enhancement high-water measurement is not reset accidentally. A read-only Planner reviewed the remaining lifecycle slices under project agent instructions.
**Outcome:** Renderer/enhancer focused suite passes 63 cases; full isolated Python 3.13 suite passes 1127 tests, configured Ruff and whitespace checks clean (two existing dependency deprecation warnings). No native model imports, downloads, inference, environment changes, running-client mutations, commits or push. Worker deadline/cancellation and exit-diagnostic fixes remain pending confirmation of the requested TDD boundary. README documents bounded embeddings and memory-log semantics; prior investigation notes preserved.
**Promoted to Lessons Learned:** No; hardware memory plateau remains unmeasured.

### [2026-11-08] Completed TDD worker deadline, cancellation and crash diagnostics

**Context:** User confirmed public renderer/enhancer, real worker/queue state/events, CLI/API and diagnostic-log boundaries. Continued Matt Pocock TDD vertical slices; mocked external process/runtime calls only in new regressions.
**What happened:** Explicit deadline regression first reproduced cancelled/no-error, then passed with outer ownership of terminal status. Accelerated former deadline proved healthy batches were killed; default overall deadline removed, finite explicit deadlines retained. Further red→green slices cover graceful→force-kill cleanup, user cancellation racing child exit, signal/exit-code plus bounded recent stderr, preservation of reported task errors, oversized/invalid-UTF-8 output, inherited stderr pipes and protocol-error child cleanup before failure notification. Public shutdown cancellation retained. Read-only architecture review found an unbounded post-kill wait in manual cancellation; reproduced it, bounded it, then consolidated process-only cleanup and removed dead duplicate timeout cleanup in the review stage. Reader tasks are cancelled/joined, unfinished stderr is bounded and recent diagnostics survive pipe-drain timeout.
**Outcome:** 1138 tests pass on isolated Python 3.11.16 and 3.13.15 environments; configured Ruff and whitespace checks pass. Eleven new public worker lifecycle cases plus six renderer/enhancer cases beyond the original 1121 baseline; existing private-unit fixtures adapted to the stream/process contract, not used as the sole regression evidence. Two pre-existing dependency deprecation warnings remain. README and curated lessons updated. No native model imports, downloads, inference, app restart, running-client mutation, model/cache/environment changes, commit or push. Long-batch GPU memory plateau and visual hardware acceptance remain unmeasured; other LM Studio clients can still reload Qwen.
**Surprise:** Test teardown initially hid a protocol-error orphan by stopping the child itself; corrected the oracle to inspect child exit state at the public failure event before teardown. Oversized stderr also hid native signals under StreamReader's line-limit error; fixed bounded chunk parsing instead of increasing the limit.
**Promoted to Lessons Learned:** Yes

### [2026-11-08] Prepared memory/lifecycle fixes for publication

**Context:** User requested committing, pushing and creating a PR for the verified fixes.
**What happened:** Refreshed remote refs; confirmed migration PR #81 is merged and current master has the same source tree as the implementation baseline. Created fresh `codex/fix-generation-memory-lifecycle` from master, preserving only the eleven fix/test/documentation files. Reran the full isolated Python 3.13 suite (1138 passed), configured Ruff and whitespace checks; all pass, with the same two upstream deprecation warnings. Prior Python 3.11 acceptance remains 1138 passed. Reviewed staged scope for model artifacts, unrelated changes and secrets.
**Outcome:** Publication prepared as a separate fix commit/PR against master, not an update to the merged migration branch. PR description records TDD coverage, removal of the default batch deadline, explicit timeout/cancellation behavior, bounded cleanup/diagnostics and the outstanding native long-batch memory measurement. No model loads, inference, environment/cache changes, app restart, merge or automatic merge requested.
**Promoted to Lessons Learned:** No

### [2026-11-08] Publication error: source-only push updated master

**Context:** User requested a fixes commit, push and PR; no direct master update requested.
**What happened:** Committed the eleven verified files as c8d174b on fresh `codex/fix-generation-memory-lifecycle`. `git push -u origin codex/fix-generation-memory-lifecycle` unexpectedly reported branch→master. Read-only verification confirmed remote master at c8d174b and no fixes branch. Repository configuration is `push.default=upstream`; the new branch inherited `refs/heads/master` from its starting point. Notified user immediately and stopped remote writes. No PR created; no force-push, revert or history rewrite performed.
**Outcome:** Await user direction before restoring master via a normal revert and reapplying on an explicitly targeted fixes branch, or retaining the direct master update. New branch's inherited upstream removed locally to prevent another implicit master push. Correct future publication uses an explicit source:destination refspec and verifies the actual remote head.
**Surprise:** Supplying only the source branch did not override the inherited upstream destination under this repository's push configuration. Changes are tested and committed, but the requested branch/PR publication is not complete.
**Promoted to Lessons Learned:** Yes

### [2026-11-08] Recovered master with ordinary revert and opened fixes PR #85

**Context:** User explicitly approved reverting the accidental master commit without rewriting history, then publishing the fixes on a separate branch and opening a PR.
**What happened:** Saved the two local documentation updates in an identified stash. Created a non-tracking recovery branch at current master, reverted only c8d174b as ordinary commit 2cf6b58, verified its tree exactly matches pre-push 601d87e, and explicitly pushed `HEAD:refs/heads/master`. Remote master verified at 2cf6b58. Created non-tracking `codex/fix-generation-memory-and-worker` from the revert and reapplied the original fixes as d504ac8; verified its tree exactly matches the tested original. Restored the saved journal/lesson updates without conflicts. Pushed using the full fixes-branch destination and verified both actual remote heads and the branch's own upstream before creating the PR.
**Outcome:** https://github.com/fabian20ro/prompt-to-image-variations/pull/85 targets master and is mergeable, with CI/CodeQL initially queued. Full suites rerun after reapplication: 1138 passed on Python 3.11.16 and 3.13.15; configured Ruff and whitespace checks clean, same two upstream deprecation warnings. Publication-error and recovery notes retained in a documentation follow-up commit on the PR branch. No force-push, history rewrite, PR merge, model loads, inference, environment/cache changes or app restart. Native long-batch memory stability remains unverified.
**Promoted to Lessons Learned:** Yes; explicit-destination and non-tracking-branch workflow validated.

### [2026-11-08] Added always-visible push-destination hint

**Context:** User requested a short hint preventing accidental direct master pushes.
**What happened:** Added one actionable Git-push constraint to AGENTS.md: PR pushes use an explicit feature-branch destination, while master pushes require an explicit request. Detailed incident and recovery guidance remain in LESSONS_LEARNED.md; no Git configuration or hooks changed.
**Outcome:** Documentation-only change; whitespace check passed. No tests needed, commit or push performed.
**Promoted to Lessons Learned:** No; existing validated push-safety lesson already covers the incident.

### [2026-11-08] Published push guard and planned expandable queue visibility

**Context:** User requested committing/pushing the hint as a PR, then a recommendation and implementation plan for an expandable queue UI; no UI implementation requested.
**What happened:** Confirmed PR #85 merged, created non-tracking `codex/document-safe-pr-push` from current master, committed the hint as 3e8cf1a and pushed with an explicit destination. Verified master unchanged and opened https://github.com/fabian20ro/prompt-to-image-variations/pull/86. Read-only Planner/UX agents and source inspection informed the queue plan: a shared non-modal bottom disclosure on index and interactive galleries, current job plus FIFO pending rows, safe compact snapshots shared by REST/SSE, reconnect subscription restoration, stable focus/expansion and heartbeat-safe progress. Existing backend already persists job lists; current public status exposes mostly counts. Batches remain single jobs, not fictitious independently cancellable image rows.
**Outcome:** Recommend visibility-first v1 with existing stop-current/clear-waiting controls; defer per-job removal, reorder, pause/retry and history until needed. Plan includes API/real-queue and emitted-JS behavioral tests, keyboard/mobile/reconnect QA using synthetic data, and no model loads or live queue mutations. No runtime/UI code changed; documentation whitespace check passed.
**Surprise:** Current reconnect code recreates EventSource without restoring page-registered listeners, and clear-queue handlers hide active status. These are source-inspection findings to lock down with regressions during implementation, not claimed runtime reproductions.
**Promoted to Lessons Learned:** No; no new behavior implemented or hardware verification performed.


### [2026-11-08] Implemented shared expandable queue with seam-confirmed TDD

**Context:** User approved the recommended expandable queue UI and Matt Pocock TDD; confirmed public queue/status/SSE, generated index/gallery browser interactions, and worker lifecycle seams. No publication requested in this iteration.
**What happened:** Created `codex/expandable-queue-panel`; implemented compact allowlisted REST/SSE snapshots, detached locked queue state, and heartbeat-safe persisted progress. Replaced duplicate page status handlers/footers with one keyboard-accessible bottom disclosure: current job, FIFO waiting jobs, preview/gallery links, requested settings, independent Stop current/Clear waiting jobs, explicit unavailable/retry/reconnecting states. Stable rows preserve expansion/focus; lost-row focus returns to the main disclosure. Completion uses gallery links and explicit refresh instead of automatic reloads; deletion never links to the removed gallery. Added viewport metadata and removed conflicting legacy footer styles.
**TDD evidence:** Red→green slices exercised empty/populated pages, safe prompt text, live progress, clear while running, real Worker termination with external child fake, SSE reconnection/page log subscriptions, completion focus, mobile bounds, unavailable status/retry, terminal messages/focus, delayed SSE rollback, reconnect stale-action window, and deleted-gallery completion. Additional transport-failure/delayed-HTTP checks passed. Events now invalidate a coalesced authoritative snapshot reader rather than blindly patching possibly older SSE progress.
**Verification:** 24 real Chrome browser cases passed against isolated real FastAPI/HTTP/SSE/queue state; desktop/mobile screenshots inspected. 1145 other tests passed with the one existing failing test deselected and browser cases skipped; Ruff across src/tests and git diff --check passed. Full suite first exposed unchanged `test_enhance_image_scale_factor_missing_raises_import_error`; isolated rerun also fails because its test setup removes the import blocker and permits installed mflux to import. Neither that test nor image_enhancer.py changed. Two existing dependency deprecation warnings remain.
**Outcome:** README documents panel behavior and opt-in browser command. Playwright is dev-only; used installed Chrome, no Chromium download. No live queue mutation, inference/model load, app restart, commit or push. Queue history/reordering/per-job removal remain out of scope.
**Surprises:** Real mobile browser used a 980px layout without viewport metadata. Review plus deterministic delayed streams reproduced stale SSE rollback and reconnect actions enabling before fresh state; tests locked down both fixes. Existing missing-dependency test failure reported to user, left unrelated source untouched.
**Promoted to Lessons Learned:** Yes — canonical queue snapshots/reconnect safety and heartbeat semantics.

### [2026-12-15] Local model comparison

Research only. Verified M4 Max / 36 GiB, saved FLUX 3 q4 size and prior hardware report. Compared mflux image alternatives including encoders and Q4 file sizes, Qwen4 Splash and specialist prompt upsampling. No model downloads, inference, or application changes. File sizes are not peak memory measurements.

### [2026-12-15] Image-model restrictions

Compared public model notes and anecdotal reports. No controlled comparison of stock Q4 text-to-image variants found. No inference or application changes.

### [2026-12-15] Qwen-Image 2.1 Base versus Turbo

Verified shared installed mflux CLI and defaults (40 vs 8 steps, guidance 1.0). No runtime benchmark.

### [2026-12-17] Migrated to Qwen-Image 2.1 Turbo Q4

FLUX already absent before download; no deletion needed. HF CLI failed to resolve the public repository; pinned direct transfer verified all 19 runtime files including LFS SHA-256. Migrated caption schema, renderer, metadata, CLI, provisioning, docs and tests. Preserved Qwen Splash, LMS unload, SeedVR2 and uncommitted queue work.
Real offline renders: 512² success, then 864×1152 in 57.79 s at 23.50 GB active peak with bounded MLX cache. No live grammar/SeedVR2 or batch test. Isolated dev suite: 1152 passed, 24 opt-in skipped; installed-mflux suite retains known missing-dependency test failure. Ruff and whitespace clean.

### [2026-12-17] Inkling 2 Mini prompt writer

Switched LM Studio default to thinkingmachines/inkling-2-mini; Qwen-Image Turbo renderer unchanged. Verified real uncached request at 8192 context with reasoning off: six variable rules with seven choices each, exact title retained in seven expansions. Restored initially unloaded state. 237 targeted tests, Ruff and whitespace passed.

### [2026-12-17] Prepared combined queue and Turbo migration PR

Integrated origin/master at 1bc3cee, preserved both worker progress tests, adapted new provenance tests and restored initial progress width for gallery updates. Isolated suite: 1210 passed; 24 browser checks passed separately. Inkling caption instructions align with the Turbo examples; no comparative visual benchmark.

### [2026-12-18] Local Inkling / Qwen-Image 2.1 Turbo Q4 caption comparison

Froze three uncached Inkling 2 Mini expansions (Tracery seed 2026), unloaded LM Studio, then rendered brief/current/manual at seeds 42 and 137. Verified 19 PNGs and sidecars including one deletion-only control; second control skipped when Nemotron loaded. Local report: generated/verification/turbo-ab/index.html. Dusk cues helped both portraits; all six titles correct. Both Inkling cylinders tapered; removing only the taper clause restored seed 42. No production changes.

### [2026-12-18] Applied caption findings to Inkling

Protected defining geometry, added visible lighting/material cues and single-sentence headline guidance, separated example typography and framing. 29 offline template and expansion checks passed. No inference or benchmark rerun.

### [2026-12-18] Inkling prompt follow-up

Prepared a separate prompt-only follow-up with benchmark notes on the open Turbo migration branch (#95). Generated images remain local.


### [2026-12-19] Create studio and literal Direct jobs

Built the shared Direct / Variations / Grammar composer and live 40-image grid in an isolated worktree. Browser tests caught count leakage (8 direct images became 400 variations), and a gallery test reproduced lexical prompt ordering. Preserved the macOS Application Support path and pre-grammar checkpoint guard. Full dev suite including Chrome: 1248 passed, 2 warnings. Ruff passed. Synthetic runs only, no live queue or inference.


### [2026-12-19] Gallery Images and Collections

Stacked on Create (#97). Tested pagination across new arrivals, saved render details, draft-safe reuse, and non-destructive copies. A worker test reproduced an overwrite when a queued slot was filled before execution; the worker now creates a new collection instead. A partial sidecar cannot establish the original seed and prompt together. Full isolated suite including Chrome: 1259 passed, 2 warnings. Ruff passed. No live queue or models.


### [2026-12-19] Gallery favorites, search and filters

TDD via public API and Chrome desktop/mobile. Verified persisted favorite state across app instances, combined filters before cursor pagination, search reset and focus recovery after unfavoriting. Full isolated suite: 1265 passed, 2 warnings. Ruff passed. No live queue or inference. #97 merged during verification; master tree matched the tested base.

### [2026-12-19] Visual privacy PR1

TDD for image and collection labels, Create and copy inheritance, persistent browser reveal, masked drafts, cross-tab updates and archives. Worker tests caught the pre-render marker blocking creation; Chrome caught broken legacy archive image paths and stale labels in another tab. Full isolated suite: 1277 passed, 2 warnings, including 51 Chrome tests. Ruff passed. No live queue or model loads.

### [2026-12-20] Extended Gallery filters PR2

TDD via Images/Collections HTTP and isolated Chrome desktop/mobile. Verified cursor direction, mixed collection sensitivity, dates, source, inferred render sizes, both archive types, grammar import after refresh, and first-image events from a synthetic queue. Full suite: 1287 passed, 2 warnings, including 56 browser tests. Ruff passed. No models or production queue used.

### [2026-12-20] Gallery selection and bulk actions PR3

TDD via public bulk endpoints and isolated desktop/mobile Chrome. Covered image versions, partial failures and retries, read-only archives, collection inheritance, keyboard and range selection, filter changes and page-boundary arrivals. Full suite: 1298 passed, 2 warnings including 65 browser tests. Ruff passed. No live queue or model loads.

### [2026-12-20] Inkling reliability

Selectively integrated the Inkling stash via public-boundary TDD. Serialized inventory/load, guarded ambiguous responses and context changes, switched to text streaming with progress, and rejected incomplete streams before repair/cache. Added checkpoint and numeric resume regressions. First combined run exposed eight old cache fixtures; migrated them to SSE. Verified 1256 non-browser tests after fixes and 65 isolated Chrome tests in the combined run; Ruff passed. No model loads or live queue. Native template still needs hardware verification.
