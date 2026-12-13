# Unified Recognition Rendering & Training Pipeline (`src/recognition/`)

**Required VLM token-saving policy (2026-11-26):** follow docs/data/vlm_token_efficiency.md. Use content/prompt/model/geometry/split-validated caches; deduplicate before paid calls (near-duplicates are review-only); transcribe numbered crop canvases once, then deduplicate accepted TRAIN text for image-free term extraction/splitting/translation; repair only unresolved crops; screen source pages coarsely and zoom only ambiguous cases. Keep exact source/crop provenance and frozen splits. Use the shared implementation, not ID-only cache reuse or whole-canvas reruns for a few missing slots.


## Required collection-to-evaluation contract

For restaurant batches follow [the required workflow](../data/automated_menu_collection_training_pipeline.md#required-scraping-to-evaluation-workflow-2026-11-26): at least7 distinct decoded images/restaurant; source-page VLM menu filtering; PP-OCRv6_small_det mobile poly960 crops; numbered VLM canvases for visual labels once, followed by text-only enrichment of deduplicated accepted TRAIN text for term extraction/splitting/translation; explicit CTC additions against the actual source for Stage A (skip if none); required versioned Char-LM/lexicon dictionary candidates; bounded A100 allocation then L4 retry; and mandatory human-selected Retty evaluation. Candidate generation is required, production activation remains separate. This contract does not imply every legacy CLI already implements it.

## 1. Purpose & Design Boundary

**Required evaluation cohorts:** follow [default evaluation cohorts](evaluation_default_cohorts.md) for every future checkpoint evaluation: heldout-font synthetic resizing in short1–2 / medium3–7 / long8+ character groups, plus genAI menus101–130. These supplement existing real-menu/retention checks; they do not alter promotion thresholds.
This pipeline consolidates synthetic rendering, manifest preflight, mixed CTC + verified blank-negative + canonical teacher-KL losses, frozen-aware EMA, row-only Stage A / full-weight Stage B policies, and exact full-state resume into **one authoritative shared implementation** under `src/recognition/`.

- **Core modules (reused by every experiment/provider):**
  - `src/recognition/manifest_schema.py` — Versioned manifest schema (`recognition_manifest_v1`), legacy adapters, content hashing (`compute_manifest_content_hash`), and central CTC/geometry/vocab/negative preflight (`validate_manifest_preflight`).
  - `src/recognition/render/unified_renderer.py` — Configurable deterministic serial/parallel renderer (`RendererConfig`, `render_specs`) reusing `menu_background_v58` / `renderer_v65` / `renderer_v66`, enforcing CTC width capacity centrally (`min_valid_width_for_ctc`), recording `width_adjustment`, and validating content-keyed cached PNGs.
  - `src/recognition/losses.py` — Single canonical FP32 positive CTC + valid-frame mean blank NLL (`compute_mixed_ctc_and_blank_nll`) and temperature-time alias-pooled masked full-softmax teacher KL (`compute_masked_canonical_teacher_kl`, supporting both pre-expansion and same-vocab teachers).
  - `src/recognition/ema.py` — Single `FrozenAwareEMA` and `export_canonical_model_state` averaging ONLY trainable floating-point parameters, copying all buffers (including all 147 BN buffers) and frozen tensors verbatim, and asserting RAW + EMA invariants before every checkpoint save.
  - `src/recognition/strategies.py` — Extended `TrainConfig`, `two_stage_a4_new_rows` / `two_stage_b2_full` presets, and `audit_epoch_coverage`.
  - `src/recognition/trainer_v2.py` — Single authoritative `run_training()` update loop supporting `row_policy="all" | "new_rows_only" | "selected_rows"` via `ExtendedCTCHead` / `SelectedCTCRows`, strict preflight, mixed losses, `FrozenAwareEMA`, and full-state resume.
  - `src/recognition/pipeline.py` (and thin wrapper `scripts/recognition/unified_pipeline.py`) — Reusable module CLI (`python -m src.recognition.pipeline {render,preflight,smoke,train,pipeline}`) with declarative manifest assembly (`assemble_jobs`), runner-aligned `checkpoints/stage_*/{checksums.json,train_audit.json}`, root flat `artifact_checksums.json`, and outer `DONE.json` written last (packaging reuses `src/recognition/colab_runner.make_bundle_tar` + `validate_bundle_imports`).
  - `src/recognition/preprocessing.py`, `src/recognition/long_line_inference.py`, `src/recognition/menu_inference.py`, `src/recognition/evaluation_cohorts.py`, `src/recognition/standing_evaluation.py`, `src/recognition/lineage_evaluation.py`, `src/recognition/recognition_assets.py` — Shared preprocessing, overlap-window ownership, batched inference, standing/lineage evaluation cohorts, and checksum-verified CharLM asset provisioning. Supported tools and new reporting scripts must import these modules under `src/recognition/` and never import executable code from `outputs/`.
  - `configs/recognition/retty300_a4_b2_recipe.json` — Minimal provider-neutral Retty300-style A4/B2 recipe template with declarative `render_jobs` + `assemble_jobs` + `stages`.
- **Provider code responsibility:** Scraping, VLM screening/labeling and crop/window preparation remain provider-specific. They emit schema-v1 manifests/specs; shared `assemble_jobs` combines streams and applies declared quotas. Provider code must not duplicate renderers, losses, EMA or training loops.

## PP crop/prompt revision boundary (2026-11-27)

The [upstream PP builder](../data/ppocrv6_crop_canvas_pipeline.md) now applies OBB orientation, border/thin filters, clipped OBB rectification and probability-map cross-axis splitting enabled by the builder. Rule12 changes the hashed visual prompt. These change pixels/eligibility/dataset identities, not the authoritative training loop or runtime deployment.

Version regenerated crop/label manifests, preserve group splits and recompute full TRAIN character inventory before deciding Stage A. Receipts bind exact vocabulary/ledger/checkpoint identities and cannot transfer to incompatible regenerated ledgers. Compare common source-page coverage/rejections and pin normalization/teacher settings.

## 2. Manifest Schema (`recognition_manifest_v1`)
Each JSONL row contains:
- `schema_version`, `record_id` (arbitrary string), `original_text`, `canonical_text`
- `image_rel`, `image_sha256`, `native_width`, `native_height`, `physical_width`, `physical_height` (`64`), `valid_width` (`<= physical_width`), `bucket` (`128/256/384/512`)
- `orientation_flag` (`0` horizontal, `1` native vertical rotated 90° CCW)
- `split`, `source`, `parent_id`, `provider`, `stream`
- `kl_mask` (`false` on verified negatives), `is_negative`, `negative_verified`, `negative_verification_source`
- `render_seed`, `font_name`, `recipe_version`, `width_adjustment`

## 3. CLI Usage
```powershell
# 1. Render specs with central CTC-width enforcement and audit
.venv-recognition\Scripts\python.exe scripts/recognition/unified_pipeline.py render `
  --specs-manifest manifests/stage_a_specs.jsonl `
  --fonts-dir payload/fonts/train `
  --out-images-dir images/sa_synth `
  --rel-prefix sa_synth `
  --vocab-path payload/target_vocab_expanded.json `
  --out-manifest manifests/stage_a_rendered.jsonl `
  --out-audit manifests/stage_a_render_audit.json

# 2. Run strict preflight (measured PNG dimensions + CTC capacity + vocab/negative invariants)
.venv-recognition\Scripts\python.exe scripts/recognition/unified_pipeline.py preflight `
  --manifest manifests/stage_a_rendered.jsonl `
  --vocab-path payload/target_vocab_expanded.json `
  --images-root images

# 3. Run full Stage A -> Stage B pipeline from JSON recipe
#    (For single-stage 2-step smoke, use the `smoke` subcommand; for two-stage A->B smoke,
#     pass a tiny-budget recipe with `epochs: 1` and `audit_scope: "smoke_override"`.)
.venv-recognition\Scripts\python.exe -m src.recognition.pipeline pipeline `
  --config configs/recognition/retty300_a4_b2_recipe.json `
  --base-dir outputs/recognition/training_runs/<exp> `
  --job-id <job_id>

# 4. Config-driven Colab A100 bundle preflight (100% local, no Colab) / remote launch
#    Example job config: configs/recognition/colab_a4_b2_job.example.json
#    (uses `-m src.recognition.pipeline`, checkpoints/stage_a + checkpoints/stage_b,
#     bundles payload/manifests/real+neg images only; synthetic rendered remotely)
.venv-recognition\Scripts\python.exe -m src.recognition.colab_runner `
  --config configs/recognition/colab_a4_b2_job.example.json `
  --bundle-preflight-only
```
> **Pre-launch gate:** Template assets/manifests/vocab must be prepared and an exact unpacked-bundle `render -> A -> B` smoke must pass before any separately authorized Colab launch. Refactor completion does **not** authorize new long GPU training.

Future experiments change JSON recipes and manifest/spec inputs. Fix shared implementation failures centrally and add a regression test; do not bypass preflight, integrity checks or teacher-vocabulary validation to finish a job. Increment `recipe_version` whenever image-rendering semantics change so old cached images cannot be reused under the previous recipe identity. Put new/protected-character floors and stream quotas in each run's configuration. Required exact menu-term checks remain part of input preparation: a character-count floor does not prove that a complete term appeared as a standalone label.

## 4. Compatibility & Known Boundaries
- **Legacy compatibility:** Existing `TrainConfig` calls (`v72_arm_a`, `v72_arm_b`, `v73`) and legacy V60–V75 manifests remain supported via `adapt_legacy_record`.
- **Historical workers preserved & data-vs-code archive boundary (2026-12-03):** Archived per-experiment scripts under `outputs/recognition/training_runs/*/code/` remain untouched for auditability and are **not** imported by any supported tool. Removing executable imports does **not** make `outputs/` disposable: active evaluation cohort defaults still reference historical manifests, images, and the new-character ledger there, and the desktop runtime references frozen model assets there. Preserve these data assets and historical reproduction paths until a separate inventory and restore check supports relocation.
- **Restricted checkpoint loading (2026-12-03):** `src/recognition/checkpointing.py` uses restricted deserialization for both inference and resume (with a small NumPy allowlist for legacy RNG snapshots; new snapshots store RNG keys as numbers). Continue supplying explicit checkpoint and vocabulary SHA-256 pins.
- **Checksum-based CharLM provisioning (2026-12-03):** Active evaluators and the menu inspector load the pinned CharLM v3 from `data/resources/recognition/char_lm_4g_v3_2326.json.gz`. On a new checkout, install it with `.venv-recognition\Scripts\python.exe -m src.recognition.recognition_assets PATH_TO_SUPPLIED_CHARLM_GZ` (verifies SHA-256 before atomic replacement). Historical CharLM builders still write candidate artifacts to their experiment directories.
- **Canonical output & deployment layout:** Save checkpoint-producing runs and their own evaluation under `outputs/recognition/training_runs/<run>/`, standalone one-off studies under `outputs/recognition/evaluation/ad_hoc/<study>/` (e.g., `eval_ood_100_l4v13_20261202`), reviews and recrop data under `outputs/recognition/inspection/` and `outputs/recognition/curation/`, and export/app artifacts under `outputs/deployment/` (`src.deployment` / `configs/deployment/` / `scripts/deployment/` / `docs/deployment/`). See [workspace_paths.json](../../workspace_paths.json) for historical path mappings.
- **Known boundaries:**
  - Over-512px source line splitting (`> 128` CTC frames) must be performed during dataset/window preparation; `unified_renderer` rejects texts exceeding `max_width // width_stride` rather than inflating `T` or keeping full labels on partial windows.
  - `src/recognition/colab_runner.py` handles remote Colab orchestration separately (owned/reviewed by Sol6).
  - Real-crop online photometric jitter (`crop_jitter.py`) is not yet wired into `RenderedLineDataset` transforms; real crops are trained as-prepared H64 RGB tensors unless augmented upstream.

## 5. Standing Default: Mandatory New-CTC-Character Curriculum Gate (`src/recognition/new_char_gate.py`)
Enforced in `src/recognition/trainer_v2.py` and `src/recognition/pipeline.py` (even if omitted from future prompts):
- **TRAIN-only complete VLM CTC label inventory:** `build_new_character_ledger()` detects characters absent from the source checkpoint's matching CTC vocabulary strictly from complete TRAIN-only VLM CTC labels (`label_source="complete_vlm_ctc_labels_train_only"`), refusing LLM term lists, trie membership, or held-out val/test records. Unsupported/nonprintable glyphs are explicitly quarantined, never silently dropped.
- **No direct all-weight head expansion:** `trainer_v2.py` refuses `row_policy="all"` when `src_num_classes < target_num_classes` unless explicitly overridden, preventing Stage A bypass.
- **Stage A (4 full epochs, row-only) & receipt:** Pending real crops (`new_character_pending`) are refused from Stage A manifests. Stage A publishes a checksummed `stage_a_receipt.json` bound to `ledger_sha256`, `final_ckpt_sha256` (`raw`), `target_vocab_sha256`, frozen old-weight/147-BN proof, nonzero updates on all new rows, and per-epoch synthetic coverage.
- **Stage B (2 full epochs, all student weights + BN affine, ONLY 147 BN buffers frozen) & receipt:** Stage B verifies `stage_a_receipt.json` (chained via `"stage_a_receipt_path": "@prev_stage_receipt"` in `pipeline.py`) before any updates, enforces mandatory positive synthetic coverage for all newly added characters, and publishes `stage_b_receipt.json`. If zero TRAIN-only new characters exist (`status="no_new_characters"`), `skip_if_no_new_chars: true` explicitly skips Stage A and records `stage_a_skipped_reason="verified_no_new_characters"`.

## 6. Standing Default Finetuning Recipe (2026-12-13)
Canonical JSON template: `configs/recognition/default_dbnet_finetune_5ep_recipe.json` (built by `scripts/recognition/build_default_finetune_dbnet_dataset.py`). Unless the user explicitly overrides it, use this recipe for all future recognition finetuning runs over DBNet crops:
- **Duration:** `5` full epochs (`batch_size=32`, `bf16=true`, `ema_decay=0.999`, `freeze_bn_buffers=true`, `freeze_bn_affine=false`).
- **Moderate Learning Rate:** `encoder=2e-5`, `projection=3e-5`, `condition=3e-5`, `recurrent=3e-5`, `classifier=3e-5` (cosine schedule with 300-step warmup, `weight_decay=1e-4`).
- **Data Mix (Positives + Standing 5% Blanks):**
  - **Positives (`95%` of total):** **`50%` Real DBNet crops / `50%` Synthetic crops**.
  - **Real DBNet Bucket Weights:** `Gold HW ×5`, `Rank 5 Standard ×4`, `Rank 5 Handwritten ×3`, `Rank 4 Standard ×3`, `Other Rank 3–4 ×1`, **`Unranked / Rank < 3 ×0` (excluded)**.
  - **Verified Blank Negatives:** standing **`5%`** of total epoch presentations (`proc_blanks` + `real_blanks` + `dbnet_noise_blanks`).
