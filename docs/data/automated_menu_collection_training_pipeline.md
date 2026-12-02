# Automated real-menu collection, labeling and two-stage recognition training

**Required VLM token-saving policy (2026-11-26):** follow docs/data/vlm_token_efficiency.md. Use content/prompt/model/geometry/split-validated caches; deduplicate before paid calls (near-duplicates are review-only); transcribe numbered crop canvases once, then deduplicate accepted TRAIN text for image-free term extraction/splitting/translation; repair only unresolved crops; screen source pages coarsely and zoom only ambiguous cases. Keep exact source/crop provenance and frozen splits. Use the shared implementation, not ID-only cache reuse or whole-canvas reruns for a few missing slots.


**2026-11-24 crop-detector revision:** future experiment crop extraction uses [PP-OCRv6_small_det poly960](ppocrv6_crop_canvas_pipeline.md), after source-page VLM screening and rotation normalization. Preserve the existing YOLO collection-quality prefilter and the [YOLO crop guide](yolo_crop_canvas_pipeline.md) for explicit fallback/reproduction. Existing YOLO-specific commands below have not been migrated by this documentation update; new PP runs must wire the shared PP adapter explicitly and record their backend. Do not silently run YOLO and label its outputs PP. Existing datasets, desktop and iPhone remain unchanged.

Version 3 — **2026-11-26**. This is the execution specification for future automation and AGY handoffs. It consolidates the agreed workflow; it does **not** claim that a single command already implements every stage. Keep the [crop/VLM guide](yolo_crop_canvas_pipeline.md), [AGY/Colab operating guide](../agy_colab_training_workflow.md) and each run's immutable configuration alongside this document.

**Standing user preference: retain 5% verified blank negatives in future recognition training, even when not repeated in the request.** This applies to both stages below. Only an explicit user override or a predeclared matched-control ablation changes that share. Implement it in the actual sampled manifest/configuration, not merely this prose. Negative samples never replace the required per-character coverage.

## Required scraping-to-evaluation workflow (2026-11-26)

1. **Scrape at least 7 distinct, successfully decoded original images per restaurant before VLM filtering.** Save original URLs, hashes and per-restaurant counts. Failed requests and duplicate images do not count. Record restaurants with fewer than 7 accessible images as incomplete against this requirement; do not bypass access restrictions or claim seven approved menus.
2. **Use a VLM to filter full source images for menus**, assess page rotation/distortion, apply human Keep/Exclude ledgers, freeze restaurant/near-duplicate group splits, and losslessly normalize approved page rotation.
3. **Crop corrected pixels with PPOCRv6-mobile: PP-OCRv6_small_det, profile ppocrv6_small_poly960_v1.** Pin actual detector/config/model hashes and polygon geometry. Legacy YOLO build/re-detection commands are not this backend; no silent fallback.
4. **Pack numbered crop canvases for one VLM visual transcription; then deduplicate accepted TRAIN text and run image-free term extraction, semantic splitting and translation.** Preserve crop-ID/slot bijection, raw responses, full raw/canonical CTC labels, exact term spans, split components, requested translation language, translations and uncertainty. Semantic term splitting never replaces a full crop label or supplies labels for geometrically cropped windows.
5. **List the new CTC dictionary and added characters relative to the actual parent checkpoint**, with IDs, codepoints, frequencies and TRAIN-crop provenance. Use this list for Stage A new-dictionary adaptation (four epochs, new classifier rows only), then Stage B. If no characters are missing from the actual parent vocabulary, record no_new_characters and skip Stage A. Reused images do not establish checkpoint vocabulary compatibility.
6. **Build required versioned Char-LM dictionary/count assets and lexicon/translation dictionary candidates from accepted TRAIN VLM results.** Save provenance, deduplication, compatibility audits and hashes. Building candidates is required; production LM/trie/DB activation remains separate.
7. **Start authorized training on Colab: prefer A100; if A100 is unavailable, retry on L4.** Use bounded A100 allocation retries, persist fallback reason/requested and actual GPU, check ownership/concurrency, and verify actual CUDA/precision/memory plus the first optimizer update. An ambiguous disconnect must not create a competing trainer.
8. **Evaluation must include human-selected Retty crops** (interpreting the user's “Betty selected crops” as Retty). Pin outputs/recognition/review/retty_all_menus_selection/selection_manifest.json revision/hash and crop/label/split manifests. Separate selected TRAIN exposure, validation selection and test reporting; do not substitute arbitrary unselected crops. Missing selected Retty results mean incomplete evaluation. Retain heldout-font resizing, GenAI101–130 and existing magazine/real-menu/blank-retention cohorts.

This is the required contract for future runs, not a claim that all legacy commands implement it or that existing collections have been changed. Preserve full visual labels independently of semantic dictionary outputs and keep heldout data out of all training/dictionary inputs.

## 1. Goal, boundaries and current parent

Collect real Japanese restaurant menu photos, reject unusable/non-menu content, obtain provisional visual transcriptions, expand character coverage safely, and adapt the recognizer without losing old-menu, number or short-text accuracy.

Current preferred starting bundle: **L2_menu1901_digit_recovery**, `checkpoints/l2_menu1901_digit_recovery/epoch_03_raw.pt`, **state `raw`**, SHA-256 `7fcf4b34bb50e552b48b86dd5dad29265378f318c8e5a525a8b6261edda878bb`; matching `vocab.json` SHA-256 `8ef5a6004cef9c187c88f2ef8a9461e35be5632b1d97b87d2c433f99558df0bc`. It has 1901 characters plus blank0 and is a research candidate, not promoted. Resolve the [L2_v01–L2_v09 lineage record](../stage3_recognition/l2_v01_v09_dataset_training_summary.md) and active `src/recognition/current_model.json` at dispatch and pin actual hashes; do not assume this parent forever.

The promoted registry, inspector override and research parent are different roles. No automatic registry/inspector/mobile activation, source-checkpoint overwrite, deletion, or Git publication is part of this workflow. A collection-only request executes collection/review only; a full training request executes the stages below. Successful scraping or a VLM `OK` response is not human verification or permission to redistribute photos.

```mermaid
flowchart TD
    A[Retrieve at least 7 distinct images per restaurant] --> B[Collection quality gate - provisional]
    B --> C[Source-page VLM relevance, distortion & CW rotation screening]
    C --> C2[Lossless orientation normalization + PP-OCRv6 polygon detection]
    C2 --> D[Crop canvas VLM transcription and strict parse]
    D --> E[Training-only CTC character inventory]
    D --> F[TRAIN VLM terms, semantic splits and translations]
    E --> G[Append-only vocabulary and classifier expansion]
    F --> H[Versioned term ledger and synthetic phrase pool]
    G --> I[Stage A: 4 full epochs, new classifier rows only]
    H --> I
    I --> J[Stage B: 2 full epochs, all parameters, BN statistics frozen]
    J --> K[Evaluation including human-selected Retty crops]
    H --> L[Required compatible Char-LM and lexicon candidates]
```

## 2. Run contract and durable state

Before downloading or labeling, create `outputs/recognition/<collection-or-experiment>/<run_id>/WORK_PLAN.md` and a machine-readable `run_config.json`. Record the batch ID, stage authorization, target count, parent bundle/state/hash, detector/hash/config, thresholds, split seed, appearance/font pool, coverage floors, LRs, teacher/masks, epoch counts, evaluation guards and notification identity. A change produces a new config revision/hash; do not silently mutate a running experiment.

Each stage has an atomic status with `run_id`, `config_hash`, `stage`, `started_at`, `updated_at`, `processed/accepted/rejected`, `output_inventory`, `last_error` and `done`. `done` requires output audits and hashes, not just process exit0. Use a single-owner lock; job-owned PID/DONE records must match this run. Persist input hashes, stage cursors and failure reasons. Resume matching stages; reject mismatched configuration, stale manifests or foreign ownership. Never start a second worker to repair a run still alive.

Default artifacts:

| Layer | Destination and records |
|---|---|
| Immutable source collection | `data/raw/tabelog_menu_quality_<N>_<date>/`: originals, per-photo provenance, manifest, detection/crop manifest, rejected-candidate metadata, crawler state |
| Derived labeling batch | `data/processed/recognition/<batch>/`: locked splits, source/crop quality decisions, native crops, canvas manifest/prompts/responses, labels, eligibility and character inventories |
| Candidate assets | New CTC dictionary/additions, classifier metadata, VLM term/split/translation ledger, required versioned Char-LM and lexicon candidates; never overwrite published assets |
| Training/evaluation | Experiment `manifests/`, `logs/`, Stage A/B downloads/checksums, paired predictions, gate report, review HTML and `HANDOVER.md` |

Keep scraped/generated images, annotations, personal review data and credentials out of Git. Explicitly published model bundles are an independent action, with binary weights in Git LFS.

## 3. Retrieval: first-round menu-photo candidates

Use `scripts/data/tabelog_scraper.py` / `src/data/tabelog_collection.py`, with optional `src/data/tabelog_quality.py` filtering. Prefer public restaurant menu galleries and explicitly supplied original/full-size anchors, lazy image attributes or `srcset`; do not invent CDN paths. Use a >=2s HTTP interval, timeouts, a per-restaurant budget of at least7 successful distinct decoded images (default cap8; increase it when failures/duplicates prevent reaching7), bounded pages/venues and deterministic listing traversal. Alternative regions/categories can improve diversity. Seed-list order is not a representative sample of Japanese restaurants; report actual geographic/category coverage.

Respect current robots/access restrictions, stop on challenge/401/403/429, preserve progress and report partial counts. No identity/proxy rotation or challenge bypass. Retry transient network errors with bounded backoff. Record original image URL, restaurant/gallery URL, source ID, retrieval time, byte hash, dimensions/format and licensing status. Decode/validate image bounds; EXIF-transpose for analysis while preserving original bytes and coordinate transforms. Do not enlarge a thumbnail and call it a higher-resolution source.

Count **distinct accepted restaurants**, not downloads/crops. **Retty multi-photo retrieval policy (updated 2026-11-26):** `scripts/data/retty_scraper.py` / `src/data/retty_collection.py` now defaults to `--min-photos-per-restaurant 7` (with `--max-candidates 16` and optional `--max-photos-per-restaurant`), collecting **at least 7 qualifying distinct MENU photos per accepted restaurant** from Retty `kind=4` galleries. Restaurants with fewer than 7 qualifying menu photos (either fewer than 7 `MENU` candidates in the gallery or fewer than 7 passing YOLO quality & deduplication) are skipped cleanly and recorded as `fewer_than_min_menu_photos` without leaking partial photos into `accepted_items`. Exact photo SHA-256 is deduplicated both within a restaurant and across restaurants/prior batches. Historical single-photo Tabelog/earlier Retty batches remain unchanged as provenance; Tabelog defaults remain unchanged unless explicitly configured. Exclude prior restaurant IDs and exact image hashes across all previous collections and manual sets. Also compute near-duplicate signatures for split grouping; image resizing/compression can defeat exact SHA deduplication. Preserve duplicate/skip reasons and original prior collections. A target of 100 here means 100 distinct first-round quality-accepted restaurants (`>= 700` accepted menu photos under the 7-photo Retty policy), **not** 100 VLM-approved menus or 100 labeled training menus.

For every provider, the required collection contract is at least7 distinct decoded original images per restaurant before VLM filtering. Configure Tabelog explicitly if its implementation default is still one photo. Preserve the stronger implemented Retty multi-photo acceptance rule above; gallery MENU classification is provisional and does not replace VLM menu filtering. Audit downloaded/distinct/VLM-MENU counts separately and record shortfalls.

### YOLO/native-resolution quality gate

Pin production V5 YOLO11n-OBB (`outputs/detection/training/banana130_finetune_v5/yolo11n_menu_obb_banana130_best.pt`, SHA `0cab3e1205c964621fa7f9d7e9647262895a9009260a174e3bb99174d8d5bf99`), default collection `imgsz=1024`, confidence0.35, NMS IoU0.7. Reuse shared line processing and rectification; save processed and raw box provenance. Measure core OBB short/long sides in **original EXIF-upright source pixels**, before margins, H64 normalization or any enlargement. Box thickness is only an approximate glyph-resolution proxy.

| Native core short side | Handling |
|---|---|
| >=24px, nondegenerate long side>=24px | Accepted-resolution crop |
| 16px to <24px | Borderline crop, retained for review, excluded from default training |
| <16px or invalid geometry | Too small/invalid; retain measurements and reasons |

Accept a source candidate if **>=3 accepted-resolution crops OR >=1 crop with short side>=32px**. This is a visual-quality prefilter, not a semantic menu classifier. Save native accepted/borderline crops and all detection metadata. Confidence, contrast and crop sharpness are diagnostics, not proof of menu relevance. Do not replace this rule with the unvalidated conjunction `boxes>=6 AND median_short>=24 AND median_conf>=0.55 AND fullpage_laplacian>=90`: it retained only40/200 prior photos and has no semantic accuracy validation. The proposed500-example boosted-tree router is not yet trained or approved.

## 4. Freeze source groups and holdouts

Before term extraction, training-data generation or any model updates, lock train/validation/test membership by restaurant and related-source cluster, including all near-duplicate photos, windows and views. Default80/10/10 by restaurant for a new batch (500 gives approximately400/50/50); groups can change exact counts. Save seed, group IDs, source hashes and split-manifest hash. Prevent overlap with old replay and old holdouts using restaurant/source provenance, not only filenames. Do not repartition after seeing labels, filtering yields or metrics; rejected sources remain in the split audit.

Validation chooses hyperparameters/checkpoints. Test is report-only, evaluated for the frozen baseline and final selected/diagnostic states without feeding results back into the current run. Repeatedly inspected tests become development cohorts. Keep label-informed vocabulary inventory and human review disclosures explicit; do not claim untouched blind evidence.

## 5. Source-page VLM menu filtering, lossless normalization and PP-OCRv6 cropping

> **Executable stage (`src/data/source_page_screening.py` + `scripts/data/normalize_and_redetect_sources.py`, added 2026-11-22):** Future real-photo jobs MUST execute the ordered sequence **collection quality screening → rotation-aware source-page VLM menu filtering (`source_page_screening_v2_rotation_aware`) → lossless pixel orientation normalization → PP-OCRv6_small_det poly960 detection and crop/canvas generation → crop VLM labels and semantic sidecars**. Historical collections (`retty_first300`, `retty_next300`, earlier Tabelog runs) used the legacy pre-rotation flow; this implementation does **not** retroactively modify existing datasets or claim existing real crops are fixed. Historical screening records lacking explicit rotation metadata fail closed and require explicit re-screening before entering this stage.

Use numbered full-photo overview contact sheets, then larger source images where context/geometry is ambiguous. Cropped text alone cannot show whether it came from a sign, advertisement, or sideways/distorted page. Emit the canonical prompt and hash via:

```powershell
.\.venv-recognition\Scripts\python.exe scripts/data/normalize_and_redetect_sources.py emit-prompt --out <batch>/screening_prompt.txt
```

For each EXIF-upright full source photo, record one JSONL decision conforming to `source_page_screening_v2_rotation_aware`:
- `page_decision`: `MENU`, `NON_MENU`, `SEVERE_DISTORTION`, or `REVIEW` (with `decision_reason`), plus `source_sha256` and `residual_distortion_after_rotation`.
- `rotation_state`: `assessed`, `unknown`, or `ambiguous_mixed` (never coerce missing/unknown fields to `0`).
- `rotation_correction_cw_degrees`: strict integer in `{0, 90, 180, 270}` when `rotation_state == "assessed"` (else `null`) — defined as the **clockwise rotation TO APPLY to EXIF-transposed pixels** to make the page upright, NOT the observed tilt angle.
- `rotation_confidence` (`>= 0.90` default conservative threshold) and `rotation_reason`.
- Genuine native Japanese vertical columns (`縦書き`) have upright glyphs (`0°`); a landscape photo is not automatically rotated. Ambiguous or mixed-direction pages requiring incompatible corrections route to `REVIEW` with zero eligible crops.
- Correctable `90/180/270` sideways/upside-down roll is no longer automatically `SEVERE_DISTORTION`; assess residual foreshortening, curvature, or non-90° distortion AFTER intended right-angle correction. Never rotate `NON_MENU` into eligibility.

Validate VLM screening, normalize approved rotation and explicitly invoke the shared PP adapter/profile on corrected pixels. The older command below is a **legacy YOLO reproduction example**, not the PP-OCRv6 crop launch. Check actual installed PP entrypoints/configuration; do not invent detector flags for this example:

```powershell
.\.venv-recognition\Scripts\python.exe scripts/data/normalize_and_redetect_sources.py validate-screening `
  --collection-manifest <collection_dir>/manifest.json `
  --screening-jsonl <batch>/screening_decisions.jsonl

.\.venv-recognition\Scripts\python.exe scripts/data/normalize_and_redetect_sources.py run `
  --collection-manifest <collection_dir>/manifest.json `
  --screening-jsonl <batch>/screening_decisions.jsonl `
  --output <batch>/oriented_yolo_crops `
  --device 0
```

Required PP-route invariants, reusing provenance checks in `src/data/source_page_screening.py`:
- **Immutable originals & selection continuity:** Original source bytes/hashes are never mutated. Derived oriented PNGs (`oriented_sources/<source_id>.png`) strip stale EXIF orientation and record `oriented_sha256` alongside invertible 3×3 coordinate matrices (`forward_matrix_3x3` / `inverse_matrix_3x3`), while `source_sha256` / `photo_sha256`, `restaurant_id`, `namespaced_id`, and `split` stay permanently bound to the immutable original hash so `filter_records_by_selection_manifest()` and held-out exclusions continue working seamlessly.
- **PP detection on corrected pixels (never label swapping):** Run PP-OCRv6_small_det poly960 on corrected PNGs and retain raw polygons/scores, backend/model/config hashes and coordinate mappings. Regenerate upright crops_display, exactly one CCW conversion for native-vertical recognition strips, and fresh canvases. PP does not supply YOLO H/V class labels; audit short/ambiguous directions. First-round quality detections remain provisional evidence. Legacy YOLO run/build paths must not silently provide final training crops.

- **Fail-closed provenance & cache invalidation:** Rejects source SHA mismatch, malformed bool/string/float angles, duplicate IDs, repeated correction of already-normalized PNGs, and legacy records missing rotation fields. Idempotent resume verifies `source_sha256`, `oriented_sha256`, `rotation_correction_cw_degrees`, schema/prompt hash, and detector signature; any mismatch invalidates and rebuilds cleanly.

Persist `orientation_manifest.json`, `source_quality.jsonl`, and `crop_quality.jsonl` keyed by stable IDs/hashes. Propagate page-level rejection to its children; source approval does not automatically approve all its crops. This stage's automated decisions remain provisional; sample human audits should cover accepted and rejected cases rather than assuming zero false rejections.

## 6. Crop canvases, VLM transcription and strict eligibility

Use PP-derived native crop metadata and shared canvas packing/parsing helpers, including reusable helpers in scripts/yolo_crop_canvas_pipeline.py; its YOLO-specific build is not the PP extraction step. Pin the backend and do not rerun different detection settings silently. `crops_display` stays upright for vision. Preserve source ID/hash, stable crop ID, raw/padded polygons and rectification mappings, orientation, resolution, overlap and quality decisions. Use no candidate-string or recognizer-output hints on new real photos. Record canvas manifest/prompt hashes so repacking cannot attach old slot responses to different crops.

Output exactly one `[ID] | text | OK/TRUNCATED/NOISE/UNCERTAIN` per expected slot. Pixels determine transcription; never complete cropped glyphs from dictionary knowledge. Native vertical is read top-to-bottom. `NOISE` means no visible text; readable non-menu text can be transcribed but remains training-ineligible in the quality sidecar. `UNCERTAIN` covers unreadable/ambiguous strokes, and `TRUNCATED` visible cutoff glyphs. Keep every status and rejection reason. **2026-11-27 prompt & crop-filter hardening:** `build_vlm_prompt` (`scripts/yolo_crop_canvas_pipeline.py`, Rule 12) explicitly requires `UNCERTAIN` over guessing on blurry, heavily handwritten, or multi-line crops and forbids boilerplate menu hallucinations; upstream PP-OCRv6 extraction (`src/data/ppocrv6_magazine_crops.py`, `src/detection/seg_polygons.py`, `src/detection/seg_teacher.py`) applies OBB orientation (`w/h < 0.85` → vertical), `max(3.0 px, 0.3%)` border-touch filtering, `(short_side < 24 px AND long/short > 9.5)` ultra-thin long-strip filtering, in-bounds OBB clipping, and anisotropic cross-axis DBNet `prob_map` multi-line splitting (see [ppocrv6_crop_canvas_pipeline.md](ppocrv6_crop_canvas_pipeline.md#2026-11-27-cropping-orientation--vlm-prompt-implementation-updates)).

Before `ctc_labels.txt` export, independently check original response bijection: no missing/duplicate/conflicting/orphan IDs, unsupported statuses, malformed records or empty OK text. Current parsing helpers alone are not proof of this invariant. Cross-check exported crop/text/status against the exact manifest and preserve raw versus canonical text. VLM `OK` is **not** independent human ground truth.

Training eligibility is the conjunction of source/crop menu approval, accepted resolution, nonempty full-line OK text, resolved overlap, correct geometry/orientation and valid CTC capacity. Keep native >=24px filtering independent of recognizer upscaling. Shared minor-overlap allowance requires both crops' intersection-area and perpendicular-intrusion fractions strictly<10%, compatible axes<=8degrees; major/crossing/ambiguous crops remain quarantined.

Normalize native strips proportionally to H64 RGB, rotate flag1 native-vertical strips CCW once, replicate-pad right to128/256/384/512. Never width-squeeze an overlong line or height-letterbox it. Width>512 requires <=512 windows with100 H64-pixel overlap. Training windows need valid partial labels/full-glyph coverage and confidence audits; questionable alignment windows are excluded. Evaluation/inference boundaries are label-independent. Use exact valid feature lengths and ensure CTC has enough frames for repeated-character blanks. Existing shared legacy `crops_ctc` exports do not universally implement this corrected route.

The [crop implementation limits](ppocrv6_crop_canvas_pipeline.md#exact-builder-behavior-splitter-limits-and-verification) distinguish candidate filtering from TRAIN eligibility:9.5 is an aspect ratio,16px is the candidate floor, and map-unavailable/no-valley cases keep unsplit proposals subject to Rule12. New geometry/filters may renumber crops; version manifests and invalidate content/geometry/prompt-dependent labels, not just filenames.

## 7. Three different dictionaries: keep their roles separate

### 7.1 CTC character inventory and classifier

Inventory **complete eligible canonical TRAIN labels before semantic term filtering/extraction**. Include Latin, sentence kanji, commas, punctuation, currencies and symbols even if they are not food words. Canonicalize only the declared full-width digits/parentheses policy; no global NFKC, lookalike mapping, silent label correction or dropped unknown glyphs. Preserve originals. Audit heldout OOV separately without sourcing training characters/phrases from heldout labels by default.

Load the vocabulary associated with the actual source checkpoint. Preserve blank0 and every old character ID; append new TRAIN characters in deterministic Unicode codepoint order via reviewed helpers. Save old/new hashes, each appended ID/codepoint/frequency/crop provenance and raw/canonical differences. Existing1901 includes previously trained122 appended characters; they are **old rows** now, not newly trainable rows again. Unused future Latin coverage requires an independently declared inventory, not silent inference from the test set.

Check real font binaries (`.ttf/.otf/.ttc`, including collection faces) for glyph support; missing glyph/tofu rendering is a hard exclusion, not evidence of a new character. Build a versioned candidate vocabulary and matching enlarged classifier preserving every old row. Do not activate a JSON vocabulary against an unexpanded head. Initial new-row strategy is blank-row weights with bias minus8, followed by zero-update RAW/EMA prediction/new-emission checks in required precisions. Failure requires a reviewed initialization fix, not a blanket tolerance relaxation. Verify head shape `Nchars+1` and exact ID mappings.

If no characters are added, skip Stage A and record why. Do not spend four epochs retraining old classifier rows under the name “new-row training.”

> **Executable gate (`src/recognition/new_char_gate.py`, 2026-11-22):** This curriculum rule is enforced automatically by `src/recognition/trainer_v2.py` and `src/recognition/pipeline.py` (see `docs/stage3_recognition/unified_training_pipeline.md` Section 5). Real TRAIN crops with new CTC characters are marked `new_character_pending` in a checksummed ledger, excluded from Stage A, and unlocked for Stage B only upon verification of `stage_a_receipt.json` (with `stage_b_receipt.json` published after B). Direct all-weight head expansion bypassing Stage A is refused.

> **Human photo selection ledgers (`src/data/menu_selection_review.py` + `scripts/data/serve_menu_selection_review.py`, updated 2026-11-22):** Keep provider ledgers strictly separate per provider — e.g. Retty (`outputs/recognition/review/retty_all_menus_selection/selection_manifest.json`, port `8780`) and Tabelog (`outputs/recognition/review/tabelog_all_menus_selection/selection_manifest.json`, port `8781`). When a saved `selection_manifest.json` exists for a reviewed provider/collection, apply `filter_records_by_selection_manifest()` to source/crop records BEFORE character inventory, augmentation, and epoch quota assembly so rejected photos' crops/augmented views never leak into training, held-out `val`/`test` photos (and cross-collection split conflicts or unassigned splits) never migrate to `train`, and foreign providers or future out-of-catalog batches remain completely unaffected.

### 7.2 VLM term extraction, semantic splitting and translation ledger

Obtain full visual labels from numbered crop canvases once, then obtain separate VLM term/split/translation records from deduplicated accepted TRAIN text only; routine enrichment never resends images. Extract only from eligible **TRAIN** transcriptions, keeping full dishes and complete culinary subterms, ingredients, cooking methods, drinks and modifiers with category and original crop/text-span provenance. Prices and promotional sentences may be excluded from the term lexicon, but their characters remain in CTC inventory. Never repair the visual labels to fit a desired term. Retain extraction model/version, deduplication and source frequencies.

Record crop ID, exact raw/canonical term span, full term, semantic split components (including unsplit terms), target language, translation, VLM model/prompt/version and status. Declare translation language in run_config.json; retain uncertain/missing translations as unresolved. Semantic splits never overwrite full CTC labels. VLM terms enter a pending-review ledger, not automatically `curated_core`. Existing reviewed dictionary terms can supply meaningful synthetic contexts; new unreviewed outputs are explicitly provisional. Verify script/character/font coverage and plausibility before rendering. Avoid generating only isolated new glyphs: mix isolated, repeated and meaningful short/medium contexts while retaining all old coverage. No heldout full strings or terms can seed synthetic replay.

Concurrent enrichment can finish partially: preserve validated cache results and export enrichment_status=UNRESOLVED plus unresolved_enrichment_count. This differs from a successfully processed text with no culinary terms. Candidate builders consume the validated term schema (text/start/end/components/translation/status), check cache contracts/hashes and disclose unresolved cases before claiming completion.

### 7.3 Required Char-LM, lexicon and translation dictionary candidates

Character vocabulary is not a word lexicon. Char-LM count tables, trie membership and translation DB are separate versioned assets. Any new LM must match the enlarged recognition alphabet and schema/context transform; do not attach an old1779 LM unchanged to a larger head. Build required versioned candidate Char-LM dictionary/count assets and forward/backward LM deltas from accepted TRAIN terms with idempotent batch/hash ledgers, not repeated untracked count additions. Validate R1/short routing, numeric damage and raw-versus-decoded results independently.

Build required versioned lexicon dictionary/trie and translation candidate sidecars from accepted TRAIN VLM terms, splits and translations; preserve source/tier/provenance, exact/fuzzy distinctions, numeric/particle protection, unknown fallback and suggestion-only behavior. Index membership does not imply translation availability. DB stays read-only; new translations require a separate reviewed migration. Preserve current assets; never activate an LM/trie solely because its files build successfully.

## 8. Training data contract: four epochs plus two epochs

These are full dataset passes (`drop_last=False`), not fixed-update approximations. Every epoch must audit unique records, sampled parents/windows, actual character encounters and stream counts. Bucket tails determine actual optimizer updates; derive schedules from the actual plan. Model/data/optimizer/teacher hashes and stage-boundary source key must be explicit.

### Standing default: 5% verified blank negatives

- **Both Stage A and Stage B reserve exactly5% of sampled presentations for verified text-free negatives**, taking slots from broad positive replay. Record `blank_negative_fraction=0.05`, the verification-policy version, source hashes, real/procedural/unique/repeat counts, loss normalization and actual encounters by epoch. Global fractions are exact; do not pretend fractional batch counts are exact per batch. A corpus divisible by20 supports the declared stream percentages.
- Use TRAIN-only genuinely empty paper/wood/background margins and non-text menu borders, plus verified procedural background/border renders. Human/VLM-verify real patches with original context and retain an audit/contact sheet. Synthetic generation must contain no text masks/glyphs; audit each template family. Do not label actual `・・・`, arrows, printed symbols, faint/unreadable text or clipped strokes as blank. Ambiguous patches are excluded, not forced into the negative pool.
- Keep crop/patch sources and near-duplicates within their assigned split; never mine training negatives from held-out failure images or held-out fonts. Freeze an independent negative probe before training and disclose source-group/patch/render overlap checks. Negative examples have `target=""`, target length0 and positive valid input length; blank ID0 is not a target character.
- Use a separate, explicit valid-frame-normalized blank loss: `L_blank = -sum(logP(blank)[valid_frames]) / valid_T`, weight1.0 before the same batch reduction. This equals empty-target CTC normalized per frame; it avoids long blank sequences dominating. Positives keep the existing declared CTC normalization. Set teacher-KL mask **false** on negatives in both stages; do not anchor a teacher's background mistakes. Mixed/all-empty CUDA forward/backward, no silent collator drops, valid lengths and RAW/EMA BN audits must pass.
- Record false new-symbol emissions, blank-probe accuracy, legitimate symbol recall, insertion/deletion errors and noisy single-character retention. A fixed character penalty is **off by default**; negative training learns the classifier's response. Never reset trained row biases just to implement this default.
- Evidence: the matched500-update pilot reduced HFR len1 false`◀` from79control to14treatment and CER18.33%→7.67%, with new-menu validation tied51.51%. It did not pass all recovery guards: this is evidence for the default, not a guarantee of overall accuracy or promotion readiness.

### Stage A — four full epochs, new classifier rows only

- Default corpus100k/pass: **40k new-character-targeted positive synthetic +35k broad/retention positive synthetic +20k old YOLO replay +5k verified blank negatives**. Blank negatives may be procedural or real TRAIN patches, so do not call this80k positive synthetic. Do not use the new batch's real text crops in this stage: it isolates new-character fitting. Background-only TRAIN patches may enter the negative stream after verification. Include full old prices, brackets, noisy short text, long lines, both orientations and required521 terms in positive replay.
- Generate synth on Colab from TRAIN-derived/independent permitted terms, actual supported fonts, procedural menu-like backgrounds/readable ink, scale/margin variety and the established approximately50% clean/45% mild/5% morphology recipe. Include H/V with correct flags. No upload of a pre-rendered giant synthetic folder.
- **Only the newly appended classifier weights and biases train**, LR`1e-3`, warmup100 actual updates, cosine floor0.1 across the four-pass horizon. Freeze CNN, projection, temporal, BiLSTM, old/blank rows, BN affine and BN buffers. AdamW must not decay or optimizer-update masked old rows. Audit old weights and147 BN buffers bit-identical in RAW/EMA.
- Frozen pre-expansion parent teacher: full-softmax KL weight1, temperature2 on old-only positive replay valid frames, representing teacher probability on old IDs and zero target mass on appended IDs. No old-only renormalization that hides false new-token emissions; no KL on labels containing new targets or blank negatives. Save the exact masking rule/eligible-frame counts.
- Default **>=100 synthetic occurrences per newly appended character per epoch**, across >=5 supporting fonts where available, both H/V and multiple contexts. At least20 distinct rendered examples/character/pass; repeated use of one raster is not adequate diversity. If fewer fonts support a character, use all verified supporting fonts and disclose. Increase corpus/target allocation if necessary; never silently drop the floor. Audit actual sampled occurrences and nonzero gradient/weight change for every new row.
- New rows can steal probability even with old weights frozen: evaluate old predictions and new emissions, not just tensor identity. Save all four epoch RAW/EMA states plus parity and final checkpoint. Stage B default source is **Stage A epoch4 RAW**, stated before testing; a different checkpoint selection needs validation-only criteria and an explicit config revision.

### Stage B — two full epochs, new real crops plus new-character synthetic replay

- Default corpus100k/pass: **40% new eligible real text crops /20% old YOLO replay /20% new-character-targeted positive synthetic /15% broad retention positive synthetic /5% verified blank negatives**. **Every newly appended character must remain in Stage B positive synthetic data**, not merely appear in a real crop or be assumed learned during A. Negatives take5% from broad replay, not from the targeted-character quota.
- Apply the same **>=100 actual synthetic occurrences/new character/epoch**, distinct-render/font/orientation requirements as A. Publish `stage_b_new_character_coverage.json` with planned, rendered and sampled counts for each ID separately for both epochs, plus raw/new-row recall checks. Fail preparation or enlarge corpus if coverage cannot fit. If no new characters exist, targeted synth slots become broad retention replay.
- Include every eligible new-real parent/window at least once each epoch before balanced repeat sampling. Fit old-replay coverage too; if unique examples or character coverage exceed the default quotas, increase epoch size and keep declared40/20/20/15/5 proportions. Use counts divisible by20; partial bucket batches are allowed. Do not discard new crops to force100k or manufacture extra splits. Targeted synthetic lines must preserve full TRAIN-derived labels and old/new mixture, including symbols/digits, rather than just easy isolated new kanji.
- Unfreeze **all learnable parameters, including BN affine**, but keep running mean/variance/counters of all49 BN modules/147 buffers frozen through `eval()` after training-mode changes. Differential LRs default: encoder`5e-7`, BiLSTM`1e-6`, projection/condition/temporal`1e-5`, whole classifier`1e-4`. These reproduce the earlier A.2-style full-model stage, not the later uniform-head`1e-6` 1000-update pilot. Pin them and use a validation-based config change if needed; no silent substitution.
- AdamW wd0.01 excluding normalization/bias, gradient clip1, BF16 forward with FP32 CTC, packed valid lengths, EMA0.999, warmup200 updates and cosine floor0.1 over the **actual two-epoch horizon**. Reuse validated parameter-controlled training modules.
- Teacher is frozen **Stage A source selected for B**, same expanded vocabulary. KL weight1/T2 on old YOLO + old-only positive synthetic replay valid frames; new-real text crops, newly targeted-character synthetic samples and blank negatives remain supervised without KL by default so teacher errors do not suppress the intended adaptation. Persist per-sample `kl_mask` and actual coverage; a targeted new-character stream is not automatically old-only replay. Re-evaluating this policy requires a separate matched experiment.
- Verify every147 BN buffer bit-identical in RAW/EMA. Unlike A, old model weights should now change. Save both epoch RAW/EMA checkpoints and final, optimizer/scheduler/RNG/sampler/teacher provenance. Evaluate new-character retention after each epoch and ensure Stage B has not erased A's newly learned rows.

## 9. Colab execution, recovery and notification

Use the [unified render/training implementation](../stage3_recognition/unified_training_pipeline.md) and the two local recognition/Colab skills. New jobs supply recipe JSON, data manifests and assets to `python -m src.recognition.pipeline`; launch through `python -m src.recognition.colab_runner --config <job.json>`. The shared path handles rendering, stream assembly, preflight, Stage A/B losses, frozen-aware EMA, resume and artifact retrieval. Do not duplicate these implementations in another experiment worker or controller. A failure requires a shared fix plus regression test.

Before provisioning, run the exact unpacked-bundle render→A→B smoke with tiny, explicitly marked budgets and the actual required dependencies/assets. `--bundle-preflight-only` checks packaging/imports locally; it does not replace this training smoke or the remote CUDA/first-update check. Package only necessary shared code/fonts/checkpoints/configs and real TRAIN crops; generate synthetic images remotely. Keep eval text/assets local unless needed for a declared remote validation. Inject credentials at the shell boundary; never include `.env` or raw keys in prompts, bundles or logs. Historical workers remain immutable evidence. Core implementation tests do not authorize a new training run or change selection/promotion gates.

Prefer colab new -s <owned-name> --gpu A100. If A100 is unavailable (including capacity503), use bounded recorded retries then retry with --gpu L4. Persist fallback state, actual hardware and reason; queue at concurrency limits and verify ownership before retrying. Verify actual A100/L4 CUDA, precision, memory and detached render+train PID. Run unpacked source-parity and both-orientation forward/backward/optimizer smoke before an actual step1 launch ACK. <=20MB chunk uploads, explicit destinations, job-owned PID/DONE/locks, bounded socket retry, dead-process/stall detection and full-state optimizer/EMA/RNG/cursor resume are mandatory. Preserve failed attempts and original assets; do not restart from an ambiguous last file or duplicate training.

One local background controller monitors and incrementally retrieves checkpoint/checksum pairs, plus manifests/logs/QA/configs. Copy frozen buffers/parameters exactly into EMA rather than averaging them. Verify SHA256 before finalizing each local download. Stop only the owned A100 or L4 session after complete expected inventory is verified; run local evaluations after stopping when possible. Do not keep a GPU idle for an unbounded VLM task.

**No LLM polling.** Controller notification code must discover `herdr session list` then session-scoped `agent list`, select `agent=agy` in this workspace and re-resolve its pane for each launch/failure/completion event. Use persisted/deduplicated outbox and bounded retries; no hardcoded Codex pane or unsafe session restart. AGY separately forwards the coordinator callback. Smoke/queued acknowledgements are not proof of real training step1. See the [AGY operating guide](../agy_colab_training_workflow.md) and current skills for exact CLI syntax.

## 10. Evaluation, selection and final handover

**Required selected Retty cohort:** pin the human Keep/Exclude ledger at outputs/recognition/review/retty_all_menus_selection/selection_manifest.json, its revision/hash, and derived crop/label/split hashes. Include eligible selected Retty validation/test crops, report selected TRAIN exposure separately, and preserve restaurant/near-duplicate grouping. Report counts, CER/exact/D/I/S, H/V, OOV/exclusions and review links. Do not silently substitute unselected Retty crops; missing selected results mean incomplete evaluation. “Betty selected crops” in the user request is interpreted as this existing Retty cohort.

Freeze baseline predictions before updates. Compare parent, expanded zero-update state, Stage A RAW/EMA and Stage B RAW/EMA using identical tensors, precision, canonical decoder and fixed cohorts. Include new batch all-OK versus in-vocab val/test CER, exact lines, D/I/S, native H/V, one/two-character lengths, digits/prices/currency, four parentheses forms under canonical pooling, long512, resize/noise and each newly appended character. Empty/invalid/OOV outcomes must not disappear from denominators. Raw and LM/lexicon-assisted scores stay separate.

Use restaurant-clustered paired bootstrap for new real-menu changes; crop-level independence is false. Report unique source counts and VLM-label uncertainty. Sampling100k from a few hundred real lines adds repetition, not independent menus. No training gain alone establishes that each filter caused the gain without a matched control.

Predeclare source-relative retention caps (default+1pp CER for old val/digits/brackets/noisy1char/long/HV and <=2pp new-character-recall loss), require a validation improvement, and report historical production-anchor caps separately. Stage A source can already fail old production caps; copying its threshold does not make a candidate promotion-ready. Choose by validation only, keep final and diagnostic best distinct, and output `selected=null` when no candidate passes. Complete authorized epochs despite metric failure; stop only for actual NaN/integrity/runtime failures. Never loosen gates silently.

Handover must include actual rather than planned passes/updates/presentations; source and selected/final paths/state keys/hashes; data/filter/status/OOV counts; per-epoch added-character synthetic encounters in **both stages**; all-row and BN audits; font/background/geometry/split inventories; prediction comparisons/uncertainty; runtime/cost and retrieval/session-stop status. Provide HTML source/crop/label/base/new-prediction review, including excluded cases and reasons. At most two narrative run documents (plan/handover), with machine-readable audits unrestricted. Candidate vocabulary/head/LM/trie/DB compatibility must be explicit before any later user-approved promotion.

## 11. Automation acceptance checklist

**Standing evaluation requirement (2026-11-22):** include [three-length-group heldout-font synthetic resizing and genAI menus101–130](../stage3_recognition/evaluation_default_cohorts.md) in every future recognition checkpoint evaluation, alongside the real-menu cohorts and existing retention gates. Report known training exposure and missing strata; do not claim unseen/blind status by default.

- [ ] At least7 distinct decoded originals per restaurant before VLM filtering, with shortfalls recorded; retrieval target means distinct first-round accepted restaurants; no hidden threshold relaxation or prior-source duplicates.
- [ ] VLM reviews original EXIF-upright context with `source_page_screening_v2_rotation_aware` (`rotation_correction_cw_degrees` in `{0,90,180,270}`, confidence `>=0.90`); confirmed sideways pages undergo lossless normalization and PP-OCRv6_small_det poly960 detection on corrected pixels before crop-canvas VLM labeling (never label-swapping old boxes), preserving immutable original `source_sha256` for selection/split continuity.
- [ ] Locked groups/splits and response/manifest/hash bijection pass; no holdout-derived training terms.
- [ ] VLM canvas labels plus term extraction/splitting/translations retain ID/span provenance; required Char-LM and lexicon/translation candidates built.
- [ ] Explicit CTC dictionary/additions listed against the actual source; all CTC characters inventoried before culinary filtering; IDs append-only, new rows/font support/parity verified.
- [ ] Stage A only new rows train; actual per-character synthetic coverage and old-weight/BN identity pass.
- [ ] Stage B includes new-real data **and every new character in synthetic data in each epoch**; all weights learn and147 BN buffers stay frozen in RAW/EMA.
- [ ] **Both stages sample5% verified blank negatives**, audit empty targets/valid-frame-normalized loss/no negative KL, preserve legitimate symbols and all positive character-coverage floors.
- [ ] Bounded A100 allocation then L4 retry, actual first-update checks, and selected Retty evaluation included.
- [ ] Full passes, actual encounters, checkpoint/resume and SHA retrieval audits pass; no LLM polling.
- [ ] Baseline, selected and final are distinct; unresolved guards/labels/LM compatibility are disclosed, no automatic promotion.

## 12. Evidence informing this specification

The200-restaurant collection passed YOLO resolution checks but VLM later classified132MENU/63NON_MENU/5SEVERE_DISTORTION. Only288 eligible TRAIN lines from76restaurants entered its1000-update pilot. New holdout gains were marginal, despite some digit/bracket improvement. Earlier1901 runs showed new-row-only fitting needs replay and subsequent adaptation; digit recovery improved digits but noisy-single-character retention remained weak. These motivate semantic filtering, explicit coverage in both stages, group holdouts and conservative activation. See [consolidated L2 training record](../stage3_recognition/l2_v01_v09_dataset_training_summary.md) and run artifacts, not a claim that this exact four-plus-two recipe has already passed on the next batch.
