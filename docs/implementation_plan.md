# Implementation Plan & Session Handoff (2026-11-27)

This is the current source-level implementation map. The **offline Full Retty Menu-to-Model Pipeline**, the **legacy YOLO inspector/desktop route**, and the **Flutter/iPhone runtime** have separate asset and execution contracts. Research PP-OCRv6/preprocessing changes do not switch the registry, desktop detector or installed app automatically.

## Current implementation map

| Path | Shared implementation | Current boundary |
|---|---|---|
| Collection | scripts/data/retty_scraper.py; src/data/retty_collection.py | At least 7 distinct qualifying photos/accepted restaurant, prior-source dedup and frozen restaurant/near-duplicate splits. Gallery MENU classification still requires VLM screening. |
| Source screening | scripts/data/run_retty_batch_ppv6_prep.py; src/data/vlm_page_screening.py; src/data/source_page_screening.py | Source-page VLM screening at max side768, selective zoom1536, lossless confirmed rotation; original hashes and selection continuity preserved. |
| PP extraction | src/data/ppocrv6_magazine_crops.py; src/detection/seg_teacher.py; src/detection/seg_polygons.py | Shared menu/magazine crop builder explicitly selects PP-OCRv6_small_det poly960, with cross-axis splitting and the filters below. |
| VLM labels/dictionaries | src/data/ppocrv6_vlm_labeler.py; src/data/vlm_efficiency.py | Content-cache/dedup, strict slots and targeted repairs; visual transcription once, then image-free TRAIN term/split/translation enrichment. |
| Training | src/recognition/pipeline.py, trainer_v2.py, new_char_gate.py, losses.py, ema.py, colab_runner.py | One JSON-configured training loop; Stage A/B receipts, masked teacher KL, frozen-aware EMA, full-state resume and SHA retrieval; A100 with recorded L4 fallback. |
| Evaluation | [Default cohorts](stage3_recognition/evaluation_default_cohorts.md) and shared inference | Selected Retty, group-heldout real batches, magazine, heldout-font resizing/length/HV, GenAI exposure and real/procedural/border blanks; validation-only selection. |
| Inspection/runtime | src/recognition/lexicon_lookup/; src/deployment/desktop_backend.py; src/deployment/coreml_export.py | Explicit V5 OBB and pinned recognition/LM/lexicon bundles; read-only runtime DB and suggestion-only fuzzy edits. PP is not yet the native runtime detector. |

### Full Retty Menu-to-Model flow

~~~mermaid
flowchart TD
    A[At least 7 images per restaurant] --> B[Dedup, selection and frozen group splits]
    B --> C[VLM menus and rotation: coarse then selective zoom]
    C --> D[Lossless normalization and PP-OCRv6 polygons]
    D --> E[Cross-axis splitting, filters, OBB orientation and rectification]
    E --> F[Numbered canvases and strict content-cached VLM transcription]
    F --> G[Full TRAIN labels and explicit CTC additions]
    F --> H[Deduplicated TRAIN text: terms, components and translations]
    H --> I[Versioned Char-LM and lexicon candidates]
    G --> J[Stage A new rows only, skipped if no new characters]
    J --> K[Stage B adaptation with declared replay, negatives and teacher masks]
    K --> L[Verified retrieval and selected-Retty-inclusive evaluation]
~~~

Follow the [full workflow](data/automated_menu_collection_training_pipeline.md), [PP crop guide](data/ppocrv6_crop_canvas_pipeline.md) and [VLM efficiency policy](data/vlm_token_efficiency.md). Candidate files alone do not establish complete dictionaries; report unresolved enrichment, quarantined characters, long/CTC-infeasible exclusions and failed gates. Production activation remains separate.

### PP crop/prompt implementation, 2026-11-27

| Operation | Implemented behavior |
|---|---|
| Selected detector | PP-OCRv6_small_det / ppocrv6_small_poly960_v1; explicit poly override, max side960, DB thresh0.20 / box_thresh0.45, unclip1.4, dilation/closing off. Inspect actual runtime/config/asset hashes per run. |
| Builder candidate gates | Additional min_score0.50, native OBB short side>=16px, long side>=20px and polygon area>=64px². Downstream TRAIN resolution/label/CTC gates remain separate. |
| Multiline splitting | Builder enables anisotropic_multiline_split; adapter captures DBNet prob_map and rectifies it to OBB coordinates. Cross-axis thresholds: cross_thresh0.48, valley_thresh0.45, min_valley_drop0.15; minimum segment=max(10 rectified-map pixels, 20% stacking extent), profile percentile75. |
| Split fallback | No captured map/original shape or no clear valley retains the original polygon. Split children are inverse-mapped slice quadrilaterals with inherited proposal scores, not independently scored curved contours. |
| Border filter | Reject raw polygons at/within max(3px, 0.003×image axis) of any edge; do not clip visible text cores to force eligibility. |
| Thin-strip filter | Reject native short side<24px AND long/short>9.5. The 9.5 value is an aspect ratio, not measured pixels per character; surviving small candidates still need resolution checks. |
| Duplicate regions | Descending-score proposals with AABB IoU>=0.75 against a kept region are skipped. This is bounding-box overlap, not exact polygon IoU. |
| Orientation | OBB edge closest to x-axis defines width; w/h<0.85 -> vertical, >=1.3 -> horizontal, intermediate -> horizontal default with ambiguity reason. Geometric evidence is not verified reading direction. |
| Rectification | Clip expanded OBB corners to source bounds before warpPerspective; preserve RGB/upright VLM crops and exactly one CCW conversion for native-vertical H64 strips. >512 requires declared windows/partial labels, not squeezing. |
| VLM Rule 12 | OK requires high certainty for every visible character; blurry/cursive/packed multi-line crops become UNCERTAIN rather than guessed menu boilerplate. Prompt hashes invalidate older label cache contracts. |

The generic PaddleOCRDetAdapter still defaults to PP-OCRv5 for segmentation-teacher work; the PP crop builder explicitly requests PP-OCRv6. Multiline splitting defaults off in the generic adapter and on in the builder. Legacy YOLO build/rotation-redetection commands remain separate, with no silent PP fallback.

### Training, normalization and dictionary contracts

Recent per-crop runs explicitly set input_norm_mode=per_crop_std, input_norm_std_floor=0.05 and input_norm_valid_only=True: independent spatial mean/std per crop per RGB channel, excluding stored right padding. Generic pipeline/trainer defaults remain ImageNet normalization. Pin student, teacher and evaluation preprocessing; expanded research checkpoints cannot inherit a historical runtime preprocessing/vocabulary bundle silently.

Stage A trains only appended classifier rows; Stage B learns the declared modules and BN affine while keeping all147 BN running buffers exact unless the recipe explicitly overrides that policy. Frozen teachers provide masked KL on designated retention positives; negatives have no KL. Standing blank default is5%; recent recipes explicitly declare5% textures plus5% border ink. Stage durations/mixes are recipe-controlled; old A4/B2 examples do not override an authorized A4/B5 or continuation.

Changed filters/split geometry may renumber crops or change pixels. Use new versioned manifests and content/prompt/model/geometry/orientation/split cache contracts, not filename-based label reuse; recompute TRAIN character inventory and matching receipts. Near-duplicates are review candidates only.

Text enrichment runs concurrent unique-text batches (workers6, batch_size64 defaults), preserves validated cache results and exports enrichment_status=UNRESOLVED plus unresolved_enrichment_count for unfinished texts. These are not successful empty-term results. Term records use text/start/end/components/translation/status. CTC inventory, Char-LM counts, lexicon translations and production activation remain distinct.

### Validation and remaining implementation work

- Rechecked2026-11-27: all10 crop regression functions passed directly in .venv-ppocrv6 (pytest is not installed there). Source-screening, canvas/parser and VLM-efficiency pytest suites passed71 tests in .venv-recognition. These are offline regressions, not a new full-page accuracy/device benchmark.
- Inspect ppv6_crop_audit.json rejection counters, H/V/split/long/curved counts and anisotropic_splits_total. raw_detections_total counts adapter outputs after optional splitting; split count is the number of parent proposals split. mean_det_latency_ms measures predict_page, not total cropping/labeling/OCR.
- Verify actual probability-map capture and coordinate scales against the pinned Paddle runtime. Zero splits cannot distinguish no merged lines from a missing map; current audit has no dedicated capture-success field.
- Compare old/new crops on common source pages, reporting misses/rejections/coverage as well as CER and latency. Do not claim better recall from a cleaner accepted subset alone.
- Complete pending dictionary enrichment and long-window labels; disclose unsupported/OOV/CTC-infeasible exclusions. Preserve selected Retty and restaurant-grouped validation/test; reused tests are development evidence.
- The [Stage4 plan](deployment/implementation_plan.md) records implemented Flutter/Core ML integration and working-build/user OCR evidence. Actual device accuracy/parity/performance remain separately measured; any PP/new-checkpoint migration must preserve the [native tensor recovery contracts](deployment/native_tensor_integration_runbook.md).

## 1. Legacy inspector runtime and historical validation snapshot

The sections below preserve the inspector's recorded assets, development scores and commands. They are not the active PP data-preparation backend, a research checkpoint ranking, or evidence that runtime assets automatically follow new experiments.


```mermaid
flowchart TD
    A[Menu photo upload] --> B[EXIF transpose and input validation]
    B --> C[V5 YOLO11n-OBB text-line detection]
    C --> D[Deduplicate, group compatible fragments, rectify crops]
    D --> E[Native H64 RGB strips and width buckets]
    E --> F[L2_v06 epoch2 EMA recognition]
    F --> G[Canonical greedy or optional Char-LM R1]
    G --> H[Protect numeric spans and search lexicon trie]
    H --> I[Nonoverlapping segmentation with unknown fallback]
    I --> J[Bounded whole-line CTC plus text ranking]
    J --> K[Read-only dictionary translations and suggestions]
    K --> L[Selectable photo overlays and crop detail review]
```

The arrows describe the usual single-window path. Overwide crops use overlapping recognition windows and merged canonical greedy; joint LM decoding/CTC ranking is unavailable for that route. Exact translation lookup and text-only suggestions still work.

| Component | State |
|---|---|
| V5 detection, refined crop grouping and L2_v06 recognition | Implemented locally |
| Greedy/plain CTC beam/immutable schema-v2 Char-LM and R1 routing | Implemented in Python; modes selectable in inspector |
| Exact and 1–2-edit trie search, segmentation, translation retrieval | Implemented; fuzzy results are suggestions only |
| Contextual confusable catalog and visual CTC candidate ranking | Implemented with explicit provenance and limits |
| Full-menu upload, asynchronous jobs, selectable polygons and review export | Implemented for local inspection |
| Linguistic morpheme/slot-transition model | Future work; current DP is lexicon-based, not a trained linguistic parser |
| Flutter/Core ML runtime | Separate Stage4 implementation exists; this inspector evaluation does not establish device parity or latency |

## 2. Models and inference contracts

### Recognizer

- Registry: `src/recognition/current_model.json`; loader: `src/recognition/current.py`.
- **L2_v06 epoch2 EMA**, `checkpoints/l2_v06/epoch_02.pt`, SHA-256 `d1592d6b29e81476b82235072eb2efd7c84bd4a4ce5bf9f964b6407741948349`.
- Vocabulary: `checkpoints/l2_v06/vocab.json`, **1,779 characters + blank0**, SHA-256 `40d532789de881c88edf12f6ce857120159a85f568325036b5ea89378e6e7bc9`.
- Architecture: MobileNetV4 Conv Small → H4 learned Conv2d(960,256,k=(4,1)) height projection → orientation conditioning → temporal blocks → one residual packed BiLSTM (128 hidden units/direction) → CTC classifier. Width stride4.
- Inference is eval-only. All 147 BN buffers and source asset hashes remained unchanged in the implementation evaluations.
- Registry's recorded baseline remains **canonical greedy**. Optional inspector R1 mode does not change the registry or model weights; the registry's historical `char_lm_candidate_applied=false` field should not be mistaken for the current Python decoder implementation status.

### Detector and crop handling

- Selected V5 checkpoint: `outputs/detection/training/banana130_finetune_v5/yolo11n_menu_obb_banana130_best.pt`; SHA-256 `0cab3e1205c964621fa7f9d7e9647262895a9009260a174e3bb99174d8d5bf99`.
- Full-menu defaults: confidence0.35, detector input640, IoU0.70. These are prototype settings, not a guarantee every detected region contains text.
- Reuse `archive/yolo_legacy/src/detection/line_crops.py`: oriented duplicate suppression, conservative compatible-fragment grouping, collision-bounded added margins and explicit unresolved-overlap flags. Detected text cores are not clipped merely to eliminate overlap.
- Rectification produces reading-axis strips. Horizontal flag0; native vertical flag1 with **one CCW rotation**, not two. The menu adapter passes `already_rectified_strip=True`.
- Normalize proportionally to **height64**, then replicate borders to width **128/256/384/512**. Valid lengths are `ceil(valid_width/4)` and exclude artificial right extension.
- Native H64 widths >512 use balanced <=512 windows with **100 normalized-pixel overlap**, followed by source-coordinate token ownership. Do not use legacy height-letterboxed CTC exports for this inspector route.
- Long-window output explicitly warns that it is merged greedy, even when the request selected R1; it does not claim ordinary concatenated logits or joint whole-line visual scores.

## 3. Decoding and language assets

`src/recognition/char_lm_beam.py` now includes the reviewed immutable/schema-v2 decoder implementation. The older claim that all patches are review-only is obsolete for this source module. Do not assume the separate legacy inspector was patched simply because the decoder was updated.

- Canonical decoding pools ASCII/full-width parenthesis probability mass before CTC collapse. Existing full-width decimal-digit normalization remains narrow; lookalike kanji/kana are not globally normalized.
- **Greedy:** collapse repeated frame labels and remove blank, using valid T.
- **Plain beam:** actual CTC prefix beam search with alpha0, distinct from greedy.
- **R1:** canonical greedy predicted length <=2 → keep greedy; otherwise forward HP1010 digit-neutral 4-gram beam, **alpha0.30 / beam5 / top-k6**. Routing uses the prediction, never ground-truth length.
- LM: `checkpoints/l2_v06/char_lm_4g_hp1010.json.gz`, schema2 `dig_unk_v2`; SHA-256 `e9b9a786926598c6aded0b16d78ba21a43b9309371829fad2c0ad993f3605bbd`.
- Immutable per-request configuration prevents the previous shared-LM mode mutation race. Incompatible LM schemas/modes are rejected. Digit-neutral tables cannot validly be tested as a separately trained raw-digit LM merely by toggling a flag.

**R1 is not a numeric-correction guarantee.** Prior validation found some monetary/numeric changes that damage initially correct values. Numeric protection in the trie stage preserves its decoder input; it cannot undo or guarantee against upstream OCR/LM mistakes. See [Char-LM validation](stage3_recognition/char_lm_validation.md).

## 4. Lexicon trie and translation lookup

### Assets and separation of responsibilities

The derived index has **11,740 unique tiered entries**: 646 curated core, 1,327 additional context phrases and 9,767 additional cleaned culinary entries. Compressed index is about199 KB; this is not its in-memory size. Index schema/provenance records source hashes.

- Core/context source: `outputs/recognition/training_runs/h4_k41_l2_v06_p5pct_pairs_ep04/payload/menu_lexicon.json`.
- Optional cleaned expansion: `data/processed/lexicon_cleaned_argon/jmdict_food_cleaned.json`.
- Derived index: `outputs/recognition/implementation/lexicon_trie_python_20261119/artifacts/lexicon_index_v1.json.gz`.
- Translation repository: **read-only SQLite** `data/processed/lexicon/culinary_menu.db`, linking term IDs and existing English/readings/metadata. Missing or unlinked records remain explicit; no translation/allergen claims are invented.

The raw ~45k term list and whole promotional menu titles were **not** imported indiscriminately. The Char-LM stores character-sequence statistics, whereas the trie stores explicit terms; neither is a substitute for the translation database. No runtime scraping or external LLM is called by the inspector.

### Search and segmentation

1. Preserve raw OCR, canonical greedy, selected decoder output and proposed edits separately, with Unicode code-point span mappings.
2. Protect contiguous numbers, currency/price expressions, counts/units, percentages and structured dates/times before fuzzy matching. Retain unknown text and original values.
3. Traverse a trie using Levenshtein DP rows with pruning. Return consumed source spans, edit operations, actual edit counts and heuristic costs. Insertions/deletions/repeated characters are supported.
4. Default edit policy, conservatively enforced against both query and candidate length:
   - One character: **exact only**.
   - Two characters: <=1 edit, suggestion only.
   - Three–five characters: <=1 edit.
   - Six or more: <=2 edits, suggestion only.
5. Select nonoverlapping segments with DP, explicit edit/boundary/fragmentation costs, a small source-tier prior and unknown fallback. Do not force every line into dictionary words or claim linguistic morpheme boundaries.
6. Enforce actual search/candidate budgets. Inputs beyond active lookup length retain an unprocessed suffix and warning; they are not silently truncated.

### Confusable categories and meaning of edits

`confusables.py` contains an immutable provenance-bearing catalog:

- **11 cross-script lookalike pairs**, including 口/ロ, 力/カ, 工/エ, 二/ニ and ー/一; default heuristic substitution cost0.45.
- **59 ordinary OCR-confusion pairs**, including シ/ツ, small/large kana and voicing-mark errors; default cost0.65.
- Other substitutions/insertions/deletions retain ordinary cost1. These costs are **engineering ranking heuristics, not probabilities**. Every actual substitution still counts as one hard edit. No zero-cost/transitive equivalence or semantic normalization is introduced.

Candidate classifications: `exact`, `visual_confusable_suggestion`, `ordinary_fuzzy_suggestion`. Mixed ordinary edits or insertions/deletions cannot receive the visual-only label. Isolated 口/ロ stays exact-only; valid kanji words are not globally rewritten.

Example: `特上口ース` segments into exact `特上` and a visual-confusable suggestion `口ース → ロース`. The latter has **Hard1 / Heuristic0.45**, not an exact match. Inspector shows any existing ロース translation under **Suggested Matches & Translations**, contingent on accepting the suggestion. Exact translations remain literal matches after the agreed canonical normalization.

### Visual ranking and output policy

For single-window logits, generate a bounded set of complete candidate lines **including unchanged OCR**. Score each with exact CTC forward probability over valid frames, then rank using explicit text score plus **0.25 × CTC log-probability difference**. OOV/infeasible candidates are marked unscorable. Whole-line evidence is not a per-character posterior. LM frequency is not added a second time as a hidden trie frequency score.

Keep text-DP suggestion and visually ranked candidate distinct. **`auto_corrected=false` always**. Text-only input has no visual evidence; multi-window input cannot currently be jointly rescored. Exact/suggested translations never silently alter source OCR or labels.

**Particle-context guard:** `particle_guard.py` recognizes a bounded set of menu action contexts, such as `焼きで食べる` and `炭火で焼く`, plus preparation phrases ending in `で`. It preserves probable particles and suppresses ordinary fuzzy edits in the associated clause from both DP and visual ranking. Genuine lookalike suggestions elsewhere remain eligible. Exact lexical matches veto word-internal particle guesses; `おでん` is not globally split at `で`. Suppressed candidates remain in inspection details with explicit reasons. This dependency-free heuristic is **not** morphological parsing or proof of grammatical correctness; ambiguous/unrecognized constructions can be missed. `protect_particles` is configurable per request and defaults on. Current cached benchmark cohorts contain no triggering contexts, so they do not establish this guard's generalization; targeted phrase/word and CTC-exclusion regressions cover its intended behavior.

### Current lookup implementation additions

The current source extends this historical inspector snapshot: trie_search.py performs an exact-match pass before budgeted fuzzy DFS so later exact hits are not starved by the fuzzy visit cap. particle_guard.py also recognizes の/と between adjacent exact multi-character terms while exact whole-word matches veto word-internal splitting. ReadOnlyTranslationRepo reads optional curated_menu_overrides and curated_phrase_components tables without opening a writable runtime connection.

curated_db_updater.py is a separate offline transactional tool: SQLite backup and SHA receipt precede writes, stable existing IDs are preserved, parameterized changes run atomically/idempotently, and versioned lexicon candidates remain distinct from automatic activation. Its existence does not make scraped/VLM terms reviewed or authorize runtime DB mutation.

## 5. Reusable implementation and inspection tool

| Location | Responsibility |
|---|---|
| `src/recognition/lexicon_lookup/contracts.py`, `normalization.py`, `protected_spans.py` | Request/result contracts, canonical/source offsets and protected spans |
| `index.py`, `trie_search.py`, `confusables.py` | Provenance-bearing index, bounded edit search and confusable catalog |
| `segmentation.py`, `ctc_scorer.py`, `translation_repo.py`, `pipeline.py` | Segmentation, visual probability/ranking, read-only translations and crop/text orchestration |
| `menu_pipeline.py`, `menu_jobs.py` | Full-menu detection/cropping/inference and bounded single-worker async jobs |
| `scripts/recognition/lexicon_lookup_cli.py` | Text/image CLI and index building |
| `src/recognition/menu_inspector.py` | Current PP-OCRv6 full-menu and crop inspection UI |
| `archive/yolo_legacy/scripts/recognition/serve_lexicon_inspector.py` | Archived YOLO full-menu/crop/text inspection UI, default localhost8772 |
| `archive/yolo_legacy/scripts/recognition/serve_l2_v02_inspector.py` | Older L2_v06-versus-L2_v05 comparison tool, separate port8765 |

Full-menu UI accepts JPEG/PNG/WebP, applies EXIF transpose and bounds encoded bytes/decoded pixels. HEIC is not enabled in the current decoder; convert it before upload. It displays the original photo with numbered SVG polygons, optional raw boxes, synchronized crop list and cached details. Selection does not rerun detection/OCR. Zoom/resize coordinates use the source-image viewBox.

Jobs expose submit/status/result/crop-detail/rerun/cancel endpoints under `/api/menu/jobs`. New settings generate a new job/config signature. Queue/resident limits, per-crop error isolation, progress reporting and flushed error tracebacks prevent an opaque all-or-nothing request. Review JSON contains menu/crop/config/asset provenance; accept/reject notes do not modify the source DB or labels. UI uses safe text DOM rendering, not dynamic HTML interpolation.

**Fixed post-launch bug:** merged fragment decisions contain nested source-ID groups. Provenance matching now traverses groups safely instead of hashing lists; a regression test covers overlapping fragments. This was an inspector adapter failure, not a model failure.

### Run locally

```powershell
# Run from the repository root; use a free port if another owned server is active.
.venv-recognition\Scripts\python.exe -u -m archive.yolo_legacy.scripts.recognition.serve_lexicon_inspector --host 127.0.0.1 --port 8772 --device cpu

# Pure text lookup; no detector or recognizer required.
.venv-recognition\Scripts\python.exe scripts/recognition/lexicon_lookup_cli.py --text "特上口ース 1,200円"

# Single crop through OCR, optional R1 and trie lookup.
.venv-recognition\Scripts\python.exe scripts/recognition/lexicon_lookup_cli.py --image <crop.png> --decoder beam4g_dn_r1
```

Launch commands are reproducible instructions, not a promise a previous background process is still live. Check `/api/health`. Current task logs and handover live under `outputs/recognition/implementation/lexicon_trie_python_20261119/`.

## 6. Validation and practical limits

Same saved canonical FP32 model predictions; CER percentages below. Trie results are **hypothetical if the ranked candidate were applied**, not automatic production corrections.

| Arm | val10:129 crops/10 menus | reused test5:62 crops/5 menus |
|---|---:|---:|
| Canonical greedy | 5.71%,107 exact | 7.84%,50 exact |
| Char-LM R1 | 3.62%,117 exact | 6.58%,53 exact |
| Greedy + text-only fuzzy replacement | 7.66%,98 exact | 9.72%,48 exact |
| Greedy + CTC/text-ranked candidate | 5.29%,110 exact | 7.84%,50 exact |
| R1 + CTC/text-ranked candidate | 3.48%,118 exact | 6.58%,53 exact |

No previously correct predictions were damaged by visual ranking on these two small development sets; this does **not** establish safety on new menus. test5 has been reused and contains only one vertical crop. Confusable category/cost refinement preserved measured output parity with the prior prototype rather than producing an extra accuracy gain.

- Protected-span input→suggestion invariance: val10 **62/62**, test5 **27/27**, digit probe **514/514**. This differs from ground-truth numeric accuracy: e.g. val10 remains59/61. Earlier decoder mistakes can persist.
- Exact lookup covers about63–65% of non-protected characters on the reported menu sets. The reported74–79% translation hit rate is **among matched exact segments**, not all menu text and not independently verified translation accuracy.
- Missing valid terms can be pulled toward unrelated neighbors. Blind fuzzy replacement is rejected by current evidence. On long512 clean, text-only fuzzy CER worsens **3.68% → 8.16%**; that cohort has no cached visual-ranking evaluation in the current report.
- Initial real full-menu smoke: **13 detections/crops,13 successful executions**, about1.46s total on desktop CPU. A later post-fix smoke completed13 crops in about1.01s. These demonstrate execution only, not OCR correctness or iPhone speed.
- Relevant recognition/decoder/HTTP/geometry tests and the nested-merge regression passed in local checks. Test counts change as cases are added; rerun the suite rather than treating a historical count as completeness proof.

Primary evidence: local `evaluation_report.json` (schema2), `full_menu_smoke_report.json`, `artifacts/confusable_catalog_v1.json` and `HANDOVER.md` under the implementation output root; tests in `tests/recognition/test_lexicon_lookup.py` and `test_full_menu_inspector.py`. Earlier Char-LM read-only validation lives in `outputs/recognition/validation/char_lm_20261119/` and `char_lm_followup_20261119/`.

## 7. Next work and approval boundaries

1. **User review first:** inspect real uploaded menus, record bad crops, missing terms, spurious suggestions, amounts and translation gaps using exported review JSON. Separate detector, recognizer, decoder and dictionary failures.
2. **Fresh blind confirmation:** obtain new photographed/printed-and-recaptured menu pages excluded from all tuning. Report menu-level CER/exact rates, short/vertical/price errors, suggestion precision/damage and stage timings. Reused test5 is insufficient for a correction gate.
3. **Reviewed lexicon expansion:** add missing culinary terms with source/review status and verified translation links. Cleaned menu title corpora can suggest candidates; Char-LM n-grams are not themselves word definitions. Offline TRAIN term/split/translation enrichment is implemented; a learned runtime linguistic slot-transition model remains future work.
4. **Long-line completion:** evaluate overlap seam ownership and repeated characters, then design joint LM/visual ranking without pretending independent window logits are one sequence.
5. **Stage4 integration:** continue the implemented Flutter/Core ML path under its [current plan](deployment/implementation_plan.md), preserving native tensor, valid-prefix, geometry and decoder contracts. Profile actual device compute placement/load/memory/page latency. Research PP/new-checkpoint changes require a compatible asset migration, not an automatic switch.
6. Keep automatic fuzzy correction **off** unless separately approved following independent evidence. Model registry promotion, retraining, bulk scraping and deployment require their own authorized tasks; updating this document performs none of them.

## 8. Related records

- [Current model status](stage3_recognition/current_status.md).
- [L2_v01–L2_v09 dataset/training summary](stage3_recognition/l2_v01_v09_dataset_training_summary.md).
- [Historical V60–V75 dataset/training summary](stage3_recognition/v60_v75_dataset_training_summary.md).
- [Char-LM validation](stage3_recognition/char_lm_validation.md).

Earlier scraping/decoder pilot measurements and proposed slot-transition architecture are historical research, not current runtime guarantees. Existing scraper modules remain separate data-preparation tools; website access/policies must be rechecked before any new collection task.
