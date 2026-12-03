# PP-OCRv6 menu cropping and VLM labeling

**Required VLM token-saving policy (2026-11-26):** follow docs/data/vlm_token_efficiency.md. Use content/prompt/model/geometry/split-validated caches; deduplicate before paid calls (near-duplicates are review-only); transcribe numbered crop canvases once, then deduplicate accepted TRAIN text for image-free term extraction/splitting/translation; repair only unresolved crops; screen source pages coarsely and zoom only ambiguous cases. Keep exact source/crop provenance and frozen splits. Use the shared implementation, not ID-only cache reuse or whole-canvas reruns for a few missing slots.


**User decision, 2026-11-24:** `PP-OCRv6_small_det` is the selected detector for **future experiment cropping**, using polygon output for curved lines. YOLO models/code/annotations remain preserved as fallback and comparison. This is a documented experiment policy, not a claim that the existing YOLO CLIs, running desktop or installed iPhone have changed.

Follow the [required scraping-to-evaluation contract](automated_menu_collection_training_pipeline.md#required-scraping-to-evaluation-workflow-2026-11-26): at least7 images/restaurant, full-source VLM menu filtering, PP crop canvases for VLM labels/term extraction/splitting/translation, explicit CTC additions and Stage A when needed, required Char-LM/lexicon candidates, A100-to-L4 fallback and selected Retty evaluation.

## Selected profile: `ppocrv6_small_poly960_v1`

| Setting | Value |
|---|---|
| Detector | Official `PP-OCRv6_small_det` |
| Resize | Max side 960, `limit_type=max`, maximum-side safeguard 4000 |
| `thresh` / `box_thresh` | 0.20 / 0.45 |
| `unclip_ratio` | 1.4 |
| `max_candidates` | 3000 |
| `box_type` | `poly`, explicit override of released `quad` default |
| Score mode / dilation | `fast` / disabled |
| Morphological closing | OFF; the YOLO-mask 7x7 experiment is not a PP default |

The 1024 polygon profile is an explicit comparison option. Never call the selected polygon override unchanged official defaults. Pin the actual resolved runtime configuration, versions, preprocessing, precision and file hashes per run. The validated local environment was isolated `.venv-ppocrv6` (Paddle 3.3.1); do not upgrade the recognition environment in place.

Evaluated official assets (Apache-2.0):

- `inference.pdiparams`: SHA-256 `5043d4ccc8d63402ccea8feefcee4db57077431a873e78d2191836a178a492da`.
- `inference.json`: SHA-256 `89240f689a4a77aad75ef55a8df0a15c8e1d4980a327d17e58f24bbadde5aeab`.
- `inference.yml`: SHA-256 `193f435274bf9f0b5f71a929bbfbcf148282df7e633b34e7c373e8f44741b516`.
- [Official inference configuration](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_det/blob/main/inference.yml).

## Shared components and honest implementation boundary

- [`PaddleOCRDetAdapter`](../../src/detection/seg_teacher.py): instantiate with `model_name='PP-OCRv6_small_det'`, `use_official_defaults=True`, `box_type='poly'`; preserve raw polygons/scores and inspect resolved settings. Supports optional `anisotropic_multiline_split=True` (`cross_thresh=0.48`, `valley_thresh=0.45`), which hooks PaddleX `DBPostProcess` to capture the raw DBNet `prob_map` and split packed multi-line merges along the cross-axis only.
- [`ppocrv6_magazine_crops.py`](../../src/data/ppocrv6_magazine_crops.py): active PP-OCRv6 crop/canvas builder (`anisotropic_multiline_split=True`, OBB orientation `w/h < 0.85`, border-touch filter, ultra-thin long-strip filter, and `ppv6_crop_audit.json` counters).
- [`ppocrv6_eval.py`](../../src/detection/ppocrv6_eval.py): existing default/poly/1024 comparison evaluator, **not** a complete production crop/canvas CLI.
- [`seg_polygons.py`](../../src/detection/seg_polygons.py) contains curvature measurement, curved and OBB rectification, and anisotropic `prob_map` multiline splitting.
- [`crop_canvas.py`](../../src/data/crop_canvas.py) packs numbered crops, generates Rule 12 prompts, and exports transcriptions for either detector. [`ppocrv6_vlm_labeler.py`](../../src/data/ppocrv6_vlm_labeler.py) runs the strict slot and cache workflow for PP crops.
- [`source_page_screening.py`](../../src/data/source_page_screening.py) handles rotation screening and lossless normalization. [`run_retty_batch_ppv6_prep.py`](../../scripts/data/run_retty_batch_ppv6_prep.py) prepares the approved pages manifest used by the PP crop builder.

## 2026-11-27 Cropping, Orientation & VLM Prompt Implementation Updates

The following shared offline crop/prompt refinements are implemented (not a production-runtime deployment) and covered by `tests/test_ppocrv6_orientation_obb.py` (10/10 passing in `.venv-ppocrv6`) and `tests/data/test_source_page_screening.py` + `tests/detection/test_canvas_autolabeler.py` (52/52 passing):

1. **OBB Orientation Classification (`OBB w/h < 0.85` → vertical):**
   - `_orientation_by_fit_rect` in [`src/data/ppocrv6_magazine_crops.py`](../../src/data/ppocrv6_magazine_crops.py) now uses `cv2.minAreaRect` (taking the OBB edge closer to the x-axis as width and its perpendicular edge as height) instead of axis-aligned `min/max`, with `ratio < 0.85` classified as vertical (`1`), `ratio >= 1.3` as horizontal (`0`), and `[0.85, 1.3)` as near-square upright default (`0`).
   - Fixes tilted (`25–35°`) 2-character vertical strips whose axis-aligned bbox was inflated into horizontal, plus tiny DBNet-padded 2-character verticals. On held-out RettyB3/B4 (`3,814` crops), this rescued `43` `H→V` crops (`0` `V→H`), improving CER on flipped crops from `94.17% → 80.00%` (`-14.17 pp`) and exact match from `20.93% → 37.21%`.
2. **Edge-Touching Crop Filter (`max(3.0 px, 0.3%)` per axis):**
   - `_touches_image_border` in [`src/data/ppocrv6_magazine_crops.py`](../../src/data/ppocrv6_magazine_crops.py) skips unpadded raw polygons within `max(3.0, 0.003 * W)` of left/right or `max(3.0, 0.003 * H)` of top/bottom (`skipped_border_touch` in `ppv6_crop_audit.json`), eliminating frame-clipped crops and border merges (`27.6%` non-OK defect rate on RettyB4, 6× higher than interior crops) while preserving the `~93%` OK `3–10 px` interior ring.
3. **In-Bounds OBB Clipping in Rectification:**
   - `_obb_fallback_rectify` in [`src/detection/seg_polygons.py`](../../src/detection/seg_polygons.py) now clips expanded OBB corners to `[0, w_img - 1]` / `[0, h_img - 1]` before `cv2.warpPerspective(..., BORDER_REPLICATE)`, preventing replicated edge streaks from rotating onto the top edge of `ori=1` CTC strips.
4. **Ultra-Thin Long-Strip Filter (`short_side < 24 px AND long/short > 9.5`):**
   - `_is_ultra_thin_long_strip` in [`src/data/ppocrv6_magazine_crops.py`](../../src/data/ppocrv6_magazine_crops.py) skips tiny, extremely elongated fine-print strips (`skipped_ultra_thin_long` in `ppv6_crop_audit.json`) as a geometric quality heuristic. The 9.5 value is an aspect ratio, not a measured pixels-per-character threshold. Some <=512px candidates can also be rejected; survivors still need independent resolution/label eligibility checks.
5. **Anisotropic Cross-Axis DBNet `prob_map` Multi-Line Splitting:**
   - `split_packed_multiline_polygon` in [`src/detection/seg_polygons.py`](../../src/detection/seg_polygons.py) + `_ProbMapCapturingPostOp` in [`src/detection/seg_teacher.py`](../../src/detection/seg_teacher.py) (enabled in `ppocrv6_magazine_crops.py`, audited via `anisotropic_splits_total`) rectifies DBNet's raw `prob_map` along the OBB angle and applies a stricter cross-axis threshold (`cross_thresh=0.48`, `valley_thresh=0.45`, `min_valley_drop=0.15`, `min_subline_px=10.0`) only along the line-stacking axis, cutting weak bridges between packed horizontal rows or vertical columns while preserving wide spaces between words on the same line.
6. **Strict Certainty & Anti-Hallucination VLM Prompt (Rule 12):**
   - `build_vlm_prompt` in [`src/data/crop_canvas.py`](../../src/data/crop_canvas.py) includes Rule 12, instructing the VLM (`gemini-2.5-flash`) to mark `OK` only when every character is readable stroke-by-stroke with high certainty, to emit `UNCERTAIN` on blurry, heavily handwritten, or multi-line/cross-row crops, and never to hallucinate boilerplate Japanese menu phrases. Because `crop_contract` hashes `build_vlm_prompt`, future runs automatically pick up the stricter prompt.

The shared PP adapter and crop/canvas builder are connected. Retain explicit legacy YOLO selection; desktop/native PP integration and per-page probability-map observability remain separate work. Do not clone the pipeline, invent CLI flags or silently fall back when PP fails. This documentation update authorizes no new training, deployment, re-labeling or code migration by itself.

### Exact builder behavior, splitter limits and verification

The builder defaults to min_score=0.50, min_short_px=16, long side>=20px and polygon area>=64px², followed by thin/border rejection and AABB duplicate suppression at IoU>=0.75. The extra 0.50 crop score gate differs from DBPostProcess box_thresh=0.45. The stricter downstream TRAIN resolution gate remains independent.

Splitting is opt-in in PaddleOCRDetAdapter and enabled by the PP builder. Missing captured prob_map/original shape or no clear valley retains the unsplit polygon. Children are inverse-mapped slice quadrilaterals inheriting the parent proposal score, not independently scored curved contours. min_subline_px=10 uses rectified probability-map units, combined with min_subline_frac=0.20; profile_percentile=75. Current audit lacks a dedicated map-capture-success field, so zero splits does not prove the hook worked.

raw_detections_total counts adapter outputs after optional splitting; anisotropic_splits_total counts parent proposals split, not child count. Keep score/tiny/thin/border/duplicate rejection counters and H/V/split/long/curved counts. mean_det_latency_ms covers predict_page only.

Rechecked2026-11-27:10 crop test functions passed directly in .venv-ppocrv6 (pytest absent); source-screening/canvas/VLM-efficiency suites passed71 pytest tests in .venv-recognition. Offline fixtures do not certify every Paddle hook/version or establish fresh end-to-end accuracy.

## Ordered crop-to-label workflow

1. Pin human Keep/Exclude ledgers, original photos and restaurant/duplicate-group splits. Under the 2026-11-26 Retty multi-photo retrieval policy (`scripts/data/retty_scraper.py --min-photos-per-restaurant 7`), each accepted Retty restaurant contributes **at least 7** qualifying distinct menu photos; frozen 80/10/10 splits must remain strictly grouped by `restaurant_id` (and near-duplicate dHash clusters) so all photos from the same restaurant always share one split. EXIF-transpose for source VLM relevance/rotation screening, then losslessly correct confirmed CW page rotation. Preserve original SHA and coordinate maps. Native vertical writing does not imply a rotated photo.
2. Detect with the selected PP profile on corrected pixels; preserve source-resolution raw polygon, score, model/config hashes and source identity. Validate finite, simple, bounded geometry. PP regions are text proposals, not verified dish terms or reading-direction labels.
3. Record active PP _orientation_by_fit_rect evidence: OBB w/h<0.85 is vertical, >=1.3 horizontal, and the middle range defaults horizontal with an ambiguity reason. Review ambiguous short/curved cases. Legacy classify_line_orientation uses optional YOLO hints/PCA and is a separate path; disclose dependencies/latency if used. PP supplies no trained YOLO H/V class.
4. Deduplicate by polygon geometry; flag merged/crossing/partial lines. Preserve text cores and collision-bounded margins. YOLO's OBB overlap numbers cannot be applied blindly to curved polygons; implement the conservative minor-overlap intent with explicit polygon/local-normal measurements before accepting overlaps automatically.
5. Rectify straight regions via padded rotated rectangle/perspective warp; unwrap curves using paired boundaries with arc-length sampling. Preserve natural RGB background, reading direction, mapping and fallback reason. Do not confuse an enclosing rectangle/convex hull with curve unwrapping. Review curve-end clipping: the current sampler uses interior longitudinal slices, so full stroke containment is not guaranteed merely by calling it.
6. Save upright native `crops_display` for VLM canvases. Native vertical glyphs remain upright there; recognizer inputs receive exactly one CCW conversion with an explicit already-rectified marker. Recognition strips use proportional H64, right-only bucket padding and valid lengths. Width >512 uses overlap-100 windows, never height padding or whole-line squeezing. Training partial windows require correct partial targets; inference splitting is label-independent.
7. Reuse numbered canvases, prompts and strict slot bijection parser (`OK`, `TRUNCATED`, `NOISE`, `UNCERTAIN`). Describe “proposed text regions” rather than assume YOLO; PP can also detect background. Pixels override hints. Reuse labels only when crop pixels/geometry and identity genuinely match; changed crops require new cache keys/IDs and visual labeling.
8. Build append-only CTC vocabulary candidates from complete **TRAIN VLM labels**, before semantic term filtering. After visual transcription, obtain crop/span-linked VLM term extraction, semantic splitting and translations from deduplicated accepted TRAIN text only, without resending canvas images; build required versioned Char-LM and lexicon/translation candidates from accepted TRAIN results. Apply the shared new-character Stage A/B gate, preserve all heldouts and standing 5% verified blanks. A detector miss is not a verified blank. LM/trie/DB/registry activation remains separate.

## Distinct defaults and preservation

| Surface | Status |
|---|---|
| Offline experiment crop implementation | PP-OCRv6 small poly960 integrated; 2026-11-27 filters/orientation/splitting/Rule12 active |
| Collection first-round resolution/quality prefilter | Existing YOLO gate retained until separately adapted/calibrated |
| Legacy `build` and rotation re-detection CLI | Still YOLO; explicit PP integration required for a new PP crop run |
| Running desktop and installed iPhone | V5 OBB unchanged |
| V5 OBB and SEG_L1_V01 weights/code/annotations | Preserved; explicit fallback/research comparison |

The YOLO crop tooling and its historical compatibility code live in [`archive/yolo_legacy/`](../../archive/yolo_legacy/README.md). Historical checkpoints, labels, manifests, and Core ML bundles retain their original artifact paths. Use new versioned PP-derived directories for PP runs.

**2026-12-03 archive migration & verification boundary:** Active new-crop runs use `scripts/data/run_retty_batch_ppv6_prep.py` → `src.data.ppocrv6_magazine_crops` → `src/data/crop_canvas.py` → `src/data/ppocrv6_vlm_labeler.py`, and current menu inspection uses `src.recognition.menu_inspector`. Documented exceptions that still call `archive/yolo_legacy/` are the Retty provisional collection quality gate, the optional Tabelog YOLO quality gate, and frozen desktop/Core ML v1 tooling. PP-OCRv6 v2 export and `src.recognition.menu_inspector` import cleanly with legacy YOLO modules blocked. Verification evidence: `191` tests passed / `2` skipped, and a real Retty GPU smoke with YOLO imports blocked produced `52` crops in `3` canvases (the installed Paddle CPU backend failed at a oneDNN model operator, so run PP-OCRv6 cropping on GPU rather than claiming CPU smoke passed).

## Decision evidence and evaluation

- [240-page same-menu inspection](../../outputs/detection/experiments/stage2_seg_l1_v01/mask_closing_review/index.html).
- [Comparison report](../../outputs/detection/experiments/stage2_seg_l1_v01/mask_closing_review/report.json).
- [Resolved runtime/asset audit](../../outputs/detection/experiments/stage2_seg_l1_v01/mask_closing_review/ppocrv6_runtime_audit.json).

PPv6 polygon runs recorded approximately 57.40% matched-line **FP16 greedy** CER and 365/410 matched GT lines on the reused real-menu evaluation. This does not establish production accuracy; different matched subsets cannot be ranked by CER alone. Agreement with PPv5 is teacher agreement, not independent ground truth. More than four vertices does not establish real curvature.

Future evaluations pin common source pixels, recognition weights/vocab, actual precision/decoder and matching policy. Report missing/false detections, common-set and all-matched CER/exact, H/V, real curve/straight and full detection/postprocessing/rectification latency. Retain standing GenAI101–130 exposure disclosures and heldout-font synthetic short/medium/long resizing controls. Successful Paddle inference does not prove Core ML/iPhone readiness.
