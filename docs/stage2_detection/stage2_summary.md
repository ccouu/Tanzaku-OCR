# Stage 2 — current detector and historical training evidence

## Current Detector Status (2026-12-12)

### 1. MobileNetV4-Conv-Medium 2-Channel DBNet (`DBMobileNetV4ConvMedium`)
- **Implementation:** [src/detection/db_mobilenetv3.py](../../src/detection/db_mobilenetv3.py) · Interactive diagram: [detector_architecture.html](../../outputs/detection/db_mnv4_embed_head_l2_20261210/detector_architecture.html)
- **Architecture:** `MobileNetV4-Conv-Medium` backbone (`timm`, strides `4/8/16/32`) → `LightweightFPN` (`128 ch`) → `TwoChannelDBHead` (`P_h / P_v`, `T_h / T_v`, `B_h / B_v` @ `2×960×960`) → `decode_2ch_dbnet` (with optional `split_vertical_tail_horizontal_prices` and `split_merged_vertical_slabs`).
- **Pinned Core Candidate — `D_outer=4px` + All-169 Gold (`checkpoints/det_mnv4_med_douter4_all169/best_val_f1.pt`, SHA-256 `4133d55cc5f230ac...`):**
  - **Target Enhancement (`build_anisotropic_db_targets`):** Capped outward threshold border (`outer_scale_factor=0.7`, `max_outer_cross_px=4.0`, `max_outer_along_px=4.0` = 1× stride-4 FPN cell @960p), separate outward decay scale, and same-channel neighbor-interior guard so large/long boxes never swallow adjacent small prices (verified by `tests/detection/test_db_outer_cap.py`).
  - **Training Mix (Colab L4, `best_ep=2`, warm-started from All-86 DBNet):** `HW2 all 86 × 3` (`258`) + **new `Remaining R3–5 all 83` gold × 3** (`249`, `4,856` boxes) + `HW1 gold × 3` (`225`) + `HardSynth` (`400`) + `R5 replay` (`600`).
  - **Frozen `HW1_TEST` (`21` gold pages):** **`88.47%` F1** (`P 91.09%`, `R 86.00%`, **`Ori 99.42%`**) — up from `88.09%` (All-86) and `87.91%` (Phase 1).
  - **Frozen `R5_TEST` (`165` pages):** **`72.01%` F1** (`P 63.58%`, `R 83.02%`, **`Ori 99.79%`**) — **`+1.05 pp`** over All-86 (`70.96%`).
- **Previous Pinned All-86 Checkpoint (`checkpoints/det_mnv4_med_hw2_all86/best_val_f1.pt`, shipped in iOS `v1.17.0`):** `HW1_TEST = 88.09%`, `R5_TEST = 70.96%`.
- **Hard-Price Polish Checkpoint (`20261209/best_val_f1.pt`, SHA-256 `da20132c18a1fa00...`):** Val F1 `76.59% → 83.20%`, controlled stressors (`D4 Red338 8px`, `P4 Black 9px + TaxSub`, `C7 H-Prices`) `→ 100.0%`, real `37045053` H-prices `17 → 46`.

### 2. Level-2 `StrokeSimilarityEmbedHead` (Historical Research — Superseded by Recognizer `AuxSpatialStrokeHead`)
- **Finding (`v5 → v7`):** Full-page `480×480` embeddings (`EmbedHead v7` reached `REAL sep=9.08×`, `fg_fp=6.89%`) require `~9×` upsampling to `H=64` recognition strips, making the page-level `M(p)` channel too blurry for dense strokes (and unfreezing FPN neck without DBNet loss caused `-16.89 pp` DBNet F1 drift).
- **Resolution:** Kept DBNet pure 2-ch (`P/T` only, zero F1 drift) and moved pixel-level stroke/distractor supervision into the recognizer's own stride-4 feature map (`AuxSpatialStrokeHead`, `16.5K` params, `0.0 ms` mobile overhead when dropped).

### 3. Offline Cropping Default & Legacy YOLO11n-OBB
- Offline training cropping default is now our pinned **`MNv4-Med` 2-ch DBNet** (`checkpoints/det_mnv4_med_douter4_all169/best_val_f1.pt`, `>= 8` crops prefilter; `PP-OCRv6_small_det` remains explicit fallback). All **4,421** real R3–5 TRAIN menus (`~165K` verified crops) have been rebased off PP-OCRv6 onto `MNv4-Med` DBNet / human gold polygons.
- Legacy YOLO cropper default (archived under `archive/yolo_legacy/`) is V5all130, `outputs/detection/training/banana130_finetune_v5/yolo11n_menu_obb_banana130_best.pt`, SHA `0cab3e1205c964621fa7f9d7e9647262895a9009260a174e3bb99174d8d5bf99`. Its frozen snapshot `data/datasets/detection/banana130_v5/training_manifest.json` has 130 reviewed pages, 117 train / 13 val, mAP50–95 `0.929709`.

V3/V4 later-batch comparisons are retained below their own guides. Reviewed boxes began from detectorproposals, so greater IoU againstthem doesnotprove fewerclippedstrokes. Currentlinecropmerging/duplicatehandling lives in `archive/yolo_legacy/src/detection/line_crops.py` and [the pipeline guide](../data/yolo_crop_canvas_pipeline.md). Confirmed text-free proposals can be reviewed as background negatives; faint/unreadable text is not automatically blank.

Stage3 is implemented throughV76 withV77authorized. Current [recognitionstatus](../stage3_recognition/current_status.md) replaces the old statement that it has not started. OCRlabels fromVLM andhuman-reviewed detectorboxes are distinct evidence.

## Historical colab_v2 snapshot (2026-11-08)

The following records the earlier1213-page dataset and its then-current gaps. It is not the V5configuration or latestrecognizerstatus.

> Paths updated for the reorganized workspace. Historical artifact contents and provenance paths are retained.

# Stage 2 Summary — Japanese Menu Text Boundary Detection

Updated: 8 November 2026.

Stage 2 now includes consolidated images, automatic boundary proposals, manual
review tools, reviewed-only detector datasets, completed Colab training,
validation, and local inference on 100 fresh Tabelog photos. The best checkpoint
is saved locally. **The planned accuracy gates have not been met**, and manual
inspection of the fresh-photo predictions remains pending. Stage 3 has not started.

## Image consolidation and traceability

Copied all images from `data/processed/augmentation/run_500/`, `data/raw/tabelog_menus/`, and
`data/raw/tabelog_interiors/` into [data/annotations/menu_obb/images/](../../data/annotations/menu_obb/images).
Original files and metadata remain intact; copies were checksum-verified.

| Image role | Count |
| --- | ---: |
| Pages eligible for review | 1,585 |
| Existing CTC line crops, read-only references | 4,050 |
| Previews/contact sheets | 37 |
| Rejected/diagnostic references | 44 |
| Total | 5,716 |

The page collection contains 1,000 augmented menu/composite images, 385 active
Tabelog menu photos, and 200 interiors. The menu count differed from the earlier
Stage 1 summary's 400; no missing photos were invented or restored automatically.

[manifest.json](../../data/annotations/menu_obb/manifest.json) and
[provenance/](../../data/annotations/menu_obb/provenance) preserve stable IDs, original paths,
image/metadata hashes, dimensions, roles, and metadata snapshots. Source URLs,
restaurant IDs, source/background groups, augmentation transforms, and text
verification state remain traceable where supplied by Stage 1.

## Stage 2.1 — Initial box proposals

Implemented [predict_initial_boxes.py](../../archive/yolo_legacy/src/detection/predict_initial_boxes.py)
using local PP-OCRv4 DBNet ONNX detection through RapidOCR 1.4.4. All 5,716
images were processed, producing **34,454 candidate boxes**, including 29,786
on pages, with zero inference failures. No OCR transcription or LLM calls were used.

Proposals were exported as YOLO-OBB text and X-AnyLabeling JSON under
[predictions/](../../data/annotations/menu_obb/predictions). Initial heuristic classes were
horizontal, vertical, and price. Proposals were unreviewed and did not become
training labels automatically. See [prediction_report.json](../../data/annotations/menu_obb/prediction_report.json).

## Stage 2.2 — Manual review and two-class labels

Implemented the [local canvas editor](../../archive/yolo_legacy/src/detection/review/obb_review_ui.py)
at `http://localhost:7860`: draw, move, resize, rotate, change class, delete,
undo, and save-and-next. It validates geometry and image identity, detects stale
edits, requires confirmation for empty negatives, and separates reviewed labels
from predictions. X-AnyLabeling import is also implemented.

The user saved **1,213 reviewed page annotations**: 639 generated/augmented
pages, 374 real menus, and 200 interiors. All 372 unmarked pages and all
crop/reference records were excluded from training.

At the user's instruction, **2,940 reviewed price boxes** were reclassified:
2,114 horizontal and 826 vertical. Mean opposite-edge lengths define the marked
rectangle's local width and height; height greater than width becomes vertical,
otherwise horizontal. Existing horizontal/vertical assignments were retained.
Original changed labels were backed up under
`data/annotations/menu_obb/label_backups/before_price_relabel_20261108T002534Z/`.

| Final class ID | Label |
| --- | --- |
| 0 | dish_horizontal |
| 1 | dish_vertical |

Reviewed labels are in [labels/](../../data/annotations/menu_obb/labels). The original separate
price-class/price-association requirement was superseded. Detector labels do
not establish OCR transcription ground truth. See [stage2_review.md](stage2_review.md).

## Stage 2.3 — Dataset refinement and Colab training

The first reviewed-only snapshot used 971 train / 121 validation / 121 test
images. Its Colab session ended after the last recorded progress at epoch 52;
no checkpoint was retrieved. The cause was not confirmed.

The revised snapshot follows the requested source-specific ratios:

| Source | Training | Validation | Total |
| --- | ---: | ---: | ---: |
| Tabelog menus and interiors combined | 287 | 287 | 574 |
| Generated/augmented pages | 575 | 64 | 639 |
| Total | 862 | 351 | 1,213 |

Tabelog is exactly 1:1; generated images use the nearest whole-image 90/10
allocation. There is no separate test split in this run. The Tabelog breakdown
is 146 menus/141 interiors in training and 228 menus/59 interiors in validation;
the 1:1 quota applies to all Tabelog photos together.

Source menus, content groups, restaurants, reused backgrounds, and duplicate
hashes form 355 connected components, the largest with 212 images. An integer
allocation meets the quotas without breaking a component. Source-overlap checks
passed. No separate unreviewed Stage 1 synthetic images were added.

The snapshot is [data/datasets/detection/reviewed_v2/](../../data/datasets/detection/reviewed_v2).
Its archive SHA-256 is
`5153519ba9f1d15ae89e48467876541fd38350c390f1ffb4725060cd6fe80b4f`.

Training through Google Colab CLI (`colab`) on a Tesla T4 completed **100 epochs**
with `ultralytics==8.4.206` and these settings:

- YOLO11n-OBB; input 640; batch 16.
- AdamW, initial learning rate 0.001, cosine decay.
- Rotation ±15°, perspective 0.0005, mosaic 0.5.
- Horizontal/vertical mirroring disabled to preserve Japanese text.

The refined worker runs in the Jupyter kernel through `colab exec`. A local
chunked-transfer adapter and file-API monitor handle uploads and retrieval.
Complete best/last checkpoints are published at epoch 1, every five epochs,
and the final epoch, then downloaded and checksum-verified locally.
**Epoch 100 recovery checkpoints were retained.** Final results were retrieved,
and the Colab GPU was released.

Implementation: [prepare_training.py](../../archive/yolo_legacy/src/detection/prepare_training.py),
[train_yolo_obb.py](../../archive/yolo_legacy/src/detection/train_yolo_obb.py),
[colab_pipeline.py](../../archive/yolo_legacy/src/detection/colab_pipeline.py),
[colab_transfer.py](../../archive/yolo_legacy/src/detection/colab_transfer.py), and
[monitor_colab.py](../../archive/yolo_legacy/src/detection/monitor_colab.py).
A [Colab notebook](../../notebooks/stage2_detection/colab_stage2_yolo_obb.ipynb) provides reproducible
code. See [stage2_training_v2.md](stage2_training_v2.md) for commands/recovery;
[stage2_training.md](../history/stage2_training_v1.md) describes the earlier snapshot.

## Stage 2.4 — Evaluation and outstanding gates

Results below evaluate the **best checkpoint**, not simply the final epoch:

| Validation set | Images | Precision | Recall | mAP50 | mAP50–95 | Matched orientation accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All validation images | 351 | 0.7883 | 0.8094 | 0.8427 | 0.6521 | 97.19% |
| Real Tabelog photos | 287 | 0.7794 | 0.8040 | 0.8340 | 0.6379 | 97.08% |

The planned targets—mAP50 ≥0.90, mAP50–95 ≥0.75, orientation ≥98%—were
**not met**. Orientation accuracy is conditional on matched detections; misses
are not counted as correctly classified examples. Validation was used for model
selection, so these are not independent test-set accuracy estimates.

The verified model is
[checkpoints/yolo11n_menu_obb_best.pt](../../checkpoints/yolo11n_menu_obb_best.pt),
SHA-256 `853659a53572315238798842f81ffcbfada5dd2a23629a0844cedf29258169bd`.

[outputs/detection/training/colab_v2/](../../outputs/detection/training/colab_v2) contains the result
archive, configuration, logs, recovery checkpoints, and
[evaluation report](../../outputs/detection/training/colab_v2/evaluation_report.json).
The archive includes confusion matrices, prediction examples, and crop audit
samples. Character clipping still requires human inspection.

## Fresh local test photos and inspection handoff

Extended the Tabelog scraper with seeded restaurant/photo shuffling and existing
manifest exclusions. Downloaded **100 menu photos from 100 distinct Osaka
restaurants**, excluding existing dataset restaurant identities and image hashes.
Seed `20261108` shuffles candidates within visited listing pages; this is not a
uniform random sample of the whole site.

Script checks passed for decoding, dimensions, unique hashes/restaurants,
source sidecars, and collection completeness. No visual inspection tools were
used; the photos remain unreviewed and unlabelled. Originals and source metadata
are in [data/raw/tabelog_test_100/](../../data/raw/tabelog_test_100).

[test_local_photos.py](../../archive/yolo_legacy/src/detection/test_local_photos.py) ran the saved
checkpoint on CPU, input 640, confidence threshold 0.25:

| Result | Value |
| --- | ---: |
| Images processed | 100 |
| Predicted boxes | 4,980 |
| Horizontal / vertical boxes | 3,343 / 1,637 |
| Images with no detections | 2 |
| Development-set restaurant/image overlap | 0 / 0 |
| Mean / median / p95 prediction time | 44.42 / 32.44 / 51.41 ms |

Timing includes first-image warm-up and the local prediction call; it is not a
mobile or end-to-end OCR/translation measurement. **No accuracy score is
available without ground-truth annotations.** Predictions and run details are
in [outputs/detection/inference/tabelog_100/](../../outputs/detection/inference/tabelog_100).

All 100 copies with numbered oriented boxes are ready in
**[boxed_images/](../../outputs/detection/inference/tabelog_100/boxed_images)**.
Green is horizontal; blue is vertical. Box numbers follow JSON prediction order.
`index.json` links each copy to its original and predictions. Originals remain
unchanged. The user will perform inspection; its results are not yet recorded.

## Verification and remaining work

The recorded full regression run passed **66 tests** after the revised split
and recovery changes. A later scraper-only regression run passed **9 tests**,
including the large-exclusion-list case. These are separate recorded runs.
The consolidation/proposal integrity audit also passed.

Remaining work: inspect the fresh-photo overlays and crop samples, record
failure cases, and decide on further reviewed data or detector refinement to
address the unmet gates. Independent accuracy testing requires manual
annotations on the new photos. Their predictions must not be promoted to
verified training labels automatically. Stage 3 crop/transcription preparation
and recognizer training remain pending.
