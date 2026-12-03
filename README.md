# Japanese menu OCR and translation

A staged pipeline for handwritten Japanese menu detection, recognition, and mobile translation.

| Stage | Current state |
| --- | --- |
| 1 — Data preparation | Lexicon, synthetic datasets, photo collection and augmentation delivered; reviewed real text crops and hybrid assembly pending. |
| 2 — Text detection | Reviewed annotations and YOLO11n-OBB training delivered; accuracy gates unmet and fresh-photo inspection pending. |
| 3 — Recognition | The [recognition registry](src/recognition/current_model.json) identifies the promoted model. Inspector and iOS recipes pin their own candidates. |
| 4 — Mobile app | Flutter UI + iPhone Core ML foundation and Windows demo authorized; shutter-triggered full-menu processing. See Stage4 docs for actual implementation/verification status. |

Use Python 3.12. Stage 1 dependencies are in `requirements-stage1.txt`; Stage 2 local proposal dependencies are in `requirements-stage2.txt`. Colab training pins its own Ultralytics version; see the training guide. Existing `python -m scripts...` commands remain supported.

```powershell
python -m pytest -q
python -m archive.yolo_legacy.src.detection.review.obb_review_ui
```

The archived YOLO review editor opens at http://localhost:7860. For new menu crops, use the PP-OCRv6 route. [PP-OCRv6 crop and canvas pipeline](docs/data/ppocrv6_crop_canvas_pipeline.md)

| Location | Purpose |
| --- | --- |
| `src/common/`, `src/data/`, `src/detection/` | Shared utilities, data preparation and reusable detector workflows |
| `scripts/` | Command entrypoints and compatibility wrappers |
| `data/raw/`, `data/resources/` | Source assets, provenance, retained API ledger and fonts |
| `data/processed/` | Shared lexicon, synthetic base bundle and named augmentation runs |
| `data/annotations/menu_obb/` | Review images, proposals, reviewed labels, provenance and backups |
| `data/datasets/detection/` | Frozen reviewed v1/v2 training snapshots and archives |
| `outputs/detection/` | Training runs, recovery files, evaluation and inference outputs |
| `src/recognition/`, `docs/stage3_recognition/` | Shared recognition pipeline, experiment history and core candidate pointer |
| `outputs/recognition/training_runs/` | Per-run recipes, metrics, checkpoints and evaluations |
| `outputs/recognition/evaluation/` | Standalone evaluations, with one-off studies in `ad_hoc/` |
| `outputs/recognition/curation/`, `outputs/recognition/inspection/` | Data curation runs and crop or failure reviews |
| `src/deployment/`, `scripts/deployment/`, `docs/deployment/` | Core ML exports, desktop backend, release tooling and app runbooks |
| `outputs/deployment/` | Generated Core ML packages, parity reports and IPA artifacts |
| `archive/stage3_legacy_20261111/` | Superseded Stage3 experiments, code, docs and data; reversible move manifest |
| `archive/yolo_legacy/` | YOLO crop builders, detector training and review tooling, and frozen compatibility code |
| `checkpoints/` | Selected detector weights and model provenance |
| `.cache/` | Local test scratch and runtime settings |

[Workflow](WORKFLOW.md) · [Overview and handoffs](docs/overview.md) · [Stage 1 guide](docs/stage1_data/README.md) · [Stage 2 guide](docs/stage2_detection/README.md) · [Stage 3 guide](docs/stage3_recognition/README.md) · [Refactoring plan](docs/project_refactoring_plan.md)

Generated menu prompt text and detector proposals are unverified. Reviewed detector boxes do not establish OCR transcription ground truth. Source notices and licensing metadata remain with their assets.

Archived reports and published release bundles can contain earlier directory names. The workspace path map lists the canonical locations, and the recognition launchers use it when reading local recipes. [Workspace path map](workspace_paths.json)

[Core experiment candidate](docs/stage3_recognition/preferred_checkpoint.md) · [Deployment requirements](docs/deployment/user_requirements.md) · [Deployment plan](docs/deployment/implementation_plan.md)

## Repository contents

This repository contains source, notebooks, selected experiment scripts and
written reports. Datasets, generated images, dictionary databases, curated
training-label files, checkpoints, logs, local environments and the historical
archive remain local and are excluded from Git. Running training or data-backed
evaluations requires restoring the separately managed assets at the documented
paths. Image galleries linked from reports also require those generated assets.

Active training uses the [unified recognition pipeline](docs/stage3_recognition/unified_training_pipeline.md). Historical V29–V31 pilot
scripts are tracked under `outputs/recognition/`; generated output from those
scripts remains ignored. See the [V31 curated-term analysis](outputs/recognition/pilots/v31_curated_short_2000/analysis.md)
and [single-character decoder analysis](outputs/recognition/evaluation/v31_onechar_blank_decoders/analysis.md).
The decoder fallback is an evaluated candidate and has not been installed in
the production recognition path.
