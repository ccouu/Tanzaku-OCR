# Archived YOLO crop tooling

This tree contains the retired YOLO crop builders, Stage 2 training and review commands, segmentation comparisons, and the former menu inspectors. The source and command paths mirror their original folders.

Run historical commands from the repository root using their archived module path, for example `python -m archive.yolo_legacy.scripts.yolo_crop_canvas_pipeline --help`. The optional Tabelog quality gate, the Retty provisional collection gate, and frozen desktop/Core ML v1 tools still use archived code for their original contracts. Their historical weights and manifests stay at the original artifact paths.

New training crops and current menu inspection use PP-OCRv6. The detector-independent source screening, canvas, and labeling helpers live under `src/data/`. [PP-OCRv6 runbook](../../docs/data/ppocrv6_crop_canvas_pipeline.md)
