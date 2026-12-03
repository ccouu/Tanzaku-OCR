# Stage 2 detection

**Future experiment cropping default (2026-11-24): [PP-OCRv6_small_det poly960](../data/ppocrv6_crop_canvas_pipeline.md).** Preserve YOLO models, code and old labels as explicit fallback. Running desktop/iPhone and legacy CLI behavior are unchanged; this is not a production deployment switch. V5 defaults mentioned below apply to the preserved YOLO route.

New experimental lineage: [SEG_L1_V01 curved-text segmentation](seg_l1_v01_curved_text_plan.md), authorized 2026-11-23. PP-OCRv5-led polygon auto-annotation, optional calibrated SAM 2.1 refinement, smooth line envelopes, YOLO11n-seg Colab training and curved-strip rectification. This branch does not replace the V5 OBB default until evaluation and explicit approval.

Legacy YOLO crop/contact-sheet default: **V5 all130** at `outputs/detection/training/banana130_finetune_v5/yolo11n_menu_obb_banana130_best.pt`,117train/13validationmenus. CombinedvalidationmAP50–95=0.929709; these are selection/development scores, not independent tests or proof of stroke-tightness. V3 remains a comparison/recall reference; root `checkpoints/yolo11n_menu_obb_best.pt` was not overwritten by the V5 candidate.

Use the [active PP crop guide](../data/ppocrv6_crop_canvas_pipeline.md) for new offline crops: OBB orientation, border/thin filters, clipped OBB rectification, DBNet-map splitting and Rule12. The [YOLO contact-sheet pipeline](../data/yolo_crop_canvas_pipeline.md) remains the explicit legacy detector route and source of shared packing/parsing helpers. Recognition now has separate old001–130 and new50menu collections; generated/parsedlabels remainprovisional,notautomaticallyhumanverified. Never merge collections by menu basename.

Original manualreview entrypoints remain:

```powershell
.\.venv-recognition\Scripts\python.exe -m archive.yolo_legacy.src.detection.review.obb_review_ui
.\.venv-recognition\Scripts\python.exe -m archive.yolo_legacy.src.detection.verify_stage2 --report outputs/reorganization/stage2_audit.json
```

Default review root `data/annotations/menu_obb/` is the original consolidated collection. Later banana batches have separate reviewed roots/snapshots; inspect the target run's training_manifest before editing, rather than assuming the default covers all130menus. Proposals are not reviewed annotations. Preserve frozen snapshots and use new preparation output directories.

[Summary and historical evidence](stage2_summary.md) · [Original review guide](stage2_review.md) · [Historical colab_v2 training](stage2_training_v2.md) · [First50 V3](banana50_latest_finetune.md) · [Second50 V4 comparison](banana51_100_finetune.md) · [Stage3 current status](../stage3_recognition/current_status.md).
