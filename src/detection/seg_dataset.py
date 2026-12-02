"""YOLO11n-seg Dataset Exporter & Paired Image/Label Integrity Validator for `stage2_seg_l1_v01`."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
from typing import Any

import numpy as np

from src.detection.seg_polygons import validate_polygon
from src.detection.seg_teacher import SEG_CLASSES


def format_yolo_seg_line(class_id: int, pts: np.ndarray, img_w: int, img_h: int) -> str:
    """Format one validated polygon as a normalized YOLO-seg label line (`cls x1 y1 ... xN yN`)."""
    if class_id not in SEG_CLASSES:
        raise ValueError(f"Invalid class_id={class_id}")
    xs = np.clip(pts[:, 0] / float(img_w), 0.0, 1.0)
    ys = np.clip(pts[:, 1] / float(img_h), 0.0, 1.0)
    coords = " ".join(f"{x:.6f} {y:.6f}" for x, y in zip(xs, ys))
    return f"{class_id} {coords}"


def export_yolo_seg_dataset(
    records: list[dict[str, Any]],
    *,
    out_dir: Path,
    root: Path,
) -> dict[str, Any]:
    """Export validated pages into `out_dir/{images,labels}/{train,val,test}` + `dataset.yaml` + SHA audit."""
    out_dir = Path(out_dir).resolve()
    for sp in ("train", "val", "test"):
        (out_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)

    counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}
    instance_counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}
    class_counts: dict[int, int] = {0: 0, 1: 0}
    skipped_invalid_polys = 0
    paired_inventory: list[dict[str, Any]] = []

    for rec in records:
        sp = str(rec["split"])
        if sp not in counts:
            continue
        img_src = Path(rec["image_abs_path"])
        if not img_src.is_file():
            continue
        w, h = int(rec["width"]), int(rec["height"])
        label_lines: list[str] = []
        for inst in rec.get("instances", []):
            ok, pts, _ = validate_polygon(inst["fitted_polygon"], w, h)
            if not ok or pts is None:
                skipped_invalid_polys += 1
                continue
            cid = int(inst["class_id"])
            label_lines.append(format_yolo_seg_line(cid, pts, w, h))
            class_counts[cid] = class_counts.get(cid, 0) + 1

        # Never emit empty YOLO labels unless explicitly verified text-free
        if not label_lines and not bool(rec.get("verified_text_free", False)):
            continue

        stem = str(rec["export_stem"])
        dst_img = out_dir / "images" / sp / f"{stem}{img_src.suffix.lower()}"
        dst_lbl = out_dir / "labels" / sp / f"{stem}.txt"
        if not dst_img.is_file():
            shutil.copy2(img_src, dst_img)
        lbl_text = "\n".join(label_lines) + ("\n" if label_lines else "")
        dst_lbl.write_text(lbl_text, encoding="utf-8")

        counts[sp] += 1
        instance_counts[sp] += len(label_lines)
        paired_inventory.append(
            {
                "split": sp,
                "export_stem": stem,
                "image_rel": dst_img.relative_to(out_dir).as_posix(),
                "label_rel": dst_lbl.relative_to(out_dir).as_posix(),
                "num_instances": len(label_lines),
                "label_sha256": hashlib.sha256(lbl_text.encode("utf-8")).hexdigest(),
            }
        )

    yaml_text = (
        f"path: {out_dir.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: dish_horizontal\n"
        "  1: dish_vertical\n"
    )
    (out_dir / "dataset.yaml").write_text(yaml_text, encoding="utf-8")

    audit = {
        "out_dir": out_dir.as_posix(),
        "page_counts": counts,
        "instance_counts": instance_counts,
        "class_counts": {str(k): v for k, v in class_counts.items()},
        "skipped_invalid_polygons": skipped_invalid_polys,
        "paired_count": len(paired_inventory),
    }
    (out_dir / "dataset_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    (out_dir / "paired_inventory.json").write_text(json.dumps(paired_inventory, indent=2) + "\n", encoding="utf-8")
    return audit
