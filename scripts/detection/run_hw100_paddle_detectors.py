#!/usr/bin/env python3
"""Run PP-OCRv6_small_det (with our anisotropic split) and PP-OCRv5_server_det
on 100 sampled heavily handwritten Retty menus (.venv-ppocrv6).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from PIL import Image

from src.detection.seg_polygons import validate_polygon
from src.detection.seg_teacher import PaddleOCRDetAdapter

OUT_DIR = ROOT / "outputs/recognition/evaluation/ad_hoc/hw100_detector_benchmark_20261207"
SAMPLED_JSON = OUT_DIR / "sampled_100_hw_menus.json"


def _ori_from_pts(pts: np.ndarray) -> int:
    rect = cv2.minAreaRect(pts.astype(np.float32))
    box = cv2.boxPoints(rect)
    e1, e2 = box[1] - box[0], box[2] - box[1]
    l1, l2 = float(np.linalg.norm(e1)), float(np.linalg.norm(e2))
    if l1 > 1e-3 and l2 > 1e-3:
        bw, bh = (l1, l2) if (abs(float(e1[0])) / l1 >= abs(float(e2[0])) / l2) else (l2, l1)
    else:
        bw = max(1.0, float(pts[:, 0].max() - pts[:, 0].min()))
        bh = max(1.0, float(pts[:, 1].max() - pts[:, 1].min()))
    return 1 if (bw / max(1.0, bh)) < 0.85 else 0


def run_model(model_name: str, items: list[dict[str, Any]], *, aniso: bool) -> dict[str, Any]:
    adapter = PaddleOCRDetAdapter(
        model_name=model_name,
        use_official_defaults=True,
        box_type="poly",
        device="gpu:0",
        anisotropic_multiline_split=aniso,
    )
    adapter._ensure_loaded()
    # Warmup on first image
    _ = adapter.predict_page(items[0]["image_abs"])

    pages_out: dict[str, Any] = {}
    lats_ms: list[float] = []
    tot_boxes, tot_v, tot_h, tot_splits = 0, 0, 0, 0

    for idx, it in enumerate(items, 1):
        pid = it["page_id"]
        with Image.open(it["image_abs"]) as im:
            w_img, h_img = im.size
        t0 = time.perf_counter()
        pred = adapter.predict_page(it["image_abs"])
        lat = (time.perf_counter() - t0) * 1000.0
        lats_ms.append(lat)

        boxes = []
        v_cnt = 0
        for poly_raw, sc in zip(pred["raw_polygons"], pred["raw_scores"]):
            ok, pts, _ = validate_polygon(poly_raw, w_img, h_img, min_area_px=64.0)
            if not ok or pts is None:
                continue
            ori = _ori_from_pts(pts)
            v_cnt += ori
            boxes.append({
                "polygon": [[round(float(x), 1), round(float(y), 1)] for x, y in pts],
                "score": round(float(sc), 4),
                "is_vertical": bool(ori == 1),
            })
        h_cnt = len(boxes) - v_cnt
        tot_boxes += len(boxes)
        tot_v += v_cnt
        tot_h += h_cnt
        tot_splits += int(pred.get("anisotropic_splits", 0))
        pages_out[pid] = {
            "width": w_img,
            "height": h_img,
            "latency_ms": round(lat, 2),
            "box_count": len(boxes),
            "vertical_count": v_cnt,
            "horizontal_count": h_cnt,
            "anisotropic_splits": int(pred.get("anisotropic_splits", 0)),
            "boxes": boxes,
        }
        if idx % 25 == 0 or idx == len(items):
            print(f"[{model_name}] {idx}/{len(items)} | mean_lat={np.mean(lats_ms):.1f}ms | avg_boxes={tot_boxes/idx:.1f}", flush=True)

    return {
        "model": model_name,
        "anisotropic_multiline_split": aniso,
        "summary": {
            "pages": len(items),
            "total_boxes": tot_boxes,
            "avg_boxes_per_page": round(tot_boxes / max(1, len(items)), 2),
            "vertical_boxes": tot_v,
            "horizontal_boxes": tot_h,
            "anisotropic_splits": tot_splits,
            "mean_latency_ms": round(float(np.mean(lats_ms)), 2),
            "p95_latency_ms": round(float(np.percentile(lats_ms, 95)), 2),
        },
        "pages": pages_out,
    }


def main() -> int:
    items = json.loads(SAMPLED_JSON.read_text(encoding="utf-8"))
    res_v6 = run_model("PP-OCRv6_small_det", items, aniso=True)
    res_v5 = run_model("PP-OCRv5_server_det", items, aniso=False)
    out_path = OUT_DIR / "paddle_detectors_hw100.json"
    out_path.write_text(json.dumps({"ppocrv6_small": res_v6, "ppocrv5_server": res_v5}, ensure_ascii=False), encoding="utf-8")
    print("[SAVED]", out_path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
