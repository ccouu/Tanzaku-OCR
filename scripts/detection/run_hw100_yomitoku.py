#!/usr/bin/env python3
"""Run YomiToku (Japanese-native DBNetv2) TextDetector on 100 sampled heavily handwritten Retty menus."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np
from yomitoku import TextDetector

ROOT = Path(__file__).resolve().parents[2]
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


def _extract_polys_and_scores(res: Any) -> tuple[list[list[list[float]]], list[float]]:
    if isinstance(res, tuple):
        res = res[0]
    raw_polys = getattr(res, "quads", None) or getattr(res, "points", None) or []
    raw_scores = getattr(res, "scores", None) or [1.0] * len(raw_polys)
    polys, scores = [], []
    for poly, sc in zip(raw_polys, raw_scores):
        arr = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
        if len(arr) < 3 or not np.all(np.isfinite(arr)):
            continue
        polys.append([[round(float(x), 1), round(float(y), 1)] for x, y in arr])
        scores.append(round(float(sc), 4))
    return polys, scores


def main() -> int:
    items = json.loads(SAMPLED_JSON.read_text(encoding="utf-8"))
    detector = TextDetector(device="cuda", visualize=False, from_pretrained=True)

    # Warmup
    img0 = cv2.imdecode(np.fromfile(items[0]["image_abs"], dtype=np.uint8), cv2.IMREAD_COLOR)
    _ = detector(img0)

    pages_out: dict[str, Any] = {}
    lats_ms: list[float] = []
    tot_boxes, tot_v, tot_h = 0, 0, 0

    for idx, it in enumerate(items, 1):
        pid = it["page_id"]
        bgr = cv2.imdecode(np.fromfile(it["image_abs"], dtype=np.uint8), cv2.IMREAD_COLOR)
        h_img, w_img = bgr.shape[:2]
        t0 = time.perf_counter()
        res = detector(bgr)
        lat = (time.perf_counter() - t0) * 1000.0
        lats_ms.append(lat)

        polys, scores = _extract_polys_and_scores(res)
        boxes = []
        v_cnt = 0
        for poly, sc in zip(polys, scores):
            ori = _ori_from_pts(np.asarray(poly, dtype=np.float32))
            v_cnt += ori
            boxes.append({"polygon": poly, "score": sc, "is_vertical": bool(ori == 1)})
        h_cnt = len(boxes) - v_cnt
        tot_boxes += len(boxes)
        tot_v += v_cnt
        tot_h += h_cnt
        pages_out[pid] = {
            "width": w_img,
            "height": h_img,
            "latency_ms": round(lat, 2),
            "box_count": len(boxes),
            "vertical_count": v_cnt,
            "horizontal_count": h_cnt,
            "boxes": boxes,
        }
        if idx % 25 == 0 or idx == len(items):
            print(f"[YomiToku] {idx}/{len(items)} | mean_lat={np.mean(lats_ms):.1f}ms | avg_boxes={tot_boxes/idx:.1f}", flush=True)

    out = {
        "model": "YomiToku (dbnetv2_1)",
        "summary": {
            "pages": len(items),
            "total_boxes": tot_boxes,
            "avg_boxes_per_page": round(tot_boxes / max(1, len(items)), 2),
            "vertical_boxes": tot_v,
            "horizontal_boxes": tot_h,
            "mean_latency_ms": round(float(np.mean(lats_ms)), 2),
            "p95_latency_ms": round(float(np.percentile(lats_ms, 95)), 2),
        },
        "pages": pages_out,
    }
    out_path = OUT_DIR / "yomitoku_hw100.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print("[SAVED]", out_path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
