#!/usr/bin/env python3
"""Run PP-OCRv5_server_det on all exported Rank-5 TRAIN pages (.venv-ppocrv6)."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
from paddleocr import TextDetection

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs/detection/r5_3teacher_fused_20261208"


def infer_ori(pts: list[list[float]]) -> int:
    arr = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    bw = float(arr[:, 0].max() - arr[:, 0].min())
    bh = float(arr[:, 1].max() - arr[:, 1].min())
    return 1 if bh > bw * 1.15 else 0


def main() -> None:
    pages = json.loads((OUT_DIR / "r5_train_ppv6_base.json").read_text(encoding="utf-8"))
    out_path = OUT_DIR / "r5_train_ppv5_server.json"
    det = TextDetection(model_name="PP-OCRv5_server_det", device="gpu:0")
    results = {}
    t0 = time.perf_counter()
    for i, rec in enumerate(pages, 1):
        pid = rec["page_id"]
        res = list(det.predict(rec["image_abs"]))
        boxes = []
        if res:
            r0 = res[0]
            polys = r0.get("dt_polys") if isinstance(r0, dict) else getattr(r0, "dt_polys", [])
            scores = r0.get("dt_scores") if isinstance(r0, dict) else getattr(r0, "dt_scores", [])
            if polys is not None:
                if scores is None:
                    scores = [1.0] * len(polys)
                for poly, sc in zip(polys, scores):
                    pts = [[round(float(x), 1), round(float(y), 1)] for x, y in np.asarray(poly).reshape(-1, 2)]
                    if len(pts) >= 3:
                        boxes.append({"points": pts, "score": round(float(sc), 4), "orientation_flag": infer_ori(pts)})
        results[pid] = boxes
        if i % 250 == 0 or i == len(pages):
            el = time.perf_counter() - t0
            print(f"[PP-OCRv5_server] {i}/{len(pages)} | {el:.1f}s ({el*1000/i:.1f} ms/pg)", flush=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
