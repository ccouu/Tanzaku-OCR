#!/usr/bin/env python3
"""Run YomiToku (dbnetv2_1) on all exported Rank-5 TRAIN pages, then fuse
PP-OCRv6 + PP-OCRv5_server + YomiToku (>=2 consensus Positive, 1/3 + conflicts Masked).
Run with: .venv-recognition/Scripts/python.exe
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from yomitoku import TextDetector

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detection.teacher_fusion import fuse_page

OUT_DIR = ROOT / "outputs/detection/r5_3teacher_fused_20261208"


def infer_ori(pts: list[list[float]]) -> int:
    arr = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    bw = float(arr[:, 0].max() - arr[:, 0].min())
    bh = float(arr[:, 1].max() - arr[:, 1].min())
    return 1 if bh > bw * 1.15 else 0


def main() -> None:
    pages = json.loads((OUT_DIR / "r5_train_ppv6_base.json").read_text(encoding="utf-8"))
    v5_map = json.loads((OUT_DIR / "r5_train_ppv5_server.json").read_text(encoding="utf-8"))
    ym_path = OUT_DIR / "r5_train_yomitoku.json"

    if ym_path.is_file():
        ym_map = json.loads(ym_path.read_text(encoding="utf-8"))
        print(f"[YomiToku] Reusing cached {len(ym_map)} pages from {ym_path}", flush=True)
    else:
        det = TextDetector(model_name="dbnetv2_1", device="cuda", visualize=False)
        ym_map = {}
        t0 = time.perf_counter()
        for i, rec in enumerate(pages, 1):
            pid = rec["page_id"]
            img = cv2.imdecode(np.fromfile(rec["image_abs"], dtype=np.uint8), cv2.IMREAD_COLOR)
            res, _ = det(img)
            boxes = []
            for quad, sc in zip(res.points, res.scores):
                pts = [[round(float(x), 1), round(float(y), 1)] for x, y in np.asarray(quad).reshape(-1, 2)]
                if len(pts) >= 3:
                    boxes.append({"points": pts, "score": round(float(sc), 4), "orientation_flag": infer_ori(pts)})
            ym_map[pid] = boxes
            if i % 250 == 0 or i == len(pages):
                el = time.perf_counter() - t0
                print(f"[YomiToku] {i}/{len(pages)} | {el:.1f}s ({el*1000/i:.1f} ms/pg)", flush=True)
        ym_path.write_text(json.dumps(ym_map, ensure_ascii=False), encoding="utf-8")
        print(f"Saved {ym_path}", flush=True)

    # Fuse all 3 teachers: >=2 consensus -> ignore=False (Positive); 1/3 + conflicts -> ignore=True (loss_mask=0)
    t1 = time.perf_counter()
    fused_pages = []
    tot_pos3 = tot_pos2 = tot_split = tot_mask1 = tot_maskc = 0
    for i, rec in enumerate(pages, 1):
        pid = rec["page_id"]
        v6_b = [
            {"points": p["points"], "orientation_flag": int(p.get("orientation_flag", 0)), "score": 1.0}
            for p in rec["polygons"]
        ]
        f = fuse_page({"v6": v6_b, "v5": v5_map.get(pid, []), "ym": ym_map.get(pid, [])})
        c = f["counts"]
        tot_pos3 += c["pos_3of3"]
        tot_pos2 += c["pos_2of3"]
        tot_split += c["split_rescues"]
        tot_mask1 += c["mask_1of3"]
        tot_maskc += c["mask_conflict"]

        polys = []
        for b in f["pos_3of3"] + f["pos_2of3"]:
            polys.append({"points": b["points"], "orientation_flag": int(b["orientation_flag"]), "ignore": False})
        for b in f["mask_1of3"] + f["mask_conflict"]:
            polys.append({"points": b["points"], "orientation_flag": int(b["orientation_flag"]), "ignore": True})

        if polys:
            fused_pages.append({
                "page_id": pid,
                "image_abs": rec["image_abs"],
                "split": "train",
                "hw": bool(rec.get("hw", False)),
                "gold": False,
                "polygons": polys,
            })
        if i % 500 == 0 or i == len(pages):
            print(f"[FUSE] {i}/{len(pages)} | pos3={tot_pos3} pos2={tot_pos2} (splits={tot_split}) | mask1={tot_mask1} mask_conf={tot_maskc} ({time.perf_counter()-t1:.1f}s)", flush=True)

    out_fused = OUT_DIR / "r5_train_3teacher_fused.json"
    out_fused.write_text(json.dumps(fused_pages, ensure_ascii=False), encoding="utf-8")
    summary = {
        "pages": len(fused_pages),
        "pos_3of3": tot_pos3,
        "pos_2of3": tot_pos2,
        "pos_total": tot_pos3 + tot_pos2,
        "split_rescues": tot_split,
        "mask_1of3": tot_mask1,
        "mask_conflict": tot_maskc,
        "mask_total": tot_mask1 + tot_maskc,
    }
    (OUT_DIR / "r5_3teacher_fusion_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Saved {out_fused}\nSummary: {summary}", flush=True)


if __name__ == "__main__":
    main()
