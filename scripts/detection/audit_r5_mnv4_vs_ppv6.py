#!/usr/bin/env python3
"""Run 3-Teacher DBMobileNetV4ConvMedium @960 across ALL Rank-5 menus and compare
against saved PP-OCRv6_small_det polygons to report:
  1. New crops that PP-OCRv6 missed (IoU < 0.30 with all PP-OCRv6 boxes)
  2. Conflicted crops (0.30 <= IoU < 0.70, or merge/split, or H/V orientation conflict)
  3. Agreed crops (IoU >= 0.70 and same orientation)
Does NOT call VLM — saves structured audit JSON + candidate crop list for user review first.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np
from shapely.geometry import Polygon as ShapelyPolygon
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detection.db_mobilenetv3 import DBMobileNetV4ConvMedium, decode_2ch_dbnet
from scripts.detection.train_db_mobilenetv3_r5 import aabb, iou_aabb, load_r5_dataset, preprocess_letterbox_rgb

CKPT = ROOT / "outputs/detection/db_mnv4_medium_960_3teacher_15ep_20261208/best_val_f1.pt"
OUT_DIR = ROOT / "outputs/detection/r5_mnv4_vs_ppv6_audit_20261208"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _to_poly(pts: list[list[float]]) -> tuple[ShapelyPolygon | None, float]:
    if len(pts) < 3:
        return None, 0.0
    try:
        poly = ShapelyPolygon(pts)
        if not poly.is_valid:
            poly = poly.buffer(0)
        area = float(poly.area)
        if area <= 1.0:
            return None, 0.0
        return poly, area
    except Exception:
        return None, 0.0


@torch.inference_mode()
def main() -> None:
    t0 = time.perf_counter()
    tr, va, te = load_r5_dataset(allowed_ratings={"5"})
    all_r5 = tr + va + te
    print(f"[DATA] Total Rank-5 pages: {len(all_r5)} (train={len(tr)}, val={len(va)}, test={len(te)})", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DBMobileNetV4ConvMedium(pretrained=False, inner_ch=128, out_ch=2).to(dev).eval()
    model.load_state_dict(torch.load(CKPT, map_location=dev, weights_only=False)["model_state_dict"])

    totals = {
        "pages": len(all_r5),
        "mnv4_total_boxes": 0,
        "ppv6_total_boxes": 0,
        "agreed_clean": 0,
        "missed_by_ppv6": 0,
        "conflicted_total": 0,
        "conflict_iou_30_70": 0,
        "conflict_split_vs_merge": 0,
        "conflict_orientation": 0,
        "by_split": {},
    }
    split_counts: dict[str, dict[str, int]] = {}
    new_candidates: list[dict[str, Any]] = []
    conflict_candidates: list[dict[str, Any]] = []
    agreed_by_page: dict[str, list[dict[str, Any]]] = {}

    for idx, rec in enumerate(all_r5, 1):
        pid = rec["page_id"]
        sp = rec.get("split", "train")
        sc = split_counts.setdefault(sp, {"pages": 0, "mnv4": 0, "ppv6": 0, "agreed": 0, "missed_by_ppv6": 0, "conflicted": 0})
        sc["pages"] += 1

        bgr = cv2.imdecode(np.fromfile(rec["image_abs"], dtype=np.uint8), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        src_h, src_w = rgb.shape[:2]
        x_np, new_w, new_h, _ = preprocess_letterbox_rgb(rgb, 960)
        x = torch.from_numpy(x_np[None]).to(dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            prob = model(x)["prob"][0].float().cpu().numpy()
        preds = decode_2ch_dbnet(prob, src_w, src_h, new_w, new_h, thresh=0.22, box_thresh=0.45, unclip_cross=2.10, unclip_along=1.10)

        pp_boxes = rec["polygons"]
        pp_bbs = [aabb(p["points"]) for p in pp_boxes]
        pp_polys = [_to_poly(p["points"]) for p in pp_boxes]
        totals["mnv4_total_boxes"] += len(preds)
        totals["ppv6_total_boxes"] += len(pp_boxes)
        sc["mnv4"] += len(preds)
        sc["ppv6"] += len(pp_boxes)
        page_agreed: list[dict[str, Any]] = []

        for bi, pr in enumerate(preds):
            pb = aabb(pr["polygon"])
            p_poly, p_area = _to_poly(pr["polygon"])
            best_iou = 0.0
            best_j = -1
            max_cov_by_pp = 0.0
            pp_covered_count = 0

            if p_poly is not None:
                for j, gb in enumerate(pp_bbs):
                    if gb[2] <= pb[0] or pb[2] <= gb[0] or gb[3] <= pb[1] or pb[3] <= gb[1]:
                        continue
                    g_poly, g_area = pp_polys[j]
                    if g_poly is None:
                        continue
                    inter = float(p_poly.intersection(g_poly).area)
                    if inter <= 0.0:
                        continue
                    union = max(1.0, p_area + g_area - inter)
                    v = inter / union
                    if v > best_iou:
                        best_iou = v
                        best_j = j
                    cov_by_pp = inter / p_area
                    if cov_by_pp > max_cov_by_pp:
                        max_cov_by_pp = cov_by_pp
                    if (inter / g_area) >= 0.45:
                        pp_covered_count += 1

            if best_iou < 0.30 and max_cov_by_pp < 0.50:
                totals["missed_by_ppv6"] += 1
                sc["missed_by_ppv6"] += 1
                new_candidates.append({
                    "page_id": pid,
                    "split": sp,
                    "hw": bool(rec.get("hw", False)),
                    "box_idx": bi,
                    "score": pr["score"],
                    "orientation_flag": pr["orientation_flag"],
                    "polygon": pr["polygon"],
                })
            else:
                pp_ori = int(pp_boxes[best_j]["orientation_flag"]) if best_j >= 0 else pr["orientation_flag"]
                is_ori_conf = (best_j >= 0) and (int(pr["orientation_flag"]) != pp_ori)
                if best_iou >= 0.70 and not is_ori_conf:
                    totals["agreed_clean"] += 1
                    sc["agreed"] += 1
                    page_agreed.append({
                        "box_idx": bi,
                        "score": pr["score"],
                        "orientation_flag": pr["orientation_flag"],
                        "best_iou": round(best_iou, 3),
                        "polygon": pr["polygon"],
                    })
                else:
                    is_split_merge = (pp_covered_count >= 2) or (best_iou < 0.55 and max_cov_by_pp >= 0.60)
                    totals["conflicted_total"] += 1
                    sc["conflicted"] += 1
                    if is_ori_conf:
                        totals["conflict_orientation"] += 1
                        ctype = "orientation_conflict"
                    elif is_split_merge:
                        totals["conflict_split_vs_merge"] += 1
                        ctype = "split_vs_merge"
                    else:
                        totals["conflict_iou_30_70"] += 1
                        ctype = "boundary_iou_30_70"
                    conflict_candidates.append({
                        "page_id": pid,
                        "split": sp,
                        "hw": bool(rec.get("hw", False)),
                        "box_idx": bi,
                        "conflict_type": ctype,
                        "best_iou": round(best_iou, 3),
                        "score": pr["score"],
                        "orientation_flag": pr["orientation_flag"],
                        "polygon": pr["polygon"],
                    })

        if page_agreed:
            agreed_by_page[pid] = page_agreed

        if idx % 400 == 0 or idx == len(all_r5):
            print(
                f"[AUDIT] {idx}/{len(all_r5)} | mnv4={totals['mnv4_total_boxes']} ppv6={totals['ppv6_total_boxes']} | "
                f"agreed={totals['agreed_clean']} | missed_by_ppv6={totals['missed_by_ppv6']} | conflicted={totals['conflicted_total']}",
                flush=True,
            )

    totals["by_split"] = split_counts
    totals["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    (OUT_DIR / "r5_audit_summary.json").write_text(json.dumps(totals, indent=2) + "\n", encoding="utf-8")
    (OUT_DIR / "r5_missed_by_ppv6_candidates.json").write_text(json.dumps(new_candidates, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "r5_conflicted_candidates.json").write_text(json.dumps(conflict_candidates, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "r5_agreed_by_page.json").write_text(json.dumps(agreed_by_page, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Saved audit to {OUT_DIR / 'r5_audit_summary.json'} ({totals['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
