#!/usr/bin/env python3
"""Prototype 3-Teacher Fusion (PP-OCRv6_small + PP-OCRv5_server + YomiToku)
comparing:
  1. Low-Thresh 3-Tier Consensus + loss_mask (Recommended: 3/3 + 2/3 Pos, 1/3 + conflicts Masked)
  2. Low-Thresh Strict 3-of-3 Only (User proposal: only unanimous 3/3 boxes kept)
  3. Default-Thresh 3-Tier Consensus + loss_mask (baseline comparison)
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = ROOT / "outputs/recognition/evaluation/ad_hoc/hw100_detector_benchmark_20261207"
OUT_DIR = ROOT / "outputs/recognition/evaluation/ad_hoc/hw100_3teacher_fusion_20261207"

TEACHERS = ("v6", "v5", "ym")


def _poly_meta(pts: list[list[float]], teacher: str, idx: int, ori: int, score: float) -> dict[str, Any]:
    arr = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    x0, y0 = float(arr[:, 0].min()), float(arr[:, 1].min())
    x1, y1 = float(arr[:, 0].max()), float(arr[:, 1].max())
    area = max(1.0, float(cv2.contourArea(arr)))
    w, h = max(1.0, x1 - x0), max(1.0, y1 - y0)
    near_square = 0.72 <= (w / h) <= 1.38
    return {
        "teacher": teacher,
        "idx": idx,
        "pts": arr,
        "points": [[round(float(x), 1), round(float(y), 1)] for x, y in arr],
        "bbox": (x0, y0, x1, y1),
        "area": area,
        "ori": int(ori),
        "near_square": near_square,
        "score": float(score),
    }


def _pair_overlap(a: dict[str, Any], b: dict[str, Any]) -> tuple[float, float, float]:
    """Return (iou, cov_a_in_b, cov_b_in_a) using fast local-ROI rasterization."""
    ax0, ay0, ax1, ay1 = a["bbox"]
    bx0, by0, bx1, by1 = b["bbox"]
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0, 0.0, 0.0

    ux0, uy0 = int(np.floor(min(ax0, bx0))), int(np.floor(min(ay0, by0)))
    ux1, uy1 = int(np.ceil(max(ax1, bx1))) + 1, int(np.ceil(max(ay1, by1))) + 1
    rw, rh = ux1 - ux0, uy1 - uy0
    if rw <= 0 or rh <= 0:
        return 0.0, 0.0, 0.0

    # Cap raster resolution for giant boxes to stay blazing fast
    scale = 1.0
    max_dim = max(rw, rh)
    if max_dim > 256:
        scale = 256.0 / max_dim
        rw = max(2, int(round(rw * scale)))
        rh = max(2, int(round(rh * scale)))

    shift = np.array([ux0, uy0], dtype=np.float32)
    pa = np.rint((a["pts"] - shift) * scale).astype(np.int32)
    pb = np.rint((b["pts"] - shift) * scale).astype(np.int32)

    ma = np.zeros((rh, rw), dtype=np.uint8)
    mb = np.zeros((rh, rw), dtype=np.uint8)
    cv2.fillPoly(ma, [pa], 1)
    cv2.fillPoly(mb, [pb], 1)
    inter = float(np.count_nonzero(ma & mb))
    if inter <= 0.0:
        return 0.0, 0.0, 0.0
    aa = max(1.0, float(np.count_nonzero(ma)))
    ab = max(1.0, float(np.count_nonzero(mb)))
    union = aa + ab - inter
    return inter / max(1.0, union), inter / aa, inter / ab


def _choose_tight_poly(nodes: list[dict[str, Any]]) -> dict[str, Any]:
    """Pick the cleanest tight polygon among agreeing teachers (avoiding bloated merges)."""
    areas = sorted(n["area"] for n in nodes)
    med = areas[len(areas) // 2]
    # Prefer smallest polygon that isn't a tiny fragment (<55% of median)
    valid = [n for n in nodes if n["area"] >= 0.55 * med]
    if not valid:
        valid = nodes
    # Slight preference for PP-OCRv6 / PP-OCRv5 curved polygons on ties
    return min(valid, key=lambda n: (n["area"], 0 if n["teacher"] in ("v5", "v6") else 1))


def fuse_page(boxes_by_teacher: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    nodes: list[dict[str, Any]] = []
    for t in TEACHERS:
        for i, b in enumerate(boxes_by_teacher.get(t, [])):
            pts = b.get("points") or b.get("polygon") or []
            if len(pts) < 3:
                continue
            ori = int(b["orientation_flag"]) if "orientation_flag" in b else (1 if b.get("is_vertical") else 0)
            nodes.append(_poly_meta(pts, t, i, ori, float(b.get("score", 1.0))))

    n = len(nodes)
    # 1. Compute cross-teacher overlaps
    overlaps: dict[tuple[int, int], tuple[float, float, float]] = {}
    children_of: dict[tuple[int, str], list[int]] = defaultdict(list)  # (parent_idx, child_teacher) -> [child_idxs]

    for i in range(n):
        for j in range(i + 1, n):
            if nodes[i]["teacher"] == nodes[j]["teacher"]:
                continue
            iou, cov_i, cov_j = _pair_overlap(nodes[i], nodes[j])
            if iou <= 0.05 and max(cov_i, cov_j) < 0.50:
                continue
            overlaps[(i, j)] = (iou, cov_i, cov_j)
            overlaps[(j, i)] = (iou, cov_j, cov_i)
            # Detect containment (split children inside a merged parent)
            if cov_j >= 0.62 and iou < 0.68 and nodes[i]["area"] > nodes[j]["area"] * 1.45:
                children_of[(i, nodes[j]["teacher"])].append(j)
            if cov_i >= 0.62 and iou < 0.68 and nodes[j]["area"] > nodes[i]["area"] * 1.45:
                children_of[(j, nodes[i]["teacher"])].append(i)

    # Identify merged parents: a box that swallows >= 2 boxes from at least one other teacher
    merged_parents: set[int] = set()
    for (p_idx, _ct), c_list in children_of.items():
        if len(c_list) >= 2:
            merged_parents.add(p_idx)

    # 2. Greedy 1-to-1 matching between non-merged boxes across distinct teachers
    adj: dict[int, set[int]] = defaultdict(set)
    # Collect candidate pairs sorted by IoU desc
    cand_pairs = []
    for (i, j), (iou, cov_i, cov_j) in overlaps.items():
        if i >= j:
            continue
        if i in merged_parents or j in merged_parents:
            continue
        if iou >= 0.42 or (min(cov_i, cov_j) >= 0.72 and iou >= 0.30):
            cand_pairs.append((iou, i, j))
    cand_pairs.sort(reverse=True)

    matched_teacher_for: dict[int, set[str]] = defaultdict(set)
    for iou, i, j in cand_pairs:
        ti, tj = nodes[i]["teacher"], nodes[j]["teacher"]
        if tj in matched_teacher_for[i] or ti in matched_teacher_for[j]:
            continue
        adj[i].add(j)
        adj[j].add(i)
        matched_teacher_for[i].add(tj)
        matched_teacher_for[j].add(ti)

    # Connected components among non-merged nodes (ensuring at most 1 per teacher per cluster)
    visited: set[int] = set()
    clusters: list[list[int]] = []
    for i in range(n):
        if i in visited or i in merged_parents:
            continue
        comp = []
        q = [i]
        visited.add(i)
        seen_t = {nodes[i]["teacher"]}
        while q:
            u = q.pop(0)
            comp.append(u)
            for v in adj[u]:
                if v not in visited and nodes[v]["teacher"] not in seen_t:
                    visited.add(v)
                    seen_t.add(nodes[v]["teacher"])
                    q.append(v)
        clusters.append(comp)

    pos_3of3: list[dict[str, Any]] = []
    pos_2of3: list[dict[str, Any]] = []
    mask_1of3: list[dict[str, Any]] = []
    mask_conflict: list[dict[str, Any]] = []
    # Also track which children were already rescued as >=2-of-3 splits
    rescued_child_idxs: set[int] = set()

    for comp in clusters:
        cnodes = [nodes[u] for u in comp]
        teachers = sorted({c["teacher"] for c in cnodes})
        k = len(teachers)
        # Orientation check (allow near-square flexibility)
        oris = [c["ori"] for c in cnodes]
        non_sq_oris = [c["ori"] for c in cnodes if not c["near_square"]]
        ori_conflict = (len(set(non_sq_oris)) > 1) if len(non_sq_oris) >= 2 else False
        maj_ori = 1 if sum(oris) > len(oris) / 2.0 else 0
        best = _choose_tight_poly(cnodes)

        rec = {
            "points": best["points"],
            "orientation_flag": maj_ori,
            "teachers": teachers,
            "k": k,
            "chosen_from": best["teacher"],
        }

        if ori_conflict:
            rec["reason"] = "ori_conflict"
            mask_conflict.append(rec)
        elif k == 3:
            rec["reason"] = "3of3"
            pos_3of3.append(rec)
            rescued_child_idxs.update(comp)
        elif k == 2:
            # Check if the 3rd teacher had a merged parent covering this clean 2-teacher split!
            is_split_rescue = False
            for mp in merged_parents:
                if nodes[mp]["teacher"] not in teachers:
                    ov = overlaps.get((mp, comp[0]))
                    if ov and ov[2] >= 0.60:
                        is_split_rescue = True
                        break
            rec["reason"] = "2of3_split_rescue" if is_split_rescue else "2of3"
            pos_2of3.append(rec)
            rescued_child_idxs.update(comp)
        else:
            rec["reason"] = "1of3"
            mask_1of3.append(rec)

    # Handle merged parents:
    # - If 2 teachers merged AND 1 teacher split -> conflict -> mask the merged region (don't force merge!)
    # - If 1 teacher merged AND the other 2 teachers both cleanly split -> splits already in pos_2of3! Drop parent.
    # - If 1 teacher merged AND only 1 other teacher split (3rd absent) -> conflict -> mask the merged region.
    for mp in merged_parents:
        mp_node = nodes[mp]
        # Count how many of its children were already rescued as 2-of-3 splits
        all_children = set()
        for (p_idx, _ct), cl in children_of.items():
            if p_idx == mp:
                all_children.update(cl)
        rescued_here = all_children & rescued_child_idxs
        if len(rescued_here) >= 2:
            # 2 other teachers agreed on the clean split! No need to mask or keep the merged blob.
            continue
        mask_conflict.append({
            "points": mp_node["points"],
            "orientation_flag": mp_node["ori"],
            "teachers": [mp_node["teacher"]],
            "k": 1,
            "chosen_from": mp_node["teacher"],
            "reason": "merge_split_conflict",
        })

    return {
        "pos_3of3": pos_3of3,
        "pos_2of3": pos_2of3,
        "mask_1of3": mask_1of3,
        "mask_conflict": mask_conflict,
        "counts": {
            "v6": len(boxes_by_teacher.get("v6", [])),
            "v5": len(boxes_by_teacher.get("v5", [])),
            "ym": len(boxes_by_teacher.get("ym", [])),
            "pos_3of3": len(pos_3of3),
            "pos_2of3": len(pos_2of3),
            "pos_total": len(pos_3of3) + len(pos_2of3),
            "split_rescues": sum(1 for r in pos_2of3 if r["reason"] == "2of3_split_rescue"),
            "mask_1of3": len(mask_1of3),
            "mask_conflict": len(mask_conflict),
            "mask_total": len(mask_1of3) + len(mask_conflict),
        },
    }


def run_fusion_suite(label: str, samples: list[dict], paddle_data: dict, yomi_data: dict) -> dict:
    pages_out = {}
    agg = defaultdict(int)
    for item in samples:
        pid = item["page_id"]
        v6_b = paddle_data["ppocrv6_small"]["pages"].get(pid, {}).get("boxes", [])
        v5_b = paddle_data["ppocrv5_server"]["pages"].get(pid, {}).get("boxes", [])
        ym_b = yomi_data["pages"].get(pid, {}).get("boxes", [])
        res = fuse_page({"v6": v6_b, "v5": v5_b, "ym": ym_b})
        pages_out[pid] = res
        for k, v in res["counts"].items():
            agg[k] += v
    summary = {k: int(v) for k, v in agg.items()}
    summary["pages"] = len(samples)
    summary["avg_pos_3of3"] = round(summary["pos_3of3"] / max(1, len(samples)), 2)
    summary["avg_pos_total"] = round(summary["pos_total"] / max(1, len(samples)), 2)
    summary["avg_mask_total"] = round(summary["mask_total"] / max(1, len(samples)), 2)
    print(f"[{label}] summary: {summary}", flush=True)
    return {"label": label, "summary": summary, "pages": pages_out}


def main() -> None:
    samples = json.loads((BENCH_DIR / "sampled_100_hw_menus.json").read_text(encoding="utf-8"))
    low_paddle = json.loads((OUT_DIR / "paddle_low_thresh_hw100.json").read_text(encoding="utf-8"))
    low_yomi = json.loads((OUT_DIR / "yomitoku_low_thresh_hw100.json").read_text(encoding="utf-8"))
    def_paddle = json.loads((BENCH_DIR / "paddle_detectors_hw100.json").read_text(encoding="utf-8"))
    def_yomi = json.loads((BENCH_DIR / "yomitoku_hw100.json").read_text(encoding="utf-8"))

    out = {
        "low_thresh": run_fusion_suite("low_thresh", samples, low_paddle, low_yomi),
        "default_thresh": run_fusion_suite("default_thresh", samples, def_paddle, def_yomi),
    }
    out_path = OUT_DIR / "fused_3teachers_hw100.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
