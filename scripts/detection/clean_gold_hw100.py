#!/usr/bin/env python3
"""Backup reviews/det_gold_hw100_annotations.json and automatically deduplicate
overlapping boxes (>85-90% overlap, merged-parent-over-splits, masked-on-positive).
Saves cleaned gold annotations to reviews/det_gold_hw100_clean.json.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC_PATH = ROOT / "reviews/det_gold_hw100_annotations.json"
BAK_PATH = ROOT / "reviews/det_gold_hw100_annotations.backup_20261208.json"
OUT_PATH = ROOT / "reviews/det_gold_hw100_clean.json"


def _source_priority(src: str) -> int:
    s = str(src or "")
    if s == "manual":
        return 4
    if s == "3of3":
        return 3
    if s.startswith("2of3"):
        return 2
    if s.startswith("resolved_"):
        return 1
    return 0


def _poly_info(b: dict[str, Any]) -> dict[str, Any]:
    pts = np.asarray(b["points"], dtype=np.float32).reshape(-1, 2)
    area = max(1.0, float(cv2.contourArea(pts)))
    return {
        "box": b,
        "pts": pts,
        "bbox": (float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())),
        "area": area,
        "ignore": bool(b.get("ignore", False)),
        "prio": _source_priority(b.get("source", "")),
    }


def _overlap(a: dict[str, Any], b: dict[str, Any]) -> tuple[float, float, float]:
    """Return (iou, cov_a_in_b, cov_b_in_a)."""
    ax0, ay0, ax1, ay1 = a["bbox"]
    bx0, by0, bx1, by1 = b["bbox"]
    if max(ax0, bx0) >= min(ax1, bx1) or max(ay0, by0) >= min(ay1, by1):
        return 0.0, 0.0, 0.0
    ux0, uy0 = int(np.floor(min(ax0, bx0))), int(np.floor(min(ay0, by0)))
    ux1, uy1 = int(np.ceil(max(ax1, bx1))) + 1, int(np.ceil(max(ay1, by1))) + 1
    rw, rh = ux1 - ux0, uy1 - uy0
    if rw <= 0 or rh <= 0:
        return 0.0, 0.0, 0.0
    s = 256.0 / max(rw, rh) if max(rw, rh) > 256 else 1.0
    rw, rh = max(2, int(round(rw * s))), max(2, int(round(rh * s)))
    sh = np.array([ux0, uy0], dtype=np.float32)
    ma = np.zeros((rh, rw), dtype=np.uint8)
    mb = np.zeros((rh, rw), dtype=np.uint8)
    cv2.fillPoly(ma, [np.rint((a["pts"] - sh) * s).astype(np.int32)], 1)
    cv2.fillPoly(mb, [np.rint((b["pts"] - sh) * s).astype(np.int32)], 1)
    inter = float(np.count_nonzero(ma & mb))
    if inter <= 0.0:
        return 0.0, 0.0, 0.0
    aa = max(1.0, float(np.count_nonzero(ma)))
    ab = max(1.0, float(np.count_nonzero(mb)))
    return inter / max(1.0, aa + ab - inter), inter / aa, inter / ab


def clean_page_boxes(boxes: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    items = [_poly_info(b) for b in boxes if len(b.get("points", [])) >= 3]
    stats = {"exact_dup": 0, "merged_parent": 0, "mask_on_pos": 0, "nested_dup": 0}

    # Pass 1: Exact / near-exact duplicates (same ignore flag, IoU >= 0.78 or cov_min >= 0.88 & similar area)
    alive = [True] * len(items)
    for i in range(len(items)):
        if not alive[i]:
            continue
        for j in range(i + 1, len(items)):
            if not alive[j] or items[i]["ignore"] != items[j]["ignore"]:
                continue
            iou, cov_i, cov_j = _overlap(items[i], items[j])
            cov_min = max(cov_i, cov_j)
            area_ratio = max(items[i]["area"], items[j]["area"]) / max(1.0, min(items[i]["area"], items[j]["area"]))
            if iou >= 0.78 or (cov_min >= 0.88 and area_ratio <= 1.38):
                # Keep higher priority, then tighter area
                key_i = (items[i]["prio"], -items[i]["area"])
                key_j = (items[j]["prio"], -items[j]["area"])
                if key_i >= key_j:
                    alive[j] = False
                else:
                    alive[i] = False
                    break
                stats["exact_dup"] += 1

    items = [it for it, ok in zip(items, alive) if ok]

    # Pass 2: Merged parent positive box swallowing >= 2 clean split positive children
    alive = [True] * len(items)
    for i, parent in enumerate(items):
        if parent["ignore"]:
            continue
        children = 0
        for j, child in enumerate(items):
            if i == j or child["ignore"]:
                continue
            if parent["area"] < child["area"] * 1.30:
                continue
            _iou, _cov_p, cov_c = _overlap(parent, child)
            if cov_c >= 0.80:
                children += 1
        if children >= 2:
            alive[i] = False
            stats["merged_parent"] += 1

    items = [it for it, ok in zip(items, alive) if ok]

    # Pass 3: Masked box covered >= 85% by an explicit Positive box (drop mask so positive keeps gradient)
    alive = [True] * len(items)
    for i, mbox in enumerate(items):
        if not mbox["ignore"]:
            continue
        for j, pbox in enumerate(items):
            if pbox["ignore"]:
                continue
            _iou, cov_m, cov_p = _overlap(mbox, pbox)
            if max(cov_m, cov_p) >= 0.85:
                alive[i] = False
                stats["mask_on_pos"] += 1
                break

    items = [it for it, ok in zip(items, alive) if ok]

    # Pass 4: Remaining >= 90% same-type containment duplicates (keep tighter / higher priority)
    alive = [True] * len(items)
    for i in range(len(items)):
        if not alive[i]:
            continue
        for j in range(i + 1, len(items)):
            if not alive[j] or items[i]["ignore"] != items[j]["ignore"]:
                continue
            iou, cov_i, cov_j = _overlap(items[i], items[j])
            if max(cov_i, cov_j) >= 0.90 and iou >= 0.55:
                key_i = (items[i]["prio"], -items[i]["area"])
                key_j = (items[j]["prio"], -items[j]["area"])
                if key_i >= key_j:
                    alive[j] = False
                else:
                    alive[i] = False
                    break
                stats["nested_dup"] += 1

    cleaned = [it["box"] for it, ok in zip(items, alive) if ok]
    return cleaned, stats


def audit_overlaps(pages: dict[str, Any]) -> tuple[int, int, int]:
    total = 0
    same90 = 0
    pm90 = 0
    for pg in pages.values():
        items = [_poly_info(b) for b in pg.get("boxes", []) if len(b.get("points", [])) >= 3]
        total += len(items)
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                _iou, ci, cj = _overlap(items[i], items[j])
                if max(ci, cj) >= 0.90:
                    if items[i]["ignore"] == items[j]["ignore"]:
                        same90 += 1
                    else:
                        pm90 += 1
    return total, same90, pm90


def main() -> None:
    if not BAK_PATH.is_file():
        shutil.copy2(SRC_PATH, BAK_PATH)
        print(f"Backed up raw annotations to {BAK_PATH}")

    raw = json.loads(SRC_PATH.read_text(encoding="utf-8"))
    pages = raw.get("pages", {})
    b_tot, b_same, b_pm = audit_overlaps(pages)
    print(f"BEFORE clean: pages={len(pages)} | total_boxes={b_tot} | same>=90%={b_same} | pos_vs_mask>=90%={b_pm}")

    tot_stats = {"exact_dup": 0, "merged_parent": 0, "mask_on_pos": 0, "nested_dup": 0}
    clean_pages = {}
    for pid, pg in pages.items():
        cboxes, st = clean_page_boxes(pg.get("boxes", []))
        for k, v in st.items():
            tot_stats[k] += v
        new_pg = dict(pg)
        new_pg["boxes"] = cboxes
        clean_pages[pid] = new_pg

    a_tot, a_same, a_pm = audit_overlaps(clean_pages)
    print(f"AFTER  clean: pages={len(clean_pages)} | total_boxes={a_tot} | same>=90%={a_same} | pos_vs_mask>=90%={a_pm}")
    print(f"Removed breakdown: {tot_stats}")

    out_obj = dict(raw)
    out_obj["cleaned"] = True
    out_obj["clean_stats"] = tot_stats
    out_obj["pages"] = clean_pages
    OUT_PATH.write_text(json.dumps(out_obj, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Saved cleaned gold dataset to {OUT_PATH}")


if __name__ == "__main__":
    main()
