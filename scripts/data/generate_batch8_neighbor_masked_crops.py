#!/usr/bin/env python3
"""Generate neighbor-contour masked CTC crops (`crops_ctc_masked/<crop_id>.png`) for Batch 8 R3-5
using the exact `src.detection.neighbor_mask` logic matching iOS v1.9.0 `Stage4CoreMLInference.swift`.

Only writes a masked PNG when `masked_pixels > 0`; crops with 0 overlapping neighbors reuse the
original `crops_ctc/<crop_id>.png` directly.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detection.neighbor_mask import mask_neighbors, perspective_source_grid

PROC_DIR = ROOT / "data/processed/recognition/retty_batch8_500jp_20261205"
CROPS_ROOT = PROC_DIR / "ppv6_crops"
CROPS_MANIFEST = CROPS_ROOT / "crops_manifest.jsonl"
CLEAN_MANIFEST = PROC_DIR / "final_dataset/batch8_r35_all_clean_ppv6.jsonl"
OUT_MASKED_DIR = CROPS_ROOT / "crops_ctc_masked"
OUT_INDEX_JSON = PROC_DIR / "final_dataset/batch8_neighbor_masked_index.json"


def _order_quad_tl_tr_br_bl(pts: np.ndarray) -> np.ndarray:
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).reshape(-1)
    return np.array(
        [
            pts[np.argmin(s)],
            pts[np.argmin(d)],
            pts[np.argmax(s)],
            pts[np.argmax(d)],
        ],
        dtype=np.float32,
    )


def _min_area_quad(poly: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    rect = cv2.minAreaRect(poly.astype(np.float32))
    box = cv2.boxPoints(rect)
    quad = _order_quad_tl_tr_br_bl(box)
    w = max(1, int(round(float(np.linalg.norm(quad[1] - quad[0])))))
    h = max(1, int(round(float(np.linalg.norm(quad[3] - quad[0])))))
    return quad, (w, h)


def main() -> int:
    t0 = time.perf_counter()
    OUT_MASKED_DIR.mkdir(parents=True, exist_ok=True)

    clean_ids = {
        str(json.loads(ln)["crop_id"])
        for ln in CLEAN_MANIFEST.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }

    by_page: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ln in CROPS_MANIFEST.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        pid = str(r.get("source_page_id") or r.get("source_menu") or "")
        by_page[pid].append(r)

    masked_index: dict[str, int] = {}
    checked = 0
    pages_done = 0
    total_pages = sum(1 for rows in by_page.values() if any(str(r["crop_id"]) in clean_ids for r in rows))

    for pid, rows in by_page.items():
        targets = [r for r in rows if str(r["crop_id"]) in clean_ids]
        if not targets:
            continue
        src_img_rel = targets[0].get("source_image")
        if not src_img_rel:
            continue
        src_img_path = (ROOT / src_img_rel).resolve()
        if not src_img_path.is_file():
            continue
        with Image.open(src_img_path) as im:
            src_w, src_h = im.size

        all_polys = []
        for r in rows:
            rp = r.get("raw_polygon") or r.get("obb_polygon")
            if rp and len(rp) >= 3:
                all_polys.append((str(r["crop_id"]), np.asarray(rp, dtype=np.float32)))

        for r in targets:
            cid = str(r["crop_id"])
            checked += 1
            rp = r.get("raw_polygon") or r.get("obb_polygon")
            if not rp or len(rp) < 3:
                continue
            target_poly = np.asarray(rp, dtype=np.float32)
            neighbors = [p for ocid, p in all_polys if ocid != cid]
            if not neighbors:
                continue

            # Quick bbox pre-check (expanded by 8px) before loading CTC PNG
            tx0, ty0 = target_poly.min(axis=0) - 8.0
            tx1, ty1 = target_poly.max(axis=0) + 8.0
            near_neighbors = [
                p for p in neighbors
                if not (p[:, 0].max() < tx0 or p[:, 0].min() > tx1 or p[:, 1].max() < ty0 or p[:, 1].min() > ty1)
            ]
            if not near_neighbors:
                continue

            ctc_path = CROPS_ROOT / str(r.get("ctc_crop") or f"crops_ctc/{cid}.png")
            if not ctc_path.is_file():
                continue
            quad, (nw, nh) = _min_area_quad(target_poly)
            if nw < 2 or nh < 2:
                continue
            dst_quad = np.array([[0, 0], [nw - 1, 0], [nw - 1, nh - 1], [0, nh - 1]], dtype=np.float32)
            mat = cv2.getPerspectiveTransform(quad, dst_quad)

            with Image.open(ctc_path) as ctc_im:
                ctc_rgb = ctc_im.convert("RGB")
                out_w, out_h = ctc_rgb.size
                is_vert = bool(r.get("is_vertical", False)) or int(r.get("orientation_flag", 0)) == 1
                try:
                    grid = perspective_source_grid(mat, (nw, nh), (out_w, out_h), rotate_ccw=is_vert)
                except np.linalg.LinAlgError:
                    continue
                masked_im, info = mask_neighbors(ctc_rgb, grid, target_poly, near_neighbors, (src_w, src_h))
                mpix = int(info.get("masked_pixels", 0))
                if mpix > 0:
                    masked_im.save(OUT_MASKED_DIR / f"{cid}.png", format="PNG")
                    masked_index[cid] = mpix

        pages_done += 1
        if pages_done % 300 == 0 or pages_done == total_pages:
            print(
                f"[NEIGHBOR-MASK] {pages_done}/{total_pages} pages | checked={checked} | "
                f"masked={len(masked_index)} ({len(masked_index)/max(checked,1)*100:.1f}%) | "
                f"elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    OUT_INDEX_JSON.write_text(
        json.dumps(
            {
                "total_checked": checked,
                "total_masked": len(masked_index),
                "masked_pct": round(len(masked_index) / max(checked, 1) * 100.0, 2),
                "masked_pixels_by_crop_id": masked_index,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[DONE] Saved {len(masked_index)} masked CTC crops -> {OUT_MASKED_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
