#!/usr/bin/env python3
"""Persistent `.venv-ppocrv6` worker for DBNet Bayesian Optimization.

1. Loads PP-OCRv6_small_det once and caches `probability.npy` for all requested pages.
2. Reads JSON-lines parameter queries on stdin:
   {"pages": [...], "thresh": 0.20, "box_thresh": 0.45, "unclip_ratio": 1.40, "cross_thresh": 0.48, "valley_thresh": 0.45}
3. Replays official `DBPostProcess` + `PaddleOCRDetAdapter.finalize_polygons` from RAM and writes JSON result on stdout.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any

os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from paddlex.inference.models.text_detection.processors import DBPostProcess

from src.detection.seg_polygons import validate_polygon
from src.detection.seg_teacher import PaddleOCRDetAdapter


def main() -> int:
    cache_dir = Path(sys.argv[1]).resolve()
    pages_json = Path(sys.argv[2]).resolve()
    device = sys.argv[3] if len(sys.argv) > 3 else "gpu:0"
    cache_dir.mkdir(parents=True, exist_ok=True)

    pages: list[dict[str, Any]] = json.loads(pages_json.read_text(encoding="utf-8"))
    adapter = PaddleOCRDetAdapter(
        model_name="PP-OCRv6_small_det",
        use_official_defaults=True,
        box_type="poly",
        device=device,
        anisotropic_multiline_split=True,
    )

    # Cache probability maps on disk & preload into RAM
    prob_cache: dict[str, tuple[np.ndarray, tuple[int, int], dict[str, Any]]] = {}
    runtime_cfg: dict[str, Any] | None = None
    for p in pages:
        pid = p["page_id"]
        npy_path = cache_dir / f"{pid}.npy"
        meta_path = cache_dir / f"{pid}.json"
        if npy_path.is_file() and meta_path.is_file():
            prob = np.load(npy_path, allow_pickle=False)
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            prob_cache[pid] = (prob, tuple(meta["source_size"]), meta["post_op"])
        else:
            if runtime_cfg is None:
                adapter._ensure_loaded()
                runtime_cfg = adapter.inspect_runtime_config()
            adapter.predict_page(p["image_abs"])
            prob, src_size = adapter.probability_snapshot()
            np.save(npy_path, prob, allow_pickle=False)
            post_op = dict(runtime_cfg["post_op"])
            meta_path.write_text(
                json.dumps({"source_size": list(src_size), "post_op": post_op}),
                encoding="utf-8",
            )
            prob_cache[pid] = (prob, tuple(src_size), post_op)

    # Signal ready to parent orchestrator
    print(json.dumps({"ready": True, "cached_pages": len(prob_cache)}), flush=True)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        if req.get("cmd") == "quit":
            break
        thresh = float(req["thresh"])
        box_thresh = float(req["box_thresh"])
        unclip_ratio = float(req["unclip_ratio"])
        cross_thresh = float(req["cross_thresh"])
        valley_thresh = float(req["valley_thresh"])
        target_pids = req["page_ids"]

        adapter.cross_thresh = cross_thresh
        adapter.valley_thresh = valley_thresh

        out_pages: dict[str, Any] = {}
        for pid in target_pids:
            prob, (src_w, src_h), base_post = prob_cache[pid]
            post = {**base_post, "thresh": thresh, "box_thresh": box_thresh, "unclip_ratio": unclip_ratio}
            proc = DBPostProcess(**post)
            proc.min_size = post["min_size"]
            h, w = prob.shape
            polygons, scores = proc.process(
                prob[None, :, :],
                (src_h, src_w, h / src_h, w / src_w),
                thresh,
                box_thresh,
                unclip_ratio,
            )
            pred = adapter.finalize_polygons(polygons, scores, prob, (src_w, src_h))
            valid_polys = []
            valid_scores = []
            for poly_raw, sc in zip(pred["raw_polygons"], pred["raw_scores"]):
                ok, pts, _ = validate_polygon(poly_raw, src_w, src_h, min_area_px=64.0)
                if not ok or pts is None:
                    continue
                valid_polys.append([[round(float(x), 1), round(float(y), 1)] for x, y in pts])
                valid_scores.append(round(float(sc), 4))
            out_pages[pid] = {
                "polygons": valid_polys,
                "scores": valid_scores,
                "anisotropic_splits": int(pred.get("anisotropic_splits", 0)),
            }
        print(json.dumps({"ok": True, "pages": out_pages}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
