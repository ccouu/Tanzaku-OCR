#!/usr/bin/env python3
"""Quick read-only A/B/C end-to-end inference test on 25 untouched Batch 8 TEST pages
comparing current anisotropic multiline split defaults vs stricter candidates BEFORE editing production code.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time

from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.detection.optimize_dbnet_boxes_gp_bo import (
    PADDLE_PY,
    aabb_iou,
    aabb_overlap_ratio,
    ori_from_polygon,
    poly_aabb,
    recognize_strips_batch,
    select_eval_pages,
)
from scripts.recognition.eval_l4_v16_vs_l4_v15 import load_model
from scripts.recognition.optimize_decoder_gp_bo import CHARLM_V5, V19_CKPT, V19_VOCAB, edit_distance
from src.data.overlap_mask import warp_pipeline_crop_pair
from src.recognition.char_lm_beam import ImmutableCharNGramLM

CACHE_DIR = ROOT / "outputs/recognition/evaluation/ad_hoc/ppv6_dbnet_box_gp_bo_20261207/prob_cache"

CONFIGS = [
    ("current_default_10_020_048_045_015", dict(min_subline_px=10.0, min_subline_frac=0.20, cross_thresh=0.48, valley_thresh=0.45, min_valley_drop=0.15)),
    ("safe_cand_5_010_060_055_015",        dict(min_subline_px=5.0,  min_subline_frac=0.10, cross_thresh=0.60, valley_thresh=0.55, min_valley_drop=0.15)),
    ("proposed_4_010_070_065_010",         dict(min_subline_px=4.0,  min_subline_frac=0.10, cross_thresh=0.70, valley_thresh=0.65, min_valley_drop=0.10)),
]

WORKER_CODE = r"""
import json, os, sys
from pathlib import Path
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
sys.path.insert(0, str(Path.cwd()))
import numpy as np
from paddlex.inference.models.text_detection.processors import DBPostProcess
from src.detection.seg_polygons import split_packed_multiline_polygon, validate_polygon

cache_dir = Path(sys.argv[1])
req = json.loads(sys.stdin.read())
pids = req["page_ids"]
out = {}
for name, cfg in req["configs"]:
    pages_out = {}
    for pid in pids:
        prob = np.load(cache_dir / f"{pid}.npy", allow_pickle=False)
        meta = json.loads((cache_dir / f"{pid}.json").read_text(encoding="utf-8"))
        src_w, src_h = meta["source_size"]
        post = meta["post_op"]
        proc = DBPostProcess(**post)
        proc.min_size = post["min_size"]
        h, w = prob.shape
        polys, scores = proc.process(prob[None, :, :], (src_h, src_w, h / src_h, w / src_w), post["thresh"], post["box_thresh"], post["unclip_ratio"])
        valid_polys, splits = [], 0
        for poly, sc in zip(polys, scores):
            pts = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
            if len(pts) < 3 or not np.all(np.isfinite(pts)):
                continue
            parts = split_packed_multiline_polygon(pts, prob, src_w, src_h, **cfg)
            if len(parts) > 1:
                splits += 1
            for part in parts:
                ok, vp, _ = validate_polygon(part, src_w, src_h, min_area_px=64.0)
                if ok and vp is not None:
                    valid_polys.append([[round(float(x), 1), round(float(y), 1)] for x, y in vp])
        pages_out[pid] = {"polygons": valid_polys, "splits": splits}
    out[name] = pages_out
print(json.dumps(out))
"""


def main() -> int:
    t0 = time.perf_counter()
    _, test_pages = select_eval_pages(n_val=25, n_test=25)
    pids = [p["page_id"] for p in test_pages]

    proc = subprocess.run(
        [str(PADDLE_PY), "-c", WORKER_CODE, str(CACHE_DIR)],
        input=json.dumps({"page_ids": pids, "configs": CONFIGS}),
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=True,
    )
    all_dets = json.loads(proc.stdout)

    page_images = {p["page_id"]: Image.open(p["image_abs"]).convert("RGB") for p in test_pages}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vchars = list(json.loads(V19_VOCAB.read_text(encoding="utf-8"))["characters"])
    model, c2i, i2c = load_model(V19_CKPT, vchars, device)
    lm = ImmutableCharNGramLM.load_gz(CHARLM_V5)

    for cname, _ in CONFIGS:
        strips, gts = [], []
        tot_gt, match_gt, missed_chars = 0, 0, 0
        tot_ml, split_ml, tot_boxes, tot_splits = 0, 0, 0, 0
        for p in test_pages:
            pid = p["page_id"]
            rgb = page_images[pid]
            polys = all_dets[cname][pid]["polygons"]
            tot_boxes += len(polys)
            tot_splits += all_dets[cname][pid]["splits"]
            aabbs = [poly_aabb(poly) for poly in polys]
            used = set()
            for gt_rec in p["gt_crops"]:
                tot_gt += 1
                best_i, best_iou = -1, 0.0
                for pi, pb in enumerate(aabbs):
                    if pi in used:
                        continue
                    iou = aabb_iou(gt_rec["aabb"], pb)
                    if iou > best_iou:
                        best_iou, best_i = iou, pi
                if best_i >= 0 and best_iou >= 0.40:
                    used.add(best_i)
                    match_gt += 1
                    poly = polys[best_i]
                    ori = ori_from_polygon(poly)
                    neighbors = [polys[j] for j in range(len(polys)) if j != best_i]
                    _, masked_strip, _ = warp_pipeline_crop_pair(rgb, poly, neighbors, ori, margin=1.06, target_height=64, rotate_vertical=True)
                    strips.append((masked_strip, ori))
                    gts.append(gt_rec["gt"])
                else:
                    missed_chars += len(gt_rec["gt"])
            for ml_rec in p["true_multiline"]:
                tot_ml += 1
                if sum(1 for pb in aabbs if aabb_overlap_ratio(pb, ml_rec["aabb"]) >= 0.45) >= 2:
                    split_ml += 1

        preds = recognize_strips_batch(model, c2i, i2c, strips, device, lm=lm)
        ed = sum(edit_distance(pr, gt) for pr, gt in zip(preds, gts))
        ch = sum(len(gt) for gt in gts)
        ex = sum(1 for pr, gt in zip(preds, gts) if pr == gt)
        e2e_cer = 100.0 * (ed + missed_chars) / max(1, ch + missed_chars)
        crop_cer = 100.0 * ed / max(1, ch)
        print(
            f"[{cname:36s}] E2E_CER={e2e_cer:.2f}% | CropCER={crop_cer:.2f}% | Ex={100*ex/max(1,match_gt):.2f}% | "
            f"Recall={100*match_gt/max(1,tot_gt):.2f}% ({match_gt}/{tot_gt}) | "
            f"TrueML_Split={100*split_ml/max(1,tot_ml):.1f}% ({split_ml}/{tot_ml}) | "
            f"AnisoSplits={tot_splits} | Boxes={tot_boxes}",
            flush=True,
        )
    print(f"[DONE] {time.perf_counter() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
