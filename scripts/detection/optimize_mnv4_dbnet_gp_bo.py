#!/usr/bin/env python3
"""Gaussian Process Bayesian Optimization (GP-BO) for 2-Channel DBMobileNetV4ConvMedium @960
post-processing + optional 1D cross-axis valley splitting.

Optimizes strictly on Rank-5 VAL (zero leakage into Gold-16 TEST or Rank-5 TEST),
then evaluates the winning parameters unbiased on both untouched TEST sets.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detection.db_mobilenetv3 import DBMobileNetV4ConvMedium, anisotropic_offset_polygon
from scripts.detection.train_db_mobilenetv3_r5 import (
    aabb,
    iou_aabb,
    load_r5_dataset,
    merge_gold_annotations,
    preprocess_letterbox_rgb,
)

CKPT = ROOT / "outputs/detection/db_mnv4_medium_960_full_25ep_20261208/best_val_f1.pt"
GOLD_CLEAN = ROOT / "reviews/det_gold_hw100_clean.json"
OUT_DIR = ROOT / "outputs/detection/db_mnv4_medium_960_full_25ep_20261208"


def _split_merged_mask_1d(
    sub_prob: np.ndarray,
    sub_mask: np.ndarray,
    ori_flag: int,
    *,
    valley_ratio: float = 0.50,
    min_sub_px: int = 4,
) -> list[np.ndarray]:
    """1D cross-axis probability-valley splitter for merged same-channel blobs.
    ori_flag=1 (Vertical): lines sit side-by-side along X -> project prob along Y -> split X valleys.
    ori_flag=0 (Horizontal): lines stack along Y -> project prob along X -> split Y valleys.
    Returns list of binary masks (each same shape as sub_mask).
    """
    h, w = sub_mask.shape
    prof = (sub_prob * (sub_mask > 0)).max(axis=0 if ori_flag == 1 else 1)
    if len(prof) < min_sub_px * 2 + 2:
        return [sub_mask]
    # Smooth 1D profile lightly
    k = 3
    if len(prof) >= k:
        prof_s = np.convolve(prof, np.ones(k, dtype=np.float32) / k, mode="same")
    else:
        prof_s = prof

    # Find local peaks and deep valleys between them
    pmax = float(prof_s.max())
    if pmax <= 1e-4:
        return [sub_mask]

    # Simple threshold-based run segmentation at valley_ratio * pmax
    cut_th = pmax * float(valley_ratio)
    active = prof_s >= cut_th
    runs: list[tuple[int, int]] = []
    i = 0
    n = len(active)
    while i < n:
        if not active[i]:
            i += 1
            continue
        j = i
        while j < n and active[j]:
            j += 1
        if (j - i) >= min_sub_px:
            runs.append((i, j))
        i = j

    if len(runs) <= 1:
        return [sub_mask]

    # Cut at the exact minimum between consecutive runs
    cuts = [0]
    for (s1, e1), (s2, e2) in zip(runs[:-1], runs[1:]):
        if s2 > e1:
            v_idx = e1 + int(np.argmin(prof_s[e1:s2]))
        else:
            v_idx = (e1 + s2) // 2
        cuts.append(v_idx)
    cuts.append(n)

    out_masks = []
    for c0, c1 in zip(cuts[:-1], cuts[1:]):
        if (c1 - c0) < min_sub_px:
            continue
        m = np.zeros_like(sub_mask)
        if ori_flag == 1:
            m[:, c0:c1] = sub_mask[:, c0:c1]
        else:
            m[c0:c1, :] = sub_mask[c0:c1, :]
        if int(m.sum()) >= min_sub_px * 3:
            out_masks.append(m)
    return out_masks if len(out_masks) >= 2 else [sub_mask]


def decode_2ch_dbnet_with_split(
    prob_2hw: np.ndarray,
    src_w: int,
    src_h: int,
    new_w: int,
    new_h: int,
    *,
    thresh: float,
    box_thresh: float,
    unclip_cross: float,
    unclip_along: float,
    split_ar_thresh: float,
    split_valley_ratio: float,
    min_side_px: float = 3.0,
) -> list[dict[str, Any]]:
    """Decode [2, H, W] prob map with optional 1D cross-axis valley split + curved anisotropic unclip."""
    sx = float(src_w) / max(1, new_w)
    sy = float(src_h) / max(1, new_h)
    results: list[dict[str, Any]] = []

    for ch in (0, 1):
        pmap = prob_2hw[ch, :new_h, :new_w]
        bitmap = (pmap >= thresh).astype(np.uint8)
        contours, _ = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours[:600]:
            if len(cnt) < 3:
                continue
            pts = cnt.reshape(-1, 2).astype(np.float32)
            x0, y0 = max(0, int(np.floor(pts[:, 0].min()))), max(0, int(np.floor(pts[:, 1].min())))
            x1, y1 = min(new_w, int(np.ceil(pts[:, 0].max())) + 1), min(new_h, int(np.ceil(pts[:, 1].max())) + 1)
            bw, bh = x1 - x0, y1 - y0
            if bw < 2 or bh < 2:
                continue

            sub_mask = np.zeros((bh, bw), dtype=np.uint8)
            cv2.fillPoly(sub_mask, [np.rint(pts - np.array([x0, y0], dtype=np.float32)).astype(np.int32)], 1)
            sub_prob = pmap[y0:y1, x0:x1]
            score = float(cv2.mean(sub_prob, mask=sub_mask)[0])
            if score < box_thresh:
                continue

            # Check if this contour is unusually wide/tall across its reading axis -> try 1D valley split
            cross_over_along = (float(bw) / max(1.0, float(bh))) if ch == 1 else (float(bh) / max(1.0, float(bw)))
            if split_ar_thresh < 1.15 and cross_over_along >= split_ar_thresh:
                sub_masks = _split_merged_mask_1d(sub_prob, sub_mask, ch, valley_ratio=split_valley_ratio, min_sub_px=4)
            else:
                sub_masks = [sub_mask]

            for sm in sub_masks:
                if len(sub_masks) > 1:
                    sc_list, _ = cv2.findContours(sm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if not sc_list:
                        continue
                    scnt = max(sc_list, key=cv2.contourArea)
                    if len(scnt) < 3:
                        continue
                    c_pts = scnt.reshape(-1, 2).astype(np.float32) + np.array([x0, y0], dtype=np.float32)
                    c_score = float(cv2.mean(sub_prob, mask=sm)[0])
                    if c_score < box_thresh:
                        continue
                else:
                    c_pts = pts
                    c_score = score

                peri = float(cv2.arcLength(c_pts, True))
                approx = cv2.approxPolyDP(c_pts, max(0.5, 0.002 * peri), True).reshape(-1, 2)
                if len(approx) < 3:
                    approx = c_pts
                poly = anisotropic_offset_polygon(
                    approx, ch, cross_scale=unclip_cross, along_scale=unclip_along, min_cross_px=4.0,
                )
                poly[:, 0] = np.clip(poly[:, 0] * sx, 0.0, float(src_w - 1))
                poly[:, 1] = np.clip(poly[:, 1] * sy, 0.0, float(src_h - 1))
                (_, _), (rw, rh), _ = cv2.minAreaRect(poly.astype(np.float32))
                if min(rw, rh) < min_side_px:
                    continue
                results.append({
                    "polygon": [[round(float(x), 1), round(float(y), 1)] for x, y in poly],
                    "score": round(float(c_score), 4),
                    "orientation_flag": ch,
                    "is_vertical": bool(ch == 1),
                })
    return results


@torch.inference_mode()
def precompute_probs(model: DBMobileNetV4ConvMedium, pages: list[dict[str, Any]], device: torch.device, infer_size: int = 960) -> list[dict[str, Any]]:
    cached = []
    for rec in pages:
        bgr = cv2.imdecode(np.fromfile(rec["image_abs"], dtype=np.uint8), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        src_h, src_w = rgb.shape[:2]
        x_np, new_w, new_h, _ = preprocess_letterbox_rgb(rgb, infer_size)
        x = torch.from_numpy(x_np[None]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(x)
        prob = out["prob"][0].float().cpu().numpy()
        gt_clean = [p for p in rec["polygons"] if not p["ignore"]]
        gt_ign = [p for p in rec["polygons"] if p["ignore"]]
        cached.append({
            "page_id": rec["page_id"],
            "hw": rec.get("hw", False),
            "src_w": src_w,
            "src_h": src_h,
            "new_w": new_w,
            "new_h": new_h,
            "prob": prob,
            "gt_clean": gt_clean,
            "gt_aabbs": [aabb(p["points"]) for p in gt_clean],
            "ign_aabbs": [aabb(p["points"]) for p in gt_ign],
        })
    return cached


def eval_cached(cached: list[dict[str, Any]], params: dict[str, float], save_preds: bool = False) -> tuple[dict[str, Any], dict[str, list[dict]]]:
    tp = fp = fn = oc = ot = 0
    saved: dict[str, list[dict]] = {}
    t0 = time.perf_counter()
    for item in cached:
        preds = decode_2ch_dbnet_with_split(
            item["prob"], item["src_w"], item["src_h"], item["new_w"], item["new_h"],
            thresh=params["thresh"],
            box_thresh=params["box_thresh"],
            unclip_cross=params["unclip_cross"],
            unclip_along=params["unclip_along"],
            split_ar_thresh=params["split_ar_thresh"],
            split_valley_ratio=params["split_valley_ratio"],
        )
        if save_preds:
            saved[item["page_id"]] = preds
        used = set()
        gt_bb = item["gt_aabbs"]
        ign_bb = item["ign_aabbs"]
        gt_clean = item["gt_clean"]
        for pr in preds:
            pb = aabb(pr["polygon"])
            bi, bv = -1, 0.0
            for gi, gb in enumerate(gt_bb):
                if gi in used:
                    continue
                v = iou_aabb(pb, gb)
                if v > bv:
                    bv, bi = v, gi
            if bi >= 0 and bv >= 0.50:
                used.add(bi)
                tp += 1
                ot += 1
                if int(pr["orientation_flag"]) == int(gt_clean[bi]["orientation_flag"]):
                    oc += 1
            else:
                if any(iou_aabb(pb, ib) >= 0.30 for ib in ign_bb):
                    continue
                fp += 1
        fn += len(gt_clean) - len(used)
    dt_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(cached))
    p = 100.0 * tp / max(1, tp + fp)
    r = 100.0 * tp / max(1, tp + fn)
    f1 = 2.0 * p * r / max(1e-9, p + r)
    ori = 100.0 * oc / max(1, ot)
    return {
        "f1_pct": round(f1, 2),
        "precision_pct": round(p, 2),
        "recall_pct": round(r, 2),
        "ori_acc_pct": round(ori, 2),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "decode_ms": round(dt_ms, 2),
    }, saved


def main() -> None:
    t0 = time.perf_counter()
    train_p, val_p, test_p = load_r5_dataset(allowed_ratings={"3", "4", "5"})
    _, val_p, test_p, _, gold_test_p = merge_gold_annotations(
        train_p, val_p, test_p, GOLD_CLEAN, gold_oversample=6, gold_test_count=15, gold_val_count=0,
    )
    print(f"[DATA] VAL={len(val_p)} (HW={sum(1 for x in val_p if x['hw'])}) | R5_TEST={len(test_p)} | GOLD_TEST={len(gold_test_p)}", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DBMobileNetV4ConvMedium(pretrained=False, inner_ch=128, out_ch=2).to(dev).eval()
    model.load_state_dict(torch.load(CKPT, map_location=dev, weights_only=False)["model_state_dict"])

    val_cache = precompute_probs(model, val_p, dev, infer_size=960)
    gold_cache = precompute_probs(model, gold_test_p, dev, infer_size=960)
    r5_cache = precompute_probs(model, test_p, dev, infer_size=960)
    print(f"[PRECOMPUTE] Done in {time.perf_counter() - t0:.1f}s", flush=True)

    # Search bounds: [thresh, box_thresh, unclip_cross, unclip_along, split_ar_thresh, split_valley_ratio]
    keys = ["thresh", "box_thresh", "unclip_cross", "unclip_along", "split_ar_thresh", "split_valley_ratio"]
    bounds = np.array([
        [0.14, 0.34],   # thresh
        [0.20, 0.50],   # box_thresh
        [1.65, 2.55],   # unclip_cross
        [1.00, 1.28],   # unclip_along
        [0.50, 1.20],   # split_ar_thresh (>=1.15 disables split)
        [0.25, 0.72],   # split_valley_ratio
    ], dtype=np.float64)

    def vec_to_params(v: np.ndarray) -> dict[str, float]:
        return {k: round(float(v[i]), 4) for i, k in enumerate(keys)}

    # Seed points: current baseline (no split) + high-recall + split variants + Latin random
    rng = np.random.default_rng(20261208)
    seeds = [
        np.array([0.22, 0.40, 2.10, 1.10, 1.20, 0.50]),  # current VAL baseline
        np.array([0.22, 0.30, 2.10, 1.10, 1.20, 0.50]),  # high-recall baseline
        np.array([0.22, 0.35, 2.10, 1.10, 0.65, 0.48]),  # with 1D valley split
        np.array([0.20, 0.32, 2.20, 1.08, 0.70, 0.45]),
        np.array([0.25, 0.38, 2.00, 1.12, 0.60, 0.55]),
    ]
    for _ in range(10):
        seeds.append(bounds[:, 0] + rng.random(len(keys)) * (bounds[:, 1] - bounds[:, 0]))

    X_obs: list[np.ndarray] = []
    y_obs: list[float] = []
    trials: list[dict[str, Any]] = []

    def evaluate_trial(v: np.ndarray, tag: str) -> float:
        p = vec_to_params(v)
        m, _ = eval_cached(val_cache, p)
        f1 = float(m["f1_pct"])
        X_obs.append(v.copy())
        y_obs.append(f1)
        trials.append({"trial": len(trials) + 1, "tag": tag, "params": p, "val": m})
        return f1

    best_f1 = -1.0
    best_params: dict[str, float] = {}
    for v in seeds:
        f1 = evaluate_trial(v, "seed")
        if f1 > best_f1:
            best_f1 = f1
            best_params = vec_to_params(v)
    print(f"[GP-BO] After {len(seeds)} seeds: best VAL F1 = {best_f1:.2f}% | {best_params}", flush=True)

    # 35 GP-BO Expected Improvement iterations (total 50 trials)
    kernel = Matern(nu=2.5, length_scale=np.ones(len(keys))) + WhiteKernel(noise_level=1e-2)
    for it in range(1, 36):
        X_arr = (np.vstack(X_obs) - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])
        y_arr = np.asarray(y_obs, dtype=np.float64)
        gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=2, random_state=2026 + it)
        gp.fit(X_arr, y_arr)

        # Sample 2,500 random candidates + refine top 5 with L-BFGS-B for Expected Improvement
        cands = rng.random((2500, len(keys)))
        mu, sigma = gp.predict(cands, return_std=True)
        sigma = np.maximum(sigma, 1e-6)
        imp = mu - (y_arr.max() + 0.02)
        z = imp / sigma
        ei = imp * norm.cdf(z) + sigma * norm.pdf(z)
        best_c = cands[int(np.argmax(ei))]

        def neg_ei(x_unit: np.ndarray) -> float:
            m_u, s_u = gp.predict(x_unit[None, :], return_std=True)
            s_v = max(float(s_u[0]), 1e-6)
            im = float(m_u[0]) - (y_arr.max() + 0.02)
            zv = im / s_v
            return -(im * norm.cdf(zv) + s_v * norm.pdf(zv))

        res = minimize(neg_ei, best_c, bounds=[(0.0, 1.0)] * len(keys), method="L-BFGS-B")
        x_next_unit = np.clip(res.x if res.success else best_c, 0.0, 1.0)
        x_next = bounds[:, 0] + x_next_unit * (bounds[:, 1] - bounds[:, 0])

        f1 = evaluate_trial(x_next, "gp_ei")
        if f1 > best_f1:
            best_f1 = f1
            best_params = vec_to_params(x_next)
            print(f"[GP-BO it {it:02d}/35] NEW BEST VAL F1 = {best_f1:.2f}% | {best_params}", flush=True)

    # Final unbiased evaluation on untouched Gold-16 TEST and 162 Rank-5 TEST
    base_params = {"thresh": 0.22, "box_thresh": 0.40, "unclip_cross": 2.10, "unclip_along": 1.10, "split_ar_thresh": 1.20, "split_valley_ratio": 0.50}
    base_gold, _ = eval_cached(gold_cache, base_params)
    bo_gold, bo_gold_preds = eval_cached(gold_cache, best_params, save_preds=True)
    # Also check GP-BO params with slightly lower box_thresh=0.30 for high-recall Gold-HW
    bo_hi_r_params = dict(best_params, box_thresh=min(best_params["box_thresh"], 0.30))
    bo_gold_hir, _ = eval_cached(gold_cache, bo_hi_r_params)

    base_r5, _ = eval_cached(r5_cache, base_params)
    bo_r5, _ = eval_cached(r5_cache, best_params)
    bo_r5_hw, _ = eval_cached([c for c in r5_cache if c["hw"]], best_params)
    bo_r5_prt, _ = eval_cached([c for c in r5_cache if not c["hw"]], best_params)

    print("\n=== GP-BO RESULTS (OPTIMIZED STRICTLY ON VAL, ZERO TEST LEAK) ===", flush=True)
    print(f"  Best VAL params: {best_params} -> VAL F1 = {best_f1:.2f}% (vs Base 80.03%)", flush=True)
    print(f"  Rank-5 TEST (162): Base={base_r5['f1_pct']:.2f}% -> GP-BO={bo_r5['f1_pct']:.2f}% (P={bo_r5['precision_pct']:.2f}% R={bo_r5['recall_pct']:.2f}% Ori={bo_r5['ori_acc_pct']:.2f}%)", flush=True)
    print(f"    Printed (126):   F1={bo_r5_prt['f1_pct']:.2f}% | HW (36): F1={bo_r5_hw['f1_pct']:.2f}%", flush=True)
    print(f"  Gold-16 TEST:      Base={base_gold['f1_pct']:.2f}% -> GP-BO={bo_gold['f1_pct']:.2f}% (P={bo_gold['precision_pct']:.2f}% R={bo_gold['recall_pct']:.2f}% Ori={bo_gold['ori_acc_pct']:.2f}%)", flush=True)
    print(f"  Gold-16 (bth<=.30): F1={bo_gold_hir['f1_pct']:.2f}% (P={bo_gold_hir['precision_pct']:.2f}% R={bo_gold_hir['recall_pct']:.2f}%)", flush=True)

    out_report = {
        "best_val_f1_pct": best_f1,
        "best_params": best_params,
        "baseline_params": base_params,
        "r5_test_base": base_r5,
        "r5_test_gpbo": bo_r5,
        "r5_test_gpbo_printed": bo_r5_prt,
        "r5_test_gpbo_hw": bo_r5_hw,
        "gold16_base": base_gold,
        "gold16_gpbo": bo_gold,
        "gold16_gpbo_bth030": bo_gold_hir,
        "trials": trials,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (OUT_DIR / "gp_bo_postproc_summary.json").write_text(json.dumps(out_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT_DIR / "gold16_gpbo_preds.json").write_text(json.dumps(bo_gold_preds, ensure_ascii=False), encoding="utf-8")
    print(f"[SAVED] {OUT_DIR / 'gp_bo_postproc_summary.json'} ({out_report['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
