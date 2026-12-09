#!/usr/bin/env python3
"""Gaussian Process Bayesian Optimization (Matérn-5/2 + Expected Improvement)
for PP-OCRv6 DBNet boundary box & multiline-split parameters:
  - thresh         in [0.12, 0.35] (baseline 0.20)
  - box_thresh     in [0.30, 0.60] (baseline 0.45, iOS 0.35)
  - unclip_ratio   in [1.00, 1.80] (baseline 1.40)
  - cross_thresh   in [0.35, 0.65] (baseline 0.48)
  - valley_thresh  in [0.30, 0.65] (baseline 0.45)

Optimizes strictly on 25 Batch 8 VAL pages (real end-to-end L4_v19 Page CER with
missed-line deletions + true-multiline split rate) and evaluates unbiased generalization
on 25 untouched Batch 8 TEST pages with both Greedy and GP-BO winning CharLM v5.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
from PIL import Image
from scipy.stats import norm
from scipy.stats.qmc import LatinHypercube
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.recognition.eval_l4_v16_vs_l4_v15 import B8_TEST, load_model
from scripts.recognition.eval_l4_v19_full_winning_decoder import WINNING_CFG
from scripts.recognition.optimize_decoder_gp_bo import B8_VAL, CHARLM_V5, V19_CKPT, V19_VOCAB, canon, edit_distance
from src.data.overlap_mask import min_area_rect_corners, order_obb_corners, warp_pipeline_crop_pair
from src.recognition.canonical_ctc import fold_parenthesis_logits
from src.recognition.char_lm_beam import ImmutableCharNGramLM, decode_with_config
from src.recognition.long_line_inference import bucket_image, stitch_window_logps, window_ranges
from src.recognition.preprocessing import normalize_crop_tensor

B8_VLM_LABELED = ROOT / "data/processed/recognition/retty_batch8_500jp_20261205/vlm_r35_pending/labeled_crops.jsonl"
B8_CROPS_MANIFEST = ROOT / "data/processed/recognition/retty_batch8_500jp_20261205/ppv6_crops/crops_manifest.jsonl"
B8_ORIENTED_DIR = ROOT / "data/processed/recognition/retty_batch8_500jp_20261205/oriented_sources"
PADDLE_PY = ROOT / ".venv-ppocrv6/Scripts/python.exe"
OUT_DIR = ROOT / "outputs/recognition/evaluation/ad_hoc/ppv6_dbnet_box_gp_bo_20261207"


def poly_aabb(pts: list[list[float]]) -> tuple[float, float, float, float]:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def aabb_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    ua = max(0.0, (a[2] - a[0]) * (a[3] - a[1])) + max(0.0, (b[2] - b[0]) * (b[3] - b[1])) - inter
    return inter / max(ua, 1e-6)


def aabb_overlap_ratio(pred_box: tuple[float, float, float, float], gt_box: tuple[float, float, float, float]) -> float:
    """Fraction of pred_box area falling inside gt_box."""
    ix0, iy0 = max(pred_box[0], gt_box[0]), max(pred_box[1], gt_box[1])
    ix1, iy1 = min(pred_box[2], gt_box[2]), min(pred_box[3], gt_box[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    pa = max(1e-6, (pred_box[2] - pred_box[0]) * (pred_box[3] - pred_box[1]))
    return inter / pa


def ori_from_polygon(pts: list[list[float]]) -> int:
    box = min_area_rect_corners(pts)
    _, w_est, h_est = order_obb_corners(box)
    return 1 if (w_est / max(1.0, h_est)) < 0.85 else 0


def select_eval_pages(n_val: int = 25, n_test: int = 25) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select n_val Batch 8 VAL pages and n_test Batch 8 TEST pages with GT polygons & true-newline multiline boxes."""
    # Map crop_id -> raw_polygon from crops_manifest
    poly_by_cid: dict[str, list[list[float]]] = {}
    for ln in B8_CROPS_MANIFEST.open(encoding="utf-8"):
        if not ln.strip():
            continue
        r = json.loads(ln)
        rp = r.get("raw_polygon") or r.get("obb_polygon")
        if rp:
            poly_by_cid[str(r["crop_id"])] = rp

    # Map page_id -> true-newline MULTILINE boxes from Gemini VLM
    true_ml_by_pid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ln in B8_VLM_LABELED.open(encoding="utf-8"):
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r.get("status") == "MULTILINE":
            txt = str(r.get("text") or "")
            if "\\n" in txt or "\n" in txt:
                rp = r.get("raw_polygon") or r.get("obb_polygon")
                if rp and len(rp) >= 3:
                    true_ml_by_pid[str(r["source_menu"])].append({
                        "crop_id": str(r["crop_id"]),
                        "aabb": poly_aabb(rp),
                        "text": txt,
                    })

    def build_split(manifest_path: Path, limit: int) -> list[dict[str, Any]]:
        by_pid: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for ln in manifest_path.open(encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            cid = str(r["crop_id"])
            pid = str(r.get("source_menu") or cid.split("__")[0])
            rp = poly_by_cid.get(cid)
            gt = canon(str(r.get("text") or r.get("canonical_text") or ""))
            if not rp or not gt:
                continue
            by_pid[pid].append({
                "crop_id": cid,
                "gt": gt,
                "aabb": poly_aabb(rp),
                "hw": bool(r.get("heavily_handwritten", False)),
            })
        pages = []
        for pid, gts in by_pid.items():
            img_p = B8_ORIENTED_DIR / f"{pid}.png"
            if not img_p.is_file() or len(gts) < 8:
                continue
            mls = true_ml_by_pid.get(pid, [])
            pages.append({
                "page_id": pid,
                "image_abs": str(img_p),
                "gt_crops": gts,
                "true_multiline": mls,
                "n_gt": len(gts),
                "n_ml": len(mls),
            })
        # Deterministic diverse selection: sort by (has_ml, n_ml, n_gt) descending, stride-pick top pages
        pages.sort(key=lambda x: (-min(x["n_ml"], 6), -x["n_gt"], x["page_id"]))
        return pages[:limit]

    return build_split(B8_VAL, n_val), build_split(B8_TEST, n_test)


@torch.inference_mode()
def recognize_strips_batch(
    model: torch.nn.Module,
    c2i: dict[str, int],
    i2c: dict[int, str],
    strips: list[tuple[Image.Image, int]],
    device: torch.device,
    lm: ImmutableCharNGramLM | None = None,
    batch_size: int = 64,
) -> list[str]:
    """Recognize a list of H64 RGB strips on GPU; Greedy if lm is None else GP-BO Winning CharLM v5."""
    if not strips:
        return []
    preds: list[str] = [""] * len(strips)
    by_bucket: dict[int, list[tuple[int, torch.Tensor, int, int]]] = defaultdict(list)
    long_items: list[tuple[int, Image.Image, int]] = []

    for idx, (strip, ori) in enumerate(strips):
        if strip.width > 512:
            long_items.append((idx, strip, ori))
        else:
            fitted, meta = bucket_image(strip, max_width=512)
            arr = np.asarray(fitted, dtype=np.float32) / 255.0
            x = normalize_crop_tensor(
                torch.from_numpy(arr).permute(2, 0, 1),
                "per_crop_std",
                std_floor=0.05,
                valid_width=strip.width,
            )
            by_bucket[int(meta["canvas"])].append((idx, x, ori, int(meta["input_length"])))

    def decode_lp(lp_t: torch.Tensor) -> str:
        if lm is None:
            ids = lp_t.argmax(-1).tolist()
            out, prev = [], 0
            for cid in ids:
                if cid != 0 and cid != prev:
                    out.append(i2c.get(cid, ""))
                prev = cid
            return canon("".join(out))
        return canon(decode_with_config(lp_t, i2c, WINNING_CFG, lm=lm)["text"])

    for group in by_bucket.values():
        for s in range(0, len(group), batch_size):
            chunk = group[s : s + batch_size]
            xs = torch.stack([g[1] for g in chunk], dim=0).to(device)
            oris = torch.tensor([g[2] for g in chunk], dtype=torch.long, device=device)
            lens = torch.tensor([g[3] for g in chunk], dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                raw = model(xs, oris, lens)
            raw = raw.float().cpu()
            pooled = fold_parenthesis_logits(raw, c2i, drop_aliases=False)
            lps = pooled.log_softmax(-1)
            for b_i, (orig_idx, _, _, valid_t) in enumerate(chunk):
                preds[orig_idx] = decode_lp(lps[:valid_t, b_i, :])

    for orig_idx, strip, ori in long_items:
        ranges = window_ranges(strip.width, max_width=512, overlap=100)
        win_lps = []
        for left, right in ranges:
            fitted, meta = bucket_image(strip.crop((left, 0, right, 64)), max_width=512)
            arr = np.asarray(fitted, dtype=np.float32) / 255.0
            x = normalize_crop_tensor(
                torch.from_numpy(arr).permute(2, 0, 1),
                "per_crop_std",
                std_floor=0.05,
                valid_width=right - left,
            )
            valid_t = int(meta["input_length"])
            raw = model(
                x[None].to(device),
                torch.tensor([ori], dtype=torch.long, device=device),
                torch.tensor([valid_t], dtype=torch.long),
            )[:valid_t, 0].float().cpu()
            pooled = fold_parenthesis_logits(raw[:, None, :], c2i, drop_aliases=False)[:, 0]
            win_lps.append(pooled.log_softmax(-1))
        preds[orig_idx] = decode_lp(stitch_window_logps(win_lps, ranges))

    return preds


def evaluate_dbnet_params(
    worker: subprocess.Popen,
    pages: list[dict[str, Any]],
    page_images: dict[str, Image.Image],
    model: torch.nn.Module,
    c2i: dict[str, int],
    i2c: dict[int, str],
    device: torch.device,
    params: dict[str, float],
    lm: ImmutableCharNGramLM | None = None,
) -> dict[str, Any]:
    req = {
        "page_ids": [p["page_id"] for p in pages],
        **params,
    }
    assert worker.stdin is not None and worker.stdout is not None
    worker.stdin.write(json.dumps(req) + "\n")
    worker.stdin.flush()
    resp = json.loads(worker.stdout.readline())
    assert resp.get("ok"), resp

    strips_to_run: list[tuple[Image.Image, int]] = []
    strip_gts: list[str] = []
    total_gt, matched_gt = 0, 0
    missed_chars = 0
    total_ml, split_ml = 0, 0
    total_pred_boxes = 0
    total_aniso_splits = 0

    for p in pages:
        pid = p["page_id"]
        rgb_pil = page_images[pid]
        pdata = resp["pages"][pid]
        polys: list[list[list[float]]] = pdata["polygons"]
        total_pred_boxes += len(polys)
        total_aniso_splits += int(pdata["anisotropic_splits"])
        pred_aabbs = [poly_aabb(poly) for poly in polys]

        # 1. Match each clean GT box to best predicted polygon (1-to-1 greedy by IoU >= 0.40)
        used_pred: set[int] = set()
        for gt_rec in p["gt_crops"]:
            total_gt += 1
            gt_box = gt_rec["aabb"]
            best_i, best_iou = -1, 0.0
            for pi, pb in enumerate(pred_aabbs):
                if pi in used_pred:
                    continue
                iou = aabb_iou(gt_box, pb)
                if iou > best_iou:
                    best_iou = iou
                    best_i = pi
            if best_i >= 0 and best_iou >= 0.40:
                used_pred.add(best_i)
                matched_gt += 1
                poly = polys[best_i]
                ori = ori_from_polygon(poly)
                neighbors = [polys[j] for j in range(len(polys)) if j != best_i]
                _, masked_strip, _ = warp_pipeline_crop_pair(
                    rgb_pil, poly, neighbors, ori,
                    margin=1.06, target_height=64, rotate_vertical=True,
                )
                strips_to_run.append((masked_strip, ori))
                strip_gts.append(gt_rec["gt"])
            else:
                missed_chars += len(gt_rec["gt"])

        # 2. Check how many known true-newline MULTILINE boxes are split into >=2 distinct predicted boxes
        for ml_rec in p["true_multiline"]:
            total_ml += 1
            ml_box = ml_rec["aabb"]
            inside_count = sum(1 for pb in pred_aabbs if aabb_overlap_ratio(pb, ml_box) >= 0.45)
            if inside_count >= 2:
                split_ml += 1

    preds = recognize_strips_batch(model, c2i, i2c, strips_to_run, device, lm=lm)
    matched_ed, matched_chars, matched_exact = 0, 0, 0
    for pr, gt in zip(preds, strip_gts):
        matched_ed += edit_distance(pr, gt)
        matched_chars += len(gt)
        if pr == gt:
            matched_exact += 1

    e2e_ed = matched_ed + missed_chars
    e2e_chars = matched_chars + missed_chars
    e2e_cer = 100.0 * e2e_ed / max(1, e2e_chars)
    matched_cer = 100.0 * matched_ed / max(1, matched_chars)
    recall = 100.0 * matched_gt / max(1, total_gt)
    ml_split_pct = 100.0 * split_ml / max(1, total_ml)
    # Composite objective: minimize E2E Page CER + 0.15 * unsplit multiline %
    objective = e2e_cer + 0.15 * (100.0 - ml_split_pct)

    return {
        "objective": round(objective, 4),
        "e2e_page_cer_pct": round(e2e_cer, 3),
        "matched_crop_cer_pct": round(matched_cer, 3),
        "matched_exact_pct": round(100.0 * matched_exact / max(1, matched_gt), 2),
        "gt_recall_pct": round(recall, 2),
        "matched_gt": matched_gt,
        "total_gt": total_gt,
        "true_ml_split_pct": round(ml_split_pct, 2),
        "split_ml": split_ml,
        "total_ml": total_ml,
        "total_pred_boxes": total_pred_boxes,
        "anisotropic_splits": total_aniso_splits,
        "params": {k: round(float(v), 4) for k, v in params.items()},
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    val_pages, test_pages = select_eval_pages(n_val=25, n_test=25)
    print(
        f"[PAGES] VAL={len(val_pages)} pages ({sum(p['n_gt'] for p in val_pages)} GT, {sum(p['n_ml'] for p in val_pages)} true-ML) | "
        f"TEST={len(test_pages)} pages ({sum(p['n_gt'] for p in test_pages)} GT, {sum(p['n_ml'] for p in test_pages)} true-ML)",
        flush=True,
    )

    pages_file = OUT_DIR / "eval_pages_list.json"
    all_pages_meta = [{"page_id": p["page_id"], "image_abs": p["image_abs"]} for p in (val_pages + test_pages)]
    pages_file.write_text(json.dumps(all_pages_meta, indent=2), encoding="utf-8")

    # Launch persistent PP-OCRv6 DBNet worker
    prob_cache_dir = OUT_DIR / "prob_cache"
    worker = subprocess.Popen(
        [str(PADDLE_PY), str(ROOT / "scripts/detection/dbnet_bo_worker.py"), str(prob_cache_dir), str(pages_file), "gpu:0"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=sys.stderr,
        text=True,
        cwd=ROOT,
    )
    ready_line = worker.stdout.readline() if worker.stdout else ""
    ready = json.loads(ready_line)
    assert ready.get("ready"), ready
    print(f"[WORKER] PP-OCRv6 cached {ready['cached_pages']} probability maps in {time.perf_counter() - t0:.1f}s", flush=True)

    # Preload RGB page images in RAM + load L4_v19 on GPU + CharLM v5
    page_images = {p["page_id"]: Image.open(p["image_abs"]).convert("RGB") for p in (val_pages + test_pages)}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vchars = list(json.loads(V19_VOCAB.read_text(encoding="utf-8"))["characters"])
    model, c2i, i2c = load_model(V19_CKPT, vchars, device)
    lm = ImmutableCharNGramLM.load_gz(CHARLM_V5)

    # 5D continuous search space
    names = ["thresh", "box_thresh", "unclip_ratio", "cross_thresh", "valley_thresh"]
    bounds = np.array(
        [
            [0.12, 0.35],  # thresh
            [0.30, 0.60],  # box_thresh
            [1.00, 1.80],  # unclip_ratio
            [0.35, 0.65],  # cross_thresh
            [0.30, 0.65],  # valley_thresh
        ],
        dtype=np.float64,
    )
    lo, hi = bounds[:, 0], bounds[:, 1]
    to_unit = lambda x: (x - lo) / (hi - lo)
    from_unit = lambda u: lo + np.clip(u, 0.0, 1.0) * (hi - lo)

    baseline_x = np.array([0.20, 0.45, 1.40, 0.48, 0.45], dtype=np.float64)
    ios_x = np.array([0.20, 0.35, 1.40, 0.48, 0.45], dtype=np.float64)
    lhs = LatinHypercube(d=len(names), seed=42)
    n_init, n_iter = 10, 25
    init_points = [baseline_x, ios_x] + [from_unit(u) for u in lhs.random(n=n_init - 2)]

    X_obs, y_obs, history = [], [], []

    def run_trial(idx: int, x: np.ndarray, phase: str) -> float:
        pdict = {k: float(v) for k, v in zip(names, x)}
        res = evaluate_dbnet_params(worker, val_pages, page_images, model, c2i, i2c, device, pdict, lm=None)
        X_obs.append(to_unit(x))
        y_obs.append(float(res["objective"]))
        rec = {"trial": idx, "phase": phase, **res}
        history.append(rec)
        print(
            f"[DBNET-BO {idx:02d}/{n_init + n_iter - 1:02d} {phase:4s}] "
            f"Obj={res['objective']:.3f} | E2E_CER={res['e2e_page_cer_pct']:.2f}% | "
            f"CropCER={res['matched_crop_cer_pct']:.2f}% | Rec={res['gt_recall_pct']:.1f}% | "
            f"ML_Split={res['true_ml_split_pct']:.1f}% ({res['split_ml']}/{res['total_ml']}) | "
            f"Boxes={res['total_pred_boxes']} | "
            f"th={pdict['thresh']:.2f} bth={pdict['box_thresh']:.2f} unc={pdict['unclip_ratio']:.2f} "
            f"cr={pdict['cross_thresh']:.2f} vl={pdict['valley_thresh']:.2f}",
            flush=True,
        )
        return float(res["objective"])

    try:
        for i, x in enumerate(init_points):
            run_trial(i, x, "init")

        rng = np.random.default_rng(142)
        for step in range(n_iter):
            X_arr = np.vstack(X_obs)
            y_arr = np.asarray(y_obs, dtype=np.float64)
            y_mean, y_std = float(y_arr.mean()), max(1e-6, float(y_arr.std()))
            y_norm = (y_arr - y_mean) / y_std

            kernel = (
                ConstantKernel(1.0, (1e-2, 1e2))
                * Matern(length_scale=np.ones(len(names)), length_scale_bounds=(0.05, 5.0), nu=2.5)
                + WhiteKernel(noise_level=1e-4, noise_level_bounds=(1e-6, 1e-1))
            )
            gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=3, random_state=42 + step)
            gp.fit(X_arr, y_norm)

            best_idx = int(np.argmin(y_norm))
            cands = np.vstack([
                rng.uniform(0.0, 1.0, size=(3072, len(names))),
                np.clip(X_arr[best_idx] + rng.normal(0.0, 0.08, size=(1024, len(names))), 0.0, 1.0),
            ])
            mu, sigma = gp.predict(cands, return_std=True)
            sigma = np.maximum(sigma, 1e-9)
            imp = float(y_norm[best_idx]) - mu - 0.01
            z = imp / sigma
            ei = imp * norm.cdf(z) + sigma * norm.pdf(z)
            run_trial(n_init + step, from_unit(cands[int(np.argmax(ei))]), "bo")

        best_val = min(history, key=lambda r: r["objective"])
        best_e2e_only = min(history, key=lambda r: r["e2e_page_cer_pct"])
        print(f"\n[VAL WINNER] Objective={best_val['objective']} E2E_CER={best_val['e2e_page_cer_pct']}% Params={best_val['params']}", flush=True)

        # Final unbiased evaluation on 25 untouched TEST pages (Greedy + Winning CharLM v5)
        test_configs = [
            ("baseline_ppv6_045", {k: float(v) for k, v in zip(names, baseline_x)}),
            ("ios_default_035", {k: float(v) for k, v in zip(names, ios_x)}),
            ("gp_bo_best_composite", best_val["params"]),
        ]
        if best_e2e_only["trial"] != best_val["trial"]:
            test_configs.append(("gp_bo_best_e2e_cer", best_e2e_only["params"]))

        test_results: dict[str, Any] = {}
        for cname, pdict in test_configs:
            r_g = evaluate_dbnet_params(worker, test_pages, page_images, model, c2i, i2c, device, pdict, lm=None)
            r_lm = evaluate_dbnet_params(worker, test_pages, page_images, model, c2i, i2c, device, pdict, lm=lm)
            test_results[cname] = {"greedy": r_g, "winning_charlm_v5": r_lm}
            print(
                f"\n=== HELD-OUT TEST (25 pages): {cname} ===\n"
                f"  Params: {pdict}\n"
                f"  Greedy: E2E_CER={r_g['e2e_page_cer_pct']:.2f}% | CropCER={r_g['matched_crop_cer_pct']:.2f}% | "
                f"Rec={r_g['gt_recall_pct']:.2f}% ({r_g['matched_gt']}/{r_g['total_gt']}) | "
                f"ML_Split={r_g['true_ml_split_pct']:.1f}% ({r_g['split_ml']}/{r_g['total_ml']}) | Boxes={r_g['total_pred_boxes']}\n"
                f"  CharLM: E2E_CER={r_lm['e2e_page_cer_pct']:.2f}% | CropCER={r_lm['matched_crop_cer_pct']:.2f}% | "
                f"Ex={r_lm['matched_exact_pct']:.2f}%",
                flush=True,
            )

        out = {
            "val_pages": len(val_pages),
            "test_pages": len(test_pages),
            "val_baseline": history[0],
            "val_ios_default": history[1],
            "val_best_composite": best_val,
            "val_best_e2e_cer": best_e2e_only,
            "heldout_test": test_results,
            "history": history,
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }
        out_json = OUT_DIR / "dbnet_box_gp_bo_report.json"
        out_json.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\n[DONE] Saved report -> {out_json} ({out['elapsed_sec']}s)", flush=True)
    finally:
        if worker.stdin:
            try:
                worker.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                worker.stdin.flush()
            except Exception:
                pass
        worker.wait(timeout=10)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
