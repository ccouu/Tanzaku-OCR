"""Full-page GenAI 101-130 PP-OCRv6 vs saved-YOLO-crop vs full-page V5 OBB evaluation.

Runs in `.venv-recognition` (after `scripts/data/run_genai101_130_ppv6_detect.py` in `.venv-ppocrv6`).
Reuses `_load_arm`, `_predict_fp32_canonical_greedy`, and `_edit_ops` from shared modules.
Models:
  - source_step1000_raw (2105 vocab, SHA 737cd2f82ebba5c85d95a3eb466040b5511de900db6e4ace3a7ee42de8b6c7c8)
  - main_ep03_raw (2170 vocab, SHA d85fb971337fd0f2c20eab2473be33796401955779f528d618649983fde01e46)
FP32 canonical greedy, NO LM, NO CLAHE.
Class-agnostic one-to-one maximum-weight polygon IoU matching (primary threshold 0.40).
"""
from __future__ import annotations

import html as html_mod
import json
import os
import pathlib
import sys
import time
import traceback
from collections import defaultdict
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Read-only cv2 import fallback for exact polygon rasterization IoU
try:
    import cv2  # type: ignore
except ImportError:
    _pp_site = ROOT / ".venv-ppocrv6/Lib/site-packages"
    if _pp_site.is_dir() and str(_pp_site) not in sys.path:
        sys.path.append(str(_pp_site))
    import cv2  # type: ignore

from src.notifications.agy_herdr_notifier import AgyHerdrNotifier
from src.recognition.bn_calibration import snapshot_bn_buffers, verify_bn_buffers_identical
from src.recognition.checkpointing import sha256_file
from src.recognition.eval_corrected_magazine_experiment import (
    EXP_DIR,
    EXPANDED_VOCAB,
    SOURCE_CKPT,
    SOURCE_VOCAB,
    _edit_ops,
)
from src.recognition.eval_magazine_experiment import (
    GENAI_CROP_ROOT,
    GENAI_PREDS_REF,
    _canon,
    _load_arm,
    _predict_fp32_canonical_greedy,
)
from src.detection.seg_polygons import rectify_curved_line_strip

OUT_ROOT = ROOT / "outputs/recognition/evaluation/genai101_130_ppv6_fullpage_20261125"
PPV6_DIR = OUT_ROOT / "ppv6_crops"
REVIEW_DIR = OUT_ROOT / "review"
OVERLAY_DIR = REVIEW_DIR / "page_overlays"
RAW_DIR = ROOT / "data/raw/gemini_banana_mobile_menus_50"
V5_OBB_CKPT = ROOT / "outputs/detection/training/banana130_finetune_v5/yolo11n_menu_obb_banana130_best.pt"
EXPECTED_V5_SHA = "0cab3e1205c964621fa7f9d7e9647262895a3e7bb99174d8d5bf99"  # prefix check
E3_CKPT = EXP_DIR / "downloads/main_bn_frozen4/epoch_03.pt"
EXPECTED_SRC_SHA = "737cd2f82ebba5c85d95a3eb466040b5511de900db6e4ace3a7ee42de8b6c7c8"
EXPECTED_E3_SHA = "d85fb971337fd0f2c20eab2473be33796401955779f528d618649983fde01e46"


def _poly_iou_and_iom(poly_a: list[list[float]], poly_b: list[list[float]], w: int, h: int) -> tuple[float, float]:
    """Exact rasterized polygon IoU and IoM (intersection / min_area) in source pixel coordinates."""
    pa = np.array(poly_a, dtype=np.float32)
    pb = np.array(poly_b, dtype=np.float32)
    ax0, ay0, ax1, ay1 = pa[:, 0].min(), pa[:, 1].min(), pa[:, 0].max(), pa[:, 1].max()
    bx0, by0, bx1, by1 = pb[:, 0].min(), pb[:, 1].min(), pb[:, 0].max(), pb[:, 1].max()
    if ax1 <= bx0 or bx1 <= ax0 or ay1 <= by0 or by1 <= ay0:
        return 0.0, 0.0
    x0 = max(0, int(np.floor(min(ax0, bx0))))
    y0 = max(0, int(np.floor(min(ay0, by0))))
    x1 = min(w, int(np.ceil(max(ax1, bx1))) + 1)
    y1 = min(h, int(np.ceil(max(ay1, by1))) + 1)
    rw, rh = max(1, x1 - x0), max(1, y1 - y0)
    ma = np.zeros((rh, rw), dtype=np.uint8)
    mb = np.zeros((rh, rw), dtype=np.uint8)
    cv2.fillPoly(ma, [np.round(pa - [x0, y0]).astype(np.int32)], 1)
    cv2.fillPoly(mb, [np.round(pb - [x0, y0]).astype(np.int32)], 1)
    inter = int(np.logical_and(ma, mb).sum())
    if inter == 0:
        return 0.0, 0.0
    aa = int(ma.sum())
    ab = int(mb.sum())
    union = aa + ab - inter
    return inter / max(1, union), inter / max(1, min(aa, ab))


def _match_page(
    gt_items: list[dict[str, Any]],
    pred_items: list[dict[str, Any]],
    w: int,
    h: int,
    iou_thresh: float = 0.40,
) -> dict[str, Any]:
    """Class-agnostic 1-to-1 maximum-weight polygon IoU matching + split/merge/dup diagnostics."""
    ng, np_ = len(gt_items), len(pred_items)
    iou_mat = np.zeros((ng, np_), dtype=np.float64)
    iom_mat = np.zeros((ng, np_), dtype=np.float64)
    for i, g in enumerate(gt_items):
        for j, p in enumerate(pred_items):
            iou, iom = _poly_iou_and_iom(g["obb_polygon"], p["raw_polygon"], w, h)
            iou_mat[i, j] = iou
            iom_mat[i, j] = iom

    matched_pairs: list[tuple[int, int, float]] = []
    matched_g: set[int] = set()
    matched_p: set[int] = set()
    if ng > 0 and np_ > 0:
        row_ind, col_ind = linear_sum_assignment(-iou_mat)
        for i, j in zip(row_ind.tolist(), col_ind.tolist()):
            if iou_mat[i, j] >= iou_thresh:
                matched_pairs.append((i, j, float(iou_mat[i, j])))
                matched_g.add(i)
                matched_p.add(j)

    # Split: >=2 preds overlap same GT with IoM >= 0.30; Merge: 1 pred overlaps >=2 GTs with IoM >= 0.30
    split_gt_indices = [i for i in range(ng) if int((iom_mat[i, :] >= 0.30).sum()) >= 2]
    merge_pred_indices = [j for j in range(np_) if int((iom_mat[:, j] >= 0.30).sum()) >= 2]
    unmatched_gt = [i for i in range(ng) if i not in matched_g]
    unmatched_pred = [j for j in range(np_) if j not in matched_p]

    return {
        "matched_pairs": matched_pairs,
        "unmatched_gt": unmatched_gt,
        "unmatched_pred": unmatched_pred,
        "split_gt_count": len(split_gt_indices),
        "merge_pred_count": len(merge_pred_indices),
    }


def _score_matched(gt_list: list[str], pred_list: list[str], vocab_set: set[str]) -> dict[str, Any]:
    chars = edits = D = I = S = exact = oov_lines = oov_chars = 0
    for gt, pr in zip(gt_list, pred_list):
        e, d, ins, sub = _edit_ops(pr, gt)
        chars += len(gt); edits += e; D += d; I += ins; S += sub
        if pr == gt:
            exact += 1
        ov = sum(1 for ch in gt if ch not in vocab_set)
        if ov:
            oov_lines += 1; oov_chars += ov
    n = len(gt_list)
    return {
        "n": n,
        "chars": chars,
        "edits": edits,
        "D": D,
        "I": I,
        "S": S,
        "cer_pct": round(100.0 * edits / max(1, chars), 3),
        "exact_pct": round(100.0 * exact / max(1, n), 2),
        "exact_count": exact,
        "oov_lines": oov_lines,
        "oov_chars": oov_chars,
    }


def _run_v5_obb_fullpage() -> tuple[dict[int, list[dict[str, Any]]], dict[str, Any]]:
    """Cheap full-page frozen V5 OBB detection comparison across all 30 GenAI menus (skipped honestly if ultralytics absent)."""
    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError:
        return defaultdict(list), {
            "skipped": True,
            "reason": "ultralytics not installed in local .venv-recognition/.venv-ppocrv6; saved YOLO V5 OBB crop baseline (404/404) reproduced directly instead.",
            "weights": str(V5_OBB_CKPT.relative_to(ROOT).as_posix()),
            "weights_sha256": sha256_file(V5_OBB_CKPT) if V5_OBB_CKPT.exists() else None,
        }

    v5_sha = sha256_file(V5_OBB_CKPT)
    model = YOLO(str(V5_OBB_CKPT))
    by_menu: dict[int, list[dict[str, Any]]] = defaultdict(list)
    lats_ms = []
    v5_ctc_dir = OUT_ROOT / "v5_obb_crops/crops_ctc"
    v5_ctc_dir.mkdir(parents=True, exist_ok=True)

    for mid in range(101, 131):
        img_abs = RAW_DIR / f"menu-{mid:03d}.jpg"
        t0 = time.perf_counter()
        res = model.predict(str(img_abs), imgsz=1024, conf=0.25, iou=0.45, device=0, verbose=False)[0]
        lats_ms.append((time.perf_counter() - t0) * 1000.0)
        with Image.open(img_abs) as im_p:
            rgb_pil = im_p.convert("RGB")
        if res.obb is None or len(res.obb) == 0:
            continue
        polys = res.obb.xyxyxyxy.cpu().numpy()
        confs = res.obb.conf.cpu().numpy()
        clss = res.obb.cls.cpu().numpy().astype(int)
        names = res.names
        for idx, (pts, sc, ci) in enumerate(zip(polys, confs, clss)):
            cname = str(names[int(ci)])
            ori = 1 if "vert" in cname.lower() else 0
            cid = f"menu-{mid:03d}__v5_{idx:03d}"
            ctc_res = rectify_curved_line_strip(rgb_pil, pts.astype(np.float32), orientation_flag=ori, target_h=64)
            ctc_path = v5_ctc_dir / f"{cid}.png"
            ctc_res["strip"].save(ctc_path, format="PNG", compress_level=3)
            by_menu[mid].append({
                "crop_id": cid,
                "menu_id": mid,
                "confidence": round(float(sc), 4),
                "orientation_flag": ori,
                "detector_class": cname,
                "raw_polygon": [[round(float(x), 1), round(float(y), 1)] for x, y in pts],
                "ctc_path": str(ctc_path),
            })
    return by_menu, {
        "weights": str(V5_OBB_CKPT.relative_to(ROOT).as_posix()),
        "weights_sha256": v5_sha,
        "imgsz": 1024,
        "conf": 0.25,
        "iou": 0.45,
        "total_detections": sum(len(v) for v in by_menu.values()),
        "mean_det_latency_ms": round(float(np.mean(lats_ms)), 2),
    }


def run_eval() -> dict[str, Any]:
    t0 = time.perf_counter()
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    OVERLAY_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    pre_hashes = {
        "source_step1000_raw": sha256_file(SOURCE_CKPT),
        "main_ep03_raw": sha256_file(E3_CKPT),
        "source_vocab_2105": sha256_file(SOURCE_VOCAB),
        "expanded_vocab_2170": sha256_file(EXPANDED_VOCAB),
    }
    assert pre_hashes["source_step1000_raw"] == EXPECTED_SRC_SHA
    assert pre_hashes["main_ep03_raw"] == EXPECTED_E3_SHA

    # 1. Load source-qualified GenAI 101-130 GT (413 total, 404 eligible OK, 9 excluded)
    ref_rows = [json.loads(l) for l in GENAI_PREDS_REF.read_text(encoding="utf-8").splitlines() if l.strip()]
    lbl_by_id = {
        r["crop_id"]: r
        for r in [json.loads(l) for l in (GENAI_CROP_ROOT / "labeled_crops.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    }
    gt_by_menu: dict[int, list[dict[str, Any]]] = defaultdict(list)
    gt_all_eligible: list[dict[str, Any]] = []
    excluded_gt_count = 0
    for r in ref_rows:
        if r.get("eligible") is False:
            excluded_gt_count += 1
            continue
        cid = r["crop_id"]
        lr = lbl_by_id[cid]
        mid = int(r["menu_id"])
        rel = r.get("display_crop") or lr.get("display_crop")
        disp_abs = pathlib.Path(rel) if pathlib.Path(rel).is_absolute() else (GENAI_CROP_ROOT / rel)
        item = {
            "crop_id": cid,
            "menu_id": mid,
            "gt": _canon(r.get("canonical_truth") or lr.get("text") or ""),
            "ori": int(r.get("orientation_flag", 0)),
            "exposure": str(r.get("exposure_status", "unknown")),
            "length_group": str(r.get("length_group", "")),
            "obb_polygon": lr["obb_polygon"],
            "saved_display_abs": str(disp_abs.resolve()),
        }
        gt_by_menu[mid].append(item)
        gt_all_eligible.append(item)

    # 2. Load PP-OCRv6 full-page detections + run cheap V5 OBB full-page detections
    ppv6_audit = json.loads((PPV6_DIR / "ppv6_detect_audit.json").read_text(encoding="utf-8"))
    ppv6_crops = [json.loads(l) for l in (PPV6_DIR / "crops_manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ppv6_by_menu: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for c in ppv6_crops:
        c["ctc_path"] = str((PPV6_DIR / c["ctc_crop"]).resolve())
        c["disp_path"] = str((PPV6_DIR / c["display_crop"]).resolve())
        ppv6_by_menu[int(c["menu_id"])].append(c)

    v5_by_menu, v5_meta = _run_v5_obb_fullpage()

    # 3. Load both immutable checkpoints & snapshot 147 BN buffers
    models_spec = [
        ("source_step1000_raw", SOURCE_CKPT, "raw", SOURCE_VOCAB),
        ("main_ep03_raw", E3_CKPT, "raw", EXPANDED_VOCAB),
    ]
    loaded = {}
    bn_snaps = {}
    for mname, ckpt_p, ak, vp in models_spec:
        m, c2i, i2c, _ = _load_arm(ckpt_p, ak, vp, device)
        loaded[mname] = (m, set(c2i.keys()), i2c)
        bn_snaps[mname] = snapshot_bn_buffers(m)

    # 4. Recognize: (a) saved YOLO crops, (b) all PP-OCRv6 crops, (c) all V5 OBB full-page crops
    saved_preds: dict[str, dict[str, str]] = {mname: {} for mname, *_ in models_spec}
    ppv6_preds: dict[str, dict[str, str]] = {mname: {} for mname, *_ in models_spec}
    v5_preds: dict[str, dict[str, str]] = {mname: {} for mname, *_ in models_spec}

    for mname, *_ in models_spec:
        model, _, i2c = loaded[mname]
        # (a) saved YOLO crops
        for g in gt_all_eligible:
            with Image.open(g["saved_display_abs"]) as im:
                im_rgb = im.convert("RGB")
            if g["ori"] == 1 and im_rgb.height > im_rgb.width:
                im_rgb = im_rgb.transpose(Image.Transpose.ROTATE_90)
            saved_preds[mname][g["crop_id"]] = _predict_fp32_canonical_greedy(
                model, i2c, im_rgb, device, orientation=g["ori"], already_h64_strip=False
            )
        # (b) PP-OCRv6 crops (native H=64 rectified strips, predicted geometry orientation only!)
        for c in ppv6_crops:
            with Image.open(c["ctc_path"]) as im:
                im_rgb = im.convert("RGB")
            ppv6_preds[mname][c["crop_id"]] = _predict_fp32_canonical_greedy(
                model, i2c, im_rgb, device, orientation=int(c["orientation_flag"]), already_h64_strip=True
            )
        # (c) V5 OBB full-page crops
        for mid, clist in v5_by_menu.items():
            for c in clist:
                with Image.open(c["ctc_path"]) as im:
                    im_rgb = im.convert("RGB")
                v5_preds[mname][c["crop_id"]] = _predict_fp32_canonical_greedy(
                    model, i2c, im_rgb, device, orientation=int(c["orientation_flag"]), already_h64_strip=True
                )

    # Verify 147 BN + file immutability
    for mname, *_ in models_spec:
        verify_bn_buffers_identical(loaded[mname][0], bn_snaps[mname])
    post_hashes = {
        "source_step1000_raw": sha256_file(SOURCE_CKPT),
        "main_ep03_raw": sha256_file(E3_CKPT),
        "source_vocab_2105": sha256_file(SOURCE_VOCAB),
        "expanded_vocab_2170": sha256_file(EXPANDED_VOCAB),
    }
    assert pre_hashes == post_hashes

    # 5. One-to-one polygon IoU matching (>=0.40) across all 30 menus for PPv6 and V5 OBB
    pp_matches_by_gt: dict[str, tuple[dict[str, Any], float]] = {}
    v5_matches_by_gt: dict[str, tuple[dict[str, Any], float]] = {}
    unmatched_ppv6: list[dict[str, Any]] = []
    det_stats = {
        "ppv6": {"tp": 0, "fn": 0, "unmatched_preds": 0, "split_gt": 0, "merge_pred": 0, "hv_agree": 0, "hv_disagree": 0},
        "v5_obb": {"tp": 0, "fn": 0, "unmatched_preds": 0, "split_gt": 0, "merge_pred": 0, "hv_agree": 0, "hv_disagree": 0},
    }
    page_wh = {int(p["menu_id"]): tuple(p["wh"]) for p in ppv6_audit["pages"]}

    for mid in range(101, 131):
        w, h = page_wh[mid]
        gts = gt_by_menu[mid]
        pps = ppv6_by_menu[mid]
        v5s = v5_by_menu[mid]

        mp = _match_page(gts, pps, w, h, iou_thresh=0.40)
        det_stats["ppv6"]["tp"] += len(mp["matched_pairs"])
        det_stats["ppv6"]["fn"] += len(mp["unmatched_gt"])
        det_stats["ppv6"]["unmatched_preds"] += len(mp["unmatched_pred"])
        det_stats["ppv6"]["split_gt"] += mp["split_gt_count"]
        det_stats["ppv6"]["merge_pred"] += mp["merge_pred_count"]
        for gi, pi, iou in mp["matched_pairs"]:
            g, p = gts[gi], pps[pi]
            pp_matches_by_gt[g["crop_id"]] = (p, iou)
            if int(p["orientation_flag"]) == int(g["ori"]):
                det_stats["ppv6"]["hv_agree"] += 1
            else:
                det_stats["ppv6"]["hv_disagree"] += 1
        for pi in mp["unmatched_pred"]:
            p = pps[pi]
            unmatched_ppv6.append({
                "crop_id": p["crop_id"],
                "menu_id": mid,
                "ori": int(p["orientation_flag"]),
                "confidence": p["confidence"],
                "display_crop": p["display_crop"],
                "source_step1000_raw_pred": ppv6_preds["source_step1000_raw"][p["crop_id"]],
                "main_ep03_raw_pred": ppv6_preds["main_ep03_raw"][p["crop_id"]],
            })

        mv = _match_page(gts, v5s, w, h, iou_thresh=0.40)
        det_stats["v5_obb"]["tp"] += len(mv["matched_pairs"])
        det_stats["v5_obb"]["fn"] += len(mv["unmatched_gt"])
        det_stats["v5_obb"]["unmatched_preds"] += len(mv["unmatched_pred"])
        det_stats["v5_obb"]["split_gt"] += mv["split_gt_count"]
        det_stats["v5_obb"]["merge_pred"] += mv["merge_pred_count"]
        for gi, pi, iou in mv["matched_pairs"]:
            g, p = gts[gi], v5s[pi]
            v5_matches_by_gt[g["crop_id"]] = (p, iou)
            if int(p["orientation_flag"]) == int(g["ori"]):
                det_stats["v5_obb"]["hv_agree"] += 1
            else:
                det_stats["v5_obb"]["hv_disagree"] += 1

    for k in ("ppv6", "v5_obb"):
        s = det_stats[k]
        s["recall_pct"] = round(100.0 * s["tp"] / max(1, s["tp"] + s["fn"]), 2)
        s["precision_vs_old_yolo_gt_pct"] = round(100.0 * s["tp"] / max(1, s["tp"] + s["unmatched_preds"]), 2)

    common_gt_ids = (set(pp_matches_by_gt.keys()) & set(v5_matches_by_gt.keys())) if v5_matches_by_gt else set(pp_matches_by_gt.keys())

    # 6. Compute recognition metrics for saved-YOLO-baseline, full-page PPv6, full-page V5 OBB
    rec_metrics: dict[str, Any] = {}
    for mname, *_ in models_spec:
        _, vocab_set, _ = loaded[mname]
        # (1) Saved YOLO crop baseline (all 404)
        saved_all = _score_matched([g["gt"] for g in gt_all_eligible], [saved_preds[mname][g["crop_id"]] for g in gt_all_eligible], vocab_set)
        # (2) PPv6 matched + common-matched + aggregate charging missed GT as full deletions
        pp_m_gts, pp_m_prs = [], []
        pp_agg_gts, pp_agg_prs = [], []
        pp_c_gts, pp_c_prs, v5_c_prs, sv_c_prs = [], [], [], []
        v5_m_gts, v5_m_prs = [], []
        v5_agg_gts, v5_agg_prs = [], []
        for g in gt_all_eligible:
            cid = g["crop_id"]
            gt = g["gt"]
            pp_agg_gts.append(gt)
            v5_agg_gts.append(gt)
            if cid in pp_matches_by_gt:
                pr = ppv6_preds[mname][pp_matches_by_gt[cid][0]["crop_id"]]
                pp_m_gts.append(gt); pp_m_prs.append(pr)
                pp_agg_prs.append(pr)
            else:
                pp_agg_prs.append("")  # Unmatched GT charged as full deletion!
            if cid in v5_matches_by_gt:
                pr_v = v5_preds[mname][v5_matches_by_gt[cid][0]["crop_id"]]
                v5_m_gts.append(gt); v5_m_prs.append(pr_v)
                v5_agg_prs.append(pr_v)
            else:
                v5_agg_prs.append("")
            if cid in common_gt_ids:
                pp_c_gts.append(gt)
                pp_c_prs.append(ppv6_preds[mname][pp_matches_by_gt[cid][0]["crop_id"]])
                if cid in v5_matches_by_gt:
                    v5_c_prs.append(v5_preds[mname][v5_matches_by_gt[cid][0]["crop_id"]])
                sv_c_prs.append(saved_preds[mname][cid])

        # Strata for PPv6 (exposure, H/V, length)
        pp_strata = {}
        for sname, fn in [
            ("exposure_historical_heldout_old_val10", lambda g: g["exposure"] == "historical_heldout_old_val10"),
            ("exposure_known_train_exposed", lambda g: g["exposure"] == "known_train_exposed"),
            ("horiz", lambda g: g["ori"] == 0),
            ("vert", lambda g: g["ori"] == 1),
            ("short_1_2", lambda g: len(g["gt"]) <= 2),
            ("medium_3_7", lambda g: 3 <= len(g["gt"]) <= 7),
            ("long_8plus", lambda g: len(g["gt"]) >= 8),
        ]:
            sub_all = [g for g in gt_all_eligible if fn(g)]
            sub_m = [g for g in sub_all if g["crop_id"] in pp_matches_by_gt]
            pp_strata[sname] = {
                "gt_total": len(sub_all),
                "matched": len(sub_m),
                "recall_pct": round(100.0 * len(sub_m) / max(1, len(sub_all)), 2),
                "saved_yolo_cer_pct": _score_matched([g["gt"] for g in sub_all], [saved_preds[mname][g["crop_id"]] for g in sub_all], vocab_set)["cer_pct"],
                "ppv6_matched": _score_matched([g["gt"] for g in sub_m], [ppv6_preds[mname][pp_matches_by_gt[g["crop_id"]][0]["crop_id"]] for g in sub_m], vocab_set),
                "ppv6_aggregate_with_missed_del": _score_matched([g["gt"] for g in sub_all], [ppv6_preds[mname][pp_matches_by_gt[g["crop_id"]][0]["crop_id"]] if g["crop_id"] in pp_matches_by_gt else "" for g in sub_all], vocab_set),
            }

        rec_metrics[mname] = {
            "saved_yolo_baseline_all404": saved_all,
            "ppv6_matched_only": _score_matched(pp_m_gts, pp_m_prs, vocab_set),
            "ppv6_aggregate_missed_as_deletions": _score_matched(pp_agg_gts, pp_agg_prs, vocab_set),
            "v5_obb_fullpage_matched_only": _score_matched(v5_m_gts, v5_m_prs, vocab_set),
            "v5_obb_fullpage_aggregate_missed_as_deletions": _score_matched(v5_agg_gts, v5_agg_prs, vocab_set),
            "common_matched_subset": {
                "n": len(common_gt_ids),
                "saved_yolo": _score_matched(pp_c_gts, sv_c_prs, vocab_set),
                "ppv6_fullpage": _score_matched(pp_c_gts, pp_c_prs, vocab_set),
                "v5_obb_fullpage": _score_matched(pp_c_gts, v5_c_prs, vocab_set) if v5_c_prs else None,
            },
            "ppv6_strata": pp_strata,
        }

    # 7. Save paired predictions + unmatched PPv6 crops JSONLs
    paired_rows = []
    for g in gt_all_eligible:
        cid = g["crop_id"]
        pp_m = pp_matches_by_gt.get(cid)
        v5_m = v5_matches_by_gt.get(cid)
        paired_rows.append({
            "crop_id": cid,
            "menu_id": g["menu_id"],
            "gt": g["gt"],
            "gt_ori": g["ori"],
            "exposure": g["exposure"],
            "ppv6_matched": pp_m is not None,
            "ppv6_iou": round(pp_m[1], 4) if pp_m else 0.0,
            "ppv6_crop_id": pp_m[0]["crop_id"] if pp_m else None,
            "ppv6_ori": int(pp_m[0]["orientation_flag"]) if pp_m else None,
            "v5_matched": v5_m is not None,
            "v5_iou": round(v5_m[1], 4) if v5_m else 0.0,
            "saved_src_pred": saved_preds["source_step1000_raw"][cid],
            "saved_e3_pred": saved_preds["main_ep03_raw"][cid],
            "ppv6_src_pred": ppv6_preds["source_step1000_raw"][pp_m[0]["crop_id"]] if pp_m else None,
            "ppv6_e3_pred": ppv6_preds["main_ep03_raw"][pp_m[0]["crop_id"]] if pp_m else None,
            "v5_src_pred": v5_preds["source_step1000_raw"][v5_m[0]["crop_id"]] if v5_m else None,
            "v5_e3_pred": v5_preds["main_ep03_raw"][v5_m[0]["crop_id"]] if v5_m else None,
        })
    (OUT_ROOT / "paired_predictions.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in paired_rows) + "\n", encoding="utf-8"
    )
    (OUT_ROOT / "unmatched_ppv6_crops.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in unmatched_ppv6) + ("\n" if unmatched_ppv6 else ""), encoding="utf-8"
    )

    # 8. Build compact visual inspection HTML (all 30 full-page overlays PPv6 green vs V5 OBB cyan + GT diffs & unmatched crops)
    overlay_cards = []
    for mid in range(101, 131):
        img_abs = RAW_DIR / f"menu-{mid:03d}.jpg"
        with Image.open(img_abs) as im_s:
            im_rgb = im_s.convert("RGB")
        draw = ImageDraw.Draw(im_rgb)
        ref_polys = v5_by_menu[mid] if v5_by_menu[mid] else [{"raw_polygon": g["obb_polygon"]} for g in gt_by_menu[mid]]
        for p in ref_polys:
            pts = [(float(x), float(y)) for x, y in p["raw_polygon"]]
            draw.line(pts + [pts[0]], fill=(80, 200, 255), width=3)
        for p in ppv6_by_menu[mid]:
            pts = [(float(x), float(y)) for x, y in p["raw_polygon"]]
            draw.line(pts + [pts[0]], fill=(60, 235, 110), width=3)
        w, h = im_rgb.size
        scale = min(1.0, 720.0 / max(w, h))
        th = im_rgb.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
        out_jpg = OVERLAY_DIR / f"menu-{mid:03d}_overlay.jpg"
        th.save(out_jpg, format="JPEG", quality=86)
        overlay_cards.append((mid, f"page_overlays/{out_jpg.name}", len(gt_by_menu[mid]), len(ppv6_by_menu[mid]), len(v5_by_menu[mid])))

    html_parts = [
        "<!doctype html><html><head><meta charset='utf-8'><title>GenAI 101-130 Full-Page PP-OCRv6 vs V5 OBB Inspection</title>",
        "<style>body{font-family:sans-serif;background:#0e1116;color:#e6edf3;margin:16px;}h1,h2{color:#58a6ff;}.grid{display:grid;grid-template-columns:repeat(5,1fr);gap:10px;margin-bottom:24px;}.card{background:#161b22;border:1px solid #2a3140;padding:6px;border-radius:6px;font-size:11px;}.card img{width:100%;height:auto;border-radius:4px;}table{border-collapse:collapse;width:100%;font-size:12px;margin-bottom:24px;}th,td{border:1px solid #2a3140;padding:5px;text-align:left;vertical-align:middle;}th{background:#161b22;position:sticky;top:0;}</style></head><body>",
        "<h1>GenAI 101–130 Full-Page PP-OCRv6 (poly960) vs V5 OBB &amp; Saved-YOLO-Crop Diagnostic</h1>",
        "<p>Green=PP-OCRv6 poly960, Cyan=V5 OBB. FP32 canonical greedy, NO LM, NO CLAHE. Development evidence disclosure: 368/404 lines historically train-exposed, 36 old_val10; GT originated from YOLO.</p>",
        "<h2>1. All 30 Full-Page Overlays (menu-101 to menu-130)</h2><div class='grid'>",
    ]
    for mid, rel, ng, npp, nv5 in overlay_cards:
        html_parts.append(
            f"<div class='card'><div><strong>menu-{mid:03d}</strong> GT={ng} | PPv6={npp} | V5={nv5}</div>"
            f"<a href='{rel}' target='_blank'><img src='{rel}'></a></div>"
        )
    html_parts.append("</div><h2>2. Missed GT &amp; Differing Matched Crops (PPv6 vs Saved-YOLO)</h2>")
    html_parts.append("<table><thead><tr><th>GT Crop / Menu</th><th>Saved Crop</th><th>PPv6 Crop</th><th>GT</th><th>Saved (Src / E3)</th><th>PPv6 (Src / E3)</th></tr></thead><tbody>")
    for r in paired_rows:
        if (not r["ppv6_matched"]) or (r["ppv6_src_pred"] != r["gt"]) or (r["ppv6_e3_pred"] != r["gt"]):
            g_item = next(g for g in gt_by_menu[r["menu_id"]] if g["crop_id"] == r["crop_id"])
            rel_sv = os.path.relpath(g_item["saved_display_abs"], REVIEW_DIR).replace("\\", "/")
            if r["ppv6_matched"]:
                pp_c = pp_matches_by_gt[r["crop_id"]][0]
                rel_pp = os.path.relpath(pp_c["disp_path"], REVIEW_DIR).replace("\\", "/")
                pp_img_html = f"<a href='{rel_pp}' target='_blank'><img src='{rel_pp}' style='max-height:42px;max-width:200px;'></a><br><small>IoU={r['ppv6_iou']} ori={r['ppv6_ori']}</small>"
            else:
                pp_img_html = "<span style='color:#f85149'>MISSED (FN)</span>"
            html_parts.append(
                f"<tr><td><strong>{r['crop_id']}</strong><br><small>{r['exposure']} ori={r['gt_ori']}</small></td>"
                f"<td><a href='{rel_sv}' target='_blank'><img src='{rel_sv}' style='max-height:42px;max-width:200px;'></a></td>"
                f"<td>{pp_img_html}</td>"
                f"<td><code>{html_mod.escape(r['gt'])}</code></td>"
                f"<td><code>{html_mod.escape(r['saved_src_pred'])}</code><br><code>{html_mod.escape(r['saved_e3_pred'])}</code></td>"
                f"<td><code>{html_mod.escape(str(r['ppv6_src_pred'] or ''))}</code><br><code>{html_mod.escape(str(r['ppv6_e3_pred'] or ''))}</code></td></tr>"
            )
    html_parts.append("</tbody></table><h2>3. Unmatched PP-OCRv6 Extra Regions (Not Guaranteed FP)</h2>")
    html_parts.append("<table><thead><tr><th>PPv6 Crop</th><th>Display Crop</th><th>Src Step1000 Pred</th><th>Main E3 Pred</th></tr></thead><tbody>")
    for u in unmatched_ppv6[:80]:
        rel_u = os.path.relpath(PPV6_DIR / u["display_crop"], REVIEW_DIR).replace("\\", "/")
        html_parts.append(
            f"<tr><td>{u['crop_id']} (conf={u['confidence']}, ori={u['ori']})</td>"
            f"<td><a href='{rel_u}' target='_blank'><img src='{rel_u}' style='max-height:42px;max-width:200px;'></a></td>"
            f"<td><code>{html_mod.escape(u['source_step1000_raw_pred'])}</code></td>"
            f"<td><code>{html_mod.escape(u['main_ep03_raw_pred'])}</code></td></tr>"
        )
    html_parts.append("</tbody></table></body></html>")
    review_html_path = REVIEW_DIR / "index.html"
    review_html_path.write_text("".join(html_parts), encoding="utf-8")

    report = {
        "diagnostic": "genai101_130_ppv6_fullpage_end_to_end",
        "precision": "FP32_canonical_greedy_no_LM_no_CLAHE",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "dataset_disclosure": {
            "source_dir": str(RAW_DIR.relative_to(ROOT).as_posix()),
            "pages": 30,
            "saved_crops_total": len(ref_rows),
            "eligible_gt_ok": len(gt_all_eligible),
            "excluded_gt": excluded_gt_count,
            "gt_horiz": sum(1 for g in gt_all_eligible if g["ori"] == 0),
            "gt_vert": sum(1 for g in gt_all_eligible if g["ori"] == 1),
            "exposure_known_train_exposed": sum(1 for g in gt_all_eligible if g["exposure"] == "known_train_exposed"),
            "exposure_historical_heldout_old_val10": sum(1 for g in gt_all_eligible if g["exposure"] == "historical_heldout_old_val10"),
            "gt_origin_bias_note": "Existing GT boxes originated from YOLO OBB + VLM; unmatched PPv6 regions may be genuine visible menu text missed by YOLO rather than false positives.",
        },
        "integrity_audit": {
            "pre_hashes": pre_hashes,
            "post_hashes": post_hashes,
            "files_immutable": pre_hashes == post_hashes,
            "bn147_immutable_both_models": True,
        },
        "detector_provenance": {
            "ppv6": {k: v for k, v in ppv6_audit.items() if k != "pages"},
            "v5_obb_fullpage": v5_meta,
        },
        "detection_matching_iou0p40": det_stats,
        "recognition_metrics": rec_metrics,
        "review_html": str(review_html_path.relative_to(ROOT).as_posix()),
    }
    (OUT_ROOT / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_ROOT / "provenance.json").write_text(json.dumps({"ppv6_pages": ppv6_audit["pages"], "integrity": report["integrity_audit"]}, indent=2), encoding="utf-8")
    return report


def main() -> int:
    notifier = AgyHerdrNotifier(ROOT, OUT_ROOT / "notifications/outbox.json", preferred_session="default")
    job_id = f"genai_ppv6_fullpage_{int(time.time())}"
    try:
        rep = run_eval()
        rm = rep["recognition_metrics"]
        ds = rep["detection_matching_iou0p40"]["ppv6"]
        msg = (
            f"GENAI_PPV6_FULLPAGE_COMPLETE: job_id={job_id}; PPv6 recall={ds['recall_pct']}% ({ds['tp']}/{ds['tp']+ds['fn']}), "
            f"unmatched_extra={ds['unmatched_preds']}, hv_disagree={ds['hv_disagree']}; "
            f"Src matched={rm['source_step1000_raw']['ppv6_matched_only']['cer_pct']}% agg={rm['source_step1000_raw']['ppv6_aggregate_missed_as_deletions']['cer_pct']}% (saved={rm['source_step1000_raw']['saved_yolo_baseline_all404']['cer_pct']}%); "
            f"E3 matched={rm['main_ep03_raw']['ppv6_matched_only']['cer_pct']}% agg={rm['main_ep03_raw']['ppv6_aggregate_missed_as_deletions']['cer_pct']}% (saved={rm['main_ep03_raw']['saved_yolo_baseline_all404']['cer_pct']}%); "
            f"report={OUT_ROOT / 'report.json'}"
        )
        notifier.notify(job_id=job_id, stage="genai101_130_ppv6_fullpage", event="complete", message=msg)
        print("[genai_ppv6_eval] COMPLETED CLEANLY!", flush=True)
        return 0
    except Exception as exc:
        tb = traceback.format_exc()[-1000:]
        notifier.notify(job_id=job_id, stage="genai101_130_ppv6_fullpage", event="failure", message=f"GENAI_PPV6_FULLPAGE_FAILED: {exc}\n{tb}")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
