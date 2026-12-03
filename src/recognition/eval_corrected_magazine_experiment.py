"""Local RTX 3070 FP32 canonical greedy evaluator for `l2_magazine_corrected_ppv6_real40_3x_bn_frozen4`.

Reuses `_load_arm` and `_predict_fp32_canonical_greedy` from `src/recognition/eval_magazine_experiment.py`.
Evaluates pinned Step1000 RAW, Stage A E4, Stage B E2, and Main E1..E4 (RAW & EMA) across:
- Corrected Magazine VAL (71), TEST (139), TRAIN200 (in-sample) — H/V, <=512/>512, OOV, per-page, new-char recall
- Retty300 VAL (174) & TEST (206)
- HFR (3,600) length (len_1, len_2, short_1_2, medium_3_7, long_8plus) & 3 views
- GenAI 101-130 (404) exposure & H/V
- Verified Blanks (25)
- Digits/Prices & Brackets probes
Builds `evaluation/report.json` and `evaluation/review/index.html` (with all 8 corrected v_IMG_*.jpg polygon overlays).
"""
from __future__ import annotations

import html as html_mod
import json
import os
import pathlib
import random
import re
import sys
import time
from collections import defaultdict
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.notifications.agy_herdr_notifier import AgyHerdrNotifier
from src.recognition.eval_bn_swap_diagnostic import _load_cohorts as _load_standing_cohorts
from src.recognition.eval_magazine_experiment import (
    _load_arm,
    _predict_fp32_canonical_greedy,
)
from src.recognition.manifest_schema import canonicalize_text

EXP_NAME = "l2_magazine_corrected_ppv6_real40_3x_bn_frozen4"
EXP_DIR = ROOT / "outputs/recognition/training_runs" / EXP_NAME
EVAL_DIR = EXP_DIR / "evaluation"
REVIEW_DIR = EVAL_DIR / "review"
OVERLAY_DIR = REVIEW_DIR / "page_overlays"

STEP1000_DIR = ROOT / "outputs/recognition/training_runs/l2_selected2105_short_recovery_1000"
SOURCE_CKPT = STEP1000_DIR / "downloads/short_recovery/step_1000.pt"
SOURCE_VOCAB = STEP1000_DIR / "payload/target_vocab_active.json"
EXPANDED_VOCAB = EXP_DIR / "payload/target_vocab_expanded.json"
NEW_CHAR_LEDGER = EXP_DIR / "payload/new_char_ledger.json"

MAG_DS_DIR = ROOT / "data/processed/recognition/magazine_ppv6_corrected_20261124"
MAG_CROPS_ROOT = MAG_DS_DIR / "ppv6_crops"
MAG_LABELED = MAG_CROPS_ROOT / "labeled_crops.jsonl"
MAG_PAGES = MAG_DS_DIR / "magazine_pages_manifest.jsonl"

DIGITS_RE = re.compile(r"[0-9０-９¥円]")
BRACKETS_RE = re.compile(r"[()（）「」『』【】《》\[\]]")


def _edit_ops(pred: str, gt: str) -> tuple[int, int, int, int]:
    """Return (edits, D, I, S) between pred and gt."""
    n, m = len(gt), len(pred)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        gi = gt[i - 1]
        row_i = dp[i]
        row_prev = dp[i - 1]
        for j in range(1, m + 1):
            cost = 0 if gi == pred[j - 1] else 1
            a = row_prev[j] + 1
            b = row_i[j - 1] + 1
            c = row_prev[j - 1] + cost
            row_i[j] = a if a <= b and a <= c else (b if b <= c else c)
    i, j = n, m
    D = I = S = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and gt[i - 1] == pred[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            S += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            D += 1
            i -= 1
        else:
            I += 1
            j -= 1
    return dp[n][m], D, I, S


def _score_list(rows: list[dict[str, Any]], preds: list[str], vocab_c2i: set[str], new_chars: set[str]) -> dict[str, Any]:
    tot_chars = tot_edits = tot_D = tot_I = tot_S = exact = 0
    oov_lines = oov_chars = 0
    new_gt_total = new_pred_hits = 0
    for r, p in zip(rows, preds):
        gt = r["gt"]
        ed, d, ins, sub = _edit_ops(p, gt)
        tot_chars += len(gt)
        tot_edits += ed
        tot_D += d
        tot_I += ins
        tot_S += sub
        if p == gt:
            exact += 1
        oov = [ch for ch in gt if ch not in vocab_c2i]
        if oov:
            oov_lines += 1
            oov_chars += len(oov)
        for ch in gt:
            if ch in new_chars:
                new_gt_total += 1
                if ch in p:
                    new_pred_hits += 1
    n = len(rows)
    out = {
        "n": n,
        "chars": tot_chars,
        "edits": tot_edits,
        "D": tot_D,
        "I": tot_I,
        "S": tot_S,
        "cer_pct": round(100.0 * tot_edits / max(1, tot_chars), 3),
        "exact_pct": round(100.0 * exact / max(1, n), 2),
        "exact_count": exact,
        "oov_lines": oov_lines,
        "oov_chars": oov_chars,
    }
    if new_gt_total > 0:
        out["new_char_gt_occurrences"] = new_gt_total
        out["new_char_recall_pct"] = round(100.0 * new_pred_hits / new_gt_total, 2)
    return out


def _load_corrected_magazine_cohorts() -> dict[str, list[dict[str, Any]]]:
    rows = [json.loads(l) for l in MAG_LABELED.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for r in rows:
        if str(r.get("status", "")).upper() != "OK":
            continue
        gt = canonicalize_text(str(r.get("text", "")).strip())
        if not gt:
            continue
        sp = r["split"]
        by_split[sp].append({
            "id": r["crop_id"],
            "page_id": r["source_menu"],
            "img_path": str(MAG_CROPS_ROOT / r["ctc_crop"]),
            "display_path": str(MAG_CROPS_ROOT / r["display_crop"]),
            "ori": int(r.get("orientation_flag", 0)),
            "already_h64": True,
            "rotate_vert_ccw": False,
            "gt": gt,
            "ctc_w": int(r["ctc_wh"][0]),
            "label_origin": r.get("label_origin", "unknown"),
            "meta": {"split": sp},
        })
    rng = random.Random(20261124)
    train_all = list(by_split["train"])
    rng.shuffle(train_all)
    return {
        "magazine_val": by_split["val"],
        "magazine_test": by_split["test"],
        "magazine_train200": train_all[:200],
    }


def _build_replacement_overlays() -> list[dict[str, Any]]:
    OVERLAY_DIR.mkdir(parents=True, exist_ok=True)
    pages = [json.loads(l) for l in MAG_PAGES.read_text(encoding="utf-8").splitlines() if l.strip()]
    crops = [json.loads(l) for l in (MAG_CROPS_ROOT / "crops_manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    crops_by_page: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in crops:
        crops_by_page[c["source_page_id"]].append(c)

    out_cards: list[dict[str, Any]] = []
    for p in pages:
        if not p.get("is_replacement"):
            continue
        pid = p["page_id"]
        img_path = ROOT / p["upright_png_rel"]
        if not img_path.exists():
            continue
        with Image.open(img_path) as im_src:
            im_rgb = im_src.convert("RGB")
        draw = ImageDraw.Draw(im_rgb)
        for c in crops_by_page.get(pid, []):
            pts = [(float(x), float(y)) for x, y in c["raw_polygon"]]
            color = (60, 220, 120) if int(c["orientation_flag"]) == 0 else (255, 160, 60)
            if len(pts) >= 2:
                draw.line(pts + [pts[0]], fill=color, width=5)
        w, h = im_rgb.size
        scale = min(1.0, 900.0 / max(h, w))
        thumb = im_rgb.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
        out_jpg = OVERLAY_DIR / f"{pid}_overlay.jpg"
        thumb.save(out_jpg, format="JPEG", quality=88)
        out_cards.append({
            "page_id": pid,
            "filename": p["source_filename"],
            "split": p["split"],
            "wh": p["upright_wh"],
            "num_crops": len(crops_by_page.get(pid, [])),
            "overlay_rel": f"page_overlays/{out_jpg.name}",
        })
    return out_cards


def main() -> None:
    t0 = time.perf_counter()
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    notifier = AgyHerdrNotifier(ROOT, EVAL_DIR / "eval_outbox.json", preferred_session="default")

    try:
        ledger = json.loads(NEW_CHAR_LEDGER.read_text(encoding="utf-8"))
        new_chars = set(ledger.get("added_chars", []))

        # Load all cohorts once (standing Retty/HFR/GenAI/Blanks + corrected Magazine)
        mag = _load_corrected_magazine_cohorts()
        standing = _load_standing_cohorts()
        cohorts: dict[str, list[dict[str, Any]]] = {
            "magazine_val": mag["magazine_val"],
            "magazine_test": mag["magazine_test"],
            "magazine_train200": mag["magazine_train200"],
            "retty300_val": standing["retty300_val"],
            "retty300_test": standing["retty300_test"],
            "genai_101_130": standing["genai_101_130"],
            "heldout_font_resize": standing["heldout_font_resize"],
            "verified_blanks": standing["verified_blanks"],
        }
        print("[eval] Loaded cohorts:", {k: len(v) for k, v in cohorts.items()}, flush=True)

        arms_spec = [
            ("source_step1000_raw", SOURCE_CKPT, "raw", SOURCE_VOCAB),
            ("stage_a_ep04_raw", EXP_DIR / "downloads/stage_a/epoch_04.pt", "raw", EXPANDED_VOCAB),
            ("stage_b_ep02_raw", EXP_DIR / "downloads/stage_b/epoch_02.pt", "raw", EXPANDED_VOCAB),
            ("main_ep01_raw", EXP_DIR / "downloads/main_bn_frozen4/epoch_01.pt", "raw", EXPANDED_VOCAB),
            ("main_ep02_raw", EXP_DIR / "downloads/main_bn_frozen4/epoch_02.pt", "raw", EXPANDED_VOCAB),
            ("main_ep03_raw", EXP_DIR / "downloads/main_bn_frozen4/epoch_03.pt", "raw", EXPANDED_VOCAB),
            ("main_ep04_raw", EXP_DIR / "downloads/main_bn_frozen4/epoch_04.pt", "raw", EXPANDED_VOCAB),
            ("main_ep01_ema", EXP_DIR / "downloads/main_bn_frozen4/epoch_01.pt", "ema", EXPANDED_VOCAB),
            ("main_ep02_ema", EXP_DIR / "downloads/main_bn_frozen4/epoch_02.pt", "ema", EXPANDED_VOCAB),
            ("main_ep03_ema", EXP_DIR / "downloads/main_bn_frozen4/epoch_03.pt", "ema", EXPANDED_VOCAB),
            ("main_ep04_ema", EXP_DIR / "downloads/main_bn_frozen4/epoch_04.pt", "ema", EXPANDED_VOCAB),
        ]

        # Pre-load images for fast multi-arm inference (~3-4 min total across 11 arms!)
        print("[eval] Caching cohort images in RAM...", flush=True)
        img_cache: dict[str, Image.Image] = {}
        for cname, rows in cohorts.items():
            for r in rows:
                p = r["img_path"]
                if p not in img_cache:
                    with Image.open(p) as im:
                        img_cache[p] = im.convert("RGB")

        all_metrics: dict[str, dict[str, Any]] = {}
        saved_preds: dict[str, dict[str, list[str]]] = defaultdict(dict)  # cohort -> arm -> preds

        for arm_name, ckpt_path, arm_key, vocab_path in arms_spec:
            t_arm = time.perf_counter()
            model, c2i, i2c, ckpt_sha = _load_arm(ckpt_path, arm_key, vocab_path, device)
            vocab_set = set(c2i.keys())
            arm_res: dict[str, Any] = {"ckpt": str(ckpt_path.relative_to(ROOT).as_posix()), "arm_key": arm_key, "sha256": ckpt_sha, "vocab_size": len(c2i)}

            for cname, rows in cohorts.items():
                preds = []
                for r in rows:
                    im_in = img_cache[r["img_path"]]
                    ori_val = int(r.get("ori", 0))
                    if bool(r.get("rotate_vert_ccw", False)) and ori_val == 1 and im_in.height > im_in.width:
                        im_in = im_in.transpose(Image.Transpose.ROTATE_90)
                    pred = _predict_fp32_canonical_greedy(
                        model,
                        i2c,
                        im_in,
                        device,
                        orientation=ori_val,
                        already_h64_strip=bool(r.get("already_h64", False)),
                    )
                    preds.append(pred)
                if cname in ("magazine_val", "magazine_test", "retty300_val", "retty300_test"):
                    saved_preds[cname][arm_name] = preds

                if cname == "verified_blanks":
                    fp = sum(1 for p in preds if p.strip() != "")
                    arm_res[cname] = {"n": len(rows), "false_positives": fp, "false_positive_rate_pct": round(100.0 * fp / max(1, len(rows)), 2)}
                else:
                    overall = _score_list(rows, preds, vocab_set, new_chars)
                    strata: dict[str, Any] = {}
                    if cname in ("magazine_val", "magazine_test", "magazine_train200"):
                        for label, pred_fn in [
                            ("horiz", lambda r: r["ori"] == 0),
                            ("vert", lambda r: r["ori"] == 1),
                            ("w_le512", lambda r: r["ctc_w"] <= 512),
                            ("w_gt512", lambda r: r["ctc_w"] > 512),
                            ("short_1_2", lambda r: len(r["gt"]) <= 2),
                            ("medium_3_7", lambda r: 3 <= len(r["gt"]) <= 7),
                            ("long_8plus", lambda r: len(r["gt"]) >= 8),
                            ("digits_probe", lambda r: bool(DIGITS_RE.search(r["gt"]))),
                            ("brackets_probe", lambda r: bool(BRACKETS_RE.search(r["gt"]))),
                        ]:
                            sub_r, sub_p = [], []
                            for r, p in zip(rows, preds):
                                if pred_fn(r):
                                    sub_r.append(r)
                                    sub_p.append(p)
                            if sub_r:
                                strata[label] = _score_list(sub_r, sub_p, vocab_set, new_chars)
                        # Per-page breakdown for VAL & TEST
                        if cname in ("magazine_val", "magazine_test"):
                            per_page = {}
                            for pid in sorted({r["page_id"] for r in rows}):
                                sub_r = [r for r in rows if r["page_id"] == pid]
                                sub_p = [p for r, p in zip(rows, preds) if r["page_id"] == pid]
                                per_page[pid] = _score_list(sub_r, sub_p, vocab_set, new_chars)
                            strata["per_page"] = per_page
                    elif cname == "heldout_font_resize":
                        for label, pred_fn in [
                            ("len_1", lambda r: len(r["gt"]) == 1),
                            ("len_2", lambda r: len(r["gt"]) == 2),
                            ("short_1_2", lambda r: len(r["gt"]) <= 2),
                            ("medium_3_7", lambda r: 3 <= len(r["gt"]) <= 7),
                            ("long_8plus", lambda r: len(r["gt"]) >= 8),
                            ("view_clean_control", lambda r: r.get("meta", {}).get("view") == "clean_control"),
                            ("view_resize_only", lambda r: r.get("meta", {}).get("view") == "resize_only"),
                            ("view_resize_mild", lambda r: r.get("meta", {}).get("view") == "resize_mild"),
                            ("digits_probe", lambda r: bool(DIGITS_RE.search(r["gt"]))),
                            ("brackets_probe", lambda r: bool(BRACKETS_RE.search(r["gt"]))),
                        ]:
                            sub_r, sub_p = [], []
                            for r, p in zip(rows, preds):
                                if pred_fn(r):
                                    sub_r.append(r)
                                    sub_p.append(p)
                            if sub_r:
                                strata[label] = _score_list(sub_r, sub_p, vocab_set, new_chars)
                    elif cname == "genai_101_130":
                        for label, pred_fn in [
                            ("exposure_historical_heldout_old_val10", lambda r: r.get("meta", {}).get("exposure") == "historical_heldout_old_val10"),
                            ("exposure_known_train_exposed", lambda r: r.get("meta", {}).get("exposure") == "known_train_exposed"),
                            ("horiz", lambda r: r["ori"] == 0),
                            ("vert", lambda r: r["ori"] == 1),
                            ("digits_probe", lambda r: bool(DIGITS_RE.search(r["gt"]))),
                            ("brackets_probe", lambda r: bool(BRACKETS_RE.search(r["gt"]))),
                        ]:
                            sub_r, sub_p = [], []
                            for r, p in zip(rows, preds):
                                if pred_fn(r):
                                    sub_r.append(r)
                                    sub_p.append(p)
                            if sub_r:
                                strata[label] = _score_list(sub_r, sub_p, vocab_set, new_chars)
                    arm_res[cname] = {"overall": overall, "strata": strata}

            all_metrics[arm_name] = arm_res
            del model
            torch.cuda.empty_cache()
            print(
                f"[eval] {arm_name:20s} ({time.perf_counter()-t_arm:.1f}s) | "
                f"MagVAL={arm_res['magazine_val']['overall']['cer_pct']:.2f}% "
                f"MagTEST={arm_res['magazine_test']['overall']['cer_pct']:.2f}% "
                f"RettyVAL={arm_res['retty300_val']['overall']['cer_pct']:.2f}% "
                f"RettyTEST={arm_res['retty300_test']['overall']['cer_pct']:.2f}% "
                f"HFR={arm_res['heldout_font_resize']['overall']['cer_pct']:.2f}% "
                f"GenAI={arm_res['genai_101_130']['overall']['cer_pct']:.2f}% "
                f"Blanks={arm_res['verified_blanks']['false_positive_rate_pct']:.1f}%",
                flush=True,
            )

        # VAL-only selection among main candidates (never using TEST!)
        main_candidates = [a for a in all_metrics if a.startswith("main_ep")]
        # Rank by Magazine VAL CER subject to Retty300 VAL not regressing > +2.0pp vs source
        src_retty_val = all_metrics["source_step1000_raw"]["retty300_val"]["overall"]["cer_pct"]
        eligible_val = [
            a for a in main_candidates
            if all_metrics[a]["retty300_val"]["overall"]["cer_pct"] <= src_retty_val + 2.0
        ]
        pool = eligible_val if eligible_val else main_candidates
        best_val_arm = min(pool, key=lambda a: (all_metrics[a]["magazine_val"]["overall"]["cer_pct"], all_metrics[a]["heldout_font_resize"]["overall"]["cer_pct"]))

        # Build visual HTML review with all 8 corrected v_IMG_*.jpg polygon overlays + side-by-side predictions
        overlay_cards = _build_replacement_overlays()
        html_parts = [
            "<!doctype html><html><head><meta charset='utf-8'><title>Corrected Magazine PPv6 (3x, 4 Frozen-BN Epochs) Evaluation Review</title>",
            "<style>body{font-family:sans-serif;background:#0e1116;color:#e6edf3;margin:16px;}h1,h2{color:#58a6ff;}table{border-collapse:collapse;width:100%;font-size:12px;margin-bottom:24px;}th,td{border:1px solid #2a3140;padding:6px;text-align:left;vertical-align:middle;}th{background:#161b22;position:sticky;top:0;}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:24px;}.card{background:#161b22;border:1px solid #2a3140;padding:8px;border-radius:6px;}.card img{width:100%;height:auto;border-radius:4px;}</style></head><body>",
            f"<h1>Corrected Magazine PPv6 (Real40, 3x, 4 Frozen-BN Epochs) — FP32 Canonical Greedy Review</h1>",
            f"<p>Pinned Source: <code>step_1000.pt</code> RAW (2105) | VAL-Selected Candidate: <code>{best_val_arm}</code> (TEST report-only, no auto-promotion).</p>",
            "<h2>1. All 8 User-Corrected v_IMG_*.jpg Source Pages with PP-OCRv6 poly960 Detections (Green=H, Orange=V)</h2><div class='grid'>",
        ]
        for oc in overlay_cards:
            html_parts.append(
                f"<div class='card'><div><strong>{oc['page_id']}</strong> ({oc['filename']})<br>split={oc['split']} | wh={oc['wh']} | crops={oc['num_crops']}</div>"
                f"<img src='{oc['overlay_rel']}'></div>"
            )
        html_parts.append("</div><h2>2. Side-by-Side Predictions: Source vs VAL-Best vs Main E4 RAW vs Main E4 EMA</h2>")
        html_parts.append("<table><thead><tr><th>Cohort / ID</th><th>Crop</th><th>GT</th><th>Source Step1000 RAW</th><th>VAL-Best (" + best_val_arm + ")</th><th>Main E4 RAW</th><th>Main E4 EMA</th></tr></thead><tbody>")

        def _add_rows(cname: str, limit: int) -> None:
            rows = cohorts[cname]
            p_src = saved_preds[cname]["source_step1000_raw"]
            p_best = saved_preds[cname][best_val_arm]
            p_e4r = saved_preds[cname]["main_ep04_raw"]
            p_e4e = saved_preds[cname]["main_ep04_ema"]
            for idx, r in enumerate(rows[:limit]):
                img_abs = pathlib.Path(r.get("display_path") or r["img_path"])
                rel = os.path.relpath(img_abs, REVIEW_DIR).replace("\\", "/")
                gt = r["gt"]
                cells = []
                for p in (p_src[idx], p_best[idx], p_e4r[idx], p_e4e[idx]):
                    col = "#3fb950" if p == gt else "#ffa657"
                    cells.append(f"<td style='color:{col}'><code>{html_mod.escape(p)}</code></td>")
                html_parts.append(
                    f"<tr><td><strong>{cname}</strong><br>{html_mod.escape(r['id'])} (ori={r['ori']})</td>"
                    f"<td><img src='{rel}' style='max-height:52px;max-width:260px;border:1px solid #333;'></td>"
                    f"<td><code>{html_mod.escape(gt)}</code></td>{''.join(cells)}</tr>"
                )

        _add_rows("magazine_val", 71)
        _add_rows("magazine_test", 80)
        _add_rows("retty300_val", 50)
        _add_rows("retty300_test", 50)
        html_parts.append("</tbody></table></body></html>")
        review_html_path = REVIEW_DIR / "index.html"
        review_html_path.write_text("".join(html_parts), encoding="utf-8")

        report = {
            "experiment": EXP_NAME,
            "precision": "FP32_canonical_greedy",
            "device": str(device),
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "val_only_selected_candidate": best_val_arm,
            "selection_rule": "lowest magazine_val CER among main_ep* with retty300_val CER <= source + 2.0pp (TEST report-only)",
            "arms": all_metrics,
            "review_html": str(review_html_path.relative_to(ROOT).as_posix()),
        }
        report_path = EVAL_DIR / "report.json"
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

        best_m = all_metrics[best_val_arm]
        e4r_m = all_metrics["main_ep04_raw"]
        src_m = all_metrics["source_step1000_raw"]
        notifier.notify(
            event="CORR_MAG_EVAL_COMPLETE",
            job_id=f"corr_mag_eval_{int(t0)}",
            stage=EXP_NAME,
            message=(
                f"VAL-best={best_val_arm} | "
                f"MagVAL src={src_m['magazine_val']['overall']['cer_pct']}% best={best_m['magazine_val']['overall']['cer_pct']}% e4r={e4r_m['magazine_val']['overall']['cer_pct']}% | "
                f"MagTEST src={src_m['magazine_test']['overall']['cer_pct']}% best={best_m['magazine_test']['overall']['cer_pct']}% e4r={e4r_m['magazine_test']['overall']['cer_pct']}% | "
                f"RettyVAL src={src_m['retty300_val']['overall']['cer_pct']}% best={best_m['retty300_val']['overall']['cer_pct']}% | "
                f"RettyTEST src={src_m['retty300_test']['overall']['cer_pct']}% best={best_m['retty300_test']['overall']['cer_pct']}% | "
                f"HFR src={src_m['heldout_font_resize']['overall']['cer_pct']}% best={best_m['heldout_font_resize']['overall']['cer_pct']}% | "
                f"GenAI src={src_m['genai_101_130']['overall']['cer_pct']}% best={best_m['genai_101_130']['overall']['cer_pct']}% | "
                f"Blanks src={src_m['verified_blanks']['false_positive_rate_pct']}% best={best_m['verified_blanks']['false_positive_rate_pct']}%"
            ),
        )
        print("[eval] COMPLETED CLEANLY!", flush=True)
    except Exception as exc:
        notifier.notify(event="CORR_MAG_EVAL_ALERT", job_id=f"corr_mag_eval_{int(t0)}", stage=EXP_NAME, message=f"Evaluation failed: {exc}")
        raise


if __name__ == "__main__":
    main()
