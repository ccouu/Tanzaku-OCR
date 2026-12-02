"""Durable local RTX 3070 FP32 local-background division diagnostic on 71 Corrected Magazine VAL lines.

Five primary arms per model (source_step1000_raw 2105 + main_ep03_raw 2170):
  - rgb_noop (exact parity path on crops_ctc H=64)
  - gauss_15, gauss_21, close_15, close_21 (applied once on actual upright native RGB crop `crops_display`
    before H=64 resize, vertical CCW rotation, right-padding, and overlap-100 windowing)

Optional cached reference from `clahe_diagnostic/paired_predictions_magazine_val.jsonl` (ycrcb_y_2p0),
with explicit stage disclosure. No TEST sweep, no training, no checkpoint save, no default activation.
"""
from __future__ import annotations

import hashlib
import html as html_mod
import json
import pathlib
import random
import re
import sys
import time
import traceback
from collections import defaultdict
from typing import Any

import numpy as np
import torch
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.notifications.agy_herdr_notifier import AgyHerdrNotifier
from src.recognition.bg_division_preprocess import (
    BG_DIV_ARMS,
    apply_bg_division_pil,
    get_bg_division_provenance,
)
from src.recognition.bn_calibration import snapshot_bn_buffers, verify_bn_buffers_identical
from src.recognition.checkpointing import sha256_file
from src.recognition.eval_corrected_magazine_experiment import (
    EXP_DIR,
    EXPANDED_VOCAB,
    SOURCE_CKPT,
    SOURCE_VOCAB,
    _edit_ops,
    _load_corrected_magazine_cohorts,
)
from src.recognition.eval_magazine_experiment import _load_arm, _predict_fp32_canonical_greedy

DIAG_DIR = EXP_DIR / "background_division_diagnostic"
REVIEW_DIR = DIAG_DIR / "review"
VIS_DIR = REVIEW_DIR / "crops"
STORED_REPORT = EXP_DIR / "evaluation/report.json"
CLAHE_VAL_PREDS = EXP_DIR / "clahe_diagnostic/paired_predictions_magazine_val.jsonl"

E3_CKPT = EXP_DIR / "downloads/main_bn_frozen4/epoch_03.pt"
EXPECTED_SRC_SHA = "737cd2f82ebba5c85d95a3eb466040b5511de900db6e4ace3a7ee42de8b6c7c8"
EXPECTED_E3_SHA = "d85fb971337fd0f2c20eab2473be33796401955779f528d618649983fde01e46"

ARM_ORDER = ["rgb_noop", "gauss_15", "gauss_21", "close_15", "close_21"]


def _score(rows: list[dict[str, Any]], preds: list[str], vocab_set: set[str]) -> dict[str, Any]:
    chars = edits = D = I = S = exact = empty_preds = oov_lines = oov_chars = 0
    for r, p in zip(rows, preds):
        gt = r["gt"]
        e, d, ins, sub = _edit_ops(p, gt)
        chars += len(gt); edits += e; D += d; I += ins; S += sub
        if p == gt:
            exact += 1
        if p.strip() == "":
            empty_preds += 1
        ov = sum(1 for ch in gt if ch not in vocab_set)
        if ov:
            oov_lines += 1; oov_chars += ov
    n = len(rows)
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
        "empty_preds": empty_preds,
        "oov_lines": oov_lines,
        "oov_chars": oov_chars,
    }


def _paired_diff(rows: list[dict[str, Any]], base_p: list[str], cand_p: list[str]) -> dict[str, int]:
    changed = imp = wors = fixed_ex = dmg_ex = 0
    for r, pb, pc in zip(rows, base_p, cand_p):
        if pb == pc:
            continue
        changed += 1
        gt = r["gt"]
        eb, _, _, _ = _edit_ops(pb, gt)
        ec, _, _, _ = _edit_ops(pc, gt)
        if ec < eb:
            imp += 1
        elif ec > eb:
            wors += 1
        if pb != gt and pc == gt:
            fixed_ex += 1
        elif pb == gt and pc != gt:
            dmg_ex += 1
    return {
        "changed_lines": changed,
        "improved_edit_lines": imp,
        "worsened_edit_lines": wors,
        "fixed_exact_lines": fixed_ex,
        "damaged_exact_lines": dmg_ex,
    }


def _page_bootstrap(rows: list[dict[str, Any]], base_p: list[str], cand_p: list[str], n_boot: int = 1000) -> dict[str, Any]:
    by_p: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    for r, pb, pc in zip(rows, base_p, cand_p):
        gt = r["gt"]
        eb, _, _, _ = _edit_ops(pb, gt)
        ec, _, _, _ = _edit_ops(pc, gt)
        by_p[r["page_id"]].append((len(gt), eb, ec))
    pids = sorted(by_p.keys())
    rng = random.Random(20261125)
    deltas = []
    for _ in range(n_boot):
        tc = tb = te = 0
        for pid in rng.choices(pids, k=len(pids)):
            for lc, eb, ec in by_p[pid]:
                tc += lc; tb += eb; te += ec
        if tc > 0:
            deltas.append(100.0 * (te - tb) / tc)
    deltas.sort()
    return {
        "pages": len(pids),
        "n_boot": n_boot,
        "delta_cer_pp_ci95": [round(deltas[int(0.025 * len(deltas))], 3), round(deltas[int(0.975 * len(deltas))], 3)],
        "frac_bootstrap_improved": round(sum(1 for d in deltas if d < 0.0) / len(deltas), 3),
        "caveat": "Only 4 physical VAL pages; descriptive small-n cluster bootstrap, not a formal hypothesis test.",
    }


def run_diagnostic() -> dict[str, Any]:
    t0 = time.perf_counter()
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    pre_hashes = {
        "source_step1000_raw": sha256_file(SOURCE_CKPT),
        "main_ep03_raw": sha256_file(E3_CKPT),
        "source_vocab_2105": sha256_file(SOURCE_VOCAB),
        "expanded_vocab_2170": sha256_file(EXPANDED_VOCAB),
    }
    assert pre_hashes["source_step1000_raw"] == EXPECTED_SRC_SHA
    assert pre_hashes["main_ep03_raw"] == EXPECTED_E3_SHA

    stored = json.loads(STORED_REPORT.read_text(encoding="utf-8"))["arms"]
    rows = _load_corrected_magazine_cohorts()["magazine_val"]
    assert len(rows) == 71, f"Expected 71 Magazine VAL rows, got {len(rows)}"
    row_ids_sha = hashlib.sha256("\n".join(r["id"] for r in rows).encode("utf-8")).hexdigest()

    # Load both native display crops and ctc H=64 strips
    ctc_imgs: list[Image.Image] = []
    disp_imgs: list[Image.Image] = []
    native_dims: list[dict[str, Any]] = []
    for r in rows:
        with Image.open(r["img_path"]) as im_c:
            ctc_imgs.append(im_c.convert("RGB"))
        with Image.open(r["display_path"]) as im_d:
            d_rgb = im_d.convert("RGB")
            disp_imgs.append(d_rgb)
            short_s = min(d_rgb.size)
            native_dims.append({
                "id": r["id"],
                "display_wh": list(d_rgb.size),
                "ctc_wh": list(ctc_imgs[-1].size),
                "h64_equiv_k15": round(15.0 * 64.0 / max(1, short_s), 2),
                "h64_equiv_k21": round(21.0 * 64.0 / max(1, short_s), 2),
            })

    # Load optional cached CLAHE ycrcb_y_2p0 predictions (exact 71-row order check)
    cached_clahe_ref: dict[str, list[str]] | None = None
    clahe_sha = None
    if CLAHE_VAL_PREDS.is_file():
        clahe_sha = sha256_file(CLAHE_VAL_PREDS)
        c_rows = [json.loads(l) for l in CLAHE_VAL_PREDS.read_text(encoding="utf-8").splitlines() if l.strip()]
        if [c["id"] for c in c_rows] == [r["id"] for r in rows]:
            cached_clahe_ref = {
                "source_step1000_raw": [c["preds"]["source_step1000_raw__ycrcb_y_2p0"] for c in c_rows],
                "main_ep03_raw": [c["preds"]["main_ep03_raw__ycrcb_y_2p0"] for c in c_rows],
            }

    # Load immutable models & snapshot 147 BN buffers
    models_spec = [
        ("source_step1000_raw", SOURCE_CKPT, "raw", SOURCE_VOCAB),
        ("main_ep03_raw", E3_CKPT, "raw", EXPANDED_VOCAB),
    ]
    loaded = {}
    bn_snaps = {}
    for mname, cp, ak, vp in models_spec:
        m, c2i, i2c, _ = _load_arm(cp, ak, vp, device)
        loaded[mname] = (m, set(c2i.keys()), i2c)
        bn_snaps[mname] = snapshot_bn_buffers(m)
        assert len(bn_snaps[mname]) == 147

    # Precompute processed native images + background images + stats for all 4 division arms
    proc_imgs: dict[str, list[Image.Image]] = {}
    bg_imgs: dict[str, list[Image.Image]] = {}
    arm_img_stats: dict[str, list[dict[str, Any]]] = {}
    for arm in ARM_ORDER:
        if arm == "rgb_noop":
            proc_imgs[arm] = ctc_imgs
            bg_imgs[arm] = disp_imgs
            arm_img_stats[arm] = [
                {"clip_hi_frac": 0.0, "clip_lo_frac": 0.0, "denom_low_frac": 0.0, "bg_mean": round(float(np.asarray(im).mean()) / 255.0, 4), "bright_on_dark_suspect": False}
                for im in disp_imgs
            ]
        else:
            p_list, b_list, s_list = [], [], []
            for im_d in disp_imgs:
                out_im, bg_im, st = apply_bg_division_pil(im_d, arm, return_diagnostics=True)  # type: ignore[misc]
                p_list.append(out_im)
                b_list.append(bg_im)
                s_list.append(st)
            proc_imgs[arm] = p_list
            bg_imgs[arm] = b_list
            arm_img_stats[arm] = s_list

    # Run all 5 arms (+ internal native_display_noop stage-comparison sanity reference)
    preds: dict[str, dict[str, list[str]]] = {mname: {} for mname, *_ in models_spec}
    native_disp_noop_check: dict[str, Any] = {}
    parity_audit: dict[str, Any] = {}

    for mname, *_ in models_spec:
        model, vocab_set, i2c = loaded[mname]

        # 1. Exact rgb_noop parity check FIRST on crops_ctc H=64
        p_noop = []
        for idx, r in enumerate(rows):
            p_noop.append(
                _predict_fp32_canonical_greedy(
                    model, i2c, ctc_imgs[idx], device, orientation=int(r["ori"]), already_h64_strip=True
                )
            )
        preds[mname]["rgb_noop"] = p_noop
        got_cer = _score(rows, p_noop, vocab_set)["cer_pct"]
        exp_cer = stored[mname]["magazine_val"]["overall"]["cer_pct"]
        diff = round(abs(got_cer - exp_cer), 4)
        parity_audit[mname] = {"got": got_cer, "expected": exp_cer, "diff": diff, "passed": diff <= 0.005}
        assert diff <= 0.005, f"PARITY FAIL {mname}: got={got_cer} exp={exp_cer}"

        # 2. Internal sanity check: rgb_noop via native display_crop -> native_strip()
        p_dnoop = []
        for idx, r in enumerate(rows):
            im_in = disp_imgs[idx]
            ori_val = int(r["ori"])
            if ori_val == 1 and im_in.height > im_in.width:
                im_in = im_in.transpose(Image.Transpose.ROTATE_90)
            p_dnoop.append(
                _predict_fp32_canonical_greedy(
                    model, i2c, im_in, device, orientation=ori_val, already_h64_strip=False
                )
            )
        native_disp_noop_check[mname] = _score(rows, p_dnoop, vocab_set)

        # 3. Four background-division arms applied on native upright display_crop BEFORE H64/CCW/padding/windowing
        for arm in ARM_ORDER[1:]:
            p_arm = []
            for idx, r in enumerate(rows):
                im_in = proc_imgs[arm][idx]
                ori_val = int(r["ori"])
                if ori_val == 1 and im_in.height > im_in.width:
                    im_in = im_in.transpose(Image.Transpose.ROTATE_90)
                p_arm.append(
                    _predict_fp32_canonical_greedy(
                        model, i2c, im_in, device, orientation=ori_val, already_h64_strip=False
                    )
                )
            preds[mname][arm] = p_arm

    # Post-run immutability verification
    for mname, *_ in models_spec:
        verify_bn_buffers_identical(loaded[mname][0], bn_snaps[mname])
    post_hashes = {
        "source_step1000_raw": sha256_file(SOURCE_CKPT),
        "main_ep03_raw": sha256_file(E3_CKPT),
        "source_vocab_2105": sha256_file(SOURCE_VOCAB),
        "expanded_vocab_2170": sha256_file(EXPANDED_VOCAB),
    }
    assert pre_hashes == post_hashes

    # Identify bright-on-dark suspect lines using gauss_21 background diagnostics
    bod_flags = [st["bright_on_dark_suspect"] for st in arm_img_stats["gauss_21"]]

    # Aggregate metrics & strata
    metrics: dict[str, Any] = {}
    for mname, *_ in models_spec:
        _, vocab_set, _ = loaded[mname]
        base_p = preds[mname]["rgb_noop"]
        m_out: dict[str, Any] = {}
        for arm in ARM_ORDER:
            ps = preds[mname][arm]
            ov = _score(rows, ps, vocab_set)
            st_list = arm_img_stats[arm]
            entry: dict[str, Any] = {
                "overall": ov,
                "image_diagnostics": {
                    "mean_clip_hi_frac": round(float(np.mean([s["clip_hi_frac"] for s in st_list])), 4),
                    "max_clip_hi_frac": round(float(max(s["clip_hi_frac"] for s in st_list)), 4),
                    "mean_denom_low_frac": round(float(np.mean([s["denom_low_frac"] for s in st_list])), 4),
                    "mean_bg_luma": round(float(np.mean([s["bg_mean"] for s in st_list])), 4),
                    "bright_on_dark_suspect_count": sum(1 for s in st_list if s["bright_on_dark_suspect"]),
                },
            }
            if arm != "rgb_noop":
                entry["vs_rgb_noop"] = _paired_diff(rows, base_p, ps)
                entry["page_bootstrap"] = _page_bootstrap(rows, base_p, ps)

            strata: dict[str, Any] = {}
            for sname, fn in [
                ("horiz", lambda idx, r: r["ori"] == 0),
                ("vert", lambda idx, r: r["ori"] == 1),
                ("short_1_2", lambda idx, r: len(r["gt"]) <= 2),
                ("medium_3_7", lambda idx, r: 3 <= len(r["gt"]) <= 7),
                ("long_8plus", lambda idx, r: len(r["gt"]) >= 8),
                ("dark_on_light_bg", lambda idx, r: not bod_flags[idx]),
                ("bright_on_dark_suspect", lambda idx, r: bod_flags[idx]),
            ]:
                sr = [r for i, r in enumerate(rows) if fn(i, r)]
                sp = [p for i, (r, p) in enumerate(zip(rows, ps)) if fn(i, r)]
                if sr:
                    strata[sname] = _score(sr, sp, vocab_set)
            strata["per_page"] = {
                pid: _score([r for r in rows if r["page_id"] == pid], [p for r, p in zip(rows, ps) if r["page_id"] == pid], vocab_set)
                for pid in sorted({r["page_id"] for r in rows})
            }
            entry["strata"] = strata
            m_out[arm] = entry

        if cached_clahe_ref is not None:
            cp_ref = cached_clahe_ref[mname]
            m_out["cached_ref_clahe_ycrcb_2p0_on_h64_ctc"] = {
                "overall": _score(rows, cp_ref, vocab_set),
                "vs_rgb_noop": _paired_diff(rows, base_p, cp_ref),
                "stage_disclosure": "Cached from clahe_diagnostic (applied on H=64 crops_ctc strip, NOT native crops_display).",
            }
        metrics[mname] = m_out

    # Diagnostic-only VAL best (NOT production eligibility!)
    val_diag_best = {
        mname: min(ARM_ORDER, key=lambda a: metrics[mname][a]["overall"]["cer_pct"])
        for mname, *_ in models_spec
    }

    # Save paired predictions JSONL (all 71 rows)
    paired_path = DIAG_DIR / "paired_predictions_magazine_val.jsonl"
    with paired_path.open("w", encoding="utf-8") as f:
        for idx, r in enumerate(rows):
            rec = {
                "id": r["id"],
                "page_id": r["page_id"],
                "ori": int(r["ori"]),
                "gt": r["gt"],
                "native_wh": native_dims[idx]["display_wh"],
                "bright_on_dark_suspect": bod_flags[idx],
                "clip_hi_gauss21": arm_img_stats["gauss_21"][idx]["clip_hi_frac"],
                "clip_hi_close21": arm_img_stats["close_21"][idx]["clip_hi_frac"],
                "preds": {
                    f"{mname}__{arm}": preds[mname][arm][idx]
                    for mname, *_ in models_spec
                    for arm in ARM_ORDER
                },
            }
            if cached_clahe_ref is not None:
                rec["preds"]["source_step1000_raw__cached_clahe_y2p0"] = cached_clahe_ref["source_step1000_raw"][idx]
                rec["preds"]["main_ep03_raw__cached_clahe_y2p0"] = cached_clahe_ref["main_ep03_raw"][idx]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Build compact HTML review covering ALL 71 VAL crops (original + estimated BG + 4 normalized + all predictions + clickable native zoom)
    html_parts = [
        "<!doctype html><html><head><meta charset='utf-8'><title>Magazine VAL (71) Local-Background Division Diagnostic</title>",
        "<style>body{font-family:sans-serif;background:#0e1116;color:#e6edf3;margin:16px;}h1{color:#58a6ff;}table{border-collapse:collapse;width:100%;font-size:11px;}th,td{border:1px solid #2a3140;padding:5px;text-align:left;vertical-align:top;}th{background:#161b22;position:sticky;top:0;}.th{max-height:46px;max-width:190px;border:1px solid #333;display:block;margin-bottom:3px;}.warn{background:#5c2b29;color:#ffa198;padding:2px 5px;border-radius:3px;font-size:10px;display:inline-block;margin-top:2px;}</style></head><body>",
        "<h1>Corrected Magazine VAL (71 Lines) — Local-Background Illumination Division Diagnostic</h1>",
        "<p>Models: <code>source_step1000_raw</code> (2105) &amp; <code>main_ep03_raw</code> (2170). Click any thumbnail for native-pixel zoom. Division favors dark-on-light; bright-on-dark suspects flagged in red.</p>",
        "<table><thead><tr><th>ID / Page / Native WH / GT</th><th>Orig Native RGB</th><th>BG Est (G21 / C21)</th><th>Gauss 15</th><th>Gauss 21</th><th>Close 15</th><th>Close 21</th></tr></thead><tbody>",
    ]
    for idx, r in enumerate(rows):
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", r["id"])
        gt = r["gt"]
        # Save orig, bg_g21, bg_c21, and 4 normalized PNGs
        orig_p = VIS_DIR / f"{safe}_orig.png"
        disp_imgs[idx].save(orig_p, format="PNG", compress_level=6)
        bgg_p = VIS_DIR / f"{safe}_bg_g21.png"
        bg_imgs["gauss_21"][idx].save(bgg_p, format="PNG", compress_level=6)
        bgc_p = VIS_DIR / f"{safe}_bg_c21.png"
        bg_imgs["close_21"][idx].save(bgc_p, format="PNG", compress_level=6)

        arm_cells = []
        for arm in ARM_ORDER[1:]:
            ap = VIS_DIR / f"{safe}_{arm}.png"
            proc_imgs[arm][idx].save(ap, format="PNG", compress_level=6)
            st = arm_img_stats[arm][idx]
            ps = preds["source_step1000_raw"][arm][idx]
            pe = preds["main_ep03_raw"][arm][idx]
            cs = "#3fb950" if ps == gt else "#ffa657"
            ce = "#3fb950" if pe == gt else "#ffa657"
            arm_cells.append(
                f"<td><a href='crops/{ap.name}' target='_blank'><img class='th' src='crops/{ap.name}'></a>"
                f"<small>clip={st['clip_hi_frac']*100:.1f}%</small><br>"
                f"<small>S:</small><code style='color:{cs}'>{html_mod.escape(ps)}</code><br>"
                f"<small>E3:</small><code style='color:{ce}'>{html_mod.escape(pe)}</code></td>"
            )

        ps0 = preds["source_step1000_raw"]["rgb_noop"][idx]
        pe0 = preds["main_ep03_raw"]["rgb_noop"][idx]
        warn = "<br><span class='warn'>BRIGHT-ON-DARK SUSPECT</span>" if bod_flags[idx] else ""
        html_parts.append(
            f"<tr><td><strong>{html_mod.escape(r['id'])}</strong><br>{r['page_id']} ori={r['ori']} wh={native_dims[idx]['display_wh']}{warn}<br>"
            f"<strong>GT:</strong> <code>{html_mod.escape(gt)}</code></td>"
            f"<td><a href='crops/{orig_p.name}' target='_blank'><img class='th' src='crops/{orig_p.name}'></a>"
            f"<small>S:</small><code>{html_mod.escape(ps0)}</code><br><small>E3:</small><code>{html_mod.escape(pe0)}</code></td>"
            f"<td><a href='crops/{bgg_p.name}' target='_blank'><img class='th' src='crops/{bgg_p.name}'></a>"
            f"<a href='crops/{bgc_p.name}' target='_blank'><img class='th' src='crops/{bgc_p.name}'></a></td>"
            f"{''.join(arm_cells)}</tr>"
        )
    html_parts.append("</tbody></table></body></html>")
    review_html = REVIEW_DIR / "index.html"
    review_html.write_text("".join(html_parts), encoding="utf-8")

    report = {
        "diagnostic": "magazine_val_local_background_division",
        "precision": "FP32_canonical_greedy",
        "device": str(device),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "provenance": get_bg_division_provenance(),
        "stage_and_scale_disclosure": {
            "rgb_noop_path": "Exact previous parity path on crops_ctc (H=64 rectified strips).",
            "bg_division_arms_path": "Applied once on actual upright native RGB crops (crops_display, median short-side 93px) BEFORE H=64 resize, vertical CCW rotation, right-padding, and overlap-100 windowing.",
            "native_display_noop_stage_sanity": native_disp_noop_check,
            "cached_clahe_reference_sha256": clahe_sha,
            "row_ids_sha256": row_ids_sha,
            "native_dims_summary": {
                "n": len(native_dims),
                "h64_equiv_k15_median": sorted(d["h64_equiv_k15"] for d in native_dims)[len(native_dims) // 2],
                "h64_equiv_k21_median": sorted(d["h64_equiv_k21"] for d in native_dims)[len(native_dims) // 2],
            },
        },
        "integrity_audit": {
            "pre_hashes": pre_hashes,
            "post_hashes": post_hashes,
            "files_immutable": pre_hashes == post_hashes,
            "bn147_immutable_both_models": True,
            "training_performed": False,
            "default_preprocessing_changed": False,
            "patched_checkpoints_saved": False,
        },
        "parity_audit_rgb_noop": parity_audit,
        "val_diagnostic_best_not_production": val_diag_best,
        "metrics": metrics,
        "review_html": str(review_html.relative_to(ROOT).as_posix()),
    }
    (DIAG_DIR / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> int:
    notifier = AgyHerdrNotifier(ROOT, DIAG_DIR / "notifications/outbox.json", preferred_session="default")
    job_id = f"bg_div_diag_{int(time.time())}"
    try:
        rep = run_diagnostic()
        m = rep["metrics"]
        e3 = m["main_ep03_raw"]
        src = m["source_step1000_raw"]
        msg = (
            f"BG_DIV_DIAG_COMPLETE: job_id={job_id}; elapsed={rep['elapsed_seconds']}s; "
            f"Src MagVAL noop={src['rgb_noop']['overall']['cer_pct']}% g15={src['gauss_15']['overall']['cer_pct']}% g21={src['gauss_21']['overall']['cer_pct']}% c15={src['close_15']['overall']['cer_pct']}% c21={src['close_21']['overall']['cer_pct']}%; "
            f"E3 MagVAL noop={e3['rgb_noop']['overall']['cer_pct']}% g15={e3['gauss_15']['overall']['cer_pct']}% g21={e3['gauss_21']['overall']['cer_pct']}% c15={e3['close_15']['overall']['cer_pct']}% c21={e3['close_21']['overall']['cer_pct']}%; "
            f"report={DIAG_DIR / 'report.json'}"
        )
        notifier.notify(job_id=job_id, stage="background_division_diagnostic", event="complete", message=msg)
        print("[bg_div] COMPLETED CLEANLY!", flush=True)
        return 0
    except Exception as exc:
        tb = traceback.format_exc()[-1000:]
        notifier.notify(job_id=job_id, stage="background_division_diagnostic", event="failure", message=f"BG_DIV_DIAG_FAILED: {exc}\n{tb}")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
