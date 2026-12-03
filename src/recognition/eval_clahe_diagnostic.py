"""Durable local RTX 3070 FP32 mild-CLAHE inference-only diagnostic worker.

Tests 5 deterministic RGB preprocessing arms (rgb_noop, lab_l_1p5, lab_l_2p0, ycrcb_y_1p5, ycrcb_y_2p0)
on 2 immutable checkpoints:
  - source_step1000_raw (2105 vocab, SHA 737cd2f82ebba5c85d95a3eb466040b5511de900db6e4ace3a7ee42de8b6c7c8)
  - main_ep03_raw (2170 vocab, SHA d85fb971337fd0f2c20eab2473be33796401955779f528d618649983fde01e46)

Reuses shared loaders & FP32 canonical greedy inference from `eval_corrected_magazine_experiment.py`.
No training, no checkpoint saves, no global default changes.
"""
from __future__ import annotations

import hashlib
import html as html_mod
import json
import os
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
from src.recognition.bn_calibration import snapshot_bn_buffers, verify_bn_buffers_identical
from src.recognition.checkpointing import sha256_file
from src.recognition.clahe_preprocess import (
    CLAHE_ARMS,
    apply_clahe_pil,
    get_opencv_provenance,
    roundtrip_colorspace_quantization_probe,
)
from src.recognition.eval_bn_swap_diagnostic import _load_cohorts as _load_standing_cohorts
from src.recognition.eval_corrected_magazine_experiment import (
    EXP_DIR,
    EXPANDED_VOCAB,
    SOURCE_CKPT,
    SOURCE_VOCAB,
    _edit_ops,
    _load_corrected_magazine_cohorts,
)
from src.recognition.eval_magazine_experiment import (
    V56_HFR_DIR,
    _load_arm,
    _predict_fp32_canonical_greedy,
)

DIAG_DIR = EXP_DIR / "clahe_diagnostic"
REVIEW_DIR = DIAG_DIR / "review"
CROPS_VIS_DIR = REVIEW_DIR / "crops"
STORED_REPORT = EXP_DIR / "evaluation/report.json"

E3_CKPT = EXP_DIR / "downloads/main_bn_frozen4/epoch_03.pt"
EXPECTED_SRC_SHA = "737cd2f82ebba5c85d95a3eb466040b5511de900db6e4ace3a7ee42de8b6c7c8"
EXPECTED_E3_SHA = "d85fb971337fd0f2c20eab2473be33796401955779f528d618649983fde01e46"

ARM_ORDER = ["rgb_noop", "lab_l_1p5", "lab_l_2p0", "ycrcb_y_1p5", "ycrcb_y_2p0"]


def _attach_valid_widths(cohorts: dict[str, list[dict[str, Any]]]) -> None:
    """Attach manifest valid_width for HFR & VerifiedBlanks so right-padding is isolated from CLAHE."""
    hfr_vw: dict[str, int] = {}
    for line in (V56_HFR_DIR / "rendered_manifest.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        rid = str(r.get("record_id") or r.get("id") or pathlib.Path(r.get("image_rel") or r.get("image_path")).stem)
        if r.get("valid_width"):
            hfr_vw[rid] = int(r["valid_width"])
    for r in cohorts["heldout_font_resize"]:
        r["valid_width"] = hfr_vw.get(r["id"])

    blk_m = ROOT / "outputs/recognition/training_runs/l2_selected2105_short_recovery_1000/manifests/real_neg_clean.jsonl"
    blk_vw: dict[str, int] = {}
    for line in blk_m.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        rid = str(r.get("record_id") or r.get("id") or pathlib.Path(r.get("image_rel")).stem)
        if r.get("valid_width"):
            blk_vw[rid] = int(r["valid_width"])
    for r in cohorts["verified_blanks"]:
        r["valid_width"] = blk_vw.get(r["id"])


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
        oov = sum(1 for ch in gt if ch not in vocab_set)
        if oov:
            oov_lines += 1
            oov_chars += oov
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


def _paired_diff(rows: list[dict[str, Any]], base_preds: list[str], cand_preds: list[str]) -> dict[str, int]:
    changed = imp = wors = fixed_ex = dmg_ex = 0
    for r, pb, pc in zip(rows, base_preds, cand_preds):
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


def _paired_page_bootstrap(
    rows: list[dict[str, Any]],
    base_preds: list[str],
    cand_preds: list[str],
    n_boot: int = 1000,
    seed: int = 20261125,
) -> dict[str, Any]:
    """Paired cluster bootstrap over pages/photos returning 95% CI on (cand_CER - base_CER) in pp."""
    by_page: dict[str, list[tuple[int, int, int]]] = defaultdict(list)  # pid -> [(len_gt, base_ed, cand_ed)]
    for r, pb, pc in zip(rows, base_preds, cand_preds):
        gt = r["gt"]
        eb, _, _, _ = _edit_ops(pb, gt)
        ec, _, _, _ = _edit_ops(pc, gt)
        by_page[str(r.get("page_id") or r["id"])].append((len(gt), eb, ec))
    pids = sorted(by_page.keys())
    if len(pids) < 2:
        return {"pages": len(pids), "delta_cer_pp_ci95": None}
    rng = random.Random(seed)
    deltas = []
    for _ in range(n_boot):
        tc = tb = te = 0
        for pid in rng.choices(pids, k=len(pids)):
            for lc, eb, ec in by_page[pid]:
                tc += lc; tb += eb; te += ec
        if tc > 0:
            deltas.append(100.0 * (te - tb) / tc)
    deltas.sort()
    lo = deltas[int(0.025 * len(deltas))]
    hi = deltas[int(0.975 * len(deltas))]
    return {
        "pages": len(pids),
        "n_boot": n_boot,
        "delta_cer_pp_ci95": [round(lo, 3), round(hi, 3)],
        "p_improved": round(sum(1 for d in deltas if d < 0.0) / len(deltas), 3),
    }


def run_clahe_diagnostic() -> dict[str, Any]:
    t0 = time.perf_counter()
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    CROPS_VIS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 1. Pre-run SHA-256 verification of immutable checkpoints & vocabs
    pre_hashes = {
        "source_step1000_raw": sha256_file(SOURCE_CKPT),
        "main_ep03_raw": sha256_file(E3_CKPT),
        "source_vocab_2105": sha256_file(SOURCE_VOCAB),
        "expanded_vocab_2170": sha256_file(EXPANDED_VOCAB),
    }
    assert pre_hashes["source_step1000_raw"] == EXPECTED_SRC_SHA, f"Source SHA mismatch: {pre_hashes['source_step1000_raw']}"
    assert pre_hashes["main_ep03_raw"] == EXPECTED_E3_SHA, f"E3 SHA mismatch: {pre_hashes['main_ep03_raw']}"

    stored = json.loads(STORED_REPORT.read_text(encoding="utf-8"))["arms"]
    vocab2105_set = set(json.loads(SOURCE_VOCAB.read_text(encoding="utf-8"))["char_to_id"].keys())

    # 2. Load exact same cohorts & freeze row-ID hashes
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
    _attach_valid_widths(cohorts)

    cohort_row_hashes = {
        cname: {
            "n": len(rows),
            "row_ids_sha256": hashlib.sha256("\n".join(r["id"] for r in rows).encode("utf-8")).hexdigest(),
        }
        for cname, rows in cohorts.items()
    }
    print("[clahe] Loaded cohorts:", {k: v["n"] for k, v in cohort_row_hashes.items()}, flush=True)

    # Pre-load raw images once in RAM + tiny-ROI audit + roundtrip quantization probe on MagVAL
    raw_cache: dict[str, Image.Image] = {}
    tiny_roi_counts: dict[str, int] = defaultdict(int)
    for cname, rows in cohorts.items():
        for r in rows:
            p = r["img_path"]
            if p not in raw_cache:
                with Image.open(p) as im:
                    raw_cache[p] = im.convert("RGB")
            im0 = raw_cache[p]
            vw = r.get("valid_width") or im0.width
            if vw < 8 or im0.height < 8:
                tiny_roi_counts[cname] += 1

    # Small roundtrip quantization probe on first 20 MagVAL strips
    rt_samples = [np.asarray(raw_cache[r["img_path"]], dtype=np.uint8) for r in cohorts["magazine_val"][:20]]
    rt_probes = [roundtrip_colorspace_quantization_probe(a) for a in rt_samples]
    roundtrip_summary = {
        k: {
            "mean_abs_diff": round(float(np.mean([p[k]["mean_abs_diff"] for p in rt_probes])), 4),
            "max_abs_diff": float(max(p[k]["max_abs_diff"] for p in rt_probes)),
            "pct_pixels_changed": round(float(np.mean([p[k]["pct_pixels_changed"] for p in rt_probes])), 3),
        }
        for k in ("LAB_roundtrip_only", "YCrCb_roundtrip_only")
    }

    # Precompute supplemental luminance contrast stats on MagVAL & RettyVAL
    contrast_stats: dict[str, dict[str, Any]] = {}
    for cname in ("magazine_val", "retty300_val"):
        cstats = {}
        for arm in ARM_ORDER:
            stds = []
            for r in cohorts[cname]:
                im_p = apply_clahe_pil(raw_cache[r["img_path"]], arm, valid_width=r.get("valid_width"))
                g = np.asarray(im_p.convert("L"), dtype=np.float32)
                stds.append(float(g.std()))
            cstats[arm] = {"mean_luma_std": round(float(np.mean(stds)), 2)}
        contrast_stats[cname] = cstats

    # 3. Load both immutable models & snapshot all 147 BN buffers
    models_spec = [
        ("source_step1000_raw", SOURCE_CKPT, "raw", SOURCE_VOCAB),
        ("main_ep03_raw", E3_CKPT, "raw", EXPANDED_VOCAB),
    ]
    loaded_models = {}
    bn_snaps = {}
    for mname, ckpt_p, arm_k, voc_p in models_spec:
        model, c2i, i2c, _ = _load_arm(ckpt_p, arm_k, voc_p, device)
        loaded_models[mname] = (model, set(c2i.keys()), i2c)
        bn_snaps[mname] = snapshot_bn_buffers(model)
        assert len(bn_snaps[mname]) == 147

    # 4. Run ALL 10 arms (2 models x 5 CLAHE arms), with mandatory parity gate on rgb_noop FIRST!
    # Cache preds[cohort][model][arm] = list[str]
    all_preds: dict[str, dict[str, dict[str, list[str]]]] = {
        cname: {mname: {} for mname, *_ in models_spec} for cname in cohorts
    }
    parity_audit: dict[str, Any] = {}

    for arm in ARM_ORDER:
        t_arm = time.perf_counter()
        # Materialize transformed images for this arm once, reuse for both models
        proc_cache: dict[tuple[str, int | None], Image.Image] = {}
        for cname, rows in cohorts.items():
            for r in rows:
                key = (r["img_path"], r.get("valid_width"))
                if key not in proc_cache:
                    proc_cache[key] = apply_clahe_pil(raw_cache[r["img_path"]], arm, valid_width=r.get("valid_width"))

        for mname, *_ in models_spec:
            model, vocab_set, i2c = loaded_models[mname]
            for cname, rows in cohorts.items():
                preds = []
                for r in rows:
                    im_in = proc_cache[(r["img_path"], r.get("valid_width"))]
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
                all_preds[cname][mname][arm] = preds

        print(f"[clahe] Finished preprocessing arm={arm} for both models in {time.perf_counter()-t_arm:.1f}s", flush=True)

        # Mandatory pre-full-run baseline parity check immediately after rgb_noop!
        if arm == "rgb_noop":
            for mname, *_ in models_spec:
                _, vocab_set, _ = loaded_models[mname]
                m_par = {}
                for cname in ("magazine_val", "magazine_test", "retty300_val", "retty300_test", "heldout_font_resize", "genai_101_130"):
                    got = _score(cohorts[cname], all_preds[cname][mname]["rgb_noop"], vocab_set)["cer_pct"]
                    exp = stored[mname][cname]["overall"]["cer_pct"]
                    diff = round(abs(got - exp), 4)
                    m_par[cname] = {"got": got, "expected": exp, "diff": diff, "passed": diff <= 0.005}
                    assert diff <= 0.005, f"PARITY MISMATCH {mname}/{cname}: got={got} expected={exp}"
                parity_audit[mname] = m_par
            print("[clahe] PARITY GATE PASSED:", json.dumps(parity_audit), flush=True)

    # 5. Verify post-run immutability (files + all 147 BN buffers)
    for mname, *_ in models_spec:
        verify_bn_buffers_identical(loaded_models[mname][0], bn_snaps[mname])
    post_hashes = {
        "source_step1000_raw": sha256_file(SOURCE_CKPT),
        "main_ep03_raw": sha256_file(E3_CKPT),
        "source_vocab_2105": sha256_file(SOURCE_VOCAB),
        "expanded_vocab_2170": sha256_file(EXPANDED_VOCAB),
    }
    assert pre_hashes == post_hashes

    # 6. Compute comprehensive metrics, strata, paired diffs, and page bootstraps
    metrics: dict[str, Any] = {}
    for cname, rows in cohorts.items():
        if cname == "verified_blanks":
            m_blk = {}
            for mname, *_ in models_spec:
                m_blk[mname] = {}
                for arm in ARM_ORDER:
                    ps = all_preds[cname][mname][arm]
                    fp = sum(1 for p in ps if p.strip() != "")
                    m_blk[mname][arm] = {"n": len(rows), "false_positives": fp, "false_positive_rate_pct": round(100.0 * fp / max(1, len(rows)), 2)}
            metrics[cname] = m_blk
            continue

        c_out: dict[str, Any] = {}
        for mname, *_ in models_spec:
            _, vocab_set, _ = loaded_models[mname]
            base_p = all_preds[cname][mname]["rgb_noop"]
            m_out: dict[str, Any] = {}
            for arm in ARM_ORDER:
                ps = all_preds[cname][mname][arm]
                ov = _score(rows, ps, vocab_set)
                entry: dict[str, Any] = {"overall": ov}
                if arm != "rgb_noop":
                    entry["vs_rgb_noop"] = _paired_diff(rows, base_p, ps)
                    if cname in ("magazine_val", "magazine_test", "retty300_val", "retty300_test"):
                        entry["page_bootstrap"] = _paired_page_bootstrap(rows, base_p, ps)

                # Strata
                strata: dict[str, Any] = {}
                if cname in ("magazine_val", "magazine_test", "magazine_train200"):
                    for sname, fn in [
                        ("horiz", lambda r: r["ori"] == 0),
                        ("vert", lambda r: r["ori"] == 1),
                        ("w_le512", lambda r: r["ctc_w"] <= 512),
                        ("w_gt512", lambda r: r["ctc_w"] > 512),
                        ("common_2105_support", lambda r: all(ch in vocab2105_set for ch in r["gt"])),
                    ]:
                        sr = [r for r in rows if fn(r)]
                        sp = [p for r, p in zip(rows, ps) if fn(r)]
                        if sr:
                            strata[sname] = _score(sr, sp, vocab_set)
                    if cname in ("magazine_val", "magazine_test"):
                        strata["per_page"] = {
                            pid: _score([r for r in rows if r["page_id"] == pid], [p for r, p in zip(rows, ps) if r["page_id"] == pid], vocab_set)
                            for pid in sorted({r["page_id"] for r in rows})
                        }
                elif cname in ("retty300_val", "retty300_test"):
                    sr = [r for r in rows if all(ch in vocab2105_set for ch in r["gt"])]
                    sp = [p for r, p in zip(rows, ps) if all(ch in vocab2105_set for ch in r["gt"])]
                    if sr:
                        strata["common_2105_support"] = _score(sr, sp, vocab_set)
                elif cname == "heldout_font_resize":
                    for sname, fn in [
                        ("len_1", lambda r: len(r["gt"]) == 1),
                        ("len_2", lambda r: len(r["gt"]) == 2),
                        ("short_1_2", lambda r: len(r["gt"]) <= 2),
                        ("medium_3_7", lambda r: 3 <= len(r["gt"]) <= 7),
                        ("long_8plus", lambda r: len(r["gt"]) >= 8),
                        ("len_11_14", lambda r: 11 <= len(r["gt"]) <= 14),
                        ("len_15plus", lambda r: len(r["gt"]) >= 15),
                        ("view_clean_control", lambda r: r.get("meta", {}).get("view") == "clean_control"),
                        ("view_resize_only", lambda r: r.get("meta", {}).get("view") == "resize_only"),
                        ("view_resize_mild", lambda r: r.get("meta", {}).get("view") == "resize_mild"),
                    ]:
                        sr = [r for r in rows if fn(r)]
                        sp = [p for r, p in zip(rows, ps) if fn(r)]
                        if sr:
                            strata[sname] = _score(sr, sp, vocab_set)
                elif cname == "genai_101_130":
                    for sname, fn in [
                        ("exposure_historical_heldout_old_val10", lambda r: r.get("meta", {}).get("exposure") == "historical_heldout_old_val10"),
                        ("exposure_known_train_exposed", lambda r: r.get("meta", {}).get("exposure") == "known_train_exposed"),
                        ("horiz", lambda r: r["ori"] == 0),
                        ("vert", lambda r: r["ori"] == 1),
                    ]:
                        sr = [r for r in rows if fn(r)]
                        sp = [p for r, p in zip(rows, ps) if fn(r)]
                        if sr:
                            strata[sname] = _score(sr, sp, vocab_set)
                entry["strata"] = strata
                m_out[arm] = entry
            c_out[mname] = m_out
        metrics[cname] = c_out

        # Save same-order paired predictions JSONL (all 10 arms)
        out_jsonl = DIAG_DIR / f"paired_predictions_{cname}.jsonl"
        with out_jsonl.open("w", encoding="utf-8") as f:
            for idx, r in enumerate(rows):
                rec = {
                    "id": r["id"],
                    "page_id": r.get("page_id", ""),
                    "ori": int(r.get("ori", 0)),
                    "gt": r["gt"],
                    "preds": {
                        f"{mname}__{arm}": all_preds[cname][mname][arm][idx]
                        for mname, *_ in models_spec
                        for arm in ARM_ORDER
                    },
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # 7. VAL + retention-only preferred preprocessing selection (never using TEST!)
    val_selection: dict[str, Any] = {}
    for mname, *_ in models_spec:
        base_retty = metrics["retty300_val"][mname]["rgb_noop"]["overall"]["cer_pct"]
        base_hfr = metrics["heldout_font_resize"][mname]["rgb_noop"]["overall"]["cer_pct"]
        base_blk = metrics["verified_blanks"][mname]["rgb_noop"]["false_positive_rate_pct"]
        eligible = [
            arm for arm in ARM_ORDER
            if metrics["retty300_val"][mname][arm]["overall"]["cer_pct"] <= base_retty + 1.0
            and metrics["heldout_font_resize"][mname][arm]["overall"]["cer_pct"] <= base_hfr + 1.0
            and metrics["verified_blanks"][mname][arm]["false_positive_rate_pct"] <= base_blk + 8.0
        ]
        pool = eligible if eligible else ["rgb_noop"]
        best_arm = min(pool, key=lambda a: (metrics["magazine_val"][mname][a]["overall"]["cer_pct"], metrics["retty300_val"][mname][a]["overall"]["cer_pct"]))
        val_selection[mname] = {
            "preferred_arm_val_only": best_arm,
            "eligible_arms_within_retention_bounds": eligible,
            "note": "Selected strictly on Magazine VAL + Retty VAL/HFR/Blanks retention; TEST arms are exploratory diagnostics only.",
        }

    # 8. Build visual before/after HTML review (all 5 processed crop images + GT/source/E3 predictions + links to 8 corrected v_IMG_*.jpg overlays)
    overlay_dir = EXP_DIR / "evaluation/review/page_overlays"
    overlay_links = []
    if overlay_dir.is_dir():
        for jpg in sorted(overlay_dir.glob("*_overlay.jpg")):
            rel = os.path.relpath(jpg, REVIEW_DIR).replace("\\", "/")
            overlay_links.append((jpg.stem.replace("_overlay", ""), rel))

    html_parts = [
        "<!doctype html><html><head><meta charset='utf-8'><title>Mild CLAHE Diagnostic Review (LAB L vs YCrCb Y)</title>",
        "<style>body{font-family:sans-serif;background:#0e1116;color:#e6edf3;margin:16px;}h1,h2{color:#58a6ff;}table{border-collapse:collapse;width:100%;font-size:12px;margin-bottom:24px;}th,td{border:1px solid #2a3140;padding:6px;text-align:left;vertical-align:top;}th{background:#161b22;position:sticky;top:0;}.thumb{max-height:46px;max-width:220px;border:1px solid #333;display:block;margin-bottom:4px;}.ov-bar{display:flex;flex-wrap:wrap;gap:10px;margin-bottom:18px;}.ov-bar a{color:#79c0ff;background:#161b22;padding:6px 10px;border:1px solid #2a3140;border-radius:4px;text-decoration:none;}</style></head><body>",
        "<h1>Inference-Only Mild CLAHE Diagnostic (LAB L vs YCrCb Y, clip 1.5/2.0, 8×8)</h1>",
        "<p>Models: <code>source_step1000_raw</code> (2105) &amp; <code>main_ep03_raw</code> (2170). Click any crop thumbnail to inspect full original-size PNG. No training or default activation.</p>",
    ]
    if overlay_links:
        html_parts.append("<h2>Corrected v_IMG_*.jpg Source Overlays (Reference Links)</h2><div class='ov-bar'>")
        for pid, rel in overlay_links:
            html_parts.append(f"<a href='{html_mod.escape(rel)}' target='_blank'>{html_mod.escape(pid)} overlay</a>")
        html_parts.append("</div>")

    html_parts.append("<h2>Before vs. After Crops &amp; Predictions (Sampled Magazine VAL/TEST &amp; Retty VAL/TEST)</h2>")
    html_parts.append("<table><thead><tr><th>Cohort / ID / GT</th><th>RGB No-Op</th><th>LAB L 1.5</th><th>LAB L 2.0</th><th>YCrCb Y 1.5</th><th>YCrCb Y 2.0</th></tr></thead><tbody>")

    vis_specs = [("magazine_val", 24), ("magazine_test", 24), ("retty300_val", 18), ("retty300_test", 18)]
    for cname, lim in vis_specs:
        rows = cohorts[cname][:lim]
        for idx, r in enumerate(rows):
            gt = r["gt"]
            cells = []
            for arm in ARM_ORDER:
                im_vis = apply_clahe_pil(raw_cache[r["img_path"]], arm, valid_width=r.get("valid_width"))
                safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{cname}_{r['id']}_{arm}")
                out_png = CROPS_VIS_DIR / f"{safe_id}.png"
                im_vis.save(out_png, format="PNG", compress_level=6)
                rel_png = f"crops/{out_png.name}"
                p_src = all_preds[cname]["source_step1000_raw"][arm][idx]
                p_e3 = all_preds[cname]["main_ep03_raw"][arm][idx]
                c_src = "#3fb950" if p_src == gt else "#ffa657"
                c_e3 = "#3fb950" if p_e3 == gt else "#ffa657"
                cells.append(
                    f"<td><a href='{rel_png}' target='_blank'><img class='thumb' src='{rel_png}'></a>"
                    f"<div><small>Src:</small> <code style='color:{c_src}'>{html_mod.escape(p_src)}</code></div>"
                    f"<div><small>E3:</small> <code style='color:{c_e3}'>{html_mod.escape(p_e3)}</code></div></td>"
                )
            html_parts.append(
                f"<tr><td><strong>{html_mod.escape(cname)}</strong><br>{html_mod.escape(r['id'])} (ori={r['ori']})<br>"
                f"<strong>GT:</strong> <code>{html_mod.escape(gt)}</code></td>{''.join(cells)}</tr>"
            )
    html_parts.append("</tbody></table></body></html>")
    review_html_path = REVIEW_DIR / "index.html"
    review_html_path.write_text("".join(html_parts), encoding="utf-8")

    report = {
        "diagnostic": "inference_only_mild_clahe_lab_ycrcb",
        "precision": "FP32_canonical_greedy",
        "device": str(device),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "opencv_provenance": get_opencv_provenance(),
        "transform_scale_disclosure": {
            "magazine_val_test_train200": "Applied once to full unpadded H=64 native RGB strip (crops_ctc) before right-padding / >512 windowing.",
            "retty300_val_test_and_genai": "Applied once to upright native RGB line crop (display_crop) before H=64 resize, vertical CCW rotation, right-padding, and >512 windowing.",
            "heldout_font_resize_and_blanks": "Applied once to valid content ROI [0..valid_width, 0..64] only; synthetic right-padding preserved untouched and excluded from CLAHE histogram.",
            "full_source_photo_redetection": False,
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
        "cohort_row_hashes": cohort_row_hashes,
        "tiny_roi_lt8px_counts": dict(tiny_roi_counts),
        "roundtrip_quantization_probe_magval20": roundtrip_summary,
        "supplemental_contrast_stats": contrast_stats,
        "val_only_selection": val_selection,
        "metrics": metrics,
        "review_html": str(review_html_path.relative_to(ROOT).as_posix()),
    }
    report_path = DIAG_DIR / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> int:
    notifier = AgyHerdrNotifier(ROOT, DIAG_DIR / "notifications/outbox.json", preferred_session="default")
    job_id = f"clahe_diag_{int(time.time())}"
    try:
        rep = run_clahe_diagnostic()
        m = rep["metrics"]
        msg = (
            f"CLAHE_DIAG_COMPLETE: job_id={job_id}; elapsed={rep['elapsed_seconds']}s; "
            f"E3 MagVAL noop={m['magazine_val']['main_ep03_raw']['rgb_noop']['overall']['cer_pct']}% "
            f"lab1.5={m['magazine_val']['main_ep03_raw']['lab_l_1p5']['overall']['cer_pct']}% "
            f"lab2.0={m['magazine_val']['main_ep03_raw']['lab_l_2p0']['overall']['cer_pct']}% "
            f"y1.5={m['magazine_val']['main_ep03_raw']['ycrcb_y_1p5']['overall']['cer_pct']}% "
            f"y2.0={m['magazine_val']['main_ep03_raw']['ycrcb_y_2p0']['overall']['cer_pct']}%; "
            f"E3 RettyVAL noop={m['retty300_val']['main_ep03_raw']['rgb_noop']['overall']['cer_pct']}% "
            f"lab1.5={m['retty300_val']['main_ep03_raw']['lab_l_1p5']['overall']['cer_pct']}% "
            f"y1.5={m['retty300_val']['main_ep03_raw']['ycrcb_y_1p5']['overall']['cer_pct']}%; "
            f"VAL-pref E3={rep['val_only_selection']['main_ep03_raw']['preferred_arm_val_only']}; "
            f"report={DIAG_DIR / 'report.json'}"
        )
        notifier.notify(job_id=job_id, stage="clahe_diagnostic", event="complete", message=msg)
        print("[clahe] COMPLETED CLEANLY!", flush=True)
        return 0
    except Exception as exc:
        tb = traceback.format_exc()[-1000:]
        notifier.notify(job_id=job_id, stage="clahe_diagnostic", event="failure", message=f"CLAHE_DIAG_FAILED: {exc}\n{tb}")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
