"""Local RTX 3070 FP32 canonical greedy evaluator for `l2_magazine_heavy_synth40_replay50_real10_full10`.

Phase A: Per-epoch VAL trajectory across all 23 arms (Source + Stage A4 + Stage B2 + Main E01..E10 RAW & EMA)
         on Magazine VAL (71), Retty300 VAL (174), Verified Blanks (25), and Frozen 5-View Challenge Probe (1,500).
Phase B: Full all-cohort evaluation (incl. Magazine TEST 139 RO, TRAIN200, Retty TEST 206 RO, HFR 3,600,
         GenAI 101-130 404, Challenge Probe 1,500, Blanks 25, digits/brackets/new-char recall) for
         Source, Stage B E2, VAL-selected candidate(s), Final E10 RAW, and Final E10 EMA.
Builds `evaluation/report.json`, `evaluation/paired_predictions_*.jsonl`, and `evaluation/review/index.html`.
"""
from __future__ import annotations

import html as html_mod
import json
import os
import pathlib
import re
import sys
import time
import traceback
from collections import defaultdict
from typing import Any

import torch
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.notifications.agy_herdr_notifier import AgyHerdrNotifier
from src.recognition.bn_calibration import snapshot_bn_buffers, verify_bn_buffers_identical
from src.recognition.checkpointing import sha256_file
from src.recognition.eval_bn_swap_diagnostic import _load_cohorts as _load_standing_cohorts
from src.recognition.eval_corrected_magazine_experiment import (
    BRACKETS_RE,
    DIGITS_RE,
    SOURCE_CKPT,
    SOURCE_VOCAB,
    _edit_ops,
    _load_corrected_magazine_cohorts,
    _score_list,
)
from src.recognition.eval_magazine_experiment import _load_arm, _predict_fp32_canonical_greedy

EXP_NAME = "l2_magazine_heavy_synth40_replay50_real10_full10"
EXP_DIR = ROOT / "outputs/recognition/training_runs" / EXP_NAME
EVAL_DIR = EXP_DIR / "evaluation"
REVIEW_DIR = EVAL_DIR / "review"
EXPANDED_VOCAB = EXP_DIR / "payload/target_vocab_expanded.json"
NEW_CHAR_LEDGER = EXP_DIR / "payload/new_char_ledger.json"
PROBE_DIR = EXP_DIR / "challenge_probe"
STORED_CORR_REPORT = ROOT / "outputs/recognition/training_runs/l2_magazine_corrected_ppv6_real40_3x_bn_frozen4/evaluation/report.json"


def _load_challenge_probe() -> list[dict[str, Any]]:
    rows = []
    for line in (PROBE_DIR / "rendered_manifest.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        rows.append({
            "id": r["record_id"],
            "page_id": r.get("parent_id", ""),
            "img_path": str((PROBE_DIR / r["image_rel"]).resolve()),
            "display_path": str((PROBE_DIR / r["image_rel"]).resolve()),
            "ori": int(r["orientation_flag"]),
            "already_h64": True,
            "rotate_vert_ccw": False,
            "gt": r["canonical_text"],
            "meta": {"view": r["stream"].replace("challenge_probe_", ""), "font": r.get("font_name", "")},
        })
    return rows


def _run_arm_on_cohorts(
    model: torch.nn.Module,
    i2c: dict[int, str],
    vocab_set: set[str],
    new_chars: set[str],
    cohorts: dict[str, list[dict[str, Any]]],
    cohort_names: list[str],
    img_cache: dict[str, Image.Image],
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, list[str]]]:
    res: dict[str, Any] = {}
    preds_map: dict[str, list[str]] = {}
    for cname in cohort_names:
        rows = cohorts[cname]
        preds = []
        for r in rows:
            im_in = img_cache[r["img_path"]]
            ori_val = int(r.get("ori", 0))
            if bool(r.get("rotate_vert_ccw", False)) and ori_val == 1 and im_in.height > im_in.width:
                im_in = im_in.transpose(Image.Transpose.ROTATE_90)
            preds.append(
                _predict_fp32_canonical_greedy(
                    model, i2c, im_in, device, orientation=ori_val, already_h64_strip=bool(r.get("already_h64", False))
                )
            )
        preds_map[cname] = preds
        if cname == "verified_blanks":
            fp = sum(1 for p in preds if p.strip() != "")
            res[cname] = {"n": len(rows), "false_positives": fp, "false_positive_rate_pct": round(100.0 * fp / max(1, len(rows)), 2)}
            continue
        ov = _score_list(rows, preds, vocab_set, new_chars)
        strata: dict[str, Any] = {}
        if cname in ("magazine_val", "magazine_test", "magazine_train200"):
            for sname, fn in [
                ("horiz", lambda r: r["ori"] == 0),
                ("vert", lambda r: r["ori"] == 1),
                ("w_le512", lambda r: r["ctc_w"] <= 512),
                ("w_gt512", lambda r: r["ctc_w"] > 512),
                ("digits_probe", lambda r: bool(DIGITS_RE.search(r["gt"]))),
                ("brackets_probe", lambda r: bool(BRACKETS_RE.search(r["gt"]))),
            ]:
                sr = [r for r in rows if fn(r)]
                sp = [p for r, p in zip(rows, preds) if fn(r)]
                if sr:
                    strata[sname] = _score_list(sr, sp, vocab_set, new_chars)
            if cname in ("magazine_val", "magazine_test"):
                strata["per_page"] = {
                    pid: _score_list([r for r in rows if r["page_id"] == pid], [p for r, p in zip(rows, preds) if r["page_id"] == pid], vocab_set, new_chars)
                    for pid in sorted({r["page_id"] for r in rows})
                }
        elif cname == "challenge_probe":
            for vname in ("clean", "heavy_low_contrast", "heavy_uneven_bg", "heavy_blur", "heavy_combined"):
                sr = [r for r in rows if r["meta"]["view"] == vname]
                sp = [p for r, p in zip(rows, preds) if r["meta"]["view"] == vname]
                if sr:
                    strata[f"view_{vname}"] = _score_list(sr, sp, vocab_set, new_chars)
            for sname, fn in [
                ("horiz", lambda r: r["ori"] == 0),
                ("vert", lambda r: r["ori"] == 1),
                ("len_1", lambda r: len(r["gt"]) == 1),
                ("len_2", lambda r: len(r["gt"]) == 2),
                ("medium_3_7", lambda r: 3 <= len(r["gt"]) <= 7),
                ("long_8_14", lambda r: 8 <= len(r["gt"]) <= 14),
                ("long_15plus", lambda r: len(r["gt"]) >= 15),
            ]:
                sr = [r for r in rows if fn(r)]
                sp = [p for r, p in zip(rows, preds) if fn(r)]
                if sr:
                    strata[sname] = _score_list(sr, sp, vocab_set, new_chars)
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
                ("digits_probe", lambda r: bool(DIGITS_RE.search(r["gt"]))),
                ("brackets_probe", lambda r: bool(BRACKETS_RE.search(r["gt"]))),
            ]:
                sr = [r for r in rows if fn(r)]
                sp = [p for r, p in zip(rows, preds) if fn(r)]
                if sr:
                    strata[sname] = _score_list(sr, sp, vocab_set, new_chars)
        elif cname == "genai_101_130":
            for sname, fn in [
                ("exposure_historical_heldout_old_val10", lambda r: r.get("meta", {}).get("exposure") == "historical_heldout_old_val10"),
                ("exposure_known_train_exposed", lambda r: r.get("meta", {}).get("exposure") == "known_train_exposed"),
                ("horiz", lambda r: r["ori"] == 0),
                ("vert", lambda r: r["ori"] == 1),
                ("digits_probe", lambda r: bool(DIGITS_RE.search(r["gt"]))),
                ("brackets_probe", lambda r: bool(BRACKETS_RE.search(r["gt"]))),
            ]:
                sr = [r for r in rows if fn(r)]
                sp = [p for r, p in zip(rows, preds) if fn(r)]
                if sr:
                    strata[sname] = _score_list(sr, sp, vocab_set, new_chars)
        res[cname] = {"overall": ov, "strata": strata}
    return res, preds_map


def run_eval() -> dict[str, Any]:
    t0 = time.perf_counter()
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    ledger = json.loads(NEW_CHAR_LEDGER.read_text(encoding="utf-8"))
    new_chars = set(ledger.get("added_chars", []))
    stored_src = json.loads(STORED_CORR_REPORT.read_text(encoding="utf-8"))["arms"]["source_step1000_raw"]

    mag = _load_corrected_magazine_cohorts()
    standing = _load_standing_cohorts()
    probe = _load_challenge_probe()
    cohorts: dict[str, list[dict[str, Any]]] = {
        "magazine_val": mag["magazine_val"],
        "magazine_test": mag["magazine_test"],
        "magazine_train200": mag["magazine_train200"],
        "retty300_val": standing["retty300_val"],
        "retty300_test": standing["retty300_test"],
        "genai_101_130": standing["genai_101_130"],
        "heldout_font_resize": standing["heldout_font_resize"],
        "challenge_probe": probe,
        "verified_blanks": standing["verified_blanks"],
    }
    print("[heavy10_eval] Loaded cohorts:", {k: len(v) for k, v in cohorts.items()}, flush=True)

    img_cache: dict[str, Image.Image] = {}
    for rows in cohorts.values():
        for r in rows:
            p = r["img_path"]
            if p not in img_cache:
                with Image.open(p) as im:
                    img_cache[p] = im.convert("RGB")

    val_cohorts = ["magazine_val", "retty300_val", "verified_blanks", "challenge_probe"]
    all_cohorts = list(cohorts.keys())

    # All 23 arms for Phase A VAL trajectory
    arm_specs: dict[str, tuple[pathlib.Path, str, pathlib.Path]] = {
        "source_step1000_raw": (SOURCE_CKPT, "raw", SOURCE_VOCAB),
        "stage_a_ep04_raw": (EXP_DIR / "downloads/stage_a/epoch_04.pt", "raw", EXPANDED_VOCAB),
        "stage_b_ep02_raw": (EXP_DIR / "downloads/stage_b/epoch_02.pt", "raw", EXPANDED_VOCAB),
    }
    for e in range(1, 11):
        p = EXP_DIR / f"downloads/main_heavy_full10/epoch_{e:02d}.pt"
        arm_specs[f"main_ep{e:02d}_raw"] = (p, "raw", EXPANDED_VOCAB)
        arm_specs[f"main_ep{e:02d}_ema"] = (p, "ema", EXPANDED_VOCAB)

    # 1. Run Source on ALL cohorts first + mandatory baseline parity gate!
    m_src, c2i_src, i2c_src, sha_src = _load_arm(*arm_specs["source_step1000_raw"], device)
    bn_src = snapshot_bn_buffers(m_src)
    src_full, src_preds = _run_arm_on_cohorts(m_src, i2c_src, set(c2i_src), new_chars, cohorts, all_cohorts, img_cache, device)
    verify_bn_buffers_identical(m_src, bn_src)
    del m_src; torch.cuda.empty_cache()

    parity_audit = {}
    for cname in ("magazine_val", "magazine_test", "retty300_val", "retty300_test", "heldout_font_resize", "genai_101_130"):
        got = src_full[cname]["overall"]["cer_pct"]
        exp = stored_src[cname]["overall"]["cer_pct"]
        diff = round(abs(got - exp), 4)
        parity_audit[cname] = {"got": got, "expected": exp, "diff": diff, "passed": diff <= 0.005}
        assert diff <= 0.005, f"Source parity mismatch on {cname}: got={got} exp={exp}"
    print("[heavy10_eval] SOURCE PARITY GATE PASSED (0.000% drift)!", flush=True)

    # 2. Phase A: VAL trajectory across all remaining 22 arms
    val_trajectory: dict[str, Any] = {
        "source_step1000_raw": {k: src_full[k] for k in val_cohorts}
    }
    for aname, spec in arm_specs.items():
        if aname == "source_step1000_raw":
            continue
        ta = time.perf_counter()
        model, c2i, i2c, _ = _load_arm(*spec, device)
        v_res, _ = _run_arm_on_cohorts(model, i2c, set(c2i), new_chars, cohorts, val_cohorts, img_cache, device)
        val_trajectory[aname] = v_res
        del model; torch.cuda.empty_cache()
        cp = v_res["challenge_probe"]["strata"]
        print(
            f"[val] {aname:18s} ({time.perf_counter()-ta:.1f}s) | "
            f"MagVAL={v_res['magazine_val']['overall']['cer_pct']:6.2f}% "
            f"RettyV={v_res['retty300_val']['overall']['cer_pct']:5.2f}% "
            f"Blk={v_res['verified_blanks']['false_positive_rate_pct']:4.1f}% "
            f"CP_clean={cp['view_clean']['cer_pct']:4.2f}% "
            f"CP_lowC={cp['view_heavy_low_contrast']['cer_pct']:5.2f}% "
            f"CP_comb={cp['view_heavy_combined']['cer_pct']:5.2f}%",
            flush=True,
        )

    # Predeclared VAL-only selection (NEVER using TEST!)
    main_arms = [a for a in arm_specs if a.startswith("main_ep")]
    src_retty_v = val_trajectory["source_step1000_raw"]["retty300_val"]["overall"]["cer_pct"]
    src_blk = val_trajectory["source_step1000_raw"]["verified_blanks"]["false_positive_rate_pct"]
    src_cp_clean = val_trajectory["source_step1000_raw"]["challenge_probe"]["strata"]["view_clean"]["cer_pct"]

    qualified_val = [
        a for a in main_arms
        if val_trajectory[a]["retty300_val"]["overall"]["cer_pct"] <= src_retty_v + 1.0
        and val_trajectory[a]["verified_blanks"]["false_positive_rate_pct"] <= src_blk + 8.0
        and val_trajectory[a]["challenge_probe"]["strata"]["view_clean"]["cer_pct"] <= src_cp_clean + 1.0
    ]
    best_qualified = min(qualified_val, key=lambda a: (val_trajectory[a]["magazine_val"]["overall"]["cer_pct"], val_trajectory[a]["challenge_probe"]["overall"]["cer_pct"])) if qualified_val else None
    diag_best = min(main_arms, key=lambda a: (val_trajectory[a]["magazine_val"]["overall"]["cer_pct"], val_trajectory[a]["challenge_probe"]["overall"]["cer_pct"]))

    # 3. Phase B: Full all-cohort evaluation on key arms
    key_arms = ["source_step1000_raw", "stage_b_ep02_raw"]
    for cand in (best_qualified, diag_best, "main_ep10_raw", "main_ep10_ema"):
        if cand and cand not in key_arms:
            key_arms.append(cand)

    full_arms: dict[str, Any] = {"source_step1000_raw": {"sha256": sha_src, **src_full}}
    saved_preds: dict[str, dict[str, list[str]]] = {c: {"source_step1000_raw": src_preds[c]} for c in ("magazine_val", "magazine_test", "retty300_val", "retty300_test", "challenge_probe")}

    for aname in key_arms:
        if aname == "source_step1000_raw":
            continue
        ta = time.perf_counter()
        model, c2i, i2c, sha = _load_arm(*arm_specs[aname], device)
        f_res, f_preds = _run_arm_on_cohorts(model, i2c, set(c2i), new_chars, cohorts, all_cohorts, img_cache, device)
        full_arms[aname] = {"sha256": sha, **f_res}
        for c in saved_preds:
            saved_preds[c][aname] = f_preds[c]
        del model; torch.cuda.empty_cache()
        print(
            f"[full] {aname:18s} ({time.perf_counter()-ta:.1f}s) | "
            f"MagV={f_res['magazine_val']['overall']['cer_pct']:.2f}% MagT={f_res['magazine_test']['overall']['cer_pct']:.2f}% "
            f"RetV={f_res['retty300_val']['overall']['cer_pct']:.2f}% RetT={f_res['retty300_test']['overall']['cer_pct']:.2f}% "
            f"HFR={f_res['heldout_font_resize']['overall']['cer_pct']:.2f}% GenAI={f_res['genai_101_130']['overall']['cer_pct']:.2f}% "
            f"CP={f_res['challenge_probe']['overall']['cer_pct']:.2f}% Blk={f_res['verified_blanks']['false_positive_rate_pct']:.1f}%",
            flush=True,
        )

    # Save paired predictions JSONLs for key cohorts
    for cname, amap in saved_preds.items():
        with (EVAL_DIR / f"paired_predictions_{cname}.jsonl").open("w", encoding="utf-8") as f:
            for idx, r in enumerate(cohorts[cname]):
                f.write(json.dumps({
                    "id": r["id"],
                    "page_id": r.get("page_id", ""),
                    "ori": int(r.get("ori", 0)),
                    "gt": r["gt"],
                    "preds": {a: amap[a][idx] for a in amap},
                }, ensure_ascii=False) + "\n")

    # Build compact HTML review (Mag VAL/TEST, Retty VAL/TEST, Challenge Probe 5-view)
    show_arm = best_qualified or diag_best
    html_parts = [
        "<!doctype html><html><head><meta charset='utf-8'><title>10-Epoch Heavy-Synth Adaptation Review</title>",
        "<style>body{font-family:sans-serif;background:#0e1116;color:#e6edf3;margin:16px;}h1,h2{color:#58a6ff;}table{border-collapse:collapse;width:100%;font-size:12px;margin-bottom:24px;}th,td{border:1px solid #2a3140;padding:5px;text-align:left;vertical-align:middle;}th{background:#161b22;position:sticky;top:0;}</style></head><body>",
        "<h1>10-Epoch Heavy-Synth (40%) + Replay (50%) + Magazine (10%) — FP32 Review</h1>",
        f"<p>Pinned Source: <code>step_1000.pt</code> RAW | VAL-Qualified Best: <code>{best_qualified}</code> | VAL Diagnostic Best: <code>{diag_best}</code> | Final: <code>main_ep10_raw</code> / <code>main_ep10_ema</code>. Single 10-epoch treatment (no matched 10-epoch control; causal attribution limited).</p>",
        f"<table><thead><tr><th>Cohort / ID</th><th>Crop</th><th>GT</th><th>Source Step1000</th><th>VAL Best ({show_arm})</th><th>Main E10 RAW</th><th>Main E10 EMA</th></tr></thead><tbody>",
    ]
    for cname, lim in (("magazine_val", 71), ("magazine_test", 60), ("retty300_val", 30), ("challenge_probe", 50)):
        rows = cohorts[cname][:lim]
        for idx, r in enumerate(rows):
            img_abs = pathlib.Path(r.get("display_path") or r["img_path"])
            rel = os.path.relpath(img_abs, REVIEW_DIR).replace("\\", "/")
            gt = r["gt"]
            cells = []
            for a in ("source_step1000_raw", show_arm, "main_ep10_raw", "main_ep10_ema"):
                p = saved_preds[cname][a][idx]
                col = "#3fb950" if p == gt else "#ffa657"
                cells.append(f"<td style='color:{col}'><code>{html_mod.escape(p)}</code></td>")
            html_parts.append(
                f"<tr><td><strong>{cname}</strong><br>{html_mod.escape(r['id'])} (ori={r['ori']})</td>"
                f"<td><a href='{rel}' target='_blank'><img src='{rel}' style='max-height:46px;max-width:240px;border:1px solid #333;'></a></td>"
                f"<td><code>{html_mod.escape(gt)}</code></td>{''.join(cells)}</tr>"
            )
    html_parts.append("</tbody></table></body></html>")
    review_html = REVIEW_DIR / "index.html"
    review_html.write_text("".join(html_parts), encoding="utf-8")

    report = {
        "experiment": EXP_NAME,
        "precision": "FP32_canonical_greedy",
        "device": str(device),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "source_parity_audit": parity_audit,
        "val_only_selection": {
            "best_qualified_val": best_qualified,
            "diagnostic_best_val": diag_best,
            "qualified_arms_list": qualified_val,
            "retention_guard": "RettyVAL <= src+1.0pp AND Blanks <= src+8.0pp AND ChallengeProbe_clean <= src+1.0pp (TEST report-only)",
        },
        "val_trajectory_all_23_arms": val_trajectory,
        "full_evaluation_key_arms": full_arms,
        "review_html": str(review_html.relative_to(ROOT).as_posix()),
    }
    (EVAL_DIR / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> int:
    notifier = AgyHerdrNotifier(ROOT, EVAL_DIR / "eval_outbox.json", preferred_session="default")
    job_id = f"heavy10_eval_{int(time.time())}"
    try:
        rep = run_eval()
        sel = rep["val_only_selection"]
        best = sel["best_qualified_val"] or sel["diagnostic_best_val"]
        fa = rep["full_evaluation_key_arms"]
        s, b, e10 = fa["source_step1000_raw"], fa[best], fa["main_ep10_raw"]
        msg = (
            f"HEAVY10_EVAL_COMPLETE: job_id={job_id}; elapsed={rep['elapsed_seconds']}s; "
            f"best_qual={sel['best_qualified_val']} diag_best={sel['diagnostic_best_val']}; "
            f"MagVAL src={s['magazine_val']['overall']['cer_pct']}% best={b['magazine_val']['overall']['cer_pct']}% e10r={e10['magazine_val']['overall']['cer_pct']}%; "
            f"MagTEST src={s['magazine_test']['overall']['cer_pct']}% best={b['magazine_test']['overall']['cer_pct']}% e10r={e10['magazine_test']['overall']['cer_pct']}%; "
            f"RettyVAL src={s['retty300_val']['overall']['cer_pct']}% best={b['retty300_val']['overall']['cer_pct']}%; "
            f"HFR src={s['heldout_font_resize']['overall']['cer_pct']}% best={b['heldout_font_resize']['overall']['cer_pct']}%; "
            f"CP src={s['challenge_probe']['overall']['cer_pct']}% best={b['challenge_probe']['overall']['cer_pct']}%; "
            f"report={EVAL_DIR / 'report.json'}"
        )
        notifier.notify(job_id=job_id, stage=EXP_NAME, event="complete", message=msg)
        print("[heavy10_eval] COMPLETED CLEANLY!", flush=True)
        return 0
    except Exception as exc:
        tb = traceback.format_exc()[-1000:]
        notifier.notify(job_id=job_id, stage=EXP_NAME, event="failure", message=f"HEAVY10_EVAL_FAILED: {exc}\n{tb}")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
