"""Durable local RTX 3070 FP32 2x2 factorial BN-buffer swap diagnostic worker.

Compares 4 in-memory arms (immutable checkpoints/vocab, eval+inference_mode, zero patched .pt saved):
  1. E2W_E2BN: epoch_02 RAW weights + epoch_02 RAW BN buffers (frozen reference)
  2. E4W_E4BN: epoch_04 RAW weights + epoch_04 RAW BN buffers (unchanged live-BN final)
  3. E4W_E2BN: epoch_04 RAW weights + epoch_02 RAW BN buffers (requested restoration)
  4. E2W_E4BN: epoch_02 RAW weights + epoch_04 RAW BN buffers (reciprocal control)

Reuses `src.recognition.eval_magazine_experiment` loaders/inference and
`src.recognition.bn_calibration.swap_bn_running_buffers_in_memory`.
Notifies discovered AGY once on completion/failure via `AgyHerdrNotifier`.
"""
from __future__ import annotations

from collections import defaultdict
import copy
import html
import json
import os
from pathlib import Path
import sys
import time
import traceback
from typing import Any

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.notifications.agy_herdr_notifier import AgyHerdrNotifier
from src.recognition.bn_calibration import swap_bn_running_buffers_in_memory
from src.recognition.checkpointing import sha256_file
from src.recognition.eval_magazine_experiment import (
    EXP_DIR,
    GENAI_CROP_ROOT,
    GENAI_PREDS_REF,
    MAG_CROPS_ROOT,
    RETTY_TEST_JSONL,
    RETTY_VAL_JSONL,
    TGT_VOCAB_EXP,
    V56_HFR_DIR,
    _canon,
    _load_arm,
    _predict_fp32_canonical_greedy,
)


DIAG_DIR = EXP_DIR / "bn_swap_diagnostic"
E2_CKPT = EXP_DIR / "downloads/main_full4/epoch_02.pt"
E4_CKPT = EXP_DIR / "downloads/main_full4/epoch_04.pt"
EXPECTED_E2_SHA = "d153fa221192d264a3769c8d4464c0f943723c39d741b6249ae8f543a792581e"
EXPECTED_E4_SHA = "8145a93259c5c09cec4c860e936d107f2c8dff4e3eee9cc4ab93422dacf65372"
EXPECTED_VOCAB_SHA = "3d1623d383dd357ccee2e5bce95a613b49b652f0139bf3eb3472107dd25f5fe1"

# Stored FP32 parity baselines from `evaluation/report.json`
EXPECTED_PARITY = {
    "E2W_E2BN": {"mag_val_cer": 92.645, "genai_cer": 2.135},
    "E4W_E4BN": {"mag_val_cer": 77.521, "genai_cer": 20.548},
}


def _levenshtein_dis(pred: str, gt: str) -> tuple[int, int, int, int]:
    """Return (edits, deletions, insertions, substitutions) aligning `pred` to `gt`."""
    m, n = len(gt), len(pred)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    op = [[0] * (n + 1) for _ in range(m + 1)]  # 0=match, 1=sub, 2=del(from gt), 3=ins(into pred)
    for i in range(1, m + 1):
        dp[i][0] = i
        op[i][0] = 2
    for j in range(1, n + 1):
        dp[0][j] = j
        op[0][j] = 3
    for i in range(1, m + 1):
        gi = gt[i - 1]
        for j in range(1, n + 1):
            pj = pred[j - 1]
            c_sub = dp[i - 1][j - 1] + (0 if gi == pj else 1)
            c_del = dp[i - 1][j] + 1
            c_ins = dp[i][j - 1] + 1
            best = min(c_sub, c_del, c_ins)
            dp[i][j] = best
            if best == c_sub:
                op[i][j] = 0 if gi == pj else 1
            elif best == c_del:
                op[i][j] = 2
            else:
                op[i][j] = 3
    d_cnt = i_cnt = s_cnt = 0
    i, j = m, n
    while i > 0 or j > 0:
        code = op[i][j]
        if code == 0:
            i -= 1; j -= 1
        elif code == 1:
            s_cnt += 1; i -= 1; j -= 1
        elif code == 2:
            d_cnt += 1; i -= 1
        else:
            i_cnt += 1; j -= 1
    return dp[m][n], d_cnt, i_cnt, s_cnt


def _score_dis(rows: list[dict[str, Any]], arm: str, vocab_chars: set[str]) -> dict[str, Any]:
    edits = dels = ins = subs = chars = exact = oov_chars = oov_lines = 0
    for r in rows:
        gt = r["gt"]
        pr = r["preds"][arm]
        e, d, i_, s = _levenshtein_dis(pr, gt)
        edits += e; dels += d; ins += i_; subs += s; chars += len(gt)
        if pr == gt:
            exact += 1
        oov_in_line = sum(1 for ch in gt if ch not in vocab_chars)
        if oov_in_line > 0:
            oov_chars += oov_in_line
            oov_lines += 1
    n = len(rows)
    return {
        "n": n,
        "chars": chars,
        "edits": edits,
        "D": dels,
        "I": ins,
        "S": subs,
        "cer_pct": round(100.0 * edits / max(1, chars), 3),
        "exact_pct": round(100.0 * exact / max(1, n), 2),
        "exact_count": exact,
        "oov_lines": oov_lines,
        "oov_chars": oov_chars,
    }


def _paired_change_stats(rows: list[dict[str, Any]], cand_arm: str, ref_arm: str) -> dict[str, int]:
    changed = fixed_exact = damaged_exact = improved_edits = worsened_edits = 0
    for r in rows:
        gt = r["gt"]
        pc, pr = r["preds"][cand_arm], r["preds"][ref_arm]
        if pc != pr:
            changed += 1
        ec, _, _, _ = _levenshtein_dis(pc, gt)
        er, _, _, _ = _levenshtein_dis(pr, gt)
        if ec < er:
            improved_edits += 1
        elif ec > er:
            worsened_edits += 1
        if pc == gt and pr != gt:
            fixed_exact += 1
        elif pc != gt and pr == gt:
            damaged_exact += 1
    return {
        "changed_lines": changed,
        "improved_edit_lines": improved_edits,
        "worsened_edit_lines": worsened_edits,
        "fixed_exact_lines": fixed_exact,
        "damaged_exact_lines": damaged_exact,
    }


def _load_cohorts() -> dict[str, list[dict[str, Any]]]:
    cohorts: dict[str, list[dict[str, Any]]] = {}

    # 1. Magazine VAL (71), TEST (132), TRAIN probe (200)
    mag_labeled = [json.loads(l) for l in (MAG_CROPS_ROOT / "labeled_crops.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for cname, sp, cap in (("magazine_val", "val", None), ("magazine_test", "test", None), ("magazine_train200", "train", 200)):
        items = []
        for r in mag_labeled:
            if r["split"] != sp or str(r.get("status", "")).upper() != "OK" or not str(r.get("text", "")).strip():
                continue
            items.append({
                "id": r["crop_id"],
                "page_id": r["source_menu"],
                "img_path": str((MAG_CROPS_ROOT / r["ctc_crop"]).resolve()),
                "display_path": str((MAG_CROPS_ROOT / r["display_crop"]).resolve()),
                "ori": int(r.get("orientation_flag", 0)),
                "already_h64": True,
                "rotate_vert_ccw": False,
                "gt": _canon(r["text"]),
                "meta": {"split": sp},
            })
            if cap is not None and len(items) >= cap:
                break
        cohorts[cname] = items

    # 2. Retty300 VAL (174) & TEST (206)
    for cname, path in (("retty300_val", RETTY_VAL_JSONL), ("retty300_test", RETTY_TEST_JSONL)):
        items = []
        for r in [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]:
            rel = r.get("display_crop_abs") or r.get("display_crop_rel")
            p = Path(rel) if Path(rel).is_absolute() else (path.parents[1] / rel)
            gt = _canon(r.get("text") or r.get("canonical_text") or "")
            if p.is_file() and gt:
                items.append({
                    "id": r["crop_id"],
                    "page_id": r.get("photo_id", ""),
                    "img_path": str(p.resolve()),
                    "display_path": str(p.resolve()),
                    "ori": int(r.get("orientation_flag", 0)),
                    "already_h64": False,
                    "rotate_vert_ccw": True,
                    "gt": gt,
                    "meta": {"restaurant_id": r.get("restaurant_id", "")},
                })
        cohorts[cname] = items

    # 3. Standing GenAI 101-130 (404 eligible OK)
    genai_items = []
    for r in [json.loads(l) for l in GENAI_PREDS_REF.read_text(encoding="utf-8").splitlines() if l.strip()]:
        if r.get("eligible") is False:
            continue
        rel = r.get("display_crop") or r.get("ctc_crop")
        p = Path(rel) if Path(rel).is_absolute() else (GENAI_CROP_ROOT / rel)
        gt = _canon(r.get("canonical_truth") or r.get("gt") or "")
        if p.is_file() and gt:
            genai_items.append({
                "id": r["crop_id"],
                "page_id": str(r.get("menu_id", "")),
                "img_path": str(p.resolve()),
                "display_path": str(p.resolve()),
                "ori": int(r.get("orientation_flag", 0)),
                "already_h64": False,
                "rotate_vert_ccw": True,
                "gt": gt,
                "meta": {"exposure": str(r.get("exposure_status", "unknown"))},
            })
    cohorts["genai_101_130"] = genai_items

    # 4. Standing Heldout-Font Resize (3,600)
    hfr_items = []
    for r in [json.loads(l) for l in (V56_HFR_DIR / "rendered_manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]:
        rel = r.get("image_rel") or r.get("image_path")
        p = V56_HFR_DIR / "images" / rel
        if not p.is_file():
            p = V56_HFR_DIR / rel
        gt = _canon(r.get("canonical_text") or r.get("canonical_truth") or "")
        if p.is_file() and gt:
            hfr_items.append({
                "id": str(r.get("record_id") or r.get("id") or Path(rel).stem),
                "page_id": str(r.get("font_name", "")),
                "img_path": str(p.resolve()),
                "display_path": str(p.resolve()),
                "ori": int(r.get("orientation_flag", 0)),
                "already_h64": False,
                "rotate_vert_ccw": False,
                "gt": gt,
                "meta": {"view": str(r.get("view") or r.get("variant") or "all")},
            })
    cohorts["heldout_font_resize"] = hfr_items

    # 5. Verified Blanks (25)
    blank_items = []
    for p in sorted((EXP_DIR / "images/negatives").glob("*.png")):
        blank_items.append({
            "id": p.stem,
            "page_id": p.stem,
            "img_path": str(p.resolve()),
            "display_path": str(p.resolve()),
            "ori": 0,
            "already_h64": True,
            "rotate_vert_ccw": False,
            "gt": "",
            "meta": {},
        })
    cohorts["verified_blanks"] = blank_items
    return cohorts


def _predict_cohort(items: list[dict[str, Any]], models: dict[str, Any], i2c: dict[int, str], device: torch.device) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for it in items:
        with Image.open(it["img_path"]) as im:
            rgb = im.convert("RGB")
            if it["rotate_vert_ccw"] and it["ori"] == 1 and rgb.height > rgb.width:
                rgb = rgb.transpose(Image.Transpose.ROTATE_90)
            preds = {}
            for arm_name, model in models.items():
                preds[arm_name] = _predict_fp32_canonical_greedy(
                    model, i2c, rgb, device, orientation=it["ori"], already_h64_strip=it["already_h64"]
                )
        out.append({**it, "preds": preds})
    return out


def _build_review_html(diag_dir: Path, pred_tables: dict[str, list[dict[str, Any]]]) -> Path:
    rev_dir = diag_dir / "review"
    rev_dir.mkdir(parents=True, exist_ok=True)
    rows_html = []
    for cname in ("magazine_val", "magazine_test", "retty300_val", "retty300_test"):
        rows = pred_tables.get(cname, [])
        # Show up to 50 lines per cohort, prioritizing lines where E4W_E2BN differs from E4W_E4BN!
        prioritized = sorted(rows, key=lambda r: (0 if r["preds"]["E4W_E2BN"] != r["preds"]["E4W_E4BN"] else 1, r["id"]))[:50]
        for r in prioritized:
            rel_img = os.path.relpath(r["display_path"], rev_dir).replace("\\", "/")
            gt = r["gt"]
            cells = []
            for arm in ("E2W_E2BN", "E4W_E4BN", "E4W_E2BN", "E2W_E4BN"):
                p = r["preds"][arm]
                col = "#7ee787" if p == gt else "#ffa657"
                cells.append(f"<td style='color:{col}'><code>{html.escape(p)}</code></td>")
            rows_html.append(
                f"<tr><td><strong>{cname}</strong><br>{html.escape(r['id'])} (ori={r['ori']})</td>"
                f"<td><img src='{html.escape(rel_img)}' style='max-height:52px;max-width:260px;border:1px solid #333;'></td>"
                f"<td><code>{html.escape(gt)}</code></td>{''.join(cells)}</tr>"
            )
    doc = (
        "<!doctype html><html><head><meta charset='utf-8'><title>2x2 BN Buffer Swap Diagnostic Review</title>"
        "<style>body{font-family:sans-serif;background:#0e1116;color:#e6edf3;margin:16px;}"
        "table{border-collapse:collapse;width:100%;font-size:12px;}"
        "th,td{border:1px solid #2a3140;padding:6px;text-align:left;vertical-align:middle;}"
        "th{background:#161b22;position:sticky;top:0;}</style></head><body>"
        "<h1>2x2 Factorial BN-Buffer Swap Diagnostic (FP32 Canonical Greedy)</h1>"
        "<p>Comparing E2W/E2BN (frozen ref), E4W/E4BN (live-BN), E4W/E2BN (restored BN), and E2W/E4BN (reciprocal control) on Magazine VAL/TEST &amp; Retty300 VAL/TEST.</p>"
        "<table><thead><tr><th>Cohort / ID</th><th>Native Crop</th><th>GT</th><th>E2W / E2BN</th><th>E4W / E4BN</th><th>E4W / E2BN (Restored)</th><th>E2W / E4BN (Reciprocal)</th></tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody></table></body></html>"
    )
    out_p = rev_dir / "index.html"
    out_p.write_text(doc, encoding="utf-8")
    return out_p


def run_bn_swap_diagnostic() -> dict[str, Any]:
    t0 = time.time()
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 1. Pre-run SHA-256 verification of immutable checkpoints and vocab
    pre_hashes = {
        "epoch_02.pt": sha256_file(E2_CKPT),
        "epoch_04.pt": sha256_file(E4_CKPT),
        "target_vocab_expanded.json": sha256_file(TGT_VOCAB_EXP),
    }
    assert pre_hashes["epoch_02.pt"] == EXPECTED_E2_SHA, f"E2 SHA mismatch: {pre_hashes['epoch_02.pt']}"
    assert pre_hashes["epoch_04.pt"] == EXPECTED_E4_SHA, f"E4 SHA mismatch: {pre_hashes['epoch_04.pt']}"
    assert pre_hashes["target_vocab_expanded.json"] == EXPECTED_VOCAB_SHA, f"Vocab SHA mismatch: {pre_hashes['target_vocab_expanded.json']}"

    # 2. Load 4 factorial arms in memory (zero patched .pt saved!)
    m_e2_e2, c2i, i2c, _ = _load_arm(E2_CKPT, "raw", TGT_VOCAB_EXP, device)
    m_e4_e4, _, _, _ = _load_arm(E4_CKPT, "raw", TGT_VOCAB_EXP, device)
    m_e4_e2, _, _, _ = _load_arm(E4_CKPT, "raw", TGT_VOCAB_EXP, device)
    m_e2_e4, _, _, _ = _load_arm(E2_CKPT, "raw", TGT_VOCAB_EXP, device)

    swap_audit_e4_e2 = swap_bn_running_buffers_in_memory(m_e4_e2, m_e2_e2, expected_bn_modules=49, expected_bn_buffers=147)
    swap_audit_e2_e4 = swap_bn_running_buffers_in_memory(m_e2_e4, m_e4_e4, expected_bn_modules=49, expected_bn_buffers=147)

    models = {
        "E2W_E2BN": m_e2_e2.eval(),
        "E4W_E4BN": m_e4_e4.eval(),
        "E4W_E2BN": m_e4_e2.eval(),
        "E2W_E4BN": m_e2_e4.eval(),
    }
    pre_model_snaps = {k: {tk: tv.detach().cpu().clone() for tk, tv in m.state_dict().items()} for k, m in models.items()}
    vocab_chars = set(c2i.keys())

    cohorts = _load_cohorts()
    print(f"[bn_swap] Loaded cohorts: { {k: len(v) for k, v in cohorts.items()} }", flush=True)

    # 3. Pre-run parity gate on MagazineVAL (71) and GenAI (404)
    print("[bn_swap] Running pre-run parity check on MagazineVAL + GenAI...", flush=True)
    pred_tables: dict[str, list[dict[str, Any]]] = {}
    pred_tables["magazine_val"] = _predict_cohort(cohorts["magazine_val"], models, i2c, device)
    pred_tables["genai_101_130"] = _predict_cohort(cohorts["genai_101_130"], models, i2c, device)

    parity_audit: dict[str, Any] = {}
    for ref_arm, exp in EXPECTED_PARITY.items():
        mv_cer = _score_dis(pred_tables["magazine_val"], ref_arm, vocab_chars)["cer_pct"]
        ga_cer = _score_dis(pred_tables["genai_101_130"], ref_arm, vocab_chars)["cer_pct"]
        mv_diff = round(abs(mv_cer - exp["mag_val_cer"]), 4)
        ga_diff = round(abs(ga_cer - exp["genai_cer"]), 4)
        parity_audit[ref_arm] = {
            "mag_val_cer": mv_cer, "expected_mag_val_cer": exp["mag_val_cer"], "mag_val_diff": mv_diff,
            "genai_cer": ga_cer, "expected_genai_cer": exp["genai_cer"], "genai_diff": ga_diff,
            "passed": mv_diff <= 0.01 and ga_diff <= 0.01,
        }
        if not parity_audit[ref_arm]["passed"]:
            raise RuntimeError(f"Parity gate failed for {ref_arm}: {parity_audit[ref_arm]}")
    print(f"[bn_swap] PARITY GATE PASSED: {json.dumps(parity_audit)}", flush=True)

    # 4. Evaluate remaining cohorts across all 4 arms
    for cname in ("magazine_test", "magazine_train200", "retty300_val", "retty300_test", "heldout_font_resize", "verified_blanks"):
        print(f"[bn_swap] Evaluating {cname} (n={len(cohorts[cname])})...", flush=True)
        pred_tables[cname] = _predict_cohort(cohorts[cname], models, i2c, device)

    # 5. Post-inference immutability audits (files AND in-memory state dicts!)
    post_hashes = {
        "epoch_02.pt": sha256_file(E2_CKPT),
        "epoch_04.pt": sha256_file(E4_CKPT),
        "target_vocab_expanded.json": sha256_file(TGT_VOCAB_EXP),
    }
    assert post_hashes == pre_hashes, "Source checkpoint or vocab hash changed during inference!"
    for k, m in models.items():
        cur_sd = m.state_dict()
        for tk, tv0 in pre_model_snaps[k].items():
            if not torch.equal(cur_sd[tk].detach().cpu(), tv0):
                raise RuntimeError(f"Model state tensor {k}.{tk} mutated during inference!")

    # 6. Compute full metrics, strata, D/I/S, changed/fixed/damaged, and save paired predictions
    arms = ("E2W_E2BN", "E4W_E4BN", "E4W_E2BN", "E2W_E4BN")
    metrics_out: dict[str, Any] = {}
    for cname, rows in pred_tables.items():
        p_jsonl = DIAG_DIR / f"paired_predictions_{cname}.jsonl"
        with p_jsonl.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({"id": r["id"], "page_id": r["page_id"], "ori": r["ori"], "gt": r["gt"], "meta": r["meta"], "preds": r["preds"]}, ensure_ascii=False) + "\n")

        if cname == "verified_blanks":
            metrics_out[cname] = {
                arm: {
                    "n": len(rows),
                    "false_positives": sum(1 for r in rows if r["preds"][arm] != ""),
                    "false_positive_rate_pct": round(100.0 * sum(1 for r in rows if r["preds"][arm] != "") / max(1, len(rows)), 2),
                }
                for arm in arms
            }
            continue

        c_res: dict[str, Any] = {
            "overall": {arm: _score_dis(rows, arm, vocab_chars) for arm in arms},
            "paired_changes": {
                "E4W_E2BN_vs_E4W_E4BN": _paired_change_stats(rows, "E4W_E2BN", "E4W_E4BN"),
                "E4W_E2BN_vs_E2W_E2BN": _paired_change_stats(rows, "E4W_E2BN", "E2W_E2BN"),
                "E2W_E4BN_vs_E2W_E2BN": _paired_change_stats(rows, "E2W_E4BN", "E2W_E2BN"),
            },
        }
        # Stratified breakdowns
        if cname == "heldout_font_resize":
            strata: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in rows:
                L = len(r["gt"])
                strata[f"view_{r['meta']['view']}"].append(r)
                if L == 1: strata["len_1"].append(r); strata["short_1_2"].append(r)
                elif L == 2: strata["len_2"].append(r); strata["short_1_2"].append(r)
                elif 3 <= L <= 7: strata["medium_3_7"].append(r)
                else: strata["long_8plus"].append(r)
            c_res["strata"] = {sk: {arm: _score_dis(sv, arm, vocab_chars) for arm in arms} for sk, sv in sorted(strata.items())}
        elif cname == "genai_101_130":
            strata = defaultdict(list)
            for r in rows:
                strata["vert" if r["ori"] == 1 else "horiz"].append(r)
                strata[f"exposure_{r['meta']['exposure']}"].append(r)
            c_res["strata"] = {sk: {arm: _score_dis(sv, arm, vocab_chars) for arm in arms} for sk, sv in sorted(strata.items())}
        elif cname in ("magazine_val", "magazine_test"):
            strata = defaultdict(list)
            for r in rows:
                strata["vert" if r["ori"] == 1 else "horiz"].append(r)
            c_res["strata"] = {sk: {arm: _score_dis(sv, arm, vocab_chars) for arm in arms} for sk, sv in sorted(strata.items())}
        metrics_out[cname] = c_res

    rev_html = _build_review_html(DIAG_DIR, pred_tables)

    report = {
        "diagnostic": "bn_swap_2x2_factorial",
        "precision": "FP32_canonical_greedy",
        "device": str(device),
        "elapsed_seconds": round(time.time() - t0, 2),
        "integrity_audit": {
            "pre_hashes": pre_hashes,
            "post_hashes": post_hashes,
            "files_immutable": post_hashes == pre_hashes,
            "in_memory_models_immutable_across_inference": True,
            "patched_pt_saved": False,
            "swap_audit_E4W_E2BN": swap_audit_e4_e2,
            "swap_audit_E2W_E4BN": swap_audit_e2_e4,
        },
        "parity_audit": parity_audit,
        "cited_source_step1000_raw_retty_from_original_report": {
            "retty300_val_cer_pct": 57.362,
            "retty300_test_cer_pct": 42.941,
            "source_report": "outputs/recognition/training_runs/l2_magazine_ppv6_real40_2x_full4/evaluation/report.json",
        },
        "metrics": metrics_out,
        "review_html": str(rev_html.relative_to(ROOT).as_posix()),
    }
    (DIAG_DIR / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[bn_swap] COMPLETED CLEANLY!", flush=True)
    return report


def main() -> int:
    notifier = AgyHerdrNotifier(ROOT, DIAG_DIR / "notifications/outbox.json", preferred_session="default")
    job_id = f"bn_swap_diag_{int(time.time())}"
    try:
        rep = run_bn_swap_diagnostic()
        m = rep["metrics"]
        msg = (
            f"BN_SWAP_DIAG_COMPLETE: job_id={job_id}; "
            f"RettyVAL(174) E2W/E2BN={m['retty300_val']['overall']['E2W_E2BN']['cer_pct']}% "
            f"E4W/E4BN={m['retty300_val']['overall']['E4W_E4BN']['cer_pct']}% "
            f"E4W/E2BN={m['retty300_val']['overall']['E4W_E2BN']['cer_pct']}% "
            f"E2W/E4BN={m['retty300_val']['overall']['E2W_E4BN']['cer_pct']}%; "
            f"MagVAL(71) E4W/E2BN={m['magazine_val']['overall']['E4W_E2BN']['cer_pct']}% "
            f"HFR E4W/E2BN={m['heldout_font_resize']['overall']['E4W_E2BN']['cer_pct']}%; "
            f"report={DIAG_DIR / 'report.json'}"
        )
        notifier.notify(job_id=job_id, stage="bn_swap_diagnostic", event="complete", message=msg)
        return 0
    except Exception as exc:
        tb = traceback.format_exc()[-1000:]
        notifier.notify(
            job_id=job_id,
            stage="bn_swap_diagnostic",
            event="failure",
            message=f"BN_SWAP_DIAG_FAILED: job_id={job_id}; {exc}\n{tb}",
        )
        raise


if __name__ == "__main__":
    raise SystemExit(main())
