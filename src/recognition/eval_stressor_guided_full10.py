"""Local RTX 3070 FP32 canonical greedy evaluator for `l2_stressor_guided_real10_replay50_heavy40_full10`.

Reuses shared loaders/scorers from `eval_heavy10_experiment.py`, `eval_corrected_magazine_experiment.py`,
`eval_bn_swap_diagnostic.py`, and `eval_magazine_experiment.py` (zero cloned inference/metric code).

Phase A (22 arms): Source Step1000 RAW, heavy10 E10 RAW (init), + Main E01..E10 RAW & EMA on
  MagVAL(71), RettyVAL(174), Blank25(25), Blank200(200), ConfirmationProbe600(600).
Phase B (key arms): Full standing cohorts (MagVAL/TEST/TRAIN200, RettyVAL/TEST, HFR 3600 + length bins,
  GenAI101-130 404, Blank25, Blank200, ChallengeProbe1500, ConfirmationProbe600 breakdowns,
  and 2800 Eight-Stressor DEV benchmark breakdowns).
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
    SOURCE_CKPT,
    SOURCE_VOCAB,
    _load_corrected_magazine_cohorts,
    _score_list,
)
from src.recognition.eval_heavy10_experiment import _load_challenge_probe, _run_arm_on_cohorts
from src.recognition.eval_magazine_experiment import _load_arm, _predict_fp32_canonical_greedy

EXP_NAME = "l2_stressor_guided_real10_replay50_heavy40_full10"
EXP_DIR = ROOT / "outputs/recognition/training_runs" / EXP_NAME
PREV_EXP = ROOT / "outputs/recognition/training_runs/l2_magazine_heavy_synth40_replay50_real10_full10"
BENCH_DEV_DIR = ROOT / "outputs/recognition/evaluation/synthetic_eight_stressors_20261125"
EVAL_DIR = EXP_DIR / "evaluation"
REVIEW_DIR = EVAL_DIR / "review"

INIT_CKPT = PREV_EXP / "downloads/main_heavy_full10/epoch_10.pt"
EXPANDED_VOCAB = EXP_DIR / "payload/target_vocab_expanded.json"
NEW_CHAR_LEDGER = PREV_EXP / "payload/new_char_ledger.json"


def _load_manifest_rows(manifest_path: pathlib.Path, base_dir: pathlib.Path, *, is_blank: bool = False) -> list[dict[str, Any]]:
    rows = []
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        img_p = str((base_dir / r["image_rel"]).resolve())
        is_unr = bool(
            r.get(
                "is_unreadable_extreme",
                (r.get("stressor_meta") or {}).get("is_unreadable_extreme", False),
            )
        )
        rows.append({
            "id": r.get("record_id", r.get("id", "")),
            "page_id": r.get("pair_id", r.get("base_id", "")),
            "img_path": img_p,
            "display_path": img_p,
            "ori": int(r.get("orientation_flag", r.get("ori", 0))),
            "already_h64": True,
            "rotate_vert_ccw": False,
            "gt": "" if is_blank else r.get("canonical_text", r.get("gt", "")),
            "meta": {
                "group": r.get("group", ""),
                "category": r.get("category", ""),
                "severity": r.get("severity", ""),
                "stressors": r.get("stressors", []),
                "is_unreadable_extreme": is_unr,
                "font": r.get("font_name", ""),
            },
        })
    return rows


def _score_probe_breakdowns(
    rows: list[dict[str, Any]],
    preds: list[str],
    vocab_set: set[str],
    new_chars: set[str],
    *,
    tag: str,
) -> dict[str, Any]:
    out: dict[str, Any] = {"tag": tag, "n": len(rows)}
    by_group: dict[str, list[tuple[dict[str, Any], str]]] = defaultdict(list)
    by_cat: dict[str, list[tuple[dict[str, Any], str]]] = defaultdict(list)
    for r, p in zip(rows, preds):
        g = r["meta"]["group"]
        by_group[g].append((r, p))
        if g != "clean":
            by_cat[r["meta"]["category"]].append((r, p))
    out["by_group"] = {}
    for g, pairs in sorted(by_group.items()):
        gr, gp = [x[0] for x in pairs], [x[1] for x in pairs]
        d = _score_list(gr, gp, vocab_set, new_chars)
        d["empty_preds"] = sum(1 for x in gp if x.strip() == "")
        out["by_group"][g] = d
        if g != "clean":
            rd = [(r, p) for r, p in pairs if not r["meta"]["is_unreadable_extreme"]]
            if rd:
                dr = _score_list([x[0] for x in rd], [x[1] for x in rd], vocab_set, new_chars)
                dr["empty_preds"] = sum(1 for x in rd if x[1].strip() == "")
                out["by_group"][f"{g}_readable"] = dr
    out["by_category_readable"] = {}
    for cat, pairs in sorted(by_cat.items()):
        rd = [(r, p) for r, p in pairs if not r["meta"]["is_unreadable_extreme"]]
        if rd:
            d = _score_list([x[0] for x in rd], [x[1] for x in rd], vocab_set, new_chars)
            d["empty_preds"] = sum(1 for x in rd if x[1].strip() == "")
            out["by_category_readable"][cat] = d
    return out


def _eval_custom_cohorts(
    model: torch.nn.Module,
    i2c: dict[int, str],
    vocab_set: set[str],
    new_chars: set[str],
    cohorts: dict[str, list[dict[str, Any]]],
    names: list[str],
    img_cache: dict[str, Image.Image],
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, list[str]]]:
    res: dict[str, Any] = {}
    preds_map: dict[str, list[str]] = {}
    for cname in names:
        rows = cohorts[cname]
        preds = [
            _predict_fp32_canonical_greedy(
                model, i2c, img_cache[r["img_path"]], device,
                orientation=int(r.get("ori", 0)),
                already_h64_strip=bool(r.get("already_h64", True)),
            )
            for r in rows
        ]
        preds_map[cname] = preds
        if cname == "blank_probe_200":
            fp = sum(1 for p in preds if p.strip() != "")
            res[cname] = {"n": len(rows), "false_positives": fp, "false_positive_rate_pct": round(100.0 * fp / max(1, len(rows)), 2)}
        elif cname == "confirmation_probe_600":
            res[cname] = _score_probe_breakdowns(rows, preds, vocab_set, new_chars, tag="independent_confirmation_600")
        elif cname == "eight_stressors_2800_dev":
            res[cname] = _score_probe_breakdowns(rows, preds, vocab_set, new_chars, tag="DEV_BENCHMARK_NOT_BLIND")
    return res, preds_map


def _write_review_html(
    cohorts: dict[str, list[dict[str, Any]]],
    init_preds: dict[str, list[str]],
    best_preds: dict[str, list[str]],
    best_name: str,
    out_html: pathlib.Path,
) -> None:
    out_html.parent.mkdir(parents=True, exist_ok=True)
    items = []
    for cname, label in [
        ("confirmation_probe_600", "Conf600"),
        ("magazine_val", "MagVAL"),
        ("eight_stressors_2800_dev", "Bench2800_DEV"),
    ]:
        rows = cohorts[cname]
        p0_list = init_preds[cname]
        p1_list = best_preds[cname]
        picked = []
        for r, p0, p1 in zip(rows, p0_list, p1_list):
            if cname == "eight_stressors_2800_dev" and r["meta"].get("group") == "clean":
                continue
            gt = r["gt"]
            st = "improved" if (p1 == gt and p0 != gt) else ("regressed" if (p0 == gt and p1 != gt) else ("changed" if p0 != p1 else "same"))
            if cname == "eight_stressors_2800_dev" and st == "same":
                continue
            rel = os.path.relpath(r["display_path"], out_html.parent).replace("\\", "/")
            picked.append({
                "cohort": label,
                "cat": r["meta"].get("category", "mag_val"),
                "status": st,
                "gt": gt,
                "init_pred": p0,
                "best_pred": p1,
                "img": rel,
            })
        if cname == "eight_stressors_2800_dev":
            picked = picked[:160]
        items.extend(picked)

    data_json = json.dumps(items, ensure_ascii=False)
    page = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Stressor-Guided 10ep Review ({html_mod.escape(best_name)})</title>
<style>
body{{font-family:system-ui,sans-serif;background:#121318;color:#e8eaf0;margin:16px}}
.bar{{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:14px}}
select,input{{background:#1e2028;color:#e8eaf0;border:1px solid #353846;padding:6px 10px;border-radius:6px}}
table{{width:100%;border-collapse:collapse;font-size:13px}}
th,td{{border:1px solid #2a2d38;padding:6px 8px;text-align:left;vertical-align:middle}}
th{{background:#1b1d25;position:sticky;top:0}}
img{{max-height:56px;max-width:360px;background:#fff;border-radius:3px}}
.improved{{color:#6ee7b7}} .regressed{{color:#fca5a5}} .changed{{color:#fcd34d}}
</style></head><body>
<h2>l2_stressor_guided_real10_replay50_heavy40_full10 — heavy10 E10 RAW vs {html_mod.escape(best_name)}</h2>
<div class="bar">
<select id="fc"><option value="">All cohorts</option><option>Conf600</option><option>MagVAL</option><option>Bench2800_DEV</option></select>
<select id="fs"><option value="">All status</option><option>improved</option><option>regressed</option><option>changed</option><option>same</option></select>
<input id="fq" placeholder="Filter category/GT/pred...">
<span id="cnt"></span>
</div>
<table><thead><tr><th>Cohort / Cat</th><th>Image</th><th>GT</th><th>heavy10 E10 (init)</th><th>{html_mod.escape(best_name)}</th><th>Status</th></tr></thead>
<tbody id="tb"></tbody></table>
<script>
const DATA={data_json};
const fc=document.getElementById('fc'),fs=document.getElementById('fs'),fq=document.getElementById('fq'),tb=document.getElementById('tb'),cnt=document.getElementById('cnt');
function render(){{
  const c=fc.value,s=fs.value,q=fq.value.trim();
  const rows=DATA.filter(x=>(!c||x.cohort===c)&&(!s||x.status===s)&&(!q||x.cat.includes(q)||x.gt.includes(q)||x.init_pred.includes(q)||x.best_pred.includes(q)));
  cnt.textContent=rows.length+' / '+DATA.length+' shown';
  tb.innerHTML=rows.slice(0,400).map(x=>`<tr><td>${{x.cohort}}<br><small>${{x.cat}}</small></td><td><img src="${{x.img}}" loading="lazy"></td><td>${{x.gt}}</td><td>${{x.init_pred}}</td><td>${{x.best_pred}}</td><td class="${{x.status}}">${{x.status}}</td></tr>`).join('');
}}
fc.onchange=fs.onchange=fq.oninput=render; render();
</script></body></html>"""
    out_html.write_text(page, encoding="utf-8")


def main() -> None:
    t0 = time.time()
    job_id = f"stressor10_eval_{int(t0)}"
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    notifier = AgyHerdrNotifier(ROOT, EVAL_DIR / "eval_outbox.json", preferred_session="default")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        # Load all cohorts
        standing = _load_standing_cohorts()
        mag = _load_corrected_magazine_cohorts()
        cohorts: dict[str, list[dict[str, Any]]] = {
            "magazine_val": mag["magazine_val"],
            "magazine_test": mag["magazine_test"],
            "magazine_train200": mag["magazine_train200"],
            "retty300_val": standing["retty300_val"],
            "retty300_test": standing["retty300_test"],
            "heldout_font_resize": standing["heldout_font_resize"],
            "genai_101_130": standing["genai_101_130"],
            "verified_blanks": standing["verified_blanks"],
            "challenge_probe": _load_challenge_probe(),
            "confirmation_probe_600": _load_manifest_rows(EXP_DIR / "confirmation_probe_600/manifest.jsonl", EXP_DIR / "confirmation_probe_600"),
            "blank_probe_200": _load_manifest_rows(EXP_DIR / "blank_probe_200/manifest.jsonl", EXP_DIR / "blank_probe_200", is_blank=True),
            "eight_stressors_2800_dev": _load_manifest_rows(BENCH_DEV_DIR / "manifest.jsonl", BENCH_DEV_DIR),
        }

        # Preload images in memory for fast RTX 3070 inference
        img_cache: dict[str, Image.Image] = {}
        for rows in cohorts.values():
            for r in rows:
                p = r["img_path"]
                if p not in img_cache:
                    with Image.open(p) as im:
                        img_cache[p] = im.convert("RGB")

        new_chars = set(json.loads(NEW_CHAR_LEDGER.read_text(encoding="utf-8")).get("new_chars", []))

        # Define all 22 arms
        arm_specs: list[tuple[str, pathlib.Path, str, pathlib.Path]] = [
            ("source_step1000_raw", SOURCE_CKPT, "raw", SOURCE_VOCAB),
            ("heavy10_ep10_raw", INIT_CKPT, "raw", EXPANDED_VOCAB),
        ]
        for ep in range(1, 11):
            p = EXP_DIR / f"downloads/main_stressor_full10/epoch_{ep:02d}.pt"
            arm_specs.append((f"main_ep{ep:02d}_raw", p, "raw", EXPANDED_VOCAB))
            arm_specs.append((f"main_ep{ep:02d}_ema", p, "ema", EXPANDED_VOCAB))

        # Phase A: VAL trajectory across all 22 arms
        phase_a_std = ["magazine_val", "retty300_val", "verified_blanks"]
        phase_a_cust = ["confirmation_probe_600", "blank_probe_200"]
        phase_a: dict[str, Any] = {}
        bn_immutable_all = True

        for name, ck_p, key, v_p in arm_specs:
            model, c2i, i2c, ck_sha = _load_arm(ck_p, key, v_p, device)
            vset = set(c2i)
            bn_pre = snapshot_bn_buffers(model)
            r_std, _ = _run_arm_on_cohorts(model, i2c, vset, new_chars, cohorts, phase_a_std, img_cache, device)
            r_cust, _ = _eval_custom_cohorts(model, i2c, vset, new_chars, cohorts, phase_a_cust, img_cache, device)
            verify_bn_buffers_identical(model, bn_pre)
            phase_a[name] = {**r_std, **r_cust, "bn_immutable": True, "ckpt_sha256": ck_sha}
            del model
            torch.cuda.empty_cache()

        # Verify source & init parity
        src_mag_val = phase_a["source_step1000_raw"]["magazine_val"]["overall"]["cer_pct"]
        init_mag_val = phase_a["heavy10_ep10_raw"]["magazine_val"]["overall"]["cer_pct"]
        assert abs(src_mag_val - 89.185) < 0.01, f"Source parity failed: {src_mag_val}"
        assert abs(init_mag_val - 73.378) < 0.01, f"Init parity failed: {init_mag_val}"

        init_retty_val = phase_a["heavy10_ep10_raw"]["retty300_val"]["overall"]["cer_pct"]
        # VAL-only selection among main_ep01..10 RAW/EMA
        cand_names = [a[0] for a in arm_specs if a[0].startswith("main_ep")]
        def conf_deg_cer(aname: str) -> float:
            return float(phase_a[aname]["confirmation_probe_600"]["by_group"]["degraded_readable"]["cer_pct"])

        qualified = [
            n for n in cand_names
            if phase_a[n]["retty300_val"]["overall"]["cer_pct"] <= init_retty_val + 1.0
            and phase_a[n]["verified_blanks"]["false_positive_rate_pct"] <= 24.0
            and phase_a[n]["blank_probe_200"]["false_positive_rate_pct"] <= 15.0
        ]
        best_val_qualified = min(qualified, key=conf_deg_cer) if qualified else None
        best_val_diagnostic = min(cand_names, key=conf_deg_cer)

        # Phase B: Full all-cohort evaluation on key arms
        key_arms_set = ["source_step1000_raw", "heavy10_ep10_raw", "main_ep10_raw", "main_ep10_ema"]
        for cand in (best_val_qualified, best_val_diagnostic):
            if cand and cand not in key_arms_set:
                key_arms_set.append(cand)

        arm_lookup = {a[0]: a for a in arm_specs}
        phase_b_std = ["magazine_val", "magazine_test", "magazine_train200", "retty300_val", "retty300_test", "heldout_font_resize", "genai_101_130", "verified_blanks", "challenge_probe"]
        phase_b_cust = ["confirmation_probe_600", "blank_probe_200", "eight_stressors_2800_dev"]
        phase_b: dict[str, Any] = {}
        saved_preds: dict[str, dict[str, list[str]]] = {}

        for name in key_arms_set:
            _, ck_p, key, v_p = arm_lookup[name]
            model, c2i, i2c, ck_sha = _load_arm(ck_p, key, v_p, device)
            vset = set(c2i)
            bn_pre = snapshot_bn_buffers(model)
            r_std, p_std = _run_arm_on_cohorts(model, i2c, vset, new_chars, cohorts, phase_b_std, img_cache, device)
            r_cust, p_cust = _eval_custom_cohorts(model, i2c, vset, new_chars, cohorts, phase_b_cust, img_cache, device)
            verify_bn_buffers_identical(model, bn_pre)
            phase_b[name] = {**r_std, **r_cust, "bn_immutable": True, "ckpt_sha256": ck_sha}
            if name in ("heavy10_ep10_raw", best_val_qualified or best_val_diagnostic):
                saved_preds[name] = {**p_std, **p_cust}
            del model
            torch.cuda.empty_cache()

        target_review_arm = best_val_qualified or best_val_diagnostic
        _write_review_html(cohorts, saved_preds["heavy10_ep10_raw"], saved_preds[target_review_arm], target_review_arm, REVIEW_DIR / "index.html")

        elapsed = round(time.time() - t0, 2)
        report = {
            "experiment": EXP_NAME,
            "precision": "FP32_canonical_greedy_no_LM_no_CLAHE",
            "elapsed_seconds": elapsed,
            "parity_checks": {
                "source_mag_val_cer": src_mag_val,
                "heavy10_ep10_mag_val_cer": init_mag_val,
                "passed": True,
            },
            "bn_immutable_all_arms": bn_immutable_all,
            "val_selection": {
                "best_val_qualified": best_val_qualified,
                "best_val_diagnostic": best_val_diagnostic,
                "qualified_count": len(qualified),
                "gate": {"retty_val_max": round(init_retty_val + 1.0, 3), "blank25_fp_max": 24.0, "blank200_fp_max": 15.0},
            },
            "phase_a_val_trajectory": phase_a,
            "phase_b_full_evaluation": phase_b,
            "review_html": str(REVIEW_DIR / "index.html"),
        }
        rep_p = EVAL_DIR / "report.json"
        rep_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        b_arm = best_val_qualified or best_val_diagnostic
        init_c = phase_b["heavy10_ep10_raw"]["confirmation_probe_600"]["by_group"]["degraded_readable"]["cer_pct"]
        best_c = phase_b[b_arm]["confirmation_probe_600"]["by_group"]["degraded_readable"]["cer_pct"]
        init_mv = phase_b["heavy10_ep10_raw"]["magazine_val"]["overall"]["cer_pct"]
        best_mv = phase_b[b_arm]["magazine_val"]["overall"]["cer_pct"]
        init_mt = phase_b["heavy10_ep10_raw"]["magazine_test"]["overall"]["cer_pct"]
        best_mt = phase_b[b_arm]["magazine_test"]["overall"]["cer_pct"]
        msg = (
            f"STRESSOR10_EVAL_COMPLETE: job_id={job_id}; elapsed={elapsed}s; "
            f"best_qual={best_val_qualified} diag_best={best_val_diagnostic}; "
            f"Conf600_deg init={init_c}% best={best_c}%; "
            f"MagVAL init={init_mv}% best={best_mv}%; MagTEST init={init_mt}% best={best_mt}%; "
            f"report={rep_p}"
        )
        notifier.notify(job_id=job_id, stage=EXP_NAME, event="complete", message=msg)
        print("[eval] COMPLETED!", msg)
    except Exception as exc:
        tb = traceback.format_exc()
        notifier.notify(job_id=job_id, stage=EXP_NAME, event="failed", message=f"STRESSOR10_EVAL_FAILED: {exc}")
        print(tb, file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
