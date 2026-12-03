"""Reusable local RTX 3070 FP32 canonical greedy evaluator for Stage A4+B2 mix experiments.

Supports both `imagenet` and `per_crop_std` input normalization modes using the exact shared
`_predict_fp32_canonical_greedy` helper. Evaluates:
  - Source Step1000 RAW (always native `imagenet` for parity check)
  - Stage A ep04 RAW, Stage B ep01 RAW/EMA, Stage B ep02 RAW/EMA
on MagVAL(71), MagTEST(139 RO), RettyVAL(174), RettyTEST(206 RO), HFR(3600), GenAI101-130(404),
Blank25(25), Blank200(200), BorderBlank200(200: 100 textured + 100 2-3px border-ink),
ChallengeProbe1500, and ConfirmationProbe600.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from typing import Any

import torch
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.notifications.agy_herdr_notifier import AgyHerdrNotifier
from src.recognition.bn_calibration import snapshot_bn_buffers, verify_bn_buffers_identical
from src.recognition.eval_bn_swap_diagnostic import _load_cohorts as _load_standing_cohorts
from src.recognition.eval_corrected_magazine_experiment import (
    SOURCE_CKPT,
    SOURCE_VOCAB,
    _load_corrected_magazine_cohorts,
    _score_list,
)
from src.recognition.eval_heavy10_experiment import _load_challenge_probe
from src.recognition.eval_magazine_experiment import _load_arm, _predict_fp32_canonical_greedy
from src.recognition.eval_stressor_guided_full10 import _load_manifest_rows, _score_probe_breakdowns

BASE_MIX_EXP = ROOT / "outputs/recognition/training_runs/l2_mix_blank10_menu25_mag1x_heavy20_a4b2_20261125"
STRESSOR_EXP = ROOT / "outputs/recognition/training_runs/l2_stressor_guided_real10_replay50_heavy40_full10"
FLOOR_SUITE = ROOT / "outputs/recognition/training_runs/l2_floor_compare_followup_20261126"


def _eval_arm(
    model: torch.nn.Module,
    i2c: dict[int, str],
    vset: set[str],
    new_chars: set[str],
    cohorts: dict[str, list[dict[str, Any]]],
    img_cache: dict[str, Image.Image],
    device: torch.device,
    *,
    input_norm_mode: str,
    input_norm_std_floor: float = 1e-3,
    input_norm_valid_only: bool = False,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "input_norm_mode": input_norm_mode,
        "input_norm_std_floor": float(input_norm_std_floor),
        "input_norm_valid_only": bool(input_norm_valid_only),
    }
    for cname, rows in cohorts.items():
        preds = []
        for r in rows:
            im = img_cache[r["img_path"]]
            ori = int(r.get("ori", 0))
            if bool(r.get("rotate_vert_ccw", False)) and ori == 1 and im.height > im.width:
                im = im.transpose(Image.Transpose.ROTATE_90)
            preds.append(
                _predict_fp32_canonical_greedy(
                    model, i2c, im, device,
                    orientation=ori,
                    already_h64_strip=bool(r.get("already_h64", False)),
                    input_norm_mode=input_norm_mode,
                    input_norm_std_floor=input_norm_std_floor,
                    input_norm_valid_only=input_norm_valid_only,
                )
            )
        if cname in ("verified_blanks", "blank_probe_200", "border_blank_probe_200", "real_blank_dev", "real_blank_test"):
            fp = sum(1 for p in preds if p.strip() != "")
            d: dict[str, Any] = {"n": len(rows), "false_positives": fp, "false_positive_rate_pct": round(100.0 * fp / max(1, len(rows)), 2)}
            if cname == "border_blank_probe_200":
                fp_tex = sum(1 for r, p in zip(rows, preds) if r["id"].startswith("p_tex_") and p.strip() != "")
                fp_bdr = sum(1 for r, p in zip(rows, preds) if r["id"].startswith("p_bdr_") and p.strip() != "")
                d["textured_100_fp_pct"] = round(float(fp_tex), 2)
                d["border_ink_100_fp_pct"] = round(float(fp_bdr), 2)
            out[cname] = d
        elif cname == "confirmation_probe_600":
            out[cname] = _score_probe_breakdowns(rows, preds, vset, new_chars, tag="independent_confirmation_600")
        else:
            out[cname] = _score_list(rows, preds, vset, new_chars)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-dir", type=pathlib.Path, required=True)
    ap.add_argument("--input-norm-mode", default="imagenet", choices=["imagenet", "per_crop_std"])
    ap.add_argument("--input-norm-std-floor", type=float, default=1e-3)
    ap.add_argument("--input-norm-valid-only", action="store_true")
    ap.add_argument("--include-fresh-test", action="store_true")
    ap.add_argument("--notify-tag", default="MIX_A4B2_EVAL_COMPLETE")
    ap.add_argument("--stage-subdir", default=None, help="Optional single-stage subdir (e.g. main_5ep) instead of stage_a/stage_b")
    ap.add_argument("--epochs", type=int, default=5)
    args = ap.parse_args()

    t0 = time.time()
    exp_dir = args.exp_dir.resolve()
    eval_dir = exp_dir / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    notifier = AgyHerdrNotifier(ROOT, eval_dir / "eval_outbox.json", preferred_session="default")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    standing = _load_standing_cohorts()
    mag = _load_corrected_magazine_cohorts()
    cohorts: dict[str, list[dict[str, Any]]] = {
        "magazine_val": mag["magazine_val"],
        "magazine_test": mag["magazine_test"],
        "retty300_val": standing["retty300_val"],
        "retty300_test": standing["retty300_test"],
        "heldout_font_resize": standing["heldout_font_resize"],
        "genai_101_130": standing["genai_101_130"],
        "verified_blanks": standing["verified_blanks"],
        "blank_probe_200": _load_manifest_rows(STRESSOR_EXP / "blank_probe_200/manifest.jsonl", STRESSOR_EXP / "blank_probe_200", is_blank=True),
        "border_blank_probe_200": _load_manifest_rows(BASE_MIX_EXP / "border_blank_probe_200/manifest.jsonl", BASE_MIX_EXP / "border_blank_probe_200", is_blank=True),
        "real_blank_dev": _load_manifest_rows(FLOOR_SUITE / "real_blank_pools/real_blank_dev_120/manifest.jsonl", FLOOR_SUITE / "real_blank_pools/real_blank_dev_120", is_blank=True),
        "challenge_probe": _load_challenge_probe(),
        "confirmation_probe_600": _load_manifest_rows(STRESSOR_EXP / "confirmation_probe_600/manifest.jsonl", STRESSOR_EXP / "confirmation_probe_600"),
    }
    if args.include_fresh_test:
        cohorts["real_blank_test"] = _load_manifest_rows(
            FLOOR_SUITE / "real_blank_pools/real_blank_test_100/manifest.jsonl",
            FLOOR_SUITE / "real_blank_pools/real_blank_test_100",
            is_blank=True,
        )
    img_cache: dict[str, Image.Image] = {}
    for rows in cohorts.values():
        for r in rows:
            p = r["img_path"]
            if p not in img_cache:
                with Image.open(p) as im:
                    img_cache[p] = im.convert("RGB")

    exp_vocab = exp_dir / "payload/target_vocab_expanded.json"
    ledger_p = exp_dir / "payload/new_char_ledger.json"
    new_chars = set(json.loads(ledger_p.read_text(encoding="utf-8")).get("added_chars", [])) if ledger_p.is_file() else set()

    if args.stage_subdir:
        arms = [("source_step1000_raw", SOURCE_CKPT, "raw", SOURCE_VOCAB, "imagenet")]
        for ep in (1, 3, args.epochs):
            ck = exp_dir / "downloads" / args.stage_subdir / f"epoch_{ep:02d}.pt"
            if ck.is_file():
                arms.append((f"{args.stage_subdir}_ep{ep:02d}_raw", ck, "raw", exp_vocab, args.input_norm_mode))
                if ep == args.epochs:
                    arms.append((f"{args.stage_subdir}_ep{ep:02d}_ema", ck, "ema", exp_vocab, args.input_norm_mode))
    else:
        arms = [
            ("source_step1000_raw", SOURCE_CKPT, "raw", SOURCE_VOCAB, "imagenet"),
            ("stage_a_ep04_raw", exp_dir / "downloads/stage_a/epoch_04.pt", "raw", exp_vocab, args.input_norm_mode),
            ("stage_b_ep01_raw", exp_dir / "downloads/stage_b/epoch_01.pt", "raw", exp_vocab, args.input_norm_mode),
            ("stage_b_ep01_ema", exp_dir / "downloads/stage_b/epoch_01.pt", "ema", exp_vocab, args.input_norm_mode),
            ("stage_b_ep02_raw", exp_dir / "downloads/stage_b/epoch_02.pt", "raw", exp_vocab, args.input_norm_mode),
            ("stage_b_ep02_ema", exp_dir / "downloads/stage_b/epoch_02.pt", "ema", exp_vocab, args.input_norm_mode),
        ]

    results: dict[str, Any] = {}
    for name, ck_p, key, v_p, norm_mode in arms:
        model, c2i, i2c, sha = _load_arm(ck_p, key, v_p, device)
        bn_pre = snapshot_bn_buffers(model)
        fl = args.input_norm_std_floor if norm_mode == "per_crop_std" else 1e-3
        vo = bool(args.input_norm_valid_only) if norm_mode == "per_crop_std" else False
        res = _eval_arm(
            model, i2c, set(c2i), new_chars, cohorts, img_cache, device,
            input_norm_mode=norm_mode,
            input_norm_std_floor=fl,
            input_norm_valid_only=vo,
        )
        verify_bn_buffers_identical(model, bn_pre)
        res["ckpt_sha256"] = sha
        results[name] = res
        del model
        torch.cuda.empty_cache()

    elapsed = round(time.time() - t0, 2)
    report = {
        "experiment": exp_dir.name,
        "input_norm_mode": args.input_norm_mode,
        "input_norm_std_floor": float(args.input_norm_std_floor),
        "input_norm_valid_only": bool(args.input_norm_valid_only),
        "elapsed_seconds": elapsed,
        "arms": results,
    }
    rep_p = eval_dir / "report.json"
    rep_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    last_key = f"{args.stage_subdir}_ep{args.epochs:02d}_raw" if args.stage_subdir else "stage_b_ep02_raw"
    b2 = results[last_key]
    msg = (
        f"{args.notify_tag}: exp={exp_dir.name}; elapsed={elapsed}s; "
        f"MagVAL={b2['magazine_val']['cer_pct']}% MagTEST={b2['magazine_test']['cer_pct']}% "
        f"RettyVAL={b2['retty300_val']['cer_pct']}% RettyTEST={b2['retty300_test']['cer_pct']}% "
        f"HFR={b2['heldout_font_resize']['cer_pct']}% Blk25={b2['verified_blanks']['false_positive_rate_pct']}% "
        f"BdrBlk200={b2['border_blank_probe_200']['false_positive_rate_pct']}% "
        f"Conf600_deg={b2['confirmation_probe_600']['by_group']['degraded_readable']['cer_pct']}%; report={rep_p}"
    )
    notifier.notify(job_id=f"eval_{int(t0)}", stage=exp_dir.name, event="complete", message=msg)
    print("[eval_mix_a4b2] DONE!", msg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
