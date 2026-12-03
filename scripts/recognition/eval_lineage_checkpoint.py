"""Parameterized overlap512 evaluator for any MenuRecognizer architecture/lineage checkpoint.

Evaluates ONLY our own MenuRecognizer on:
  - Standing cohorts: HFR (overall, len1, len2), GenAI 101-130, Blank25, BorderBlank200
  - Combined 13,414 held-out real menu crops (Greedy + CharLM v3 R1, <=512 / >512 separated,
    Standard vs Heavily Handwritten, Rating 1-5 x HW, and per-crop OOV76 held-out recall & CER)
  - Optional 147-BN buffer bit-identity verification against a reference checkpoint
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.recognition.evaluation_cohorts import (
    BATCH6_MANIFESTS,
    LABELS_2259,
    LABELS_BATCH6,
    LEDGER_P,
    PRIOR_MANIFESTS,
    preload,
)
from src.recognition.evaluation_cohorts import (
    score_group,
)
from src.recognition import standing_evaluation
from src.recognition.bn_calibration import snapshot_bn_buffers, verify_bn_buffers_identical
from src.recognition.char_lm_beam import DecodeConfig, ImmutableCharNGramLM, decode_with_config
from src.recognition.checkpointing import resolve_checkpoint_state, sha256_file
from src.recognition.model import ARCH_SPECS, MenuRecognizer

from src.recognition.lineage_evaluation import (DEFAULT_VOCAB, DEFAULT_CHAR_LM_V3, load_arm_arch, decode_arm, score_digits, _levenshtein)

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--arch", required=True, choices=sorted(ARCH_SPECS.keys()))
    ap.add_argument("--vocab", default=str(DEFAULT_VOCAB))
    ap.add_argument("--char-lm", default=str(DEFAULT_CHAR_LM_V3))
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", nargs="+", default=["ema", "raw"])
    ap.add_argument("--bn-ref-ckpt", default=None)
    ap.add_argument("--bn-ref-arm", default="ema")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    ckpt_p = Path(args.ckpt).resolve()
    vocab_p = Path(args.vocab).resolve()
    out_p = Path(args.out).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"{args.arch}__{ckpt_p.stem}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    new_chars_set = set(json.loads(LEDGER_P.read_text(encoding="utf-8"))["added_chars"])
    lm_v3 = ImmutableCharNGramLM.load_gz(Path(args.char_lm))

    label_by_pid: dict[str, dict[str, Any]] = {}
    for lp in (LABELS_2259, LABELS_BATCH6):
        for rec in json.loads(lp.read_text(encoding="utf-8")).get("labels", {}).values():
            label_by_pid[rec["page_id"]] = rec

    all_loaded = preload(PRIOR_MANIFESTS, label_by_pid) + preload(BATCH6_MANIFESTS, label_by_pid)
    standing = standing_evaluation.load_cohorts()
    print(f"[EVAL {tag}] Preloaded {sum(len(e) for _, e in all_loaded)} held-out crops in {time.perf_counter()-t0:.1f}s", flush=True)

    if args.bn_ref_ckpt:
        m_ref, _, _ = load_arm_arch(Path(args.bn_ref_ckpt), args.bn_ref_arm, vocab_p, args.arch, device)
        bn_ref = snapshot_bn_buffers(m_ref)
        del m_ref
    else:
        bn_ref = None

    report: dict[str, Any] = {
        "tag": tag,
        "arch": args.arch,
        "arch_spec": ARCH_SPECS[args.arch],
        "checkpoint": str(ckpt_p),
        "checkpoint_sha256": sha256_file(ckpt_p),
        "vocab": str(vocab_p),
        "arms": {},
    }

    for arm in args.arms:
        model, c2i, i2c = load_arm_arch(ckpt_p, arm, vocab_p, args.arch, device)
        if bn_ref is not None and arm == "ema":
            bn_match = verify_bn_buffers_identical(model, bn_ref)
            report["bn_147_identical_to_ref"] = bn_match
            print(f"[CHECK] 147 BN buffers identical to ref: {bn_match}/147", flush=True)

        st = standing_evaluation.evaluate(model, i2c, device, standing)
        pg, pl, oov_det = decode_arm(model, all_loaded, c2i, i2c, lm_v3, device, new_chars_set)
        g_comb = score_group(all_loaded, pg, new_chars_set)
        lm_comb = score_group(all_loaded, pl, new_chars_set)
        g_dig = score_digits(all_loaded, pg)
        lm_dig = score_digits(all_loaded, pl)
        arm_key = f"{tag}_{arm}"
        report["arms"][arm_key] = {
            "standing": {
                "hfr_cer_pct": round(st["hfr"]["overall"]["cer_pct"], 3),
                "hfr_exact_pct": round(st["hfr"]["overall"]["exact_pct"], 2),
                "hfr_len1_cer": round(st["hfr"]["len_1"]["cer_pct"], 2),
                "hfr_len2_cer": round(st["hfr"]["len_2"]["cer_pct"], 2),
                "genai_cer_pct": round(st["genai_101_130"]["overall"]["cer_pct"], 3),
                "genai_exact_pct": round(st["genai_101_130"]["overall"]["exact_pct"], 2),
                "blk25_fpr_pct": round(st["blk25"]["fpr_pct"], 1),
                "bdr_blk200_fpr_pct": round(st["bdr_blk200"]["fpr_pct"], 1),
            },
            "greedy_combined_13414": g_comb,
            "charlm_v3_combined_13414": lm_comb,
            "digits_greedy": g_dig,
            "digits_charlm_v3": lm_dig,
            "oov76_hits_greedy": sum(1 for x in oov_det if x["hit_greedy"]),
            "oov76_hits_charlm_v3": sum(1 for x in oov_det if x["hit_charlm_v3"]),
            "oov76_total": len(oov_det),
            "oov76_details": oov_det,
        }
        print(
            f"[{arm_key}] HFR={st['hfr']['overall']['cer_pct']:.3f}% (l1={st['hfr']['len_1']['cer_pct']:.2f}%) | "
            f"GenAI={st['genai_101_130']['overall']['cer_pct']:.3f}% ({st['genai_101_130']['overall']['exact_pct']:.2f}%ex) | "
            f"Blk25={st['blk25']['fpr_pct']:.1f}% Bdr={st['bdr_blk200']['fpr_pct']:.1f}% | "
            f"Comb13414 Greedy={g_comb['overall']['cer_pct']:.2f}% (<=512 {g_comb['by_width']['le_512']['cer_pct']:.2f}%, >512 {g_comb['by_width']['gt_512']['cer_pct']:.2f}%) | "
            f"CharLMv3={lm_comb['overall']['cer_pct']:.2f}% (R5Std={lm_comb['rating_x_hw']['rating_5__standard']['cer_pct']:.2f}%) | "
            f"Digits(G): pure={g_dig['pure_digit_price']['cer_pct']:.2f}%({g_dig['pure_digit_price']['exact_pct']:.1f}%ex), digCER={g_dig['any_digit_crops']['digit_only_cer_pct']:.2f}%({g_dig['any_digit_crops']['digit_exact_pct']:.1f}%ex) | "
            f"OOV76={report['arms'][arm_key]['oov76_hits_greedy']}/{len(oov_det)}G ({g_comb['oov76_heldout']['cer_pct']:.2f}%), "
            f"{report['arms'][arm_key]['oov76_hits_charlm_v3']}/{len(oov_det)}LM ({lm_comb['oov76_heldout']['cer_pct']:.2f}%)",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    report["elapsed_s"] = round(time.perf_counter() - t0, 2)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[SAVED] {out_p} ({report['elapsed_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
