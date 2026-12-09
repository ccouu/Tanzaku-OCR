#!/usr/bin/env python3
"""Comprehensive evaluation of promoted champion L4_v19 (epoch_01.pt EMA)
with the GP-BO winning decoder (CharLM v5 + Adaptive Beam + Lexicon v6 CTC-Forward) across:
  1. Rank 3-5 real menu crops (Clean Held-Out v3 + Batch 8 eval_test masked), HW vs non-HW
  2. GenAI 101-130 (404 crops)
  3. Heavy-augmented synthetic data (HFR 3,600: overall, len_1, len_2, and per-view strata)
  4. Digits (Real-menu Pure Digit/Price + Any-Digit, plus Synthetic HFR Digits)
  5. Blanks (Blk25, BdrBlk200, and Batch 8 test_blanks)
"""
from __future__ import annotations

from collections import defaultdict
import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.recognition.eval_l4_v16_vs_l4_v15 import B8_BLANKS, B8_TEST, load_model
from scripts.recognition.optimize_decoder_gp_bo import (
    CHARLM_V5,
    LEXICON_V6,
    V19_CKPT,
    V19_VOCAB,
    build_lexicon_index,
    canon,
    edit_distance,
    load_b8_items,
    load_clean_v3_items,
    precompute_lexicon_ctc_deltas,
)
from src.recognition import standing_evaluation
from src.recognition.canonical_ctc import fold_parenthesis_logits
from src.recognition.char_lm_beam import DecodeConfig, ImmutableCharNGramLM, decode_with_config
from src.recognition.lineage_evaluation import PRICE_ALLOWED
from src.recognition.model import ARCH_SPECS, MenuRecognizer, load_recognizer_state
from src.recognition.checkpointing import resolve_checkpoint_state
from src.recognition.long_line_inference import bucket_image, stitch_window_logps, window_ranges
from src.recognition.preprocessing import normalize_crop_tensor

OUT_JSON = ROOT / "outputs/recognition/evaluation/l4_v19_winning_decoder_full_eval_20261207.json"

WINNING_CFG = DecodeConfig(
    mode="beam4g_dn",
    alpha_lm=0.33,
    beam_width=5,
    topk_t=6,
    digit_neutral=True,
    routing="r1_short_greedy",
    short_greedy_max_chars=1,
    adaptive_confidence=True,
    tier0_min_prob=0.75,
    tier0_min_margin=1.68,
    tier2_min_prob=0.36,
    tier2_min_margin=1.43,
    tier2_beam_width=8,
    tier2_topk_t=10,
    blank_skip_logp=-0.005,
    blank_rescue_margin=1.0,
    confident_frame_margin=4.73,
)
LEX_MIN_DELTA = -2.5
LEX_MIN_LEN = 3


def score_pairs(pairs: list[tuple[str, str]]) -> dict[str, Any]:
    ed, ref_c, ex = 0, 0, 0
    for pr, gt in pairs:
        ed += edit_distance(pr, gt)
        ref_c += len(gt)
        if pr == gt:
            ex += 1
    return {
        "crops": len(pairs),
        "cer_pct": round(100.0 * ed / max(1, ref_c), 2),
        "exact_pct": round(100.0 * ex / max(1, len(pairs)), 2),
    }


def score_digit_pairs(pairs: list[tuple[str, str]]) -> dict[str, Any]:
    pure_p, any_dig_p, any_full_p = [], [], []
    for pr, gt in pairs:
        gt_d = "".join(c for c in gt if "0" <= c <= "9")
        if not gt_d:
            continue
        pr_d = "".join(c for c in pr if "0" <= c <= "9")
        any_dig_p.append((pr_d, gt_d))
        any_full_p.append((pr, gt))
        if all(c in PRICE_ALLOWED for c in gt):
            pure_p.append((pr, gt))
    return {
        "pure_digit_price": score_pairs(pure_p),
        "any_digit_only": score_pairs(any_dig_p),
        "any_digit_full_line": score_pairs(any_full_p),
    }


@torch.inference_mode()
def infer_logps_for_records(
    model: torch.nn.Module,
    c2i: dict[str, int],
    records: list[dict[str, Any]],
    device: torch.device,
    batch_size: int = 64,
) -> list[np.ndarray]:
    """Compute FP32 canonical log-probs (stored as float16) for arbitrary records."""
    out: list[np.ndarray | None] = [None] * len(records)
    by_bucket: dict[int, list[tuple[int, torch.Tensor, int, int]]] = defaultdict(list)
    long_items: list[tuple[int, Image.Image, int]] = []

    for idx, r in enumerate(records):
        ori = int(r.get("orientation_flag", r.get("ori", 0)))
        with Image.open(r["img_path"]) as im:
            rgb = im.convert("RGB")
            if bool(r.get("rotate_vert_ccw", False)) and ori == 1 and rgb.height > rgb.width:
                rgb = rgb.transpose(Image.Transpose.ROTATE_90)
            if rgb.height != 64:
                nw = max(4, int(round(rgb.width * 64.0 / max(1, rgb.height))))
                rgb = rgb.resize((nw, 64), Image.Resampling.BICUBIC)
            if rgb.width > 512:
                long_items.append((idx, rgb.copy(), ori))
            else:
                fitted, meta = bucket_image(rgb, max_width=512)
                arr = np.asarray(fitted, dtype=np.float32) / 255.0
                x = normalize_crop_tensor(
                    torch.from_numpy(arr).permute(2, 0, 1),
                    "per_crop_std",
                    std_floor=0.05,
                    valid_width=rgb.width,
                )
                by_bucket[int(meta["canvas"])].append((idx, x, ori, int(meta["input_length"])))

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
                out[orig_idx] = lps[:valid_t, b_i, :].numpy().astype(np.float16)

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
        stitched = stitch_window_logps(win_lps, ranges)
        out[orig_idx] = stitched.numpy().astype(np.float16)

    return [x for x in out if x is not None]


def decode_three_modes(
    logps: list[np.ndarray],
    c2i: dict[str, int],
    i2c: dict[int, str],
    lm: ImmutableCharNGramLM,
    terms_set: set[str],
    by_len_char: dict[tuple[int, str], list[str]],
    *,
    apply_lex: bool = True,
) -> tuple[list[str], list[str], list[str]]:
    greedy_p, lm_p = [], []
    for lp in logps:
        dec = decode_with_config(torch.from_numpy(lp.astype(np.float32)), i2c, WINNING_CFG, lm=lm)
        greedy_p.append(canon(dec["greedy"]))
        lm_p.append(canon(dec["text"]))
    if not apply_lex:
        return greedy_p, lm_p, list(lm_p)
    cands = precompute_lexicon_ctc_deltas(logps, lm_p, c2i, terms_set, by_len_char)
    lex_p = []
    for pr, cand in zip(lm_p, cands):
        if cand is not None and len(pr) >= LEX_MIN_LEN and cand[1] >= LEX_MIN_DELTA:
            lex_p.append(cand[0])
        else:
            lex_p.append(pr)
    return greedy_p, lm_p, lex_p


def score_ranked_cohort(items: list[dict[str, Any]], preds: list[str]) -> dict[str, Any]:
    all_p = [(pr, it["gt"]) for pr, it in zip(preds, items)]
    r35_items = [(pr, it) for pr, it in zip(preds, items) if str(it.get("rating", "")) in ("3", "4", "5")]
    by_hw = defaultdict(list)
    by_r_hw = defaultdict(list)
    for pr, it in r35_items:
        hw_k = "hw" if it["hw"] else "non_hw"
        by_hw[hw_k].append((pr, it["gt"]))
        by_r_hw[f"R{it['rating']}_{hw_k}"].append((pr, it["gt"]))
    return {
        "all_crops": score_pairs(all_p),
        "rank3_5_overall": score_pairs([(pr, it["gt"]) for pr, it in r35_items]),
        "rank3_5_non_hw": score_pairs(by_hw["non_hw"]),
        "rank3_5_hw": score_pairs(by_hw["hw"]),
        "by_rating_x_hw": {k: score_pairs(v) for k, v in sorted(by_r_hw.items())},
        "digits": score_digit_pairs(all_p),
    }


def score_blank_preds(preds: list[str]) -> dict[str, Any]:
    n = len(preds)
    fp = sum(1 for p in preds if p != "")
    return {
        "crops": n,
        "false_positives": fp,
        "fpr_pct": round(100.0 * fp / max(1, n), 2),
        "retention_pct": round(100.0 * (n - fp) / max(1, n), 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=V19_CKPT)
    ap.add_argument("--arch", type=str, default="l4_h4_conformer2")
    ap.add_argument("--label", type=str, default="L4_v19")
    ap.add_argument("--char-lm", type=Path, default=CHARLM_V5)
    ap.add_argument("--out-json", type=Path, default=OUT_JSON)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vchars = list(json.loads(V19_VOCAB.read_text(encoding="utf-8"))["characters"])
    c2i = {ch: i + 1 for i, ch in enumerate(vchars)}
    i2c = {i + 1: ch for i, ch in enumerate(vchars)}
    spec = {"temporal": True, **ARCH_SPECS[args.arch]}
    model = MenuRecognizer(classes=len(vchars) + 1, pretrained=False, use_bilstm=True, **spec).to(device).eval()
    state, _, _, _ = resolve_checkpoint_state(args.ckpt, arm_key="ema")
    load_recognizer_state(model, state)
    lm = ImmutableCharNGramLM.load_gz(args.char_lm)
    terms_set, _, by_len_char = build_lexicon_index(LEXICON_V6, c2i)
    print(f"[INIT] {args.label} ({args.arch}, {len(vchars)} chars) + {args.char_lm.name} + Lexicon v6 on {device}", flush=True)

    # 1. Load all datasets
    clean_v3 = load_clean_v3_items()
    b8_test = load_b8_items(B8_TEST)
    standing = standing_evaluation.load_cohorts()
    genai_rows = [dict(r, gt=canon(r["gt"])) for r in standing["genai_101_130"] if Path(r["img_path"]).is_file()]

    # Heavy-augmented synthetic 8-stressor benchmark (2,800 crops: 1,200 clean + 1,600 heavy stressors)
    syn8_dir = ROOT / "outputs/recognition/evaluation/synthetic_eight_stressors_20261125"
    syn8_rows = []
    for ln in (syn8_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        p = syn8_dir / str(r.get("image_rel") or "")
        gt = canon(str(r.get("gt") or ""))
        if p.is_file() and gt:
            syn8_rows.append({
                "img_path": str(p),
                "orientation_flag": int(r.get("ori", 0)),
                "gt": gt,
                "category": str(r.get("category") or "unknown"),
                "group": str(r.get("group") or "unknown"),
                "length_bin": str(r.get("length_bin") or ""),
            })

    # Held-out real blanks (Batch 8 val+test = 69) + Real gap-texture blanks (200)
    b8_test_blanks, b8_val_blanks = [], []
    for ln in B8_BLANKS.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if not Path(r["image_abs"]).is_file():
            continue
        rec = {"img_path": str(r["image_abs"]), "orientation_flag": int(r.get("orientation_flag", 0)), "gt": ""}
        if str(r.get("split")) == "test":
            b8_test_blanks.append(rec)
        elif str(r.get("split")) == "val":
            b8_val_blanks.append(rec)

    gap_dir = ROOT / "data/processed/recognition/retty_gap_texture_blanks_train_20261126"
    gap_blanks = []
    if (gap_dir / "manifest.jsonl").is_file():
        for ln in (gap_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            p = Path(r["image_abs"]) if r.get("image_abs") else (gap_dir / str(r.get("image_rel") or ""))
            if p.is_file():
                gap_blanks.append({"img_path": str(p), "orientation_flag": int(r.get("orientation_flag", 0)), "gt": ""})
            if len(gap_blanks) >= 200:
                break

    print(
        f"[COHORTS] CleanV3={len(clean_v3)} | B8_Test={len(b8_test)} | GenAI={len(genai_rows)} | "
        f"Syn8_HeavyAug={len(syn8_rows)} | B8_TestBlanks={len(b8_test_blanks)} | B8_ValBlanks={len(b8_val_blanks)} | GapBlanks={len(gap_blanks)}",
        flush=True,
    )

    report: dict[str, Any] = {
        "checkpoint": str(V19_CKPT.relative_to(ROOT)),
        "vocab_size": len(vchars),
        "charlm": str(CHARLM_V5.relative_to(ROOT)),
        "lexicon": str(LEXICON_V6.relative_to(ROOT)),
        "decoder_config": {
            "alpha_lm": WINNING_CFG.alpha_lm,
            "short_greedy_max_chars": WINNING_CFG.short_greedy_max_chars,
            "adaptive_confidence": WINNING_CFG.adaptive_confidence,
            "tier0_min_prob": WINNING_CFG.tier0_min_prob,
            "tier0_min_margin": WINNING_CFG.tier0_min_margin,
            "tier2_min_prob": WINNING_CFG.tier2_min_prob,
            "tier2_min_margin": WINNING_CFG.tier2_min_margin,
            "blank_rescue_margin": WINNING_CFG.blank_rescue_margin,
            "confident_frame_margin": WINNING_CFG.confident_frame_margin,
            "lexicon_ed": 1,
            "lexicon_min_len": LEX_MIN_LEN,
            "lexicon_min_ctc_delta": LEX_MIN_DELTA,
        },
    }

    # Evaluate Rank 3-5 Real Menu cohorts
    for name, items in [("clean_heldout_v3", clean_v3), ("batch8_eval_test_masked", b8_test)]:
        lps = infer_logps_for_records(model, c2i, items, device)
        g_p, lm_p, lex_p = decode_three_modes(lps, c2i, i2c, lm, terms_set, by_len_char, apply_lex=True)
        report[name] = {
            "greedy": score_ranked_cohort(items, g_p),
            "winning_charlm_v5": score_ranked_cohort(items, lm_p),
            "winning_charlm_v5_plus_lexicon_v6": score_ranked_cohort(items, lex_p),
        }
        print(f"[DONE] {name}: R3-5 CER Greedy={report[name]['greedy']['rank3_5_overall']['cer_pct']}% | "
              f"LM={report[name]['winning_charlm_v5']['rank3_5_overall']['cer_pct']}% | "
              f"LM+Lex={report[name]['winning_charlm_v5_plus_lexicon_v6']['rank3_5_overall']['cer_pct']}%", flush=True)

    # Evaluate GenAI 101-130
    lps_ga = infer_logps_for_records(model, c2i, genai_rows, device)
    ga_g, ga_lm, ga_lex = decode_three_modes(lps_ga, c2i, i2c, lm, terms_set, by_len_char, apply_lex=True)
    report["genai_101_130"] = {}
    for mname, preds in [("greedy", ga_g), ("winning_charlm_v5", ga_lm), ("winning_charlm_v5_plus_lexicon_v6", ga_lex)]:
        pairs = [(p, r["gt"]) for p, r in zip(preds, genai_rows)]
        report["genai_101_130"][mname] = {
            "overall": score_pairs(pairs),
            "horiz": score_pairs([(p, r["gt"]) for p, r in zip(preds, genai_rows) if int(r.get("ori", 0)) == 0]),
            "vert": score_pairs([(p, r["gt"]) for p, r in zip(preds, genai_rows) if int(r.get("ori", 0)) == 1]),
            "digits": score_digit_pairs(pairs),
        }
    print(f"[DONE] GenAI 101-130: Greedy={report['genai_101_130']['greedy']['overall']} | "
          f"LM={report['genai_101_130']['winning_charlm_v5']['overall']} | "
          f"LM+Lex={report['genai_101_130']['winning_charlm_v5_plus_lexicon_v6']['overall']}", flush=True)

    # Evaluate Heavy Augmented Synthetic (Synthetic 8 Stressors, 2,800 crops)
    lps_s8 = infer_logps_for_records(model, c2i, syn8_rows, device)
    s8_g, s8_lm, s8_lex = decode_three_modes(lps_s8, c2i, i2c, lm, terms_set, by_len_char, apply_lex=True)
    report["heavy_aug_synthetic_8stressors"] = {}
    for mname, preds in [("greedy", s8_g), ("winning_charlm_v5", s8_lm), ("winning_charlm_v5_plus_lexicon_v6", s8_lex)]:
        pairs = [(p, r["gt"]) for p, r in zip(preds, syn8_rows)]
        clean_p = [(p, r["gt"]) for p, r in zip(preds, syn8_rows) if r["category"] == "clean"]
        heavy_p = [(p, r["gt"]) for p, r in zip(preds, syn8_rows) if r["category"] != "clean"]
        by_cat = defaultdict(list)
        for p, r in zip(preds, syn8_rows):
            by_cat[r["category"]].append((p, r["gt"]))
        report["heavy_aug_synthetic_8stressors"][mname] = {
            "overall_2800": score_pairs(pairs),
            "clean_1200": score_pairs(clean_p),
            "heavy_aug_1600": score_pairs(heavy_p),
            "by_category": {k: score_pairs(v) for k, v in sorted(by_cat.items())},
            "digits": score_digit_pairs(pairs),
        }
    print(
        f"[DONE] Heavy-Aug Synthetic (2800): Clean1200 Greedy={report['heavy_aug_synthetic_8stressors']['greedy']['clean_1200']['cer_pct']}% | "
        f"HeavyAug1600 Greedy={report['heavy_aug_synthetic_8stressors']['greedy']['heavy_aug_1600']['cer_pct']}% | "
        f"LM={report['heavy_aug_synthetic_8stressors']['winning_charlm_v5']['heavy_aug_1600']['cer_pct']}%",
        flush=True,
    )

    # Evaluate Blanks (Batch 8 test_blanks, Batch 8 val_blanks, Real gap-texture blanks 200)
    report["blanks"] = {}
    for bname, brows in [
        ("batch8_test_blanks", b8_test_blanks),
        ("batch8_val_blanks", b8_val_blanks),
        ("retty_gap_texture_blanks_200", gap_blanks),
    ]:
        lps_b = infer_logps_for_records(model, c2i, brows, device)
        bg, blm, blex = decode_three_modes(lps_b, c2i, i2c, lm, terms_set, by_len_char, apply_lex=True)
        report["blanks"][bname] = {
            "greedy": score_blank_preds(bg),
            "winning_charlm_v5": score_blank_preds(blm),
            "winning_charlm_v5_plus_lexicon_v6": score_blank_preds(blex),
        }
        print(f"[DONE] {bname}: Greedy={report['blanks'][bname]['greedy']} | LM={report['blanks'][bname]['winning_charlm_v5']}", flush=True)

    report["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    out_path = args.out_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[SAVED] {out_path} ({report['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
