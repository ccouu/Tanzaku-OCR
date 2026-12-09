#!/usr/bin/env python3
"""Evaluate promoted champion L4_v19 (epoch_01.pt EMA) on held-out Rank-5 crops
with Substitution / Deletion / Insertion breakdown using the final after-lexicon prediction
(GP-BO Winning CharLM v5 + Adaptive Beam + Lexicon v6 CTC-Forward).
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.recognition.eval_l4_v16_vs_l4_v15 import B8_TEST, load_model
from scripts.recognition.eval_l4_v19_full_winning_decoder import (
    decode_three_modes,
    infer_logps_for_records,
)
from scripts.recognition.optimize_decoder_gp_bo import (
    CHARLM_V5,
    LEXICON_V6,
    V19_CKPT,
    V19_VOCAB,
    build_lexicon_index,
    load_b8_items,
    load_clean_v3_items,
)
from src.recognition.char_lm_beam import ImmutableCharNGramLM

OUT_JSON = ROOT / "outputs/recognition/evaluation/ad_hoc/l4_v19_r5_sdi_after_lexicon_20261207.json"


def align_sdi(pred: str, ref: str) -> tuple[int, int, int, list[tuple[str, str]], list[str], list[str]]:
    """Exact Levenshtein backtrace returning (sub, del, ins, sub_pairs, del_chars, ins_chars)."""
    m, n = len(ref), len(pred)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        ri = ref[i - 1]
        row = dp[i]
        prev = dp[i - 1]
        for j in range(1, n + 1):
            cost = 0 if ri == pred[j - 1] else 1
            a = prev[j - 1] + cost  # match/sub
            b = prev[j] + 1         # deletion from ref
            c = row[j - 1] + 1      # insertion into pred
            row[j] = a if (a <= b and a <= c) else (b if b <= c else c)

    i, j = m, n
    sub_c, del_c, ins_c = 0, 0, 0
    sub_pairs: list[tuple[str, str]] = []
    del_chars: list[str] = []
    ins_chars: list[str] = []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i - 1] == pred[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            sub_c += 1
            sub_pairs.append((ref[i - 1], pred[j - 1]))
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            del_c += 1
            del_chars.append(ref[i - 1])
            i -= 1
        else:
            ins_c += 1
            ins_chars.append(pred[j - 1])
            j -= 1
    return sub_c, del_c, ins_c, sub_pairs, del_chars, ins_chars


def summarize_sdi(items: list[dict[str, Any]], preds: list[str]) -> dict[str, Any]:
    crops = len(items)
    ref_chars = 0
    exact = 0
    tot_sub, tot_del, tot_ins = 0, 0, 0
    sub_counter: Counter[tuple[str, str]] = Counter()
    del_counter: Counter[str] = Counter()
    ins_counter: Counter[str] = Counter()

    for it, pr in zip(items, preds):
        gt = it["gt"]
        ref_chars += len(gt)
        if pr == gt:
            exact += 1
            continue
        s, d, ins, sp, dc, ic = align_sdi(pr, gt)
        tot_sub += s
        tot_del += d
        tot_ins += ins
        sub_counter.update(sp)
        del_counter.update(dc)
        ins_counter.update(ic)

    tot_err = tot_sub + tot_del + tot_ins
    denom = max(1, ref_chars)
    err_denom = max(1, tot_err)
    return {
        "crops": crops,
        "ref_chars": ref_chars,
        "exact_pct": round(100.0 * exact / max(1, crops), 2),
        "cer_pct": round(100.0 * tot_err / denom, 2),
        "total_errors": tot_err,
        "sub": {
            "count": tot_sub,
            "cer_pct": round(100.0 * tot_sub / denom, 2),
            "error_share_pct": round(100.0 * tot_sub / err_denom, 1),
        },
        "del": {
            "count": tot_del,
            "cer_pct": round(100.0 * tot_del / denom, 2),
            "error_share_pct": round(100.0 * tot_del / err_denom, 1),
        },
        "ins": {
            "count": tot_ins,
            "cer_pct": round(100.0 * tot_ins / denom, 2),
            "error_share_pct": round(100.0 * tot_ins / err_denom, 1),
        },
        "top_subs": [{"gt": g, "pred": p, "count": c} for (g, p), c in sub_counter.most_common(12)],
        "top_dels": [{"char": ch, "count": c} for ch, c in del_counter.most_common(12)],
        "top_ins": [{"char": ch, "count": c} for ch, c in ins_counter.most_common(12)],
    }


def evaluate_r5_cohort(
    name: str,
    items: list[dict[str, Any]],
    preds_after_lex: list[str],
) -> dict[str, Any]:
    non_hw = [(it, p) for it, p in zip(items, preds_after_lex) if not it["hw"]]
    hw = [(it, p) for it, p in zip(items, preds_after_lex) if it["hw"]]
    horiz = [(it, p) for it, p in zip(items, preds_after_lex) if int(it.get("orientation_flag", 0)) == 0]
    vert = [(it, p) for it, p in zip(items, preds_after_lex) if int(it.get("orientation_flag", 0)) == 1]
    res = {
        "overall": summarize_sdi(items, preds_after_lex),
        "non_hw_printed": summarize_sdi([x[0] for x in non_hw], [x[1] for x in non_hw]),
        "hw_handwritten": summarize_sdi([x[0] for x in hw], [x[1] for x in hw]),
        "horizontal": summarize_sdi([x[0] for x in horiz], [x[1] for x in horiz]),
        "vertical": summarize_sdi([x[0] for x in vert], [x[1] for x in vert]),
    }
    ov = res["overall"]
    pr = res["non_hw_printed"]
    h = res["hw_handwritten"]
    print(
        f"[{name}] R5 Overall ({ov['crops']}): CER={ov['cer_pct']:.2f}% (Ex={ov['exact_pct']:.2f}%) | "
        f"Sub={ov['sub']['cer_pct']:.2f}% ({ov['sub']['count']}, {ov['sub']['error_share_pct']}%) | "
        f"Del={ov['del']['cer_pct']:.2f}% ({ov['del']['count']}, {ov['del']['error_share_pct']}%) | "
        f"Ins={ov['ins']['cer_pct']:.2f}% ({ov['ins']['count']}, {ov['ins']['error_share_pct']}%)\n"
        f"  Printed ({pr['crops']}): CER={pr['cer_pct']:.2f}% (Ex={pr['exact_pct']:.2f}%) | "
        f"Sub={pr['sub']['cer_pct']:.2f}% Del={pr['del']['cer_pct']:.2f}% Ins={pr['ins']['cer_pct']:.2f}%\n"
        f"  HW      ({h['crops']}):  CER={h['cer_pct']:.2f}% (Ex={h['exact_pct']:.2f}%) | "
        f"Sub={h['sub']['cer_pct']:.2f}% Del={h['del']['cer_pct']:.2f}% Ins={h['ins']['cer_pct']:.2f}%",
        flush=True,
    )
    return res


def main() -> int:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vchars = list(json.loads(V19_VOCAB.read_text(encoding="utf-8"))["characters"])
    model, c2i, i2c = load_model(V19_CKPT, vchars, device)
    lm = ImmutableCharNGramLM.load_gz(CHARLM_V5)
    terms_set, _, by_len_char = build_lexicon_index(LEXICON_V6, c2i)

    clean_v3_r5 = [it for it in load_clean_v3_items() if str(it.get("rating", "")) == "5"]
    b8_test_r5 = [it for it in load_b8_items(B8_TEST) if str(it.get("rating", "")) == "5"]
    print(f"[R5 COHORTS] CleanHeldOut_v3_R5={len(clean_v3_r5)} | Batch8_Test_Masked_R5={len(b8_test_r5)}", flush=True)

    lps_v3 = infer_logps_for_records(model, c2i, clean_v3_r5, device)
    _, _, lex_v3 = decode_three_modes(lps_v3, c2i, i2c, lm, terms_set, by_len_char, apply_lex=True)

    lps_b8 = infer_logps_for_records(model, c2i, b8_test_r5, device)
    _, _, lex_b8 = decode_three_modes(lps_b8, c2i, i2c, lm, terms_set, by_len_char, apply_lex=True)

    report = {
        "checkpoint": str(V19_CKPT.relative_to(ROOT)),
        "decoder": "GP-BO Winning CharLM v5 (alpha=0.33, short_max=1, adaptive) + Lexicon v6 CTC-Forward (ed=1, len>=3, delta>=-2.5)",
        "clean_heldout_v3_r5": evaluate_r5_cohort("Clean_v3_R5", clean_v3_r5, lex_v3),
        "batch8_eval_test_masked_r5": evaluate_r5_cohort("Batch8_Test_R5", b8_test_r5, lex_b8),
        "combined_r5": evaluate_r5_cohort("Combined_R5", clean_v3_r5 + b8_test_r5, lex_v3 + lex_b8),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[SAVED] {OUT_JSON} ({report['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
