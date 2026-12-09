#!/usr/bin/env python3
"""Measure Blank vs Correct logit margins at the CTC forced-alignment peak emission interval
for every non-space deleted character across all 6,034 held-out Rank-5 crops (L4_v19 EMA).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.recognition.eval_l4_v16_vs_l4_v15 import B8_TEST, load_model
from scripts.recognition.eval_l4_v19_full_winning_decoder import decode_three_modes, infer_logps_for_records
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

OUT_JSON = ROOT / "outputs/recognition/evaluation/ad_hoc/l4_v19_r5_deletion_margins_20261207.json"
PUNCT_SET = set("…・()（）ー-‐‑–—.,、。:：/・!！?？~〜+＋*＊×※「」『』【】[]")


def align_ops_by_ref_index(pred: str, ref: str) -> list[str]:
    """Return per-ref-character alignment status: 'match', 'sub', or 'del'."""
    m, n = len(ref), len(pred)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        ri = ref[i - 1]
        row, prev = dp[i], dp[i - 1]
        for j in range(1, n + 1):
            cost = 0 if ri == pred[j - 1] else 1
            a = prev[j - 1] + cost
            b = prev[j] + 1
            c = row[j - 1] + 1
            row[j] = a if (a <= b and a <= c) else (b if b <= c else c)

    ops = [""] * m
    i, j = m, n
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i - 1] == pred[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            ops[i - 1] = "match"
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            ops[i - 1] = "sub"
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops[i - 1] = "del"
            i -= 1
        else:
            j -= 1
    return ops


def ctc_viterbi_align_spans(logp_tc: np.ndarray, gt_ids: list[int], blank_id: int = 0) -> list[tuple[int, int]] | None:
    """Exact CTC Viterbi forced alignment returning frame span (t_start, t_end) for each GT token."""
    T = int(logp_tc.shape[0])
    L = len(gt_ids)
    if L == 0 or T < L:
        return None
    S = 2 * L + 1
    ext = [blank_id if (s % 2 == 0) else gt_ids[s // 2] for s in range(S)]

    dp = np.full((T, S), -np.inf, dtype=np.float64)
    bp = np.zeros((T, S), dtype=np.int32)
    dp[0, 0] = logp_tc[0, ext[0]]
    if S > 1:
        dp[0, 1] = logp_tc[0, ext[1]]

    for t in range(1, T):
        row = logp_tc[t]
        prev = dp[t - 1]
        for s in range(S):
            best_v = prev[s]
            best_p = s
            if s > 0 and prev[s - 1] > best_v:
                best_v = prev[s - 1]
                best_p = s - 1
            if s > 1 and ext[s] != blank_id and ext[s] != ext[s - 2] and prev[s - 2] > best_v:
                best_v = prev[s - 2]
                best_p = s - 2
            if best_v > -np.inf:
                dp[t, s] = best_v + float(row[ext[s]])
                bp[t, s] = best_p

    end_s = S - 1
    if S > 1 and dp[T - 1, S - 2] > dp[T - 1, S - 1]:
        end_s = S - 2
    if not np.isfinite(dp[T - 1, end_s]):
        return None

    path = [0] * T
    s = end_s
    for t in range(T - 1, -1, -1):
        path[t] = s
        s = int(bp[t, s])

    spans: list[tuple[int, int]] = []
    for k in range(L):
        state_idx = 2 * k + 1
        frames = [t for t, st in enumerate(path) if st == state_idx]
        if not frames:
            return None
        spans.append((frames[0], frames[-1]))
    return spans


def summarize_records(recs: list[dict[str, Any]]) -> dict[str, Any]:
    if not recs:
        return {"count": 0}
    margins = np.array([r["blank_minus_gt"] for r in recs], dtype=np.float64)
    gt_probs = np.array([r["gt_prob"] for r in recs], dtype=np.float64)
    blk_probs = np.array([r["blank_prob"] for r in recs], dtype=np.float64)
    ranks = np.array([r["gt_rank"] for r in recs], dtype=np.int32)
    n = len(recs)
    return {
        "count": n,
        "margin_blank_minus_gt": {
            "mean": round(float(margins.mean()), 3),
            "p10": round(float(np.percentile(margins, 10)), 3),
            "p25": round(float(np.percentile(margins, 25)), 3),
            "median_p50": round(float(np.percentile(margins, 50)), 3),
            "p75": round(float(np.percentile(margins, 75)), 3),
            "p90": round(float(np.percentile(margins, 90)), 3),
        },
        "margin_buckets_pct": {
            "lt_0_gt_beats_blank": round(100.0 * float((margins < 0.0).mean()), 1),
            "0_to_1_very_close": round(100.0 * float(((margins >= 0.0) & (margins < 1.0)).mean()), 1),
            "1_to_2_close": round(100.0 * float(((margins >= 1.0) & (margins < 2.0)).mean()), 1),
            "2_to_4_moderate": round(100.0 * float(((margins >= 2.0) & (margins < 4.0)).mean()), 1),
            "4_to_6_strong_blank": round(100.0 * float(((margins >= 4.0) & (margins < 6.0)).mean()), 1),
            "ge_6_invisible_or_collapsed": round(100.0 * float((margins >= 6.0).mean()), 1),
        },
        "gt_rank_pct": {
            "rank_1": round(100.0 * float((ranks == 1).mean()), 1),
            "rank_2": round(100.0 * float((ranks == 2).mean()), 1),
            "rank_3_to_5": round(100.0 * float(((ranks >= 3) & (ranks <= 5)).mean()), 1),
            "rank_6_to_10": round(100.0 * float(((ranks >= 6) & (ranks <= 10)).mean()), 1),
            "rank_gt_10": round(100.0 * float((ranks > 10).mean()), 1),
        },
        "mean_gt_prob": round(float(gt_probs.mean()), 4),
        "mean_blank_prob": round(float(blk_probs.mean()), 4),
    }


def main() -> int:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vchars = list(json.loads(V19_VOCAB.read_text(encoding="utf-8"))["characters"])
    model, c2i, i2c = load_model(V19_CKPT, vchars, device)
    lm = ImmutableCharNGramLM.load_gz(CHARLM_V5)
    terms_set, _, by_len_char = build_lexicon_index(LEXICON_V6, c2i)

    r5_items = [it for it in load_clean_v3_items() if str(it.get("rating", "")) == "5"] + [
        it for it in load_b8_items(B8_TEST) if str(it.get("rating", "")) == "5"
    ]
    print(f"[DATA] Combined Rank-5 crops: {len(r5_items)}", flush=True)

    lps = infer_logps_for_records(model, c2i, r5_items, device)
    _, _, lex_preds = decode_three_modes(lps, c2i, i2c, lm, terms_set, by_len_char, apply_lex=True)

    del_recs: list[dict[str, Any]] = []
    match_recs: list[dict[str, Any]] = []
    skipped_oov_or_short = 0

    for it, lp_f16, pred in zip(r5_items, lps, lex_preds):
        gt = it["gt"]
        if any(ch not in c2i for ch in gt):
            skipped_oov_or_short += 1
            continue
        ops = align_ops_by_ref_index(pred, gt)
        has_nonspace_del = any(op == "del" and ch != " " for op, ch in zip(ops, gt))
        # Only run forced alignment on crops with a deletion (plus a sample of matched crops for reference)
        if not has_nonspace_del and len(match_recs) >= 4000:
            continue
        lp = lp_f16.astype(np.float64)
        gt_ids = [c2i[ch] for ch in gt]
        spans = ctc_viterbi_align_spans(lp, gt_ids, blank_id=0)
        if spans is None:
            skipped_oov_or_short += 1
            continue

        is_hw = bool(it["hw"])
        is_vert = int(it.get("orientation_flag", 0)) == 1
        for k, (op, ch, cid, (t0_f, t1_f)) in enumerate(zip(ops, gt, gt_ids, spans)):
            if ch == " ":
                continue
            # Also check +/- 1 frame around the forced-alignment span for true peak emission
            lo_f = max(0, t0_f - 1)
            hi_f = min(lp.shape[0] - 1, t1_f + 1)
            sub_lp = lp[lo_f : hi_f + 1, cid]
            peak_t = lo_f + int(np.argmax(sub_lp))
            gt_lp = float(lp[peak_t, cid])
            blk_lp = float(lp[peak_t, 0])
            # Since logp = logit - logsumexp, (logp_blank - logp_gt) == exact (logit_blank - logit_gt)!
            margin = blk_lp - gt_lp
            rank = int(np.sum(lp[peak_t] > gt_lp)) + 1
            rec = {
                "char": ch,
                "is_punct": ch in PUNCT_SET,
                "is_hw": is_hw,
                "is_vert": is_vert,
                "blank_minus_gt": margin,
                "gt_prob": math.exp(gt_lp),
                "blank_prob": math.exp(blk_lp),
                "gt_rank": rank,
                "span_len": t1_f - t0_f + 1,
                "is_edge": (k == 0 or k == len(gt) - 1),
            }
            if op == "del":
                del_recs.append(rec)
            elif op == "match" and len(match_recs) < 4000:
                match_recs.append(rec)

    report = {
        "crops_evaluated": len(r5_items),
        "skipped_oov_or_unalignable": skipped_oov_or_short,
        "non_space_deletions_overall": summarize_records(del_recs),
        "non_space_deletions_content_only": summarize_records([r for r in del_recs if not r["is_punct"]]),
        "non_space_deletions_punct_only": summarize_records([r for r in del_recs if r["is_punct"]]),
        "non_space_deletions_printed": summarize_records([r for r in del_recs if not r["is_hw"]]),
        "non_space_deletions_hw": summarize_records([r for r in del_recs if r["is_hw"]]),
        "non_space_deletions_horizontal": summarize_records([r for r in del_recs if not r["is_vert"]]),
        "non_space_deletions_vertical": summarize_records([r for r in del_recs if r["is_vert"]]),
        "non_space_deletions_edge_char": summarize_records([r for r in del_recs if r["is_edge"]]),
        "non_space_deletions_interior_char": summarize_records([r for r in del_recs if not r["is_edge"]]),
        "reference_matched_chars": summarize_records(match_recs),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for k in (
        "non_space_deletions_overall",
        "non_space_deletions_content_only",
        "non_space_deletions_punct_only",
        "non_space_deletions_horizontal",
        "non_space_deletions_vertical",
        "non_space_deletions_edge_char",
        "non_space_deletions_interior_char",
        "reference_matched_chars",
    ):
        s = report[k]
        m = s.get("margin_blank_minus_gt", {})
        b = s.get("margin_buckets_pct", {})
        rk = s.get("gt_rank_pct", {})
        print(
            f"[{k:34s}] n={s['count']:4d} | med={m.get('median_p50'):+6.2f} mean={m.get('mean'):+6.2f} "
            f"(p25={m.get('p25'):+5.2f} p75={m.get('p75'):+5.2f}) | "
            f"<0:{b.get('lt_0_gt_beats_blank'):4.1f}% 0-2:{b.get('0_to_1_very_close',0)+b.get('1_to_2_close',0):4.1f}% "
            f"2-4:{b.get('2_to_4_moderate'):4.1f}% >=6:{b.get('ge_6_invisible_or_collapsed'):4.1f}% | "
            f"rank<=2:{rk.get('rank_1',0)+rk.get('rank_2',0):4.1f}%",
            flush=True,
        )
    print(f"[SAVED] {OUT_JSON} ({report['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
