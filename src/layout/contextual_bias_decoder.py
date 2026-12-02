"""Uncertainty-gated, bounded category-conditioned CTC + CharLM beam decoder.

Design invariants:
  - Preserves unbiased Greedy & CharLM v3 outputs untouched.
  - Hard guards skip biasing on short (<=2 char) strings, numeric/price spans,
    and visually confident crops (mean peak prob >= gate & min top1-top2 margin >= gate).
  - Applies a strictly bounded category term bonus (from `lexicon_index_v4` filtered
    to the active menu section category) during CTC prefix beam search.
  - Enforces a post-beam exact CTC-forward visual NLL drop ceiling so biased output
    can never wildly contradict the image pixels.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import gzip
import json
import math
from pathlib import Path
import re
from typing import Iterable

import numpy as np
import torch

from src.layout.ctc_fuzzy_recovery import ctc_forward_logprob
from src.recognition.char_lm_beam import (
    DecodeConfig,
    ImmutableCharNGramLM,
    decode_with_config,
)

DIGIT_PRICE_RE = re.compile(r"[0-9０-９¥￥円,，.%税込抜]")


class _TrieNode:
    __slots__ = ("children", "is_term", "term_len")

    def __init__(self) -> None:
        self.children: dict[str, _TrieNode] = {}
        self.is_term: bool = False
        self.term_len: int = 0


class CategoryPrefixTrie:
    """Character-level Trie of lexicon terms belonging to one or more menu categories."""

    def __init__(self, category: str, terms: Iterable[str]) -> None:
        self.category = category
        self.root = _TrieNode()
        self.term_count = 0
        for raw in terms:
            t = raw.strip()
            if len(t) < 2:
                continue
            cur = self.root
            for ch in t:
                nxt = cur.children.get(ch)
                if nxt is None:
                    nxt = _TrieNode()
                    cur.children[ch] = nxt
                cur = nxt
            if not cur.is_term:
                cur.is_term = True
                cur.term_len = len(t)
                self.term_count += 1

    @classmethod
    def from_lexicon_v4_gz(cls, lexicon_gz: Path, category: str) -> "CategoryPrefixTrie":
        obj = json.loads(gzip.open(lexicon_gz, "rt", encoding="utf-8").read())
        terms = [
            e["canonical_term"]
            for e in obj.get("entries", [])
            if e.get("canonical_term") and (category == "all" or category in (e.get("categories") or []))
        ]
        return cls(category=category, terms=terms)

    def match_terms(self, text: str) -> list[str]:
        """Return all non-overlapping longest matched category terms in `text`."""
        n = len(text)
        out: list[str] = []
        i = 0
        while i < n:
            cur = self.root
            best_end = -1
            for j in range(i, n):
                nxt = cur.children.get(text[j])
                if nxt is None:
                    break
                cur = nxt
                if cur.is_term:
                    best_end = j + 1
            if best_end > i:
                out.append(text[i:best_end])
                i = best_end
            else:
                i += 1
        return out

    def score_text_bonus(self, text: str, *, bonus_per_char: float = 0.22, max_bonus: float = 0.90) -> float:
        """Bounded log-prob bonus for matched category terms inside `text`."""
        matched = self.match_terms(text)
        if not matched:
            return 0.0
        matched_chars = sum(len(t) for t in matched)
        return min(max_bonus, bonus_per_char * matched_chars)

    def has_prefix_ending_here(self, text: str, max_lookback: int = 10) -> bool:
        """True if any suffix of `text` (len >= 2) is a valid prefix in this category Trie."""
        n = len(text)
        start_min = max(0, n - max_lookback)
        for st in range(start_min, n - 1):
            cur = self.root
            ok = True
            for k in range(st, n):
                nxt = cur.children.get(text[k])
                if nxt is None:
                    ok = False
                    break
                cur = nxt
            if ok:
                return True
        return False


@dataclass(frozen=True)
class ContextualBiasConfig:
    visual_conf_gate: float = 0.92
    min_margin_gate: float = 2.0
    bonus_per_char: float = 0.22
    max_bonus: float = 0.90
    prefix_step_bonus: float = 0.08
    max_visual_nll_drop: float = 1.60
    beam_width: int = 8
    topk_t: int = 6


@dataclass
class ContextualDecodeResult:
    greedy_text: str
    unbiased_charlm_text: str
    biased_text: str
    bias_applied: bool
    bias_reason: str
    category: str
    matched_category_terms: list[str] = field(default_factory=list)
    visual_nll_delta: float = 0.0
    mean_peak_prob: float = 1.0
    min_margin: float = 10.0


def _visual_uncertainty_stats(logp_np: np.ndarray) -> tuple[float, float]:
    """Compute (mean_peak_prob, min_top1_top2_margin) over emitted non-blank CTC runs."""
    T = logp_np.shape[0]
    ids = logp_np.argmax(axis=-1).tolist()
    peak_probs: list[float] = []
    margins: list[float] = []
    prev = 0
    t = 0
    while t < T:
        idx = ids[t]
        if idx != 0 and idx != prev:
            end = t + 1
            while end < T and ids[end] == idx:
                end += 1
            best_t = t + int(np.argmax(logp_np[t:end, idx]))
            row = logp_np[best_t]
            top2_idx = np.argpartition(row, -2)[-2:]
            top2_vals = np.sort(row[top2_idx])
            p1 = math.exp(float(row[idx]))
            margin = float(top2_vals[-1] - top2_vals[-2])
            peak_probs.append(p1)
            margins.append(margin)
            prev = idx
            t = end
        else:
            if idx == 0:
                prev = 0
            t += 1
    if not peak_probs:
        return 1.0, 10.0
    return float(sum(peak_probs) / len(peak_probs)), float(min(margins))


def _is_numeric_or_price(text: str) -> bool:
    if not text:
        return True
    num_chars = len(DIGIT_PRICE_RE.findall(text))
    return (num_chars / max(1, len(text))) >= 0.50


def _logaddexp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    return a + math.log1p(math.exp(b - a)) if a > b else b + math.log1p(math.exp(a - b))


def _beam_search_with_category_trie(
    logp_np: np.ndarray,
    id_to_char: dict[int, str],
    lm: ImmutableCharNGramLM,
    alpha_lm: float,
    trie: CategoryPrefixTrie,
    bcfg: ContextualBiasConfig,
) -> tuple[str, float]:
    """CTC prefix beam search with CharLM + bounded category Trie prefix/completion bonus."""
    T, V = logp_np.shape
    bw = bcfg.beam_width
    topk = min(bcfg.topk_t, V)

    # beam: prefix -> (log_p_blank, log_p_nonblank, lm_score)
    beams: dict[str, tuple[float, float, float]] = {"": (0.0, -math.inf, 0.0)}

    for t in range(T):
        row = logp_np[t]
        top_ids = np.argpartition(row, -topk)[-topk:]
        top_ids = top_ids[np.argsort(row[top_ids])[::-1]].tolist()
        if 0 not in top_ids:
            top_ids.append(0)

        nxt: dict[str, list[float]] = {}  # prefix -> [pb, pnb, lm_score]

        def _acc(pref: str, pb_add: float, pnb_add: float, lm_s: float) -> None:
            cur = nxt.get(pref)
            if cur is None:
                nxt[pref] = [pb_add, pnb_add, lm_s]
            else:
                cur[0] = _logaddexp(cur[0], pb_add)
                cur[1] = _logaddexp(cur[1], pnb_add)

        for pref, (pb, pnb, lm_s) in beams.items():
            p_tot = _logaddexp(pb, pnb)
            last_ch = pref[-1] if pref else ""

            for cid in top_ids:
                lp = float(row[cid])
                if cid == 0:
                    _acc(pref, p_tot + lp, -math.inf, lm_s)
                    continue
                ch = id_to_char.get(cid, "")
                if not ch:
                    continue
                p3 = pref[-3] if len(pref) >= 3 else "<BOS>"
                p2 = pref[-2] if len(pref) >= 2 else "<BOS>"
                p1 = pref[-1] if len(pref) >= 1 else "<BOS>"
                if ch == last_ch:
                    # Repeat same char: non-blank continues same char, blank starts new char
                    _acc(pref, -math.inf, pnb + lp, lm_s)
                    if pb > -math.inf:
                        new_pref = pref + ch
                        step_lm = lm.step_logp(p3, p2, p1, ch, digit_neutral=True)
                        _acc(new_pref, -math.inf, pb + lp, lm_s + step_lm)
                else:
                    new_pref = pref + ch
                    step_lm = lm.step_logp(p3, p2, p1, ch, digit_neutral=True)
                    _acc(new_pref, -math.inf, p_tot + lp, lm_s + step_lm)

        # Rank with visual + CharLM + bounded category Trie bonus
        scored: list[tuple[float, str, tuple[float, float, float]]] = []
        for pref, (pb, pnb, lm_s) in nxt.items():
            vis = _logaddexp(pb, pnb)
            cat_b = trie.score_text_bonus(pref, bonus_per_char=bcfg.bonus_per_char, max_bonus=bcfg.max_bonus)
            if cat_b == 0.0 and len(pref) >= 2 and trie.has_prefix_ending_here(pref):
                cat_b = bcfg.prefix_step_bonus
            total = vis + alpha_lm * lm_s + cat_b
            scored.append((total, pref, (pb, pnb, lm_s)))
        scored.sort(key=lambda x: x[0], reverse=True)
        beams = {pref: state for _, pref, state in scored[:bw]}

    # Final ranking
    best_txt = ""
    best_score = -math.inf
    for pref, (pb, pnb, lm_s) in beams.items():
        vis = _logaddexp(pb, pnb)
        cat_b = trie.score_text_bonus(pref, bonus_per_char=bcfg.bonus_per_char, max_bonus=bcfg.max_bonus)
        tot = vis + alpha_lm * lm_s + cat_b
        if tot > best_score:
            best_score = tot
            best_txt = pref
    return best_txt, best_score


def decode_with_category_bias(
    logp_tv: torch.Tensor,
    id_to_char: dict[int, str],
    char_to_id: dict[str, int],
    decode_cfg: DecodeConfig,
    lm: ImmutableCharNGramLM,
    category_trie: CategoryPrefixTrie,
    bias_cfg: ContextualBiasConfig | None = None,
) -> ContextualDecodeResult:
    """Decode with uncertainty-gated, visually bounded category-Trie contextual bias."""
    bcfg = bias_cfg or ContextualBiasConfig()
    unbiased_res = decode_with_config(logp_tv, id_to_char, decode_cfg, lm)
    greedy_txt = str(unbiased_res.get("greedy_text", ""))
    unbiased_txt = str(unbiased_res.get("text", ""))

    logp_np = logp_tv.detach().cpu().float().numpy()
    mean_p, min_m = _visual_uncertainty_stats(logp_np)

    # Hard safety guards
    if category_trie.term_count == 0:
        return ContextualDecodeResult(greedy_txt, unbiased_txt, unbiased_txt, False, "empty_category_trie", category_trie.category, [], 0.0, mean_p, min_m)
    if len(unbiased_txt) <= 2:
        return ContextualDecodeResult(greedy_txt, unbiased_txt, unbiased_txt, False, "short_string_guard", category_trie.category, [], 0.0, mean_p, min_m)
    if _is_numeric_or_price(unbiased_txt):
        return ContextualDecodeResult(greedy_txt, unbiased_txt, unbiased_txt, False, "numeric_price_guard", category_trie.category, [], 0.0, mean_p, min_m)
    if mean_p >= bcfg.visual_conf_gate and min_m >= bcfg.min_margin_gate:
        return ContextualDecodeResult(greedy_txt, unbiased_txt, unbiased_txt, False, "visual_confident_skip", category_trie.category, category_trie.match_terms(unbiased_txt), 0.0, mean_p, min_m)

    biased_txt, _ = _beam_search_with_category_trie(
        logp_np, id_to_char, lm, decode_cfg.alpha_lm, category_trie, bcfg
    )
    if biased_txt == unbiased_txt:
        return ContextualDecodeResult(greedy_txt, unbiased_txt, unbiased_txt, False, "unchanged", category_trie.category, category_trie.match_terms(unbiased_txt), 0.0, mean_p, min_m)

    # Post-beam exact CTC visual NLL drop guard
    unb_ids = [char_to_id[c] for c in unbiased_txt if c in char_to_id]
    bia_ids = [char_to_id[c] for c in biased_txt if c in char_to_id]
    if len(unb_ids) != len(unbiased_txt) or len(bia_ids) != len(biased_txt):
        return ContextualDecodeResult(greedy_txt, unbiased_txt, unbiased_txt, False, "oov_reject", category_trie.category, [], 0.0, mean_p, min_m)

    lp_unb = ctc_forward_logprob(logp_np, unb_ids)
    lp_bia = ctc_forward_logprob(logp_np, bia_ids)
    nll_drop = float(lp_unb - lp_bia)  # >0 means biased is visually worse than unbiased
    if nll_drop > bcfg.max_visual_nll_drop:
        return ContextualDecodeResult(
            greedy_txt, unbiased_txt, unbiased_txt, False,
            f"visual_nll_guard_reject({nll_drop:.2f})",
            category_trie.category, [], round(nll_drop, 4), mean_p, min_m,
        )

    matched = category_trie.match_terms(biased_txt)
    if not matched:
        return ContextualDecodeResult(greedy_txt, unbiased_txt, unbiased_txt, False, "no_category_term_matched", category_trie.category, [], round(nll_drop, 4), mean_p, min_m)

    return ContextualDecodeResult(
        greedy_txt, unbiased_txt, biased_txt, True,
        "category_bias_applied",
        category_trie.category, matched, round(nll_drop, 4), mean_p, min_m,
    )
