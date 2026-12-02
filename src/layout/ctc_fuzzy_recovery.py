"""Exact CTC Forward Log-Prob fuzzy lexicon recovery.

Retrieves top-K edit-distance-close terms from `lexicon_index_v4` and rescores
each candidate directly against the full `[valid_T, C]` CTC log-probability
matrix so only visually supported alternatives are surfaced to the user.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class FuzzySuggestion:
    term: str
    edit_distance: int
    ctc_logprob: float
    delta_vs_greedy: float
    auto_replace_allowed: bool


def _logaddexp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def ctc_forward_logprob(logp_tc: np.ndarray, target_ids: list[int], blank_id: int = 0) -> float:
    """Exact CTC forward algorithm log P(target_ids | logp_tc) in O(T * (2L + 1))."""
    T = int(logp_tc.shape[0])
    L = len(target_ids)
    if L == 0:
        return float(np.sum(logp_tc[:, blank_id]))
    if T < L:
        return -math.inf

    # Extended sequence: [blank, y0, blank, y1, ..., blank]
    S = 2 * L + 1
    ext = [blank_id if (s % 2 == 0) else target_ids[s // 2] for s in range(S)]

    alpha = np.full(S, -math.inf, dtype=np.float64)
    alpha[0] = float(logp_tc[0, ext[0]])
    if S > 1:
        alpha[1] = float(logp_tc[0, ext[1]])

    for t in range(1, T):
        nxt = np.full(S, -math.inf, dtype=np.float64)
        row = logp_tc[t]
        for s in range(S):
            val = alpha[s]
            if s > 0:
                val = _logaddexp(val, alpha[s - 1])
            if s > 1 and ext[s] != blank_id and ext[s] != ext[s - 2]:
                val = _logaddexp(val, alpha[s - 2])
            if val > -math.inf:
                nxt[s] = val + float(row[ext[s]])
        alpha = nxt

    return _logaddexp(float(alpha[S - 1]), float(alpha[S - 2]) if S > 1 else -math.inf)


def _levenshtein(a: str, b: str, max_dist: int = 2) -> int:
    if abs(len(a) - len(b)) > max_dist:
        return max_dist + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        row_min = i
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            v = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            cur[j] = v
            if v < row_min:
                row_min = v
        if row_min > max_dist:
            return max_dist + 1
        prev = cur
    return prev[-1]


def rescore_fuzzy_candidates(
    *,
    greedy_text: str,
    logp_tc: np.ndarray,
    char_to_id: dict[str, int],
    lexicon_terms: Iterable[str],
    max_edit_distance: int = 2,
    max_candidates: int = 15,
    ctc_nll_margin: float = 3.5,
    top_k: int = 3,
    blank_id: int = 0,
) -> list[FuzzySuggestion]:
    """Retrieve fuzzy lexicon matches and rescore them against full CTC log-probs.

    Surfaces only candidates within `ctc_nll_margin` of the greedy CTC log-prob,
    and ALWAYS sets `auto_replace_allowed=False` for short (<=3 char) terms.
    """
    g = greedy_text.strip()
    if not g:
        return []
    g_ids = [char_to_id[c] for c in g if c in char_to_id]
    if len(g_ids) != len(g):
        return []
    greedy_lp = ctc_forward_logprob(logp_tc, g_ids, blank_id=blank_id)

    # 1. Fast bounded edit-distance retrieval
    near: list[tuple[int, str]] = []
    max_ed = 1 if len(g) <= 3 else max_edit_distance
    for term in lexicon_terms:
        if term == g or not term:
            continue
        ed = _levenshtein(g, term, max_dist=max_ed)
        if ed <= max_ed:
            near.append((ed, term))
    near.sort(key=lambda x: (x[0], abs(len(x[1]) - len(g)), x[1]))
    near = near[:max_candidates]

    # 2. Exact CTC forward rescoring
    scored: list[FuzzySuggestion] = []
    for ed, term in near:
        if any(c not in char_to_id for c in term):
            continue
        t_ids = [char_to_id[c] for c in term]
        lp = ctc_forward_logprob(logp_tc, t_ids, blank_id=blank_id)
        if lp == -math.inf:
            continue
        # delta > 0 means candidate has HIGHER visual CTC probability than greedy!
        delta = lp - greedy_lp
        if (greedy_lp - lp) <= ctc_nll_margin:
            scored.append(
                FuzzySuggestion(
                    term=term,
                    edit_distance=ed,
                    ctc_logprob=round(lp, 4),
                    delta_vs_greedy=round(delta, 4),
                    auto_replace_allowed=False,  # Always suggestion-only; human confirms
                )
            )
    scored.sort(key=lambda s: (-s.ctc_logprob, s.edit_distance, s.term))
    return scored[:top_k]
