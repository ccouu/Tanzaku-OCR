"""Levenshtein Trie traversal with DP rows, pruning, and exact EditOp backtrace.

Handles substitutions, insertions, deletions, and character repetitions.
Returns both unweighted `hard_edits` and optional `weighted_edit_cost` using
the versioned, provenance-bearing `ConfusableCatalog` (distinguishing
`cross_script_lookalike` from `ordinary_ocr_confusion`, with zero transitive
closure and strictly positive heuristic costs).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .confusables import (
    CATEGORY_CROSS_SCRIPT,
    ConfusableCatalog,
    ConfusablePair,
    DEFAULT_CONFUSABLE_CATALOG,
    codepoint_hex,
)
from .contracts import EditOp, EditPolicyConfig, LexiconEntry, LookupConfig
from .index import LexiconIndex, TrieNode


# Backward-compatible export of the symmetric confusable pair set.
CONFUSION_PAIR_SET: frozenset[tuple[str, str]] = DEFAULT_CONFUSABLE_CATALOG.pair_set


def substitution_cost(
    a: str,
    b: str,
    *,
    use_confusion_weights: bool = True,
    confusion_sub_cost: float = 0.45,
    ordinary_confusion_sub_cost: float = 0.65,
    catalog: ConfusableCatalog = DEFAULT_CONFUSABLE_CATALOG,
) -> tuple[float, Optional[ConfusablePair]]:
    if a == b:
        return 0.0, None
    pair = catalog.lookup(a, b)
    if pair is None:
        return 1.0, None
    if not use_confusion_weights:
        return 1.0, pair
    if pair.category == CATEGORY_CROSS_SCRIPT:
        return float(confusion_sub_cost), pair
    return float(ordinary_confusion_sub_cost), pair


def align_edit_ops(
    query: str,
    candidate: str,
    *,
    use_confusion_weights: bool = True,
    confusion_sub_cost: float = 0.45,
    ordinary_confusion_sub_cost: float = 0.65,
    catalog: ConfusableCatalog = DEFAULT_CONFUSABLE_CATALOG,
) -> tuple[int, float, tuple[EditOp, ...]]:
    """Compute exact Levenshtein hard edits, weighted cost, and EditOp sequence.

    Optimizes primarily on (hard_edits, weighted_cost) so hard_edits is ALWAYS
    guaranteed to be the true unweighted Levenshtein distance.
    """
    m, n = len(query), len(candidate)
    inf_h = m + n + 10
    inf_w = float(inf_h)
    dp_h = [[inf_h] * (n + 1) for _ in range(m + 1)]
    dp_w = [[inf_w] * (n + 1) for _ in range(m + 1)]
    back: list[list[Optional[tuple[str, Optional[ConfusablePair], float]]]] = [
        [None] * (n + 1) for _ in range(m + 1)
    ]

    dp_h[0][0] = 0
    dp_w[0][0] = 0.0
    for i in range(1, m + 1):
        dp_h[i][0] = i
        dp_w[i][0] = float(i)
        back[i][0] = ("delete", None, 1.0)
    for j in range(1, n + 1):
        dp_h[0][j] = j
        dp_w[0][j] = float(j)
        back[0][j] = ("insert", None, 1.0)

    for i in range(1, m + 1):
        qi = query[i - 1]
        for j in range(1, n + 1):
            cj = candidate[j - 1]
            sub_w, conf_pair = substitution_cost(
                qi,
                cj,
                use_confusion_weights=use_confusion_weights,
                confusion_sub_cost=confusion_sub_cost,
                ordinary_confusion_sub_cost=ordinary_confusion_sub_cost,
                catalog=catalog,
            )
            sub_h = 0 if qi == cj else 1
            best_h = dp_h[i - 1][j - 1] + sub_h
            best_w = dp_w[i - 1][j - 1] + sub_w
            best_op: tuple[str, Optional[ConfusablePair], float] = (
                "match" if sub_h == 0 else "substitute",
                conf_pair,
                sub_w,
            )

            del_h = dp_h[i - 1][j] + 1
            del_w = dp_w[i - 1][j] + 1.0
            if (del_h, del_w) < (best_h, best_w):
                best_h, best_w, best_op = del_h, del_w, ("delete", None, 1.0)

            ins_h = dp_h[i][j - 1] + 1
            ins_w = dp_w[i][j - 1] + 1.0
            if (ins_h, ins_w) < (best_h, best_w):
                best_h, best_w, best_op = ins_h, ins_w, ("insert", None, 1.0)

            dp_h[i][j] = best_h
            dp_w[i][j] = best_w
            back[i][j] = best_op

    ops: list[EditOp] = []
    i, j = m, n
    while i > 0 or j > 0:
        op_info = back[i][j]
        assert op_info is not None
        op, conf_pair, cost = op_info
        if op in ("match", "substitute"):
            qc, cc = query[i - 1], candidate[j - 1]
            ops.append(
                EditOp(
                    op=op,
                    query_pos=i - 1,
                    cand_pos=j - 1,
                    query_char=qc,
                    cand_char=cc,
                    cost=cost,
                    confusion_pair=conf_pair is not None,
                    query_codepoint=codepoint_hex(qc),
                    cand_codepoint=codepoint_hex(cc),
                    confusion_category=conf_pair.category if conf_pair is not None else "",
                    confusion_pair_id=conf_pair.pair_id if conf_pair is not None else "",
                    confusion_sources=conf_pair.sources if conf_pair is not None else (),
                )
            )
            i -= 1
            j -= 1
        elif op == "delete":
            qc = query[i - 1]
            ops.append(
                EditOp(
                    op="delete",
                    query_pos=i - 1,
                    cand_pos=None,
                    query_char=qc,
                    cand_char="",
                    cost=cost,
                    confusion_pair=False,
                    query_codepoint=codepoint_hex(qc),
                    cand_codepoint="",
                )
            )
            i -= 1
        else:
            cc = candidate[j - 1]
            ops.append(
                EditOp(
                    op="insert",
                    query_pos=None,
                    cand_pos=j - 1,
                    query_char="",
                    cand_char=cc,
                    cost=cost,
                    confusion_pair=False,
                    query_codepoint="",
                    cand_codepoint=codepoint_hex(cc),
                )
            )
            j -= 1
    ops.reverse()
    return dp_h[m][n], round(dp_w[m][n], 6), tuple(ops)


@dataclass(frozen=True)
class RawTrieHit:
    entry: LexiconEntry
    start: int
    end: int
    hard_edits: int
    weighted_edit_cost: float
    edit_ops: tuple[EditOp, ...]


def search_span_exact_and_fuzzy(
    index: LexiconIndex,
    query: str,
    *,
    max_edits: int,
    policy: EditPolicyConfig,
    include_context_phrases: bool = True,
    include_expanded_culinary: bool = True,
    use_confusion_weights: bool = True,
    confusion_sub_cost: float = 0.45,
    ordinary_confusion_sub_cost: float = 0.65,
    max_node_visits: int = 60000,
    char_probs: tuple[float, ...] | list[float] | None = None,
    lock_prob_threshold: float = 0.95,
) -> tuple[list[tuple[LexiconEntry, int, float, tuple[EditOp, ...]]], int, bool]:
    """Search the trie for all entries within `max_edits` of whole string `query`.

    When `char_probs` is provided (len == len(query)), positions with `prob >= lock_prob_threshold`
    are locked against substitution/deletion during DFS, pruning branches on confident characters.
    """
    qlen = len(query)
    if qlen == 0:
        return [], 0, False

    locked = (
        tuple(p >= lock_prob_threshold for p in char_probs)
        if (char_probs is not None and len(char_probs) == qlen)
        else None
    )
    INF_EDIT = max_edits + 1

    visits = 0
    truncated = False
    hits: list[tuple[LexiconEntry, int, float, tuple[EditOp, ...]]] = []
    if locked is None:
        init_row = list(range(qlen + 1))
    else:
        init_row = [0]
        for j in range(1, qlen + 1):
            step_cost = INF_EDIT if locked[j - 1] else 1
            init_row.append(min(INF_EDIT, init_row[-1] + step_cost))

    def dfs(node: TrieNode, depth: int, prev_row: list[int]) -> None:
        nonlocal visits, truncated
        if truncated:
            return
        if node.entry_ids:
            hard = prev_row[qlen]
            if hard <= max_edits:
                allowed = policy.max_allowed_edits(qlen, depth)
                if hard <= allowed:
                    for eid in node.entry_ids:
                        entry = index.get_entry(eid)
                        if not index.tier_allowed(
                            entry.source_tier,
                            include_context_phrases=include_context_phrases,
                            include_expanded_culinary=include_expanded_culinary,
                        ):
                            continue
                        h_exact, w_cost, ops = align_edit_ops(
                            query,
                            entry.canonical_term,
                            use_confusion_weights=use_confusion_weights,
                            confusion_sub_cost=confusion_sub_cost,
                            ordinary_confusion_sub_cost=ordinary_confusion_sub_cost,
                        )
                        if h_exact <= allowed:
                            hits.append((entry, h_exact, w_cost, ops))

        if depth + 1 + node.min_remaining_len - 1 > qlen + max_edits:
            return
        if depth + node.max_remaining_len < qlen - max_edits:
            return

        for ch, child in node.children.items():
            visits += 1
            if visits > max_node_visits:
                truncated = True
                return
            curr_row = [depth + 1]
            row_min = depth + 1
            for j in range(1, qlen + 1):
                is_locked = locked is not None and locked[j - 1]
                # ins = delete query[j-1] from query; locked chars cannot be deleted
                ins = (curr_row[j - 1] + INF_EDIT) if is_locked else (curr_row[j - 1] + 1)
                dele = prev_row[j] + 1
                if query[j - 1] == ch:
                    sub = prev_row[j - 1]
                else:
                    sub = (prev_row[j - 1] + INF_EDIT) if is_locked else (prev_row[j - 1] + 1)
                val = ins if ins < dele else dele
                if sub < val:
                    val = sub
                if val > INF_EDIT:
                    val = INF_EDIT
                curr_row.append(val)
                if val < row_min:
                    row_min = val
            if row_min <= max_edits:
                dfs(child, depth + 1, curr_row)

    dfs(index.root, 0, init_row)
    hits.sort(key=lambda x: (x[1], x[2], x[0].source_tier != "curated_core", x[0].canonical_term))
    return hits, visits, truncated


def search_line_substrings(
    index: LexiconIndex,
    text: str,
    *,
    blocked_mask: tuple[bool, ...],
    config: LookupConfig,
) -> tuple[list[RawTrieHit], dict[str, object]]:
    """Run bounded prefix-DP Levenshtein trie search from every valid start position."""
    n = len(text)
    policy = config.edit_policy
    global_max_edits = max(
        policy.len1_max_edits,
        policy.len2_max_edits,
        policy.len3_5_max_edits,
        policy.len6plus_max_edits,
    )
    total_visits = 0
    truncated = False
    all_hits: list[RawTrieHit] = []
    seen: set[tuple[int, int, int]] = set()

    # Fast O(L * max_span_length) exact-match pass FIRST so exact dictionary hits anywhere
    # in the line are never starved if fuzzy DFS hits `max_trie_node_visits` earlier in the line.
    for start in range(n):
        if blocked_mask[start]:
            continue
        node = index.root
        max_end = min(n, start + config.max_span_length)
        for pos in range(start, max_end):
            if blocked_mask[pos]:
                break
            node = node.children.get(text[pos])
            if node is None:
                break
            if node.entry_ids:
                end = pos + 1
                q_span = text[start:end]
                for eid in node.entry_ids:
                    key = (start, end, eid)
                    if key in seen:
                        continue
                    entry = index.get_entry(eid)
                    if not index.tier_allowed(
                        entry.source_tier,
                        include_context_phrases=config.include_context_phrases,
                        include_expanded_culinary=config.include_expanded_culinary,
                    ):
                        continue
                    h_exact, w_cost, ops = align_edit_ops(
                        q_span,
                        entry.canonical_term,
                        use_confusion_weights=config.use_confusion_weights,
                        confusion_sub_cost=config.confusion_sub_cost,
                        ordinary_confusion_sub_cost=config.ordinary_confusion_sub_cost,
                    )
                    if h_exact == 0:
                        seen.add(key)
                        all_hits.append(
                            RawTrieHit(
                                entry=entry,
                                start=start,
                                end=end,
                                hard_edits=0,
                                weighted_edit_cost=w_cost,
                                edit_ops=ops,
                            )
                        )

    for start in range(n):
        if blocked_mask[start]:
            continue
        if total_visits >= config.max_trie_node_visits:
            truncated = True
            break
        run_end = start
        max_end = min(n, start + config.max_span_length)
        while run_end < max_end and not blocked_mask[run_end]:
            run_end += 1
        window = text[start:run_end]
        wlen = len(window)
        if wlen == 0:
            continue

        max_e = policy.allowed_edits_for_length(wlen)
        if max_e > global_max_edits:
            max_e = global_max_edits
        init_row = list(range(wlen + 1))

        def dfs(node: TrieNode, depth: int, prev_row: list[int]) -> None:
            nonlocal total_visits, truncated
            if truncated:
                return
            if node.entry_ids:
                c_allowed = policy.allowed_edits_for_length(depth)
                j_lo = max(1, depth - c_allowed)
                j_hi = min(wlen, depth + c_allowed)
                for j in range(j_lo, j_hi + 1):
                    hard = prev_row[j]
                    if hard > c_allowed:
                        continue
                    allowed = policy.max_allowed_edits(j, depth)
                    if hard > allowed:
                        continue
                    end = start + j
                    q_span = window[:j]
                    for eid in node.entry_ids:
                        key = (start, end, eid)
                        if key in seen:
                            continue
                        entry = index.get_entry(eid)
                        if not index.tier_allowed(
                            entry.source_tier,
                            include_context_phrases=config.include_context_phrases,
                            include_expanded_culinary=config.include_expanded_culinary,
                        ):
                            continue
                        h_exact, w_cost, ops = align_edit_ops(
                            q_span,
                            entry.canonical_term,
                            use_confusion_weights=config.use_confusion_weights,
                            confusion_sub_cost=config.confusion_sub_cost,
                            ordinary_confusion_sub_cost=config.ordinary_confusion_sub_cost,
                        )
                        if h_exact <= allowed:
                            seen.add(key)
                            all_hits.append(
                                RawTrieHit(
                                    entry=entry,
                                    start=start,
                                    end=end,
                                    hard_edits=h_exact,
                                    weighted_edit_cost=w_cost,
                                    edit_ops=ops,
                                )
                            )

            if depth >= wlen + max_e:
                return

            for ch, child in node.children.items():
                total_visits += 1
                if total_visits > config.max_trie_node_visits:
                    truncated = True
                    return
                curr_row = [depth + 1]
                row_min = depth + 1
                for j in range(1, wlen + 1):
                    ins = curr_row[j - 1] + 1
                    dele = prev_row[j] + 1
                    sub = prev_row[j - 1] + (0 if window[j - 1] == ch else 1)
                    val = ins if ins < dele else dele
                    if sub < val:
                        val = sub
                    curr_row.append(val)
                    if val < row_min:
                        row_min = val
                if row_min <= max_e:
                    dfs(child, depth + 1, curr_row)

        dfs(index.root, 0, init_row)

    diag = {
        "trie_node_visits": total_visits,
        "truncated": truncated,
        "raw_hit_count": len(all_hits),
    }
    return all_hits, diag


_NARROW_PITCH_CHARS = frozenset("1lI|・、。.,()（）「」『』ー-‐/／ ")


def search_logit_constrained_trie(
    index: LexiconIndex,
    logp_tv,
    id_to_char: dict[int, str],
    *,
    threshold_prob: float = 0.90,
    confident_margin: float = 3.0,
    topk_uncertain: int = 10,
    skip_prob_threshold: float = 0.70,
    max_skips: int = 1,
    enable_pitch_deletion_rescue: bool = True,
    pitch_gap_ratio: float = 1.5,
    deletion_rescue_margin: float = 3.5,
    deletion_topk: int = 3,
    max_inserts: int = 1,
    max_node_visits: int = 4000,
    include_context_phrases: bool = True,
    include_expanded_culinary: bool = True,
) -> tuple[list[tuple[LexiconEntry, float]], dict[str, object]]:
    """Walk the lexicon Trie constrained directly by per-position CTC top-K logits.

    - Confident positions (peak_prob >= threshold_prob and peak_margin >= confident_margin)
      follow only their top-1 character.
    - Uncertain positions follow up to `topk_uncertain` (default 10) non-blank CTC characters.
    - Low-confidence positions (peak_prob < skip_prob_threshold) may be skipped (<= max_skips).
    - When `enable_pitch_deletion_rescue=True`, estimates line character pitch `P` from confident
      non-narrow inter-peak gaps and allows optional `deletion_topk` insertion branches inside
      wide gaps (>= pitch_gap_ratio * P) that exhibit a blank-logit dip (< deletion_rescue_margin).
    """
    import math
    import torch
    from ..label_normalization import normalize_digits, normalize_parentheses

    T = int(logp_tv.shape[0])
    if T == 0:
        return [], {"trie_node_visits": 0, "truncated": False, "pitch_frames": None, "gap_rescues": 0}

    k_fetch = min(max(topk_uncertain, deletion_topk, 2), max(1, int(logp_tv.shape[1]) - 1))
    p_blk = logp_tv[:, 0].tolist()
    nb_vals, nb_ids = torch.topk(logp_tv[:, 1:], k=k_fetch, dim=-1)
    nb_vals_l = nb_vals.tolist()
    nb_ids_l = nb_ids.tolist()

    # 1. Greedy emitted spans
    spans: list[tuple[int, list[int]]] = []
    prev = 0
    for t in range(T):
        top1_nb = nb_vals_l[t][0]
        cid = (nb_ids_l[t][0] + 1) if top1_nb > p_blk[t] else 0
        if cid != 0:
            if cid == prev and spans:
                spans[-1][1].append(t)
            else:
                spans.append((cid, [t]))
        prev = cid

    def _norm_ch(cid: int) -> str:
        ch = id_to_char.get(cid, "")
        if not ch:
            return ""
        return normalize_digits(normalize_parentheses(ch))

    def _frame_cands(t: int, k: int) -> list[tuple[str, float]]:
        best_by_ch: dict[str, float] = {}
        for idx_i, lp in zip(nb_ids_l[t][:k], nb_vals_l[t][:k]):
            ch = _norm_ch(idx_i + 1)
            if not ch or ch.isspace() or len(ch) != 1:
                continue
            prev_lp = best_by_ch.get(ch)
            if prev_lp is None or lp > prev_lp:
                best_by_ch[ch] = float(lp)
        return sorted(best_by_ch.items(), key=lambda kv: -kv[1])

    positions: list[dict[str, object]] = []
    for cid, frames in spans:
        ch = _norm_ch(cid)
        if not ch or ch.isspace():
            continue
        best_t = max(frames, key=lambda t: nb_vals_l[t][0])
        top1_lp = float(nb_vals_l[best_t][0])
        top2_nb = float(nb_vals_l[best_t][1]) if k_fetch > 1 else float("-inf")
        runner_up = p_blk[best_t] if p_blk[best_t] > top2_nb else top2_nb
        prob = math.exp(top1_lp)
        margin = top1_lp - runner_up
        is_conf = (prob >= threshold_prob and margin >= confident_margin)
        cands = [(ch, top1_lp)] if (is_conf and len(ch) == 1) else _frame_cands(best_t, topk_uncertain)
        if not cands and len(ch) == 1:
            cands = [(ch, top1_lp)]
        positions.append({
            "char": ch,
            "peak_t": best_t,
            "start_t": frames[0],
            "end_t": frames[-1],
            "prob": prob,
            "margin": margin,
            "cands": cands,
            "allow_skip": prob < skip_prob_threshold,
        })

    L = len(positions)
    if L == 0:
        return [], {"trie_node_visits": 0, "truncated": False, "pitch_frames": None, "gap_rescues": 0}

    # 2. Estimate character pitch P from confident non-narrow adjacent peaks
    pitch: float | None = None
    gap_cands: dict[int, list[tuple[str, float]]] = {}
    if enable_pitch_deletion_rescue:
        deltas = []
        for i in range(L - 1):
            a, b = positions[i], positions[i + 1]
            if (
                float(a["prob"]) >= 0.90
                and float(b["prob"]) >= 0.90
                and str(a["char"]) not in _NARROW_PITCH_CHARS
                and str(b["char"]) not in _NARROW_PITCH_CHARS
            ):
                deltas.append(int(b["peak_t"]) - int(a["peak_t"]))
        if len(deltas) >= 3:
            deltas.sort()
            pitch = float(deltas[len(deltas) // 2])

        # Check interior and boundary gaps for wide gap + blank-logit dip
        gap_bounds: list[tuple[int, int, int]] = []
        # Leading gap before position 0
        gap_bounds.append((0, 0, max(0, int(positions[0]["start_t"]) - 1)))
        for i in range(L - 1):
            t_lo = int(positions[i]["end_t"]) + 2  # skip 1-frame glyph tail bleed
            t_hi = int(positions[i + 1]["start_t"]) - 1
            gap_bounds.append((i + 1, t_lo, t_hi))
        # Trailing gap after last position
        gap_bounds.append((L, int(positions[-1]["end_t"]) + 2, T))

        for gap_idx, t_lo, t_hi in gap_bounds:
            if t_hi <= t_lo:
                continue
            if 0 < gap_idx < L:
                span_dt = int(positions[gap_idx]["peak_t"]) - int(positions[gap_idx - 1]["peak_t"])
                min_req = (pitch_gap_ratio * pitch) if pitch is not None else 4.0
                if span_dt < min_req:
                    continue
            else:
                min_edge = (0.8 * pitch) if pitch is not None else 3.0
                if (t_hi - t_lo) < min_edge:
                    continue
            # Find frame with smallest (blank_logp - top1_nonblank_logp)
            best_gap_t = None
            best_gap_diff = deletion_rescue_margin
            for t in range(t_lo, t_hi):
                diff = p_blk[t] - nb_vals_l[t][0]
                if diff < best_gap_diff:
                    best_gap_diff = diff
                    best_gap_t = t
            if best_gap_t is not None:
                gc = _frame_cands(best_gap_t, deletion_topk)
                if gc:
                    gap_cands[gap_idx] = gc

    # 3. Walk Trie constrained strictly by logit candidates
    visits = 0
    truncated = False
    best_by_eid: dict[int, tuple[LexiconEntry, float]] = {}

    def walk(node: TrieNode, pos: int, skips: int, inserts: int, score: float, tried_gap: bool) -> None:
        nonlocal visits, truncated
        if truncated:
            return

        # Optional pitch-guided deletion rescue insertion at gap `pos`
        if not tried_gap and inserts < max_inserts and pos in gap_cands:
            for ch, lp in gap_cands[pos]:
                child = node.children.get(ch)
                if child is None:
                    continue
                visits += 1
                if visits > max_node_visits:
                    truncated = True
                    return
                walk(child, pos, skips, inserts + 1, score + lp, True)

        if pos == L:
            if node.entry_ids:
                for eid in node.entry_ids:
                    entry = index.get_entry(eid)
                    if not index.tier_allowed(
                        entry.source_tier,
                        include_context_phrases=include_context_phrases,
                        include_expanded_culinary=include_expanded_culinary,
                    ):
                        continue
                    prev_hit = best_by_eid.get(eid)
                    if prev_hit is None or score > prev_hit[1]:
                        best_by_eid[eid] = (entry, score)
            return

        p_info = positions[pos]
        # Follow only logit-supported candidate chars that exist in Trie
        for ch, lp in p_info["cands"]:  # type: ignore[union-attr]
            child = node.children.get(ch)
            if child is None:
                continue
            visits += 1
            if visits > max_node_visits:
                truncated = True
                return
            walk(child, pos + 1, skips, inserts, score + lp, False)

        # Optional skip for low-confidence spurious insertion
        if p_info["allow_skip"] and skips < max_skips:
            walk(node, pos + 1, skips + 1, inserts, score - 1.5, False)

    walk(index.root, 0, 0, 0, 0.0, False)
    hits = sorted(best_by_eid.values(), key=lambda x: (-x[1], x[0].canonical_term))
    diag: dict[str, object] = {
        "trie_node_visits": visits,
        "truncated": truncated,
        "pitch_frames": pitch,
        "gap_rescues": len(gap_cands),
        "raw_hit_count": len(hits),
    }
    return hits, diag
