"""Unit tests for uncertainty-gated, visually bounded category-conditioned decoding bias."""
from __future__ import annotations

import numpy as np
import torch

from src.layout.contextual_bias_decoder import (
    CategoryPrefixTrie,
    ContextualBiasConfig,
    decode_with_category_bias,
)
from src.recognition.char_lm_beam import DecodeConfig, ImmutableCharNGramLM


def _make_logp(seq_top1_top2: list[tuple[int, float, int | None, float]], num_classes: int) -> torch.Tensor:
    rows = []
    for c1, v1, c2, v2 in seq_top1_top2:
        r = np.full(num_classes, -10.0, dtype=np.float32)
        r[c1] = v1
        if c2 is not None:
            r[c2] = v2
        m = float(r.max())
        r = r - m - float(np.log(np.exp(r - m).sum()))
        rows.append(r)
        # Interleave blank frame
        b = np.full(num_classes, -10.0, dtype=np.float32)
        b[0] = 4.0
        mb = float(b.max())
        b = b - mb - float(np.log(np.exp(b - mb).sum()))
        rows.append(b)
    return torch.from_numpy(np.stack(rows, axis=0))


def test_category_bias_repairs_ambiguous_in_category_term() -> None:
    # Vocab: 1=獺, 2=頼, 3=祭, 4=純, 5=米
    c2i = {"獺": 1, "頼": 2, "祭": 3, "純": 4, "米": 5}
    i2c = {v: k for k, v in c2i.items()}
    lm = ImmutableCharNGramLM.from_weighted_strings([("頼祭純米", 1), ("獺祭純米", 1)], c2i)
    cfg = DecodeConfig(mode="beam4g_dn", alpha_lm=0.30, beam_width=5, topk_t=6, digit_neutral=True, routing="r1_short_greedy")
    trie = CategoryPrefixTrie("alcohol_sake_shochu", ["獺祭", "獺祭純米"])

    # Frame 0 is genuinely ambiguous: 頼(2) slightly ahead of 獺(1) by 0.25 logit!
    logp = _make_logp([(2, 2.0, 1, 1.75), (3, 4.0, None, 0.0), (4, 4.0, None, 0.0), (5, 4.0, None, 0.0)], 6)
    res = decode_with_category_bias(logp, i2c, c2i, cfg, lm, trie)
    assert res.unbiased_charlm_text == "頼祭純米"
    assert res.bias_applied is True
    assert res.biased_text == "獺祭純米"
    assert "獺祭純米" in res.matched_category_terms


def test_visual_confidence_gate_skips_confident_crop() -> None:
    c2i = {"獺": 1, "頼": 2, "祭": 3, "純": 4, "米": 5}
    i2c = {v: k for k, v in c2i.items()}
    lm = ImmutableCharNGramLM.from_weighted_strings([("頼祭純米", 1), ("獺祭純米", 1)], c2i)
    cfg = DecodeConfig(mode="beam4g_dn", alpha_lm=0.30, beam_width=5, topk_t=6, digit_neutral=True, routing="r1_short_greedy")
    trie = CategoryPrefixTrie("alcohol_sake_shochu", ["獺祭純米"])

    # Crystal clear visual frames (margin = 5.0 >> 2.0, prob > 0.99)
    logp = _make_logp([(2, 5.0, 1, 0.0), (3, 5.0, None, 0.0), (4, 5.0, None, 0.0), (5, 5.0, None, 0.0)], 6)
    res = decode_with_category_bias(logp, i2c, c2i, cfg, lm, trie)
    assert res.bias_applied is False
    assert res.bias_reason == "visual_confident_skip"
    assert res.biased_text == "頼祭純米"


def test_short_and_price_guards_never_bias() -> None:
    c2i = {"1": 1, "2": 2, "8": 3, "0": 4, "円": 5, "獺": 6, "祭": 7}
    i2c = {v: k for k, v in c2i.items()}
    lm = ImmutableCharNGramLM.from_weighted_strings([("獺祭", 5)], c2i)
    cfg = DecodeConfig(mode="beam4g_dn", alpha_lm=0.30, beam_width=5, topk_t=6, digit_neutral=True, routing="r1_short_greedy")
    trie = CategoryPrefixTrie("alcohol_sake_shochu", ["獺祭", "1280円"])

    # 1. Price crop
    logp_price = _make_logp([(1, 1.5, 2, 1.4), (2, 1.5, 1, 1.4), (3, 1.5, 4, 1.4), (4, 1.5, 3, 1.4), (5, 2.0, None, 0.0)], 8)
    r_p = decode_with_category_bias(logp_price, i2c, c2i, cfg, lm, trie)
    assert r_p.bias_applied is False
    assert r_p.bias_reason == "numeric_price_guard"

    # 2. Short <=2 char crop
    logp_short = _make_logp([(6, 1.5, 7, 1.4), (7, 1.5, 6, 1.4)], 8)
    r_s = decode_with_category_bias(logp_short, i2c, c2i, cfg, lm, trie)
    assert r_s.bias_applied is False
    assert r_s.bias_reason == "short_string_guard"
