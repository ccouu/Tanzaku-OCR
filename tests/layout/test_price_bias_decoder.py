"""Unit tests for safe, digit-neutral layout-inferred price-column decoding bias."""
from __future__ import annotations

import numpy as np
import torch

from src.layout import (
    PriceBiasConfig,
    PriceColumnPrior,
    RegionInput,
    decode_with_price_bias,
    detect_price_column_candidates,
    group_menu_page,
)


def _rect(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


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
        b = np.full(num_classes, -10.0, dtype=np.float32)
        b[0] = 4.0
        mb = float(b.max())
        b = b - mb - float(np.log(np.exp(b - mb).sum()))
        rows.append(b)
    return torch.from_numpy(np.stack(rows, axis=0))


def test_price_column_detection_and_repair_B80_to_880_yen() -> None:
    regions = [
        RegionInput("d1", _rect(40, 40, 160, 64), 0, "もも塩"),
        RegionInput("p1", _rect(220, 40, 280, 64), 0, "580円"),
        RegionInput("d2", _rect(40, 80, 160, 104), 0, "つくね"),
        RegionInput("p2", _rect(220, 80, 280, 104), 0, "620円"),
        RegionInput("d3", _rect(40, 120, 160, 144), 0, "手羽先"),
        RegionInput("p3_bad", _rect(220, 120, 280, 144), 0, "B80日"),  # garbled price in price rail!
        RegionInput("d4", _rect(40, 160, 160, 184), 0, "ねぎま"),
        RegionInput("p4", _rect(220, 160, 280, 184), 0, "750円"),
    ]
    layout = group_menu_page(regions, page_id="price_col_test")
    priors = detect_price_column_candidates(regions, layout, min_collinear_prices=2)
    assert "p3_bad" in priors
    assert priors["p3_bad"].collinear_price_count == 3
    assert priors["p3_bad"].en_suffix_frac == 1.0

    # Vocab: 1=B, 2=8, 3=0, 4=日, 5=円
    c2i = {"B": 1, "8": 2, "0": 3, "日": 4, "円": 5}
    i2c = {v: k for k, v in c2i.items()}
    # Ambiguous B(1) vs 8(2) and 日(4) vs 円(5)
    logp = _make_logp([(1, 2.0, 2, 1.5), (2, 4.0, None, 0.0), (3, 4.0, None, 0.0), (4, 2.0, 5, 1.4)], 6)
    res = decode_with_price_bias(logp, i2c, c2i, prior=priors["p3_bad"])
    assert res.unbiased_text == "B80日"
    assert res.bias_applied is True
    assert res.biased_text == "880円"


def test_kanji_price_repair_and_allowlist_protection() -> None:
    # 1. Kanji numeral repair: 穴五〇 -> 六五〇
    c2i = {"穴": 1, "六": 2, "五": 3, "〇": 4, "時": 5, "価": 6}
    i2c = {v: k for k, v in c2i.items()}
    logp_k = _make_logp([(1, 2.0, 2, 1.4), (3, 4.0, None, 0.0), (4, 4.0, None, 0.0)], 7)
    prior_k = PriceColumnPrior("p_k", 3, 0.0, 0.0, 1.0)
    res_k = decode_with_price_bias(logp_k, i2c, c2i, prior=prior_k)
    assert res_k.bias_applied is True
    assert res_k.biased_text == "六五〇"

    # 2. Allowlist word 時価 must NEVER be converted to digits even if ambiguous
    logp_jika = _make_logp([(5, 2.0, 2, 1.6), (6, 2.0, 3, 1.6)], 7)
    res_j = decode_with_price_bias(logp_jika, i2c, c2i, prior=prior_k)
    assert res_j.bias_applied is False
    assert res_j.bias_reason == "price_column_allowlist"
    assert res_j.biased_text == "時価"


def test_confident_non_price_and_visual_nll_guard_block_hallucinations() -> None:
    c2i = {"お": 1, "す": 2, "め": 3, "8": 4, "0": 5, "円": 6}
    i2c = {v: k for k, v in c2i.items()}
    # Confident おすすめ in price column -> skipped by visual_confident_skip
    logp_conf = _make_logp([(1, 5.0, 4, 0.0), (2, 5.0, 5, 0.0), (2, 5.0, 5, 0.0), (3, 5.0, 6, 0.0)], 7)
    res_c = decode_with_price_bias(logp_conf, i2c, c2i, cfg=PriceBiasConfig())
    assert res_c.bias_applied is False
    assert res_c.bias_reason == "visual_confident_skip"
    assert res_c.biased_text == "おすすめ"
