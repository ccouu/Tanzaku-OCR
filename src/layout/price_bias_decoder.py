"""Safe, digit-neutral Layout-Inferred Price-Column Decoding Bias.

Only activates on crops with strong geometric price-column consensus (>=2 collinear
verified price neighbors in deskewed space) and enforces:
  1. Visual confidence skip (preserves confident non-price text in the price column)
  2. Non-numeric price-column allowlist (時価, 無料, 売切, 品切, 各)
  3. Strictly digit-neutral uniform logit bonus across the price alphabet
  4. Exact CTC-forward visual NLL drop ceiling (<= 1.40 nats)
  5. Strict valid-price grammar check on the biased output
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any

import numpy as np
import torch

from src.layout.contextual_bias_decoder import _visual_uncertainty_stats
from src.layout.ctc_fuzzy_recovery import ctc_forward_logprob
from src.layout.item_grouping import (
    _apply_virtual_deskew,
    _build_box_geom,
    _estimate_page_angle_rad,
)
from src.layout.schema import LayoutSuggestionPage, RegionInput

ASCII_DIGITS = set("0123456789０１２３４５６７８９")
KANJI_DIGITS = set("〇一二三四五六七八九十百千万")
CURRENCY_AND_PUNCT = set("¥￥$円,，.()（）~〜/+税込抜")
PRICE_COLUMN_ALLOWLIST: frozenset[str] = frozenset({
    "時価", "無料", "売切", "品切", "売り切れ", "品切れ", "各", "並", "上", "特上",
})

VALID_PRICE_OUT_RE = re.compile(
    r"^(?:税込|税抜)?\s*(?:[¥￥$]\s*)?[0-9０-９]{1,3}(?:[,，][0-9０-９]{3})*(?:\.[0-9]{1,2})?(?:\s*(?:円|税込|税抜|\(税込\)|\(税抜\)|〜|~))?$"
    r"|^(?:税込|税抜)?\s*[〇一二三四五六七八九十百千万]{2,6}\s*円?$"
    r"|^\(\s*(?:税込|税抜)?\s*[¥￥$]?\s*[0-9０-９,，]+\s*円?\s*\)$"
)


@dataclass(frozen=True)
class PriceColumnPrior:
    crop_id: str
    collinear_price_count: int
    yen_prefix_frac: float
    en_suffix_frac: float
    kanji_num_frac: float


@dataclass(frozen=True)
class PriceBiasConfig:
    visual_conf_gate: float = 0.90
    min_margin_gate: float = 2.0
    alphabet_bonus: float = 1.10
    format_hint_bonus: float = 0.30
    max_visual_nll_drop: float = 1.40
    min_collinear_prices: int = 2


@dataclass
class PriceDecodeResult:
    unbiased_text: str
    biased_text: str
    bias_applied: bool
    bias_reason: str
    visual_nll_delta: float = 0.0
    mean_peak_prob: float = 1.0
    min_margin: float = 10.0


def detect_price_column_candidates(
    regions: list[RegionInput],
    layout: LayoutSuggestionPage,
    *,
    min_collinear_prices: int = 2,
) -> dict[str, PriceColumnPrior]:
    """Identify non-price crops that sit collinearly along an established price rail."""
    boxes = [_build_box_geom(r) for r in regions]
    theta = _estimate_page_angle_rad(boxes)
    _apply_virtual_deskew(boxes, theta)

    price_boxes = [b for b in boxes if layout.region_roles.get(b.inp.crop_id) and layout.region_roles[b.inp.crop_id].role == "price"]
    if len(price_boxes) < min_collinear_prices:
        return {}

    priors: dict[str, PriceColumnPrior] = {}
    for b in boxes:
        cid = b.inp.crop_id
        role = layout.region_roles.get(cid)
        if role is None or role.role in ("price", "heading"):
            continue
        s = max(4.0, b.short_side)
        aligned = []
        for pb in price_boxes:
            if b.ori == 0:
                # Horizontal menu: price column shares right-edge or center-x in deskewed space
                if abs(b.dx1 - pb.dx1) <= 0.85 * s or abs(b.dcx - pb.dcx) <= 0.85 * s:
                    aligned.append(pb)
            else:
                # Vertical menu: price row shares bottom-edge or center-y in deskewed space
                if abs(b.dy1 - pb.dy1) <= 0.85 * s or abs(b.dcy - pb.dcy) <= 0.85 * s:
                    aligned.append(pb)
        if len(aligned) >= min_collinear_prices:
            n = len(aligned)
            yen_f = sum(1 for pb in aligned if any(c in pb.inp.text for c in ("¥", "￥", "$"))) / n
            en_f = sum(1 for pb in aligned if "円" in pb.inp.text) / n
            kanji_f = sum(1 for pb in aligned if any(c in KANJI_DIGITS for c in pb.inp.text)) / n
            priors[cid] = PriceColumnPrior(
                crop_id=cid,
                collinear_price_count=n,
                yen_prefix_frac=round(yen_f, 3),
                en_suffix_frac=round(en_f, 3),
                kanji_num_frac=round(kanji_f, 3),
            )
    return priors


def _greedy_decode_np(logp_np: np.ndarray, id_to_char: dict[int, str]) -> str:
    ids = logp_np.argmax(axis=-1).tolist()
    out: list[str] = []
    prev = 0
    for idx in ids:
        if idx != 0 and idx != prev:
            out.append(id_to_char.get(idx, ""))
        prev = idx
    return "".join(out)


def decode_with_price_bias(
    logp_tv: torch.Tensor,
    id_to_char: dict[int, str],
    char_to_id: dict[str, int],
    *,
    prior: PriceColumnPrior | None = None,
    use_kanji_numerals: bool = False,
    cfg: PriceBiasConfig | None = None,
) -> PriceDecodeResult:
    """Apply safe, digit-neutral price-alphabet bias to an ambiguous price-column crop."""
    pcfg = cfg or PriceBiasConfig()
    logp_np = logp_tv.detach().cpu().float().numpy()
    unbiased_txt = _greedy_decode_np(logp_np, id_to_char).strip()
    mean_p, min_m = _visual_uncertainty_stats(logp_np)

    # Guard 1: Already a clean valid price
    if unbiased_txt and VALID_PRICE_OUT_RE.match(unbiased_txt):
        return PriceDecodeResult(unbiased_txt, unbiased_txt, False, "already_valid_price", 0.0, mean_p, min_m)

    # Guard 2: Non-numeric price-column allowlist (時価, 売切, 無料, etc.)
    if unbiased_txt in PRICE_COLUMN_ALLOWLIST:
        return PriceDecodeResult(unbiased_txt, unbiased_txt, False, "price_column_allowlist", 0.0, mean_p, min_m)

    # Guard 3: Visual confidence skip (protects confident non-price text like おすすめ)
    if mean_p >= pcfg.visual_conf_gate and min_m >= pcfg.min_margin_gate:
        return PriceDecodeResult(unbiased_txt, unbiased_txt, False, "visual_confident_skip", 0.0, mean_p, min_m)

    # Build strictly digit-neutral uniform bonus vector
    include_kanji = use_kanji_numerals or (prior is not None and prior.kanji_num_frac >= 0.30)
    allowed_chars = set(ASCII_DIGITS) | set(CURRENCY_AND_PUNCT)
    if include_kanji:
        allowed_chars |= KANJI_DIGITS

    biased_lp = logp_np.copy()
    for ch in allowed_chars:
        cid = char_to_id.get(ch)
        if cid is not None and 0 < cid < biased_lp.shape[1]:
            biased_lp[:, cid] += pcfg.alphabet_bonus

    # Soft neighbor-format boundary hint (only when >=80% of column neighbors share format)
    if prior is not None:
        if prior.yen_prefix_frac >= 0.80:
            for ch in ("¥", "￥", "$"):
                cid = char_to_id.get(ch)
                if cid is not None and 0 < cid < biased_lp.shape[1]:
                    biased_lp[: max(1, biased_lp.shape[0] // 3), cid] += pcfg.format_hint_bonus
        if prior.en_suffix_frac >= 0.80:
            cid = char_to_id.get("円")
            if cid is not None and 0 < cid < biased_lp.shape[1]:
                biased_lp[max(0, (2 * biased_lp.shape[0]) // 3) :, cid] += pcfg.format_hint_bonus

    biased_txt = _greedy_decode_np(biased_lp, id_to_char).strip()
    if biased_txt == unbiased_txt:
        return PriceDecodeResult(unbiased_txt, unbiased_txt, False, "unchanged", 0.0, mean_p, min_m)

    # Guard 4: Strict valid-price grammar check
    if not VALID_PRICE_OUT_RE.match(biased_txt):
        return PriceDecodeResult(unbiased_txt, unbiased_txt, False, "invalid_price_grammar_reject", 0.0, mean_p, min_m)

    # Guard 5: Exact CTC-forward visual NLL drop ceiling on ORIGINAL unbiased logp_np
    unb_ids = [char_to_id[c] for c in unbiased_txt if c in char_to_id]
    bia_ids = [char_to_id[c] for c in biased_txt if c in char_to_id]
    if len(unb_ids) != len(unbiased_txt) or len(bia_ids) != len(biased_txt):
        return PriceDecodeResult(unbiased_txt, unbiased_txt, False, "oov_reject", 0.0, mean_p, min_m)

    lp_unb = ctc_forward_logprob(logp_np, unb_ids)
    lp_bia = ctc_forward_logprob(logp_np, bia_ids)
    nll_drop = float(lp_unb - lp_bia)
    if nll_drop > pcfg.max_visual_nll_drop:
        return PriceDecodeResult(
            unbiased_txt, unbiased_txt, False,
            f"visual_nll_guard_reject({nll_drop:.2f})",
            round(nll_drop, 4), mean_p, min_m,
        )

    return PriceDecodeResult(
        unbiased_txt, biased_txt, True,
        "price_bias_applied",
        round(nll_drop, 4), mean_p, min_m,
    )
