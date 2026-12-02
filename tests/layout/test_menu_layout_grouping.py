"""Unit tests for tilt-invariant menu item/section grouping, 3-layer storage, and CTC fuzzy recovery."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from src.layout import (
    ConfirmedLayoutStore,
    RegionInput,
    ctc_forward_logprob,
    ensure_term_categories_schema,
    group_menu_page,
    load_term_categories_map,
    rescore_fuzzy_candidates,
    upsert_term_categories,
)


def _rect(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _rotate_poly(poly: list[list[float]], deg: float, cx: float = 300.0, cy: float = 300.0) -> list[list[float]]:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    out = []
    for x, y in poly:
        dx, dy = x - cx, y - cy
        out.append([cx + dx * c - dy * s, cy + dx * s + dy * c])
    return out


def test_two_column_horizontal_global_bipartite_no_crossing() -> None:
    regions = [
        # Left column
        RegionInput("h1", _rect(40, 20, 140, 56), 0, "焼き物"),
        RegionInput("d1", _rect(40, 80, 180, 104), 0, "もも塩"),
        RegionInput("p1", _rect(220, 80, 280, 104), 0, "180円"),
        RegionInput("d2", _rect(40, 120, 180, 144), 0, "つくね"),
        RegionInput("p2", _rect(220, 120, 280, 144), 0, "220円"),
        # Right column (close to p1/p2 horizontally, must NOT steal p1/p2!)
        RegionInput("h2", _rect(320, 20, 420, 56), 0, "日本酒"),
        RegionInput("d3", _rect(320, 80, 460, 104), 0, "獺祭"),
        RegionInput("p3", _rect(500, 80, 560, 104), 0, "880円"),
    ]
    res = group_menu_page(regions, page_id="page_2col")
    assert len(res.item_groups) == 3
    by_name = {g.name_ids[0]: g for g in res.item_groups}
    assert by_name["d1"].price_ids == ["p1"]
    assert by_name["d2"].price_ids == ["p2"]
    assert by_name["d3"].price_ids == ["p3"]

    sec_by_id = {s.section_id: s for s in res.sections}
    assert sec_by_id[by_name["d1"].section_id].category == "yakitori_grill"
    assert sec_by_id[by_name["d3"].section_id].category == "alcohol_sake_shochu"


def test_multi_tier_prices_and_description_attachment() -> None:
    regions = [
        RegionInput("d1", _rect(40, 80, 180, 104), 0, "うな重"),
        RegionInput("desc1", _rect(40, 110, 200, 126), 0, "肝吸い・お新香付"),  # 16px < 0.8*24px
        RegionInput("t1", _rect(210, 82, 234, 102), 0, "並"),
        RegionInput("p1", _rect(240, 80, 310, 104), 0, "2,800円"),
        RegionInput("t2", _rect(330, 82, 354, 102), 0, "上"),
        RegionInput("p2", _rect(360, 80, 430, 104), 0, "3,600円"),
    ]
    res = group_menu_page(regions, page_id="page_tiers")
    assert len(res.item_groups) == 1
    g = res.item_groups[0]
    assert g.name_ids == ["d1"]
    assert g.desc_ids == ["desc1"]
    assert set(g.price_ids) == {"p1", "p2"}
    assert g.tier_map == {"p1": "並", "p2": "上"}
    assert res.region_roles["desc1"].role == "description"


def test_vertical_tanzaku_and_15deg_tilt_invariance() -> None:
    base_regions = [
        RegionInput("v_d1", _rect(400, 50, 428, 210), 1, "生ビール"),
        RegionInput("v_p1", _rect(400, 235, 428, 305), 1, "580円"),
        RegionInput("v_d2", _rect(320, 50, 348, 210), 1, "ハイボール"),
        RegionInput("v_p2", _rect(320, 235, 348, 305), 1, "480円"),
    ]
    tilted = [
        RegionInput(r.crop_id, _rotate_poly(r.polygon, 15.0), r.orientation_flag, r.text)
        for r in base_regions
    ]
    res = group_menu_page(
        tilted,
        page_id="page_v_tilt15",
        term_categories={"生ビール": ["alcohol_beer_cocktail"], "ハイボール": ["alcohol_beer_cocktail"]},
    )
    assert abs(res.provenance["page_tilt_deg"] - 15.0) < 1.5
    by_name = {g.name_ids[0]: g for g in res.item_groups}
    assert by_name["v_d1"].price_ids == ["v_p1"]
    assert by_name["v_d2"].price_ids == ["v_p2"]
    assert res.sections[0].category == "alcohol_beer_cocktail"
    assert res.sections[0].source == "term_category_vote"


def test_confirmed_layout_store_and_term_categories_db(tmp_path: Path) -> None:
    db_p = tmp_path / "menu_test.db"
    ensure_term_categories_schema(db_p)
    upsert_term_categories(
        db_p,
        [
            ("獺祭", "alcohol_sake_shochu", 0.98, "vlm_train"),
            ("鮭ハラス焼き", "yakitori_grill", 0.92, "vlm_train"),
            ("鮭ハラス焼き", "sashimi_seafood", 0.75, "vlm_train"),
        ],
    )
    cat_map = load_term_categories_map(db_p)
    assert cat_map["獺祭"] == ["alcohol_sake_shochu"]
    assert cat_map["鮭ハラス焼き"] == ["yakitori_grill", "sashimi_seafood"]

    store = ConfirmedLayoutStore(tmp_path / "confirmed.json", tmp_path / "audit.jsonl")
    store.save_page_confirmation(
        page_id="p_001",
        split="train",
        confirmed_items=[{"item_id": "item_001", "name_ids": ["c1"], "price_ids": ["c2"]}],
        confirmed_sections=[{"section_id": "sec_01", "category": "alcohol_sake_shochu"}],
        confirmed_texts={"c1": {"text": "獺祭", "confirmation_source": "visual_typed"}},
    )
    loaded = store.load_all()
    assert "p_001" in loaded["pages"]
    assert (tmp_path / "audit.jsonl").read_text(encoding="utf-8").strip()

    with pytest.raises(ValueError, match="confirmation_source"):
        store.save_page_confirmation(
            page_id="p_002",
            split="train",
            confirmed_items=[],
            confirmed_sections=[],
            confirmed_texts={"c1": {"text": "獺祭", "confirmation_source": "unverified_auto"}},
        )


def test_ctc_forward_fuzzy_rescoring_prefers_visually_supported_candidate() -> None:
    # Vocab: 0=blank, 1=ブ, 2=プ, 3=ラ, 4=ウ, 5=ン, 6=シ
    c2i = {"ブ": 1, "プ": 2, "ラ": 3, "ウ": 4, "ン": 5, "シ": 6}
    T, C = 8, 7
    logits = np.full((T, C), -8.0, dtype=np.float64)
    # Frame 0-1: slightly favors プ(2) over ブ(1), but ブ(1) is a very close #2!
    logits[0, 2] = 2.0
    logits[0, 1] = 1.6
    logits[1, 0] = 2.0
    # Frame 2-3: ラ(3)
    logits[2, 3] = 3.0
    logits[3, 0] = 2.0
    # Frame 4-5: ウ(4)
    logits[4, 4] = 3.0
    logits[5, 0] = 2.0
    # Frame 6-7: ン(5) (シ(6) is strongly ruled out at -8.0)
    logits[6, 5] = 3.0
    logits[7, 0] = 2.0

    # Log-softmax
    m = logits.max(axis=1, keepdims=True)
    logp = logits - m - np.log(np.exp(logits - m).sum(axis=1, keepdims=True))

    lp_greedy = ctc_forward_logprob(logp, [2, 3, 4, 5])
    lp_bu = ctc_forward_logprob(logp, [1, 3, 4, 5])
    lp_shi = ctc_forward_logprob(logp, [2, 3, 4, 6])
    assert lp_bu > lp_shi + 8.0
    assert abs(lp_greedy - lp_bu) < 1.0

    sugs = rescore_fuzzy_candidates(
        greedy_text="プラウン",
        logp_tc=logp,
        char_to_id=c2i,
        lexicon_terms=["ブラウン", "プラウシ", "プシウン"],
        ctc_nll_margin=2.0,
    )
    assert len(sugs) == 1
    assert sugs[0].term == "ブラウン"
    assert sugs[0].auto_replace_allowed is False
