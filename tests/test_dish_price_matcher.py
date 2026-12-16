"""Unit tests for the enhanced Dish-to-Price Matching Engine (src.layout.dish_price_matcher)."""
from __future__ import annotations

import pytest

from src.layout.dish_price_matcher import (
    extract_inline_prices,
    match_dishes_and_prices,
    parse_kanji_number,
    parse_standalone_price,
)
from src.layout.schema import RegionInput


def _rect(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def test_kanji_number_parser() -> None:
    assert parse_kanji_number("七八〇") == 780
    assert parse_kanji_number("一、二〇〇") == 1200
    assert parse_kanji_number("七百八十") == 780
    assert parse_kanji_number("千二百") == 1200


def test_standalone_price_variants() -> None:
    assert parse_standalone_price("680円")[0].value_yen == 680
    assert parse_standalone_price("¥1,280")[0].value_yen == 1280
    assert parse_standalone_price("五八〇円")[0].value_yen == 580
    assert parse_standalone_price("時価")[0].is_market_price is True
    p_tier = parse_standalone_price("グラス 600円")[0]
    assert p_tier.value_yen == 600 and p_tier.tier_label == "グラス"
    p_dual = parse_standalone_price("小480 / 大680")
    assert len(p_dual) == 2 and p_dual[0].value_yen == 480 and p_dual[1].value_yen == 680
    p_tax = parse_standalone_price("680円(税込748円)")[0]
    assert p_tax.value_yen == 680 and p_tax.tax_included_yen == 748
    # Bare 2-digit numbers < 80 should NOT be treated as prices
    assert parse_standalone_price("12") == []


def test_inline_price_extraction_and_unit_guards() -> None:
    clean, ps = extract_inline_prices("生ビール 550円")
    assert clean == "生ビール" and len(ps) == 1 and ps[0].value_yen == 550

    clean, ps = extract_inline_prices("枝豆480")
    assert clean == "枝豆" and len(ps) == 1 and ps[0].value_yen == 480

    clean, ps = extract_inline_prices("刺身盛り合わせ 1,280円(税込1,408円)")
    assert clean == "刺身盛り合わせ" and ps[0].value_yen == 1280 and ps[0].tax_included_yen == 1408

    clean, ps = extract_inline_prices("鯛西京焼き七八〇円")
    assert clean == "鯛西京焼き" and ps[0].value_yen == 780

    clean, ps = extract_inline_prices("本日の鮮魚 時価")
    assert clean == "本日の鮮魚" and ps[0].is_market_price is True

    # Multi-tier inline
    clean, ps = extract_inline_prices("生ビール 小480円 大680円")
    assert clean == "生ビール" and [p.value_yen for p in ps] == [480, 680]

    # Unit guards: counts/weights/volumes must NOT be extracted as prices!
    for non_price in ("刺身3種盛り", "焼き鳥5本", "サーロイン300g", "日本酒180ml", "No.100"):
        c, p = extract_inline_prices(non_price)
        assert p == [], f"Should not extract price from {non_price}: got {p}"


def test_vertical_dish_followed_by_horizontal_price() -> None:
    """Case 1: Vertical dish (ori=1) followed directly below by HORIZONTAL price (ori=0)."""
    regions = [
        # Column 1 (right): vertical dish `鯛西京焼き`, horizontal price `¥1,280` right under it
        RegionInput(crop_id="d1", text="鯛西京焼き", polygon=_rect(300, 100, 340, 300), orientation_flag=1),
        RegionInput(crop_id="p1", text="¥1,280", polygon=_rect(285, 315, 355, 340), orientation_flag=0),
        # Column 2 (left): vertical dish `アジフライ`, horizontal price `680円` right under it
        RegionInput(crop_id="d2", text="アジフライ", polygon=_rect(200, 100, 240, 300), orientation_flag=1),
        RegionInput(crop_id="p2", text="680円", polygon=_rect(190, 315, 250, 338), orientation_flag=0),
    ]
    res = match_dishes_and_prices(regions, page_id="test_vh")
    by_dish = {it.clean_dish_text: it for it in res.items}
    assert by_dish["鯛西京焼き"].prices[0]["value_yen"] == 1280
    assert by_dish["鯛西京焼き"].match_modes == ["v_below_h_price"]
    assert by_dish["アジフライ"].prices[0]["value_yen"] == 680
    assert by_dish["アジフライ"].match_modes == ["v_below_h_price"]
    assert res.unmatched_price_ids == []


def test_inline_price_does_not_steal_neighbor_price() -> None:
    """Case 2: Dish with embedded price must keep its inline price and not steal neighbor's price."""
    regions = [
        RegionInput(crop_id="d1", text="生ビール 550円", polygon=_rect(50, 100, 240, 130), orientation_flag=0),
        RegionInput(crop_id="d2", text="ハイボール", polygon=_rect(50, 150, 180, 180), orientation_flag=0),
        RegionInput(crop_id="p2", text="480円", polygon=_rect(300, 150, 360, 180), orientation_flag=0),
    ]
    res = match_dishes_and_prices(regions, page_id="test_inline")
    by_dish = {it.clean_dish_text: it for it in res.items}
    assert by_dish["生ビール"].match_modes == ["inline"]
    assert by_dish["生ビール"].prices[0]["value_yen"] == 550
    assert by_dish["ハイボール"].match_modes == ["h_right"]
    assert by_dish["ハイボール"].prices[0]["value_yen"] == 480


def test_tax_pair_fusion_prevents_misassignment() -> None:
    """Case 3: `680` + `(748)` fused into 1 cluster so unpriced neighbor doesn't steal `(748)`."""
    regions = [
        RegionInput(crop_id="d1", text="鶏の唐揚げ", polygon=_rect(50, 100, 200, 130), orientation_flag=0),
        RegionInput(crop_id="p1_base", text="680円", polygon=_rect(300, 100, 360, 130), orientation_flag=0),
        RegionInput(crop_id="p1_tax", text="(税込748円)", polygon=_rect(368, 102, 460, 128), orientation_flag=0),
        RegionInput(crop_id="d2", text="本日のおすすめ", polygon=_rect(50, 145, 220, 175), orientation_flag=0),
    ]
    res = match_dishes_and_prices(regions, page_id="test_tax")
    assert len(res.tax_pairs) == 1
    by_dish = {it.clean_dish_text: it for it in res.items}
    assert by_dish["鶏の唐揚げ"].prices[0]["value_yen"] == 680
    assert by_dish["鶏の唐揚げ"].prices[0]["tax_included_yen"] == 748
    assert "tax_pair_fused" in by_dish["鶏の唐揚げ"].flags
    assert by_dish["本日のおすすめ"].prices == []


def test_uniform_section_price_propagation() -> None:
    """Case 4: `全品380円` header propagates to unpriced dishes in that section."""
    regions = [
        RegionInput(crop_id="h1", text="全品380円", polygon=_rect(50, 50, 220, 90), orientation_flag=0),
        RegionInput(crop_id="d1", text="冷奴", polygon=_rect(50, 120, 140, 148), orientation_flag=0),
        RegionInput(crop_id="d2", text="枝豆", polygon=_rect(50, 165, 140, 193), orientation_flag=0),
    ]
    res = match_dishes_and_prices(regions, page_id="test_uniform")
    by_dish = {it.clean_dish_text: it for it in res.items}
    assert by_dish["冷奴"].prices[0]["value_yen"] == 380
    assert by_dish["冷奴"].match_modes == ["section_uniform"]
    assert by_dish["枝豆"].prices[0]["value_yen"] == 380


def test_wide_gap_aligned_price_column() -> None:
    """Case 7: Short dish names with wide gap (>18*s) to an aligned price column."""
    regions = []
    for idx, (name, price) in enumerate([("枝豆", "380円"), ("冷奴", "350円"), ("漬物", "400円"), ("ポテト", "450円")]):
        y0 = 100 + idx * 50
        regions.append(RegionInput(crop_id=f"d{idx}", text=name, polygon=_rect(40, y0, 100, y0 + 24), orientation_flag=0))
        # Gap = 620 - 100 = 520px = 21.7 * s (> 18*s, <= 28*s with aligned col!)
        regions.append(RegionInput(crop_id=f"p{idx}", text=price, polygon=_rect(620, y0, 680, y0 + 24), orientation_flag=0))
    res = match_dishes_and_prices(regions, page_id="test_aligned_col")
    assert len(res.aligned_price_cols) == 1
    assert res.stats["matched_dishes"] == 4
    assert res.unmatched_price_ids == []


def test_trailing_dash_prices_and_vertical_sibling_guard() -> None:
    """Trailing dash (`¥700-`, `150-`) parsed as price; top-aligned vertical siblings NOT merged."""
    assert parse_standalone_price("¥700-")[0].value_yen == 700
    assert parse_standalone_price("¥1,200-")[0].value_yen == 1200
    assert parse_standalone_price("150-")[0].value_yen == 150

    regions = [
        RegionInput(crop_id="v_right", text="ちゃぽちゃぽ枝豆", polygon=_rect(616, 328, 665, 607), orientation_flag=1),
        RegionInput(crop_id="v_left", text="磯辺ちくわ焼き 450", polygon=_rect(583, 328, 621, 545), orientation_flag=1),
    ]
    res = match_dishes_and_prices(regions, page_id="test_v_sibling")
    assert len(res.items) == 2
    by_dish = {it.clean_dish_text: it for it in res.items}
    assert "ちゃぽちゃぽ枝豆" in by_dish and by_dish["ちゃぽちゃぽ枝豆"].prices == []
    assert "磯辺ちくわ焼き" in by_dish and by_dish["磯辺ちくわ焼き"].prices[0]["value_yen"] == 450


def test_multi_price_box_splitter_assigns_to_multiple_dishes() -> None:
    """Fused horizontal price box (`500 500 450`) splits into 3 sub-boxes and matches 3 vertical dishes."""
    regions = [
        RegionInput(crop_id="d1", text="サーモン正油麹和え", polygon=_rect(575, 55, 608, 245), orientation_flag=1),
        RegionInput(crop_id="d2", text="にしんのなめろう", polygon=_rect(612, 55, 645, 245), orientation_flag=1),
        RegionInput(crop_id="d3", text="カレイの縁側ユッケ", polygon=_rect(649, 55, 682, 245), orientation_flag=1),
        # One fused horizontal box covering all 3 prices below the 3 vertical dishes
        RegionInput(crop_id="p_fused", text="500 500 450", polygon=_rect(575, 255, 682, 275), orientation_flag=0),
    ]
    res = match_dishes_and_prices(regions, page_id="test_multi_price_split")
    assert res.stats["multi_price_boxes_split"] == 1
    assert res.stats["multi_price_subboxes_created"] == 3
    by_dish = {it.clean_dish_text: it for it in res.items}
    assert by_dish["サーモン正油麹和え"].prices[0]["value_yen"] == 500
    assert by_dish["にしんのなめろう"].prices[0]["value_yen"] == 500
    assert by_dish["カレイの縁側ユッケ"].prices[0]["value_yen"] == 450
    assert res.unmatched_price_ids == []

    # Guard: base + 10% tax (`680 / 748`) must NOT be split into 2 separate dishes' prices
    res_tax = match_dishes_and_prices([
        RegionInput(crop_id="d1", text="唐揚げ", polygon=_rect(50, 100, 160, 130), orientation_flag=0),
        RegionInput(crop_id="p1", text="680 / 748", polygon=_rect(220, 100, 340, 130), orientation_flag=0),
    ], page_id="test_tax_no_split")
    assert res_tax.stats["multi_price_boxes_split"] == 0


def test_prominent_tanzaku_dish_not_misclassified_as_heading() -> None:
    """Bold tanzaku dish (`金目鯛煮付け`) with small side-notes + price `950` below stays dish_name."""
    regions = [
        # Several tiny side-notes pulling med_s down to 16px
        RegionInput(crop_id="s1", text="やわらか", polygon=_rect(700, 480, 716, 560), orientation_flag=1),
        RegionInput(crop_id="s2", text="旬の", polygon=_rect(720, 480, 736, 540), orientation_flag=1),
        RegionInput(crop_id="s3", text="ワサビ正油で", polygon=_rect(955, 570, 971, 660), orientation_flag=1),
        # Bold dish `金目鯛煮付け` (width=46px >> 1.65*16) + horizontal `950` below
        RegionInput(crop_id="d_kinme", text="金目鯛煮付け", polygon=_rect(833, 454, 879, 636), orientation_flag=1),
        RegionInput(crop_id="p_950", text="950", polygon=_rect(825, 632, 890, 671), orientation_flag=0),
    ]
    res = match_dishes_and_prices(regions, page_id="test_kinme", dish_lexicon_terms={"金目鯛", "煮付け"})
    assert res.roles["d_kinme"]["role"] == "dish_name"
    by_dish = {it.clean_dish_text: it for it in res.items}
    assert by_dish["金目鯛煮付け"].prices[0]["value_yen"] == 950


def test_strict_gate_rejects_far_unaligned_price_and_splits_dish_price_dish() -> None:
    """Far unaligned price must stay isolated; `Dish + Price + Dish` splits cleanly after price."""
    regions = [
        # Banner far above & off-center from `¥580円` with another line in between
        RegionInput(crop_id="banner", text="おト盛り・塩焼き・人気香り!!", polygon=_rect(159, 310, 649, 370), orientation_flag=0),
        # Fused `Dish + Price + Dish` line right in between!
        RegionInput(crop_id="fused", text="塩の上醤和焼き名¥1680ホタルアカ酢みを", polygon=_rect(172, 425, 651, 474), orientation_flag=0),
        # `¥580円` far below banner
        RegionInput(crop_id="p580", text="¥580円", polygon=_rect(562, 452, 653, 487), orientation_flag=0),
    ]
    res = match_dishes_and_prices(regions, page_id="test_15043850")
    by_dish = {it.clean_dish_text: it for it in res.items}
    # 1. Banner must NOT steal `¥580円`!
    assert by_dish["おト盛り・塩焼き・人気香り!!"].prices == []
    # 2. Fused line split into TWO separate dishes: first keeps ¥1680, second is its own dish!
    assert "塩の上醤和焼き名" in by_dish and by_dish["塩の上醤和焼き名"].prices[0]["value_yen"] == 1680
    assert "ホタルアカ酢みを" in by_dish


def test_smaller_dish_with_aligned_price_not_demoted_to_description() -> None:
    """Smaller dish (`沖縄パイン･・`) directly aligned to `390円` must stay dish_name and match `390円`."""
    regions = [
        # Larger item directly above (`h=28`)
        RegionInput(crop_id="above", text="ご当地サワー", polygon=_rect(445, 340, 560, 368), orientation_flag=0),
        # Slightly smaller dish (`h=19`) aligned to `390円` 13px to its right
        RegionInput(crop_id="d_pine", text="沖縄パイン･・", polygon=_rect(445, 376, 534, 395), orientation_flag=0),
        RegionInput(crop_id="p_390", text="390円", polygon=_rect(547, 377, 575, 399), orientation_flag=0),
    ]
    res = match_dishes_and_prices(regions, page_id="test_34731509")
    assert res.roles["d_pine"]["role"] == "dish_name"
    by_dish = {it.clean_dish_text: it for it in res.items}
    assert by_dish["沖縄パイン･・"].prices[0]["value_yen"] == 390


def test_each_price_below_vertical_dish_is_matched_not_dropped() -> None:
    """`各380円` sitting below vertical dishes must be treated as a price (`is_each=True`), not a top heading."""
    regions = [
        RegionInput(crop_id="d1", text="おにぎり梅", polygon=_rect(258, 360, 286, 475), orientation_flag=1),
        RegionInput(crop_id="p_each", text="各380円", polygon=_rect(258, 484, 286, 546), orientation_flag=1),
    ]
    res = match_dishes_and_prices(regions, page_id="test_39869823")
    assert res.roles["p_each"]["role"] == "price"
    by_dish = {it.clean_dish_text: it for it in res.items}
    assert by_dish["おにぎり梅"].prices[0]["value_yen"] == 380
