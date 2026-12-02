"""Regression tests for Japanese-menu language-scope classifier and opt-in quarantine policy."""
from __future__ import annotations

from src.recognition.language_scope_audit import (
    apply_opt_in_language_scope_filter,
    assess_text_language_scope,
    classify_token,
)


def test_legitimate_shared_japanese_kanji_and_rare_fish_not_banned():
    for ch in ("国", "学", "体", "号", "万", "麺", "餃", "焼"):
        c = classify_token(ch)
        assert c["classification"] == "valid_japanese", f"{ch} misclassified: {c}"

    # Rare Japanese fish/food/name/kyujitai kanji (incl. JIS X 0213 Level 3-4 𩸽 hokke)
    for ch in ("𩸽", "鮃", "鰆", "鯵", "鮪", "祇", "辻", "剱", "寶", "萬"):
        c = classify_token(ch)
        assert c["classification"] == "valid_japanese", f"Rare JP kanji {ch} misclassified: {c}"


def test_japanese_chinese_cuisine_dishes_and_english_symbols_allowed():
    for dish in ("麻婆豆腐", "担々麺", "小籠包", "餃子", "叉焼", "青椒肉絲", "生ビール ¥550 (税込)", "LUNCH SET 1,200円"):
        res = assess_text_language_scope(dish)
        assert res["verdict"] == "japanese_english_menu_ok", f"{dish} misclassified: {res}"

    for sym in ("¥", "円", "（", "）", "▶", "◀", "③", "❹", "♡", "≪", "≫"):
        c = classify_token(sym)
        assert c["classification"] in ("approved_menu_symbol", "valid_japanese"), f"Symbol {sym} misclassified: {c}"


def test_internal_lm_markers_and_controls_separated():
    for tok in ("<BOS>", "<EOS>", "<DIG>", "<UNK>", "\t"):
        assert classify_token(tok)["classification"] == "internal_lm_token"
    for ctrl in ("\x00", "\u200b", "\ufeff"):
        assert classify_token(ctrl)["classification"] == "invalid_or_control"


def test_simplified_chinese_hangul_vietnamese_and_mixed_language():
    # Simplified-Chinese-only Han (non-JIS GB2312/GBK)
    for ch in ("乌", "喱", "荞", "鸡", "鱼", "虾", "饭", "汤", "饺", "锅"):
        c = classify_token(ch)
        assert c["classification"] == "suspected_simplified_chinese", f"SC {ch} not flagged: {c}"

    # Pure SC line & SC menu phrase
    assert assess_text_language_scope("宫保鸡丁 38元")["verdict"] == "suspected_simplified_chinese"
    assert assess_text_language_scope("扫码点餐")["verdict"] == "suspected_simplified_chinese"

    # Mixed Japanese Kana + SC Han -> review, not blindly treated as pure Japanese or pure SC
    assert assess_text_language_scope("特製の乌龍茶")["verdict"] == "mixed_japanese_and_sc_review"

    # Korean Hangul
    assert assess_text_language_scope("김치우동")["verdict"] == "other_language_script"

    # Extended Latin: EU loanword vs Vietnamese diacritics
    eu = assess_text_language_scope("Crème Brûlée Café")
    assert eu["verdict"] == "extended_latin_review"
    assert set(eu["eu_latin_chars"]) == {"è", "û", "é"}
    viet = assess_text_language_scope("Phở bò ả ứ")
    assert viet["verdict"] == "other_language_vietnamese_review"
    assert "ả" in viet["viet_latin_chars"] and "ứ" in viet["viet_latin_chars"]


def test_opt_in_language_filter_policy():
    recs = [
        {"record_id": "jp_1", "parent_id": "r1", "canonical_text": "麻婆豆腐 850円"},
        {"record_id": "jp_fish", "parent_id": "r1", "canonical_text": "焼𩸽定食"},
        {"record_id": "eu_1", "parent_id": "r1", "canonical_text": "Café Latte"},
        {"record_id": "sc_1", "parent_id": "r2", "canonical_text": "宫保鸡丁 38元"},
        {"record_id": "ko_1", "parent_id": "r3", "canonical_text": "김치찌개"},
        {"record_id": "page_excl", "parent_id": "r_sc_page", "canonical_text": "定食 800円"},
    ]
    kept, quar, summary = apply_opt_in_language_scope_filter(recs, allow_extended_latin_eu=True, exclude_page_ids={"r_sc_page"})
    assert [r["record_id"] for r in kept] == ["jp_1", "jp_fish", "eu_1"]
    assert [r["record_id"] for r in quar] == ["sc_1", "ko_1", "page_excl"]
    assert summary["quarantined_count"] == 3
