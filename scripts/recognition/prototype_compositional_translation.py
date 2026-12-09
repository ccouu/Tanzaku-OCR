#!/usr/bin/env python3
"""Prototype role-based compositional menu translation + interactive HTML inspector.

Evaluates on Clean Held-Out v3 (13,033 real menu crops) using:
  - Priority 1: Exact whole-line / price-stripped match in culinary_menu_v5
  - Priority 2: Protected span extraction (Arabic + Kanji prices & counters)
  - Priority 3: Longest-match DP segmentation with 9 compact semantic roles
  - Priority 4: Deterministic role-ordered English assembly (no hallucination;
                unknown spans preserved explicitly)

Outputs:
  outputs/recognition/evaluation/ad_hoc/compositional_translation_proto_20261204/
    - summary.json
    - sample_300.json
    - index.html (self-contained interactive inspection page)
"""
from __future__ import annotations

import gzip
import html as html_lib
import json
import random
import re
import sqlite3
import sys
import time
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.lexicon_builder import numeral as parse_kanji_numeral
from src.recognition.lexicon_lookup.normalization import canonicalize_text

LEX_V5_PATH = ROOT / "data/processed/lexicon/lexicon_index_v5_20261203.json.gz"
DB_V5_PATH = ROOT / "data/processed/lexicon/culinary_menu_v5_20261203.db"
OVERRIDES_PATH = ROOT / "data/processed/lexicon/menu_component_overrides_v1.json"
HELDOUT_V3_PATH = ROOT / "data/processed/recognition/clean_heldout_v3_20261203/clean_heldout_v3.jsonl"
OUT_DIR = ROOT / "outputs/recognition/evaluation/ad_hoc/compositional_translation_proto_20261204"

# ---------------------------------------------------------------------------
# Curated compact role atoms (high-frequency Japanese menu building blocks)
# ---------------------------------------------------------------------------
CURATED_ATOMS: dict[str, tuple[str, str]] = {
    # Qualifiers / Prefixes / Origins / Sizes
    "特製": ("qualifier", "Special"),
    "特選": ("qualifier", "Choice"),
    "厳選": ("qualifier", "Selected"),
    "極上": ("qualifier", "Prime"),
    "特上": ("qualifier", "Premium"),
    "名物": ("qualifier", "House Specialty"),
    "本日のおすすめ": ("qualifier", "Today's Special"),
    "本日の": ("qualifier", "Today's"),
    "本日": ("qualifier", "Today's"),
    "季節の": ("qualifier", "Seasonal"),
    "季節": ("qualifier", "Seasonal"),
    "旬の": ("qualifier", "In-season"),
    "自家製": ("qualifier", "Homemade"),
    "手作り": ("qualifier", "Handmade"),
    "手づくり": ("qualifier", "Handmade"),
    "国産": ("qualifier", "Domestic"),
    "北海道産": ("qualifier", "Hokkaido"),
    "北海道": ("qualifier", "Hokkaido"),
    "広島産": ("qualifier", "Hiroshima"),
    "宮崎産": ("qualifier", "Miyazaki"),
    "九州産": ("qualifier", "Kyushu"),
    "鹿児島産": ("qualifier", "Kagoshima"),
    "大盛": ("qualifier", "Large"),
    "大盛り": ("qualifier", "Large"),
    "特盛": ("qualifier", "Extra Large"),
    "並盛": ("qualifier", "Regular"),
    "小盛": ("qualifier", "Small"),
    "ハーフ": ("qualifier", "Half-size"),
    "レギュラー": ("qualifier", "Regular"),
    "メガ": ("qualifier", "Mega"),
    "冷": ("qualifier", "Chilled"),
    "温": ("qualifier", "Warm"),
    "熱々": ("qualifier", "Piping Hot"),
    "生": ("qualifier", "Fresh / Draft"),
    "炙り": ("preparation", "Seared"),
    "焼き": ("preparation", "Grilled"),
    "焼": ("preparation", "Grilled"),
    "揚げ": ("preparation", "Deep-fried"),
    "揚": ("preparation", "Deep-fried"),
    "蒸し": ("preparation", "Steamed"),
    "煮": ("preparation", "Simmered"),
    "煮付け": ("preparation", "Simmered"),
    "煮魚": ("dish", "Simmered Fish"),
    "炭火焼": ("preparation", "Charcoal-grilled"),
    "炭火焼き": ("preparation", "Charcoal-grilled"),
    "塩焼き": ("preparation", "Salt-grilled"),
    "塩焼": ("preparation", "Salt-grilled"),
    "照り焼き": ("preparation", "Teriyaki-glazed"),
    "照焼": ("preparation", "Teriyaki-glazed"),
    "素揚げ": ("preparation", "Plain Deep-fried"),
    "オーブン焼き": ("preparation", "Oven-baked"),
    "バター焼き": ("preparation", "Butter-sautéed"),
    "鉄板焼き": ("preparation", "Teppanyaki"),
    "串焼き": ("preparation", "Skewered & Grilled"),
    "たたき": ("preparation", "Seared Tataki"),
    "タタキ": ("preparation", "Seared Tataki"),
    "漬け": ("preparation", "Marinated"),
    "唐揚げ": ("dish", "Fried Chicken / Karaage"),
    "から揚げ": ("dish", "Fried Chicken / Karaage"),
    "天ぷら": ("preparation", "Tempura"),
    "フライ": ("preparation", "Breaded & Fried"),
    "カツ": ("dish", "Cutlet"),
    "刺身": ("dish", "Sashimi"),
    "お刺身": ("dish", "Sashimi"),
    "お造り": ("dish", "Sashimi"),
    "造り": ("dish", "Sashimi"),
    "カルパッチョ": ("dish", "Carpaccio"),
    "ロースト": ("preparation", "Roasted"),
    "ポワレ": ("preparation", "Pan-seared"),
    "グリル": ("preparation", "Grilled"),
    "ソテー": ("preparation", "Sautéed"),
    "厚切り": ("qualifier", "Thick-cut"),
    "薄切り": ("qualifier", "Thinly-sliced"),
    "熟成": ("qualifier", "Aged"),
    "一番人気": ("qualifier", "Most Popular"),
    "人気": ("qualifier", "Popular"),
    "定番": ("qualifier", "Classic"),
    "おすすめ": ("qualifier", "Recommended"),
    "オススメ": ("qualifier", "Recommended"),
    "限定": ("qualifier", "Limited"),
    "数量限定": ("qualifier", "Limited Quantity"),
    "辛口": ("qualifier", "Dry / Spicy"),
    "甘口": ("qualifier", "Sweet / Mild"),
    "超辛": ("qualifier", "Extra Dry / Spicy"),
    "濃厚": ("qualifier", "Rich"),
    "あっさり": ("qualifier", "Light"),
    "こってり": ("qualifier", "Rich & Heavy"),
    "ピリ辛": ("qualifier", "Mildly Spicy"),
    "激辛": ("qualifier", "Extra Spicy"),
    # Sauces & Flavors
    "ポン酢": ("sauce_flavor", "Ponzu Sauce"),
    "おろしポン酢": ("sauce_flavor", "Grated Daikon & Ponzu"),
    "おろし": ("sauce_flavor", "Grated Daikon"),
    "みそ味": ("sauce_flavor", "Miso Flavor"),
    "味噌味": ("sauce_flavor", "Miso Flavor"),
    "塩味": ("sauce_flavor", "Salt Flavor"),
    "醤油味": ("sauce_flavor", "Soy Sauce Flavor"),
    "醤油": ("sauce_flavor", "Soy Sauce"),
    "しょうゆ": ("sauce_flavor", "Soy Sauce"),
    "味噌": ("sauce_flavor", "Miso"),
    "みそ": ("sauce_flavor", "Miso"),
    "塩": ("sauce_flavor", "Salt"),
    "タレ": ("sauce_flavor", "Sweet Soy Glaze (Tare)"),
    "たれ": ("sauce_flavor", "Sweet Soy Glaze (Tare)"),
    "わさび": ("sauce_flavor", "Wasabi"),
    "山葵": ("sauce_flavor", "Wasabi"),
    "ガーリック": ("sauce_flavor", "Garlic"),
    "にんにく": ("sauce_flavor", "Garlic"),
    "バター": ("sauce_flavor", "Butter"),
    "チーズ": ("sauce_flavor", "Cheese"),
    "タルタル": ("sauce_flavor", "Tartar Sauce"),
    "タルタルソース": ("sauce_flavor", "Tartar Sauce"),
    "トマトソース": ("sauce_flavor", "Tomato Sauce"),
    "トマトのソース": ("sauce_flavor", "Tomato Sauce"),
    "デミグラス": ("sauce_flavor", "Demi-glace Sauce"),
    "明太": ("sauce_flavor", "Spicy Cod Roe"),
    "明太子": ("sauce_flavor", "Spicy Cod Roe"),
    "マヨ": ("sauce_flavor", "Mayo"),
    "マヨネーズ": ("sauce_flavor", "Mayonnaise"),
    "ネギ塩": ("sauce_flavor", "Scallion & Salt"),
    "ねぎ塩": ("sauce_flavor", "Scallion & Salt"),
    "柚子胡椒": ("sauce_flavor", "Yuzu Kosho"),
    "梅肉": ("sauce_flavor", "Plum Paste"),
    "ごま": ("sauce_flavor", "Sesame"),
    "胡麻": ("sauce_flavor", "Sesame"),
    "ソース": ("sauce_flavor", "Sauce"),
    "ドレッシング": ("sauce_flavor", "Dressing"),
    # Course / Set modifiers
    "定食": ("course_modifier", "Set Meal"),
    "セット": ("course_modifier", "Set"),
    "御膳": ("course_modifier", "Gozen Set"),
    "ランチ": ("course_modifier", "Lunch"),
    "コース": ("course_modifier", "Course"),
    "単品": ("course_modifier", "A la carte"),
    "盛り合わせ": ("course_modifier", "Assortment"),
    "盛合せ": ("course_modifier", "Assortment"),
    "盛り": ("course_modifier", "Platter"),
    "食べ放題": ("course_modifier", "All-you-can-eat"),
    "飲み放題": ("course_modifier", "All-you-can-drink"),
    "トッピング": ("course_modifier", "Topping"),
    "おかわり": ("course_modifier", "Refill"),
    "お替り": ("course_modifier", "Refill"),
    "弁当": ("course_modifier", "Bento Box"),
    "丼": ("dish", "Rice Bowl"),
    "鍋": ("dish", "Hot Pot"),
    "麺": ("dish", "Noodles"),
    "豚": ("ingredient", "Pork"),
    "鶏": ("ingredient", "Chicken"),
    "牛": ("ingredient", "Beef"),
    "鯛": ("ingredient", "Sea Bream"),
    "鮪": ("ingredient", "Tuna"),
    "鯖": ("ingredient", "Mackerel"),
    "鯵": ("ingredient", "Horse Mackerel"),
    "鮭": ("ingredient", "Salmon"),
    "海老": ("ingredient", "Shrimp"),
    "蟹": ("ingredient", "Crab"),
    "貝": ("ingredient", "Shellfish"),
    "卵": ("ingredient", "Egg"),
    "玉子": ("ingredient", "Egg"),
    "野菜": ("ingredient", "Vegetables"),
    "豆腐": ("ingredient", "Tofu"),
    "鮮魚": ("ingredient", "Fresh Fish"),
    # Particles / Connectors
    "の": ("particle", "of"),
    "と": ("particle", "and"),
    "・": ("separator", "·"),
    "･": ("separator", "·"),
    "／": ("separator", "/"),
    "/": ("separator", "/"),
    "＆": ("particle", "&"),
    "&": ("particle", "&"),
    "入り": ("particle", "with"),
    "入": ("particle", "with"),
    "風": ("particle", "-style"),
    "付き": ("particle", "served with"),
    "付": ("particle", "served with"),
    "添え": ("particle", "served with"),
    "乗せ": ("particle", "topped with"),
    "のせ": ("particle", "topped with"),
    "掛け": ("particle", "topped with"),
    "かけ": ("particle", "topped with"),
    "仕立て": ("particle", "-style"),
    "味": ("particle", "-flavored"),
    "〜": ("particle", "~"),
    "~": ("particle", "~"),
    # Meta
    "税込": ("meta", "tax incl."),
    "税抜": ("meta", "tax excl."),
    "税別": ("meta", "tax excl."),
    "+税": ("meta", "+tax"),
    "＋税": ("meta", "+tax"),
    "各": ("meta", "each"),
    "全品": ("meta", "all items"),
    "均一": ("meta", "flat price"),
    "より": ("meta", "from"),
    "から": ("meta", "from"),
}

# Allowed 1-char culinary atoms (prevents 1-char noise over-splitting)
ALLOWED_1CHAR = {k for k in CURATED_ATOMS if len(k) == 1} | {"大", "中", "小", "並", "上", "特"}

COUNTER_EN: dict[str, str] = {
    "人前": "serving(s)",
    "名様": "guest(s)",
    "名": "person(s)",
    "種盛り": "-kind assortment",
    "種もり": "-kind assortment",
    "点盛り": "-item assortment",
    "種": "kind(s)",
    "品": "item(s)",
    "点": "item(s)",
    "個": "pc(s)",
    "ヶ": "pc(s)",
    "本": "skewer/pc(s)",
    "枚": "slice(s)",
    "切れ": "piece(s)",
    "切": "piece(s)",
    "貫": "piece(s) sushi",
    "巻": "roll(s)",
    "皿": "plate(s)",
    "杯": "cup/glass(es)",
    "合": "go (180ml)",
    "升": "sho (1.8L)",
    "串": "skewer(s)",
    "尾": "whole fish/shrimp",
    "匹": "whole",
    "玉": "portion(s)",
    "パック": "pack(s)",
    "ピース": "pc(s)",
    "g": "g",
    "G": "g",
    "kg": "kg",
    "ml": "ml",
    "mL": "ml",
    "cc": "cc",
    "L": "L",
    "倍": "x",
    "辛": "spice level",
    "分": "min",
    "時間": "hr",
    "才": "yrs old",
    "歳": "yrs old",
    "食": "servings",
}

DECOR_CHARS = " \t\r\n\u3000【】「」『』[]-〜~★☆◆◇■□●○※♪♫◎△▲▽▼<>《》〈〉…‥»«≫≪=＝:："
EDGE_BULLET_CHARS = DECOR_CHARS + "・･"

# ---------------------------------------------------------------------------
# Protected span patterns (Arabic + Kanji prices & counters)
# ---------------------------------------------------------------------------
_AR_NUM = r"\d+(?:,\d{3})*(?:\.\d+)?"
_KJ_POS = r"[一二三四五六七八九][〇零一二三四五六七八九、,]{1,5}"
_KJ_UNIT = r"[〇零一二三四五六七八九十百千万][〇零一二三四五六七八九十百千万、,]{0,7}"
_COUNTER_ALT = "|".join(sorted(COUNTER_EN.keys(), key=len, reverse=True))

PROTECTED_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    # Dual tax-excl/incl Arabic prices e.g. ¥600(660), 280円 308円, 440円(484)
    ("price_dual", re.compile(rf"[¥￥]?\s*({_AR_NUM})\s*円?\s*[\(\[]\s*[¥￥]?\s*({_AR_NUM})\s*円?\s*[\)\]]")),
    # Currency-prefixed Arabic price e.g. ¥1,280, +¥200, ¥1.000-
    ("price_ar", re.compile(rf"([+＋])?\s*[¥￥]\s*({_AR_NUM})(?:\s*円)?(?:\s*[-ー〜~])?")),
    # Yen-suffixed Arabic price e.g. 580円, 500 yen, +50円
    ("price_ar", re.compile(rf"([+＋])?\s*({_AR_NUM})\s*(?:円|yen|YEN)(?:\s*[-ー〜~])?")),
    # Kanji price with 円 e.g. 九五〇円, 千五百円, ＋五十円, 一、二〇〇円
    ("price_kj", re.compile(rf"([+＋])?\s*({_KJ_UNIT})\s*円")),
    # Standalone positional kanji price (3-4 digits like 五八〇, 一二〇〇, 一、二〇〇)
    ("price_kj_bare", re.compile(rf"(?<![一-龥])([一二三四五六七八九][、,]?[〇零一二三四五六七八九]{{2,3}})(?![一-龥])")),
    # Arabic number or range + counter e.g. 150g, 3種盛り, 2本, 1.5倍, 4〜6才, 2〜3人前
    ("counter_ar", re.compile(rf"({_AR_NUM}(?:\s*[~〜\-]\s*{_AR_NUM})?)\s*({_COUNTER_ALT})")),
    # Kanji number + counter e.g. 四尾, 三種盛り, 一合 (only if not already matched as whole dish)
    ("counter_kj", re.compile(rf"([一二三四五六七八九十]+)\s*({_COUNTER_ALT})")),
    # Time / phone / pure Arabic price (bare 3-5 digit number at end/standalone)
    ("time", re.compile(r"\b\d{1,2}:\d{2}(?:\s*[~〜\-]\s*\d{1,2}:\d{2})?\b")),
    ("price_bare_ar", re.compile(r"(?:^|(?<=\s))([+＋])?(\d{3,5}|\d{1,2},\d{3})(?=\s*$|\s*\()")),
]


def clean_gloss(gloss: str) -> str:
    """Turn a raw dictionary gloss into a concise menu-friendly English phrase."""
    s = (gloss or "").strip()
    if not s:
        return ""
    # Take first sense if semicolon-separated
    if ";" in s:
        s = s.split(";")[0].strip()
    # Strip Latin binomials (e.g. (Brassica oleracea), (Citrus ichangensis x C. reticulata))
    s = re.sub(r"\s*\([A-Z][a-z]+\s+[a-z]+[^)]*\)", "", s).strip()
    # Strip verbose JMdict usage / category parentheticals
    s = re.sub(
        r"\s*\((?:Western|of food|fruit,\s*colour|meat|food|bread|esp\.|e\.g\.|variety|orig\.|usu\.|lit\.|abbr\.|col\.|arch\.|any of|cured pig|ground grain|in Western)[^)]*\)",
        "",
        s,
        flags=re.IGNORECASE,
    ).strip()
    if len(s) > 45:
        s2 = re.sub(r"\s*\([^)]{12,}\)\s*", " ", s).strip()
        if s2:
            s = s2
    return re.sub(r"\s{2,}", " ", s).strip()


def infer_lexicon_role(entry: dict[str, Any], db_cat: str) -> str:
    term = entry.get("canonical_term") or ""
    if term in CURATED_ATOMS:
        return CURATED_ATOMS[term][0]
    cats = set(entry.get("categories") or [])
    ecat = (entry.get("category") or "").lower()
    dcat = (db_cat or "").lower()

    if dcat == "culinary_qualifier" or ecat in ("modifier_portion", "modifier_flavor", "culinary_qualifier"):
        return "qualifier"
    if dcat == "culinary_preparation" or ecat in ("cooking_method", "culinary_preparation"):
        return "preparation"
    if ecat in ("seasoning_condiment",):
        return "sauce_flavor"
    if dcat in ("culinary_ingredient", "culinary_cut") or ecat.startswith("ingredient_"):
        return "ingredient"
    if "course_set_modifier" in cats and not (cats & {
        "appetizer_salad", "sashimi_seafood", "yakitori_grill", "rice_donburi",
        "dessert", "noodles", "fried_tempura", "soup_nabe",
        "alcohol_beer_cocktail", "alcohol_sake_shochu", "soft_drink_cafe",
    }):
        return "course_modifier"
    if cats & {"alcohol_beer_cocktail", "alcohol_sake_shochu", "soft_drink_cafe"}:
        return "drink"
    if cats & {
        "appetizer_salad", "sashimi_seafood", "yakitori_grill", "rice_donburi",
        "dessert", "noodles", "fried_tempura", "soup_nabe",
    }:
        return "dish"
    if dcat == "culinary_dish" or ecat in ("dish", "culinary_dish"):
        return "dish"
    if entry.get("source_tier") == "context_phrase":
        return "qualifier"
    return "other"


@dataclass
class LexAtom:
    term: str
    role: str
    en: str
    tier: str
    categories: list[str]


class CompositionalTranslator:
    def __init__(self, lex_path: Path, db_path: Path) -> None:
        self.atoms: dict[str, LexAtom] = {}
        self.phrase_plans: dict[str, str] = {}
        self.ambiguous_senses: dict[str, dict[str, Any]] = {}
        self._load(lex_path, db_path)
        self.trie = self._build_trie()

    def _load(self, lex_path: Path, db_path: Path) -> None:
        con = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True)
        overrides: dict[int, str] = {}
        for mid, en in con.execute("SELECT menu_id, curated_name_en FROM curated_menu_overrides"):
            if en and str(en).strip():
                overrides[int(mid)] = str(en).strip()

        for cp, pen in con.execute("SELECT canonical_phrase, phrase_en FROM curated_phrase_components"):
            if cp and pen:
                self.phrase_plans[canonicalize_text(str(cp))] = str(pen).strip()

        db_by_id: dict[int, tuple[str, str]] = {}
        db_by_jp: dict[str, tuple[str, str]] = {}
        for row_id, jp, en, cat in con.execute(
            "SELECT id, canonical_jp, name_en, category FROM menu_dictionary"
        ):
            final_en = overrides.get(int(row_id), str(en or "").strip())
            db_by_id[int(row_id)] = (final_en, str(cat or ""))
            cjp = canonicalize_text(str(jp or ""))
            if cjp and final_en and cjp not in db_by_jp:
                db_by_jp[cjp] = (final_en, str(cat or ""))
        con.close()

        with gzip.open(lex_path, "rt", encoding="utf-8") as f:
            entries = json.load(f)["entries"]

        # Load menu-specific overrides catalog
        menu_overrides: dict[str, dict[str, str]] = {}
        if OVERRIDES_PATH.is_file():
            ov_payload = json.loads(OVERRIDES_PATH.read_text(encoding="utf-8"))
            menu_overrides = ov_payload.get("overrides", {})
            self.ambiguous_senses = ov_payload.get("ambiguous_senses", {})
        allowed_1char = ALLOWED_1CHAR | {k for k in menu_overrides if len(k) == 1}

        for e in entries:
            term = canonicalize_text(e.get("canonical_term") or e.get("display_term") or "")
            if not term:
                continue
            if len(term) == 1 and term not in allowed_1char:
                continue
            db_id = e.get("db_id")
            en, db_cat = ("", "")
            if db_id is not None and int(db_id) in db_by_id:
                en, db_cat = db_by_id[int(db_id)]
            elif term in db_by_jp:
                en, db_cat = db_by_jp[term]

            role = infer_lexicon_role(e, db_cat)
            if term in menu_overrides:
                role = menu_overrides[term]["role"]
                en = menu_overrides[term]["en"]
            elif term in CURATED_ATOMS:
                role, en = CURATED_ATOMS[term]
            else:
                en = clean_gloss(en)

            if not en:
                continue
            self.atoms[term] = LexAtom(
                term=term,
                role=role,
                en=en,
                tier=str(e.get("source_tier") or ""),
                categories=list(e.get("categories") or []),
            )

        # Ensure all curated atoms and menu overrides are present
        for term, (role, en) in CURATED_ATOMS.items():
            c = canonicalize_text(term)
            if c not in self.atoms:
                self.atoms[c] = LexAtom(term=c, role=role, en=en, tier="curated_atom", categories=[])
        for term, spec in menu_overrides.items():
            c = canonicalize_text(term)
            self.atoms[c] = LexAtom(term=c, role=spec["role"], en=spec["en"], tier="menu_override", categories=[])

    def _build_trie(self) -> dict[str, Any]:
        root: dict[str, Any] = {}
        for term in self.atoms:
            node = root
            for ch in term:
                node = node.setdefault(ch, {})
            node["$"] = term
        return root

    def _extract_protected(self, text: str) -> list[dict[str, Any]]:
        n = len(text)
        occ = [False] * n
        spans: list[dict[str, Any]] = []
        for kind, pat in PROTECTED_PATTERNS:
            for m in pat.finditer(text):
                s, e = m.span()
                if s >= e or any(occ[i] for i in range(s, e)):
                    continue
                raw_span = text[s:e]
                # Don't steal a kanji+counter if the exact span is a curated dish/lexicon atom (e.g. 三種盛り, 一品料理)
                if kind == "counter_kj" and raw_span in self.atoms and self.atoms[raw_span].role in ("dish", "drink", "course_modifier"):
                    continue
                en = ""
                role = "price"
                try:
                    if kind == "price_dual":
                        v1 = m.group(1)
                        v2 = m.group(2)
                        en = f"¥{v1} (¥{v2} tax incl.)"
                    elif kind == "price_ar":
                        plus = "+" if m.group(1) else ""
                        en = f"{plus}¥{m.group(2)}"
                    elif kind == "price_kj":
                        plus = "+" if m.group(1) else ""
                        val = parse_kanji_numeral(m.group(2))
                        en = f"{plus}¥{val:,}"
                    elif kind == "price_kj_bare":
                        val = parse_kanji_numeral(m.group(1))
                        if val < 50 or val > 50000:
                            continue
                        en = f"¥{val:,}"
                    elif kind == "price_bare_ar":
                        plus = "+" if m.group(1) else ""
                        en = f"{plus}¥{m.group(2)}"
                    elif kind == "counter_ar":
                        role = "number_counter"
                        num_str = re.sub(r"\s*[~〜\-]\s*", "–", m.group(1))
                        unit = m.group(2)
                        u_en = COUNTER_EN.get(unit, unit)
                        en = f"{num_str}{u_en}" if unit in ("g", "G", "kg", "ml", "mL", "cc", "L", "倍") else f"{num_str} {u_en}"
                    elif kind == "counter_kj":
                        role = "number_counter"
                        val = parse_kanji_numeral(m.group(1))
                        unit = m.group(2)
                        u_en = COUNTER_EN.get(unit, unit)
                        en = f"{val}{u_en}" if u_en.startswith("-") else f"{val} {u_en}"
                    elif kind == "time":
                        role = "meta"
                        en = raw_span
                except Exception:
                    continue
                for i in range(s, e):
                    occ[i] = True
                spans.append({"start": s, "end": e, "text": raw_span, "role": role, "en": en, "kind": kind})
        spans.sort(key=lambda x: x["start"])
        return spans

    def _segment_dp(self, text: str, blocked: list[bool]) -> list[dict[str, Any]]:
        n = len(text)
        # Collect all trie hits not overlapping blocked
        hits_by_start: dict[int, list[tuple[int, LexAtom]]] = {}
        for i in range(n):
            if blocked[i]:
                continue
            node = self.trie
            for j in range(i, n):
                if blocked[j]:
                    break
                ch = text[j]
                if ch not in node:
                    break
                node = node[ch]
                if "$" in node:
                    atom = self.atoms[node["$"]]
                    # Avoid splitting mid-ASCII word (e.g. matching "Ice" inside "Iced")
                    if atom.term.isascii() and atom.term.isalpha():
                        if (i > 0 and text[i - 1].isascii() and text[i - 1].isalpha()) or (
                            j + 1 < n and text[j + 1].isascii() and text[j + 1].isalpha()
                        ):
                            continue
                    # Avoid matching 1-char size tokens (大/中/小/並/上/特) embedded inside non-delimited kanji words (e.g. 募集中!)
                    if atom.term in ("大", "中", "小", "並", "上", "特"):
                        left_ok = i == 0 or text[i - 1] in EDGE_BULLET_CHARS or blocked[i - 1]
                        right_ok = j + 1 == n or text[j + 1] in EDGE_BULLET_CHARS or blocked[j + 1]
                        if not (left_ok or right_ok):
                            continue
                    hits_by_start.setdefault(i, []).append((j + 1, atom))

        # DP: maximize score
        dp = [-1e9] * (n + 1)
        back: list[Optional[tuple[int, str, Any]]] = [None] * (n + 1)
        dp[0] = 0.0

        for i in range(n):
            if dp[i] <= -1e8:
                continue
            if blocked[i]:
                if dp[i] > dp[i + 1]:
                    dp[i + 1] = dp[i]
                    back[i + 1] = (i, "blocked", None)
                continue
            # Option 1: advance 1 char as unknown/separator
            ch = text[i]
            step_score = 0.0 if ch in DECOR_CHARS else -0.15
            if dp[i] + step_score > dp[i + 1]:
                dp[i + 1] = dp[i] + step_score
                back[i + 1] = (i, "sep" if ch in DECOR_CHARS else "unk", ch)
            # Option 2: take a lexicon hit
            for end, atom in hits_by_start.get(i, []):
                L = end - i
                # Strongly reward longer exact matches; penalize 1-char splits & boundary count
                role_bonus = 0.25 if atom.role in ("dish", "drink", "ingredient") else (0.1 if atom.role != "other" else 0.0)
                if atom.role in ("particle", "separator"):
                    score = 0.35 * L
                else:
                    score = 1.2 * L - 0.55 - (0.6 if L == 1 else 0.0) + role_bonus
                if dp[i] + score > dp[end]:
                    dp[end] = dp[i] + score
                    back[end] = (i, "atom", atom)

        # Backtrack
        raw_segs: list[dict[str, Any]] = []
        cur = n
        while cur > 0:
            prev, kind, payload = back[cur]  # type: ignore[misc]
            if kind == "atom":
                atom: LexAtom = payload
                raw_segs.append({
                    "start": prev, "end": cur, "text": text[prev:cur],
                    "role": atom.role, "en": atom.en, "source": atom.tier,
                })
            elif kind == "unk":
                raw_segs.append({
                    "start": prev, "end": cur, "text": text[prev:cur],
                    "role": "unknown", "en": "", "source": "none",
                })
            cur = prev
        raw_segs.reverse()

        # Merge adjacent unknown chars and split into true unknown_jp vs passthrough_latin vs punct
        merged: list[dict[str, Any]] = []
        for seg in raw_segs:
            if seg["role"] == "unknown" and merged and merged[-1]["role"] == "unknown" and merged[-1]["end"] == seg["start"]:
                merged[-1]["end"] = seg["end"]
                merged[-1]["text"] += seg["text"]
            else:
                merged.append(seg)

        jp_re = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff]")
        latin_or_digit_re = re.compile(r"[A-Za-z0-9]")
        classified: list[dict[str, Any]] = []
        for seg in merged:
            if seg["role"] != "unknown":
                classified.append(seg)
                continue
            txt = seg["text"]
            if jp_re.search(txt):
                seg["role"] = "unknown_jp"
            elif latin_or_digit_re.search(txt):
                seg["role"] = "passthrough_latin"
                seg["en"] = txt
            else:
                seg["role"] = "punct"
                seg["en"] = ""
            classified.append(seg)
        return classified

    def _disambiguate_segments(
        self,
        segs: list[dict[str, Any]],
        full_text: str,
        section_category: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Resolve context-dependent senses (Level 2 whole-line co-occurrence + Level 3 section context)."""
        if not self.ambiguous_senses:
            return segs
        line_cats: set[str] = set()
        if section_category:
            line_cats.add(section_category)
        for s in segs:
            atom = self.atoms.get(s["text"])
            if atom and atom.categories:
                line_cats.update(atom.categories)
            if s["role"] == "drink":
                line_cats.add("alcohol_beer_cocktail")

        out: list[dict[str, Any]] = []
        for s in segs:
            spec = self.ambiguous_senses.get(s["text"])
            if spec is None:
                out.append(s)
                continue
            other_text = full_text.replace(s["text"], "")
            chosen_en = spec.get("default", s["en"])
            matched = False
            for sense in spec.get("senses", []):
                kws = sense.get("when_keywords") or []
                if kws and any(kw in other_text for kw in kws):
                    chosen_en = sense["en"]
                    matched = True
                    break
            if not matched:
                for sense in spec.get("senses", []):
                    cats = set(sense.get("when_categories") or [])
                    if cats and (cats & line_cats):
                        chosen_en = sense["en"]
                        break
            out.append({**s, "en": chosen_en})
        return out

    def translate(self, raw_text: str, section_category: Optional[str] = None) -> dict[str, Any]:
        canon = canonicalize_text(raw_text).strip()
        if not canon:
            return {"raw": raw_text, "mode": "empty", "english": "", "segments": [], "coverage": 0.0}

        # Strip leading/trailing decorative bullets (including leading ・) before DP
        canon = canon.strip(EDGE_BULLET_CHARS)
        if not canon:
            return {"raw": raw_text, "mode": "empty", "english": "", "segments": [], "coverage": 0.0}

        # Priority 0: Curated phrase plan
        if canon in self.phrase_plans:
            return {
                "raw": raw_text,
                "mode": "exact",
                "english": self.phrase_plans[canon],
                "segments": [{"text": canon, "role": "dish", "en": self.phrase_plans[canon]}],
                "coverage": 1.0,
            }

        # Priority 1: Exact whole-line match (still disambiguated if section_category is given)
        if canon in self.atoms and self.atoms[canon].role != "particle":
            a = self.atoms[canon]
            segs = self._disambiguate_segments([{"text": canon, "role": a.role, "en": a.en}], canon, section_category)
            return {
                "raw": raw_text,
                "mode": "exact",
                "english": segs[0]["en"],
                "segments": segs,
                "coverage": 1.0,
            }

        # Priority 2: Extract protected spans (prices + counters, Arabic + Kanji)
        protected = self._extract_protected(canon)
        blocked = [False] * len(canon)
        for sp in protected:
            for i in range(sp["start"], sp["end"]):
                blocked[i] = True

        # Preserve balanced non-price parenthetical sub-clauses: e.g. お刺身 (鯛・かんぱち), 赤牛クリミ ¥3300 (少し熟成)
        paren_matches = [
            m for m in re.finditer(r"\(([^()]+)\)", canon)
            if not any(blocked[i] for i in range(m.start(), m.end()))
        ]
        if paren_matches:
            # Remove parenthetical ranges from outer text and translate outer + each inner independently
            outer_chars = list(canon)
            inner_results: list[dict[str, Any]] = []
            for m in paren_matches:
                for i in range(m.start(), m.end()):
                    outer_chars[i] = " "
                inner_txt = m.group(1).strip()
                if inner_txt:
                    inner_results.append(self.translate(inner_txt))
            outer_txt = re.sub(r"\s{2,}", " ", "".join(outer_chars)).strip()
            outer_res = self.translate(outer_txt) if outer_txt else {
                "raw": "", "mode": "empty", "english": "", "segments": [], "coverage": 1.0
            }
            outer_en = outer_res["english"]
            # Insert parenthetical translations before trailing " — ¥price" if present
            paren_strs = [f"({ir['english']})" for ir in inner_results if ir["english"]]
            if paren_strs:
                p_join = " ".join(paren_strs)
                if " — " in outer_en:
                    head, price_tail = outer_en.split(" — ", 1)
                    combined_en = f"{head} {p_join} — {price_tail}".strip()
                elif outer_en:
                    combined_en = f"{outer_en} {p_join}".strip()
                else:
                    combined_en = p_join
            else:
                combined_en = outer_en

            comb_segs = list(outer_res["segments"])
            for ir in inner_results:
                if ir["segments"]:
                    comb_segs.append({"text": "(", "role": "separator", "en": "("})
                    comb_segs.extend(ir["segments"])
                    comb_segs.append({"text": ")", "role": "separator", "en": ")"})
            has_unk_jp = any(s["role"] == "unknown_jp" for s in comb_segs)
            has_latin = any(s["role"] == "passthrough_latin" for s in comb_segs)
            has_lex = any(
                s["role"] in ("dish", "drink", "ingredient", "preparation", "sauce_flavor", "qualifier", "course_modifier", "other")
                for s in comb_segs
            )
            if not has_lex and not protected and not has_unk_jp and has_latin:
                mode = "latin_only"
            elif not has_lex and not protected:
                mode = "unmatched_jp" if has_unk_jp else "punct_or_other"
            else:
                mode = "compositional_partial_jp" if has_unk_jp else "compositional_full"
            cov_vals = [outer_res["coverage"]] + [ir["coverage"] for ir in inner_results]
            avg_cov = round(sum(cov_vals) / max(1, len(cov_vals)), 3)
            return {
                "raw": raw_text,
                "mode": mode,
                "english": combined_en,
                "segments": comb_segs,
                "coverage": avg_cov,
            }

        # Check if remaining unblocked text (stripped of decor) is a single exact lexicon match!
        rem_chars = [canon[i] for i in range(len(canon)) if not blocked[i]]
        rem_str = "".join(rem_chars).strip(EDGE_BULLET_CHARS)
        if rem_str and rem_str in self.atoms and self.atoms[rem_str].role != "particle":
            a = self.atoms[rem_str]
            segs = self._disambiguate_segments(
                [{"text": rem_str, "role": a.role, "en": a.en}] + [
                    {"text": sp["text"], "role": sp["role"], "en": sp["en"]} for sp in protected
                ],
                canon,
                section_category,
            )
            en = self._assemble_english(segs)
            return {
                "raw": raw_text,
                "mode": "exact_plus_span" if protected else "exact",
                "english": en,
                "segments": segs,
                "coverage": 1.0,
            }

        # Pure price / counter only?
        if not rem_str and protected:
            segs = [{"text": sp["text"], "role": sp["role"], "en": sp["en"]} for sp in protected]
            en = self._assemble_english(segs)
            return {
                "raw": raw_text,
                "mode": "price_or_counter_only",
                "english": en,
                "segments": segs,
                "coverage": 1.0,
            }

        # Priority 3: DP segmentation over remaining spans
        lex_segs = self._segment_dp(canon, blocked)
        all_segs = sorted(
            lex_segs + [{"start": sp["start"], "end": sp["end"], "text": sp["text"], "role": sp["role"], "en": sp["en"]} for sp in protected],
            key=lambda x: x["start"],
        )
        all_segs = self._disambiguate_segments(all_segs, canon, section_category)

        # Compute Japanese-only character coverage (ignoring decor/punct/Latin)
        jp_re = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff]")
        jp_total = len(jp_re.findall(canon))
        jp_unk = sum(len(jp_re.findall(s["text"])) for s in all_segs if s["role"] == "unknown_jp")
        cov = round((jp_total - jp_unk) / jp_total, 3) if jp_total > 0 else 1.0

        has_lex_content = any(s["role"] in ("dish", "drink", "ingredient", "preparation", "sauce_flavor", "qualifier", "course_modifier", "other") for s in all_segs)
        has_unk_jp = any(s["role"] == "unknown_jp" for s in all_segs)
        has_latin = any(s["role"] == "passthrough_latin" for s in all_segs)

        if not has_lex_content and not protected:
            if has_unk_jp:
                mode = "unmatched_jp"
            elif has_latin:
                mode = "latin_only"
            else:
                mode = "punct_or_other"
        elif not has_lex_content and protected:
            mode = "compositional_partial_jp" if has_unk_jp else "price_or_counter_only"
        elif not has_unk_jp:
            mode = "compositional_full"
        else:
            mode = "compositional_partial_jp"

        en = self._assemble_english(all_segs)
        return {
            "raw": raw_text,
            "mode": mode,
            "english": en,
            "segments": [{"text": s["text"], "role": s["role"], "en": s["en"]} for s in all_segs],
            "coverage": cov,
        }

    def _assemble_flat(self, segs: list[dict[str, Any]]) -> tuple[str, list[str], list[str], list[str]]:
        """Assemble a flat list of segments (no の-flip)."""
        qualifiers: list[str] = []
        preps: list[str] = []
        cores: list[str] = []
        sauces: list[str] = []
        courses: list[str] = []
        counters: list[str] = []
        prices: list[str] = []
        metas: list[str] = []

        for s in segs:
            role = s["role"]
            en = s["en"]
            txt = s["text"]

            if role == "price":
                prices.append(en)
            elif role == "number_counter":
                counters.append(en)
            elif role == "meta":
                metas.append(en)
            elif role == "qualifier":
                qualifiers.append(en)
            elif role == "preparation":
                preps.append(en)
            elif role == "sauce_flavor":
                sauces.append(en)
            elif role == "course_modifier":
                courses.append(en)
            elif role == "particle":
                if txt in ("と", "＆", "&") and cores:
                    cores.append("and")
                elif txt in ("風", "仕立て") and cores:
                    cores[-1] = f"{cores[-1]}-style"
                elif txt in ("入り", "入") and cores:
                    sauces.append(cores.pop())
            elif role == "unknown_jp":
                cores.append(f"[{txt}]")
            elif role == "passthrough_latin":
                cores.append(txt)
            elif role == "punct":
                pass
            else:
                cores.append(en)

        while cores and cores[-1] in ("and", ","):
            cores.pop()

        parts: list[str] = []
        if qualifiers:
            parts.append(" ".join(dict.fromkeys(qualifiers)))
        if preps:
            parts.append(" ".join(dict.fromkeys(preps)))
        if cores:
            parts.append(" ".join(cores))
        if sauces:
            sauce_str = ", ".join(dict.fromkeys(sauces))
            if parts:
                parts.append(f"with {sauce_str}")
            else:
                parts.append(sauce_str)
        if courses:
            parts.append(" ".join(dict.fromkeys(courses)))

        clause_str = " ".join(parts).strip()
        return clause_str, counters, metas, prices

    def _assemble_clause(self, segs: list[dict[str, Any]]) -> tuple[str, list[str], list[str], list[str]]:
        """Assemble a clause, applying conditional 'A の B -> B of A' reordering."""
        no_indices = [i for i, s in enumerate(segs) if s["role"] == "particle" and s["text"] == "の"]
        if len(no_indices) == 1:
            idx = no_indices[0]
            left = segs[:idx]
            right = segs[idx + 1:]
            left_content = [s for s in left if s["role"] not in ("price", "meta", "number_counter", "particle")]
            right_content = [s for s in right if s["role"] not in ("price", "meta", "number_counter", "particle")]
            if left_content and right_content:
                right_roles = {s["role"] for s in right_content}
                has_dish_or_sauce_head = bool(right_roles & {"dish", "sauce_flavor"})
                is_pure_prep_or_course = right_roles <= {"preparation", "course_modifier"}
                if has_dish_or_sauce_head and not is_pure_prep_or_course:
                    l_str, l_cnt, l_meta, l_pr = self._assemble_flat(left)
                    r_str, r_cnt, r_meta, r_pr = self._assemble_flat(right)
                    left_has_conj = any(s["text"] in ("と", "＆", "&") for s in left)
                    left_word_count = len(l_str.split())
                    if l_str and r_str and (left_has_conj or left_word_count >= 3):
                        return (
                            f"{r_str} of {l_str}",
                            l_cnt + r_cnt,
                            l_meta + r_meta,
                            l_pr + r_pr,
                        )
        return self._assemble_flat(segs)

    def _assemble_english(self, segs: list[dict[str, Any]]) -> str:
        """Assemble clauses separated by explicit splitters (・, /) independently."""
        clauses: list[tuple[list[dict[str, Any]], str]] = []
        cur: list[dict[str, Any]] = []
        for s in segs:
            if s["role"] == "separator":
                if cur:
                    clauses.append((cur, s["en"]))
                    cur = []
            else:
                cur.append(s)
        if cur:
            clauses.append((cur, ""))

        rendered_clauses: list[tuple[str, str]] = []
        all_counters: list[str] = []
        all_metas: list[str] = []
        all_prices: list[str] = []

        for c_segs, sep_en in clauses:
            c_str, counters, metas, prices = self._assemble_clause(c_segs)
            if c_str:
                rendered_clauses.append((c_str, sep_en))
            all_counters.extend(counters)
            all_metas.extend(metas)
            all_prices.extend(prices)

        out_parts: list[str] = []
        for idx, (c_str, sep_en) in enumerate(rendered_clauses):
            out_parts.append(c_str)
            if idx + 1 < len(rendered_clauses):
                out_parts.append(f" {sep_en or '·'} ")
        main_str = "".join(out_parts).strip()

        if all_counters:
            c_str = ", ".join(all_counters)
            main_str = f"{main_str} ({c_str})" if main_str else c_str
        if all_metas:
            m_str = ", ".join(dict.fromkeys(all_metas))
            main_str = f"{main_str} [{m_str}]" if main_str else m_str
        if all_prices:
            p_str = " / ".join(all_prices)
            main_str = f"{main_str} — {p_str}" if main_str else p_str
        return main_str


def render_html(summary: dict[str, Any], sample_rows: list[dict[str, Any]]) -> str:
    data_json = json.dumps({"summary": summary, "rows": sample_rows}, ensure_ascii=False)
    # Escape </script> safely
    data_json = data_json.replace("</", "<\\/")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Compositional Menu Translation Prototype — Clean Held-Out v3</title>
<style>
  :root {{
    --bg: #0f172a; --card: #1e293b; --muted: #94a3b8; --text: #f1f5f9;
    --border: #334155; --accent: #38bdf8;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); padding: 24px; line-height: 1.45; }}
  h1 {{ margin: 0 0 6px; font-size: 22px; }}
  .sub {{ color: var(--muted); font-size: 13px; margin-bottom: 20px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 12px; margin-bottom: 20px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }}
  .kpi .label {{ color: var(--muted); font-size: 12px; }}
  .kpi .val {{ font-size: 22px; font-weight: 700; margin-top: 4px; }}
  .kpi .pct {{ font-size: 12px; color: var(--accent); }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 16px; background: var(--card); padding: 12px; border-radius: 10px; border: 1px solid var(--border); }}
  input, select {{ background: #0f172a; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 7px 10px; font-size: 13px; }}
  input {{ min-width: 240px; flex: 1; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 14px; font-size: 12px; }}
  .badge {{ display: inline-flex; align-items: center; gap: 4px; padding: 2px 7px; border-radius: 5px; font-size: 11px; font-weight: 600; white-space: nowrap; }}
  .role-dish {{ background: #065f46; color: #a7f3d0; }}
  .role-drink {{ background: #1e3a8a; color: #bfdbfe; }}
  .role-ingredient {{ background: #0f766e; color: #99f6e4; }}
  .role-preparation {{ background: #9a3412; color: #fed7aa; }}
  .role-sauce_flavor {{ background: #854d0e; color: #fef08a; }}
  .role-qualifier {{ background: #581c87; color: #e9d5ff; }}
  .role-course_modifier {{ background: #3730a3; color: #c7d2fe; }}
  .role-particle {{ background: #334155; color: #cbd5e1; }}
  .role-separator {{ background: #475569; color: #f8fafc; }}
  .role-number_counter {{ background: #0369a1; color: #bae6fd; }}
  .role-price {{ background: #14532d; color: #86efac; }}
  .role-meta {{ background: #475569; color: #e2e8f0; }}
  .role-other {{ background: #3f3f46; color: #d4d4d8; }}
  .role-passthrough_latin {{ background: #155e75; color: #a5f3fc; }}
  .role-punct {{ background: #334155; color: #94a3b8; }}
  .role-unknown_jp {{ background: #7f1d1d; color: #fecaca; }}
  .mode-pill {{ font-size: 11px; padding: 2px 7px; border-radius: 999px; font-weight: 600; }}
  .m-exact {{ background: #064e3b; color: #6ee7b7; }}
  .m-exact_plus_span {{ background: #065f46; color: #a7f3d0; }}
  .m-compositional_full {{ background: #1e3a8a; color: #93c5fd; }}
  .m-compositional_partial_jp {{ background: #78350f; color: #fde68a; }}
  .m-price_or_counter_only {{ background: #14532d; color: #86efac; }}
  .m-latin_only {{ background: #155e75; color: #a5f3fc; }}
  .m-punct_or_other {{ background: #334155; color: #cbd5e1; }}
  .m-unmatched_jp {{ background: #7f1d1d; color: #fca5a5; }}
  table {{ width: 100%; border-collapse: collapse; background: var(--card); border-radius: 10px; overflow: hidden; border: 1px solid var(--border); }}
  th, td {{ text-align: left; padding: 10px 12px; border-bottom: 1px solid var(--border); vertical-align: top; font-size: 13px; }}
  th {{ background: #162032; color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: 0.04em; }}
  .jp {{ font-size: 15px; font-weight: 600; }}
  .en {{ font-size: 14px; color: #f8fafc; }}
  .segs {{ display: flex; flex-wrap: wrap; gap: 5px; margin-top: 4px; }}
  .seg-chip {{ display: inline-flex; flex-direction: column; padding: 3px 6px; border-radius: 6px; border: 1px solid rgba(255,255,255,0.08); }}
  .seg-jp {{ font-size: 12px; font-weight: 600; }}
  .seg-en {{ font-size: 10px; opacity: 0.9; }}
  .count-bar {{ color: var(--muted); font-size: 12px; margin-left: auto; }}
</style>
</head>
<body>
  <h1>Compositional Menu Translation Prototype</h1>
  <div class="sub">Evaluated on Clean Held-Out v3 (13,033 real menu crops) using <code>lexicon_index_v5</code> + <code>culinary_menu_v5.db</code> + Kanji/Arabic Price &amp; Counter Parser</div>

  <div class="grid" id="kpis"></div>

  <div class="legend">
    <span class="badge role-dish">dish</span>
    <span class="badge role-drink">drink</span>
    <span class="badge role-ingredient">ingredient</span>
    <span class="badge role-preparation">preparation</span>
    <span class="badge role-sauce_flavor">sauce_flavor</span>
    <span class="badge role-qualifier">qualifier</span>
    <span class="badge role-course_modifier">course_modifier</span>
    <span class="badge role-particle">particle</span>
    <span class="badge role-number_counter">number_counter</span>
    <span class="badge role-price">price</span>
    <span class="badge role-passthrough_latin">passthrough_latin</span>
    <span class="badge role-punct">punct</span>
    <span class="badge role-unknown_jp">unknown_jp</span>
  </div>

  <div class="controls">
    <input id="q" type="text" placeholder="Search Japanese label or English translation..." />
    <select id="modeFilter">
      <option value="all">All Modes</option>
      <option value="compositional_full">Compositional (100% JP Covered)</option>
      <option value="compositional_partial_jp">Compositional (Has Unknown JP)</option>
      <option value="exact">Exact Match</option>
      <option value="exact_plus_span">Exact + Price/Counter</option>
      <option value="price_or_counter_only">Price / Counter Only (incl. Kanji)</option>
      <option value="latin_only">English / Latin Only</option>
      <option value="unmatched_jp">Unmatched JP (0% JP Covered)</option>
    </select>
    <select id="kanjiFilter">
      <option value="all">All Scripts</option>
      <option value="kanji_num">Has Kanji Numerals</option>
    </select>
    <span class="count-bar" id="shownCount"></span>
  </div>

  <table>
    <thead>
      <tr>
        <th style="width:12%">Mode</th>
        <th style="width:22%">Original Crop Label</th>
        <th style="width:36%">Segmented Roles</th>
        <th style="width:30%">Assembled English</th>
      </tr>
    </thead>
    <tbody id="tbody"></tbody>
  </table>

<script>
const PAYLOAD = {data_json};
const S = PAYLOAD.summary;
const ROWS = PAYLOAD.rows;
const KANJI_NUM_RE = /[〇零一二三四五六七八九十百千万]/;

function esc(s) {{
  return String(s || "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}}

function renderKpis() {{
  const total = S.total_crops;
  const mc = S.mode_counts;
  const items = [
    ["Total Held-Out Crops", total, "100%"],
    ["100% JP Covered", S.fully_covered_jp_crops, (S.fully_covered_jp_crops*100/total).toFixed(1) + "% (exact+comp+price+latin)"],
    ["Partial Unknown JP", mc.compositional_partial_jp||0, ((mc.compositional_partial_jp||0)*100/total).toFixed(1) + "%"],
    ["Unmatched JP (0%)", mc.unmatched_jp||0, ((mc.unmatched_jp||0)*100/total).toFixed(1) + "%"],
    ["English / Latin Only", mc.latin_only||0, ((mc.latin_only||0)*100/total).toFixed(1) + "%"],
    ["Avg JP Char Coverage", (S.avg_jp_char_coverage*100).toFixed(1) + "%", "JP chars only"],
    ["Avg Latency", S.avg_ms_per_crop.toFixed(3) + " ms", "pure Python CPU"],
  ];
  document.getElementById("kpis").innerHTML = items.map(([l,v,p]) =>
    `<div class="kpi"><div class="label">${{l}}</div><div class="val">${{v.toLocaleString ? v.toLocaleString() : v}}</div><div class="pct">${{p}}</div></div>`
  ).join("");
}}

function renderTable() {{
  const q = document.getElementById("q").value.trim().toLowerCase();
  const m = document.getElementById("modeFilter").value;
  const kf = document.getElementById("kanjiFilter").value;
  const filtered = ROWS.filter(r => {{
    if (m !== "all" && r.mode !== m) return false;
    if (kf === "kanji_num" && !KANJI_NUM_RE.test(r.raw)) return false;
    if (q && !(r.raw.toLowerCase().includes(q) || r.english.toLowerCase().includes(q))) return false;
    return true;
  }});
  document.getElementById("shownCount").textContent = `Showing ${{filtered.length}} of ${{ROWS.length}} stratified inspection samples`;
  document.getElementById("tbody").innerHTML = filtered.map(r => {{
    const segHtml = r.segments.map(s =>
      `<span class="seg-chip role-${{esc(s.role)}}"><span class="seg-jp">${{esc(s.text)}}</span><span class="seg-en">${{esc(s.role)}}${{s.en ? " · " + esc(s.en) : ""}}</span></span>`
    ).join("");
    return `<tr>
      <td><span class="mode-pill m-${{esc(r.mode)}}">${{esc(r.mode)}}</span><div style="font-size:11px;color:#94a3b8;margin-top:4px">cov: ${{(r.coverage*100).toFixed(0)}}%</div></td>
      <td class="jp">${{esc(r.raw)}}</td>
      <td><div class="segs">${{segHtml}}</div></td>
      <td class="en">${{esc(r.english)}}</td>
    </tr>`;
  }}).join("");
}}

renderKpis();
renderTable();
document.getElementById("q").addEventListener("input", renderTable);
document.getElementById("modeFilter").addEventListener("change", renderTable);
document.getElementById("kanjiFilter").addEventListener("change", renderTable);
</script>
</body>
</html>
"""


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_load = time.perf_counter()
    tr = CompositionalTranslator(LEX_V5_PATH, DB_V5_PATH)
    load_s = time.perf_counter() - t_load

    crops = [json.loads(l) for l in HELDOUT_V3_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]

    t0 = time.perf_counter()
    results = [tr.translate(c["text"]) for c in crops]
    elapsed_s = time.perf_counter() - t0

    mode_counts = Counter(r["mode"] for r in results)
    avg_cov = sum(r["coverage"] for r in results) / max(1, len(results))
    has_unk_jp_crops = sum(1 for r in results if any(s["role"] == "unknown_jp" for s in r["segments"]))
    fully_covered_jp_crops = len(results) - has_unk_jp_crops
    kanji_price_hits = sum(
        1 for r in results
        if any(s["role"] == "price" and re.search(r"[〇零一二三四五六七八九十百千万]", s["text"]) for s in r["segments"])
    )

    summary = {
        "dataset": str(HELDOUT_V3_PATH.relative_to(ROOT)),
        "lexicon": str(LEX_V5_PATH.relative_to(ROOT)),
        "db": str(DB_V5_PATH.relative_to(ROOT)),
        "total_crops": len(results),
        "mode_counts": dict(mode_counts),
        "fully_covered_jp_crops": fully_covered_jp_crops,
        "crops_with_any_unknown_jp": has_unk_jp_crops,
        "avg_jp_char_coverage": round(avg_cov, 4),
        "kanji_price_crops_translated": kanji_price_hits,
        "load_seconds": round(load_s, 3),
        "elapsed_seconds": round(elapsed_s, 3),
        "avg_ms_per_crop": round(1000.0 * elapsed_s / max(1, len(results)), 4),
    }

    # Build a rich stratified 300-crop sample for inspection
    rng = random.Random(20261204)
    by_mode: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        by_mode.setdefault(r["mode"], []).append(r)

    quotas = {
        "compositional_full": 85,
        "compositional_partial_jp": 85,
        "exact_plus_span": 30,
        "exact": 25,
        "price_or_counter_only": 25,
        "latin_only": 20,
        "unmatched_jp": 30,
    }
    sample_rows: list[dict[str, Any]] = []
    for mode, q in quotas.items():
        pool = by_mode.get(mode, [])
        # Deduplicate by raw text for diverse inspection
        uniq_map = {r["raw"]: r for r in pool}
        uniq = list(uniq_map.values())
        # Prioritize interesting kanji-numeral examples in price_or_counter_only and compositional
        if mode == "price_or_counter_only":
            kj = [r for r in uniq if re.search(r"[〇零一二三四五六七八九十百千万]", r["raw"])]
            non_kj = [r for r in uniq if r not in kj]
            take = rng.sample(kj, min(15, len(kj))) + rng.sample(non_kj, min(q - min(15, len(kj)), len(non_kj)))
        else:
            take = rng.sample(uniq, min(q, len(uniq)))
        sample_rows.extend(take)

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "sample_300.json").write_text(json.dumps(sample_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "index.html").write_text(render_html(summary, sample_rows), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\n--- Sample Compositional Full (10) ---")
    for r in [x for x in sample_rows if x["mode"] == "compositional_full"][:10]:
        print(f"  {r['raw']}  =>  {r['english']}")
    print("\n--- Sample Compositional Partial JP (10) ---")
    for r in [x for x in sample_rows if x["mode"] == "compositional_partial_jp"][:10]:
        print(f"  {r['raw']}  =>  {r['english']}")
    print("\n--- Sample Unmatched JP (10) ---")
    for r in [x for x in sample_rows if x["mode"] == "unmatched_jp"][:10]:
        print(f"  {r['raw']}  =>  {r['english']}")
    print("\n--- Sample Kanji Prices/Counters (8) ---")
    kj_samples = [x for x in sample_rows if re.search(r"[〇零一二三四五六七八九十百千万]", x["raw"])][:8]
    for r in kj_samples:
        print(f"  [{r['mode']}] {r['raw']}  =>  {r['english']}")


if __name__ == "__main__":
    main()
