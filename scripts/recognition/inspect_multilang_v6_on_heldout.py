#!/usr/bin/env python3
"""Run multi-language (en, zh-Hans, zh-Hant, ko, de) compositional translation
using candidate `culinary_menu_v6_multilang_20261204.db` on Clean Held-Out v3
(13,033 unseen real menu crops) and build an interactive HTML inspection page.

Outputs to: outputs/recognition/evaluation/ad_hoc/multilang_v6_inspector_20261204/
  - summary.json
  - sample_350.json
  - index.html
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import random
import re
import sqlite3
import sys
import time
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.lexicon_builder import numeral as parse_kanji_numeral
from src.recognition.lexicon_lookup.normalization import canonicalize_text

DB_V6_PATH = ROOT / "data/processed/lexicon/culinary_menu_v6_multilang_20261204.db"
HELDOUT_V3_PATH = ROOT / "data/processed/recognition/clean_heldout_v3_20261203/clean_heldout_v3.jsonl"
OUT_DIR = ROOT / "outputs/recognition/evaluation/ad_hoc/multilang_v6_inspector_20261204"

LANGS = ("en", "zh-Hans", "zh-Hant", "ko", "de")

DECOR_CHARS = " \t\r\n\u3000【】「」『』[]-〜~★☆◆◇■□●○※♪♫◎△▲▽▼<>《》〈〉…‥»«≫≪=＝:："
EDGE_BULLET_CHARS = DECOR_CHARS + "・･"

PARTICLE_ATOMS: dict[str, tuple[str, dict[str, str]]] = {
    "の": ("particle", {"en": "of", "zh-Hans": "的", "zh-Hant": "的", "ko": "의", "de": "von"}),
    "と": ("particle", {"en": "and", "zh-Hans": "与", "zh-Hant": "與", "ko": "와", "de": "und"}),
    "は": ("particle", {"en": "", "zh-Hans": "", "zh-Hant": "", "ko": "", "de": ""}),
    "が": ("particle", {"en": "", "zh-Hans": "", "zh-Hant": "", "ko": "", "de": ""}),
    "を": ("particle", {"en": "", "zh-Hans": "", "zh-Hant": "", "ko": "", "de": ""}),
    "に": ("particle", {"en": "", "zh-Hans": "", "zh-Hant": "", "ko": "", "de": ""}),
    "で": ("particle", {"en": "", "zh-Hans": "", "zh-Hant": "", "ko": "", "de": ""}),
    "な": ("particle", {"en": "", "zh-Hans": "", "zh-Hant": "", "ko": "", "de": ""}),
    "お": ("particle", {"en": "", "zh-Hans": "", "zh-Hant": "", "ko": "", "de": ""}),
    "ご": ("particle", {"en": "", "zh-Hans": "", "zh-Hant": "", "ko": "", "de": ""}),
    "御": ("particle", {"en": "", "zh-Hans": "", "zh-Hant": "", "ko": "", "de": ""}),
    "旨": ("qualifier", {"en": "Savory", "zh-Hans": "鲜美", "zh-Hant": "鮮美", "ko": "감칠맛", "de": "Würzig"}),
    "て": ("particle", {"en": "", "zh-Hans": "", "zh-Hant": "", "ko": "", "de": ""}),
    "一、": ("particle", {"en": "", "zh-Hans": "", "zh-Hant": "", "ko": "", "de": ""}),
    "です": ("particle", {"en": "", "zh-Hans": "", "zh-Hant": "", "ko": "", "de": ""}),
    "です。": ("particle", {"en": "", "zh-Hans": "", "zh-Hant": "", "ko": "", "de": ""}),
    "又は": ("separator", {"en": "or", "zh-Hans": "或", "zh-Hant": "或", "ko": "또는", "de": "oder"}),
    "または": ("separator", {"en": "or", "zh-Hans": "或", "zh-Hant": "或", "ko": "또는", "de": "oder"}),
    "＆": ("particle", {"en": "&", "zh-Hans": "与", "zh-Hant": "與", "ko": "&", "de": "&"}),
    "&": ("particle", {"en": "&", "zh-Hans": "与", "zh-Hant": "與", "ko": "&", "de": "&"}),
    "・": ("separator", {"en": "·", "zh-Hans": "·", "zh-Hant": "·", "ko": "·", "de": "·"}),
    "･": ("separator", {"en": "·", "zh-Hans": "·", "zh-Hant": "·", "ko": "·", "de": "·"}),
    "、": ("separator", {"en": ",", "zh-Hans": "、", "zh-Hant": "、", "ko": ",", "de": ","}),
    "／": ("separator", {"en": "/", "zh-Hans": "/", "zh-Hant": "/", "ko": "/", "de": "/"}),
    "/": ("separator", {"en": "/", "zh-Hans": "/", "zh-Hant": "/", "ko": "/", "de": "/"}),
    "風": ("particle", {"en": "-style", "zh-Hans": "风味", "zh-Hant": "風味", "ko": "풍", "de": "-Art"}),
    "付き": ("particle", {"en": "served with", "zh-Hans": "附", "zh-Hant": "附", "ko": "포함", "de": "mit"}),
    "付": ("particle", {"en": "served with", "zh-Hans": "附", "zh-Hant": "附", "ko": "포함", "de": "mit"}),
    "添え": ("particle", {"en": "served with", "zh-Hans": "配", "zh-Hant": "佐", "ko": "곁들임", "de": "mit"}),
    "入り": ("particle", {"en": "with", "zh-Hans": "含", "zh-Hant": "含", "ko": "함유", "de": "mit"}),
    "税込": ("meta", {"en": "tax incl.", "zh-Hans": "含税", "zh-Hant": "含稅", "ko": "세금 포함", "de": "inkl. MwSt."}),
    "税抜": ("meta", {"en": "tax excl.", "zh-Hans": "不含税", "zh-Hant": "未稅", "ko": "세금 별도", "de": "exkl. MwSt."}),
    "税別": ("meta", {"en": "tax excl.", "zh-Hans": "不含税", "zh-Hant": "未稅", "ko": "세금 별도", "de": "exkl. MwSt."}),
    "円": ("meta", {"en": "Yen", "zh-Hans": "日元", "zh-Hant": "日圓", "ko": "엔", "de": "Yen"}),
    "+税": ("meta", {"en": "+tax", "zh-Hans": "+税", "zh-Hant": "+稅", "ko": "+세금", "de": "+MwSt."}),
    "＋税": ("meta", {"en": "+tax", "zh-Hans": "+税", "zh-Hant": "+稅", "ko": "+세금", "de": "+MwSt."}),
    "各": ("meta", {"en": "each", "zh-Hans": "各", "zh-Hant": "各", "ko": "각", "de": "je"}),
    "全": ("qualifier", {"en": "All", "zh-Hans": "全", "zh-Hant": "全", "ko": "전체", "de": "Alle"}),
    "全て": ("qualifier", {"en": "All", "zh-Hans": "全部", "zh-Hant": "全部", "ko": "모두", "de": "Alle"}),
    "すべて": ("qualifier", {"en": "All", "zh-Hans": "全部", "zh-Hant": "全部", "ko": "모두", "de": "Alle"}),
    "当店": ("qualifier", {"en": "House", "zh-Hans": "本店", "zh-Hant": "本店", "ko": "본점", "de": "Haus-"}),
    "より": ("meta", {"en": "from", "zh-Hans": "起", "zh-Hant": "起", "ko": "부터", "de": "ab"}),
    "あり": ("meta", {"en": "available", "zh-Hans": "有", "zh-Hant": "有", "ko": "있음", "de": "verfügbar"}),
    "お好きな": ("qualifier", {"en": "Choice of", "zh-Hans": "任选", "zh-Hant": "任選", "ko": "선택", "de": "nach Wahl"}),
    "米": ("ingredient", {"en": "Rice", "zh-Hans": "米", "zh-Hant": "米", "ko": "쌀", "de": "Reis"}),
    "麦": ("ingredient", {"en": "Barley", "zh-Hans": "大麦", "zh-Hant": "大麥", "ko": "보리", "de": "Gerste"}),
    "芋": ("ingredient", {"en": "Sweet Potato", "zh-Hans": "红薯", "zh-Hant": "地瓜", "ko": "고구마", "de": "Süßkartoffel"}),
    "刺": ("preparation", {"en": "Sashimi", "zh-Hans": "刺身", "zh-Hant": "生魚片", "ko": "사시미", "de": "Sashimi"}),
    "串": ("preparation", {"en": "Skewer", "zh-Hans": "串", "zh-Hant": "串", "ko": "꼬치", "de": "Spieß"}),
    "天": ("preparation", {"en": "Tempura", "zh-Hans": "天妇罗", "zh-Hant": "天婦羅", "ko": "튀김", "de": "Tempura"}),
    "燗": ("qualifier", {"en": "Warmed", "zh-Hans": "温热", "zh-Hant": "溫熱", "ko": "따뜻한", "de": "Erwärmt"}),
}

COUNTER_UNITS: dict[str, dict[str, str]] = {
    "人前": {"en": "serving(s)", "zh-Hans": "人份", "zh-Hant": "人份", "ko": "인분", "de": "Portion(en)"},
    "名様": {"en": "guest(s)", "zh-Hans": "位", "zh-Hant": "位", "ko": "명", "de": "Person(en)"},
    "名": {"en": "person(s)", "zh-Hans": "位", "zh-Hant": "位", "ko": "명", "de": "Person(en)"},
    "種盛り": {"en": "-kind platter", "zh-Hans": "种拼盘", "zh-Hant": "種拼盤", "ko": "종 모둠", "de": "-fach Platte"},
    "点盛り": {"en": "-item platter", "zh-Hans": "品拼盘", "zh-Hant": "品拼盤", "ko": "종 모둠", "de": "-fach Platte"},
    "種": {"en": "kind(s)", "zh-Hans": "种", "zh-Hant": "種", "ko": "종", "de": "Sorten"},
    "品": {"en": "item(s)", "zh-Hans": "道", "zh-Hant": "道", "ko": "품", "de": "Gerichte"},
    "点": {"en": "item(s)", "zh-Hans": "品", "zh-Hant": "品", "ko": "종", "de": "Stück"},
    "個": {"en": "pc(s)", "zh-Hans": "个", "zh-Hant": "個", "ko": "개", "de": "Stk."},
    "ヶ": {"en": "pc(s)", "zh-Hans": "个", "zh-Hant": "個", "ko": "개", "de": "Stk."},
    "本": {"en": "pc/skewer(s)", "zh-Hans": "串/根", "zh-Hant": "串/支", "ko": "개/꼬치", "de": "Spieß(e)"},
    "枚": {"en": "slice(s)", "zh-Hans": "片", "zh-Hant": "片", "ko": "장", "de": "Scheibe(n)"},
    "切れ": {"en": "piece(s)", "zh-Hans": "块", "zh-Hant": "塊", "ko": "조각", "de": "Stück"},
    "切": {"en": "piece(s)", "zh-Hans": "块", "zh-Hant": "塊", "ko": "조각", "de": "Stück"},
    "貫": {"en": "sushi pc(s)", "zh-Hans": "贯", "zh-Hant": "貫", "ko": "피스", "de": "Nigiri"},
    "皿": {"en": "plate(s)", "zh-Hans": "盘", "zh-Hant": "盤", "ko": "접시", "de": "Teller"},
    "杯": {"en": "glass(es)", "zh-Hans": "杯", "zh-Hant": "杯", "ko": "잔", "de": "Glas"},
    "合": {"en": "go (180ml)", "zh-Hans": "合(180ml)", "zh-Hant": "合(180ml)", "ko": "홉(180ml)", "de": "Go (180ml)"},
    "串": {"en": "skewer(s)", "zh-Hans": "串", "zh-Hant": "串", "ko": "꼬치", "de": "Spieß(e)"},
    "尾": {"en": "whole", "zh-Hans": "尾", "zh-Hant": "尾", "ko": "마리", "de": "Stück"},
    "g": {"en": "g", "zh-Hans": "g", "zh-Hant": "g", "ko": "g", "de": "g"},
    "ml": {"en": "ml", "zh-Hans": "ml", "zh-Hant": "ml", "ko": "ml", "de": "ml"},
    "mL": {"en": "ml", "zh-Hans": "ml", "zh-Hant": "ml", "ko": "ml", "de": "ml"},
    "才": {"en": "yrs old", "zh-Hans": "岁", "zh-Hant": "歲", "ko": "세", "de": "Jahre"},
    "歳": {"en": "yrs old", "zh-Hans": "岁", "zh-Hant": "歲", "ko": "세", "de": "Jahre"},
    "食": {"en": "servings", "zh-Hans": "份", "zh-Hant": "份", "ko": "인분", "de": "Portionen"},
    "分": {"en": "min", "zh-Hans": "分钟", "zh-Hant": "分鐘", "ko": "분", "de": "Min."},
    "時間": {"en": "hr", "zh-Hans": "小时", "zh-Hant": "小時", "ko": "시간", "de": "Std."},
    "粒": {"en": "pc(s)", "zh-Hans": "颗", "zh-Hant": "顆", "ko": "알", "de": "Stk."},
    "種類": {"en": "kind(s)", "zh-Hans": "种", "zh-Hant": "種", "ko": "종류", "de": "Sorten"},
    "ピース": {"en": "pc(s)", "zh-Hans": "块", "zh-Hant": "塊", "ko": "조각", "de": "Stk."},
    "パック": {"en": "pack(s)", "zh-Hans": "盒/包", "zh-Hant": "盒/包", "ko": "팩", "de": "Packung"},
    "玉": {"en": "portion(s)", "zh-Hans": "份/球", "zh-Hant": "份/球", "ko": "인분", "de": "Portion(en)"},
    "カン": {"en": "sushi pc(s)", "zh-Hans": "贯", "zh-Hant": "貫", "ko": "피스", "de": "Nigiri"},
    "匹": {"en": "whole", "zh-Hans": "条/只", "zh-Hant": "尾/隻", "ko": "마리", "de": "Stück"},
    "年": {"en": "yr(s)", "zh-Hans": "年", "zh-Hant": "年", "ko": "년", "de": "Jahre"},
    "日": {"en": "day(s)", "zh-Hans": "天", "zh-Hant": "天", "ko": "일", "de": "Tage"},
    "倍": {"en": "x", "zh-Hans": "倍", "zh-Hant": "倍", "ko": "배", "de": "x"},
    "人分": {"en": "serving(s)", "zh-Hans": "人份", "zh-Hant": "人份", "ko": "인분", "de": "Portion(en)"},
    "度": {"en": "% / °", "zh-Hans": "度", "zh-Hant": "度", "ko": "도", "de": "% / °"},
    "丁": {"en": "block(s)", "zh-Hans": "块", "zh-Hant": "塊", "ko": "모", "de": "Block"},
    "袋": {"en": "bag(s)", "zh-Hans": "袋", "zh-Hant": "袋", "ko": "봉지", "de": "Beutel"},
    "箱": {"en": "box(es)", "zh-Hans": "箱/盒", "zh-Hant": "箱/盒", "ko": "상자", "de": "Box"},
    "缶": {"en": "can(s)", "zh-Hans": "罐", "zh-Hant": "罐", "ko": "캔", "de": "Dose"},
    "瓶": {"en": "bottle(s)", "zh-Hans": "瓶", "zh-Hant": "瓶", "ko": "병", "de": "Flasche"},
    "階": {"en": "F", "zh-Hans": "楼", "zh-Hant": "樓", "ko": "층", "de": "OG"},
    "番": {"en": "#", "zh-Hans": "号", "zh-Hant": "號", "ko": "번", "de": "Nr."},
}

MONTH_NAMES: dict[int, dict[str, str]] = {
    1: {"en": "Jan", "zh-Hans": "1月", "zh-Hant": "1月", "ko": "1월", "de": "Jan."},
    2: {"en": "Feb", "zh-Hans": "2月", "zh-Hant": "2月", "ko": "2월", "de": "Feb."},
    3: {"en": "Mar", "zh-Hans": "3月", "zh-Hant": "3月", "ko": "3월", "de": "März"},
    4: {"en": "Apr", "zh-Hans": "4月", "zh-Hant": "4月", "ko": "4월", "de": "Apr."},
    5: {"en": "May", "zh-Hans": "5月", "zh-Hant": "5月", "ko": "5월", "de": "Mai"},
    6: {"en": "Jun", "zh-Hans": "6月", "zh-Hant": "6月", "ko": "6월", "de": "Juni"},
    7: {"en": "Jul", "zh-Hans": "7月", "zh-Hant": "7月", "ko": "7월", "de": "Juli"},
    8: {"en": "Aug", "zh-Hans": "8月", "zh-Hant": "8月", "ko": "8월", "de": "Aug."},
    9: {"en": "Sep", "zh-Hans": "9月", "zh-Hant": "9月", "ko": "9월", "de": "Sept."},
    10: {"en": "Oct", "zh-Hans": "10月", "zh-Hant": "10月", "ko": "10월", "de": "Okt."},
    11: {"en": "Nov", "zh-Hans": "11月", "zh-Hant": "11月", "ko": "11월", "de": "Nov."},
    12: {"en": "Dec", "zh-Hans": "12月", "zh-Hant": "12月", "ko": "12월", "de": "Dez."},
}

_AR_NUM = r"\d+(?:,\d{3})*(?:\.\d+)?"
_KJ_UNIT = r"[〇零一二三四五六七八九十百千万][〇零一二三四五六七八九十百千万、,]{0,7}"
_COUNTER_ALT = "|".join(sorted(COUNTER_UNITS.keys(), key=len, reverse=True))

WEEKDAY_SHORT: dict[str, dict[str, str]] = {
    "月": {"en": "Mon", "zh-Hans": "周一", "zh-Hant": "週一", "ko": "월", "de": "Mo."},
    "火": {"en": "Tue", "zh-Hans": "周二", "zh-Hant": "週二", "ko": "화", "de": "Di."},
    "水": {"en": "Wed", "zh-Hans": "周三", "zh-Hant": "週三", "ko": "수", "de": "Mi."},
    "木": {"en": "Thu", "zh-Hans": "周四", "zh-Hant": "週四", "ko": "목", "de": "Do."},
    "金": {"en": "Fri", "zh-Hans": "周五", "zh-Hant": "週五", "ko": "금", "de": "Fr."},
    "土": {"en": "Sat", "zh-Hans": "周六", "zh-Hant": "週六", "ko": "토", "de": "Sa."},
    "日": {"en": "Sun", "zh-Hans": "周日", "zh-Hant": "週日", "ko": "일", "de": "So."},
    "祝": {"en": "Hol.", "zh-Hans": "节假日", "zh-Hant": "假日", "ko": "공휴일", "de": "Feiertag"},
}

PROTECTED_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    # Time expressions FIRST (no \b — works glued to Japanese kanji like 更に13:00以降来店で!)
    ("time", re.compile(r"(?<!\d)\d{1,2}[:：]\d{2}(?:\s*[~〜\-]\s*\d{1,2}[:：]\d{2})?(?!\d)")),
    ("time_jp", re.compile(r"(?<!\d)(\d{1,2})時(?:(\d{1,2})分)?")),
    ("time_kj", re.compile(r"(二十[一二三四]?|十[一二三四五六七八九]?|[一二三四五六七八九])時(?:(半|[一二三四五六七八九十]{1,3}分))?")),
    # Abbreviated weekday/holiday lists (e.g. 土・日・祝, 月〜金, 火・水・木)
    ("weekday_list", re.compile(r"(?<![一-龥])([月火水木金土日祝](?:\s*[・･/／、,~〜\-]\s*[月火水木金土日祝])+)(?![一-龥])")),
    # Month / Date (Arabic + Kanji, including ranges like 五月〜九月, 七月七日, 7月30日, 10月)
    ("date_kj_range", re.compile(r"(十二|十一|十|[一二三四五六七八九])月\s*[~〜\-]\s*(十二|十一|十|[一二三四五六七八九])月")),
    ("date_kj_md", re.compile(r"(十二|十一|十|[一二三四五六七八九])月(?:([一二三四五六七八九十]{1,3})日)?")),
    ("date_md", re.compile(r"(?<!\d)(1[0-2]|[1-9])月(?:([1-3]?\d)日)?")),
    # Price delta (e.g. 100円増し, 100円引き)
    ("price_delta", re.compile(rf"({_AR_NUM})\s*円\s*(増し|増|引き|引)")),
    ("price_dual", re.compile(rf"[¥￥]?\s*({_AR_NUM})\s*円?\s*[\(\[]\s*[¥￥]?\s*({_AR_NUM})\s*円?\s*[\)\]]")),
    ("price_ar", re.compile(rf"([+＋])?\s*[¥￥]\s*({_AR_NUM})(?:\s*円)?(?:\s*[-ー〜~])?")),
    ("price_ar", re.compile(rf"([+＋])?\s*({_AR_NUM})\s*(?:円|yen|YEN)(?:\s*[-ー〜~])?")),
    ("price_kj", re.compile(rf"([+＋])?\s*({_KJ_UNIT})\s*円")),
    ("price_kj_tax", re.compile(rf"(税込|税抜|税別)\s*([〇零一二三四五六七八九十百千万、,]{{2,7}})")),
    ("price_kj_bare", re.compile(r"(?<![一-龥])([一二三四五六七八九][、,]?[〇零一二三四五六七八九]{2,3})(?![一-龥])")),
    ("counter_ar", re.compile(rf"({_AR_NUM}(?:\s*[~〜\-]\s*{_AR_NUM})?)\s*({_COUNTER_ALT})")),
    ("counter_kj", re.compile(rf"([一二三四五六七八九十百千]+)\s*({_COUNTER_ALT})")),
    ("price_bare_ar", re.compile(r"(?:^|(?<=\s))([+＋])?(\d{3,5}|\d{1,2},\d{3})(?=\s*$|\s*\()")),
    # Layer 2 atomic number fallback so digits never fuse into unknown_jp
    ("number_bare", re.compile(r"(?<!\d)\d+(?:\.\d+)?(?:\s*[~〜\-]\s*\d+(?:\.\d+)?)?(?!\d)")),
]

JP_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff]")
LATIN_OR_DIGIT_RE = re.compile(r"[A-Za-z0-9]")
VERB_INFLECT_HIRA = set("っいえきげしちびみりれわ")
ALLOWED_1CHAR_CULINARY = set("塩豚鶏牛鯛鮪鯖鯵鮭海老蟹貝卵鍋丼麺焼揚煮蒸冷温大中小並上特肉鴨葱白赤黒生梅")


class MultiLangV6Translator:
    def __init__(self, db_path: Path) -> None:
        self.terms: dict[int, dict[str, Any]] = {}
        self.surface_to_tid: dict[str, int] = {}
        self.sake_by_name: dict[str, dict[str, Any]] = {}
        self.ambiguous_senses: dict[str, dict[str, Any]] = {}
        self._load(db_path)
        self.trie = self._build_trie()

    def _load(self, db_path: Path) -> None:
        con = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True)
        for row in con.execute(
            "SELECT term_id, canonical_jp, reading_hiragana, semantic_role, is_proper_noun, "
            "is_exact_dish, is_notable_specialty, region, season, ingredient_cues_json, refiner_model FROM terms"
        ):
            tid = int(row[0])
            cjp = str(row[1])
            self.terms[tid] = {
                "term_id": tid,
                "canonical_jp": cjp,
                "reading": str(row[2] or ""),
                "role": str(row[3]),
                "is_proper_noun": bool(row[4]),
                "is_exact_dish": bool(row[5]),
                "is_notable_specialty": bool(row[6]),
                "region": str(row[7] or ""),
                "season": str(row[8] or ""),
                "cues": json.loads(row[9] or "[]"),
                "refiner": str(row[10] or ""),
                "trans": {},
                "desc_en": "",
            }
            if len(cjp) >= 2 or (len(cjp) == 1 and "\u4e00" <= cjp <= "\u9fff" and str(row[3]) in ("dish", "ingredient", "preparation", "qualifier", "sauce_flavor", "course_modifier", "meta_phrase", "meta_notice")):
                self.surface_to_tid[cjp] = tid

        for tid, lang, name, desc in con.execute("SELECT term_id, lang, name, description FROM term_translations"):
            rec = self.terms.get(int(tid))
            if rec is not None:
                rec["trans"][str(lang)] = str(name)
                if lang == "en" and desc:
                    rec["desc_en"] = str(desc)

        for al_jp, tid in con.execute("SELECT alias_jp, term_id FROM term_aliases"):
            al = str(al_jp)
            if (len(al) >= 2 or al in ALLOWED_1CHAR_CULINARY) and al not in self.surface_to_tid:
                self.surface_to_tid[al] = int(tid)

        for tjp, def_en, sj in con.execute("SELECT term_jp, default_en, senses_json FROM ambiguous_senses"):
            self.ambiguous_senses[str(tjp)] = {"default": str(def_en), "senses": json.loads(sj)}

        sake_tag_trans: dict[str, dict[str, str]] = {}
        for tjp, lg, lbl in con.execute("SELECT tag_jp, lang, label FROM sake_flavor_tags"):
            sake_tag_trans.setdefault(str(tjp), {})[str(lg)] = str(lbl)
        sake_area_trans: dict[str, dict[str, str]] = {}
        for ajp, lg, lbl in con.execute("SELECT area_jp, lang, label FROM sake_areas"):
            sake_area_trans.setdefault(str(ajp), {})[str(lg)] = str(lbl)

        for row in con.execute(
            "SELECT brand_jp, brewery_jp, area_jp, overall_rank, f1_floral, f2_mellow, f5_dry, f6_light, flavor_tags_jp_json FROM sake_brands"
        ):
            bname = str(row[0])
            area_jp = str(row[2] or "")
            raw_tags = json.loads(row[8] or "[]")[:6]
            self.sake_by_name[bname] = {
                "brand_jp": bname,
                "brewery": str(row[1] or ""),
                "area": area_jp,
                "area_by_lang": sake_area_trans.get(area_jp, {l: area_jp for l in LANGS}),
                "rank": row[3],
                "tags": raw_tags,
                "tags_by_lang": {
                    l: [sake_tag_trans.get(t, {}).get(l, t) for t in raw_tags]
                    for l in LANGS
                },
            }
        con.close()

    def _build_trie(self) -> dict[str, Any]:
        root: dict[str, Any] = {}
        all_keys = set(self.surface_to_tid.keys()) | set(PARTICLE_ATOMS.keys())
        for k in all_keys:
            node = root
            for ch in k:
                node = node.setdefault(ch, {})
            node["$"] = k
        return root

    def _get_atom(self, key: str) -> Optional[dict[str, Any]]:
        if key in PARTICLE_ATOMS:
            role, tr = PARTICLE_ATOMS[key]
            return {"text": key, "role": role, "trans": dict(tr), "is_proper_noun": False, "cues": [], "desc_en": "", "region": "", "season": ""}
        tid = self.surface_to_tid.get(key)
        if tid is not None:
            rec = self.terms[tid]
            return {
                "text": key,
                "canonical_jp": rec["canonical_jp"],
                "role": rec["role"],
                "trans": dict(rec["trans"]),
                "is_proper_noun": rec["is_proper_noun"],
                "is_notable_specialty": rec["is_notable_specialty"],
                "region": rec["region"],
                "season": rec["season"],
                "cues": rec["cues"],
                "desc_en": rec["desc_en"],
            }
        return None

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
                if kind == "counter_kj" and raw_span in self.surface_to_tid:
                    continue
                trans: dict[str, str] = {}
                role = "price"
                try:
                    if kind == "price_dual":
                        v1, v2 = m.group(1), m.group(2)
                        trans = {
                            "en": f"¥{v1} (¥{v2} tax incl.)",
                            "zh-Hans": f"¥{v1} (含税¥{v2})",
                            "zh-Hant": f"¥{v1} (含稅¥{v2})",
                            "ko": f"¥{v1} (세금포함 ¥{v2})",
                            "de": f"¥{v1} (inkl. ¥{v2})",
                        }
                    elif kind == "price_ar":
                        plus = "+" if m.group(1) else ""
                        p = f"{plus}¥{m.group(2)}"
                        trans = {l: p for l in LANGS}
                    elif kind == "price_kj":
                        plus = "+" if m.group(1) else ""
                        val = parse_kanji_numeral(m.group(2))
                        p = f"{plus}¥{val:,}"
                        trans = {l: p for l in LANGS}
                    elif kind == "price_kj_tax":
                        tax_lbl = PARTICLE_ATOMS[m.group(1)][1]
                        val = parse_kanji_numeral(m.group(2))
                        trans = {l: f"{tax_lbl[l]} {val:,}" for l in LANGS}
                    elif kind == "price_kj_bare":
                        val = parse_kanji_numeral(m.group(1))
                        if val < 50 or val > 50000:
                            continue
                        p = f"¥{val:,}"
                        trans = {l: p for l in LANGS}
                    elif kind == "price_bare_ar":
                        plus = "+" if m.group(1) else ""
                        p = f"{plus}¥{m.group(2)}"
                        trans = {l: p for l in LANGS}
                    elif kind == "counter_ar":
                        role = "number_counter"
                        num_str = re.sub(r"\s*[~〜\-]\s*", "–", m.group(1))
                        unit = m.group(2)
                        umap = COUNTER_UNITS.get(unit, {l: unit for l in LANGS})
                        for l in LANGS:
                            u = umap[l]
                            trans[l] = f"{num_str}{u}" if l in ("zh-Hans", "zh-Hant") or unit in ("g", "ml", "mL") else f"{num_str} {u}"
                    elif kind == "counter_kj":
                        role = "number_counter"
                        val = parse_kanji_numeral(m.group(1))
                        unit = m.group(2)
                        umap = COUNTER_UNITS.get(unit, {l: unit for l in LANGS})
                        for l in LANGS:
                            u = umap[l]
                            trans[l] = f"{val}{u}" if l in ("zh-Hans", "zh-Hant") or u.startswith("-") else f"{val} {u}"
                    elif kind == "time":
                        role = "meta"
                        norm_t = raw_span.replace("：", ":")
                        trans = {l: norm_t for l in LANGS}
                    elif kind == "time_jp":
                        role = "meta"
                        hh = int(m.group(1))
                        mm = int(m.group(2)) if m.group(2) else 0
                        tstr = f"{hh:02d}:{mm:02d}"
                        trans = {l: tstr for l in LANGS}
                    elif kind == "time_kj":
                        role = "meta"
                        hh = parse_kanji_numeral(m.group(1))
                        m2 = m.group(2)
                        mm = 30 if m2 == "半" else (parse_kanji_numeral(m2[:-1]) if m2 else 0)
                        tstr = f"{hh:02d}:{mm:02d}"
                        trans = {l: tstr for l in LANGS}
                    elif kind == "weekday_list":
                        role = "qualifier"
                        body = m.group(1)
                        # Preserve range vs list separator
                        is_range = bool(re.search(r"[~〜\-]", body)) and not re.search(r"[・･/／、,]", body)
                        days = re.findall(r"[月火水木金土日祝]", body)
                        sep_ch = "–" if is_range else " · "
                        trans = {l: sep_ch.join(WEEKDAY_SHORT[d][l] for d in days) for l in LANGS}
                    elif kind == "date_kj_range":
                        role = "qualifier"
                        m1 = parse_kanji_numeral(m.group(1))
                        m2 = parse_kanji_numeral(m.group(2))
                        t1 = MONTH_NAMES.get(m1, {l: f"{m1}M" for l in LANGS})
                        t2 = MONTH_NAMES.get(m2, {l: f"{m2}M" for l in LANGS})
                        trans = {l: f"{t1[l]}–{t2[l]}" for l in LANGS}
                    elif kind == "date_kj_md":
                        role = "qualifier"
                        mo = parse_kanji_numeral(m.group(1))
                        dy = parse_kanji_numeral(m.group(2)) if m.group(2) else None
                        m_tr = MONTH_NAMES.get(mo, {l: f"{mo}M" for l in LANGS})
                        if dy:
                            trans = {
                                "en": f"{m_tr['en']} {dy}",
                                "zh-Hans": f"{mo}月{dy}日",
                                "zh-Hant": f"{mo}月{dy}日",
                                "ko": f"{mo}월 {dy}일",
                                "de": f"{dy}. {m_tr['de']}",
                            }
                        else:
                            trans = dict(m_tr)
                    elif kind == "date_md":
                        role = "qualifier"
                        mo = int(m.group(1))
                        dy = m.group(2)
                        m_tr = MONTH_NAMES.get(mo, {l: f"{mo}M" for l in LANGS})
                        if dy:
                            trans = {
                                "en": f"{m_tr['en']} {dy}",
                                "zh-Hans": f"{mo}月{dy}日",
                                "zh-Hant": f"{mo}月{dy}日",
                                "ko": f"{mo}월 {dy}일",
                                "de": f"{dy}. {m_tr['de']}",
                            }
                        else:
                            trans = dict(m_tr)
                    elif kind == "price_delta":
                        role = "price"
                        amt, op = m.group(1), m.group(2)
                        is_plus = op.startswith("増")
                        if is_plus:
                            trans = {l: f"+¥{amt}" for l in LANGS}
                        else:
                            trans = {
                                "en": f"-¥{amt} off",
                                "zh-Hans": f"减¥{amt}",
                                "zh-Hant": f"折抵¥{amt}",
                                "ko": f"¥{amt} 할인",
                                "de": f"-¥{amt}",
                            }
                    elif kind == "number_bare":
                        role = "passthrough_latin"
                        norm_n = re.sub(r"\s*[~〜\-]\s*", "–", raw_span)
                        trans = {l: norm_n for l in LANGS}
                except Exception:
                    continue
                for i in range(s, e):
                    occ[i] = True
                spans.append({"start": s, "end": e, "text": raw_span, "role": role, "trans": trans})
        spans.sort(key=lambda x: x["start"])
        return spans

    def _segment_dp(self, text: str, blocked: list[bool]) -> list[dict[str, Any]]:
        n = len(text)
        hits_by_start: dict[int, list[tuple[int, dict[str, Any]]]] = {}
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
                    k = node["$"]
                    if k.isascii() and k.isalpha():
                        if (i > 0 and text[i - 1].isascii() and text[i - 1].isalpha()) or (
                            j + 1 < n and text[j + 1].isascii() and text[j + 1].isalpha()
                        ):
                            continue
                    if k in ("大", "中", "小", "並", "上", "特"):
                        delims = EDGE_BULLET_CHARS + "、,/／"
                        if not (i == 0 or text[i - 1] in delims or blocked[i - 1] or j + 1 == n or text[j + 1] in delims or blocked[j + 1]):
                            continue
                    if k in ("入", "焼", "揚", "煮", "蒸", "付") and j + 1 < n and text[j + 1] in VERB_INFLECT_HIRA:
                        continue
                    atom = self._get_atom(k)
                    if atom is not None:
                        hits_by_start.setdefault(i, []).append((j + 1, atom))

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
            ch = text[i]
            step = 0.0 if ch in DECOR_CHARS else -0.15
            if dp[i] + step > dp[i + 1]:
                dp[i + 1] = dp[i] + step
                back[i + 1] = (i, "sep" if ch in DECOR_CHARS else "unk", ch)
            for end, atom in hits_by_start.get(i, []):
                L = end - i
                r = atom["role"]
                if r in ("particle", "separator"):
                    score = 0.35 * L
                else:
                    bonus = 0.25 if r in ("dish", "ingredient", "proper_brand") else 0.1
                    score = 1.2 * L - 0.55 - (0.6 if L == 1 else 0.0) + bonus
                if dp[i] + score > dp[end]:
                    dp[end] = dp[i] + score
                    back[end] = (i, "atom", atom)

        raw_segs: list[dict[str, Any]] = []
        cur = n
        while cur > 0:
            prev, kind, payload = back[cur]  # type: ignore[misc]
            if kind == "atom":
                raw_segs.append({**payload, "start": prev, "end": cur})
            elif kind == "unk":
                raw_segs.append({"start": prev, "end": cur, "text": text[prev:cur], "role": "unknown", "trans": {}})
            cur = prev
        raw_segs.reverse()

        merged: list[dict[str, Any]] = []
        for s in raw_segs:
            if s["role"] == "unknown" and merged and merged[-1]["role"] == "unknown" and merged[-1]["end"] == s["start"]:
                merged[-1]["end"] = s["end"]
                merged[-1]["text"] += s["text"]
            else:
                merged.append(s)

        out: list[dict[str, Any]] = []
        for s in merged:
            if s["role"] != "unknown":
                out.append(s)
                continue
            t = s["text"]
            # Layer 2 fallback for remaining pure kanji-numeral spans (only if DP couldn't match a dictionary word!)
            if re.fullmatch(r"[〇零一二三四五六七八九十百千万、,]{2,7}", t):
                try:
                    val = parse_kanji_numeral(t)
                    s["role"] = "passthrough_latin"
                    s["trans"] = {l: f"{val:,}" for l in LANGS}
                    out.append(s)
                    continue
                except Exception:
                    pass
            if JP_RE.search(t):
                s["role"] = "unknown_jp"
            elif LATIN_OR_DIGIT_RE.search(t):
                s["role"] = "passthrough_latin"
                s["trans"] = {l: t for l in LANGS}
            else:
                s["role"] = "punct"
                s["trans"] = {l: "" for l in LANGS}
            out.append(s)
        return out

    def _disambiguate(self, segs: list[dict[str, Any]], full_text: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for s in segs:
            spec = self.ambiguous_senses.get(s["text"])
            if spec is None:
                out.append(s)
                continue
            other = full_text.replace(s["text"], "")
            chosen_en = spec.get("default", s["trans"].get("en", ""))
            for sense in spec.get("senses", []):
                kws = sense.get("when_keywords") or []
                if kws and any(kw in other for kw in kws):
                    chosen_en = sense["en"]
                    break
            tr = dict(s["trans"])
            tr["en"] = chosen_en
            out.append({**s, "trans": tr})
        return out

    def _assemble_lang(self, segs: list[dict[str, Any]], lang: str) -> str:
        # Split on separator
        clauses: list[tuple[list[dict[str, Any]], str]] = []
        cur: list[dict[str, Any]] = []
        for s in segs:
            if s["role"] == "separator":
                if cur:
                    clauses.append((cur, s["trans"].get(lang, "·")))
                    cur = []
            else:
                cur.append(s)
        if cur:
            clauses.append((cur, ""))

        rendered: list[tuple[str, str]] = []
        all_cnt: list[str] = []
        all_meta: list[str] = []
        all_pr: list[str] = []

        for c_segs, sep_str in clauses:
            c_txt, cnts, metas, prs = self._assemble_clause_lang(c_segs, lang)
            if c_txt:
                rendered.append((c_txt, sep_str))
            all_cnt.extend(cnts)
            all_meta.extend(metas)
            all_pr.extend(prs)

        parts: list[str] = []
        for idx, (ct, sep) in enumerate(rendered):
            parts.append(ct)
            if idx + 1 < len(rendered):
                parts.append(f" {sep or '·'} ")
        main = "".join(parts).strip()
        if all_cnt:
            c_str = ", ".join(all_cnt)
            main = f"{main} ({c_str})" if main else c_str
        if all_meta:
            m_str = ", ".join(dict.fromkeys(all_meta))
            main = f"{main} [{m_str}]" if main else m_str
        if all_pr:
            p_str = " / ".join(all_pr)
            main = f"{main} — {p_str}" if main else p_str
        return main

    def _assemble_clause_lang(self, segs: list[dict[str, Any]], lang: str) -> tuple[str, list[str], list[str], list[str]]:
        cnts: list[str] = []
        metas: list[str] = []
        prs: list[str] = []
        # Head-final languages (zh-Hans, zh-Hant, ko): preserve JP order directly!
        if lang in ("zh-Hans", "zh-Hant", "ko"):
            toks: list[str] = []
            for s in segs:
                r = s["role"]
                val = s["trans"].get(lang) or s["trans"].get("en") or ""
                if r == "price":
                    prs.append(val)
                elif r == "number_counter":
                    cnts.append(val)
                elif r == "meta":
                    metas.append(val)
                elif r == "punct":
                    continue
                elif r == "unknown_jp":
                    toks.append(f"[{s['text']}]")
                elif r == "particle":
                    if s["text"] == "の":
                        continue
                    if val:
                        toks.append(val)
                elif val:
                    toks.append(val)
            joiner = "" if lang in ("zh-Hans", "zh-Hant") else " "
            return joiner.join(toks).strip(), cnts, metas, prs

        # Hybrid head-reordering for EN and DE
        quals, preps, cores, sauces, courses = [], [], [], [], []
        for s in segs:
            r = s["role"]
            val = s["trans"].get(lang) or s["trans"].get("en") or ""
            if r == "price":
                prs.append(val)
            elif r == "number_counter":
                cnts.append(val)
            elif r == "meta":
                metas.append(val)
            elif r == "punct":
                continue
            elif r in ("qualifier", "proper_origin"):
                quals.append(val)
            elif r == "preparation":
                preps.append(val)
            elif r == "sauce_flavor":
                sauces.append(val)
            elif r == "course_modifier":
                courses.append(val)
            elif r == "particle":
                if s["text"] in ("と", "＆", "&") and cores:
                    cores.append("and" if lang == "en" else "und")
                elif s["text"] == "風" and cores:
                    cores[-1] = f"{cores[-1]}{val}"
            elif r == "unknown_jp":
                cores.append(f"[{s['text']}]")
            elif val:
                cores.append(val)
        while cores and cores[-1] in ("and", "und"):
            cores.pop()
        out: list[str] = []
        if quals:
            out.append(" ".join(dict.fromkeys(quals)))
        if preps:
            out.append(" ".join(dict.fromkeys(preps)))
        if cores:
            out.append(" ".join(cores))
        if sauces:
            w = "with" if lang == "en" else "mit"
            s_str = ", ".join(dict.fromkeys(sauces))
            out.append(f"{w} {s_str}" if out else s_str)
        if courses:
            out.append(" ".join(dict.fromkeys(courses)))
        return " ".join(out).strip(), cnts, metas, prs

    def _find_sake_card(self, canon: str, segs: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
        for s in segs:
            if s["text"] in self.sake_by_name and s["role"] in ("proper_brand", "dish"):
                return self.sake_by_name[s["text"]]
        if canon in self.sake_by_name:
            return self.sake_by_name[canon]
        return None

    def translate(self, raw_text: str) -> dict[str, Any]:
        canon = canonicalize_text(raw_text).strip(EDGE_BULLET_CHARS)
        if not canon:
            return {"raw": raw_text, "mode": "empty", "translations": {l: "" for l in LANGS}, "segments": [], "coverage": 1.0, "cues": [], "desc_en": "", "region": "", "season": "", "sake_card": None}

        # Exact match
        atom = self._get_atom(canon)
        if atom is not None and atom["role"] not in ("particle", "separator"):
            segs = self._disambiguate([atom], canon)
            tr = {l: segs[0]["trans"].get(l, segs[0]["trans"].get("en", "")) for l in LANGS}
            return {
                "raw": raw_text,
                "mode": "exact",
                "translations": tr,
                "segments": [{"text": canon, "role": segs[0]["role"], "en": tr["en"], "is_proper_noun": segs[0]["is_proper_noun"]}],
                "coverage": 1.0,
                "cues": segs[0].get("cues", []),
                "desc_en": segs[0].get("desc_en", ""),
                "region": segs[0].get("region", ""),
                "season": segs[0].get("season", ""),
                "sake_card": self._find_sake_card(canon, segs),
            }

        protected = self._extract_protected(canon)
        blocked = [False] * len(canon)
        for sp in protected:
            for i in range(sp["start"], sp["end"]):
                blocked[i] = True

        # Balanced non-price parenthetical sub-clauses
        paren_matches = [
            m for m in re.finditer(r"\(([^()]+)\)", canon)
            if not any(blocked[i] for i in range(m.start(), m.end()))
        ]
        if paren_matches:
            outer_chars = list(canon)
            inner_res: list[dict[str, Any]] = []
            for m in paren_matches:
                for i in range(m.start(), m.end()):
                    outer_chars[i] = " "
                itxt = m.group(1).strip()
                if itxt:
                    inner_res.append(self.translate(itxt))
            outer_txt = re.sub(r"\s{2,}", " ", "".join(outer_chars)).strip()
            ores = self.translate(outer_txt) if outer_txt else {
                "mode": "empty", "translations": {l: "" for l in LANGS}, "segments": [], "coverage": 1.0, "cues": [], "desc_en": "", "region": "", "season": "", "sake_card": None
            }
            comb_tr: dict[str, str] = {}
            for l in LANGS:
                oen = ores["translations"][l]
                pstrs = [f"({ir['translations'][l]})" for ir in inner_res if ir["translations"][l]]
                if pstrs:
                    pj = " ".join(pstrs)
                    if " — " in oen:
                        hd, tl = oen.split(" — ", 1)
                        comb_tr[l] = f"{hd} {pj} — {tl}".strip()
                    elif oen:
                        comb_tr[l] = f"{oen} {pj}".strip()
                    else:
                        comb_tr[l] = pj
                else:
                    comb_tr[l] = oen

            comb_segs = list(ores["segments"])
            for ir in inner_res:
                if ir["segments"]:
                    comb_segs.append({"text": "(", "role": "separator", "en": "(", "is_proper_noun": False})
                    comb_segs.extend(ir["segments"])
                    comb_segs.append({"text": ")", "role": "separator", "en": ")", "is_proper_noun": False})
            has_unk_jp = any(s["role"] == "unknown_jp" for s in comb_segs)
            has_latin = any(s["role"] == "passthrough_latin" for s in comb_segs)
            has_lex = any(s["role"] in ("dish", "ingredient", "preparation", "sauce_flavor", "qualifier", "course_modifier", "proper_brand", "proper_origin", "proper_shop", "meta_notice", "meta_phrase") for s in comb_segs)
            mode = "latin_only" if (not has_lex and not protected and not has_unk_jp and has_latin) else (
                ("unmatched_jp" if has_unk_jp else "punct_or_other") if (not has_lex and not protected) else (
                    "compositional_partial_jp" if has_unk_jp else "compositional_full"
                )
            )
            cues = sorted(set(ores.get("cues", []) + [c for ir in inner_res for c in ir.get("cues", [])]))
            cov = round(sum([ores["coverage"]] + [ir["coverage"] for ir in inner_res]) / (1 + len(inner_res)), 3)
            return {
                "raw": raw_text,
                "mode": mode,
                "translations": comb_tr,
                "segments": comb_segs,
                "coverage": cov,
                "cues": cues,
                "desc_en": ores.get("desc_en", ""),
                "region": ores.get("region", ""),
                "season": ores.get("season", ""),
                "sake_card": ores.get("sake_card") or next((ir["sake_card"] for ir in inner_res if ir.get("sake_card")), None),
            }

        rem_str = "".join(canon[i] for i in range(len(canon)) if not blocked[i]).strip(EDGE_BULLET_CHARS)
        if not rem_str and protected:
            tr = {l: self._assemble_lang(protected, l) for l in LANGS}
            return {
                "raw": raw_text,
                "mode": "price_or_counter_only",
                "translations": tr,
                "segments": [{"text": sp["text"], "role": sp["role"], "en": sp["trans"]["en"], "is_proper_noun": False} for sp in protected],
                "coverage": 1.0,
                "cues": [],
                "desc_en": "",
                "region": "",
                "season": "",
                "sake_card": None,
            }

        lex_segs = self._segment_dp(canon, blocked)
        all_segs = sorted(lex_segs + protected, key=lambda x: x["start"])
        all_segs = self._disambiguate(all_segs, canon)

        jp_tot = len(JP_RE.findall(canon))
        jp_unk = sum(len(JP_RE.findall(s["text"])) for s in all_segs if s["role"] == "unknown_jp")
        cov = round((jp_tot - jp_unk) / jp_tot, 3) if jp_tot > 0 else 1.0

        has_unk_jp = any(s["role"] == "unknown_jp" for s in all_segs)
        has_latin = any(s["role"] == "passthrough_latin" for s in all_segs)
        has_lex = any(s["role"] in ("dish", "ingredient", "preparation", "sauce_flavor", "qualifier", "course_modifier", "proper_brand", "proper_origin", "proper_shop", "meta_notice", "meta_phrase") for s in all_segs)

        if not has_lex and not protected:
            mode = "unmatched_jp" if has_unk_jp else ("latin_only" if has_latin else "punct_or_other")
        elif not has_lex and protected:
            mode = "compositional_partial_jp" if has_unk_jp else "price_or_counter_only"
        elif not has_unk_jp:
            mode = "compositional_full"
        else:
            mode = "compositional_partial_jp"

        tr = {l: self._assemble_lang(all_segs, l) for l in LANGS}
        cues = sorted({c for s in all_segs for c in (s.get("cues") or [])})
        desc_en = next((s.get("desc_en", "") for s in all_segs if s.get("desc_en")), "")
        region = next((s.get("region", "") for s in all_segs if s.get("region")), "")
        season = next((s.get("season", "") for s in all_segs if s.get("season")), "")
        return {
            "raw": raw_text,
            "mode": mode,
            "translations": tr,
            "segments": [{"text": s["text"], "role": s["role"], "en": s["trans"].get("en", ""), "is_proper_noun": bool(s.get("is_proper_noun"))} for s in all_segs],
            "coverage": cov,
            "cues": cues,
            "desc_en": desc_en,
            "region": region,
            "season": season,
            "sake_card": self._find_sake_card(canon, all_segs),
        }


def render_html(summary: dict[str, Any], sample_rows: list[dict[str, Any]]) -> str:
    data_json = json.dumps({"summary": summary, "rows": sample_rows}, ensure_ascii=False).replace("</", "<\\/")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Multi-Language v6 Menu Translator Inspector — Clean Held-Out v3</title>
<style>
  :root {{ --bg: #0f172a; --card: #1e293b; --muted: #94a3b8; --text: #f1f5f9; --border: #334155; --accent: #38bdf8; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); padding: 22px; line-height: 1.45; }}
  h1 {{ margin: 0 0 6px; font-size: 22px; }}
  .sub {{ color: var(--muted); font-size: 13px; margin-bottom: 16px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 10px; margin-bottom: 16px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }}
  .kpi .label {{ color: var(--muted); font-size: 12px; }}
  .kpi .val {{ font-size: 21px; font-weight: 700; margin-top: 4px; }}
  .kpi .pct {{ font-size: 11px; color: var(--accent); margin-top: 2px; }}
  .lang-bar {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; align-items: center; }}
  .lang-btn {{ background: var(--card); color: var(--muted); border: 1px solid var(--border); border-radius: 8px; padding: 7px 14px; cursor: pointer; font-weight: 700; font-size: 13px; }}
  .lang-btn.active {{ background: #0284c7; color: #fff; border-color: #38bdf8; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 14px; background: var(--card); padding: 12px; border-radius: 10px; border: 1px solid var(--border); }}
  input, select {{ background: #0f172a; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 7px 10px; font-size: 13px; }}
  input {{ min-width: 240px; flex: 1; }}
  .badge {{ display: inline-block; padding: 2px 6px; border-radius: 5px; font-size: 10px; font-weight: 700; margin: 1px 2px 1px 0; }}
  .role-dish {{ background: #065f46; color: #a7f3d0; }}
  .role-ingredient {{ background: #0f766e; color: #99f6e4; }}
  .role-preparation {{ background: #9a3412; color: #fed7aa; }}
  .role-sauce_flavor {{ background: #854d0e; color: #fef08a; }}
  .role-qualifier {{ background: #581c87; color: #e9d5ff; }}
  .role-course_modifier {{ background: #3730a3; color: #c7d2fe; }}
  .role-proper_origin {{ background: #0369a1; color: #bae6fd; }}
  .role-proper_brand {{ background: #1d4ed8; color: #dbeafe; }}
  .role-proper_shop {{ background: #4338ca; color: #e0e7ff; }}
  .role-meta_notice, .role-meta_phrase, .role-meta {{ background: #475569; color: #f1f5f9; }}
  .role-particle, .role-separator {{ background: #334155; color: #cbd5e1; }}
  .role-number_counter {{ background: #0369a1; color: #bae6fd; }}
  .role-price {{ background: #14532d; color: #86efac; }}
  .role-passthrough_latin {{ background: #155e75; color: #a5f3fc; }}
  .role-punct {{ background: #334155; color: #94a3b8; }}
  .role-unknown_jp {{ background: #7f1d1d; color: #fecaca; }}
  .pn-badge {{ background: #f59e0b; color: #0f172a; }}
  .cue-badge {{ background: #7f1d1d; color: #fecaca; }}
  .sake-card {{ margin-top: 6px; padding: 6px 8px; border-radius: 6px; background: #172554; border: 1px solid #1d4ed8; font-size: 11px; color: #dbeafe; }}
  .spec-card {{ margin-top: 4px; font-size: 11px; color: #cbd5e1; }}
  .chip {{ display: inline-flex; flex-direction: column; padding: 3px 6px; border-radius: 6px; margin: 2px 3px 2px 0; border: 1px solid rgba(255,255,255,0.08); }}
  .chip-jp {{ font-size: 12px; font-weight: 700; }}
  .chip-en {{ font-size: 10px; opacity: 0.9; }}
  .mode-pill {{ font-size: 11px; padding: 2px 7px; border-radius: 999px; font-weight: 600; }}
  .m-exact {{ background: #064e3b; color: #6ee7b7; }}
  .m-compositional_full {{ background: #1e3a8a; color: #93c5fd; }}
  .m-compositional_partial_jp {{ background: #78350f; color: #fde68a; }}
  .m-price_or_counter_only {{ background: #14532d; color: #86efac; }}
  .m-latin_only {{ background: #155e75; color: #a5f3fc; }}
  .m-unmatched_jp {{ background: #7f1d1d; color: #fca5a5; }}
  table {{ width: 100%; border-collapse: collapse; background: var(--card); border-radius: 10px; overflow: hidden; border: 1px solid var(--border); }}
  th, td {{ text-align: left; padding: 9px 11px; border-bottom: 1px solid var(--border); vertical-align: top; font-size: 13px; }}
  th {{ background: #162032; color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; }}
  .jp {{ font-size: 15px; font-weight: 700; }}
  .tr-main {{ font-size: 15px; font-weight: 600; color: #f8fafc; }}
  .count-bar {{ color: var(--muted); font-size: 12px; margin-left: auto; }}
  .footer {{ margin-top: 14px; font-size: 11px; color: var(--muted); }}
</style>
</head>
<body>
  <h1>Multi-Language v6 Menu Translator Inspector (Clean Held-Out v3)</h1>
  <div class="sub">Powered by candidate <code>culinary_menu_v6_multilang_20261204.db</code> (48,996 terms · 5 languages · 47,133 aliases · 3,211 Sakenowa sake tasting cards)</div>

  <div class="grid" id="kpis"></div>

  <div class="lang-bar">
    <span style="font-size:12px;color:#94a3b8;font-weight:600">Target Language:</span>
    <button class="lang-btn active" onclick="setLang('en', this)">English (EN)</button>
    <button class="lang-btn" onclick="setLang('zh-Hans', this)">简体中文 (ZH-Hans)</button>
    <button class="lang-btn" onclick="setLang('zh-Hant', this)">繁體中文 (ZH-Hant TW)</button>
    <button class="lang-btn" onclick="setLang('ko', this)">한국어 (KO)</button>
    <button class="lang-btn" onclick="setLang('de', this)">Deutsch (DE)</button>
  </div>

  <div class="controls">
    <input id="q" type="text" placeholder="Search Japanese label or translation..." />
    <select id="modeFilter">
      <option value="unmatched_jp" selected>Unmatched JP (0%) — ALL Unique</option>
      <option value="all">All Modes</option>
      <option value="exact">Exact Match</option>
      <option value="compositional_full">Compositional (100% JP Covered)</option>
      <option value="compositional_partial_jp">Compositional (Has Unknown JP)</option>
      <option value="price_or_counter_only">Price / Counter Only</option>
      <option value="latin_only">English / Latin Only</option>
    </select>
    <select id="specialFilter">
      <option value="all">All Samples</option>
      <option value="has_sake">Has Sakenowa Sake Card</option>
      <option value="has_proper">Has Proper Noun</option>
      <option value="has_cues">Has Ingredient Cues</option>
      <option value="has_desc">Has Specialty Description</option>
    </select>
    <span class="count-bar" id="shownCount"></span>
  </div>

  <table>
    <thead>
      <tr>
        <th style="width:11%">Mode</th>
        <th style="width:21%">Original Crop Label</th>
        <th style="width:35%">Segmented Roles &amp; Cues</th>
        <th style="width:33%">Translated Output (<span id="langHdr">EN</span>)</th>
      </tr>
    </thead>
    <tbody id="tbody"></tbody>
  </table>

  <div id="moreWrap" style="margin-top:12px;text-align:center"></div>
  <div class="footer">Sake tasting chart &amp; flavor tag data: さけのわデータ (<a href="https://sakenowa.com" target="_blank" style="color:#38bdf8">https://sakenowa.com</a>) のデータを加工して利用しています。</div>

<script>
const P = {data_json};
const S = P.summary;
const ROWS = P.rows;
let activeLang = "en";
let displayLimit = 300;

function esc(s) {{ return String(s || "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;"); }}

function setLang(l, btn) {{
  activeLang = l;
  document.querySelectorAll(".lang-btn").forEach(b => b.classList.remove("active"));
  btn.classList.add("active");
  document.getElementById("langHdr").textContent = l.toUpperCase();
  renderTable();
}}

function renderKpis() {{
  const total = S.total_crops;
  const mc = S.mode_counts;
  const items = [
    ["100% JP Covered", S.fully_covered_jp_crops.toLocaleString(), `${{(S.fully_covered_jp_crops*100/total).toFixed(1)}}% (was 76.9% in v5)`],
    ["Exact Match", (mc.exact||0).toLocaleString(), `${{((mc.exact||0)*100/total).toFixed(1)}}% (was 23.0% in v5)`],
    ["Compositional Full", (mc.compositional_full||0).toLocaleString(), `${{((mc.compositional_full||0)*100/total).toFixed(1)}}%`],
    ["Partial Unknown JP", (mc.compositional_partial_jp||0).toLocaleString(), `${{((mc.compositional_partial_jp||0)*100/total).toFixed(1)}}% (was 17.6%)`],
    ["Unmatched JP (0%)", (mc.unmatched_jp||0).toLocaleString(), `${{((mc.unmatched_jp||0)*100/total).toFixed(1)}}% (was 5.5%)`],
    ["Avg JP Char Coverage", `${{(S.avg_jp_char_coverage*100).toFixed(1)}}%`, "was 87.8% in v5"],
    ["Avg Latency", `${{S.avg_ms_per_crop.toFixed(3)}} ms`, "5 langs simultaneous"],
  ];
  document.getElementById("kpis").innerHTML = items.map(([l,v,p]) =>
    `<div class="kpi"><div class="label">${{l}}</div><div class="val">${{v}}</div><div class="pct">${{p}}</div></div>`
  ).join("");
}}

function renderTable() {{
  const q = document.getElementById("q").value.trim().toLowerCase();
  const mf = document.getElementById("modeFilter").value;
  const sf = document.getElementById("specialFilter").value;
  const filtered = ROWS.filter(r => {{
    if (mf !== "all" && r.mode !== mf) return false;
    if (sf === "has_sake" && !r.sake_card) return false;
    if (sf === "has_proper" && !r.segments.some(s => s.is_proper_noun)) return false;
    if (sf === "has_cues" && !(r.cues || []).length) return false;
    if (sf === "has_desc" && !(r.desc_en || "").trim()) return false;
    if (q) {{
      const hay = [r.raw, r.translations[activeLang], r.translations.en, r.desc_en].join(" ").toLowerCase();
      if (!hay.includes(q)) return false;
    }}
    return true;
  }});
  const totalMatch = filtered.length;
  const slice = filtered.slice(0, displayLimit);
  document.getElementById("shownCount").textContent = `Showing ${{slice.length}} of ${{totalMatch.toLocaleString()}} matching (out of ${{ROWS.length.toLocaleString()}} ALL unique Clean Held-Out v3 crops)`;
  document.getElementById("tbody").innerHTML = slice.map(r => {{
    const segs = r.segments.map(s => {{
      const pn = s.is_proper_noun ? " ★" : "";
      return `<span class="chip role-${{esc(s.role)}}"><span class="chip-jp">${{esc(s.text)}}${{pn}}</span><span class="chip-en">${{esc(s.role)}}${{s.en ? " · " + esc(s.en) : ""}}</span></span>`;
    }}).join("");
    const cues = (r.cues || []).map(c => `<span class="badge cue-badge">${{esc(c)}}</span>`).join("");
    const regSea = [r.region, r.season].filter(Boolean).join(" · ");
    const specHtml = (r.desc_en || regSea) ? `<div class="spec-card">${{regSea ? `<span class="badge pn-badge">${{esc(regSea)}}</span> ` : ""}}${{esc(r.desc_en)}}</div>` : "";
    const sc = r.sake_card;
    const scArea = sc ? ((sc.area_by_lang && sc.area_by_lang[activeLang]) || sc.area) : "";
    const scTags = sc ? ((sc.tags_by_lang && sc.tags_by_lang[activeLang]) || sc.tags || []) : [];
    const sakeHtml = sc ? `<div class="sake-card">🍶 <strong>${{esc(sc.brand_jp)}}</strong> (${{esc(scArea)}}${{sc.rank ? " · Rank #" + sc.rank : ""}})<br/>${{esc(scTags.join(" · "))}}</div>` : "";
    return `<tr>
      <td><span class="mode-pill m-${{esc(r.mode)}}">${{esc(r.mode)}}</span><div style="font-size:11px;color:#94a3b8;margin-top:4px">JP cov: ${{(r.coverage*100).toFixed(0)}}%</div></td>
      <td class="jp">${{esc(r.raw)}}</td>
      <td><div>${{segs}}</div>${{cues ? `<div style="margin-top:4px">${{cues}}</div>` : ""}}</td>
      <td><div class="tr-main">${{esc(r.translations[activeLang])}}</div>${{specHtml}}${{sakeHtml}}</td>
    </tr>`;
  }}).join("");
  const mw = document.getElementById("moreWrap");
  if (totalMatch > displayLimit) {{
    mw.innerHTML = `<button class="lang-btn active" onclick="displayLimit += 300; renderTable();">Show more (+300 of ${{(totalMatch - displayLimit).toLocaleString()}} remaining)</button>`;
  }} else {{
    mw.innerHTML = "";
  }}
}}

renderKpis();
renderTable();
document.getElementById("q").addEventListener("input", () => {{ displayLimit = 300; renderTable(); }});
document.getElementById("modeFilter").addEventListener("change", () => {{ displayLimit = 300; renderTable(); }});
document.getElementById("specialFilter").addEventListener("change", () => {{ displayLimit = 300; renderTable(); }});
</script>
</body>
</html>
"""


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_load = time.perf_counter()
    tr = MultiLangV6Translator(DB_V6_PATH)
    load_s = time.perf_counter() - t_load

    crops = [json.loads(l)["text"].strip() for l in HELDOUT_V3_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    t0 = time.perf_counter()
    results = [tr.translate(c) for c in crops]
    elapsed = time.perf_counter() - t0

    mode_counts = Counter(r["mode"] for r in results)
    has_unk_jp = sum(1 for r in results if any(s["role"] == "unknown_jp" for s in r["segments"]))
    fully_covered = len(results) - has_unk_jp
    avg_cov = sum(r["coverage"] for r in results) / max(1, len(results))
    sake_cards_hit = sum(1 for r in results if r.get("sake_card") is not None)

    summary = {
        "db": str(DB_V6_PATH.relative_to(ROOT)),
        "total_crops": len(results),
        "mode_counts": dict(mode_counts),
        "fully_covered_jp_crops": fully_covered,
        "fully_covered_jp_pct": round(100.0 * fully_covered / len(results), 2),
        "crops_with_any_unknown_jp": has_unk_jp,
        "avg_jp_char_coverage": round(avg_cov, 4),
        "sake_cards_matched": sake_cards_hit,
        "load_seconds": round(load_s, 3),
        "elapsed_seconds": round(elapsed, 3),
        "avg_ms_per_crop": round(1000.0 * elapsed / len(results), 4),
    }

    # Include ALL unique Clean Held-Out v3 crops so the user can search the entire benchmark
    seen_raw: set[str] = set()
    sample_rows: list[dict[str, Any]] = []
    for r in results:
        if r["raw"] not in seen_raw:
            seen_raw.add(r["raw"])
            sample_rows.append(r)

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "all_unique_crops.json").write_text(json.dumps(sample_rows, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "index.html").write_text(render_html(summary, sample_rows), encoding="utf-8")
    print(f"Embedded {len(sample_rows)} unique crops into index.html ({(OUT_DIR / 'index.html').stat().st_size / (1024*1024):.2f} MB)")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
