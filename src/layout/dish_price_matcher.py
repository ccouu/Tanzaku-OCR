"""Enhanced tilt-invariant Dish-to-Price Matching Engine (v2).

Tackles real Japanese menu geometry & text patterns:
  1. Inline / embedded prices inside dish labels (e.g. `生ビール 550円`, `枝豆480`,
     `刺身盛 1,280円(税込1,408円)`, `小480/大680`, `鯛西京焼き七八〇円`, `時価`),
     safely ignoring dish counts/units (`2種盛り`, `3本`, `5貫`, `180ml`, `300g`).
  2. Vertical dish followed by HORIZONTAL price tag (`d.ori=1, p.ori=0`), using
     exact projected half-extents along `d.u` and `d.v` and relaxed lateral/scale
     tolerances for small horizontal numbers under tall vertical dish names.
  3. Vertical dish -> vertical price (`v_below_v_price`, `v_left` traditional R->L).
  4. Horizontal dish -> horizontal price (`h_right`, `h_below`, `h_left` fallback),
     plus aligned price-column detection for wide-gap table/dotted-leader menus.
  5. Tax-included / tax-excluded companion price fusion (`680` + `(748)` or
     `680円` + `税込748円`, 8%-10% JP tax ratio) BEFORE Hungarian matching so
     companion prices are never stolen by adjacent unpriced dishes.
  6. Kanji numerals (`五八〇円`, `七百円`, `一、二〇〇円`) & `時価` (Market Price).
  7. Multi-tier 1-to-many prices (`グラス/ボトル`, `並/上/特上`, `小/中/大`)
     + column-header tier propagation.
  8. Uniform / shared prices (`全品380円`, `各500円`, `均一450円`) propagated to
     unpriced dishes in the same section or adjacent shared block.
  9. Wrapped 2-line dish names (H & V) and smaller-font description attachment.
 10. Non-dish notice/metadata filtering (`※税込`, `お通し`, `チャージ`, phone/dates).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
import re
import sqlite3
from typing import Any

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

from src.layout.item_grouping import (
    PURE_SECTION_HEADINGS,
    TIER_TOKENS,
    _BoxGeom,
    _apply_virtual_deskew,
    _build_box_geom,
    _estimate_page_angle_rad,
    _hungarian_min_cost,
    _match_heading_category,
)
from src.layout.schema import RegionInput


def _polygon_to_quad(polygon: list[list[float]]) -> list[list[float]]:
    """Convert any N-point contour polygon (e.g. DBNet/PP-OCRv6 30-50pt) to its 4-corner min-area OBB."""
    arr = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
    if len(arr) <= 4:
        return arr.tolist()
    if cv2 is not None:
        rect = cv2.minAreaRect(arr)
        box = cv2.boxPoints(rect)
        return box.astype(np.float64).tolist()
    # Pure-NumPy PCA fallback
    c = arr.mean(axis=0)
    rel = arr - c
    _, _, vt = np.linalg.svd(rel, full_matrices=False)
    proj = rel @ vt.T
    x0, y0 = proj.min(axis=0)
    x1, y1 = proj.max(axis=0)
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)
    return (corners @ vt + c).tolist()


def _build_box_geom_any_poly(inp: RegionInput) -> _BoxGeom:
    if len(inp.polygon) != 4:
        quad_inp = RegionInput(
            crop_id=inp.crop_id,
            text=inp.text,
            polygon=_polygon_to_quad(inp.polygon),
            orientation_flag=inp.orientation_flag,
            confidence=inp.confidence,
        )
        g = _build_box_geom(quad_inp)
        g.inp = inp
        return g
    return _build_box_geom(inp)

# ---------------------------------------------------------------------------
# 1. Text & Price Parsing Helpers (Arabic, Fullwidth, Kanji, Tax-pair, Tier)
# ---------------------------------------------------------------------------

_FW_TRANS = str.maketrans("０１２３４５６７８９，．￥（）〜～／＋：", "0123456789,.¥()~~/+:")

_KANJI_DIGIT = {
    "〇": 0, "零": 0, "一": 1, "二": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}
_KANJI_UNIT = {"十": 10, "百": 100, "千": 1000, "万": 10000}

# Unit suffixes that indicate a quantity/measurement, NOT a price
_NON_PRICE_UNIT_RE = re.compile(
    r"^(?:種|点|品|本|貫|枚|個|切|切れ|人前|名|名様|ml|mL|ML|cc|g|G|kg|%|％|度|年|月|日|番|杯|合|皿|尾|匹|丁|玉|巻|粒|片|房|株|束|袋|箱|缶|瓶|cm|mm|分|時間|歳|階|F|丁目)"
)

# Notices / footers that should NOT be treated as dishes
_NOTICE_RE = re.compile(
    r"(?:^[※＊\*]|価格は|税込価格|税抜価格|表示価格|別途|お通し|チャージ|席料|サービス料|ラストオーダー|L\.?O\.?|営業時間|TEL|電話|喫煙|禁煙|クレジットカード|PayPay|現金のみ|テイクアウト|持ち帰り可)"
)

# Uniform section header markers (`全品380円`, `均一450円`, `ALL ¥500`) — standalone `各XXX円` is handled as a price (`is_each=True`)!
_UNIFORM_HEADER_RE = re.compile(
    r"(?:全品|均一|ALL|オール)\s*(?:[¥￥]\s*)?([0-9０-９]{2,5}(?:[,，][0-9０-９]{3})?)\s*(?:円|〜|~|税込|税抜|\(税込\)|\(税抜\))?"
)
_EACH_PRICE_RE = re.compile(
    r"^(?:各|各種|ALL)\s*(?:[¥￥]\s*)?([0-9０-９,，]{2,6})\s*(?:円|税込|税抜|\(税込\)|\(税抜\)|〜|~)?$"
)

# Standalone Arabic/fullwidth price (optionally with tier prefix like `大 680円` or `1本 180円`)
_PURE_PRICE_CORE = (
    r"(?:(?:税込|税抜|各|各種|\+)\s*)?"
    r"(?:[¥￥]\s*)?"
    r"(?P<num>[0-9]{1,2}(?:,[0-9]{3})+|[0-9]{2,5})"
    r"(?:\s*(?:円|〜|~|より|\(税込\)|\(税抜\)|税込|税抜|円\(税込\)|円\(税抜\)|円〜|円~))*"
)
_STANDALONE_PRICE_RE = re.compile(
    r"^(?:\(\s*)?"
    r"(?:(?P<tax_pre>税込|税抜)\s*)?"
    r"(?:(?P<each_pre>各|各種)\s*)?"
    r"(?:(?P<plus>\+)\s*)?"
    r"(?:[¥￥]\s*)?"
    r"(?P<num>[0-9]{1,2}(?:,[0-9]{3})+|[0-9]{2,5})"
    r"(?:\s*(?P<yen>円))?"
    r"(?:\s*(?P<dash>[-ー―]))?"
    r"(?:\s*(?P<tilde>[〜~]|より))?"
    r"(?:\s*\(?\s*(?P<tax_post>税込|税抜)\s*(?:[¥￥]?\s*(?P<tax_num>[0-9,]{2,6})\s*円?)?\s*\)?)?"
    r"(?:\s*\))?$"
)

# Standalone dual price inside one box: e.g. `680円(税込748円)` or `680 / 748` or `小480 大680`
_DUAL_SLASH_PRICE_RE = re.compile(
    r"^(?:(?P<t1>[並上特小中大SML]|グラス|ボトル|1合|2合|ハーフ|レギュラー|単品|セット)\s*)?"
    r"[¥￥]?(?P<n1>[0-9,]{2,6})円?"
    r"\s*(?:/|・|\s+)\s*"
    r"(?:(?P<t2>[並上特小中大SML]|グラス|ボトル|1合|2合|ハーフ|レギュラー|単品|セット)\s*)?"
    r"[¥￥]?(?P<n2>[0-9,]{2,6})円?$"
)

# Standalone Kanji price: `五八〇円`, `一、二〇〇円`, `七百円`, `千二百円`
_KANJI_PRICE_RE = re.compile(
    r"^(?:各\s*)?(?P<knum>[〇零一二三四五六七八九十百千万、,]{2,8})\s*円(?:\s*(?:税込|税抜|〜|~))?$"
)

# Market price (`時価`)
_MARKET_PRICE_RE = re.compile(r"^(?:\(\s*)?時価(?:\s*\))?$")

# Tier + standalone price in one box (e.g. `グラス 600円`, `1本180円`, `大盛 +150円`)
_TIER_PREFIX_ALT = (
    r"(?:特上|特大|メガ|グラス|ボトル|デキャンタ|カラフェ|ジョッキ|ピッチャー|"
    r"ハーフ|レギュラー|単品|セット|定食|大盛|大盛り|並盛|小盛|特盛|"
    r"1合|2合|一合|二合|半合|1本|2本|3本|5本|1貫|2貫|1個|2個|1枚|2枚|1人前|2人前|"
    r"HOT|ICE|ホット|アイス|LL|SS|並|上|特|小|中|大|S|M|L|R)"
)
_TIER_AND_PRICE_RE = re.compile(
    rf"^(?P<tier>{_TIER_PREFIX_ALT})\s*(?P<sep>[:：・\s])?\s*(?P<price>(?:\+|¥)?[0-9,]{{2,6}}\s*(?:円|〜|~|税込|税抜|\(税込\)|\(税抜\))*)$"
)

# Inline price patterns at the end (or after separator) of a dish label
_INLINE_EXPLICIT_PRICE_RE = re.compile(
    r"(?:(?P<tier>" + _TIER_PREFIX_ALT + r")\s*)?"
    r"(?:(?P<each>各)\s*)?"
    r"(?:(?P<plus>\+)\s*)?"
    r"(?:"
    r"[¥￥]\s*(?P<ynum>[0-9]{1,2}(?:,[0-9]{3})+|[0-9]{2,5})(?:\s*円)?"
    r"|(?P<enum>[0-9]{1,2}(?:,[0-9]{3})+|[0-9]{2,5})\s*円"
    r")"
    r"(?:\s*(?P<tilde>[〜~]))?"
    r"(?:\s*\(\s*(?:税込|税抜)?\s*[¥￥]?\s*(?P<tax_num>[0-9,]{2,6})\s*円?\s*\))?"
)

_INLINE_TRAILING_NUM_RE = re.compile(
    r"(?P<sep>[\s　…・\.─―\-~〜:：/]+)"
    r"(?:(?P<tier>" + _TIER_PREFIX_ALT + r")\s*)?"
    r"(?:(?P<plus>\+)\s*)?"
    r"(?P<num>[0-9]{1,2},[0-9]{3}|[0-9]{3,5})"
    r"(?:\s*\(\s*(?:税込|税抜)?\s*[¥￥]?\s*(?P<tax_num>[0-9,]{2,6})\s*円?\s*\))?"
    r"\s*$"
)

# Direct glued trailing 3-4 digit price without space (e.g. `枝豆480`, `生ビール550`, `マグロ1280`)
# Requires preceding Japanese/Latin letter (not digit) and plausible menu price (100..29999)
_INLINE_GLUED_TRAILING_RE = re.compile(
    r"(?P<prefix>.*?[一-龥ぁ-んァ-ンーa-zA-Z\)）])"
    r"(?P<num>[1-9][0-9]{2,3}|[1-2],[0-9]{3})"
    r"(?:\s*(?P<tilde>[〜~]))?"
    r"\s*$"
)

_INLINE_KANJI_TRAILING_RE = re.compile(
    r"(?P<prefix>.+?[一-龥ぁ-んァ-ンー\s])"
    r"(?P<knum>[〇零一二三四五六七八九十百千万、,]{2,7})円"
    r"\s*$"
)

_INLINE_MARKET_TRAILING_RE = re.compile(r"(?P<prefix>.+?)[\s　・…]*時価\s*$")


def normalize_price_text(text: str) -> str:
    return text.strip().translate(_FW_TRANS)


def parse_kanji_number(s: str) -> int | None:
    """Parse Japanese kanji numerals (both positional `七八〇` and unit `七百八十`)."""
    clean = s.replace("、", "").replace(",", "").strip()
    if not clean:
        return None
    # Positional digits only (e.g. `七八〇` -> 780, `一二〇〇` -> 1200)
    if all(ch in _KANJI_DIGIT for ch in clean):
        val = 0
        for ch in clean:
            val = val * 10 + _KANJI_DIGIT[ch]
        return val
    # Unit-based (e.g. `七百八十` -> 780, `千二百` -> 1200)
    total = 0
    section = 0
    cur = 0
    for ch in clean:
        if ch in _KANJI_DIGIT:
            cur = _KANJI_DIGIT[ch]
        elif ch in _KANJI_UNIT:
            u = _KANJI_UNIT[ch]
            if u == 10000:
                section = (section + (cur or 1)) * 10000
                total += section
                section = 0
                cur = 0
            else:
                section += (cur or 1) * u
                cur = 0
        else:
            return None
    total += section + cur
    return total if total > 0 else None


def _parse_int_price(num_str: str) -> int | None:
    try:
        v = int(num_str.replace(",", ""))
    except ValueError:
        return None
    # Plausible Japanese menu price range: 50 yen to 99,999 yen
    if 50 <= v <= 99999:
        return v
    return None


def _is_plausible_standalone_price(val: int, has_currency: bool, is_plus: bool = False) -> bool:
    if is_plus and 10 <= val <= 10000:
        return True
    if has_currency:
        return 50 <= val <= 99999
    # Bare number without ¥/円: typical Japanese menu prices are 100..25000
    # Exclude obvious years (1950..2035) unless divisible by 50 or 10? Wait: 1980 yen is a real price!
    # Exclude 1-2 digit bare numbers (< 80) to avoid table/item numbers like `12` or `30`.
    return 80 <= val <= 30000


@dataclass
class ParsedPrice:
    raw_text: str
    value_yen: int | None          # None for 時価 (market price)
    tax_included_yen: int | None = None
    is_market_price: bool = False
    is_tax_inclusive: bool | None = None
    is_each: bool = False          # `各500円`
    is_plus: bool = False          # `+150円`
    tier_label: str | None = None  # `グラス`, `大`, `1本`, etc.
    source_crop_id: str | None = None
    source_kind: str = "standalone"  # "standalone" | "inline" | "tax_pair" | "section_uniform" | "shared_each"


def parse_standalone_price(text: str, crop_id: str | None = None) -> list[ParsedPrice]:
    """Parse a standalone price box. Returns 1+ ParsedPrice objects, or [] if not a price."""
    norm = normalize_price_text(text)
    if not norm:
        return []
    if _MARKET_PRICE_RE.match(norm):
        return [ParsedPrice(raw_text=text.strip(), value_yen=None, is_market_price=True, source_crop_id=crop_id)]

    # Kanji numeral price (`七八〇円`)
    km = _KANJI_PRICE_RE.match(norm)
    if km:
        kv = parse_kanji_number(km.group("knum"))
        if kv is not None and 50 <= kv <= 99999:
            return [ParsedPrice(
                raw_text=text.strip(),
                value_yen=kv,
                is_each=norm.startswith("各"),
                is_tax_inclusive=True if "税込" in norm else (False if "税抜" in norm else None),
                source_crop_id=crop_id,
            )]

    # Dual slash price (`小480 / 大680` or `600 / 3200`)
    dm = _DUAL_SLASH_PRICE_RE.match(norm)
    if dm:
        v1 = _parse_int_price(dm.group("n1"))
        v2 = _parse_int_price(dm.group("n2"))
        if v1 is not None and v2 is not None:
            # Check if v2 is actually tax-included version of v1 (e.g. `680 / 748`)
            if not dm.group("t1") and not dm.group("t2") and 1.07 * v1 <= v2 <= 1.12 * v1:
                return [ParsedPrice(
                    raw_text=text.strip(),
                    value_yen=v1,
                    tax_included_yen=v2,
                    source_crop_id=crop_id,
                )]
            return [
                ParsedPrice(raw_text=text.strip(), value_yen=v1, tier_label=dm.group("t1"), source_crop_id=crop_id),
                ParsedPrice(raw_text=text.strip(), value_yen=v2, tier_label=dm.group("t2"), source_crop_id=crop_id),
            ]

    # Tier + price in one box (`グラス 600円`, `1本180円`, `大盛 +150円`)
    tm = _TIER_AND_PRICE_RE.match(norm)
    if tm:
        sub = parse_standalone_price(tm.group("price"), crop_id=crop_id)
        if sub:
            for p in sub:
                p.tier_label = tm.group("tier")
                p.raw_text = text.strip()
            return sub

    # Standard Arabic/fullwidth price
    m = _STANDALONE_PRICE_RE.match(norm)
    if m:
        has_currency = bool(
            "¥" in norm or m.group("yen") or m.group("dash") or m.group("tax_pre") or m.group("tax_post") or m.group("each_pre")
        )
        is_plus = bool(m.group("plus"))
        raw_num = m.group("num")
        try:
            val = int(raw_num.replace(",", ""))
        except ValueError:
            return []
        if not _is_plausible_standalone_price(val, has_currency, is_plus=is_plus):
            return []
        # Reject 4-digit phone-like or bare zero-padded codes (e.g. `0120`)
        if raw_num.startswith("0"):
            return []
        tax_num = _parse_int_price(m.group("tax_num")) if m.group("tax_num") else None
        is_tax_incl: bool | None = None
        if m.group("tax_pre") == "税込" or (m.group("tax_post") == "税込" and tax_num is None):
            is_tax_incl = True
        elif m.group("tax_pre") == "税抜" or m.group("tax_post") == "税抜":
            is_tax_incl = False
        return [ParsedPrice(
            raw_text=text.strip(),
            value_yen=val,
            tax_included_yen=tax_num,
            is_tax_inclusive=is_tax_incl,
            is_each=bool(m.group("each_pre")),
            is_plus=is_plus,
            source_crop_id=crop_id,
        )]
    return []


def extract_inline_prices(text: str, crop_id: str | None = None) -> tuple[str, list[ParsedPrice]]:
    """Extract embedded/inline price(s) from a dish label.

    Returns `(clean_dish_text, parsed_prices)`. If no inline price is found,
    returns `(text.strip(), [])`.
    """
    orig = text.strip()
    norm = normalize_price_text(orig)
    if not norm or _NOTICE_RE.search(norm):
        return orig, []
    # Don't treat a pure price box as an inline dish
    if parse_standalone_price(orig, crop_id=crop_id):
        return orig, []

    found: list[ParsedPrice] = []
    # 1. Explicit currency prices (`¥550`, `550円`, `小480円 大680円`, `1,280円(税込1,408円)`)
    explicit_matches = list(_INLINE_EXPLICIT_PRICE_RE.finditer(norm))
    if explicit_matches:
        # Ensure at least 1 Japanese/alpha char remains outside the price spans
        spans: list[tuple[int, int]] = []
        for em in explicit_matches:
            num_s = em.group("ynum") or em.group("enum")
            val = _parse_int_price(num_s) if num_s else None
            if val is None:
                continue
            # Check trailing unit (in case something weird)
            after = norm[em.end():].lstrip()
            if _NON_PRICE_UNIT_RE.match(after) and not em.group("ynum") and not em.group("enum"):
                continue
            tax_num = _parse_int_price(em.group("tax_num")) if em.group("tax_num") else None
            found.append(ParsedPrice(
                raw_text=em.group(0).strip(),
                value_yen=val,
                tax_included_yen=tax_num,
                is_each=bool(em.group("each")),
                is_plus=bool(em.group("plus")),
                tier_label=em.group("tier"),
                source_crop_id=crop_id,
                source_kind="inline",
            ))
            spans.append((em.start(), em.end()))
        if found:
            # Strip matched spans from norm to get clean dish name
            parts = []
            prev = 0
            for s0, s1 in spans:
                parts.append(norm[prev:s0])
                prev = s1
            parts.append(norm[prev:])
            clean = re.sub(r"[\s　…・\.─―\-/]+$", "", "".join(parts)).strip()
            clean = re.sub(r"^[\s　・/]+", "", clean).strip()
            if clean and re.search(r"[一-龥ぁ-んァ-ンa-zA-Z]", clean):
                return clean, found
            return orig, []

    # 2. Trailing Kanji numeral price (`鯛西京焼き七八〇円`)
    km = _INLINE_KANJI_TRAILING_RE.match(norm)
    if km:
        kv = parse_kanji_number(km.group("knum"))
        clean = re.sub(r"[\s　…・\.─―\-]+$", "", km.group("prefix")).strip()
        if kv is not None and 50 <= kv <= 99999 and clean:
            return clean, [ParsedPrice(
                raw_text=km.group("knum") + "円",
                value_yen=kv,
                source_crop_id=crop_id,
                source_kind="inline",
            )]

    # 3. Trailing market price (`本日の鮮魚 時価`)
    mm = _INLINE_MARKET_TRAILING_RE.match(norm)
    if mm:
        clean = re.sub(r"[\s　…・\.─―\-]+$", "", mm.group("prefix")).strip()
        if clean and len(clean) >= 2:
            return clean, [ParsedPrice(
                raw_text="時価",
                value_yen=None,
                is_market_price=True,
                source_crop_id=crop_id,
                source_kind="inline",
            )]

    # 4. Separator + trailing bare number (`生ビール 550`, `枝豆・・・480`, `刺身 1,280(1,408)`)
    tm = _INLINE_TRAILING_NUM_RE.search(norm)
    if tm:
        val = _parse_int_price(tm.group("num"))
        if val is not None and _is_plausible_standalone_price(val, has_currency=False, is_plus=bool(tm.group("plus"))):
            clean = norm[:tm.start()].strip()
            # Guard: don't strip numbers after `No.`, `第`, `#`, `限定`, `創業`
            if clean and not re.search(r"(?:No\.?|第|#|限定|創業|since|vol\.?)$", clean, re.I):
                if re.search(r"[一-龥ぁ-んァ-ンa-zA-Z]", clean):
                    tax_num = _parse_int_price(tm.group("tax_num")) if tm.group("tax_num") else None
                    return clean, [ParsedPrice(
                        raw_text=tm.group(0).strip(),
                        value_yen=val,
                        tax_included_yen=tax_num,
                        is_plus=bool(tm.group("plus")),
                        tier_label=tm.group("tier"),
                        source_crop_id=crop_id,
                        source_kind="inline",
                    )]

    # 5. Glued trailing 3-4 digit price (`枝豆480`, `生ビール550`)
    gm = _INLINE_GLUED_TRAILING_RE.match(norm)
    if gm:
        val = _parse_int_price(gm.group("num"))
        clean = gm.group("prefix").strip()
        if (
            val is not None
            and 100 <= val <= 25000
            and len(clean) >= 2
            and not re.search(r"(?:No\.?|第|#|限定|創業|since|vol\.?|TEL|電話)$", clean, re.I)
            and not re.match(r"^[0-9\-\s]+$", clean)
        ):
            return clean, [ParsedPrice(
                raw_text=gm.group("num"),
                value_yen=val,
                source_crop_id=crop_id,
                source_kind="inline",
            )]

    return orig, []


# ---------------------------------------------------------------------------
# 2. Output Data Structures
# ---------------------------------------------------------------------------

@dataclass
class PriceCluster:
    """One logical price unit (either 1 standalone box or a fused base+tax pair)."""
    cluster_id: str
    primary_box: _BoxGeom
    box_ids: list[str]
    parsed: list[ParsedPrice]
    cx: float
    cy: float
    dcx: float
    dcy: float
    ori: int
    short_side: float
    long_side: float
    is_tax_pair: bool = False
    is_each: bool = False
    in_aligned_col: bool = False
    in_aligned_row: bool = False
    col_tier_label: str | None = None


@dataclass
class DishPriceMatch:
    item_id: str
    dish_crop_ids: list[str]
    dish_text: str
    clean_dish_text: str
    desc_crop_ids: list[str] = field(default_factory=list)
    price_crop_ids: list[str] = field(default_factory=list)
    prices: list[dict[str, Any]] = field(default_factory=list)
    match_modes: list[str] = field(default_factory=list)
    edge_costs: list[float] = field(default_factory=list)
    edge_margin: float = 1.0
    flags: list[str] = field(default_factory=list)
    section_id: str | None = None


@dataclass
class DishPricePageResult:
    page_id: str
    page_tilt_deg: float
    roles: dict[str, dict[str, Any]]
    items: list[DishPriceMatch]
    unmatched_price_ids: list[str]
    tax_pairs: list[tuple[str, str]]
    aligned_price_cols: list[float]
    aligned_price_rows: list[float]
    stats: dict[str, Any]
    split_regions: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_id": self.page_id,
            "page_tilt_deg": self.page_tilt_deg,
            "roles": self.roles,
            "items": [asdict(it) for it in self.items],
            "unmatched_price_ids": self.unmatched_price_ids,
            "tax_pairs": self.tax_pairs,
            "aligned_price_cols": self.aligned_price_cols,
            "aligned_price_rows": self.aligned_price_rows,
            "stats": self.stats,
            "split_regions": self.split_regions,
        }


# ---------------------------------------------------------------------------
# 3. Geometry Helpers (Projected Extents, Tax-Pair Fusion, Aligned Columns)
# ---------------------------------------------------------------------------

def _projected_half_extents(p: _BoxGeom, u: np.ndarray, v: np.ndarray) -> tuple[float, float]:
    """Exact half-extent of polygon `p` projected onto orthonormal basis `(u, v)`.

    Crucial for mixed orientation (e.g. vertical dish `d` + horizontal price `p`):
    along `d.u` (downward), a horizontal price's half-extent is `~0.5 * p.short_side`,
    NOT `0.5 * p.long_side`!
    """
    rel = p.pts - np.array([p.cx, p.cy], dtype=np.float64)
    proj_u = np.abs(rel @ u)
    proj_v = np.abs(rel @ v)
    return float(proj_u.max()), float(proj_v.max())


def _is_tax_pair_values(v_base: int | None, v_tax: int | None) -> bool:
    """True if `v_tax` matches Japanese 10% or 8% consumption tax on `v_base` (±2 yen rounding)."""
    if v_base is None or v_tax is None or v_base < 50 or v_tax <= v_base:
        return False
    return abs(v_tax - v_base * 1.10) <= 2.1 or abs(v_tax - v_base * 1.08) <= 2.1


def _fuse_tax_price_pairs(
    price_boxes: list[_BoxGeom],
    price_parsed: dict[str, list[ParsedPrice]],
) -> tuple[list[PriceCluster], list[tuple[str, str]]]:
    """Fuse adjacent base + tax-included price boxes (e.g. `680` & `(748)`) into 1 PriceCluster."""
    used: set[str] = set()
    clusters: list[PriceCluster] = []
    tax_pairs: list[tuple[str, str]] = []

    # Sort deterministically (top-to-bottom, left-to-right in deskewed space)
    ordered = sorted(price_boxes, key=lambda b: (round(b.dcy / max(1.0, b.short_side)), b.dcx))

    for i, a in enumerate(ordered):
        aid = a.inp.crop_id
        if aid in used:
            continue
        pa_list = price_parsed[aid]
        va = pa_list[0].value_yen if pa_list else None
        best_partner: tuple[float, _BoxGeom, bool] | None = None  # (score, box, a_is_base)

        for j in range(i + 1, len(ordered)):
            b = ordered[j]
            bid = b.inp.crop_id
            if bid in used:
                continue
            pb_list = price_parsed[bid]
            vb = pb_list[0].value_yen if pb_list else None

            a_is_base = _is_tax_pair_values(va, vb)
            b_is_base = _is_tax_pair_values(vb, va)
            if not (a_is_base or b_is_base):
                continue

            base_box, hi_box = (a, b) if a_is_base else (b, a)
            # Must be immediately adjacent (either side-by-side or stacked tightly)
            s = max(4.0, min(a.short_side, b.short_side))
            dx = abs(b.dcx - a.dcx)
            dy = abs(b.dcy - a.dcy)
            gap_x = max(0.0, max(a.dx0, b.dx0) - min(a.dx1, b.dx1))
            gap_y = max(0.0, max(a.dy0, b.dy0) - min(a.dy1, b.dy1))

            same_row = gap_x <= 2.0 * s and dy <= 1.1 * max(a.short_side, b.short_side)
            stacked = gap_y <= 1.2 * s and dx <= 1.3 * max(a.long_side, b.long_side)
            if not (same_row or stacked):
                continue

            hi_txt = normalize_price_text(hi_box.inp.text)
            has_tax_cue = (
                ("税込" in hi_txt)
                or (hi_txt.startswith("(") and hi_txt.endswith(")"))
                or (hi_box.short_side <= 0.86 * base_box.short_side)
            )
            # When stacked vertically, require explicit tax cue (prevents fusing two consecutive menu rows!)
            if stacked and not same_row and not has_tax_cue:
                continue
            # Also ensure tax-included box isn't strictly ABOVE base box when stacked
            if stacked and not same_row and hi_box.dcy < base_box.dcy - 0.2 * s:
                continue
            max_gap = (2.0 if has_tax_cue else 1.2) * s
            eff_gap = gap_x if same_row else gap_y
            if eff_gap > max_gap:
                continue

            score = eff_gap / s - (0.5 if has_tax_cue else 0.0)
            if best_partner is None or score < best_partner[0]:
                best_partner = (score, b, a_is_base)

        if best_partner is not None:
            _, b, a_is_base = best_partner
            bid = b.inp.crop_id
            used.add(aid)
            used.add(bid)
            base_box, tax_box = (a, b) if a_is_base else (b, a)
            base_p = price_parsed[base_box.inp.crop_id][0]
            tax_p = price_parsed[tax_box.inp.crop_id][0]
            fused = ParsedPrice(
                raw_text=f"{base_p.raw_text} ({tax_p.raw_text})",
                value_yen=base_p.value_yen,
                tax_included_yen=tax_p.value_yen,
                is_tax_inclusive=False,
                is_each=base_p.is_each or tax_p.is_each,
                tier_label=base_p.tier_label or tax_p.tier_label,
                source_crop_id=base_box.inp.crop_id,
                source_kind="tax_pair",
            )
            clusters.append(PriceCluster(
                cluster_id=f"pc_{len(clusters) + 1:03d}",
                primary_box=base_box,
                box_ids=[base_box.inp.crop_id, tax_box.inp.crop_id],
                parsed=[fused],
                cx=0.5 * (base_box.cx + tax_box.cx),
                cy=0.5 * (base_box.cy + tax_box.cy),
                dcx=0.5 * (base_box.dcx + tax_box.dcx),
                dcy=0.5 * (base_box.dcy + tax_box.dcy),
                ori=base_box.ori,
                short_side=base_box.short_side,
                long_side=base_box.long_side,
                is_tax_pair=True,
                is_each=fused.is_each,
            ))
            tax_pairs.append((base_box.inp.crop_id, tax_box.inp.crop_id))
        else:
            used.add(aid)
            clusters.append(PriceCluster(
                cluster_id=f"pc_{len(clusters) + 1:03d}",
                primary_box=a,
                box_ids=[aid],
                parsed=list(pa_list),
                cx=a.cx,
                cy=a.cy,
                dcx=a.dcx,
                dcy=a.dcy,
                ori=a.ori,
                short_side=a.short_side,
                long_side=a.long_side,
                is_tax_pair=False,
                is_each=any(p.is_each for p in pa_list),
            ))

    return clusters, tax_pairs


def _detect_aligned_price_axes(
    clusters: list[PriceCluster],
    med_s: float,
) -> tuple[list[float], list[float]]:
    """Detect aligned vertical price columns (same `dcx`) and horizontal price rows (same `dcy`)."""
    tol = max(12.0, 1.4 * med_s)

    def _cluster_1d(vals: list[float], min_count: int = 3) -> list[float]:
        if len(vals) < min_count:
            return []
        sv = sorted(vals)
        groups: list[list[float]] = [[sv[0]]]
        for v in sv[1:]:
            if v - groups[-1][-1] <= tol:
                groups[-1].append(v)
            else:
                groups.append([v])
        return [float(np.median(g)) for g in groups if len(g) >= min_count]

    cols = _cluster_1d([c.dcx for c in clusters], min_count=3)
    rows = _cluster_1d([c.dcy for c in clusters], min_count=3)

    for c in clusters:
        if any(abs(c.dcx - x) <= tol for x in cols):
            c.in_aligned_col = True
        if any(abs(c.dcy - y) <= tol for y in rows):
            c.in_aligned_row = True

    return cols, rows


def _line_of_sight_clear_v2(
    d: _BoxGeom,
    p_cx: float,
    p_cy: float,
    p_short: float,
    p_ids: set[str],
    blockers: list[_BoxGeom],
) -> bool:
    """Check no intervening box intersects the direct segment between `d` and price cluster `p`."""
    p0 = np.array([d.cx, d.cy], dtype=np.float64)
    p1 = np.array([p_cx, p_cy], dtype=np.float64)
    delta = p1 - p0
    dist = float(np.linalg.norm(delta))
    if dist < 1e-6:
        return True
    axis = delta / dist
    norm = np.array([-axis[1], axis[0]], dtype=np.float64)
    corridor_half = 0.28 * min(d.short_side, p_short)
    for b in blockers:
        if b.inp.crop_id == d.inp.crop_id or b.inp.crop_id in p_ids:
            continue
        rel = b.pts - p0
        projs = rel @ axis
        perps = rel @ norm
        # Blocker must genuinely span across the center ray (>=3px on both sides),
        # so a box whose padded border grazes the ray by 0.5px never false-blocks!
        margin_px = min(3.5, 0.25 * min(d.short_side, p_short))
        if projs.max() > 0.20 * dist and projs.min() < 0.80 * dist:
            if perps.min() <= -margin_px and perps.max() >= margin_px:
                return False
    return True


def _dish_price_edge_v2(
    d: _BoxGeom,
    pc: PriceCluster,
    blockers: list[_BoxGeom],
    *,
    max_cost: float = 2.05,
) -> tuple[float, str] | None:
    """Compute `(cost, match_mode)` with strict precision gates (prefer isolated over wrong match!).

    Requires either very tight axis alignment OR very close proximity:
      - `h_right`: tight row alignment (`abs(cross) <= 0.65*s`; `<= 0.42*s` when far)
      - `h_below`: very close directly below (`gap_y <= 1.25*s`) and well-aligned (`cost <= 1.75`)
      - `h_left`: very close immediately left (`gap_left <= 2.2*s`, `abs(cross) <= 0.50*s`)
      - `v_below_h_price` / `v_below_v_price`: tight column alignment + bounded vertical gap
      - `v_left`: very close immediately left (`gap_left <= 1.25*s`, `abs(along) <= 0.60*d.long_side`)
    """
    p = pc.primary_box
    scale_ratio = max(d.short_side, p.short_side) / max(1.0, min(d.short_side, p.short_side))
    mixed_vh = (d.ori == 1 and p.ori == 0)
    max_scale = 3.2 if mixed_vh else 2.6
    if scale_ratio > max_scale:
        return None

    # Angle consistency modulo 90 deg (supports mixed H/V)
    ang_diff = abs((d.angle_rad - p.angle_rad + math.pi / 4) % (math.pi / 2) - math.pi / 4)
    if ang_diff > math.radians(18.0):
        return None

    delta = np.array([pc.cx - d.cx, pc.cy - d.cy], dtype=np.float64)
    s = max(4.0, d.short_side)
    along = float(np.dot(delta, d.u))
    cross = float(np.dot(delta, d.v))

    # Exact projected half-extents of the price box along dish's (u, v) axes
    p_half_u, p_half_v = _projected_half_extents(p, d.u, d.v)
    d_half_u = 0.5 * d.long_side
    d_half_v = 0.5 * d.short_side

    scale_pen = max(0.0, (scale_ratio - 1.8) * 0.15)
    candidates: list[tuple[float, str]] = []

    if d.ori == 0:
        # 1. Horizontal same-line right: dish -> price
        gap_x = along - (d_half_u + p_half_u)
        max_gap_x = (24.0 if pc.in_aligned_col else 12.0) * s
        cross_tol = (0.42 if gap_x > 8.0 * s else 0.65) * s
        if along > 0.0 and gap_x >= -0.5 * s and abs(cross) <= cross_tol and gap_x <= max_gap_x:
            cross_p = abs(float(np.dot(-delta, p.v))) / max(4.0, p.short_side) if p.ori == 0 else abs(cross) / s
            align_term = 0.5 * (abs(cross) / s + cross_p)
            gap_weight = 0.06 if pc.in_aligned_col else 0.14
            cost = 1.60 * align_term + gap_weight * max(0.0, gap_x) / s + scale_pen
            candidates.append((cost, "h_right"))

        # 2. Below-dish price (strict proximity: must sit tightly below, never across another line!)
        gap_y = cross - (d_half_v + p_half_v)
        if -0.25 * s <= gap_y <= 1.25 * s and abs(along) <= max(0.45 * d.long_side, 1.2 * s):
            cost = 0.85 + 0.90 * (abs(along) / max(1.0, d.long_side)) + 0.55 * max(0.0, gap_y) / s + scale_pen
            if cost <= 1.75:
                candidates.append((cost, "h_below"))

        # 3. Horizontal same-line left (fallback only when very close & tightly aligned)
        gap_left = (-along) - (d_half_u + p_half_u)
        if along < 0.0 and -0.35 * s <= gap_left <= 2.2 * s and abs(cross) <= 0.50 * s:
            cost = 1.35 + 1.5 * (abs(cross) / s) + 0.35 * max(0.0, gap_left) / s + scale_pen
            candidates.append((cost, "h_left"))
    else:
        # 1. Vertical same-column below: dish ↓ price (BOTH horizontal & vertical prices!)
        gap_y = along - (d_half_u + p_half_u)
        max_gap_y = (9.0 if pc.in_aligned_row else 6.0) * s
        base_lat = max(0.95 * s, 0.50 * p_half_v + 0.45 * s) if mixed_vh else 0.78 * s
        lat_tol = min(base_lat, 0.55 * s) if gap_y > 3.5 * s else base_lat
        if along > 0.0 and gap_y >= -0.60 * s and abs(cross) <= lat_tol and gap_y <= max_gap_y:
            align_denom = max(s, 0.72 * p_half_v) if mixed_vh else s
            align_term = abs(cross) / align_denom
            gap_weight = 0.11 if pc.in_aligned_row else 0.17
            mode = "v_below_h_price" if mixed_vh else "v_below_v_price"
            cost = 1.40 * align_term + gap_weight * max(0.0, gap_y) / s + scale_pen
            candidates.append((cost, mode))

        # 2. Traditional R->L vertical: price immediately to the left of vertical dish
        gap_left = cross - (d_half_v + p_half_v)
        if -0.25 * s <= gap_left <= 1.30 * s and abs(along) <= max(0.62 * d.long_side, 1.2 * s):
            cost = 0.85 + 0.80 * (abs(along) / max(1.0, d.long_side)) + 0.48 * max(0.0, gap_left) / s + scale_pen
            candidates.append((cost, "v_left"))

    if not candidates:
        return None
    best_cost, best_mode = min(candidates, key=lambda x: x[0])
    if best_cost > max_cost:
        return None
    if not _line_of_sight_clear_v2(d, pc.cx, pc.cy, p.short_side, set(pc.box_ids), blockers):
        return None
    return best_cost, best_mode


# ---------------------------------------------------------------------------
# 3b. Pre-Matching Multi-Price Box Splitter (`¥600- ¥600 ¥600-`, `500 500 450`)
# ---------------------------------------------------------------------------

_MULTI_PRICE_TOKEN_RE = re.compile(
    r"(?:[¥￥]\s*)?(?P<num>[0-9]{1,2},[0-9]{3}|[1-9][0-9]{2,4})(?:\s*円)?(?:\s*[-ー―~〜])?"
)


def _subdivide_quad_along_x(polygon: list[list[float]], t0: float, t1: float) -> list[list[float]]:
    """Return a sub-quad spanning fraction `[t0, t1]` along the horizontal axis of `polygon`."""
    quad = np.asarray(_polygon_to_quad(polygon), dtype=np.float64)
    # Order corners clockwise from top-left
    c = quad.mean(axis=0)
    ang = np.arctan2(quad[:, 1] - c[1], quad[:, 0] - c[0])
    p = quad[np.argsort(ang)]
    tl = int(np.argmin(p[:, 0] + p[:, 1]))
    p = np.roll(p, -tl, axis=0)  # [TL, TR, BR, BL]
    top_a = p[0] + t0 * (p[1] - p[0])
    top_b = p[0] + t1 * (p[1] - p[0])
    bot_a = p[3] + t0 * (p[2] - p[3])
    bot_b = p[3] + t1 * (p[2] - p[3])
    return [
        [round(float(top_a[0]), 1), round(float(top_a[1]), 1)],
        [round(float(top_b[0]), 1), round(float(top_b[1]), 1)],
        [round(float(bot_b[0]), 1), round(float(bot_b[1]), 1)],
        [round(float(bot_a[0]), 1), round(float(bot_a[1]), 1)],
    ]


def _split_multi_price_regions(
    regions: list[RegionInput],
) -> tuple[list[RegionInput], list[dict[str, Any]]]:
    """Split boxes containing >=2 adjacent independent price tags (e.g. `¥600- ¥600 ¥600-`, `500 500 450`).

    Guards:
      - Does NOT split single-dish base+tax pairs (`680円(税込748円)`, `680 / 748`).
      - Does NOT split tier-labeled multi-tier prices (`小480 大680`, `グラス600 ボトル3200`).
      - Only splits when the box contains pure price tokens (no dish words).
    """
    out_regions: list[RegionInput] = []
    split_records: list[dict[str, Any]] = []

    for r in regions:
        orig = r.text.strip()
        norm = normalize_price_text(orig)
        if not norm or "税込" in norm or "税抜" in norm:
            out_regions.append(r)
            continue
        # Skip if it contains tier words or substantial Japanese dish text
        if re.search(_TIER_PREFIX_ALT, norm):
            out_regions.append(r)
            continue

        matches = list(_MULTI_PRICE_TOKEN_RE.finditer(norm))
        if len(matches) < 2:
            out_regions.append(r)
            continue

        # Validate all matched values are plausible prices
        vals = [_parse_int_price(m.group("num")) for m in matches]
        if any(v is None for v in vals):
            out_regions.append(r)
            continue

        # Ensure leftover text outside matched price spans has NO dish words (only separators/noise)
        leftover = _MULTI_PRICE_TOKEN_RE.sub("", norm)
        leftover_clean = re.sub(r"[\s　/・,.\-ー―~〜>＞<＜\|:：\(\)（）]+", "", leftover)
        if leftover_clean:
            out_regions.append(r)
            continue

        # Guard: if exactly 2 prices and v2 is 8%/10% tax of v1 (e.g. `680 / 748`), keep together!
        if len(vals) == 2 and _is_tax_pair_values(vals[0], vals[1]):
            out_regions.append(r)
            continue

        # Subdivide polygon proportionally along X according to each token's char span
        total_len = max(1, len(norm))
        k = len(matches)
        for idx, m in enumerate(matches):
            # Blend char-span bounds with equal-slot bounds so whitespace doesn't skew edges
            c0 = m.start() / float(total_len)
            c1 = m.end() / float(total_len)
            e0 = idx / float(k)
            e1 = (idx + 1) / float(k)
            t0 = max(0.0, 0.5 * (c0 + e0))
            t1 = min(1.0, 0.5 * (c1 + e1))
            if t1 - t0 < 0.05:
                t0, t1 = e0, e1
            sub_poly = _subdivide_quad_along_x(r.polygon, t0, t1)
            sub_id = f"{r.crop_id}__psplit_{idx}"
            sub_txt = m.group(0).strip()
            out_regions.append(RegionInput(
                crop_id=sub_id,
                text=sub_txt,
                polygon=sub_poly,
                orientation_flag=0,
                confidence=r.confidence,
            ))
            split_records.append({
                "crop_id": sub_id,
                "parent_crop_id": r.crop_id,
                "text": sub_txt,
                "polygon": sub_poly,
                "orientation_flag": 0,
                "multi_price_split": True,
            })

    return out_regions, split_records


def load_dish_lexicon_terms(db_path: str | Path) -> frozenset[str]:
    """Load culinary dish/ingredient/brand terms from SQLite lexicon for heading-vs-dish disambiguation."""
    p = Path(db_path)
    if not p.is_file():
        return frozenset()
    terms: set[str] = set()
    con = sqlite3.connect(str(p))
    try:
        for (jp,) in con.execute(
            "SELECT canonical_jp FROM terms WHERE semantic_role IN ('dish','ingredient','preparation','proper_brand') AND length(canonical_jp) >= 2"
        ):
            if jp:
                t = jp.strip()
                if t and t not in PURE_SECTION_HEADINGS:
                    terms.add(t)
        try:
            for (jp,) in con.execute("SELECT canonical_jp FROM fish_profiles WHERE length(canonical_jp) >= 2"):
                if jp:
                    terms.add(jp.strip())
        except sqlite3.OperationalError:
            pass
    finally:
        con.close()
    return frozenset(terms)


def _is_known_dish_in_lexicon(text: str, lexicon_terms: set[str] | frozenset[str] | None) -> bool:
    """Return True if `text` is a known dish/ingredient (exact or contains a >=2-char non-heading term)."""
    if not lexicon_terms:
        return False
    clean = text.strip().strip("【】「」『』[]()（）・-ー〜~★☆◆◇■□●○ ")
    if not clean or clean in PURE_SECTION_HEADINGS:
        return False
    if clean in lexicon_terms:
        return True
    # Check substrings of length 2..min(8, len(clean)) for fast O(L^2) lookup
    n = len(clean)
    for length in range(min(8, n), 1, -1):
        for start in range(0, n - length + 1):
            sub = clean[start:start + length]
            if sub in lexicon_terms:
                return True
    return False


def _split_dish_price_dish_regions(
    regions: list[RegionInput],
) -> tuple[list[RegionInput], list[dict[str, Any]]]:
    """Split fused `Dish + ExplicitPrice + Dish` lines right after each price!

    Example: `で・塩の上醤和焼き名¥1680ホタルアカ酢みを` ->
      - `で・塩の上醤和焼き名¥1680`
      - `ホタルアカ酢みを`
    Guards against splitting tax notes (`税込`, `税抜`, `より`) or tier labels (`大680円`).
    """
    out_regions: list[RegionInput] = []
    split_records: list[dict[str, Any]] = []
    _AFTER_PRICE_IGNORE_RE = re.compile(r"^(?:[\s　/\-ー―~〜\)\）]*|(?:税込|税抜|より|〜|~|以上|各|※|\([税込抜0-9,¥円]+\)))+$")

    for r in regions:
        orig = r.text.strip()
        norm = normalize_price_text(orig)
        if not norm or parse_standalone_price(orig):
            out_regions.append(r)
            continue

        matches = list(_INLINE_EXPLICIT_PRICE_RE.finditer(norm))
        if not matches:
            out_regions.append(r)
            continue

        # Find cut points right after each explicit price where >=2 real dish chars precede AND follow
        cut_ends: list[int] = []
        prev_start = 0
        for m in matches:
            before = norm[prev_start:m.start()].strip()
            after = norm[m.end():].strip()
            # Must have real dish text before price AND substantial non-tax/non-tier dish text after price
            if (
                len(re.findall(r"[一-龥ぁ-んァ-ンa-zA-Z]", before)) >= 2
                and len(re.findall(r"[一-龥ぁ-んァ-ンa-zA-Z]", after)) >= 2
                and not _AFTER_PRICE_IGNORE_RE.match(after)
                and not re.match(rf"^{_TIER_PREFIX_ALT}\s*[¥￥0-9]", after)
            ):
                cut_ends.append(m.end())
                prev_start = m.end()

        if not cut_ends:
            out_regions.append(r)
            continue

        bounds = [0] + cut_ends + [len(norm)]
        total_len = max(1, len(norm))
        for idx, (s0, s1) in enumerate(zip(bounds[:-1], bounds[1:])):
            seg_txt = norm[s0:s1].strip()
            if not seg_txt:
                continue
            t0, t1 = s0 / float(total_len), s1 / float(total_len)
            sub_poly = _subdivide_quad_along_x(r.polygon, t0, t1) if r.orientation_flag == 0 else r.polygon
            sub_id = f"{r.crop_id}__dpd_{idx}"
            out_regions.append(RegionInput(
                crop_id=sub_id,
                text=seg_txt,
                polygon=sub_poly,
                orientation_flag=r.orientation_flag,
                confidence=r.confidence,
            ))
            split_records.append({
                "crop_id": sub_id,
                "parent_crop_id": r.crop_id,
                "text": seg_txt,
                "polygon": sub_poly,
                "orientation_flag": r.orientation_flag,
                "multi_price_split": True,
            })

    return out_regions, split_records


# ---------------------------------------------------------------------------
# 4. Main Pipeline: `match_dishes_and_prices`
# ---------------------------------------------------------------------------

def match_dishes_and_prices(
    regions: list[RegionInput],
    *,
    page_id: str = "page",
    dish_lexicon_terms: set[str] | frozenset[str] | None = None,
) -> DishPricePageResult:
    """Run enhanced tilt-invariant dish-to-price matching on a menu page."""
    regions, split_records_mp = _split_multi_price_regions(regions)
    regions, split_records_dpd = _split_dish_price_dish_regions(regions)
    split_records = split_records_mp + split_records_dpd
    boxes = [_build_box_geom_any_poly(r) for r in regions]
    by_id = {b.inp.crop_id: b for b in boxes}
    theta_page = _estimate_page_angle_rad(boxes)
    _apply_virtual_deskew(boxes, theta_page)

    med_s = float(np.median([b.short_side for b in boxes])) if boxes else 20.0

    # --- Stage 1: Enhanced Role Classification + Inline Price Extraction ---
    roles: dict[str, dict[str, Any]] = {}
    price_boxes: list[_BoxGeom] = []
    price_parsed: dict[str, list[ParsedPrice]] = {}
    tier_boxes: list[_BoxGeom] = []
    heading_boxes: list[_BoxGeom] = []
    uniform_headers: dict[str, ParsedPrice] = {}
    dish_candidates: list[_BoxGeom] = []
    inline_prices_by_dish: dict[str, tuple[str, list[ParsedPrice]]] = {}

    for b in boxes:
        cid = b.inp.crop_id
        txt = b.inp.text.strip()
        norm = normalize_price_text(txt)

        # 1a. Uniform price header (`全品380円`, `均一450円`, `ALL ¥500` — NOT standalone `各XXX円`!)
        um = _UNIFORM_HEADER_RE.search(norm)
        if um and len(norm) <= 18 and not _EACH_PRICE_RE.match(norm):
            uv = _parse_int_price(um.group(1))
            if uv is not None:
                roles[cid] = {"role": "uniform_heading", "conf": 0.90, "source": "uniform_price_header"}
                heading_boxes.append(b)
                uniform_headers[cid] = ParsedPrice(
                    raw_text=txt,
                    value_yen=uv,
                    is_each=True,
                    source_crop_id=cid,
                    source_kind="section_uniform",
                )
                continue

        # 1b. Standalone price (Arabic, fullwidth, Kanji, `時価`, tier+price, dual slash)
        sp = parse_standalone_price(txt, crop_id=cid)
        if sp:
            roles[cid] = {"role": "price", "conf": 0.97, "source": "price_parser_v2"}
            price_boxes.append(b)
            price_parsed[cid] = sp
            continue

        # 1c. Tier token (`並`, `上`, `グラス`, `ボトル`, `1合`, etc.)
        if txt in TIER_TOKENS or norm in TIER_TOKENS:
            roles[cid] = {"role": "tier_token", "conf": 0.92, "source": "tier_lexicon"}
            tier_boxes.append(b)
            continue

        # 1d. Non-dish notice / footer (`※価格は税込です`, `お通し`, `TEL`)
        if _NOTICE_RE.search(norm):
            roles[cid] = {"role": "notice", "conf": 0.88, "source": "notice_regex"}
            continue

        # 1e. Exact pure section heading only (no fragile geometric font-size pre-filtering!)
        clean_s = txt.strip("【】「」『』[]()（）・-ー〜~★☆◆◇■□●○ ")
        if clean_s in PURE_SECTION_HEADINGS:
            roles[cid] = {"role": "heading", "conf": 0.92, "source": "pure_heading_lexicon"}
            heading_boxes.append(b)
            continue

        # 1f. Dish candidate — check for inline/embedded price!
        clean_dish, in_prices = extract_inline_prices(txt, crop_id=cid)
        if in_prices:
            roles[cid] = {"role": "dish_inline_price", "conf": 0.94, "source": "inline_price_extractor"}
            inline_prices_by_dish[cid] = (clean_dish, in_prices)
        else:
            roles[cid] = {"role": "dish_name", "conf": 0.85, "source": "default"}
        dish_candidates.append(b)

    # All non-price, non-notice, non-pure-heading boxes enter Hungarian matching directly!
    dishes = list(dish_candidates)

    # --- Stage 2: Fuse Tax-Included Companion Price Pairs + Detect Aligned Columns/Rows ---
    price_clusters, tax_pairs = _fuse_tax_price_pairs(price_boxes, price_parsed)
    aligned_cols, aligned_rows = _detect_aligned_price_axes(price_clusters, med_s)

    # Propagate column-header tier tokens (e.g. `グラス` / `ボトル` sitting above a price column)
    for t in tier_boxes:
        t_txt = t.inp.text.strip()
        # Check if `t` sits above an aligned price column
        col_hits = [
            pc for pc in price_clusters
            if pc.dcy > t.dcy and abs(pc.dcx - t.dcx) <= max(1.4 * med_s, 0.8 * t.long_side)
        ]
        if len(col_hits) >= 2:
            for pc in col_hits:
                if pc.col_tier_label is None:
                    pc.col_tier_label = t_txt
        else:
            # Attach to single nearest price cluster
            best_pc: tuple[float, PriceCluster] | None = None
            for pc in price_clusters:
                dist = math.hypot(t.cx - pc.cx, t.cy - pc.cy) / max(4.0, pc.short_side)
                if dist <= 3.5 and (best_pc is None or dist < best_pc[0]):
                    best_pc = (dist, pc)
            if best_pc is not None:
                best_pc[1].col_tier_label = t_txt

    # --- Stage 3 & 4a: Exact Hungarian Min-Cost Bipartite Matching ---
    # Dishes that already have an inline price do NOT compete for external standalone prices.
    unpriced_dishes = [d for d in dishes if d.inp.crop_id not in inline_prices_by_dish]
    blockers = dishes + heading_boxes

    BIG = 1e6
    n_d, n_p = len(unpriced_dishes), len(price_clusters)
    cost_mat = np.full((n_d, n_p), BIG, dtype=np.float64)
    mode_mat: list[list[str]] = [["" for _ in range(n_p)] for _ in range(n_d)]

    for i, d in enumerate(unpriced_dishes):
        for j, pc in enumerate(price_clusters):
            res = _dish_price_edge_v2(d, pc, blockers)
            if res is not None:
                cost_mat[i, j], mode_mat[i][j] = res

    assigned_cluster_to_dish: dict[str, str] = {}
    dish_to_clusters: dict[str, list[tuple[PriceCluster, str, float]]] = {d.inp.crop_id: [] for d in dishes}
    dish_margin: dict[str, float] = {d.inp.crop_id: 1.0 for d in dishes}

    if n_d > 0 and n_p > 0:
        for i, j in _hungarian_min_cost(cost_mat):
            if cost_mat[i, j] < BIG * 0.5:
                did = unpriced_dishes[i].inp.crop_id
                pc = price_clusters[j]
                assigned_cluster_to_dish[pc.cluster_id] = did
                dish_to_clusters[did].append((pc, mode_mat[i][j], round(float(cost_mat[i, j]), 3)))
                col_costs = sorted(cost_mat[:, j])
                second = col_costs[1] if len(col_costs) > 1 and col_costs[1] < BIG * 0.5 else cost_mat[i, j] + 1.0
                dish_margin[did] = round(float(second - cost_mat[i, j]), 3)

    # --- Stage 4b: 1-to-Many Multi-Tier Price Expansion ---
    for pc in price_clusters:
        if pc.cluster_id in assigned_cluster_to_dish:
            continue
        best_extra: tuple[float, str, str] | None = None
        for d in unpriced_dishes:
            if not dish_to_clusters[d.inp.crop_id]:
                continue
            res = _dish_price_edge_v2(d, pc, blockers, max_cost=2.4)
            if res is not None and (best_extra is None or res[0] < best_extra[0]):
                best_extra = (res[0], d.inp.crop_id, res[1])
        if best_extra is not None:
            assigned_cluster_to_dish[pc.cluster_id] = best_extra[1]
            dish_to_clusters[best_extra[1]].append((pc, f"multi_tier:{best_extra[2]}", round(best_extra[0], 3)))

    # --- Stage 4c: Shared `各XXX円` Price Block Sharing (strictly adjacent siblings only!) ---
    each_clusters = [pc for pc in price_clusters if pc.is_each]
    if each_clusters:
        for d in unpriced_dishes:
            did = d.inp.crop_id
            if dish_to_clusters[did]:
                continue
            best_ec: tuple[float, PriceCluster] | None = None
            for pc in each_clusters:
                if pc.ori != d.ori:
                    continue
                dist = math.hypot(d.dcx - pc.dcx, d.dcy - pc.dcy) / max(4.0, d.short_side)
                if dist <= 3.5 and (best_ec is None or dist < best_ec[0]):
                    best_ec = (dist, pc)
            if best_ec is not None:
                pc = best_ec[1]
                assigned_cluster_to_dish.setdefault(pc.cluster_id, did)
                dish_to_clusters[did].append((pc, "shared_each", round(best_ec[0] * 0.25, 3)))

    # --- Stage 4d: Merge Wrapped 2-Line Dish Names (H & V, with Vertical Sibling Guard) ---
    _BULLET_START = ("・", "●", "◎", "★", "☆", "◆", "◇", "■", "□", "※")
    merged_into: dict[str, str] = {}
    dish_names: dict[str, list[str]] = {d.inp.crop_id: [d.inp.crop_id] for d in dishes}
    for d1 in dishes:
        id1 = d1.inp.crop_id
        if dish_to_clusters[id1] or id1 in inline_prices_by_dish:
            continue
        t1 = d1.inp.text.strip()
        best_d2: tuple[float, _BoxGeom] | None = None
        for d2 in dishes:
            id2 = d2.inp.crop_id
            if id2 == id1 or (not dish_to_clusters[id2] and id2 not in inline_prices_by_dish):
                continue
            if d1.ori != d2.ori:
                continue
            t2 = d2.inp.text.strip()
            if t2 and t2[0] in _BULLET_START:
                continue
            sr = max(d1.short_side, d2.short_side) / max(1.0, min(d1.short_side, d2.short_side))
            if sr > 1.32:
                continue
            s = max(4.0, d1.short_side)
            if d1.ori == 1:
                # Vertical sibling guard: two adjacent full-length vertical columns sharing
                # the same top line are separate sibling dishes, NOT a wrapped 2-line name!
                is_indented = (d2.dy0 - d1.dy0) > 0.50 * s
                is_short_prefix = len(t1) <= 4
                is_short_cont = d2.long_side < 0.65 * d1.long_side
                if not (is_indented or is_short_prefix or is_short_cont):
                    continue
            delta = np.array([d2.cx - d1.cx, d2.cy - d1.cy], dtype=np.float64)
            cross = float(np.dot(delta, d1.v))
            gap = cross - 0.5 * (d1.short_side + d2.short_side)
            along = abs(float(np.dot(delta, d1.u)))
            if -0.15 * s <= gap <= 0.78 * s and along <= 0.50 * max(d1.long_side, d2.long_side):
                if best_d2 is None or gap < best_d2[0]:
                    best_d2 = (gap, d2)
        if best_d2 is not None:
            id2 = best_d2[1].inp.crop_id
            dish_names[id2].insert(0, id1)
            merged_into[id1] = id2

    # --- Stage 4e: Post-matching description attachment (ONLY unpriced smaller neighbors, never blocks prices!) ---
    desc_parent: dict[str, str] = {}
    for d in dishes:
        cid = d.inp.crop_id
        if cid in merged_into or dish_to_clusters[cid] or cid in inline_prices_by_dish:
            continue
        c_txt = d.inp.text.strip()
        if c_txt and c_txt[0] in ("○", "●", "◎", "・", "★", "☆", "◆", "◇", "■", "□"):
            continue
        best_p: tuple[float, str] | None = None
        for parent in dishes:
            pid = parent.inp.crop_id
            if pid == cid or pid in merged_into:
                continue
            if not (dish_to_clusters[pid] or pid in inline_prices_by_dish):
                continue
            if d.short_side >= 0.72 * parent.short_side:
                continue
            delta = np.array([d.cx - parent.cx, d.cy - parent.cy], dtype=np.float64)
            s = max(4.0, parent.short_side)
            along = float(np.dot(delta, parent.u))
            cross = float(np.dot(delta, parent.v))
            gap = cross - 0.5 * (parent.short_side + d.short_side)
            if -0.2 * s <= gap <= 1.25 * s and abs(along) <= 0.65 * parent.long_side:
                score = gap / s + 0.5 * abs(along) / max(1.0, parent.long_side)
                if best_p is None or score < best_p[0]:
                    best_p = (score, pid)
        if best_p is not None:
            desc_parent[cid] = best_p[1]
            roles[cid] = {"role": "description", "conf": 0.84, "source": "post_match_smaller_neighbor"}

    # --- Stage 5: Section Assignment + Uniform Section Price Propagation ---
    sorted_h = sorted(heading_boxes, key=lambda h: (round(h.dcy / max(1.0, h.short_side * 2.0)), -h.dcx))

    def _nearest_heading(anc: _BoxGeom) -> tuple[str | None, _BoxGeom | None]:
        if not sorted_h:
            return "sec_01", None
        best_sec: tuple[float, int] | None = None
        for si, h in enumerate(sorted_h):
            dy = anc.dcy - h.dcy
            dx = anc.dcx - h.dcx
            if dy >= -0.5 * h.short_side:
                dist = dy + 0.85 * abs(dx)
                if best_sec is None or dist < best_sec[0]:
                    best_sec = (dist, si)
        if best_sec is None:
            return "sec_01", sorted_h[0]
        return f"sec_{best_sec[1] + 1:02d}", sorted_h[best_sec[1]]

    # Build final DishPriceMatch list
    items: list[DishPriceMatch] = []
    mode_counts: Counter[str] = Counter()

    for d in dishes:
        did = d.inp.crop_id
        if did in merged_into or did in desc_parent:
            continue
        name_ids = dish_names[did]
        raw_dish_text = " ".join(by_id[nid].inp.text.strip() for nid in name_ids)
        descs = [cid for cid, pid in desc_parent.items() if pid == did or pid in name_ids]
        sec_id, sec_h = _nearest_heading(d)

        prices_out: list[dict[str, Any]] = []
        price_crop_ids: list[str] = []
        match_modes: list[str] = []
        edge_costs: list[float] = []
        flags: list[str] = []

        if did in inline_prices_by_dish:
            clean_txt, in_list = inline_prices_by_dish[did]
            # Prepend any merged upper line
            if len(name_ids) > 1:
                prefix_txt = " ".join(by_id[nid].inp.text.strip() for nid in name_ids[:-1])
                clean_txt = f"{prefix_txt} {clean_txt}".strip()
            for pp in in_list:
                prices_out.append(asdict(pp))
            price_crop_ids.append(did)
            match_modes.append("inline")
            edge_costs.append(0.0)
            mode_counts["inline"] += 1
        else:
            clean_txt = raw_dish_text
            linked = dish_to_clusters[did]
            if linked:
                for pc, mode, cost in linked:
                    price_crop_ids.extend(pc.box_ids)
                    match_modes.append(mode)
                    edge_costs.append(cost)
                    mode_counts[mode] += 1
                    if pc.is_tax_pair:
                        flags.append("tax_pair_fused")
                    if pc.in_aligned_col:
                        flags.append("aligned_col")
                    if pc.in_aligned_row:
                        flags.append("aligned_row")
                    for pp in pc.parsed:
                        d_pp = asdict(pp)
                        if not d_pp.get("tier_label") and pc.col_tier_label:
                            d_pp["tier_label"] = pc.col_tier_label
                        prices_out.append(d_pp)
            elif sec_h is not None and sec_h.inp.crop_id in uniform_headers:
                up = uniform_headers[sec_h.inp.crop_id]
                prices_out.append(asdict(up))
                price_crop_ids.append(sec_h.inp.crop_id)
                match_modes.append("section_uniform")
                edge_costs.append(0.0)
                mode_counts["section_uniform"] += 1
                flags.append("inherited_uniform_price")

        margin = dish_margin.get(did, 1.0)
        if prices_out and margin < 0.35:
            flags.append("low_margin")
        if not prices_out and (price_clusters or uniform_headers):
            flags.append("unpriced_dish")

        items.append(DishPriceMatch(
            item_id=f"item_{len(items) + 1:03d}",
            dish_crop_ids=name_ids,
            dish_text=raw_dish_text,
            clean_dish_text=clean_txt,
            desc_crop_ids=descs,
            price_crop_ids=price_crop_ids,
            prices=prices_out,
            match_modes=match_modes,
            edge_costs=edge_costs,
            edge_margin=margin,
            flags=sorted(set(flags)),
            section_id=sec_id,
        ))

    unmatched_price_ids: list[str] = []
    for pc in price_clusters:
        if pc.cluster_id not in assigned_cluster_to_dish:
            unmatched_price_ids.extend(pc.box_ids)

    matched_dishes = sum(1 for it in items if it.prices)
    total_dishes = len(items)
    total_price_clusters = len(price_clusters)
    matched_clusters = len(assigned_cluster_to_dish)

    stats = {
        "total_regions": len(regions),
        "total_dishes": total_dishes,
        "matched_dishes": matched_dishes,
        "dish_match_rate": round(matched_dishes / total_dishes, 4) if total_dishes else 0.0,
        "total_price_boxes": len(price_boxes),
        "total_price_clusters": total_price_clusters,
        "matched_price_clusters": matched_clusters,
        "unmatched_price_boxes": len(unmatched_price_ids),
        "tax_pairs_fused": len(tax_pairs),
        "mode_counts": dict(mode_counts),
        "has_v_below_h_price": mode_counts.get("v_below_h_price", 0) > 0,
        "has_inline_price": mode_counts.get("inline", 0) > 0,
        "has_tax_pair": len(tax_pairs) > 0,
        "has_multi_tier": any(k.startswith("multi_tier:") for k in mode_counts),
        "has_section_uniform": mode_counts.get("section_uniform", 0) > 0,
        "multi_price_boxes_split": len({sr["parent_crop_id"] for sr in split_records}),
        "multi_price_subboxes_created": len(split_records),
    }

    return DishPricePageResult(
        page_id=page_id,
        page_tilt_deg=round(math.degrees(theta_page), 2),
        roles=roles,
        items=items,
        unmatched_price_ids=unmatched_price_ids,
        tax_pairs=tax_pairs,
        aligned_price_cols=[round(x, 1) for x in aligned_cols],
        aligned_price_rows=[round(y, 1) for y in aligned_rows],
        stats=stats,
        split_regions=split_records,
    )
