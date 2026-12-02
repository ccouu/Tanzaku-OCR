"""Reusable Japanese-menu language-scope audit and opt-in quarantine/filter module.

Classifies CTC vocabularies, CharLM token/n-gram tables, lexicon/trie/DB terms, and
source menu labels/pages into explicit, evidence-backed categories without blanket-banning
shared Japanese/Chinese kanji or Japanese Chinese-cuisine dish names.

Primary reference standards cited in audit evidence:
- Unicode Standard & UAX #38 (Unihan Database): https://www.unicode.org/reports/tr38/
- Unicode Code Charts & Scripts: https://www.unicode.org/charts/
- JIS X 0208 / JIS X 0213:2004 Japanese Industrial Standards (via Python stdlib cp932 & euc_jis_2004):
  https://www.jisc.go.jp/
- Agency for Cultural Affairs (Bunkacho) Joyo Kanji list:
  https://www.bunka.go.jp/kokugo_nihongo/sisaku/joho/joho/kijun/naikaku/kanji/
- PRC GB 2312 / GBK / GB 18030 encoding tables (via Python stdlib gb2312 & gbk) for non-JIS Simplified-only Han evidence.
"""
from __future__ import annotations

from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any, Sequence
import unicodedata

PRIMARY_REFERENCES = {
    "unicode_unihan": "https://www.unicode.org/reports/tr38/",
    "unicode_charts": "https://www.unicode.org/charts/",
    "jis_standards": "https://www.jisc.go.jp/",
    "bunkacho_joyo_kanji": "https://www.bunka.go.jp/kokugo_nihongo/sisaku/joho/joho/kijun/naikaku/kanji/",
}

INTERNAL_LM_TOKENS = frozenset({"<BOS>", "<EOS>", "<DIG>", "<UNK>", "\t"})

# Approved menu punctuation, currencies, brackets, bullets, arrows, circled numbers, math/unit symbols
APPROVED_MENU_SYMBOLS = frozenset(
    " !\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
    "¥￥¢£€°±×÷·•…‥―‐‑–—‘’“”„′″※†‡§¶"
    "、。〃々〆〇〈〉《》「」『』【】〒〓〔〕〖〗〘〙〚〛〜〝〞〟"
    "・ーヽヾゝゞ゛゜"
    "！＂＃＄％＆＇（）＊＋，－．／：；＜＝＞？＠［＼］＾＿｀｛｜｝～｡｢｣､･"
    "★☆♪♫♬♡♥♠♣♦○◎●△▲▽▼□■◇◆▶◀▷◁→←↑↓↔⇒⇔"
    "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳"
    "❶❷❸❹❺❻❼❽❾❿"
    "℃℉ℓ㎖㎗㏄㎏㎎㎝㎜㎡№℡㈱㈲"
    "«»≪≫"
)

# Simplified-Chinese-specific multi-character menu/UI phrases (only used as phrase signals
# when Kana is absent; NEVER used to reject Japanese dishes containing Kana or Japanese context)
SC_PHRASE_SIGNALS = (
    "欢迎光临", "扫码点餐", "微信", "支付宝", "人民币", "特价", "优惠", "精选",
    "推荐", "免费", "套餐", "热菜", "凉菜", "饮品", "酒水", "小炒",
    "盖浇饭", "炒面", "汤面", "水饺", "馄饨", "烧烤", "火锅", "干锅",
    "麻辣烫", "宫保鸡丁", "鱼香肉丝", "水煮鱼", "酸菜鱼",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _encodable(ch: str, encoding: str) -> bool:
    try:
        ch.encode(encoding)
        return True
    except UnicodeEncodeError:
        return False


def _is_hiragana(cp: int) -> bool:
    return 0x3040 <= cp <= 0x309F


def _is_katakana(cp: int) -> bool:
    return (0x30A0 <= cp <= 0x30FF) or (0x31F0 <= cp <= 0x31FF) or (0xFF65 <= cp <= 0xFF9F)


def _is_cjk_ideograph(cp: int) -> bool:
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0xF900 <= cp <= 0xFAFF)
        or (0x20000 <= cp <= 0x323AF)
    )


def _is_hangul(cp: int) -> bool:
    return (
        (0xAC00 <= cp <= 0xD7AF)
        or (0x1100 <= cp <= 0x11FF)
        or (0x3130 <= cp <= 0x318F)
        or (0xA960 <= cp <= 0xA97F)
        or (0xD7B0 <= cp <= 0xD7FF)
    )


def _script_name(ch: str) -> str:
    cp = ord(ch)
    if _is_hiragana(cp):
        return "Hiragana"
    if _is_katakana(cp):
        return "Katakana"
    if _is_cjk_ideograph(cp):
        return "Han"
    if _is_hangul(cp):
        return "Hangul"
    if cp < 0x80:
        return "ASCII"
    if 0x0080 <= cp <= 0x024F:
        return "Latin_Extended_EU"
    if 0x1E00 <= cp <= 0x1EFF:
        return "Latin_Extended_Additional_Vietnamese"
    if 0x0370 <= cp <= 0x03FF:
        return "Greek"
    if 0x0400 <= cp <= 0x04FF:
        return "Cyrillic"
    if 0x0600 <= cp <= 0x06FF:
        return "Arabic"
    if 0x0E00 <= cp <= 0x0E7F:
        return "Thai"
    if 0xFF00 <= cp <= 0xFFEF:
        return "Halfwidth_Fullwidth"
    return "Common_or_Symbol"


def classify_token(token: str) -> dict[str, Any]:
    """Classify a single CTC scalar or CharLM token with Unicode/JIS/GB evidence."""
    if token in INTERNAL_LM_TOKENS:
        return {
            "token": token,
            "codepoint": None,
            "unicode_name": "INTERNAL_LM_MARKER",
            "category": "INTERNAL",
            "script": "Internal",
            "classification": "internal_lm_token",
            "subcategory": "lm_schema_marker",
            "confidence": "high",
            "evidence": "Internal CharLM schema/boundary/class marker (NOT an OCR character).",
        }
    if len(token) != 1:
        return {
            "token": token,
            "codepoint": None,
            "unicode_name": "MULTI_CHAR_TOKEN",
            "category": "OTHER",
            "script": "Multi",
            "classification": "invalid_or_control",
            "subcategory": "multi_scalar",
            "confidence": "high",
            "evidence": f"Unexpected multi-scalar token of length {len(token)}.",
        }

    ch = token
    cp = ord(ch)
    cat = unicodedata.category(ch)
    uname = unicodedata.name(ch, f"UNNAMED_U+{cp:04X}")
    script = _script_name(ch)
    nfkc = unicodedata.normalize("NFKC", ch)

    base = {
        "token": ch,
        "codepoint": f"U+{cp:04X}",
        "unicode_name": uname,
        "category": cat,
        "script": script,
        "nfkc_form": nfkc,
        "nfkc_differs": nfkc != ch,
    }

    # 1. Control / format / private-use / surrogate / unassigned
    if cat in ("Cc", "Cf", "Cs", "Co", "Cn"):
        return {
            **base,
            "classification": "invalid_or_control",
            "subcategory": f"unicode_{cat}",
            "confidence": "high",
            "evidence": f"Non-printable/control/private-use Unicode category {cat}.",
        }

    # 2. ASCII letters & digits
    if ("A" <= ch <= "Z") or ("a" <= ch <= "z") or ("0" <= ch <= "9"):
        return {
            **base,
            "classification": "english_ascii",
            "subcategory": "ascii_digit" if ch.isdigit() else "ascii_letter",
            "confidence": "high",
            "evidence": "Standard ASCII letter/digit intended for Japanese+English menus.",
        }

    # 3. Fullwidth ASCII letters/digits (note: canonical_ctc normalizes fullwidth digits to ASCII)
    if (0xFF10 <= cp <= 0xFF19) or (0xFF21 <= cp <= 0xFF3A) or (0xFF41 <= cp <= 0xFF5A):
        return {
            **base,
            "classification": "english_ascii",
            "subcategory": "fullwidth_ascii_variant",
            "confidence": "high",
            "evidence": f"Fullwidth ASCII variant (NFKC={nfkc!r}); valid in Japanese typography.",
        }

    # 4. Hiragana & Katakana
    if _is_hiragana(cp) or _is_katakana(cp):
        return {
            **base,
            "classification": "valid_japanese",
            "subcategory": script.lower(),
            "confidence": "high",
            "evidence": f"Native Japanese {script}.",
        }

    # 5. Approved menu symbols / punctuation / currencies / brackets / circled numbers
    if ch in APPROVED_MENU_SYMBOLS or cat.startswith(("P", "S", "Z", "N")):
        if ch in APPROVED_MENU_SYMBOLS:
            return {
                **base,
                "classification": "approved_menu_symbol",
                "subcategory": "menu_punctuation_or_symbol",
                "confidence": "high",
                "evidence": f"Approved Japanese/English menu symbol or punctuation ({cat}).",
            }
        # Other punctuation/symbol/number (e.g., unusual dingbats, Roman numerals, circled CJK)
        in_jis = _encodable(ch, "cp932") or _encodable(ch, "euc_jis_2004")
        return {
            **base,
            "classification": "approved_menu_symbol" if in_jis else "invalid_or_control",
            "subcategory": "jis_symbol_or_num" if in_jis else f"non_jis_symbol_{cat}",
            "confidence": "medium",
            "evidence": "Present in JIS X 0208/0213 symbol set." if in_jis else f"Non-JIS symbol/number ({cat}); review before keeping.",
        }

    # 6. Hangul or other non-target scripts
    if _is_hangul(cp):
        return {
            **base,
            "classification": "other_language_script",
            "subcategory": "hangul",
            "confidence": "high",
            "evidence": "Korean Hangul syllable/jamo; outside Japanese+English menu scope.",
        }
    if script in ("Cyrillic", "Arabic", "Thai"):
        return {
            **base,
            "classification": "other_language_script",
            "subcategory": script.lower(),
            "confidence": "high",
            "evidence": f"{script} script; outside Japanese+English menu scope.",
        }
    if script == "Greek":
        in_jis = _encodable(ch, "cp932")
        return {
            **base,
            "classification": "approved_menu_symbol" if in_jis else "other_language_script",
            "subcategory": "jis_greek_symbol" if in_jis else "greek",
            "confidence": "medium",
            "evidence": "Greek letter present in JIS X 0208 (occasionally used in menu/brand labels)." if in_jis else "Non-JIS Greek letter.",
        }

    # 7. Non-ASCII Latin (EU loanwords like café/brûlée vs Vietnamese Latin Extended Additional ả/ứ)
    if script == "Latin_Extended_Additional_Vietnamese":
        return {
            **base,
            "classification": "extended_latin_review",
            "subcategory": "vietnamese_diacritic_latin",
            "confidence": "high",
            "evidence": "Unicode Latin Extended Additional (U+1E00..U+1EFF), primarily Vietnamese diacritic; review source context (Vietnamese vs Japanese loanword).",
        }
    if script == "Latin_Extended_EU":
        return {
            **base,
            "classification": "extended_latin_review",
            "subcategory": "european_diacritic_latin",
            "confidence": "medium",
            "evidence": "European diacritic Latin (e.g. café/brûlée/crêpe/rosé); review source menu context.",
        }

    # 8. CJK Unified Ideographs (Han) — JIS X 0208 / JIS X 0213:2004 vs GB2312/GBK evidence
    if _is_cjk_ideograph(cp):
        in_cp932 = _encodable(ch, "cp932")
        in_jis2004 = _encodable(ch, "euc_jis_2004")
        in_gb2312 = _encodable(ch, "gb2312")
        in_gbk = _encodable(ch, "gbk")
        if in_cp932:
            return {
                **base,
                "classification": "valid_japanese",
                "subcategory": "jis_x_0208_kanji",
                "confidence": "high",
                "evidence": "Present in JIS X 0208 / CP932 (standard Japanese kanji; includes shared Han & Japanese Chinese-cuisine dish kanji).",
                "encoding_flags": {"cp932": True, "euc_jis_2004": in_jis2004, "gb2312": in_gb2312, "gbk": in_gbk},
            }
        if in_jis2004:
            return {
                **base,
                "classification": "valid_japanese",
                "subcategory": "jis_x_0213_kanji",
                "confidence": "high",
                "evidence": "Present in JIS X 0213:2004 (euc_jis_2004, Japanese Levels 3-4 incl. rare fish/food/name kanji such as 𩸽).",
                "encoding_flags": {"cp932": False, "euc_jis_2004": True, "gb2312": in_gb2312, "gbk": in_gbk},
            }
        if in_gb2312 or in_gbk:
            return {
                **base,
                "classification": "suspected_simplified_chinese",
                "subcategory": "gb2312_non_jis_han" if in_gb2312 else "gbk_non_jis_han",
                "confidence": "high" if in_gb2312 else "medium",
                "evidence": (
                    "Absent from JIS X 0208 (cp932) and JIS X 0213:2004 (euc_jis_2004), "
                    f"present in {'GB2312' if in_gb2312 else 'GBK'} PRC Chinese standard; strong Simplified-Chinese indicator."
                ),
                "encoding_flags": {"cp932": False, "euc_jis_2004": False, "gb2312": in_gb2312, "gbk": in_gbk},
            }
        return {
            **base,
            "classification": "shared_han_context_required",
            "subcategory": "non_jis_non_gbk_han",
            "confidence": "low",
            "evidence": "Han ideograph outside JIS X 0208/0213 and GBK; inspect source image/context before classifying.",
            "encoding_flags": {"cp932": False, "euc_jis_2004": False, "gb2312": False, "gbk": False},
        }

    return {
        **base,
        "classification": "other_language_script",
        "subcategory": f"unclassified_{cat}",
        "confidence": "low",
        "evidence": f"Unclassified scalar ({cat}, script={script}); requires manual review.",
    }


def assess_text_language_scope(text: str) -> dict[str, Any]:
    """Assess a menu line or lexicon term at the text/phrase level (never single-char regex alone)."""
    has_kana = False
    sc_chars: list[str] = []
    other_script_chars: list[str] = []
    viet_latin_chars: list[str] = []
    eu_latin_chars: list[str] = []
    shared_han_review: list[str] = []
    invalid_chars: list[str] = []
    han_count = 0
    ascii_count = 0

    for ch in text:
        info = classify_token(ch)
        cls = info["classification"]
        sub = info["subcategory"]
        if cls == "valid_japanese":
            if sub in ("hiragana", "katakana"):
                has_kana = True
            else:
                han_count += 1
        elif cls == "english_ascii":
            ascii_count += 1
        elif cls == "suspected_simplified_chinese":
            sc_chars.append(ch)
            han_count += 1
        elif cls == "other_language_script":
            other_script_chars.append(ch)
        elif cls == "extended_latin_review":
            if sub == "vietnamese_diacritic_latin":
                viet_latin_chars.append(ch)
            else:
                eu_latin_chars.append(ch)
        elif cls == "shared_han_context_required":
            shared_han_review.append(ch)
            han_count += 1
        elif cls == "invalid_or_control":
            invalid_chars.append(ch)

    sc_phrase_hits = [p for p in SC_PHRASE_SIGNALS if p in text] if not has_kana else []

    if sc_chars or sc_phrase_hits:
        if has_kana:
            verdict = "mixed_japanese_and_sc_review"
            reason = f"Contains Simplified-Chinese-only Han {sorted(set(sc_chars))} alongside Japanese Kana"
        else:
            verdict = "suspected_simplified_chinese"
            reason = f"Non-JIS GB2312/GBK Han {sorted(set(sc_chars))} / SC phrase {sc_phrase_hits} with no Japanese Kana"
    elif other_script_chars:
        verdict = "other_language_script"
        reason = f"Non-target script characters {sorted(set(other_script_chars))}"
    elif viet_latin_chars:
        verdict = "other_language_vietnamese_review"
        reason = f"Vietnamese diacritic Latin {sorted(set(viet_latin_chars))}"
    elif invalid_chars:
        verdict = "invalid_or_control"
        reason = f"Invalid/control characters {[hex(ord(c)) for c in sorted(set(invalid_chars))]}"
    elif shared_han_review:
        verdict = "shared_han_context_required"
        reason = f"Non-JIS/non-GBK Han {sorted(set(shared_han_review))} requires context review"
    elif eu_latin_chars:
        verdict = "extended_latin_review"
        reason = f"European diacritic Latin {sorted(set(eu_latin_chars))} (likely loanword/brand; review)"
    else:
        verdict = "japanese_english_menu_ok"
        reason = "All characters within Japanese/English/approved-menu-symbol scope"

    return {
        "verdict": verdict,
        "reason": reason,
        "has_kana": has_kana,
        "han_count": han_count,
        "ascii_count": ascii_count,
        "sc_chars": sorted(set(sc_chars)),
        "sc_phrase_hits": sc_phrase_hits,
        "other_script_chars": sorted(set(other_script_chars)),
        "viet_latin_chars": sorted(set(viet_latin_chars)),
        "eu_latin_chars": sorted(set(eu_latin_chars)),
        "shared_han_review": sorted(set(shared_han_review)),
        "invalid_chars": sorted(set(invalid_chars)),
    }


def audit_char_lm_file(path: Path, *, role: str) -> dict[str, Any]:
    """Read-only audit of a CharLM .json.gz (both token inventory and n-gram usage counts)."""
    p = Path(path)
    with gzip.open(p, "rt", encoding="utf-8") as f:
        lm = json.load(f)

    uni: dict[str, int] = lm.get("uni", {})
    bi: dict[str, dict[str, int]] = lm.get("bi", {})
    tri: dict[str, dict[str, int]] = lm.get("tri", {})
    quad: dict[str, dict[str, int]] = lm.get("quad", {})
    vocab_chars: list[str] = list(lm.get("vocab_chars", []))

    all_tokens = set(vocab_chars) | set(uni.keys())
    for tbl in (bi, tri, quad):
        for ctx, nxt_map in tbl.items():
            for part in ctx.split("\t"):
                if part:
                    all_tokens.add(part)
            for tok in nxt_map.keys():
                all_tokens.add(tok)

    # Compute exact unigram + context usage for flagged tokens
    by_class: Counter = Counter()
    flagged_tokens: list[dict[str, Any]] = []
    internal_markers_found: list[str] = []

    for tok in sorted(all_tokens):
        info = classify_token(tok)
        cls = info["classification"]
        by_class[cls] += 1
        if cls == "internal_lm_token":
            internal_markers_found.append(tok)
            continue
        if cls in ("suspected_simplified_chinese", "other_language_script", "extended_latin_review", "shared_han_context_required", "invalid_or_control"):
            # Gather top bigram/trigram contexts containing tok
            sample_ngrams: list[dict[str, Any]] = []
            for ctx, nxt_map in tri.items():
                if tok in ctx.split("\t") or tok in nxt_map:
                    for nxt, cnt in sorted(nxt_map.items(), key=lambda x: -x[1])[:3]:
                        if tok in ctx.split("\t") or nxt == tok:
                            sample_ngrams.append({"ngram": ctx.replace("\t", "") + nxt, "count": int(cnt)})
                            if len(sample_ngrams) >= 8:
                                break
                if len(sample_ngrams) >= 8:
                    break
            flagged_tokens.append({
                **info,
                "in_vocab_chars": tok in vocab_chars,
                "uni_count": int(uni.get(tok, 0)),
                "sample_trigrams": sample_ngrams,
            })

    return {
        "path": p.as_posix(),
        "role": role,
        "sha256": sha256_file(p),
        "schema_version": lm.get("schema_version"),
        "context_transform": lm.get("context_transform"),
        "reverse": bool(lm.get("reverse", False)),
        "vocab_chars_count": len(vocab_chars),
        "vocab_sha256": lm.get("vocab_sha256"),
        "uni_count": len(uni),
        "bi_contexts": len(bi),
        "tri_contexts": len(tri),
        "quad_contexts": len(quad),
        "provenance": lm.get("provenance"),
        "internal_markers_excluded_from_ocr": sorted(internal_markers_found),
        "token_counts_by_class": dict(by_class),
        "flagged_tokens_count": len(flagged_tokens),
        "flagged_tokens": flagged_tokens,
    }


def audit_trie_file(path: Path, *, role: str) -> dict[str, Any]:
    """Read-only audit of a lexicon_index_*.json.gz trie artifact."""
    p = Path(path)
    with gzip.open(p, "rt", encoding="utf-8") as f:
        data = json.load(f)
    entries = data.get("entries", [])
    verdict_counts: Counter = Counter()
    flagged: list[dict[str, Any]] = []
    for e in entries:
        term = str(e.get("canonical_term") or e.get("display_term") or "")
        a = assess_text_language_scope(term)
        verdict_counts[a["verdict"]] += 1
        if a["verdict"] != "japanese_english_menu_ok":
            flagged.append({
                "entry_id": e.get("entry_id"),
                "canonical_term": term,
                "display_term": e.get("display_term"),
                "source_tier": e.get("source_tier"),
                "sources": e.get("sources"),
                **a,
            })
    return {
        "path": p.as_posix(),
        "role": role,
        "sha256": sha256_file(p),
        "schema_version": data.get("schema_version"),
        "total_entries": len(entries),
        "verdict_counts": dict(verdict_counts),
        "flagged_count": len(flagged),
        "flagged_entries": flagged[:300],
    }


def audit_sqlite_culinary_db(db_path: Path) -> dict[str, Any]:
    """Read-only audit of Japanese surface terms & readings in culinary_menu.db
    (strictly separated from English translations/romaji/descriptions).
    """
    p = Path(db_path).resolve()
    con = sqlite3.connect(f"file:{p.as_posix()}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT id, canonical_jp, reading_hiragana, category, source FROM menu_dictionary"
        ).fetchall()
    finally:
        con.close()

    verdict_counts: Counter = Counter()
    by_source_flagged: Counter = Counter()
    flagged_rows: list[dict[str, Any]] = []
    for row_id, jp, hira, cat, src in rows:
        jp_s = str(jp or "")
        a = assess_text_language_scope(jp_s)
        verdict_counts[a["verdict"]] += 1
        if a["verdict"] != "japanese_english_menu_ok":
            by_source_flagged[f"{src}:{a['verdict']}"] += 1
            flagged_rows.append({
                "id": row_id,
                "canonical_jp": jp_s,
                "reading_hiragana": str(hira or ""),
                "category": str(cat or ""),
                "source": str(src or ""),
                **a,
            })
    return {
        "path": p.as_posix(),
        "role": "read_only_culinary_menu_db",
        "sha256": sha256_file(p),
        "total_rows": len(rows),
        "audited_columns": ["canonical_jp", "reading_hiragana (context)"],
        "excluded_english_columns": ["name_en", "description_en", "romaji"],
        "verdict_counts": dict(verdict_counts),
        "flagged_by_source_and_verdict": dict(by_source_flagged.most_common(30)),
        "flagged_count": len(flagged_rows),
        "flagged_sample": flagged_rows[:250],
    }


def apply_opt_in_language_scope_filter(
    records: Sequence[dict[str, Any]],
    *,
    allow_extended_latin_eu: bool = True,
    exclude_page_ids: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Opt-in source/line language-scope quarantine filter for future preparation pipelines.

    - Keeps valid Japanese (incl. shared Han, JIS X 0213 rare fish kanji, Japanese Chinese-cuisine
      dishes like 麻婆豆腐/担々麺/小籠包/餃子/叉焼), ASCII English, and approved menu symbols.
    - Quarantines Simplified-Chinese-only lines/pages, Hangul/other scripts, Vietnamese diacritics,
      invalid/control chars, and explicitly excluded non-Japanese pages.
    - Returns `(kept_records, quarantined_records, summary_audit)`.
    """
    excl_pages = exclude_page_ids or set()
    kept: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []
    reasons: Counter = Counter()

    for rec in records:
        pid = str(rec.get("restaurant_id") or rec.get("parent_id") or "")
        if pid and pid in excl_pages:
            reasons["excluded_non_japanese_page"] += 1
            quarantined.append({**rec, "language_quarantine_reason": "excluded_non_japanese_page"})
            continue
        txt = str(rec.get("canonical_text", rec.get("original_text", rec.get("text", ""))))
        if not txt.strip():
            kept.append(rec)
            continue
        a = assess_text_language_scope(txt)
        v = a["verdict"]
        if v == "japanese_english_menu_ok":
            kept.append(rec)
        elif v == "extended_latin_review" and allow_extended_latin_eu:
            kept.append(rec)
        else:
            reasons[v] += 1
            quarantined.append({**rec, "language_quarantine_reason": v, "language_audit": a})

    return kept, quarantined, {
        "input_count": len(records),
        "kept_count": len(kept),
        "quarantined_count": len(quarantined),
        "quarantine_by_reason": dict(reasons),
    }
