#!/usr/bin/env python3
"""Build candidate lexicon_index_v6_20261204.json.gz and char_lm_4g_v5_2326.json.gz
from Retty text-only menu terms (data/raw/retty_menu_terms_20261203/terms.jsonl).

Candidate-only: never modifies lexicon_v5, culinary_menu_v5, or char_lm_4g_v4.
Strict split isolation: excludes any restaurant_id appearing in Clean Held-Out v3 or Batch 7 Held-Out.
"""
from __future__ import annotations

from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.recognition.label_normalization import normalize_digits, normalize_parentheses

RETTY_DIR = ROOT / "data/raw/retty_menu_terms_20261203"
RETTY_TERMS = RETTY_DIR / "terms.jsonl"
RETTY_RESTAURANTS = RETTY_DIR / "restaurants.jsonl"

LEX_V5 = ROOT / "data/processed/lexicon/lexicon_index_v5_20261203.json.gz"
CHARLM_V4 = ROOT / "data/processed/lexicon/char_lm_4g_v4_2326.json.gz"

LEX_V6 = ROOT / "data/processed/lexicon/lexicon_index_v6_20261204.json.gz"
CHARLM_V5 = ROOT / "data/processed/lexicon/char_lm_4g_v5_2326.json.gz"
AUDIT_OUT = ROOT / "data/processed/lexicon/lexicon_v6_charlm_v5_audit_20261204.json"

HELDOUT_MANIFESTS = [
    ROOT / "data/processed/recognition/clean_heldout_v3_20261203/clean_heldout_v3.jsonl",
    ROOT / "outputs/recognition/training_runs/l4_v15_batch7_20261203/evaluation/_b7_heldout_tmp.jsonl",
]

JP_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff]")
CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")
PURE_NUM_RE = re.compile(r"^[\s0-9.,¥￥円()（）/\-~〜・&＆+%!！?？:：]+$")
BAD_SUBSTR = (
    "#NAME?",
    "http",
    "www.",
    "ご予約",
    "お受けしておりません",
    "変更可能",
    "のお客様",
    "食べ放題",
    "飲み放題",
    "分制",
    "円",
)
BAD_CHARS = set("。！？!?#%@")
STRIP_CHARS = " \t\r\n\"'`*_~^#=|<>・●◆★☆■□▲△▼▽※♪♫◎○◇【】「」『』《》〈〉[]()"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_heldout_restaurant_ids() -> set[str]:
    heldout_rids: set[str] = set()
    for p in HELDOUT_MANIFESTS:
        if p.exists():
            txt = p.read_text(encoding="utf-8")
            for m in re.findall(r"1000\d{8}", txt):
                heldout_rids.add(m)
    return heldout_rids


def clean_menu_item(raw: str) -> str | None:
    s = CTRL_RE.sub("", raw).strip(STRIP_CHARS).strip()
    s = re.sub(r"\s+", " ", s)
    s = normalize_digits(normalize_parentheses(s))
    if not (2 <= len(s) <= 24):
        return None
    if PURE_NUM_RE.match(s):
        return None
    if not JP_RE.search(s):
        return None
    if any(b in s for b in BAD_SUBSTR):
        return None
    if any(ch in BAD_CHARS for ch in s):
        return None
    return s


def main() -> int:
    t0 = time.perf_counter()

    # 1. Check split isolation against held-out restaurant IDs
    scraped_rids: set[str] = set()
    for line in RETTY_RESTAURANTS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            scraped_rids.add(str(json.loads(line).get("restaurant_id", "")))
    heldout_rids = find_heldout_restaurant_ids()
    overlap_rids = scraped_rids & heldout_rids
    print(
        f"[ISOLATION] scraped_rids={len(scraped_rids)} heldout_rids={len(heldout_rids)} overlap_excluded={len(overlap_rids)}",
        flush=True,
    )

    # 2. Extract and clean Retty menu_item terms
    raw_menu_items = 0
    excluded_overlap_rows = 0
    clean_counts: Counter[str] = Counter()
    for line in RETTY_TERMS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("kind") != "menu_item":
            continue
        raw_menu_items += 1
        if str(r.get("restaurant_id", "")) in overlap_rids:
            excluded_overlap_rows += 1
            continue
        cleaned = clean_menu_item(str(r.get("clean") or ""))
        if cleaned:
            clean_counts[cleaned] += 1

    print(
        f"[CLEAN] raw_menu_items={raw_menu_items} excluded_overlap={excluded_overlap_rows} "
        f"clean_unique={len(clean_counts)} clean_total_occ={sum(clean_counts.values())}",
        flush=True,
    )

    # 3. Build candidate lexicon_index_v6_20261204.json.gz from lexicon_v5
    with gzip.open(LEX_V5, "rt", encoding="utf-8") as f:
        lex_obj: dict[str, Any] = json.load(f)
    entries: list[dict[str, Any]] = lex_obj["entries"]
    lex_v5_count = len(entries)
    existing_lex = {(e.get("canonical_term") or e.get("display_term") or "").strip() for e in entries}
    next_entry_id = max((int(e.get("entry_id", 0)) for e in entries), default=-1) + 1

    new_lex_terms = sorted(t for t in clean_counts if t not in existing_lex)
    for term in new_lex_terms:
        cnt = clean_counts[term]
        occ_tier = "High" if cnt >= 10 else ("Medium" if cnt >= 3 else "Low")
        entries.append(
            {
                "entry_id": next_entry_id,
                "canonical_term": term,
                "display_term": term,
                "source_tier": "retty_text_scraped",
                "sources": ["retty_menu_terms_20261203"],
                "category": "retty_scraped_menu_item",
                "standalone_tier": "High",
                "occurrence_tier": occ_tier,
                "db_id": None,
                "aliases": [],
                "categories": ["other"],
            }
        )
        next_entry_id += 1

    lex_obj.setdefault("metadata", {})["retty_1000_merged"] = True
    lex_obj["metadata"]["entry_count"] = len(entries)
    lex_obj["metadata"]["retty_1000_new_entries"] = len(new_lex_terms)
    lex_obj["metadata"]["version"] = "v6_20261204"
    with gzip.open(LEX_V6, "wt", encoding="utf-8", compresslevel=6) as f:
        json.dump(lex_obj, f, ensure_ascii=False, separators=(",", ":"))
    print(f"[LEX_V6] {lex_v5_count} -> {len(entries)} (+{len(new_lex_terms)} new terms) -> {LEX_V6}", flush=True)

    # 4. Build candidate char_lm_4g_v5_2326.json.gz from char_lm_4g_v4_2326.json.gz
    with gzip.open(CHARLM_V4, "rt", encoding="utf-8") as f:
        lm_obj: dict[str, Any] = json.load(f)
    vocab_set = set(lm_obj["vocab_chars"])
    uni: dict[str, int] = lm_obj["uni"]
    bi: dict[str, dict[str, int]] = lm_obj["bi"]
    tri: dict[str, dict[str, int]] = lm_obj["tri"]
    quad: dict[str, dict[str, int]] = lm_obj["quad"]

    v4_uni_total = sum(uni.values())
    lm_unique_added = 0
    lm_weighted_lines_added = 0
    cap = 5
    for term, cnt in sorted(clean_counts.items()):
        if any(ch not in vocab_set and not ch.isspace() for ch in term):
            continue
        weight = min(cnt, cap)
        lm_unique_added += 1
        lm_weighted_lines_added += weight
        p3 = p2 = p1 = "<BOS>"
        for ch in term:
            if ch not in vocab_set:
                p3 = p2 = p1 = "<UNK>"
                continue
            uni[ch] = uni.get(ch, 0) + weight
            b_row = bi.setdefault(p1, {})
            b_row[ch] = b_row.get(ch, 0) + weight
            k2 = f"{p2}\t{p1}"
            t_row = tri.setdefault(k2, {})
            t_row[ch] = t_row.get(ch, 0) + weight
            k3 = f"{p3}\t{p2}\t{p1}"
            q_row = quad.setdefault(k3, {})
            q_row[ch] = q_row.get(ch, 0) + weight
            ctx_ch = "<DIG>" if ("0" <= ch <= "9") else ch
            p3, p2, p1 = p2, p1, ctx_ch

    v5_uni_total = sum(uni.values())
    lm_obj.setdefault("provenance", {})["retty_1000_menu_items_unique"] = lm_unique_added
    lm_obj["provenance"]["retty_1000_menu_items_weighted_cap5"] = lm_weighted_lines_added
    lm_obj["provenance"]["retty_1000_overlap_rids_excluded"] = len(overlap_rids)
    with gzip.open(CHARLM_V5, "wt", encoding="utf-8", compresslevel=6) as f:
        json.dump(lm_obj, f, ensure_ascii=False, separators=(",", ":"))
    print(
        f"[CHARLM_V5] uni_total {v4_uni_total} -> {v5_uni_total} (+{v5_uni_total - v4_uni_total}), "
        f"unique_items={lm_unique_added}, weighted_lines={lm_weighted_lines_added} -> {CHARLM_V5}",
        flush=True,
    )

    audit = {
        "scraped_restaurant_ids": len(scraped_rids),
        "heldout_restaurant_ids_checked": len(heldout_rids),
        "overlap_restaurant_ids_excluded": sorted(overlap_rids),
        "raw_menu_items": raw_menu_items,
        "excluded_overlap_rows": excluded_overlap_rows,
        "clean_unique_menu_items": len(clean_counts),
        "clean_total_occurrences": sum(clean_counts.values()),
        "lexicon_v5_entries": lex_v5_count,
        "lexicon_v6_entries": len(entries),
        "lexicon_v6_new_terms": len(new_lex_terms),
        "lexicon_v6_sha256": sha256_file(LEX_V6),
        "charlm_v4_uni_total": v4_uni_total,
        "charlm_v5_uni_total": v5_uni_total,
        "charlm_v5_unique_terms_added": lm_unique_added,
        "charlm_v5_weighted_lines_added": lm_weighted_lines_added,
        "charlm_v5_bi_keys": len(bi),
        "charlm_v5_tri_keys": len(tri),
        "charlm_v5_quad_keys": len(quad),
        "charlm_v5_sha256": sha256_file(CHARLM_V5),
        "top_20_retty_items": clean_counts.most_common(20),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    AUDIT_OUT.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in audit.items() if k != "top_20_retty_items"}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
