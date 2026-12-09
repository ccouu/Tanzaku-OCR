#!/usr/bin/env python3
"""Merge DeepSeek 50k refinement + Gemini 3.8 Flash Batch API (assist + harvested
components) + curated overrides + Sakenowa Open Data sake tasting cards into a
candidate multi-language SQLite DB:
  data/processed/lexicon/culinary_menu_v6_multilang_20261204.db

Candidate-only: never modifies lexicon_v5 or culinary_menu_v5_20261203.db.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.recognition.lexicon_lookup.normalization import canonicalize_text

DEEPSEEK_REFINED = ROOT / "outputs/recognition/evaluation/ad_hoc/dict_refine_deepseek_full_20261204/refined_dictionary.jsonl"
GEMINI_ASSIST = ROOT / "outputs/recognition/evaluation/ad_hoc/dict_refine_gemini38_batch_20261204/assist_queue_parsed.jsonl"
GEMINI_COMPS = ROOT / "outputs/recognition/evaluation/ad_hoc/dict_refine_gemini38_batch_20261204/harvested_components_parsed.jsonl"
OVERRIDES_PATH = ROOT / "data/processed/lexicon/menu_component_overrides_v1.json"
SAKENOWA_DIR = ROOT / "outputs/recognition/evaluation/ad_hoc/sake_brand_probe_20261204"
HELDOUT_V3_PATH = ROOT / "data/processed/recognition/clean_heldout_v3_20261203/clean_heldout_v3.jsonl"

OUT_DB = ROOT / "data/processed/lexicon/culinary_menu_v6_multilang_20261204.db"
OUT_AUDIT = ROOT / "data/processed/lexicon/merge_audit_v6_20261204.json"

SAKENOWA_COLLISION_BLOCKLIST = {
    "一、", "純米", "一品", "ゆず", "Ice", "Yu", "ぼん", "竹鶴", "宝山", "鳥飼",
    "生酒", "原酒", "古酒", "梅酒", "焼酎", "日本酒", "地酒", "清酒", "辛口", "甘口",
    "大吟醸", "吟醸", "本醸造", "特別純米", "純米吟醸", "純米大吟醸", "にごり",
    "さくら", "もみじ", "あおい", "ひかり", "ほまれ", "みどり", "ことぶき", "たから",
    "いち", "まる", "はな", "ゆき", "つき", "かぜ", "やま", "うみ", "そら",
}

ALLOWED_ROLES = {
    "dish", "ingredient", "preparation", "sauce_flavor", "qualifier",
    "course_modifier", "proper_origin", "proper_brand", "proper_shop",
    "meta_notice", "meta_phrase",
}
PROPER_ROLES = {"proper_origin", "proper_brand", "proper_shop"}
DECOR_STRIP = " \t\r\n\u3000・･★☆◆◇■□●○※♪♫◎△▲▽▼"


def hiragana_to_katakana(s: str) -> str:
    return "".join(chr(ord(c) + 0x60) if "\u3041" <= c <= "\u3096" else c for c in s)


def clean_term(s: str) -> str:
    return canonicalize_text(str(s or "")).strip(DECOR_STRIP)


def build_db() -> dict[str, Any]:
    # 1. Load DeepSeek base (keep_in_dictionary == True, valid translations)
    merged: dict[str, dict[str, Any]] = {}
    ds_loaded = ds_skipped = 0
    for line in DEEPSEEK_REFINED.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if not r.get("keep_in_dictionary", True):
            ds_skipped += 1
            continue
        inp = clean_term(r.get("input_text") or r.get("canonical_jp") or "")
        if not inp or not str(r.get("en") or "").strip():
            ds_skipped += 1
            continue
        r["_refiner"] = "deepseek-chat"
        r["_key"] = inp
        merged[inp] = r
        ds_loaded += 1

    # 2. Overlay Gemini 3.8 Flash assist overrides (higher priority than DeepSeek!)
    gm_overrode = gm_dropped = gm_added = 0
    for line in GEMINI_ASSIST.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        inp = clean_term(r.get("input_text") or r.get("canonical_jp") or "")
        if not inp:
            continue
        if not r.get("keep_in_dictionary", True):
            if inp in merged:
                del merged[inp]
                gm_dropped += 1
            continue
        if not str(r.get("en") or "").strip():
            continue
        r["_refiner"] = "gemini-3.8-flash:assist"
        r["_key"] = inp
        if inp in merged:
            gm_overrode += 1
        else:
            gm_added += 1
        merged[inp] = r

    # 3. Add Gemini 3.8 Flash harvested reusable components (only if not already present)
    comp_added = comp_skipped_keep_false = 0
    for line in GEMINI_COMPS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if not r.get("keep_in_dictionary", True):
            comp_skipped_keep_false += 1
            continue
        inp = clean_term(r.get("input_text") or r.get("canonical_jp") or "")
        if not inp or not str(r.get("en") or "").strip():
            continue
        if inp not in merged:
            r["_refiner"] = "gemini-3.8-flash:harvested_component"
            r["_key"] = inp
            merged[inp] = r
            comp_added += 1

    # 4. Load curated ambiguous_senses & menu overrides
    ov_data = json.loads(OVERRIDES_PATH.read_text(encoding="utf-8")) if OVERRIDES_PATH.is_file() else {}
    ambiguous_senses = ov_data.get("ambiguous_senses", {})

    # 5. Create candidate SQLite DB cleanly
    if OUT_DB.exists():
        OUT_DB.unlink()
    OUT_DB.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(OUT_DB))
    con.executescript(
        """
        PRAGMA journal_mode = OFF;
        PRAGMA synchronous = OFF;

        CREATE TABLE metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE terms (
            term_id INTEGER PRIMARY KEY AUTOINCREMENT,
            canonical_jp TEXT NOT NULL UNIQUE,
            reading_hiragana TEXT NOT NULL DEFAULT '',
            semantic_role TEXT NOT NULL,
            is_proper_noun INTEGER NOT NULL DEFAULT 0,
            is_exact_dish INTEGER NOT NULL DEFAULT 0,
            is_notable_specialty INTEGER NOT NULL DEFAULT 0,
            region TEXT NOT NULL DEFAULT '',
            season TEXT NOT NULL DEFAULT '',
            ingredient_cues_json TEXT NOT NULL DEFAULT '[]',
            components_json TEXT NOT NULL DEFAULT '[]',
            source_tier TEXT NOT NULL DEFAULT '',
            refiner_model TEXT NOT NULL DEFAULT ''
        );

        CREATE TABLE term_translations (
            term_id INTEGER NOT NULL,
            lang TEXT NOT NULL,
            name TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (term_id, lang),
            FOREIGN KEY (term_id) REFERENCES terms(term_id)
        );

        CREATE TABLE term_aliases (
            alias_jp TEXT NOT NULL,
            term_id INTEGER NOT NULL,
            alias_source TEXT NOT NULL DEFAULT 'llm',
            PRIMARY KEY (alias_jp, term_id),
            FOREIGN KEY (term_id) REFERENCES terms(term_id)
        );

        CREATE TABLE ambiguous_senses (
            term_jp TEXT PRIMARY KEY,
            default_en TEXT NOT NULL,
            senses_json TEXT NOT NULL
        );

        CREATE TABLE sake_brands (
            brand_id INTEGER PRIMARY KEY,
            brand_jp TEXT NOT NULL,
            brewery_jp TEXT NOT NULL DEFAULT '',
            area_jp TEXT NOT NULL DEFAULT '',
            overall_rank INTEGER,
            f1_floral REAL,
            f2_mellow REAL,
            f3_heavy REAL,
            f4_mild REAL,
            f5_dry REAL,
            f6_light REAL,
            flavor_tags_jp_json TEXT NOT NULL DEFAULT '[]'
        );

        CREATE INDEX idx_terms_role ON terms(semantic_role);
        CREATE INDEX idx_terms_proper ON terms(is_proper_noun);
        CREATE INDEX idx_terms_dish ON terms(is_exact_dish);
        CREATE INDEX idx_aliases_jp ON term_aliases(alias_jp);
        CREATE INDEX idx_trans_lang ON term_translations(lang);
        CREATE INDEX idx_sake_brand_jp ON sake_brands(brand_jp);
        """
    )

    # Insert terms, translations, and aliases
    role_counts: Counter[str] = Counter()
    alias_count = 0
    seen_canon_jp: dict[str, int] = {}

    for inp, r in merged.items():
        canon_jp = clean_term(r.get("canonical_jp") or inp) or inp
        reading = str(r.get("reading_hiragana") or "").strip()
        role = str(r.get("semantic_role") or "dish")
        if role not in ALLOWED_ROLES:
            role = "dish" if r.get("is_exact_dish") else "ingredient"
        is_pn = 1 if (r.get("is_proper_noun") or role in PROPER_ROLES) else 0
        is_dish = 1 if r.get("is_exact_dish") else 0
        is_spec = 1 if r.get("is_notable_specialty") else 0
        region = str(r.get("region") or "").strip()
        season = str(r.get("season") or "").strip()
        cues = r.get("ingredient_cues") if isinstance(r.get("ingredient_cues"), list) else []
        comps = r.get("components") if isinstance(r.get("components"), list) else []
        source_tier = str(r.get("source_tier") or "")
        refiner = str(r.get("_refiner") or "")

        if canon_jp in seen_canon_jp:
            tid = seen_canon_jp[canon_jp]
            if inp != canon_jp:
                con.execute(
                    "INSERT OR IGNORE INTO term_aliases (alias_jp, term_id, alias_source) VALUES (?, ?, ?)",
                    (inp, tid, "merged_input"),
                )
                alias_count += 1
            continue

        cur = con.execute(
            """
            INSERT INTO terms (
                canonical_jp, reading_hiragana, semantic_role, is_proper_noun,
                is_exact_dish, is_notable_specialty, region, season,
                ingredient_cues_json, components_json, source_tier, refiner_model
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                canon_jp, reading, role, is_pn, is_dish, is_spec, region, season,
                json.dumps(cues, ensure_ascii=False),
                json.dumps(comps, ensure_ascii=False),
                source_tier, refiner,
            ),
        )
        tid = int(cur.lastrowid)
        seen_canon_jp[canon_jp] = tid
        role_counts[role] += 1

        desc_en = str(r.get("description_en") or "").strip()
        for lang_key, db_lang in [
            ("en", "en"), ("zh_hans", "zh-Hans"), ("zh_hant", "zh-Hant"), ("ko", "ko"), ("de", "de")
        ]:
            val = str(r.get(lang_key) or "").strip()
            if val:
                con.execute(
                    "INSERT OR REPLACE INTO term_translations (term_id, lang, name, description) VALUES (?, ?, ?, ?)",
                    (tid, db_lang, val, desc_en if db_lang == "en" else ""),
                )

        # Collect aliases: original input + LLM aliases + kana reading for rare kanji ingredients
        alias_pairs: list[tuple[str, str]] = []
        if inp and inp != canon_jp:
            alias_pairs.append((inp, "input_variant"))
        for al in (r.get("aliases") or []):
            ca = clean_term(str(al))
            if ca and ca != canon_jp and 2 <= len(ca) <= 20:
                alias_pairs.append((ca, "llm_alias"))
        # Backfill hiragana/katakana aliases for pure-kanji ingredients/fish (e.g. 氷下魚 -> こまい / コマイ)
        if reading and role == "ingredient" and len(reading) >= 3 and re.fullmatch(r"[一-龥]+", canon_jp):
            if reading != canon_jp:
                alias_pairs.append((reading, "reading_hira"))
            kata = hiragana_to_katakana(reading)
            if kata != canon_jp and kata != reading:
                alias_pairs.append((kata, "reading_kata"))

        for al_jp, al_src in alias_pairs:
            con.execute(
                "INSERT OR IGNORE INTO term_aliases (alias_jp, term_id, alias_source) VALUES (?, ?, ?)",
                (al_jp, tid, al_src),
            )
            alias_count += 1

    # Insert ambiguous_senses
    for term_jp, spec in ambiguous_senses.items():
        con.execute(
            "INSERT OR REPLACE INTO ambiguous_senses (term_jp, default_en, senses_json) VALUES (?, ?, ?)",
            (term_jp, str(spec.get("default", "")), json.dumps(spec.get("senses", []), ensure_ascii=False)),
        )

    # Insert Sakenowa Open Data sake brands (filtering 1-char & collision blocklist)
    sake_inserted = 0
    if (SAKENOWA_DIR / "brands.json").is_file():
        brands_raw = json.loads((SAKENOWA_DIR / "brands.json").read_text(encoding="utf-8")).get("brands", [])
        breweries_map = {
            b["id"]: b for b in json.loads((SAKENOWA_DIR / "breweries.json").read_text(encoding="utf-8")).get("breweries", [])
        }
        areas_map = {
            a["id"]: a["name"] for a in json.loads((SAKENOWA_DIR / "areas.json").read_text(encoding="utf-8")).get("areas", [])
        }
        charts_map = {
            c["brandId"]: c for c in json.loads((SAKENOWA_DIR / "flavor-charts.json").read_text(encoding="utf-8")).get("flavorCharts", [])
        }
        tags_vocab = {
            t["id"]: t["tag"] for t in json.loads((SAKENOWA_DIR / "flavor-tags.json").read_text(encoding="utf-8")).get("tags", [])
        }
        btags_map = {
            bt["brandId"]: [tags_vocab[tid] for tid in (bt.get("tagIds") or []) if tid in tags_vocab]
            for bt in json.loads((SAKENOWA_DIR / "brand-flavor-tags.json").read_text(encoding="utf-8")).get("flavorTags", [])
        }
        ranks_map = {
            rk["brandId"]: rk["rank"]
            for rk in json.loads((SAKENOWA_DIR / "rankings.json").read_text(encoding="utf-8")).get("overall", [])
        }

        for b in brands_raw:
            bname = clean_term(b.get("name") or "")
            if len(bname) < 2 or bname in SAKENOWA_COLLISION_BLOCKLIST:
                continue
            bid = int(b["id"])
            brew = breweries_map.get(b.get("breweryId"), {})
            area_name = areas_map.get(brew.get("areaId"), "")
            ch = charts_map.get(bid, {})
            tags = btags_map.get(bid, [])
            con.execute(
                """
                INSERT OR REPLACE INTO sake_brands (
                    brand_id, brand_jp, brewery_jp, area_jp, overall_rank,
                    f1_floral, f2_mellow, f3_heavy, f4_mild, f5_dry, f6_light, flavor_tags_jp_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    bid, bname, str(brew.get("name") or ""), str(area_name), ranks_map.get(bid),
                    ch.get("f1"), ch.get("f2"), ch.get("f3"), ch.get("f4"), ch.get("f5"), ch.get("f6"),
                    json.dumps(tags, ensure_ascii=False),
                ),
            )
            sake_inserted += 1

    # Write metadata including mandatory Sakenowa attribution
    meta_rows = [
        ("schema_version", "v6_multilang_1"),
        ("built_at_utc", datetime.now(timezone.utc).isoformat()),
        ("languages", "en,zh-Hans,zh-Hant,ko,de"),
        ("sakenowa_attribution", "さけのわデータ (https://sakenowa.com) のデータを加工して利用しています"),
        ("sakenowa_url", "https://sakenowa.com"),
    ]
    con.executemany("INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)", meta_rows)
    con.commit()

    # Exact counts from DB
    db_terms = con.execute("SELECT COUNT(*) FROM terms").fetchone()[0]
    db_trans = con.execute("SELECT COUNT(*) FROM term_translations").fetchone()[0]
    db_aliases = con.execute("SELECT COUNT(*) FROM term_aliases").fetchone()[0]
    db_sake = con.execute("SELECT COUNT(*) FROM sake_brands").fetchone()[0]
    db_sake_charts = con.execute("SELECT COUNT(*) FROM sake_brands WHERE f1_floral IS NOT NULL").fetchone()[0]

    # Benchmark coverage on Clean Held-Out v3 (13,033 real crops)
    all_lookup_terms: set[str] = set()
    for (t,) in con.execute("SELECT canonical_jp FROM terms"):
        all_lookup_terms.add(t)
    for (a,) in con.execute("SELECT alias_jp FROM term_aliases"):
        all_lookup_terms.add(a)
    for (sb,) in con.execute("SELECT brand_jp FROM sake_brands"):
        all_lookup_terms.add(sb)
    con.close()

    # Build fast trie for Clean Held-Out v3 coverage check
    trie: dict[str, Any] = {}
    for t in all_lookup_terms:
        if len(t) < 2:
            continue
        node = trie
        for ch in t:
            node = node.setdefault(ch, {})
        node["$"] = t

    crops = [json.loads(l)["text"].strip() for l in HELDOUT_V3_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    jp_re = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff]")
    exact_hits = 0
    substr_hits = 0
    jp_crops_total = 0
    jp_crops_covered_any = 0
    jp_chars_total = 0
    jp_chars_covered = 0

    for raw in crops:
        c = clean_term(raw)
        if c in all_lookup_terms:
            exact_hits += 1
        # Greedy/interval union coverage for JP characters
        n = len(c)
        covered = [False] * n
        matched_any = c in all_lookup_terms
        if matched_any:
            covered = [True] * n
        else:
            for i in range(n):
                node = trie
                for j in range(i, n):
                    ch = c[j]
                    if ch not in node:
                        break
                    node = node[ch]
                    if "$" in node:
                        matched_any = True
                        for k in range(i, j + 1):
                            covered[k] = True
        if matched_any:
            substr_hits += 1
        jp_idxs = [i for i, ch in enumerate(c) if jp_re.match(ch)]
        if jp_idxs:
            jp_crops_total += 1
            jp_chars_total += len(jp_idxs)
            cov_jp = sum(1 for i in jp_idxs if covered[i])
            jp_chars_covered += cov_jp
            if cov_jp > 0:
                jp_crops_covered_any += 1

    audit = {
        "db_path": str(OUT_DB.relative_to(ROOT)),
        "db_size_mb": round(OUT_DB.stat().st_size / (1024 * 1024), 2),
        "merge_sources": {
            "deepseek_loaded": ds_loaded,
            "deepseek_skipped": ds_skipped,
            "gemini_assist_overrode": gm_overrode,
            "gemini_assist_dropped_non_dish": gm_dropped,
            "gemini_assist_added": gm_added,
            "gemini_harvested_components_added": comp_added,
            "gemini_components_skipped_keep_false": comp_skipped_keep_false,
        },
        "db_counts": {
            "unique_terms": db_terms,
            "translations_5lang": db_trans,
            "aliases": db_aliases,
            "sake_brands_filtered": db_sake,
            "sake_brands_with_6axis_charts": db_sake_charts,
            "total_lookup_surfaces": len(all_lookup_terms),
            "role_counts": dict(role_counts),
        },
        "clean_heldout_v3_benchmark": {
            "total_crops": len(crops),
            "exact_match_crops": exact_hits,
            "exact_match_pct": round(100.0 * exact_hits / len(crops), 2),
            "substring_match_crops": substr_hits,
            "substring_match_pct": round(100.0 * substr_hits / len(crops), 2),
            "jp_crops_total": jp_crops_total,
            "jp_crops_with_match": jp_crops_covered_any,
            "jp_crops_match_pct": round(100.0 * jp_crops_covered_any / max(1, jp_crops_total), 2),
            "jp_char_coverage_pct": round(100.0 * jp_chars_covered / max(1, jp_chars_total), 2),
        },
    }
    OUT_AUDIT.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    return audit


if __name__ == "__main__":
    print(json.dumps(build_db(), ensure_ascii=False, indent=2))
