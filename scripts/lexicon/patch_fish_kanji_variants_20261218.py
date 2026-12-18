#!/usr/bin/env python3
"""Patch missing traditional kanji fish aliases (鯵->鰺), kana readings, 岡持ち鮮魚, and Hirame translation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sqlite3

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "data/processed/lexicon/culinary_menu_v6_fish_offal.db"
ASSETS_CFG = ROOT / "configs/deployment/ios_release_assets.json"


def main() -> None:
    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()

    # 1. Auto-mirror all 鯵 -> 鰺 aliases (covers 鰺, 縞鰺, 真鰺, 鰺フライ, etc.)
    aji_rows = cur.execute("SELECT DISTINCT alias_jp, term_id FROM term_aliases WHERE alias_jp LIKE ?", ("%鯵%",)).fetchall()
    aji_terms = cur.execute("SELECT DISTINCT canonical_jp, term_id FROM terms WHERE canonical_jp LIKE ?", ("%鯵%",)).fetchall()
    added_aji = 0
    for txt, tid in list(aji_rows) + list(aji_terms):
        trad = txt.replace("鯵", "鰺")
        if trad != txt:
            cur.execute(
                "INSERT OR IGNORE INTO term_aliases (alias_jp, term_id, alias_source) VALUES (?, ?, ?)",
                (trad, tid, "kanji_variant_aji_20261218"),
            )
            added_aji += cur.rowcount

    def find_tid(jp: str) -> int | None:
        r = cur.execute("SELECT term_id FROM terms WHERE canonical_jp = ?", (jp,)).fetchone()
        if r:
            return int(r[0])
        r = cur.execute("SELECT term_id FROM term_aliases WHERE alias_jp = ?", (jp,)).fetchone()
        return int(r[0]) if r else None

    # 2. Add へだい / ヘダイ -> 平鯛 and 平宗田 -> 平宗田鰹
    hedai_tid = find_tid("平鯛")
    for al in ("へだい", "ヘダイ"):
        if hedai_tid is not None:
            cur.execute(
                "INSERT OR IGNORE INTO term_aliases (alias_jp, term_id, alias_source) VALUES (?, ?, ?)",
                (al, hedai_tid, "curated_fish_20261218"),
            )

    hirasouda_tid = find_tid("平宗田鰹")
    if hirasouda_tid is not None:
        cur.execute(
            "INSERT OR IGNORE INTO term_aliases (alias_jp, term_id, alias_source) VALUES (?, ?, ?)",
            ("平宗田", hirasouda_tid, "curated_fish_20261218"),
        )

    # 3. Add 岡持ち鮮魚 across all 5 languages
    if find_tid("岡持ち鮮魚") is None:
        cur.execute(
            """
            INSERT INTO terms (
                canonical_jp, reading_hiragana, semantic_role,
                is_proper_noun, is_exact_dish, is_notable_specialty,
                region, season, ingredient_cues_json, components_json,
                source_tier, refiner_model
            )
            VALUES (?, ?, ?, 0, 1, 1, '', '', ?, '[]', 'curated_v1236', 'manual')
            """,
            ("岡持ち鮮魚", "おかもちせんぎょ", "heading", json.dumps(["seafood"])),
        )
        ok_tid = cur.lastrowid
        cur.execute(
            "INSERT OR IGNORE INTO term_aliases (alias_jp, term_id, alias_source) VALUES (?, ?, ?)",
            ("岡持ち鮮魚", ok_tid, "curated_fish_20261218"),
        )
        for lang, name in [
            ("en", "Fresh Catch Showcase"),
            ("zh-Hant", "木箱現選鮮魚"),
            ("zh-Hans", "木箱现选鲜鱼"),
            ("ko", "오늘의 신선 생선 진열"),
            ("de", "Frischfisch-Auswahl des Tages"),
        ]:
            cur.execute(
                "INSERT OR REPLACE INTO term_translations (term_id, lang, name, description) VALUES (?, ?, ?, ?)",
                (ok_tid, lang, name, ""),
            )

    # 4. Fix 平目 / ヒラメ wrong 'Sea bream / flounder' translation
    hirame_tids = sorted(
        {
            int(r[0])
            for r in cur.execute(
                "SELECT term_id FROM term_translations WHERE lang = ? AND name LIKE ?",
                ("en", "%Sea bream / flounder%"),
            ).fetchall()
        }
    )
    for tid in hirame_tids:
        for lang, name in [
            ("en", "Olive flounder"),
            ("zh-Hant", "比目魚"),
            ("zh-Hans", "比目鱼"),
            ("ko", "광어 (넙치)"),
            ("de", "Flunder (Hirame)"),
        ]:
            cur.execute(
                "UPDATE term_translations SET name = ? WHERE term_id = ? AND lang = ?",
                (name, tid, lang),
            )

    con.commit()

    # Verify
    for t in ("鰺", "縞鰺", "へだい", "ヘダイ", "平宗田", "岡持ち鮮魚", "平目", "ヒラメ"):
        rows = cur.execute(
            """
            SELECT tm.canonical_jp, tr.lang, tr.name
            FROM term_aliases a JOIN terms tm ON tm.term_id = a.term_id
            LEFT JOIN term_translations tr ON tr.term_id = tm.term_id AND tr.lang IN ('en', 'zh-Hant')
            WHERE a.alias_jp = ?
            """,
            (t,),
        ).fetchall()
        langs = {r[1]: r[2] for r in rows}
        print(f"VERIFY {t} -> {rows[0][0] if rows else 'MISS'} | en={langs.get('en')} | zh-Hant={langs.get('zh-Hant')}")
    con.close()

    # 5. Update SHA-256 in configs/deployment/ios_release_assets.json
    sha = hashlib.sha256(DB_PATH.read_bytes()).hexdigest()
    cfg = json.loads(ASSETS_CFG.read_text(encoding="utf-8"))
    updated = 0
    for sec in cfg.values():
        if isinstance(sec, dict):
            for k in list(sec.keys()):
                if k.endswith("culinary_menu_v6_fish_offal.db"):
                    sec[k] = [sha] if isinstance(sec[k], list) else sha
                    updated += 1
    ASSETS_CFG.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"PATCH_OK | added_aji_variants={added_aji} | fixed_hirame_tids={len(hirame_tids)} | sha256={sha} | updated_asset_keys={updated}")


if __name__ == "__main__":
    main()
