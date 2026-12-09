#!/usr/bin/env python3
"""Package Stage 4 L4_v15 + v6 5-Language Dictionary assets tarball for iOS CI build.

Produces:
  outputs/deployment/l4_v15_v180_v6multilang_ipa/l4_v15_v180_v6multilang_stage4_assets.tar.gz
containing the 6 pinned files expected by `.github/workflows/stage4_ios_l4_ipa.yml`:
  - epoch_02.pt
  - vocab.json
  - char_lm_4g_v3_2326.json.gz
  - lexicon_index_v3_22112026.json.gz  (exported from v6 multilang DB: canonical + aliases)
  - culinary_menu.db                   (v6 multilang DB + backwards-compatible views)
  - menu-101.jpg
"""
from __future__ import annotations

import gzip
import hashlib
import json
import shutil
import sqlite3
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs/deployment/l4_v15_v180_v6multilang_ipa"
PREV_TARBALL = OUT_DIR / "l4_v15_v180_v6multilang_stage4_assets.tar.gz"
SOURCE_V6_DB = ROOT / "data/processed/lexicon/culinary_menu_v6_multilang_20261204.db"
STAGE_DIR = OUT_DIR / "stage"
OUT_TARBALL = OUT_DIR / "l4_v15_v180_v6multilang_stage4_assets.tar.gz"

CARRY_OVER_FILES = [
    "epoch_02.pt",
    "vocab.json",
    "char_lm_4g_v3_2326.json.gz",
    "menu-101.jpg",
]

# Map v6 semantic_role to lightweight category tags for optional category-bias decoding
ROLE_TO_CATS = {
    "proper_brand": ["alcohol_sake_shochu"],
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_v6_db(src_db: Path, dst_db: Path) -> None:
    dst_db.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_db, dst_db)
    con = sqlite3.connect(dst_db)
    try:
        # Backwards-compatible read-only views for legacy callers / parity tests
        con.executescript(
            """
            DROP VIEW IF EXISTS menu_dictionary;
            CREATE VIEW menu_dictionary AS
            SELECT
                t.term_id AS id,
                t.canonical_jp AS canonical_jp,
                COALESCE(t.reading_hiragana, '') AS reading_hiragana,
                COALESCE(tr.name, '') AS name_en
            FROM terms t
            LEFT JOIN term_translations tr
              ON tr.term_id = t.term_id AND tr.lang = 'en';

            DROP VIEW IF EXISTS curated_menu_overrides;
            CREATE VIEW curated_menu_overrides AS
            SELECT
                0 AS menu_id,
                '' AS curated_name_en
            WHERE 0;

            DROP VIEW IF EXISTS curated_phrase_components;
            CREATE VIEW curated_phrase_components AS
            SELECT
                '' AS canonical_phrase,
                '' AS phrase_en,
                '' AS provenance_source
            WHERE 0;
            """
        )
        con.commit()
        con.execute("ANALYZE")
        con.commit()
    finally:
        con.close()


def export_lexicon_index_v6(db_path: Path, out_gz: Path) -> int:
    con = sqlite3.connect(db_path)
    try:
        rows = con.execute(
            """
            SELECT term_id, canonical_jp, semantic_role, is_proper_noun
            FROM terms
            ORDER BY term_id
            """
        ).fetchall()
        alias_rows = con.execute(
            """
            SELECT a.alias_jp, a.term_id, t.semantic_role, t.is_proper_noun
            FROM term_aliases a
            JOIN terms t ON t.term_id = a.term_id
            ORDER BY a.term_id, a.alias_jp
            """
        ).fetchall()
        sake_rows = con.execute(
            """
            SELECT brand_jp
            FROM sake_brands
            WHERE brand_jp IS NOT NULL AND TRIM(brand_jp) != ''
            """
        ).fetchall()
    finally:
        con.close()

    seen: set[str] = set()
    entries: list[dict] = []

    def add_entry(surface: str, db_id: int | None, role: str, is_proper: int) -> None:
        s = (surface or "").strip()
        if not s or s in seen:
            return
        seen.add(s)
        item: dict = {"canonical_term": s}
        if db_id is not None:
            item["db_id"] = db_id
        if role:
            item["role"] = role
        if is_proper:
            item["is_proper"] = 1
        cats = ROLE_TO_CATS.get(role)
        if cats:
            item["categories"] = cats
        entries.append(item)

    for term_id, canonical_jp, role, is_proper in rows:
        add_entry(canonical_jp, int(term_id), role or "", int(is_proper or 0))
    for alias_jp, term_id, role, is_proper in alias_rows:
        add_entry(alias_jp, int(term_id), role or "", int(is_proper or 0))
    for (brand_jp,) in sake_rows:
        add_entry(brand_jp, None, "proper_brand", 1)

    payload = {
        "schema_version": 6,
        "index_format": "lexicon_v6_multilang_compact",
        "metadata": {
            "source_db": "culinary_menu_v6_multilang_20261204.db",
            "entry_count": len(entries),
            "languages": ["en", "zh-Hans", "zh-Hant", "ko", "de"],
        },
        "entries": entries,
    }
    raw_bytes = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    out_gz.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_gz, "wb", compresslevel=6) as gz:
        gz.write(raw_bytes)
    return len(entries)


def main() -> None:
    if not PREV_TARBALL.exists():
        raise FileNotFoundError(f"Previous tarball not found: {PREV_TARBALL}")
    if not SOURCE_V6_DB.exists():
        raise FileNotFoundError(f"Source v6 DB not found: {SOURCE_V6_DB}")

    if STAGE_DIR.exists():
        shutil.rmtree(STAGE_DIR)
    STAGE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Extract carry-over model/LM/vocab/sample files from previous verified tarball
    with tarfile.open(PREV_TARBALL, "r:gz") as tf:
        for name in CARRY_OVER_FILES:
            member = tf.getmember(name)
            with tf.extractfile(member) as src, (STAGE_DIR / name).open("wb") as dst:
                shutil.copyfileobj(src, dst)

    # 2. Prepare v6 SQLite DB with backwards-compatible views
    staged_db = STAGE_DIR / "culinary_menu.db"
    prepare_v6_db(SOURCE_V6_DB, staged_db)

    # 3. Export v6 compact lexicon index (canonical + aliases + sake brands)
    staged_lex = STAGE_DIR / "lexicon_index_v3_22112026.json.gz"
    n_entries = export_lexicon_index_v6(staged_db, staged_lex)

    # 4. Build tarball in deterministic order (write to temp path first so PREV_TARBALL can equal OUT_TARBALL)
    ordered_files = [
        "epoch_02.pt",
        "vocab.json",
        "char_lm_4g_v3_2326.json.gz",
        "lexicon_index_v3_22112026.json.gz",
        "culinary_menu.db",
        "menu-101.jpg",
    ]
    tmp_tarball = OUT_TARBALL.with_suffix(".gz.tmp")
    with tarfile.open(tmp_tarball, "w:gz") as tf:
        for name in ordered_files:
            tf.add(STAGE_DIR / name, arcname=name)
    tmp_tarball.replace(OUT_TARBALL)

    print(f"Exported {n_entries:,} lexicon entries to {staged_lex.name}")
    print("\nPinned file SHA-256 digests:")
    for name in ordered_files:
        p = STAGE_DIR / name
        print(f"  {name:35s}  {p.stat().st_size:10,d} B  {sha256_file(p)}")
    print(f"\nTarball: {OUT_TARBALL}")
    print(f"  size:   {OUT_TARBALL.stat().st_size:,} B ({OUT_TARBALL.stat().st_size / (1024*1024):.2f} MB)")
    print(f"  sha256: {sha256_file(OUT_TARBALL)}")


if __name__ == "__main__":
    main()
