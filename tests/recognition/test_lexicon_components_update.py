"""Regression tests for curated DB/index component updates, particle boundaries, and read-only runtime safety."""
from __future__ import annotations

import gzip
import json
import sqlite3
from pathlib import Path

import pytest

from src.recognition.lexicon_lookup.contracts import LookupConfig
from src.recognition.lexicon_lookup.curated_db_updater import (
    apply_curated_updates,
    backup_sqlite_consistent,
    build_versioned_lexicon_index,
)
from src.recognition.lexicon_lookup.index import INDEX_FORMAT, INDEX_SCHEMA_VERSION, LexiconIndex
from src.recognition.lexicon_lookup.particle_guard import probable_particles
from src.recognition.lexicon_lookup.pipeline import LexiconPipeline
from src.recognition.lexicon_lookup.translation_repo import ReadOnlyTranslationRepo


def _make_mini_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE menu_dictionary(
            id INTEGER PRIMARY KEY, canonical_jp TEXT UNIQUE NOT NULL,
            reading_hiragana TEXT NOT NULL, romaji TEXT NOT NULL, name_en TEXT NOT NULL,
            description_en TEXT NOT NULL, category TEXT NOT NULL, allergens TEXT NOT NULL,
            dietary_flags TEXT NOT NULL, source TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE char_bigrams(
            bigram TEXT NOT NULL, menu_id INTEGER NOT NULL REFERENCES menu_dictionary(id),
            PRIMARY KEY(bigram, menu_id)
        ) WITHOUT ROWID
        """
    )
    rows = [
        (10, "胡麻豆腐", "ごまどうふ", "gomadoufu", "sesame tofu", "", "dish", "[]", "[]", "JMdict:1"),
        (20, "親子丼", "おやこどん", "oyakodon", "chicken and egg rice bowl", "", "dish", "[]", "[]", "JMdict:2"),
        (30, "和牛", "わぎゅう", "wagyu", "Wagyu beef", "", "ingredient", "[]", "[]", "JMdict:3"),
        (40, "ロース", "ろーす", "rosu", "loin", "", "cut", "[]", "[]", "JMdict:4"),
        (50, "幕の内", "まくのうち", "makunouchi", "makunouchi bento", "", "dish", "[]", "[]", "JMdict:5"),
        (60, "季節限定", "きせつげんてい", "", "", "", "qualifier", "[]", "[]", "JMdict:6"),  # blank name_en
        (70, "先付", "さきづけ", "", "dated ahead", "", "general", "[]", "[]", "JMdict:7"),  # polysemous non-culinary gloss
    ]
    conn.executemany(
        "INSERT INTO menu_dictionary VALUES (?,?,?,?,?,?,?,?,?,?)",
        rows,
    )
    conn.commit()
    conn.close()


def _make_mini_index(idx_path: Path) -> None:
    payload = {
        "schema_version": INDEX_SCHEMA_VERSION,
        "index_format": INDEX_FORMAT,
        "metadata": {"source": "test_base"},
        "entries": [
            {"entry_id": 0, "canonical_term": "胡麻豆腐", "display_term": "胡麻豆腐", "source_tier": "curated_core", "sources": ["base"], "category": "dish", "standalone_tier": "High", "occurrence_tier": "Mid", "db_id": 10, "aliases": []},
            {"entry_id": 1, "canonical_term": "親子丼", "display_term": "親子丼", "source_tier": "curated_core", "sources": ["base"], "category": "dish", "standalone_tier": "High", "occurrence_tier": "Mid", "db_id": 20, "aliases": []},
            {"entry_id": 2, "canonical_term": "和牛", "display_term": "和牛", "source_tier": "curated_core", "sources": ["base"], "category": "ingredient", "standalone_tier": "High", "occurrence_tier": "Mid", "db_id": 30, "aliases": []},
            {"entry_id": 3, "canonical_term": "ロース", "display_term": "ロース", "source_tier": "curated_core", "sources": ["base"], "category": "cut", "standalone_tier": "High", "occurrence_tier": "Mid", "db_id": 40, "aliases": []},
            {"entry_id": 4, "canonical_term": "幕の内", "display_term": "幕の内", "source_tier": "curated_core", "sources": ["base"], "category": "dish", "standalone_tier": "High", "occurrence_tier": "Mid", "db_id": 50, "aliases": []},
        ],
    }
    idx_path.write_bytes(gzip.compress(json.dumps(payload, ensure_ascii=False).encode("utf-8")))


def test_backup_transactional_idempotent_update_and_readonly_runtime(tmp_path: Path):
    db_p = tmp_path / "culinary_menu.db"
    bak_p = tmp_path / "backup.db"
    base_idx = tmp_path / "index_v2.json.gz"
    new_idx = tmp_path / "index_v3.json.gz"
    _make_mini_db(db_p)
    _make_mini_index(base_idx)

    # 1. Consistent SQLite backup
    bak_rec = backup_sqlite_consistent(db_p, bak_p)
    assert bak_rec["menu_dictionary_row_count"] == 7
    assert bak_rec["menu_dictionary_max_id"] == 70
    assert bak_p.is_file()

    # 2. First transactional update: inserts 季節/前菜, fills blank 季節限定, adds curated override for 先付 (preserving original)
    comps = [
        {"canonical_jp": "季節", "name_en": "seasonal", "reading_hiragana": "きせつ", "semantic_role": "qualifier", "confidence": "high"},
        {"canonical_jp": "前菜", "name_en": "appetizers", "reading_hiragana": "ぜんさい", "semantic_role": "dish", "confidence": "high"},
        {"canonical_jp": "季節限定", "name_en": "seasonal limited", "reading_hiragana": "きせつげんてい", "semantic_role": "qualifier", "confidence": "high"},
        {"canonical_jp": "先付", "name_en": "seasonal course starter (sakizuke)", "reading_hiragana": "さきづけ", "semantic_role": "dish", "confidence": "high", "override_if_different": True},
    ]
    phrases = [
        {
            "canonical_phrase": "季節の先付と前菜",
            "phrase_en": "Seasonal Course Starter and Appetizers",
            "components": [
                {"start": 0, "end": 2, "text": "季節", "semantic_role": "qualifier", "component_en": "seasonal"},
                {"start": 2, "end": 3, "text": "の", "semantic_role": "particle", "component_en": "(attributive connector)"},
                {"start": 3, "end": 5, "text": "先付", "semantic_role": "dish", "component_en": "seasonal course starter (sakizuke)"},
                {"start": 5, "end": 6, "text": "と", "semantic_role": "particle", "component_en": "and"},
                {"start": 6, "end": 8, "text": "前菜", "semantic_role": "dish", "component_en": "appetizers"},
            ],
            "confidence": "high",
        }
    ]
    ledger1 = apply_curated_updates(
        db_p,
        components=comps,
        phrase_plans=phrases,
        provenance_model="gemini-4-argon-medium",
        provenance_source="test_argon_v1",
    )
    assert ledger1["inserted_count"] == 2
    assert ledger1["filled_blank_count"] == 1
    assert ledger1["overridden_count"] == 1
    assert ledger1["phrases_upserted_count"] == 1
    assert ledger1["prior_row_count"] == 7 and ledger1["post_row_count"] == 9
    assert all(x["id"] > 70 for x in ledger1["inserted"])

    # Original general dictionary gloss in menu_dictionary MUST NOT be destroyed!
    conn = sqlite3.connect(str(db_p))
    orig_sakizuke = conn.execute("SELECT id, name_en FROM menu_dictionary WHERE canonical_jp='先付'").fetchone()
    assert orig_sakizuke == (70, "dated ahead")
    conn.close()

    # 3. Idempotence: second run makes 0 changes
    ledger2 = apply_curated_updates(
        db_p,
        components=comps,
        phrase_plans=phrases,
        provenance_model="gemini-4-argon-medium",
        provenance_source="test_argon_v1",
    )
    assert ledger2["inserted_count"] == 0
    assert ledger2["filled_blank_count"] == 0
    assert ledger2["overridden_count"] == 0
    assert ledger2["phrases_upserted_count"] == 0

    # 4. Build versioned index & verify ReadOnlyTranslationRepo stays strictly read-only
    idx_meta = build_versioned_lexicon_index(base_idx, db_p, new_idx, new_terms=comps, source_tag="test_argon_v1")
    assert idx_meta["added_entries"] == 4
    repo = ReadOnlyTranslationRepo(db_p)
    try:
        # Read-only repo returns curated menu override for 先付 and phrase plan for 季節の先付と前菜
        assert repo.get_by_term("先付").name_en == "seasonal course starter (sakizuke)"
        assert repo.get_by_term("季節限定").name_en == "seasonal limited"
        plan = repo.get_phrase_component_plan("季節の先付と前菜")
        assert plan is not None and plan["phrase_en"] == "Seasonal Course Starter and Appetizers"
        # Attempting to write via ReadOnlyTranslationRepo MUST fail (PRAGMA query_only=ON / mode=ro)
        with pytest.raises(sqlite3.OperationalError):
            repo._get_conn().execute("DELETE FROM menu_dictionary WHERE id = 10")

        # 5. End-to-end LexiconPipeline segmentation tests!
        idx = LexiconIndex.load_gz(new_idx)
        pipe = LexiconPipeline(idx, repo)
        cfg = LookupConfig()

        # Required example: 季節の先付と前菜 -> 季節 / の / 先付 / と / 前菜
        res = pipe.lookup_text("季節の先付と前菜", config=cfg)
        seg_texts = [s.text for s in res.segments]
        seg_kinds = [s.kind for s in res.segments]
        assert seg_texts == ["季節", "の", "先付", "と", "前菜"]
        assert seg_kinds == ["exact", "unknown", "exact", "unknown", "exact"]
        # Particles detected between exact terms; no 1-char fuzzy expansion on の/と
        parts = probable_particles("季節の先付と前菜", idx, cfg)
        assert [(p["text"], p["start"]) for p in parts] == [("の", 2), ("と", 5)]

        # Compound preservation: 胡麻豆腐, 親子丼, 幕の内 (の inside lexical word NOT split!)
        assert [s.text for s in pipe.lookup_text("胡麻豆腐", config=cfg).segments] == ["胡麻豆腐"]
        assert [s.text for s in pipe.lookup_text("親子丼", config=cfg).segments] == ["親子丼"]
        assert [s.text for s in pipe.lookup_text("幕の内", config=cfg).segments] == ["幕の内"]
        assert probable_particles("幕の内", idx, cfg) == ()

        # 和牛ロース: both components available as exact terms
        wagyu_res = pipe.lookup_text("和牛ロース 1800円", config=cfg)
        assert [s.text for s in wagyu_res.segments if s.kind == "exact"] == ["和牛", "ロース"]
        assert any(s.kind == "protected" and "1800円" in s.text for s in wagyu_res.segments)

        # Exact matches at end of line MUST NOT be starved even under tiny fuzzy trie budget!
        tight_cfg = LookupConfig(max_trie_node_visits=5)
        tight_res = pipe.lookup_text("季節の先付と前菜", config=tight_cfg)
        assert [s.text for s in tight_res.segments] == ["季節", "の", "先付", "と", "前菜"]
    finally:
        repo.close_thread_connection()
