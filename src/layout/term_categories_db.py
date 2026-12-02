"""SQLite storage helper for reusable VLM/lexicon `term_categories` table.

Strictly TRAIN-only terms populate `term_categories` inside `culinary_menu_v4_*.db`
so both the desktop inspector and offline iPhone runtime get <1ms category lookup.
"""
from __future__ import annotations

from pathlib import Path
import sqlite3
from typing import Iterable


def ensure_term_categories_schema(db_path: Path) -> None:
    con = sqlite3.connect(str(db_path))
    try:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS term_categories (
                canonical_jp TEXT NOT NULL,
                category TEXT NOT NULL,
                confidence REAL NOT NULL DEFAULT 1.0,
                source TEXT NOT NULL DEFAULT 'vlm_train',
                PRIMARY KEY (canonical_jp, category)
            )
            """
        )
        con.execute(
            "CREATE INDEX IF NOT EXISTS idx_term_categories_jp ON term_categories(canonical_jp)"
        )
        con.execute(
            "CREATE INDEX IF NOT EXISTS idx_term_categories_cat ON term_categories(category)"
        )
        con.commit()
    finally:
        con.close()


def upsert_term_categories(
    db_path: Path,
    rows: Iterable[tuple[str, str, float, str]],
) -> int:
    """Upsert (canonical_jp, category, confidence, source) tuples into SQLite."""
    ensure_term_categories_schema(db_path)
    con = sqlite3.connect(str(db_path))
    try:
        cur = con.executemany(
            """
            INSERT INTO term_categories (canonical_jp, category, confidence, source)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(canonical_jp, category) DO UPDATE SET
                confidence = excluded.confidence,
                source = excluded.source
            """,
            list(rows),
        )
        con.commit()
        return cur.rowcount
    finally:
        con.close()


def load_term_categories_map(db_path: Path, min_confidence: float = 0.5) -> dict[str, list[str]]:
    """Read-only lookup map: canonical_jp -> ordered list of categories."""
    if not Path(db_path).is_file():
        return {}
    con = sqlite3.connect(f"file:{Path(db_path).resolve()}?mode=ro", uri=True)
    try:
        exists = con.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='term_categories'"
        ).fetchone()
        if not exists:
            return {}
        out: dict[str, list[str]] = {}
        for jp, cat in con.execute(
            """
            SELECT canonical_jp, category
            FROM term_categories
            WHERE confidence >= ?
            ORDER BY canonical_jp, confidence DESC, category
            """,
            (float(min_confidence),),
        ):
            out.setdefault(str(jp), []).append(str(cat))
        return out
    finally:
        con.close()
