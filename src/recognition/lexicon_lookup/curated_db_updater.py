"""Offline transactional, idempotent updater for `culinary_menu.db` and versioned `LexiconIndex`.

Design guarantees:
  - Strictly offline: `ReadOnlyTranslationRepo` remains read-only (`mode=ro`, `PRAGMA query_only=ON`).
  - Consistent SQLite online backup (`Connection.backup`) + SHA-256 receipt BEFORE any write.
  - Stable existing IDs: NEVER deletes, rebuilds, or renumbers existing `menu_dictionary` rows.
  - Parameterized SQL inside a single atomic transaction (`BEGIN IMMEDIATE` ... `COMMIT` / `ROLLBACK`).
  - Idempotent: re-running with the same inputs produces 0 mutations.
  - Additive schema-compatible provenance tables:
      * `curated_menu_overrides`: preserves original `menu_dictionary.name_en` verbatim while storing
        curated culinary-sense English overrides with AI/human provenance & confidence.
      * `curated_phrase_components`: stores reviewed whole-phrase English and lossless component plans
        separately from reusable component glosses.
  - Versioned `LexiconIndex` builder: preserves all existing approved index entries and adds only
    bounded reviewed terms linked to their stable `db_id` (never importing the full 47k DB).
"""
from __future__ import annotations

import gzip
import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def backup_sqlite_consistent(src_db: Path, dst_backup: Path) -> dict[str, Any]:
    """Create a consistent SQLite backup using the SQLite online backup API and return SHA-256 receipt."""
    src_db = Path(src_db).resolve()
    dst_backup = Path(dst_backup).resolve()
    if not src_db.is_file():
        raise FileNotFoundError(f"Source SQLite DB not found: {src_db}")
    dst_backup.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst_backup.with_suffix(dst_backup.suffix + ".tmp")
    if tmp_dst.exists():
        tmp_dst.unlink()

    src_conn = sqlite3.connect(f"file:{src_db.as_posix()}?mode=ro", uri=True)
    try:
        dst_conn = sqlite3.connect(str(tmp_dst))
        try:
            src_conn.backup(dst_conn)
            dst_conn.commit()
            row_count = int(dst_conn.execute("SELECT COUNT(*) FROM menu_dictionary").fetchone()[0])
            max_id = int(dst_conn.execute("SELECT COALESCE(MAX(id), 0) FROM menu_dictionary").fetchone()[0])
        finally:
            dst_conn.close()
    finally:
        src_conn.close()

    tmp_dst.replace(dst_backup)
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_db": str(src_db),
        "source_sha256": sha256_file(src_db),
        "backup_db": str(dst_backup),
        "backup_sha256": sha256_file(dst_backup),
        "menu_dictionary_row_count": row_count,
        "menu_dictionary_max_id": max_id,
    }


def _ensure_additive_tables(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS curated_menu_overrides(
            menu_id INTEGER PRIMARY KEY REFERENCES menu_dictionary(id),
            canonical_jp TEXT UNIQUE NOT NULL,
            curated_name_en TEXT NOT NULL,
            original_name_en TEXT NOT NULL,
            semantic_role TEXT NOT NULL,
            provenance_model TEXT NOT NULL,
            provenance_source TEXT NOT NULL,
            review_confidence TEXT NOT NULL,
            generated_status TEXT NOT NULL,
            updated_at_utc TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS curated_phrase_components(
            canonical_phrase TEXT PRIMARY KEY,
            phrase_en TEXT NOT NULL,
            components_json TEXT NOT NULL,
            provenance_model TEXT NOT NULL,
            provenance_source TEXT NOT NULL,
            review_confidence TEXT NOT NULL,
            generated_status TEXT NOT NULL,
            updated_at_utc TEXT NOT NULL
        )
        """
    )


def _char_bigrams(term: str) -> list[str]:
    if len(term) < 2:
        return []
    return sorted({term[i : i + 2] for i in range(len(term) - 1)})


def apply_curated_updates(
    db_path: Path,
    *,
    components: list[dict[str, Any]],
    phrase_plans: list[dict[str, Any]],
    provenance_model: str,
    provenance_source: str,
    generated_status: str = "ai_reviewed_not_independent_human_verified",
) -> dict[str, Any]:
    """Transactionally & idempotently apply curated culinary components, overrides, and phrase plans.

    - Missing terms: INSERT into `menu_dictionary` with new stable IDs (> prior max_id) + `char_bigrams`.
    - Existing terms with blank `name_en`: UPDATE `name_en` (and blank `reading_hiragana`), logging old values.
    - Existing terms with non-empty `name_en` where `override_if_different=True` and curated English differs:
      preserve `menu_dictionary.name_en` verbatim and UPSERT into `curated_menu_overrides`.
    - Phrase plans: UPSERT into `curated_phrase_components`.
    """
    db_path = Path(db_path).resolve()
    now_utc = datetime.now(timezone.utc).isoformat()
    pre_sha = sha256_file(db_path)

    inserted: list[dict[str, Any]] = []
    filled_blank: list[dict[str, Any]] = []
    overridden: list[dict[str, Any]] = []
    unchanged_existing: list[dict[str, Any]] = []
    phrases_upserted: list[dict[str, Any]] = []
    phrases_unchanged = 0

    conn = sqlite3.connect(str(db_path))
    conn.isolation_level = None  # explicit transaction control
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("BEGIN IMMEDIATE")
        _ensure_additive_tables(conn)

        prior_count = int(conn.execute("SELECT COUNT(*) FROM menu_dictionary").fetchone()[0])
        prior_max_id = int(conn.execute("SELECT COALESCE(MAX(id), 0) FROM menu_dictionary").fetchone()[0])

        for comp in components:
            term = str(comp["canonical_jp"]).strip()
            name_en = str(comp["name_en"]).strip()
            reading = str(comp.get("reading_hiragana", "") or "").strip()
            role = str(comp.get("semantic_role", "dish") or "dish").strip()
            category = str(comp.get("category") or f"culinary_{role}").strip()
            conf = str(comp.get("confidence", "high") or "high").strip()
            override_flag = bool(comp.get("override_if_different", False))
            if not term or not name_en:
                continue

            row = conn.execute(
                "SELECT id, reading_hiragana, name_en, source FROM menu_dictionary WHERE canonical_jp = ?",
                (term,),
            ).fetchone()

            if row is None:
                cur = conn.execute(
                    """
                    INSERT INTO menu_dictionary(
                        canonical_jp, reading_hiragana, romaji, name_en, description_en,
                        category, allergens, dietary_flags, source
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        term,
                        reading,
                        "",
                        name_en,
                        f"{generated_status}; model={provenance_model}; role={role}; conf={conf}",
                        category,
                        "[]",
                        "[]",
                        provenance_source,
                    ),
                )
                new_id = int(cur.lastrowid)
                for bg in _char_bigrams(term):
                    conn.execute(
                        "INSERT OR IGNORE INTO char_bigrams(bigram, menu_id) VALUES (?, ?)",
                        (bg, new_id),
                    )
                inserted.append(
                    {
                        "id": new_id,
                        "canonical_jp": term,
                        "name_en": name_en,
                        "reading_hiragana": reading,
                        "category": category,
                        "source": provenance_source,
                    }
                )
            else:
                db_id, old_read, old_en, old_src = int(row[0]), str(row[1]), str(row[2]), str(row[3])
                if not old_en.strip():
                    new_read = old_read if old_read.strip() else reading
                    conn.execute(
                        "UPDATE menu_dictionary SET name_en = ?, reading_hiragana = ? WHERE id = ?",
                        (name_en, new_read, db_id),
                    )
                    filled_blank.append(
                        {
                            "id": db_id,
                            "canonical_jp": term,
                            "old_name_en": old_en,
                            "new_name_en": name_en,
                            "source_preserved": old_src,
                        }
                    )
                elif override_flag and old_en.strip().lower() != name_en.strip().lower():
                    existing_ov = conn.execute(
                        "SELECT curated_name_en FROM curated_menu_overrides WHERE menu_id = ?",
                        (db_id,),
                    ).fetchone()
                    if existing_ov is None or str(existing_ov[0]) != name_en:
                        conn.execute(
                            """
                            INSERT INTO curated_menu_overrides(
                                menu_id, canonical_jp, curated_name_en, original_name_en,
                                semantic_role, provenance_model, provenance_source,
                                review_confidence, generated_status, updated_at_utc
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            ON CONFLICT(menu_id) DO UPDATE SET
                                curated_name_en=excluded.curated_name_en,
                                semantic_role=excluded.semantic_role,
                                provenance_model=excluded.provenance_model,
                                provenance_source=excluded.provenance_source,
                                review_confidence=excluded.review_confidence,
                                generated_status=excluded.generated_status,
                                updated_at_utc=excluded.updated_at_utc
                            """,
                            (
                                db_id,
                                term,
                                name_en,
                                old_en,
                                role,
                                provenance_model,
                                provenance_source,
                                conf,
                                generated_status,
                                now_utc,
                            ),
                        )
                        overridden.append(
                            {
                                "id": db_id,
                                "canonical_jp": term,
                                "original_name_en_preserved": old_en,
                                "curated_name_en": name_en,
                            }
                        )
                    else:
                        unchanged_existing.append({"id": db_id, "canonical_jp": term, "name_en": old_en})
                else:
                    unchanged_existing.append({"id": db_id, "canonical_jp": term, "name_en": old_en})

        for pp in phrase_plans:
            phrase = str(pp["canonical_phrase"]).strip()
            phrase_en = str(pp["phrase_en"]).strip()
            comp_json = json.dumps(pp["components"], ensure_ascii=False, separators=(",", ":"))
            conf = str(pp.get("confidence", "high") or "high").strip()
            if not phrase or not phrase_en:
                continue
            ex_pp = conn.execute(
                "SELECT phrase_en, components_json FROM curated_phrase_components WHERE canonical_phrase = ?",
                (phrase,),
            ).fetchone()
            if ex_pp is not None and str(ex_pp[0]) == phrase_en and str(ex_pp[1]) == comp_json:
                phrases_unchanged += 1
                continue
            conn.execute(
                """
                INSERT INTO curated_phrase_components(
                    canonical_phrase, phrase_en, components_json, provenance_model,
                    provenance_source, review_confidence, generated_status, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(canonical_phrase) DO UPDATE SET
                    phrase_en=excluded.phrase_en,
                    components_json=excluded.components_json,
                    provenance_model=excluded.provenance_model,
                    provenance_source=excluded.provenance_source,
                    review_confidence=excluded.review_confidence,
                    generated_status=excluded.generated_status,
                    updated_at_utc=excluded.updated_at_utc
                """,
                (
                    phrase,
                    phrase_en,
                    comp_json,
                    provenance_model,
                    provenance_source,
                    conf,
                    generated_status,
                    now_utc,
                ),
            )
            phrases_upserted.append({"canonical_phrase": phrase, "phrase_en": phrase_en})

        post_count = int(conn.execute("SELECT COUNT(*) FROM menu_dictionary").fetchone()[0])
        post_max_id = int(conn.execute("SELECT COALESCE(MAX(id), 0) FROM menu_dictionary").fetchone()[0])
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()

    return {
        "updated_at_utc": now_utc,
        "db_path": str(db_path),
        "pre_sha256": pre_sha,
        "post_sha256": sha256_file(db_path),
        "prior_row_count": prior_count,
        "post_row_count": post_count,
        "prior_max_id": prior_max_id,
        "post_max_id": post_max_id,
        "inserted_count": len(inserted),
        "filled_blank_count": len(filled_blank),
        "overridden_count": len(overridden),
        "unchanged_existing_count": len(unchanged_existing),
        "phrases_upserted_count": len(phrases_upserted),
        "phrases_unchanged_count": phrases_unchanged,
        "inserted": inserted,
        "filled_blank": filled_blank,
        "overridden": overridden,
        "provenance_model": provenance_model,
        "provenance_source": provenance_source,
        "generated_status": generated_status,
    }


def build_versioned_lexicon_index(
    base_index_path: Path,
    db_path: Path,
    out_index_path: Path,
    *,
    new_terms: list[dict[str, Any]],
    source_tag: str,
) -> dict[str, Any]:
    """Create a new versioned LexiconIndex JSON.GZ preserving all existing entries + bounded new terms linked to stable db_id."""
    base_index_path = Path(base_index_path).resolve()
    db_path = Path(db_path).resolve()
    out_index_path = Path(out_index_path).resolve()

    payload = json.loads(gzip.decompress(base_index_path.read_bytes()).decode("utf-8"))
    entries: list[dict[str, Any]] = [dict(e) for e in payload["entries"]]

    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    try:
        db_map = {str(t): int(i) for t, i in conn.execute("SELECT canonical_jp, id FROM menu_dictionary").fetchall()}
    finally:
        conn.close()

    by_term: dict[str, dict[str, Any]] = {str(e["canonical_term"]): e for e in entries}
    relinked_existing = 0
    for e in entries:
        if e.get("db_id") is None and e["canonical_term"] in db_map:
            e["db_id"] = db_map[e["canonical_term"]]
            relinked_existing += 1

    next_eid = max((int(e["entry_id"]) for e in entries), default=-1) + 1
    added_entries: list[dict[str, Any]] = []
    for item in new_terms:
        term = str(item["canonical_jp"]).strip()
        if not term or term in by_term:
            continue
        db_id = db_map.get(term)
        if db_id is None:
            continue
        new_e = {
            "entry_id": next_eid,
            "canonical_term": term,
            "display_term": term,
            "source_tier": "curated_core",
            "sources": [source_tag],
            "category": str(item.get("category") or "culinary_component"),
            "standalone_tier": "High",
            "occurrence_tier": "Mid",
            "db_id": db_id,
            "aliases": [],
        }
        entries.append(new_e)
        by_term[term] = new_e
        added_entries.append(new_e)
        next_eid += 1

    new_meta = dict(payload.get("metadata") or {})
    new_meta.update(
        {
            "parent_index": base_index_path.name,
            "parent_index_sha256": sha256_file(base_index_path),
            "linked_db": db_path.name,
            "linked_db_sha256": sha256_file(db_path),
            "added_curated_entries": len(added_entries),
            "relinked_existing_entries": relinked_existing,
            "total_entries": len(entries),
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "update_source": source_tag,
        }
    )
    out_payload = {
        "schema_version": payload["schema_version"],
        "index_format": payload["index_format"],
        "metadata": new_meta,
        "entries": entries,
    }
    raw = json.dumps(out_payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    out_index_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_index_path.with_suffix(out_index_path.suffix + ".tmp")
    tmp.write_bytes(gzip.compress(raw, compresslevel=6))
    tmp.replace(out_index_path)

    return {
        "out_index_path": str(out_index_path),
        "out_index_sha256": sha256_file(out_index_path),
        "base_entries": len(payload["entries"]),
        "added_entries": len(added_entries),
        "relinked_existing": relinked_existing,
        "total_entries": len(entries),
    }
