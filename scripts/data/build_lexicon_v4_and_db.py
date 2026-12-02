"""Build lexicon_index_v4_20261202.json.gz and culinary_menu_v4_20261202.db
by merging all verified TRAIN-only VLM-extracted culinary terms from:
  - Batch 6 (data/processed/recognition/retty_quality_batch6_ppv6_20261130/ppv6_crops_r35/term_candidates.jsonl)
  - Phase 1 + Phase 2 + Batch 5 (data/processed/recognition/p1_p2_b5_train_term_candidates_20261201.jsonl)

Preserves 100% of existing lexicon_index_v3_22112026.json.gz (12,471 entries) and
culinary_menu.db (47,399 base rows + 35 overrides + 230 phrase plans) untouched in-place
and writes new versioned v4 artifacts + JSON audit summary.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import sqlite3
from typing import Any

ROOT = Path(r"D:\profolio\japanese_translation")
LEX_V3_GZ = ROOT / "data/processed/lexicon/lexicon_index_v3_22112026.json.gz"
DB_V3 = ROOT / "data/processed/lexicon/culinary_menu.db"

B6_TERMS = ROOT / "data/processed/recognition/retty_quality_batch6_ppv6_20261130/ppv6_crops_r35/term_candidates.jsonl"
P12B5_TERMS = ROOT / "data/processed/recognition/p1_p2_b5_train_term_candidates_20261201.jsonl"

LEX_V4_GZ = ROOT / "data/processed/lexicon/lexicon_index_v4_20261202.json.gz"
DB_V4 = ROOT / "data/processed/lexicon/culinary_menu_v4_20261202.db"
AUDIT_JSON = ROOT / "data/processed/lexicon/lexicon_v4_build_audit_20261202.json"

JP_RE = re.compile(r"[一-龥ぁ-んァ-ン]")
EN_WORD_RE = re.compile(r"^[A-Za-z][A-Za-z0-9\s'&/\-\.]{1,27}$")
PURE_NUM_SYM_RE = re.compile(r"^[\s0-9.,¥￥円()（）/\-~〜・&＆+%!！?？:：]+$")
BAD_EN = {"", "n/a", "none", "unknown", "null", "na", "-"}
PARTICLES = {"で", "の", "を", "に", "と", "は", "が", "も", "や", "へ", "か"}


def is_clean_term(jp: str, en: str) -> bool:
    if not jp or len(jp) < 2 or len(jp) > 28:
        return False
    if jp in PARTICLES or PURE_NUM_SYM_RE.match(jp):
        return False
    if not (JP_RE.search(jp) or EN_WORD_RE.match(jp)):
        return False
    if "http" in jp.lower() or "www." in jp.lower() or "@" in jp:
        return False
    en_l = en.strip().lower()
    if en_l in BAD_EN or len(en.strip()) > 120:
        return False
    return True


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    # 1. Collect all clean TRAIN-only OK terms from B6 + P1/P2/B5
    en_votes: dict[str, Counter[str]] = defaultdict(Counter)
    cohorts_by_term: dict[str, set[str]] = defaultdict(set)
    mentions_by_term: Counter[str] = Counter()
    skipped_hygiene = 0

    for cohort, path in (("batch6_train", B6_TERMS), ("p1_p2_b5_train", P12B5_TERMS)):
        assert path.is_file(), f"Missing {path}"
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("split") != "train":
                    continue
                for tm in row.get("terms") or []:
                    if not isinstance(tm, dict):
                        continue
                    if str(tm.get("status") or "OK").upper() != "OK":
                        continue
                    jp = str(tm.get("text") or "").strip().replace("（", "(").replace("）", ")")
                    en = str(tm.get("translation") or "").strip()
                    if not is_clean_term(jp, en):
                        skipped_hygiene += 1
                        continue
                    en_votes[jp][en] += 1
                    cohorts_by_term[jp].add(cohort)
                    mentions_by_term[jp] += 1

    # 2. Copy DB_V3 -> DB_V4 and insert missing terms into menu_dictionary
    shutil.copy2(DB_V3, DB_V4)
    con = sqlite3.connect(str(DB_V4))
    cur = con.cursor()
    existing_db: dict[str, int] = {
        r[1]: int(r[0])
        for r in cur.execute("SELECT id, canonical_jp FROM menu_dictionary WHERE canonical_jp IS NOT NULL")
    }
    max_id = int(cur.execute("SELECT COALESCE(MAX(id), 0) FROM menu_dictionary").fetchone()[0])

    new_db_rows = 0
    for jp in sorted(en_votes.keys()):
        if jp in existing_db:
            continue
        # Pick highest-voted English translation (tie-break: shorter, then lexicographic)
        best_en = sorted(en_votes[jp].items(), key=lambda kv: (-kv[1], len(kv[0]), kv[0]))[0][0]
        max_id += 1
        src_tag = "vlm_train:" + "+".join(sorted(cohorts_by_term[jp]))
        cur.execute(
            """
            INSERT INTO menu_dictionary
              (id, canonical_jp, reading_hiragana, romaji, name_en, description_en, category, allergens, dietary_flags, source)
            VALUES (?, ?, '', '', ?, ?, 'vlm_extracted_menu_term', '["unknown"]', '["unknown"]', ?)
            """,
            (max_id, jp, best_en, best_en, src_tag),
        )
        existing_db[jp] = max_id
        new_db_rows += 1

    cur.execute("CREATE INDEX IF NOT EXISTS idx_menu_dict_canonical_jp ON menu_dictionary(canonical_jp)")
    con.commit()
    total_db_rows = int(cur.execute("SELECT COUNT(*) FROM menu_dictionary").fetchone()[0])
    overrides_count = int(cur.execute("SELECT COUNT(*) FROM curated_menu_overrides").fetchone()[0])
    phrases_count = int(cur.execute("SELECT COUNT(*) FROM curated_phrase_components").fetchone()[0])
    con.close()

    # 3. Load LEX_V3 and append new entries -> LEX_V4_GZ
    lex_v3 = json.loads(gzip.open(LEX_V3_GZ, "rt", encoding="utf-8").read())
    entries: list[dict[str, Any]] = list(lex_v3["entries"])
    existing_lex: set[str] = set()
    for e in entries:
        existing_lex.add(e["canonical_term"])
        for a in e.get("aliases") or []:
            existing_lex.add(a)

    next_entry_id = max((int(e.get("entry_id", 0)) for e in entries), default=-1) + 1
    new_lex_entries = 0
    for jp in sorted(en_votes.keys()):
        if jp in existing_lex:
            continue
        cnt = mentions_by_term[jp]
        occ_tier = "High" if cnt >= 5 else ("Mid" if cnt >= 2 else "Low")
        entries.append(
            {
                "entry_id": next_entry_id,
                "canonical_term": jp,
                "display_term": jp,
                "source_tier": "vlm_train_extracted",
                "sources": sorted(cohorts_by_term[jp]),
                "category": "vlm_extracted_menu_term",
                "standalone_tier": "High",
                "occurrence_tier": occ_tier,
                "db_id": existing_db.get(jp),
                "aliases": [],
            }
        )
        existing_lex.add(jp)
        next_entry_id += 1
        new_lex_entries += 1

    lex_v4 = {
        "schema_version": lex_v3.get("schema_version", "lexicon_index_v3"),
        "index_format": lex_v3.get("index_format", "trie_entries_v1"),
        "metadata": {
            **(lex_v3.get("metadata") or {}),
            "version": "lexicon_index_v4_20261202",
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "base_v3_entries": len(lex_v3["entries"]),
            "added_vlm_train_entries": new_lex_entries,
            "total_entries": len(entries),
            "split_isolation": "TRAIN_ONLY_VLM_TERMS_ZERO_VAL_TEST",
        },
        "entries": entries,
    }
    with gzip.open(LEX_V4_GZ, "wt", encoding="utf-8") as gz:
        json.dump(lex_v4, gz, ensure_ascii=False, separators=(",", ":"))

    audit = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "split_isolation": "TRAIN_ONLY_VLM_TERMS_ZERO_VAL_TEST",
        "vlm_clean_unique_terms": len(en_votes),
        "vlm_mentions_skipped_hygiene": skipped_hygiene,
        "lexicon_v3_entries": len(lex_v3["entries"]),
        "lexicon_v4_added_entries": new_lex_entries,
        "lexicon_v4_total_entries": len(entries),
        "lexicon_v4_path": str(LEX_V4_GZ),
        "lexicon_v4_bytes": LEX_V4_GZ.stat().st_size,
        "lexicon_v4_sha256": sha256_file(LEX_V4_GZ),
        "db_v3_rows": total_db_rows - new_db_rows,
        "db_v4_added_rows": new_db_rows,
        "db_v4_total_rows": total_db_rows,
        "db_v4_overrides": overrides_count,
        "db_v4_phrase_plans": phrases_count,
        "db_v4_path": str(DB_V4),
        "db_v4_bytes": DB_V4.stat().st_size,
        "db_v4_sha256": sha256_file(DB_V4),
    }
    AUDIT_JSON.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
