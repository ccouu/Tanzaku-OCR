"""Backfill missing English translations in culinary_menu_v5_20261203.db for orphan entries in
lexicon_index_v5_20261203.json.gz (e.g. 五点盛り) using text-only Gemini API batches, and link db_id.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LEX_P = ROOT / "data/processed/lexicon/lexicon_index_v5_20261203.json.gz"
DB_P = ROOT / "data/processed/lexicon/culinary_menu_v5_20261203.db"
CACHE_P = ROOT / "data/processed/lexicon/orphan_backfill_translations_20261203.json"

SYSTEM_PROMPT = (
    "You are a concise Japanese restaurant menu translator. "
    "Given a JSON list of Japanese menu terms, phrases, modifiers, portions, or prices, "
    "return a JSON object mapping EVERY input string verbatim to a concise, natural English menu translation "
    "(2-7 words, no Japanese characters, no explanations). "
    "For portion/modifier terms like 五点盛り return e.g. '5-item assorted platter'; "
    "for prices like 500円（税込） return '500 yen (tax included)'; "
    "for count/unit modifiers like 1本 return '1 skewer / 1 piece'. "
    "Return ONLY valid JSON object {jp_term: english_translation}."
)


def _translate_batch(client, model: str, batch: list[str], batch_idx: int) -> dict[str, str]:
    from google.genai import types

    prompt = json.dumps(batch, ensure_ascii=False)
    for attempt in range(4):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            )
            txt = (resp.text or "").strip()
            # Strip markdown fences if any
            if txt.startswith("```"):
                txt = re.sub(r"^```[a-zA-Z]*\n?", "", txt)
                txt = re.sub(r"\n?```$", "", txt).strip()
            parsed = json.loads(txt)
            if isinstance(parsed, dict):
                out = {}
                for k in batch:
                    v = str(parsed.get(k, "")).strip()
                    if v:
                        out[k] = v
                return out
        except Exception as exc:
            if attempt == 3:
                print(f"[WARN] Batch {batch_idx} failed after 4 attempts: {exc}", flush=True)
            else:
                time.sleep(2.0 * (attempt + 1))
    return {}


def main() -> int:
    t0 = time.perf_counter()
    with gzip.open(LEX_P, "rt", encoding="utf-8") as f:
        lex_obj = json.load(f)
    entries = lex_obj["entries"]

    con = sqlite3.connect(str(DB_P))
    db_by_jp = {
        r[0]: (int(r[1]), str(r[2] or ""))
        for r in con.execute("SELECT canonical_jp, id, name_en FROM menu_dictionary").fetchall()
        if r[0]
    }
    db_ov = {
        r[0]: int(r[1])
        for r in con.execute("SELECT canonical_jp, menu_id FROM curated_menu_overrides").fetchall()
        if r[0]
    }

    # 1. Identify entries needing DB link or translation
    linked_existing = 0
    orphans: list[str] = []
    orphan_set: set[str] = set()
    for e in entries:
        term = str(e.get("canonical_term") or e.get("display_term") or "")
        if not term:
            continue
        if term in db_by_jp and db_by_jp[term][1].strip():
            if e.get("db_id") is None:
                e["db_id"] = db_by_jp[term][0]
                linked_existing += 1
        elif term not in orphan_set:
            orphan_set.add(term)
            orphans.append(term)

    print(
        f"[AUDIT] total_entries={len(entries)} | linked_existing_db={linked_existing} | "
        f"orphans_needing_translation={len(orphans)}",
        flush=True,
    )

    # Load cache if resuming
    translations: dict[str, str] = {}
    if CACHE_P.is_file():
        translations.update(json.loads(CACHE_P.read_text(encoding="utf-8")))

    todo = [t for t in orphans if not translations.get(t, "").strip()]
    if todo:
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY not set in environment")
        from google import genai

        client = genai.Client(api_key=api_key)
        model = "gemini-2.5-flash"
        batch_size = 75
        batches = [todo[i : i + batch_size] for i in range(0, len(todo), batch_size)]
        print(f"[GEMINI] Translating {len(todo)} orphan terms in {len(batches)} text-only batches ({model})...", flush=True)

        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = {pool.submit(_translate_batch, client, model, b, i): i for i, b in enumerate(batches)}
            for fut in as_completed(futs):
                res = fut.result()
                translations.update(res)
        CACHE_P.write_text(json.dumps(translations, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        # One retry pass for any missed keys
        missed = [t for t in orphans if not translations.get(t, "").strip()]
        if missed:
            print(f"[GEMINI] Retrying {len(missed)} missed terms...", flush=True)
            for i in range(0, len(missed), 50):
                translations.update(_translate_batch(client, model, missed[i : i + 50], 900 + i))
            CACHE_P.write_text(json.dumps(translations, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 2. Insert into culinary_menu_v5_20261203.db
    max_id = con.execute("SELECT COALESCE(MAX(id), 0) FROM menu_dictionary").fetchone()[0]
    inserted = 0
    for term in orphans:
        en = translations.get(term, "").strip()
        if not en:
            continue
        if term in db_by_jp:
            con.execute(
                "UPDATE menu_dictionary SET name_en = ?, description_en = ? WHERE canonical_jp = ?",
                (en, en, term),
            )
            db_by_jp[term] = (db_by_jp[term][0], en)
        else:
            max_id += 1
            con.execute(
                "INSERT INTO menu_dictionary (id, canonical_jp, reading_hiragana, romaji, name_en, description_en, category, allergens, dietary_flags, source) "
                "VALUES (?, ?, '', '', ?, ?, 'curated_backfill', '', '', 'gemini_orphan_backfill_20261203')",
                (max_id, term, en, en),
            )
            db_by_jp[term] = (max_id, en)
            inserted += 1
    con.commit()
    con.close()

    # 3. Link db_id on all entries in lexicon_v5
    linked_new = 0
    still_missing = []
    for e in entries:
        term = str(e.get("canonical_term") or e.get("display_term") or "")
        if term in db_by_jp and db_by_jp[term][1].strip():
            if e.get("db_id") is None:
                linked_new += 1
            e["db_id"] = db_by_jp[term][0]
        else:
            still_missing.append(term)

    lex_obj.setdefault("metadata", {})["orphan_backfill_20261203"] = {
        "inserted_db_rows": inserted,
        "linked_db_ids": linked_existing + linked_new,
        "remaining_orphans": len(still_missing),
    }

    tmp_p = LEX_P.with_suffix(".gz.tmp")
    with gzip.open(tmp_p, "wt", encoding="utf-8") as f:
        json.dump(lex_obj, f, ensure_ascii=False, separators=(",", ":"))
    tmp_p.replace(LEX_P)

    print(
        f"[DONE] Inserted {inserted} DB rows, linked {linked_existing + linked_new} db_ids, "
        f"remaining_orphans={len(still_missing)} in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    if still_missing:
        print("Remaining missing sample:", still_missing[:20], flush=True)

    # 4. Verify 五点盛り end-to-end
    from src.recognition.lexicon_lookup import LexiconIndex, LexiconPipeline, ReadOnlyTranslationRepo

    pipe = LexiconPipeline(LexiconIndex.load_gz(LEX_P), ReadOnlyTranslationRepo(DB_P))
    for probe in ("五点盛り", "刺身五点盛り", "ラーメン", "あさり酒蒸", "いか下足"):
        r = pipe.lookup_text(probe)
        segs = [(s.text, s.kind, s.selected_candidate.translation.name_en if s.selected_candidate and s.selected_candidate.translation else "") for s in r.segments]
        print(f"  [VERIFY] {probe} -> {segs}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
