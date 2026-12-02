"""One-time text-only Gemini categorization of all 24,651 `lexicon_index_v4` terms
into our canonical 12+1 Japanese menu categories (`MENU_CATEGORIES`).

- Zero image tokens; compact JSON map output to minimize token usage.
- Resumable JSONL cache (`data/processed/lexicon/term_categories_v4_cache.jsonl`).
- Upserts results into `culinary_menu_v4_20261202.db` (`term_categories` table)
  AND updates `entries[].categories` in `lexicon_index_v4_20261202.json.gz`.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import gzip
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import time
from typing import Any

from google import genai
from google.genai import types

ROOT = Path(r"D:\profolio\japanese_translation")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.layout.schema import MENU_CATEGORIES
from src.layout.term_categories_db import upsert_term_categories

LEX_V4_GZ = ROOT / "data/processed/lexicon/lexicon_index_v4_20261202.json.gz"
DB_V4 = ROOT / "data/processed/lexicon/culinary_menu_v4_20261202.db"
CACHE_JSONL = ROOT / "data/processed/lexicon/term_categories_v4_cache.jsonl"
SUMMARY_JSON = ROOT / "data/processed/lexicon/term_categories_v4_summary.json"

MODEL_NAME = "gemini-3.8-flash"
BATCH_SIZE = 160
WORKERS = 8
VALID_CATS = set(MENU_CATEGORIES)

SYSTEM_PROMPT = (
    "Classify each numbered Japanese restaurant menu term into 1 or 2 categories from this EXACT list:\n"
    + ", ".join(MENU_CATEGORIES)
    + "\n"
    "Return ONLY a compact JSON object mapping string index to list of category names, e.g.:\n"
    '{"0":["yakitori_grill"],"1":["alcohol_sake_shochu"],"2":["sashimi_seafood","yakitori_grill"]}\n'
    "Use ONLY names from the exact list above. Use [\"other\"] only if none fit. No markdown."
)


def _extract_json_obj(raw: str) -> dict[str, Any]:
    s = raw.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    start = s.find("{")
    end = s.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("No JSON object found")
    return json.loads(s[start : end + 1])


def _process_batch(client: genai.Client, batch_idx: int, items: list[tuple[str, str]]) -> dict[str, Any]:
    lines = []
    for i, (jp, en) in enumerate(items):
        en_s = en[:48] if en else ""
        lines.append(f"{i}: {jp}" + (f" ({en_s})" if en_s else ""))
    prompt = f"{SYSTEM_PROMPT}\n\nTerms:\n" + "\n".join(lines)
    last_err = None
    for attempt in range(3):
        try:
            resp = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                ),
            )
            parsed = _extract_json_obj(resp.text or "")
            usage = getattr(resp, "usage_metadata", None)
            in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
            out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
            rows = []
            for i, (jp, _en) in enumerate(items):
                raw_cats = parsed.get(str(i))
                if isinstance(raw_cats, str):
                    raw_cats = [raw_cats]
                clean_cats = [c for c in (raw_cats or []) if isinstance(c, str) and c in VALID_CATS]
                if not clean_cats:
                    clean_cats = ["other"]
                # Preserve order & deduplicate, max 2 categories
                seen = set()
                dedup = []
                for c in clean_cats:
                    if c not in seen:
                        seen.add(c)
                        dedup.append(c)
                rows.append({"term": jp, "categories": dedup[:2], "model": MODEL_NAME})
            return {"batch_idx": batch_idx, "rows": rows, "in_tok": in_tok, "out_tok": out_tok, "ok": True}
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            time.sleep(1.5 * (attempt + 1))
    return {"batch_idx": batch_idx, "rows": [], "in_tok": 0, "out_tok": 0, "ok": False, "error": last_err}


def main() -> int:
    t0 = time.perf_counter()
    lex = json.loads(gzip.open(LEX_V4_GZ, "rt", encoding="utf-8").read())

    con = sqlite3.connect(str(DB_V4))
    en_by_jp = {
        r[0]: (r[1] or "")
        for r in con.execute(
            """
            SELECT m.canonical_jp, COALESCE(NULLIF(o.curated_name_en, ''), m.name_en)
            FROM menu_dictionary m
            LEFT JOIN curated_menu_overrides o ON o.menu_id = m.id
            WHERE m.canonical_jp IS NOT NULL
            """
        )
    }
    con.close()

    # Load resumable cache
    cached: dict[str, list[str]] = {}
    if CACHE_JSONL.is_file():
        for line in CACHE_JSONL.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("term") and r.get("categories"):
                cached[r["term"]] = r["categories"]

    all_terms = [e["canonical_term"] for e in lex["entries"] if e.get("canonical_term")]
    todo = [(jp, en_by_jp.get(jp, "")) for jp in all_terms if jp not in cached]
    batches = [todo[i : i + BATCH_SIZE] for i in range(0, len(todo), BATCH_SIZE)]
    print(
        f"[INIT] total_lexicon_v4={len(all_terms)} | cached={len(cached)} | todo={len(todo)} in {len(batches)} text-only batches",
        flush=True,
    )

    tot_in = tot_out = failed = 0
    if batches:
        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        with CACHE_JSONL.open("a", encoding="utf-8") as cf:
            with ThreadPoolExecutor(max_workers=WORKERS) as ex:
                futs = [ex.submit(_process_batch, client, bi, b) for bi, b in enumerate(batches)]
                done = 0
                for fut in as_completed(futs):
                    res = fut.result()
                    done += 1
                    if res["ok"]:
                        tot_in += res["in_tok"]
                        tot_out += res["out_tok"]
                        for row in res["rows"]:
                            cached[row["term"]] = row["categories"]
                            cf.write(json.dumps(row, ensure_ascii=False) + "\n")
                        cf.flush()
                    else:
                        failed += 1
                        print(f"[WARN] batch {res['batch_idx']} failed: {res.get('error')}", flush=True)
                    if done % 20 == 0 or done == len(batches):
                        print(
                            f"  [{done}/{len(batches)}] tagged={len(cached)}/{len(all_terms)} "
                            f"in_tok={tot_in} out_tok={tot_out} failed={failed} ({time.perf_counter()-t0:.1f}s)",
                            flush=True,
                        )

    # Upsert into culinary_menu_v4_20261202.db (term_categories)
    db_rows = []
    cat_dist: Counter[str] = Counter()
    for jp, cats in cached.items():
        for rank, cat in enumerate(cats):
            conf = 0.95 if rank == 0 else 0.75
            db_rows.append((jp, cat, conf, f"vlm_text_only:{MODEL_NAME}"))
            cat_dist[cat] += 1
    upsert_term_categories(DB_V4, db_rows)

    # Update entries[].categories in lexicon_index_v4_20261202.json.gz
    tagged_entries = 0
    for e in lex["entries"]:
        cats = cached.get(e["canonical_term"], ["other"])
        e["categories"] = cats
        if cats != ["other"]:
            tagged_entries += 1
    lex.setdefault("metadata", {})["term_categories_updated_utc"] = datetime.now(timezone.utc).isoformat()
    lex["metadata"]["term_categories_model"] = MODEL_NAME
    with gzip.open(LEX_V4_GZ, "wt", encoding="utf-8") as gz:
        json.dump(lex, gz, ensure_ascii=False, separators=(",", ":"))

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": MODEL_NAME,
        "total_terms": len(all_terms),
        "tagged_total": len(cached),
        "tagged_non_other": tagged_entries,
        "db_rows_upserted": len(db_rows),
        "failed_batches": failed,
        "measured_prompt_tokens": tot_in,
        "measured_output_tokens": tot_out,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "category_counts": dict(cat_dist.most_common()),
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[DONE] {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
