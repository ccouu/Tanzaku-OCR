"""Merge Batch 7 TRAIN terms into candidate lexicon_index_v5_20261203.json.gz,
culinary_menu_v5_20261203.db (with 12-category tags), and char_lm_4g_v4_2326.json.gz.

Strictly TRAIN-only, candidate-only (never modifies v4 or production assets).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import json
import os
from pathlib import Path
import re
import shutil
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
from src.recognition.label_normalization import normalize_digits, normalize_parentheses

B7_DIR = ROOT / "data/processed/recognition/retty_quality_batch7_ppv6_20261202/ppv6_crops_r45"
B7_TC = B7_DIR / "term_candidates.jsonl"
B7_TRAIN = B7_DIR / "batch7_r45_train_ppv6.jsonl"

LEX_V4 = ROOT / "data/processed/lexicon/lexicon_index_v4_20261202.json.gz"
DB_V4 = ROOT / "data/processed/lexicon/culinary_menu_v4_20261202.db"
CHARLM_V3 = ROOT / "outputs/recognition/training_runs/l2_v14_r35_321_4ep_20261130/char_lm_4g_v3_2326.json.gz"

LEX_V5 = ROOT / "data/processed/lexicon/lexicon_index_v5_20261203.json.gz"
DB_V5 = ROOT / "data/processed/lexicon/culinary_menu_v5_20261203.db"
CHARLM_V4 = ROOT / "data/processed/lexicon/char_lm_4g_v4_2326.json.gz"

PURE_NUM_RE = re.compile(r"^[\s0-9.,¥￥円()（）/\-~〜・&＆+%!！?？:：]+$")
VALID_CATS = set(MENU_CATEGORIES) | {"other"}


def tag_batch(client: genai.Client, batch: list[tuple[str, str]]) -> dict[str, list[str]]:
    cat_list = ", ".join(MENU_CATEGORIES) + ", other"
    lines = "\n".join(f"{i}: {jp} ({en})" for i, (jp, en) in enumerate(batch))
    prompt = (
        f"Classify each Japanese restaurant menu term into 1 or 2 categories from: [{cat_list}].\n"
        'Return ONLY a JSON array: [{"i": 0, "cats": ["category"]}].\n\n'
        f"Terms:\n{lines}"
    )
    for attempt in range(3):
        try:
            resp = client.models.generate_content(
                model="gemini-3.8-flash",
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.0, response_mime_type="application/json"),
            )
            txt = (resp.text or "").strip()
            s, e = txt.find("["), txt.rfind("]")
            arr = json.loads(txt[s : e + 1])
            out: dict[str, list[str]] = {}
            for obj in arr:
                if isinstance(obj, dict) and "i" in obj:
                    idx = int(obj["i"])
                    if 0 <= idx < len(batch):
                        cats = [str(c).strip() for c in (obj.get("cats") or []) if str(c).strip() in VALID_CATS]
                        out[batch[idx][0]] = cats or ["other"]
            return out
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return {}


def main() -> int:
    t0 = time.perf_counter()
    # 1. Load existing lexicon_v4 & DB v4
    with gzip.open(LEX_V4, "rt", encoding="utf-8") as f:
        lex_obj = json.load(f)
    entries: list[dict[str, Any]] = lex_obj["entries"]
    existing_lex = {(e.get("canonical_term") or e.get("display_term") or "").strip() for e in entries}

    shutil.copy2(DB_V4, DB_V5)
    con = sqlite3.connect(DB_V5)
    cur = con.cursor()
    existing_db = {r[0] for r in cur.execute("SELECT canonical_jp FROM menu_dictionary").fetchall()}
    max_db_id = int(cur.execute("SELECT COALESCE(MAX(id), 0) FROM menu_dictionary").fetchone()[0])

    # 2. Extract new clean Batch 7 TRAIN terms + translations
    new_terms: dict[str, str] = {}
    for line in B7_TC.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        for t in obj.get("terms") or []:
            jp = normalize_digits(normalize_parentheses(str(t.get("text") or "").strip()))
            en = str(t.get("translation") or "").strip()
            if not jp or not en or len(jp) < 2 or len(jp) > 32 or PURE_NUM_RE.match(jp):
                continue
            if jp not in existing_lex and jp not in new_terms:
                new_terms[jp] = en

    print(f"[MERGE] Found {len(new_terms)} clean new Batch 7 TRAIN terms not in lexicon_v4", flush=True)

    # 3. Tag new terms into 12 categories via gemini-3.8-flash text-only
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    cat_map: dict[str, list[str]] = {}
    if api_key and new_terms:
        client = genai.Client(api_key=api_key)
        items = list(new_terms.items())
        batches = [items[i : i + 100] for i in range(0, len(items), 100)]
        print(f"[TAG] Tagging {len(items)} new terms in {len(batches)} text-only batches...", flush=True)
        with ThreadPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(tag_batch, client, b) for b in batches]
            for fut in as_completed(futs):
                cat_map.update(fut.result())
        print(f"[TAG] Tagged {len(cat_map)}/{len(items)} terms", flush=True)

    # 4. Insert into culinary_menu_v5.db and lexicon_index_v5_20261203.json.gz
    added_db = 0
    added_cats = 0
    next_entry_id = max((int(e.get("entry_id", 0)) for e in entries), default=-1) + 1
    for jp, en in sorted(new_terms.items()):
        if jp not in existing_db:
            max_db_id += 1
            cur.execute(
                "INSERT INTO menu_dictionary (id, canonical_jp, reading_hiragana, romaji, name_en, description_en, category, allergens, dietary_flags, source) "
                "VALUES (?, ?, '', '', ?, ?, 'vlm_extracted_menu_term', '[\"unknown\"]', '[\"unknown\"]', 'vlm_train:batch7_train')",
                (max_db_id, jp, en, en),
            )
            existing_db.add(jp)
            db_id = max_db_id
            added_db += 1
        else:
            row = cur.execute("SELECT id FROM menu_dictionary WHERE canonical_jp=?", (jp,)).fetchone()
            db_id = int(row[0]) if row else None

        cats = cat_map.get(jp, ["other"])
        for c in cats:
            if c != "other":
                cur.execute(
                    "INSERT OR IGNORE INTO term_categories (canonical_jp, category, confidence, source) VALUES (?, ?, 1.0, 'vlm_train_b7')",
                    (jp, c),
                )
                added_cats += 1

        entries.append(
            {
                "entry_id": next_entry_id,
                "canonical_term": jp,
                "display_term": jp,
                "source_tier": "vlm_train_extracted",
                "sources": ["batch7_train"],
                "category": "vlm_extracted_menu_term",
                "standalone_tier": "High",
                "occurrence_tier": "Low",
                "db_id": db_id,
                "aliases": [],
                "categories": cats,
            }
        )
        next_entry_id += 1

    con.commit()
    total_db_rows = cur.execute("SELECT COUNT(*) FROM menu_dictionary").fetchone()[0]
    total_tc_rows = cur.execute("SELECT COUNT(*) FROM term_categories").fetchone()[0]
    con.close()

    lex_obj["metadata"]["batch7_merged"] = True
    lex_obj["metadata"]["entry_count"] = len(entries)
    with gzip.open(LEX_V5, "wt", encoding="utf-8", compresslevel=6) as f:
        json.dump(lex_obj, f, ensure_ascii=False, separators=(",", ":"))

    # 5. Update CharLM v3 -> CharLM v4 with Batch 7 clean TRAIN lines
    with gzip.open(CHARLM_V3, "rt", encoding="utf-8") as f:
        lm_obj = json.load(f)
    vocab_set = set(lm_obj["vocab_chars"])
    uni = lm_obj["uni"]
    bi = lm_obj["bi"]
    tri = lm_obj["tri"]
    quad = lm_obj["quad"]

    b7_lm_lines = 0
    for line in B7_TRAIN.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        txt = normalize_digits(normalize_parentheses(str(r["text"]).strip()))
        if not txt or any(c not in vocab_set and not c.isspace() for c in txt):
            continue
        b7_lm_lines += 1
        p3 = p2 = p1 = "<BOS>"
        for ch in txt:
            if ch not in vocab_set:
                p3 = p2 = p1 = "<UNK>"
                continue
            uni[ch] = uni.get(ch, 0) + 1
            bi.setdefault(p1, {})[ch] = bi.setdefault(p1, {}).get(ch, 0) + 1
            k2 = f"{p2}\t{p1}"
            tri.setdefault(k2, {})[ch] = tri.setdefault(k2, {}).get(ch, 0) + 1
            k3 = f"{p3}\t{p2}\t{p1}"
            quad.setdefault(k3, {})[ch] = quad.setdefault(k3, {}).get(ch, 0) + 1
            ctx_ch = "<DIG>" if ("0" <= ch <= "9") else ch
            p3, p2, p1 = p2, p1, ctx_ch

    lm_obj.setdefault("provenance", {})["batch7_train_lines_added"] = b7_lm_lines
    with gzip.open(CHARLM_V4, "wt", encoding="utf-8", compresslevel=6) as f:
        json.dump(lm_obj, f, ensure_ascii=False, separators=(",", ":"))

    summary = {
        "lexicon_v5_entries": len(entries),
        "new_lexicon_terms_added": len(new_terms),
        "db_v5_total_rows": total_db_rows,
        "db_v5_new_rows": added_db,
        "term_categories_total_rows": total_tc_rows,
        "term_categories_new_rows": added_cats,
        "charlm_v4_b7_lines_added": b7_lm_lines,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
