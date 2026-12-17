#!/usr/bin/env python3
"""Backfill missing zh-Hant, zh-Hans, ko, de translations for the 123 curated_v1153 fish & offal terms
in `data/processed/lexicon/culinary_menu_v6_fish_offal.db` using gemini-3.8-flash.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "data/processed/lexicon/culinary_menu_v6_fish_offal.db"


def load_gemini_key() -> str:
    k = os.environ.get("GEMINI_API_KEY", "").strip()
    if k:
        return k
    for p in [
        Path.home() / ".config/credentials/gemini_api_key.txt",
        Path.home() / ".config/credentials/.env",
        ROOT / ".env",
    ]:
        if p.is_file():
            for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                ln = ln.strip()
                if not ln or ln.startswith("#"):
                    continue
                if ln.startswith("GEMINI_API_KEY="):
                    return ln.split("=", 1)[1].strip().strip('"').strip("'")
                if "=" not in ln and len(ln) > 20:
                    return ln
    raise RuntimeError("GEMINI_API_KEY not found")


def call_gemini(rows: list[tuple[int, str, str, str]], api_key: str) -> list[dict]:
    items = [{"term_id": tid, "jp": jp, "en": en, "desc_en": desc or ""} for tid, jp, en, desc in rows]
    prompt = (
        "You are an expert Japanese culinary translator for a restaurant menu app.\n"
        "Translate EVERY item below into natural, concise, restaurant-authentic culinary names in:\n"
        "- zh-Hant (Traditional Chinese, Taiwan/HK dining usage, e.g. 肝 -> 內臟/肝臟 or 雞肝/魚肝 as appropriate, 肝 -> 肝, カワハギ肝 -> 剝皮魚肝)\n"
        "- zh-Hans (Simplified Chinese)\n"
        "- ko (Korean)\n"
        "- de (German)\n"
        "Also translate `desc_en` briefly if non-empty (otherwise empty string).\n"
        "Return ONLY a JSON array matching EVERY term_id:\n"
        '[{"term_id": 49245, "zh-Hant": "...", "zh-Hans": "...", "ko": "...", "de": "...", '
        '"desc_zh-Hant": "", "desc_zh-Hans": "", "desc_ko": "", "desc_de": ""}]\n\n'
        f"ITEMS:\n{json.dumps(items, ensure_ascii=False)}"
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent?key={api_key}"
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json",
            "thinkingConfig": {"thinkingBudget": 0},
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    txt = data["candidates"][0]["content"]["parts"][0]["text"].strip()
    start = txt.find("[")
    assert start >= 0, f"No JSON array in response: {txt[:200]}"
    parsed, _ = json.JSONDecoder().raw_decode(txt[start:])
    return parsed


def main() -> int:
    key = load_gemini_key()
    bak = DB_PATH.with_suffix(".db.bak_pre_multilang_20261217")
    if not bak.exists():
        shutil.copy2(DB_PATH, bak)

    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()
    missing = cur.execute("""
        SELECT t.term_id, t.canonical_jp, en.name, COALESCE(en.description, '')
        FROM terms t
        JOIN term_translations en ON en.term_id = t.term_id AND en.lang = 'en'
        LEFT JOIN term_translations zh ON zh.term_id = t.term_id AND zh.lang = 'zh-Hant'
        WHERE zh.name IS NULL OR TRIM(zh.name) = ''
        ORDER BY t.term_id
    """).fetchall()
    print(f"[MISSING] {len(missing)} terms to backfill into zh-Hant, zh-Hans, ko, de", flush=True)
    if not missing:
        return 0

    # Batch in chunks of 35 so JSON output is crisp and fast
    all_res: dict[int, dict] = {}
    for i in range(0, len(missing), 35):
        chunk = missing[i : i + 35]
        out = call_gemini(chunk, key)
        for item in out:
            all_res[int(item["term_id"])] = item
        print(f"  [GEMINI] Translated chunk {i}..{i+len(chunk)-1} -> {len(out)} items", flush=True)

    assert len(all_res) == len(missing), f"Expected {len(missing)} translations, got {len(all_res)}"
    inserted = 0
    for tid, jp, en, _ in missing:
        tr = all_res[tid]
        for lang in ("zh-Hant", "zh-Hans", "ko", "de"):
            name = str(tr.get(lang) or "").strip()
            desc = str(tr.get(f"desc_{lang}") or "").strip()
            assert name, f"Empty {lang} for term_id={tid} ({jp})"
            cur.execute(
                "INSERT OR REPLACE INTO term_translations (term_id, lang, name, description) VALUES (?, ?, ?, ?)",
                (tid, lang, name, desc or None),
            )
            inserted += 1

    con.commit()
    counts = cur.execute("SELECT lang, COUNT(*) FROM term_translations GROUP BY lang ORDER BY lang").fetchall()
    samples = cur.execute("""
        SELECT t.canonical_jp, en.name, zht.name, zhs.name, ko.name, de.name
        FROM terms t
        JOIN term_translations en ON en.term_id=t.term_id AND en.lang='en'
        JOIN term_translations zht ON zht.term_id=t.term_id AND zht.lang='zh-Hant'
        JOIN term_translations zhs ON zhs.term_id=t.term_id AND zhs.lang='zh-Hans'
        JOIN term_translations ko ON ko.term_id=t.term_id AND ko.lang='ko'
        JOIN term_translations de ON de.term_id=t.term_id AND de.lang='de'
        WHERE t.canonical_jp IN ('肝', 'カワハギ肝', 'ホウボウ', 'メバル', 'グルクン', 'オジサン')
    """).fetchall()
    con.close()

    sha = hashlib.sha256(DB_PATH.read_bytes()).hexdigest()
    print(f"[DONE] Inserted {inserted} rows | Counts: {counts}")
    print(f"[DB_SHA256] {sha}")
    for s in samples:
        print("  SAMPLE:", s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
