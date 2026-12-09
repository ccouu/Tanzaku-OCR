#!/usr/bin/env python3
"""Translate all 141 Sakenowa flavor tags + 48 Japanese prefecture/area names into
5 languages (en, zh-Hans, zh-Hant, ko, de) via DeepSeek API and store them in
`culinary_menu_v6_multilang_20261204.db` (`sake_flavor_tags` & `sake_areas` tables).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[2]
SAKENOWA_DIR = ROOT / "outputs/recognition/evaluation/ad_hoc/sake_brand_probe_20261204"
DB_V6_PATH = ROOT / "data/processed/lexicon/culinary_menu_v6_multilang_20261204.db"
OUT_JSON = SAKENOWA_DIR / "sake_tags_and_areas_5lang.json"


def translate_list(client: OpenAI, kind: str, items: list[str]) -> dict[str, dict[str, str]]:
    prompt = (
        f"Translate these Japanese sake {kind} into concise, natural tasting/menu labels in 5 languages: "
        "English (en), Mainland Simplified Chinese (zh_hans), Taiwan Traditional Chinese (zh_hant), "
        "Korean (ko), and German (de).\n"
        "Return JSON: {\"items\": [{\"jp\": \"exact input\", \"en\": \"...\", \"zh_hans\": \"...\", "
        "\"zh_hant\": \"...\", \"ko\": \"...\", \"de\": \"...\"}]}.\n"
        "For sake tasting tags: translate strictly in a sake tasting context "
        "(e.g. ガス=Sparkling/Effervescent, 辛口=Dry, スッキリ=Crisp/Clean, キレ=Sharp Finish, 芳醇=Rich & Mellow, 燗酒=Great Warm).\n"
        "Return valid JSON only.\n\nInputs:\n"
        + json.dumps(items, ensure_ascii=False)
    )
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        response_format={"type": "json_object"},
        timeout=90.0,
    )
    parsed = json.loads(resp.choices[0].message.content or "{}")
    out: dict[str, dict[str, str]] = {}
    for row in parsed.get("items", []):
        jp = str(row.get("jp") or "").strip()
        if jp:
            out[jp] = {
                "en": str(row.get("en") or "").strip(),
                "zh-Hans": str(row.get("zh_hans") or "").strip(),
                "zh-Hant": str(row.get("zh_hant") or "").strip(),
                "ko": str(row.get("ko") or "").strip(),
                "de": str(row.get("de") or "").strip(),
            }
    return out


def main() -> None:
    ds_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not ds_key:
        raise RuntimeError("DEEPSEEK_API_KEY not found in environment")
    client = OpenAI(api_key=ds_key, base_url="https://api.deepseek.com")

    tags_raw = [t["tag"] for t in json.loads((SAKENOWA_DIR / "flavor-tags.json").read_text(encoding="utf-8")).get("tags", [])]
    areas_raw = [a["name"] for a in json.loads((SAKENOWA_DIR / "areas.json").read_text(encoding="utf-8")).get("areas", [])]

    # Batch tags in 2 chunks of ~71 so output stays comfortably compact
    tag_map: dict[str, dict[str, str]] = {}
    for i in range(0, len(tags_raw), 75):
        tag_map.update(translate_list(client, "flavor/tasting tags", tags_raw[i : i + 75]))
    area_map = translate_list(client, "prefecture/region names", areas_raw)

    OUT_JSON.write_text(json.dumps({"tags": tag_map, "areas": area_map}, ensure_ascii=False, indent=2), encoding="utf-8")

    con = sqlite3.connect(str(DB_V6_PATH))
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS sake_flavor_tags (
            tag_jp TEXT NOT NULL,
            lang TEXT NOT NULL,
            label TEXT NOT NULL,
            PRIMARY KEY (tag_jp, lang)
        );
        CREATE TABLE IF NOT EXISTS sake_areas (
            area_jp TEXT NOT NULL,
            lang TEXT NOT NULL,
            label TEXT NOT NULL,
            PRIMARY KEY (area_jp, lang)
        );
        """
    )
    for jp, tr in tag_map.items():
        for lang, lbl in tr.items():
            con.execute("INSERT OR REPLACE INTO sake_flavor_tags (tag_jp, lang, label) VALUES (?, ?, ?)", (jp, lang, lbl))
    for jp, tr in area_map.items():
        for lang, lbl in tr.items():
            con.execute("INSERT OR REPLACE INTO sake_areas (area_jp, lang, label) VALUES (?, ?, ?)", (jp, lang, lbl))
    con.commit()
    con.close()

    print(f"Translated & stored {len(tag_map)}/{len(tags_raw)} flavor tags and {len(area_map)}/{len(areas_raw)} areas into {DB_V6_PATH}")
    for sample in ["フルーティ", "フレッシュ", "ガス", "辛口", "スッキリ", "キレ"]:
        print(f"  {sample} => {tag_map.get(sample)}")


if __name__ == "__main__":
    main()
