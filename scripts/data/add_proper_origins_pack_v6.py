#!/usr/bin/env python3
"""Add all 47 Japanese prefectures (full + short forms), ~55 famous culinary
cities/regions/bays, and 19 major food-origin countries as `proper_origin`
(`is_proper_noun=1`) in 5 languages (en, zh-Hans, zh-Hant, ko, de) into
`culinary_menu_v6_multilang_20261204.db`.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[2]
DB_V6_PATH = ROOT / "data/processed/lexicon/culinary_menu_v6_multilang_20261204.db"
OUT_JSON = ROOT / "data/processed/lexicon/menu_proper_origins_v1.json"

PREFECTURES = [
    "北海道", "青森県", "岩手県", "宮城県", "秋田県", "山形県", "福島県",
    "茨城県", "栃木県", "群馬県", "埼玉県", "千葉県", "東京都", "神奈川県",
    "新潟県", "富山県", "石川県", "福井県", "山梨県", "長野県", "岐阜県",
    "静岡県", "愛知県", "三重県", "滋賀県", "京都府", "大阪府", "兵庫県",
    "奈良県", "和歌山県", "鳥取県", "島根県", "岡山県", "広島県", "山口県",
    "徳島県", "香川県", "愛媛県", "高知県", "福岡県", "佐賀県", "長崎県",
    "熊本県", "大分県", "宮崎県", "鹿児島県", "沖縄県",
]

CULINARY_TOWNS_REGIONS = [
    "神戸", "松阪", "近江", "米沢", "飛騨", "仙台", "前沢", "但馬", "伊万里", "阿蘇",
    "博多", "札幌", "函館", "小樽", "釧路", "羅臼", "大間", "三崎", "築地", "豊洲",
    "金沢", "能登", "氷見", "新湊", "沼津", "焼津", "清水", "明石", "淡路", "淡路島",
    "瀬戸内", "下関", "呼子", "宇和島", "土佐", "伊勢", "松島", "三陸", "日本海", "太平洋",
    "九州", "東北", "関東", "関西", "北陸", "信州", "紀州", "讃岐", "名古屋", "横浜",
    "鎌倉", "宇治", "越前", "若狭", "駿河", "駿河湾", "相模湾", "石垣島", "宮古島",
    "佐渡", "気仙沼", "八戸", "境港", "舞鶴", "勝浦", "小田原", "伊東", "熱海", "十勝", "富良野", "帯広",
]

COUNTRIES = [
    "フランス", "イタリア", "スペイン", "アメリカ", "オーストラリア", "ニュージーランド",
    "カナダ", "ノルウェー", "チリ", "アルゼンチン", "ドイツ", "スコットランド",
    "アイルランド", "イギリス", "台湾", "韓国", "タイ", "中国", "メキシコ",
]


def main() -> None:
    ds_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not ds_key:
        raise RuntimeError("DEEPSEEK_API_KEY not found in environment")
    client = OpenAI(api_key=ds_key, base_url="https://api.deepseek.com")

    # Build deduplicated list: prefectures + short prefecture stems + towns/regions + countries
    all_places: list[str] = []
    seen: set[str] = set()
    for p in PREFECTURES:
        if p not in seen:
            seen.add(p)
            all_places.append(p)
        short = p[:-1] if p.endswith(("県", "府", "都")) else p
        if short not in seen:
            seen.add(short)
            all_places.append(short)
    for p in CULINARY_TOWNS_REGIONS + COUNTRIES:
        if p not in seen:
            seen.add(p)
            all_places.append(p)

    prompt = (
        "Translate these Japanese geographic proper nouns (prefectures, famous culinary towns/regions, countries) "
        "into concise, standard geographic names in 5 languages: English (en), Mainland Simplified Chinese (zh_hans), "
        "Taiwan Traditional Chinese (zh_hant), Korean (ko), and German (de).\n"
        "Return JSON: {\"items\":[{\"jp\":\"exact input\",\"reading\":\"hiragana\","
        "\"en\":\"...\",\"zh_hans\":\"...\",\"zh_hant\":\"...\",\"ko\":\"...\",\"de\":\"...\"}]}.\n"
        "Keep names clean and concise (e.g. 滋賀->Shiga, 神戸->Kobe, 滋賀県->Shiga Pref.). Return valid JSON only.\n\nInputs:\n"
    )

    rows: list[dict[str, str]] = []
    for i in range(0, len(all_places), 65):
        chunk = all_places[i : i + 65]
        resp = client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt + json.dumps(chunk, ensure_ascii=False)}],
            temperature=0.0,
            response_format={"type": "json_object"},
            timeout=90.0,
        )
        parsed = json.loads(resp.choices[0].message.content or "{}")
        for r in parsed.get("items", []):
            jp = str(r.get("jp") or "").strip()
            if jp in seen:
                rows.append({
                    "jp": jp,
                    "reading": str(r.get("reading") or "").strip(),
                    "en": str(r.get("en") or "").strip(),
                    "zh-Hans": str(r.get("zh_hans") or "").strip(),
                    "zh-Hant": str(r.get("zh_hant") or "").strip(),
                    "ko": str(r.get("ko") or "").strip(),
                    "de": str(r.get("de") or "").strip(),
                })

    OUT_JSON.write_text(json.dumps({"schema_version": 1, "items": rows}, ensure_ascii=False, indent=2), encoding="utf-8")

    con = sqlite3.connect(str(DB_V6_PATH))
    inserted = updated = 0
    for r in rows:
        row = con.execute("SELECT term_id FROM terms WHERE canonical_jp = ?", (r["jp"],)).fetchone()
        if row is None:
            cur = con.execute(
                "INSERT INTO terms (canonical_jp, reading_hiragana, semantic_role, is_proper_noun, is_exact_dish, is_notable_specialty, source_tier, refiner_model) "
                "VALUES (?, ?, 'proper_origin', 1, 0, 0, 'curated_origin', 'deepseek-chat:origin_pack')",
                (r["jp"], r["reading"]),
            )
            tid = int(cur.lastrowid)
            inserted += 1
        else:
            tid = int(row[0])
            con.execute("UPDATE terms SET semantic_role = 'proper_origin', is_proper_noun = 1 WHERE term_id = ?", (tid,))
            updated += 1
        for lang in ("en", "zh-Hans", "zh-Hant", "ko", "de"):
            if r[lang]:
                con.execute(
                    "INSERT OR REPLACE INTO term_translations (term_id, lang, name, description) VALUES (?, ?, ?, '')",
                    (tid, lang, r[lang]),
                )
    con.commit()
    con.close()
    print(f"Saved {len(rows)} proper origins to {OUT_JSON} (inserted={inserted}, updated={updated})")


if __name__ == "__main__":
    main()
