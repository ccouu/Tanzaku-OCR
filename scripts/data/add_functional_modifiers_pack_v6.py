#!/usr/bin/env python3
"""Generate (via DeepSeek) and insert a curated ~100-term closed-class Japanese
menu functional modifier / limiter / customization adverb / UI pack in 5 languages
(en, zh-Hans, zh-Hant, ko, de) into `culinary_menu_v6_multilang_20261204.db`.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[2]
DB_V6_PATH = ROOT / "data/processed/lexicon/culinary_menu_v6_multilang_20261204.db"
OUT_JSON = ROOT / "data/processed/lexicon/menu_functional_modifiers_v1.json"

CLOSED_CLASS_TERMS: list[tuple[str, str]] = [
    # 1. Limiters & bounds
    ("だけ", "meta_phrase"),
    ("のみ", "meta_phrase"),
    ("今だけ", "qualifier"),
    ("平日のみ", "qualifier"),
    ("ランチのみ", "qualifier"),
    ("まで", "meta_phrase"),
    ("迄", "meta_phrase"),
    ("から", "meta_phrase"),
    ("以降", "meta_phrase"),
    ("以前", "meta_phrase"),
    ("以上", "meta_phrase"),
    ("以下", "meta_phrase"),
    ("以内", "meta_phrase"),
    ("未満", "meta_phrase"),
    ("など", "meta_phrase"),
    ("等", "meta_phrase"),
    ("ずつ", "meta_phrase"),
    ("ごと", "meta_phrase"),
    # 2. Customization & dietary
    ("抜き", "qualifier"),
    ("ぬき", "qualifier"),
    ("なし", "qualifier"),
    ("無し", "qualifier"),
    ("有り", "qualifier"),
    ("増し", "qualifier"),
    ("まし", "qualifier"),
    ("多め", "qualifier"),
    ("少なめ", "qualifier"),
    ("濃いめ", "qualifier"),
    ("薄め", "qualifier"),
    ("硬め", "qualifier"),
    ("かため", "qualifier"),
    ("柔らかめ", "qualifier"),
    ("やわめ", "qualifier"),
    ("別添え", "qualifier"),
    ("別皿", "qualifier"),
    ("お好みで", "meta_phrase"),
    ("選べる", "qualifier"),
    ("選べます", "meta_phrase"),
    ("変更可能", "meta_notice"),
    ("変更できます", "meta_notice"),
    # 3. Degree & texture adverbs
    ("少し", "qualifier"),
    ("ちょっと", "qualifier"),
    ("たっぷり", "qualifier"),
    ("じっくり", "qualifier"),
    ("しっかり", "qualifier"),
    ("さらに", "qualifier"),
    ("更に", "qualifier"),
    ("もっと", "qualifier"),
    ("約", "qualifier"),
    ("およそ", "qualifier"),
    ("主に", "qualifier"),
    ("おもに", "qualifier"),
    ("特に", "qualifier"),
    ("ほぼ", "qualifier"),
    ("あっさり", "qualifier"),
    ("こってり", "qualifier"),
    ("さっぱり", "qualifier"),
    ("やわらか", "qualifier"),
    ("こだわり", "qualifier"),
    ("自慢", "qualifier"),
    ("一緒に", "meta_phrase"),
    ("是非", "meta_phrase"),
    ("ぜひ", "meta_phrase"),
    ("必ず", "meta_phrase"),
    # 4. Time & availability
    ("今", "qualifier"),
    ("今日", "qualifier"),
    ("毎日", "qualifier"),
    ("終日", "qualifier"),
    ("平日", "qualifier"),
    ("土日", "qualifier"),
    ("土日祝", "qualifier"),
    ("祝日", "qualifier"),
    ("昼", "qualifier"),
    ("夜", "qualifier"),
    ("朝", "qualifier"),
    ("期間限定", "qualifier"),
    ("数量限定", "qualifier"),
    ("季節限定", "qualifier"),
    ("売り切れ御免", "meta_notice"),
    ("売り切れゴメン", "meta_notice"),
    ("売切れ御免", "meta_notice"),
    # 5. Tablet UI & polite menu boilerplate
    ("注文", "meta_notice"),
    ("ご注文", "meta_notice"),
    ("注文履歴", "meta_notice"),
    ("履歴", "meta_notice"),
    ("営業時間", "meta_notice"),
    ("時間", "meta_notice"),
    ("ご予約", "meta_notice"),
    ("予約", "meta_notice"),
    ("店員", "meta_notice"),
    ("スタッフ", "meta_notice"),
    ("お持ち帰り", "meta_notice"),
    ("店内", "meta_notice"),
    ("別紙", "meta_notice"),
    ("別途", "meta_notice"),
    ("ご案内", "meta_notice"),
    ("お尋ねください", "meta_notice"),
    ("お召し上がりください", "meta_notice"),
    ("ご用意しております", "meta_notice"),
    ("入ってます", "meta_phrase"),
    ("入っています", "meta_phrase"),
    ("使っています", "meta_phrase"),
    ("使用しています", "meta_phrase"),
    ("付きます", "meta_phrase"),
    ("付いてます", "meta_phrase"),
    ("できます", "meta_phrase"),
    ("出来ます", "meta_phrase"),
    ("県産", "proper_origin"),
    ("産", "proper_origin"),
]


def main() -> None:
    ds_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not ds_key:
        raise RuntimeError("DEEPSEEK_API_KEY not found in environment")
    client = OpenAI(api_key=ds_key, base_url="https://api.deepseek.com")

    prompt = (
        "Translate these closed-class Japanese restaurant menu functional modifiers, limiters, "
        "customization adverbs, and tablet UI labels into concise menu-friendly labels in 5 languages: "
        "English (en), Mainland Simplified Chinese (zh_hans), Taiwan Traditional Chinese (zh_hant), "
        "Korean (ko), and German (de).\n"
        "Return JSON: {\"items\":[{\"jp\":\"exact input\",\"reading\":\"hiragana\","
        "\"en\":\"...\",\"zh_hans\":\"...\",\"zh_hant\":\"...\",\"ko\":\"...\",\"de\":\"...\"}]}.\n"
        "Keep every translation very concise (1-3 words). Return valid JSON only.\n\nInputs:\n"
    )

    all_rows: list[dict[str, str]] = []
    role_by_jp = dict(CLOSED_CLASS_TERMS)
    jp_list = [t for t, _ in CLOSED_CLASS_TERMS]

    for i in range(0, len(jp_list), 55):
        chunk = jp_list[i : i + 55]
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
            if jp in role_by_jp:
                all_rows.append({
                    "jp": jp,
                    "reading": str(r.get("reading") or "").strip(),
                    "role": role_by_jp[jp],
                    "en": str(r.get("en") or "").strip(),
                    "zh-Hans": str(r.get("zh_hans") or "").strip(),
                    "zh-Hant": str(r.get("zh_hant") or "").strip(),
                    "ko": str(r.get("ko") or "").strip(),
                    "de": str(r.get("de") or "").strip(),
                })

    OUT_JSON.write_text(json.dumps({"schema_version": 1, "items": all_rows}, ensure_ascii=False, indent=2), encoding="utf-8")

    con = sqlite3.connect(str(DB_V6_PATH))
    inserted = updated = 0
    for r in all_rows:
        row = con.execute("SELECT term_id FROM terms WHERE canonical_jp = ?", (r["jp"],)).fetchone()
        if row is None:
            cur = con.execute(
                "INSERT INTO terms (canonical_jp, reading_hiragana, semantic_role, is_proper_noun, is_exact_dish, is_notable_specialty, source_tier, refiner_model) "
                "VALUES (?, ?, ?, ?, 0, 0, 'curated_functional', 'deepseek-chat:functional_pack')",
                (r["jp"], r["reading"], r["role"], 1 if r["role"] == "proper_origin" else 0),
            )
            tid = int(cur.lastrowid)
            inserted += 1
        else:
            tid = int(row[0])
            updated += 1
        for lang in ("en", "zh-Hans", "zh-Hant", "ko", "de"):
            if r[lang]:
                con.execute(
                    "INSERT OR REPLACE INTO term_translations (term_id, lang, name, description) VALUES (?, ?, ?, '')",
                    (tid, lang, r[lang]),
                )
    con.commit()
    con.close()
    print(f"Saved {len(all_rows)} functional modifiers to {OUT_JSON} (inserted={inserted}, updated={updated})")


if __name__ == "__main__":
    main()
