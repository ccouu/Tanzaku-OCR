"""Patch culinary_menu.db and lexicon_index with:
1. `fish_profiles` schema + curated Japanese market/regional fish seeds (enrichment_status='placeholder')
2. Missing offal / yakitori / seafood-organ kanji/kana terms (肝, 漁師焼き, etc.)
3. Generalize `中落ち` gloss to "meat off the bone (nakaochi)" (not hardcoded to tuna).
"""
from __future__ import annotations

import gzip
import hashlib
import json
import shutil
import sqlite3
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC_ARCHIVE = ROOT / "outputs/deployment/l5_v04a_v1140_fastbatch_ipa/l5_v04a_v1140_stage4_assets.tar.gz"
OUT_DIR = ROOT / "data/processed/lexicon"
OUT_DB = OUT_DIR / "culinary_menu_v6_fish_offal.db"
OUT_LEX = OUT_DIR / "lexicon_index_v6_fish_offal.json.gz"

# (canonical_jp, reading_hiragana, name_en, aliases_list)
FISH_SEEDS: list[tuple[str, str, str, list[str]]] = [
    ("オジサン", "おじさん", "Goatfish (Ojisan)", ["おじさん", "ヒメジ"]),
    ("グルクン", "ぐるくん", "Double-lined fusilier (Gurukun)", ["ぐるくん", "タカサゴ"]),
    ("ミーバイ", "みーばい", "Okinawan grouper (Mibai)", ["みーばい", "ヤイトハタ"]),
    ("ノドグロ", "のどぐろ", "Blackthroat seaperch (Nodoguro)", ["のどぐろ", "アカムツ", "赤むつ"]),
    ("メヒカリ", "めひかり", "Greeneye fish (Mehikari)", ["めひかり", "アオメエソ"]),
    ("ゲンゲ", "げんげ", "Japanese eelpout (Genge)", ["げんげ", "幻魚"]),
    ("ホウボウ", "ほうぼう", "Bluefin searobin (Hobo)", ["ほうぼう", "魴鮄"]),
    ("マトウダイ", "まとうだい", "John Dory (Matodai)", ["まとうだい", "的鯛"]),
    ("イサキ", "いさき", "Chicken grunt (Isaki)", ["いさき", "伊佐木"]),
    ("メイチダイ", "めいちだい", "Nakedhead large-eye bream (Meichidai)", ["めいちだい"]),
    ("ハタハタ", "はたはた", "Japanese sandfish (Hatahata)", ["はたはた", "鰰"]),
    ("カサゴ", "かさご", "Marbled rockfish (Kasago)", ["かさご", "アラカブ", "ガシラ"]),
    ("メバル", "めばる", "Japanese rockfish (Mebaru)", ["めばる", "眼張"]),
    ("アイナメ", "あいなめ", "Fat greenling (Ainame)", ["あいなめ", "鮎並"]),
    ("カワハギ", "かわはぎ", "Thread-sail filefish (Kawahagi)", ["かわはぎ", "皮剥"]),
    ("ウマヅラハギ", "うまづらはぎ", "Black scraper filefish", ["うまづらはぎ"]),
    ("キンメダイ", "きんめだい", "Splendid alfonsino (Kinmedai)", ["きんめだい", "金目鯛", "金目"]),
    ("クエ", "くえ", "Longtooth grouper (Kue)", ["くえ", "九絵", "アラ"]),
    ("クロムツ", "くろむつ", "Japanese bluefish (Kuromutsu)", ["くろむつ", "黒むつ"]),
    ("メダイ", "めだい", "Japanese butterfish (Medai)", ["めだい", "目鯛"]),
    ("ヒラメ", "ひらめ", "Olive flounder (Hirame)", ["ひらめ", "平目", "鮃"]),
    ("カレイ", "かれい", "Righteye flounder (Karei)", ["かれい", "鰈"]),
    ("マダイ", "まだい", "Red sea bream (Madai)", ["まだい", "真鯛", "鯛"]),
    ("カンパチ", "かんぱち", "Greater amberjack (Kanpachi)", ["かんぱち", "勘八", "ネリゴ"]),
    ("シマアジ", "しまあじ", "Striped jack (Shima-aji)", ["しまあじ", "縞鯵"]),
    ("サワラ", "さわら", "Japanese Spanish mackerel (Sawara)", ["さわら", "鰆"]),
    ("サンマ", "さんま", "Pacific saury (Sanma)", ["さんま", "秋刀魚"]),
    ("カツオ", "かつお", "Skipjack tuna / Bonito (Katsuo)", ["かつお", "鰹"]),
    ("アジ", "あじ", "Japanese horse mackerel (Aji)", ["あじ", "鯵", "真鯵"]),
    ("サバ", "さば", "Chub mackerel (Saba)", ["さば", "鯖", "真鯖"]),
    ("イワシ", "いわし", "Japanese sardine (Iwashi)", ["いわし", "鰯", "真鰯"]),
    ("タチウオ", "たちうお", "Largehead hairtail (Tachiuo)", ["たちうお", "太刀魚"]),
    ("アンコウ", "あんこう", "Monkfish (Anko)", ["あんこう", "鮟鱇"]),
    ("フグ", "ふぐ", "Pufferfish (Fugu)", ["ふぐ", "河豚", "とらふぐ"]),
    ("ハモ", "はも", "Daggertooth pike conger (Hamo)", ["はも", "鱧"]),
    ("ウナギ", "うなぎ", "Freshwater eel (Unagi)", ["うなぎ", "鰻"]),
    ("アナゴ", "あなご", "Conger eel (Anago)", ["あなご", "穴子"]),
    ("キンキ", "きんき", "Broadbanded thornyhead (Kinki)", ["きんき", "キチジ", "吉次"]),
    ("ホッケ", "ほっけ", "Okhotsk atka mackerel (Hokke)", ["ほっけ", "𩸽"]),
    ("ニシン", "にしん", "Pacific herring (Nishin)", ["にしん", "鰊"]),
    ("コハダ", "こはだ", "Gizzard shad (Kohada)", ["こはだ", "小肌"]),
    ("キス", "きす", "Japanese whiting (Kisu)", ["きす", "鱚", "シロギス"]),
    ("コチ", "こち", "Flathead fish (Kochi)", ["こち", "マゴチ", "真鯒"]),
    ("スズキ", "すずき", "Japanese sea bass (Suzuki)", ["すずき", "鱸", "セイゴ", "フッコ"]),
    ("ブリ", "ぶり", "Japanese amberjack / Yellowtail (Buri)", ["ぶり", "鰤", "ハマチ", "ワラサ", "イナダ"]),
    ("サヨリ", "さより", "Japanese halfbeak (Sayori)", ["さより", "細魚"]),
    ("キビナゴ", "きびなご", "Silver-stripe round herring (Kibinago)", ["きびなご"]),
    ("シシャモ", "ししゃも", "Japanese smelt (Shishamo)", ["ししゃも", "柳葉魚"]),
    ("アユ", "あゆ", "Sweetfish (Ayu)", ["あゆ", "鮎"]),
    ("ヤマメ", "やまめ", "Cherry salmon (Yamame)", ["やまめ", "山女魚"]),
    ("イワナ", "いわな", "Japanese char (Iwana)", ["いわな", "岩魚"]),
    ("タラ", "たら", "Pacific cod (Tara)", ["たら", "鱈", "真鱈"]),
    ("カマス", "かます", "Japanese barracuda (Kamasu)", ["かます", "梭子魚"]),
    ("ボラ", "ぼら", "Flathead grey mullet (Bora)", ["ぼら", "鯔"]),
    ("イシダイ", "いしだい", "Striped beakfish (Ishidai)", ["いしだい", "石鯛"]),
    ("イシガキダイ", "いしがきだい", "Spotted knifejaw (Ishigakidai)", ["いしがきだい", "石垣鯛"]),
    ("ブダイ", "ぶだい", "Parrotfish (Budai)", ["ぶだい", "イラブチャー"]),
    ("タカベ", "たかべ", "Yellowstriped butterfish (Takabe)", ["たかべ"]),
    ("トビウオ", "とびうお", "Flying fish (Tobiuo)", ["とびうお", "アゴ", "飛魚"]),
    ("ソイ", "そい", "Black rockfish (Soi)", ["そい", "クロソイ"]),
    ("メヌケ", "めぬけ", "Rockfish (Menuke)", ["めぬけ", "アコウダイ"]),
    ("オコゼ", "おこぜ", "Stonefish / Devil stinger (Okoze)", ["おこぜ", "虎魚"]),
    ("ヤガラ", "やがら", "Cornetfish (Yagara)", ["やがら", "赤ヤガラ"]),
    ("ウツボ", "うつぼ", "Moray eel (Utsubo)", ["うつぼ", "鱓"]),
    ("カスベ", "かすべ", "Skate wing (Kasube)", ["かすべ", "エイヒレ"]),
    ("クジラ", "くじら", "Whale meat (Kujira)", ["くじら", "鯨"]),
]

# (canonical_jp, reading_hiragana, semantic_role, name_en)
OFFAL_AND_FIX_TERMS: list[tuple[str, str, str, str]] = [
    ("肝", "きも", "ingredient", "liver"),
    ("漁師焼き", "りょうしやき", "preparation", "Fisherman-style grilled"),
    ("こころ", "こころ", "ingredient", "chicken heart"),
    ("ココロ", "こころ", "ingredient", "chicken heart"),
    ("ずり", "ずり", "ingredient", "chicken gizzard"),
    ("ズリ", "ずり", "ingredient", "chicken gizzard"),
    ("砂ずり", "すなずり", "ingredient", "chicken gizzard"),
    ("ハツモト", "はつもと", "ingredient", "chicken heart aorta (hatsumoto)"),
    ("こころのこり", "こころのこり", "ingredient", "chicken heart aorta"),
    ("せせり", "せせり", "ingredient", "chicken neck meat"),
    ("セセリ", "せせり", "ingredient", "chicken neck meat"),
    ("ぼんじり", "ぼんじり", "ingredient", "chicken tail"),
    ("ボンジリ", "ぼんじり", "ingredient", "chicken tail"),
    ("やげん", "やげん", "ingredient", "chicken breast cartilage (yagen)"),
    ("ヤゲン", "やげん", "ingredient", "chicken breast cartilage (yagen)"),
    ("やげん軟骨", "やげんなんこつ", "ingredient", "chicken breast cartilage"),
    ("シロ", "しろ", "ingredient", "pork intestine (shiro)"),
    ("シロコロ", "しろころ", "ingredient", "plump pork intestine (shirokoro)"),
    ("テッポウ", "てっぽう", "ingredient", "pork rectum (teppou)"),
    ("ガツ", "がつ", "ingredient", "pork stomach (gatsu)"),
    ("コブクロ", "こぶくろ", "ingredient", "pork uterus (kobukuro)"),
    ("ウルテ", "うるて", "ingredient", "beef trachea cartilage (urute)"),
    ("フワ", "ふわ", "ingredient", "beef lung (fuwa)"),
    ("マメ", "まめ", "ingredient", "beef/pork kidney (mame)"),
    ("チレ", "ちれ", "ingredient", "pork/beef spleen (chire)"),
    ("のどぶえ", "のどぶえ", "ingredient", "pork throat cartilage (nodobue)"),
    ("ノドブエ", "のどぶえ", "ingredient", "pork throat cartilage (nodobue)"),
    ("白レバー", "しろればー", "ingredient", "rich fatty chicken liver (white liver)"),
    ("背肝", "せぎも", "ingredient", "chicken kidney (segimo)"),
    ("カワハギ肝", "かわはぎきも", "ingredient", "filefish liver"),
    ("ワタ", "わた", "ingredient", "fish/squid innards (wata)"),
    ("ゴロ", "ごろ", "ingredient", "squid liver/innards (goro)"),
    ("イカゴロ", "いかごろ", "ingredient", "squid liver/innards"),
    ("内子", "うちこ", "ingredient", "crab inner roe (uchiko)"),
    ("外子", "そとこ", "ingredient", "crab outer roe (sotoko)"),
    ("真子", "まこ", "ingredient", "fish roe (mako)"),
    ("カラスミ", "からすみ", "ingredient", "cured mullet roe (karasumi)"),
    ("からすみ", "からすみ", "ingredient", "cured mullet roe (karasumi)"),
    ("このわた", "このわた", "ingredient", "salted sea cucumber innards (konowata)"),
    ("コノワタ", "このわた", "ingredient", "salted sea cucumber innards (konowata)"),
    ("へしこ", "へしこ", "dish", "rice-bran cured mackerel (heshiko)"),
    ("アカセン", "あかせん", "ingredient", "beef fourth stomach (akasen)"),
    ("ツラミ", "つらみ", "ingredient", "beef cheek (tsurami)"),
    ("カシラ", "かしら", "ingredient", "pork temple/cheek meat (kashira)"),
    ("コリコリ", "こりこり", "ingredient", "beef aorta (korikori)"),
    ("ミミガー", "みみがー", "dish", "Okinawan pork ear (mimiga)"),
    ("チラガー", "ちらがー", "dish", "Okinawan pork face skin (chiraga)"),
    ("蟹カマ", "かにかま", "ingredient", "imitation crab stick"),
    ("蟹かま", "かにかま", "ingredient", "imitation crab stick"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Extract base DB and lexicon from the verified v1.14.0+ assets archive
    with tarfile.open(SRC_ARCHIVE, "r:gz") as tf:
        with tf.extractfile("culinary_menu.db") as src_f, OUT_DB.open("wb") as dst_f:
            shutil.copyfileobj(src_f, dst_f)
        with tf.extractfile("lexicon_index_v3_22112026.json.gz") as src_f:
            lex_data = json.loads(gzip.decompress(src_f.read()).decode("utf-8"))

    con = sqlite3.connect(str(OUT_DB))
    cur = con.cursor()

    # 1. Create fish_profiles table (placeholder ready for Gemini batch enrichment)
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS fish_profiles (
            fish_id INTEGER PRIMARY KEY AUTOINCREMENT,
            canonical_jp TEXT NOT NULL UNIQUE,
            reading_hiragana TEXT NOT NULL DEFAULT '',
            aliases_json TEXT NOT NULL DEFAULT '[]',
            name_en TEXT NOT NULL DEFAULT '',
            season TEXT NOT NULL DEFAULT '',
            taste_texture TEXT NOT NULL DEFAULT '',
            origin_regions TEXT NOT NULL DEFAULT '',
            best_served TEXT NOT NULL DEFAULT '',
            enrichment_status TEXT NOT NULL DEFAULT 'placeholder'
        )
        """
    )
    cur.execute("CREATE INDEX IF NOT EXISTS idx_fish_profiles_jp ON fish_profiles(canonical_jp)")

    def upsert_term(jp: str, reading: str, role: str, name_en: str) -> bool:
        row = cur.execute("SELECT term_id FROM terms WHERE canonical_jp = ?", (jp,)).fetchone()
        if row is None:
            cur.execute(
                """
                INSERT INTO terms (canonical_jp, reading_hiragana, semantic_role, is_proper_noun, is_exact_dish, is_notable_specialty, region, season, ingredient_cues_json, components_json, source_tier, refiner_model)
                VALUES (?, ?, ?, 0, ?, 0, '', '', '[]', '[]', 'curated_v1153', 'manual_fish_offal_patch')
                """,
                (jp, reading, role, 1 if role == "dish" else 0),
            )
            tid = cur.lastrowid
            cur.execute(
                """
                INSERT OR REPLACE INTO term_translations (term_id, lang, name, description)
                VALUES (?, 'en', ?, '')
                """,
                (tid, name_en),
            )
            return True
        else:
            tid = row[0]
            en_row = cur.execute(
                "SELECT name FROM term_translations WHERE term_id = ? AND lang = 'en'", (tid,)
            ).fetchone()
            if en_row is None or not (en_row[0] or "").strip():
                cur.execute(
                    """
                    INSERT OR REPLACE INTO term_translations (term_id, lang, name, description)
                    VALUES (?, 'en', ?, '')
                    """,
                    (tid, name_en),
                )
            return False

    added_terms: list[str] = []

    # 2. Seed fish_profiles + ensure every fish & alias is in terms + lexicon
    fish_inserted = 0
    for jp, reading, name_en, aliases in FISH_SEEDS:
        cur.execute(
            """
            INSERT OR IGNORE INTO fish_profiles
                (canonical_jp, reading_hiragana, aliases_json, name_en, enrichment_status)
            VALUES (?, ?, ?, ?, 'placeholder')
            """,
            (jp, reading, json.dumps(aliases, ensure_ascii=False), name_en),
        )
        fish_inserted += cur.rowcount
        if upsert_term(jp, reading, "ingredient", name_en):
            added_terms.append(jp)
        for alias in aliases:
            if upsert_term(alias, reading, "ingredient", name_en):
                added_terms.append(alias)

    # 3. Seed missing offal / yakitori / seafood-organ terms
    for jp, reading, role, name_en in OFFAL_AND_FIX_TERMS:
        if upsert_term(jp, reading, role, name_en):
            added_terms.append(jp)

    # 4. Generalize `中落ち` gloss (don't hardcode "tuna" when dish is 鮮魚)
    cur.execute(
        """
        UPDATE term_translations
        SET name = 'meat off the bone (nakaochi)'
        WHERE lang = 'en' AND term_id IN (SELECT term_id FROM terms WHERE canonical_jp = '中落ち')
        """
    )

    con.commit()
    con.close()

    # 5. Add any newly inserted terms to lexicon_index_v3_22112026.json.gz
    entries_key = "entries" if "entries" in lex_data else "terms"
    entries = lex_data[entries_key]
    existing = {
        e.get("canonical_term") or e.get("display_term")
        for e in entries
        if isinstance(e, dict)
    }
    lex_added = 0
    for term in sorted(set(added_terms)):
        if term not in existing:
            entries.append({"canonical_term": term, "display_term": term, "categories": ["seafood_or_offal"]})
            existing.add(term)
            lex_added += 1

    with gzip.open(OUT_LEX, "wt", encoding="utf-8", compresslevel=6) as gz:
        json.dump(lex_data, gz, ensure_ascii=False)

    print(f"fish_profiles seeded: {fish_inserted} (total FISH_SEEDS={len(FISH_SEEDS)})")
    print(f"new terms inserted into DB: {len(added_terms)} | new lexicon entries: {lex_added}")
    print(f"OUT_DB : {OUT_DB} (sha256={sha256_file(OUT_DB)})")
    print(f"OUT_LEX: {OUT_LEX} (sha256={sha256_file(OUT_LEX)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
