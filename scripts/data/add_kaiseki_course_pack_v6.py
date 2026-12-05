#!/usr/bin/env python3
"""Add/refine the complete Kaiseki & traditional course-menu section family in v6 DB.

Covers all traditional Kaiseki / Ryotei / Izakaya course headings (including spelling
variants) across all 5 languages (en, zh-Hans, zh-Hant, ko, de), and fixes menu-context
translations for terms like 甘味 (Dessert, not 'Sweetness') and 食事 (Main Rice Course).
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "data/processed/lexicon/culinary_menu_v6_multilang_20261204.db"

# (canonical_jp, reading, semantic_role, {lang: (name, desc)}, aliases)
KAISEKI_FAMILY = [
    # Missing 21 + key refined Kaiseki course headings
    ("先付", "さきづけ", "course_modifier", {
        "en": ("Appetizer (Sakizuke)", "Opening small dish served at the start of a kaiseki course."),
        "zh-Hans": ("先付（开胃前菜）", "会席料理最先上的开胃小菜。"),
        "zh-Hant": ("先付（開胃前菜）", "會席料理最先上的開胃小菜。"),
        "ko": ("사키즈케(에피타이저)", "가이세키 코스 시작에 나오는 작은 전채 요리."),
        "de": ("Vorspeise (Sakizuke)", "Kleiner Auftaktgang zu Beginn eines Kaiseki-Menüs."),
    }, ["先附", "先付け"]),
    ("付け出し", "つけだし", "course_modifier", {
        "en": ("Table Appetizer (Tsukidashi)", "Small starter dish served upon seating."),
        "zh-Hans": ("餐前小菜（开胃菜）", "入座时端上的开胃小菜。"),
        "zh-Hant": ("餐前小菜（開胃菜）", "入座時端上的開胃小菜。"),
        "ko": ("기본 안주(쓰키다시)", "자리에 앉으면 나오는 작은 전채."),
        "de": ("Gruß aus der Küche (Tsukidashi)", "Kleine Vorspeise zu Beginn."),
    }, ["付出し", "突き出し", "突出し"]),
    ("八寸", "はっすん", "course_modifier", {
        "en": ("Seasonal Appetizer Platter (Hassun)", "Assorted bite-sized seasonal delicacies from sea and mountain."),
        "zh-Hans": ("八寸（时令拼盘）", "汇集山珍海味的时令前菜拼盘。"),
        "zh-Hant": ("八寸（時令拼盤）", "匯集山珍海味的時令前菜拼盤。"),
        "ko": ("핫슨(제철 전채 모둠)", "산과 바다의 제철 진미를 담은 전채 모둠."),
        "de": ("Saisonale Vorspeisenplatte (Hassun)", "Auswahl saisonaler Köstlichkeiten von Land und Meer."),
    }, []),
    ("焼八寸", "やきはっすん", "course_modifier", {
        "en": ("Grilled Seasonal Platter (Yaki-Hassun)", "Assorted grilled seasonal delicacies."),
        "zh-Hans": ("烤八寸（时令炭烤拼盘）", "时令烤物与前菜拼盘。"),
        "zh-Hant": ("烤八寸（時令炭烤拼盤）", "時令烤物與前菜拼盤。"),
        "ko": ("야키핫슨(구이 전채 모둠)", "제철 구이 요리를 곁들인 전채 모둠."),
        "de": ("Gegrillte Vorspeisenplatte (Yaki-Hassun)", "Auswahl gegrillter saisonaler Spezialitäten."),
    }, []),
    ("煮物椀", "にものわん", "course_modifier", {
        "en": ("Clear Soup Course (Nimono-wan)", "Lidded dashi broth with simmered seasonal ingredients."),
        "zh-Hans": ("煮物椀（清汤主椀）", "会席料理的核心高汤清汤。"),
        "zh-Hant": ("煮物椀（清湯主椀）", "會席料理的核心高湯清湯。"),
        "ko": ("니모노완(맑은 국 요리)", "가이세키의 중심이 되는 맑은 다시 국물 요리."),
        "de": ("Klare Suppe (Nimono-wan)", "Zentrale klare Dashi-Suppe mit saisonaler Einlage."),
    }, []),
    ("炙り物", "あぶりもの", "course_modifier", {
        "en": ("Seared Dish", "Lightly flame-seared course dish."),
        "zh-Hans": ("炙烤菜品", "表面微炙的料理。"),
        "zh-Hant": ("炙烤菜品", "表面微炙的料理。"),
        "ko": ("아부리모노(직화 구이)", "겉면을 살짝 그을린 구이 요리."),
        "de": ("Geflämmtes Gericht", "Leicht angeflämmtes Gericht."),
    }, []),
    ("燻物", "くんぶつ", "course_modifier", {
        "en": ("Smoked Dish", "Smoked delicacy course."),
        "zh-Hans": ("熏制料理", "烟熏风味菜品。"),
        "zh-Hant": ("燻製料理", "煙燻風味菜品。"),
        "ko": ("훈제 요리", "훈연하여 풍미를 낸 요리."),
        "de": ("Geräuchertes Gericht", "Geräucherte Spezialität."),
    }, ["燻し物", "いぶしもの"]),
    ("蓋物", "ふたもの", "course_modifier", {
        "en": ("Lidded Simmered Dish (Futamono)", "Warm simmered or steamed dish served in a lidded bowl."),
        "zh-Hans": ("盖物（热煮/蒸菜）", "盛于带盖器皿中的温热炖煮或蒸菜。"),
        "zh-Hant": ("蓋物（熱煮/蒸菜）", "盛於帶蓋器皿中的溫熱燉煮或蒸菜。"),
        "ko": ("후타모노(뚜껑 요리)", "뚜껑 있는 그릇에 담아내는 따뜻한 조림·찜 요리."),
        "de": ("Geschmortes im Deckelgefäß (Futamono)", "Warmes geschmortes oder gedämpftes Gericht."),
    }, ["蓋もの"]),
    ("温物", "ぬくもの", "course_modifier", {
        "en": ("Warm Dish (Nukumono)", "Hot seasonal course dish."),
        "zh-Hans": ("温物（热菜）", "温热的时令菜品。"),
        "zh-Hant": ("溫物（熱菜）", "溫熱的時令菜品。"),
        "ko": ("따뜻한 요리", "따뜻하게 제공되는 코스 요리."),
        "de": ("Warmes Gericht", "Warm serviertes Saisongericht."),
    }, []),
    ("鉢肴", "はちざかな", "course_modifier", {
        "en": ("Grilled Fish / Bowl Dish (Hachizakana)", "Main grilled or simmered dish served in a large bowl."),
        "zh-Hans": ("钵肴（烤鱼/主钵菜）", "盛于大钵中的烤鱼或主菜。"),
        "zh-Hant": ("鉢肴（烤魚/主鉢菜）", "盛於大鉢中的烤魚或主菜。"),
        "ko": ("하치자카나(구이·조림 주 요리)", "큰 그릇에 담아내는 구이·조림 요리."),
        "de": ("Hauptgericht in der Schale (Hachizakana)", "Gegrilltes oder geschmortes Gericht."),
    }, []),
    ("酢肴", "すざかな", "course_modifier", {
        "en": ("Vinegared Delicacy (Suzakana)", "Refreshing vinegared dish."),
        "zh-Hans": ("醋肴（醋拌凉菜）", "清爽开胃的醋拌菜品。"),
        "zh-Hant": ("醋肴（醋拌涼菜）", "清爽開胃的醋拌菜品。"),
        "ko": ("스자카나(초무침 안주)", "상큼하게 무친 초무침 요리."),
        "de": ("Essiggericht (Suzakana)", "Erfrischendes in Essig mariniertes Gericht."),
    }, []),
    ("中猪口", "なかちょこ", "course_modifier", {
        "en": ("Palate Cleanser (Nakachoko)", "Small refreshing soup or vinegared dish served mid-course."),
        "zh-Hans": ("中猪口（清口小菜）", "宴席中段用来清口的小份汤品或醋物。"),
        "zh-Hant": ("中豬口（清口小菜）", "宴席中段用來清口的小份湯品或醋物。"),
        "ko": ("나카초코(입가심 요리)", "코스 중간에 입가심으로 나오는 작은 요리."),
        "de": ("Zwischengang (Nakachoko)", "Kleiner erfrischender Zwischengang."),
    }, []),
    ("冷鉢", "ひやばち", "course_modifier", {
        "en": ("Chilled Dish (Hiyabachi)", "Chilled seasonal dish served in a bowl."),
        "zh-Hans": ("冷钵（冰镇凉菜）", "冰凉清爽的时令凉菜。"),
        "zh-Hant": ("冷鉢（冰鎮涼菜）", "冰涼清爽的時令涼菜。"),
        "ko": ("히야바치(차가운 요리)", "차갑게 식혀 내는 제철 요리."),
        "de": ("Kaltes Gericht (Hiyabachi)", "Gekühltes Saisongericht."),
    }, []),
    ("替り鉢", "かわりばち", "course_modifier", {
        "en": ("Chef's Specialty Course (Kawaribachi)", "Creative seasonal dish changing with the menu."),
        "zh-Hans": ("替钵（主厨特选菜）", "主厨创意时令料理。"),
        "zh-Hant": ("替鉢（主廚特選菜）", "主廚創意時令料理。"),
        "ko": ("가와리바치(셰프 특선 요리)", "셰프가 계절에 맞춰 바꾸어 내는 특선 요리."),
        "de": ("Spezialgang des Küchenchefs (Kawaribachi)", "Kreative saisonale Spezialität."),
    }, ["替鉢", "変わり鉢", "変り鉢"]),
    ("強肴", "しいざかな", "course_modifier", {
        "en": ("Hearty Main Course (Shiizakana)", "Substantial meat, fish, or hotpot dish served alongside drinks."),
        "zh-Hans": ("强肴（主菜）", "会席料理中分量扎实的主菜（肉类、鱼类或锅物）。"),
        "zh-Hant": ("強肴（主菜）", "會席料理中份量紮實的主菜（肉類、魚類或鍋物）。"),
        "ko": ("시이자카나(메인 요리)", "가이세키 코스의 든든한 메인 요리."),
        "de": ("Herzhafter Hauptgang (Shiizakana)", "Kräftiger Hauptgang im Kaiseki-Menü."),
    }, []),
    ("食事", "しょくじ", "course_modifier", {
        "en": ("Main Rice / Noodle Course", "Rice, soup, and pickles served near the end of a course."),
        "zh-Hans": ("食事（主食）", "套餐后段的米饭、汤与酱菜。"),
        "zh-Hant": ("食事（主食）", "套餐後段的米飯、湯與醬菜。"),
        "ko": ("식사(밥·면 코스)", "코스 후반에 나오는 밥·국·절임."),
        "de": ("Reis- / Nudelgang", "Reis, Suppe und Eingelegtes gegen Ende des Menüs."),
    }, []),
    ("甘味", "かんみ", "course_modifier", {
        "en": ("Dessert / Sweets", "Japanese sweets or dessert served at the end of the meal."),
        "zh-Hans": ("甘味（甜点）", "餐后日式甜点或水果。"),
        "zh-Hant": ("甘味（甜點）", "餐後日式甜點或水果。"),
        "ko": ("디저트(감미)", "식사 끝에 나오는 일본식 디저트."),
        "de": ("Dessert / Süßspeise", "Japanisches Dessert zum Abschluss."),
    }, ["甘味物"]),
    ("食後のデザート", "しょくごのでざーと", "course_modifier", {
        "en": ("After-Meal Dessert", ""),
        "zh-Hans": ("餐后甜点", ""),
        "zh-Hant": ("餐後甜點", ""),
        "ko": ("식후 디저트", ""),
        "de": ("Dessert nach dem Essen", ""),
    }, []),
    ("お薄", "おうす", "dish", {
        "en": ("Light Matcha Tea (Ousu)", "Whisked thin matcha green tea served after sweets."),
        "zh-Hans": ("薄茶（抹茶）", "餐后配和果子饮用的现点抹茶。"),
        "zh-Hant": ("薄茶（抹茶）", "餐後配和菓子飲用的現點抹茶。"),
        "ko": ("말차(우스차)", "다과와 함께 내는 부드러운 말차."),
        "de": ("Leichter Matcha-Tee (Ousu)", "Frisch geschlagener leichter Matcha."),
    }, []),
    ("御飲み物", "おのみもの", "meta_phrase", {
        "en": ("Beverages / Drinks", ""),
        "zh-Hans": ("饮品", ""),
        "zh-Hant": ("飲品", ""),
        "ko": ("음료", ""),
        "de": ("Getränke", ""),
    }, []),
]


def main() -> None:
    con = sqlite3.connect(DB_PATH)
    added = 0
    updated = 0
    aliases_added = 0
    try:
        for jp, reading, role, langs, aliases in KAISEKI_FAMILY:
            row = con.execute(
                "SELECT term_id FROM terms WHERE canonical_jp = ?1", (jp,)
            ).fetchone()
            if row is None:
                cur = con.execute(
                    """
                    INSERT INTO terms (
                        canonical_jp, reading_hiragana, semantic_role,
                        is_proper_noun, is_exact_dish, is_notable_specialty,
                        region, season, ingredient_cues_json, components_json,
                        source_tier, refiner_model
                    ) VALUES (?, ?, ?, 0, 0, 0, '', '', '[]', ?, 'curated_kaiseki_v6', 'manual_audit')
                    """,
                    (jp, reading, role, json.dumps([jp], ensure_ascii=False)),
                )
                term_id = cur.lastrowid
                added += 1
            else:
                term_id = row[0]
                con.execute(
                    "UPDATE terms SET reading_hiragana = ?, semantic_role = ? WHERE term_id = ?",
                    (reading, role, term_id),
                )
                updated += 1

            for lang, (name, desc) in langs.items():
                con.execute(
                    """
                    INSERT INTO term_translations (term_id, lang, name, description)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(term_id, lang) DO UPDATE SET
                        name = excluded.name,
                        description = CASE WHEN excluded.description != '' THEN excluded.description ELSE term_translations.description END
                    """,
                    (term_id, lang, name, desc),
                )

            for alias in aliases:
                exists_term = con.execute(
                    "SELECT term_id FROM terms WHERE canonical_jp = ?1", (alias,)
                ).fetchone()
                if exists_term is None:
                    con.execute(
                        """
                        INSERT OR IGNORE INTO term_aliases (alias_jp, term_id, alias_source)
                        VALUES (?, ?, 'kaiseki_course_pack')
                        """,
                        (alias, term_id),
                    )
                    aliases_added += 1

        con.commit()
    finally:
        con.close()

    print(f"Kaiseki course pack applied: added={added}, updated={updated}, aliases={aliases_added}")


if __name__ == "__main__":
    main()
