"""Conservative Gemini-assisted cleanup for JMdict food terms and scraped HotPepper menu titles."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import time
import requests

from src.recognition.char_lm_beam import clean_hotpepper_title

PROMPT_JMDICT = (
    "You are a very conservative Japanese restaurant menu lexicographer.\n"
    "Given a JSON list of Japanese terms from JMdict, return ONLY terms that almost certainly would NEVER appear on a restaurant, izakaya, cafe, ramen, sushi, or bar menu.\n"
    "IMPORTANT — KEEP (do NOT drop):\n"
    "- ALL seafood, shellfish, fish, meat, poultry, vegetables, beans, meals, and ingredients — even rare or traditional ones (e.g. あこや貝, 雉, 隠元豆, あわせ味噌, あさ飯).\n"
    "- ALL dishes, drinks, desserts, cooking methods, flavors, sizes, counters/units (e.g. 3枚, 1杯), prices, and dining rules (e.g. 1ドリンク制).\n"
    "DROP ONLY:\n"
    "- General-life idioms/proverbs/figures of speech (e.g. 100歩譲って, 隣の糂粏味噌, 雉も鳴かずば撃たれまい).\n"
    "- Biology/chemistry/medical acronyms or clinical terms (e.g. ADH, C3植物, PFAS, 集団食中毒, 隠れ肥満).\n"
    "- Non-food slang, vehicles, or unrelated words (e.g. P活, 8ナンバー, 3秒ルール, 20世紀, あぜ道, あだ花).\n"
    "Return valid JSON: {\"drop\": [\"exact_term_1\", ...]}. Only include exact strings from the input list."
)

PROMPT_HP = (
    "You are cleaning scraped Japanese restaurant menu titles from HotPepper Gourmet for an OCR menu-line language model.\n"
    "Given a JSON list of menu titles, return ONLY pure web-booking/calendar/website-UI boilerplate that does NOT resemble a real printed menu line.\n"
    "IMPORTANT — KEEP (do NOT drop):\n"
    "- ALL dish names, drink names, sake/shochu/wine brands, set meals, courses, and ramen/salad/dessert items.\n"
    "- ALL price/add-on/time-limit/duration/happy-hour patterns that also appear on printed menus (e.g. +400円(税込)で生ビールに変更できます。, 120分, 11:30~14:00 1,320円(税込), 120分飲み放題, 1+1セット).\n"
    "DROP ONLY:\n"
    "- Web reservation/seat-only booking notices (e.g. お席のみのご予約, *まずはお席のみのご予約*, (16時以降のご予約はこちらから)お席のみのご予約, ネット予約限定).\n"
    "- Calendar-only date labels (e.g. 11月30日まで, 11・12月 平日, 11月金曜日, 12月).\n"
    "- Pure punctuation ('+', '-') or equipment how-to notices (e.g. 0秒レモンサワーの操作方法).\n"
    "Return valid JSON: {\"drop\": [\"exact_title_1\", ...]}. Only include exact strings from the input list."
)


def classify_batch(batch: list[str], api_key: str, system_prompt: str, model: str = "gemini-4-argon") -> set[str]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"parts": [{"text": json.dumps(batch, ensure_ascii=False)}]}],
        "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
    }
    for attempt in range(4):
        try:
            r = requests.post(url, json=payload, timeout=90)
            if r.status_code in (429, 500, 503):
                time.sleep(2.0 * (attempt + 1))
                continue
            r.raise_for_status()
            txt = r.json()["candidates"][0]["content"]["parts"][0]["text"]
            obj = json.loads(txt)
            batch_set = set(batch)
            return {str(t) for t in obj.get("drop", []) if str(t) in batch_set}
        except Exception as exc:
            if attempt == 3:
                print(f"BATCH_ERR ({len(batch)} items): {exc}", flush=True)
                return set()
            time.sleep(1.5 * (attempt + 1))
    return set()


def run_parallel_filter(
    items: list[str],
    api_key: str,
    system_prompt: str,
    model: str = "gemini-4-argon",
    batch_size: int = 120,
    workers: int = 10,
    label: str = "items",
) -> tuple[list[str], list[str]]:
    batches = [items[i : i + batch_size] for i in range(0, len(items), batch_size)]
    drop_set: set[str] = set()
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(classify_batch, b, api_key, system_prompt, model) for b in batches]
        for fut in as_completed(futs):
            drop_set.update(fut.result())
            done += 1
            if done % 20 == 0 or done == len(batches):
                print(f"[{label}] {done}/{len(batches)} batches | dropped_so_far={len(drop_set)}", flush=True)

    kept = [t for t in items if t not in drop_set]
    dropped = [t for t in items if t in drop_set]
    return kept, dropped


def clean_lexicon_and_hotpepper(
    lex_path: Path,
    hotpepper_jsonl: Path,
    out_dir: Path,
    model: str = "gemini-4-argon",
    workers: int = 10,
) -> dict:
    api_key = os.environ["GEMINI_API_KEY"]
    out_dir.mkdir(parents=True, exist_ok=True)

    lex = json.loads(lex_path.read_text(encoding="utf-8"))
    jmdict_terms = [x["term"] for x in lex.get("db_terms", []) if x.get("category") == "jmdict_food"]
    kept_jf, dropped_jf = run_parallel_filter(
        jmdict_terms, api_key, PROMPT_JMDICT, model=model, workers=workers, label="jmdict_food"
    )
    (out_dir / "jmdict_food_cleaned.json").write_text(
        json.dumps({"kept": kept_jf, "dropped": dropped_jf}, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    seen_rest: set[tuple[str, str]] = set()
    hp_titles_per_rest: list[str] = []
    for line in hotpepper_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        ct = clean_hotpepper_title(r["title"], r["tab"])
        if ct and (r["restaurant_id"], ct) not in seen_rest:
            seen_rest.add((r["restaurant_id"], ct))
            hp_titles_per_rest.append(ct)

    uniq_hp = sorted(set(hp_titles_per_rest))
    kept_hp_uniq, dropped_hp_uniq = run_parallel_filter(
        uniq_hp, api_key, PROMPT_HP, model=model, workers=workers, label="hotpepper_titles"
    )
    kept_hp_set = set(kept_hp_uniq)
    kept_hp_per_rest = [t for t in hp_titles_per_rest if t in kept_hp_set]
    (out_dir / "hotpepper_310_cleaned.json").write_text(
        json.dumps(
            {
                "kept_unique": kept_hp_uniq,
                "dropped_unique": dropped_hp_uniq,
                "kept_per_restaurant": kept_hp_per_rest,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "jmdict_kept": len(kept_jf),
        "jmdict_dropped": len(dropped_jf),
        "hotpepper_unique_kept": len(kept_hp_uniq),
        "hotpepper_unique_dropped": len(dropped_hp_uniq),
    }
