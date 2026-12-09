#!/usr/bin/env python3
"""Resumable full-corpus dictionary refinement using DeepSeek API (deepseek-chat).

Implements:
  1. Pre-filtering of Retty marketing slogans, unbalanced parens, and >20-char prose.
  2. Strict `keep_in_dictionary` gate: never stores one-off non-dish slogans/prose.
  3. Explicit `is_exact_dish` + `is_notable_specialty` + `region` + `season` + `description_en`
     (e.g. 丸干しこまい -> Hokkaido winter delicacy).
  4. Explicit `needs_gemini_assist` + `assist_reason` (both LLM self-flag on rare cuts/fish/brands
     AND automated post-validator flag if katakana/Latin leaks into zh_hans/zh_hant).
  5. Compact `components: [{"text", "role"}]` harvesting (halves output tokens; unique new
     components are aggregated into `harvested_new_components.json` for a tiny follow-up pass).
  6. Candidate-only outputs (never mutates lexicon_v5 or culinary_menu_v5.db).
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openai import OpenAI
from src.recognition.lexicon_lookup.normalization import canonicalize_text

LEX_V6_PATH = ROOT / "data/processed/lexicon/lexicon_index_v6_20261204.json.gz"
LEX_V5_PATH = ROOT / "data/processed/lexicon/lexicon_index_v5_20261203.json.gz"
DEFAULT_OUT_DIR = ROOT / "outputs/recognition/evaluation/ad_hoc/dict_refine_deepseek_full_20261204"

SLOGAN_RE = re.compile(
    r"(あなたへ|いかがですか|いかがでしょうか|ぜひ|是非|お楽しみ|お待ちしており|"
    r"おすすめ！|！|!|♡|♪|。|？|\?|※|ご提供|いただけます|ください|ます。|です。|でした|してね)"
)
UNBALANCED_PAREN_RE = re.compile(r"[\(（][^\)）]*$|^[^\(（]*[\)）]")
PROSE_PARTICLE_RE = re.compile(r"(が|を|には|では|から|まで|ので|けど|って|たら)")

ALLOWED_ROLES = {
    "dish", "ingredient", "preparation", "sauce_flavor", "qualifier",
    "course_modifier", "proper_origin", "proper_brand", "proper_shop",
    "meta_notice", "meta_phrase",
}
PROPER_ROLES = {"proper_origin", "proper_brand", "proper_shop"}
ALLOWED_CUES = {
    "pork", "beef", "chicken", "seafood", "shellfish",
    "egg", "dairy", "wheat", "alcohol", "raw", "spicy",
}

KATAKANA_RE = re.compile(r"[\u30a0-\u30ff]{2,}")
LATIN_IN_ZH_RE = re.compile(r"[A-Za-z]{2,}")
HANGUL_RE = re.compile(r"[\uac00-\ud7af\u1100-\u11ff\u3130-\u318f]")
CJK_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff]")

PROMPT_HEADER = (
    "You are refining a Japanese restaurant menu dictionary into 5 languages: "
    "English (en), Mainland Simplified Chinese (zh_hans), Taiwan Traditional Chinese (zh_hant: e.g. 鮭魚, 起司, 馬鈴薯, 酪梨, 干貝), "
    "Korean (ko), and German (de).\n\n"
    "For EACH input item, return JSON: {\"items\":[{\n"
    "  \"id\": \"...\",\n"
    "  \"canonical_jp\": \"standard kanji/kana form\",\n"
    "  \"reading_hiragana\": \"hiragana reading\",\n"
    "  \"keep_in_dictionary\": true,\n"
    "  \"is_exact_dish\": false,\n"
    "  \"is_notable_specialty\": false,\n"
    "  \"region\": \"region/prefecture if regional specialty (e.g. Hokkaido, Kyoto), else empty\",\n"
    "  \"season\": \"season if seasonal specialty (e.g. winter, autumn), else empty\",\n"
    "  \"semantic_role\": \"dish|ingredient|preparation|sauce_flavor|qualifier|course_modifier|proper_origin|proper_brand|proper_shop|meta_notice|meta_phrase\",\n"
    "  \"is_proper_noun\": false,\n"
    "  \"en\": \"concise menu English (<=6 words, no Latin binomials)\",\n"
    "  \"zh_hans\": \"natural Mainland Simplified Chinese (translate katakana, do not leave Japanese katakana/romaji)\",\n"
    "  \"zh_hant\": \"natural Taiwan Traditional Chinese\",\n"
    "  \"ko\": \"natural Korean\",\n"
    "  \"de\": \"natural German\",\n"
    "  \"description_en\": \"1 short diner sentence ONLY if is_notable_specialty=true or proper_brand; else empty\",\n"
    "  \"aliases\": [\"common kana/kanji variants\"],\n"
    "  \"ingredient_cues\": [\"ONLY explicit cues from: pork,beef,chicken,seafood,shellfish,egg,dairy,wheat,alcohol,raw,spicy\"],\n"
    "  \"components\": [{\"text\": \"exact reusable substring\", \"role\": \"same role enum\"}],\n"
    "  \"needs_gemini_assist\": false,\n"
    "  \"assist_reason\": \"short reason if needs_gemini_assist=true, else empty\"\n"
    "}]}.\n"
    "Strict Rules:\n"
    "1. NON-DISH FILTER: Set keep_in_dictionary=false for one-off marketing slogans, conversational sentences, store hours, phone numbers, or non-menu junk (keep real dishes, drinks, ingredients, preparations, sauces, qualifiers, course modifiers, proper origins/brands/shops, and standard short menu notices like 売り切れ御免/税込).\n"
    "2. EXACT DISH & SPECIALTY: Set is_exact_dish=true for complete menu dishes/drinks (e.g. 丸干しこまい, 親子丼, 甘エビの唐揚げ). If it is a notable regional or seasonal specialty (e.g. 丸干しこまい -> region='Hokkaido', season='winter'), set is_notable_specialty=true and write description_en.\n"
    "3. UNCERTAINTY / RARE CUT FLAG: Set needs_gemini_assist=true if you are uncertain about a rare Japanese butcher cut (e.g. クリミ, ミスジ, カイノミ), rare local fish/vegetable (e.g. こまい, めひかり), obscure sake/shochu brand, or regional idiom.\n"
    "4. COMPONENTS: If compound (2+ meaningful culinary/origin/brand parts), list exact substrings in components; if atomic, use [].\n"
    "5. Set is_proper_noun=true iff semantic_role is proper_origin, proper_brand, or proper_shop (or branded dish/drink).\n"
    "Return valid JSON only.\n\nInputs:\n"
)


def load_corpus(limit: int = 0) -> tuple[list[dict[str, str]], dict[str, int]]:
    with gzip.open(LEX_V6_PATH, "rt", encoding="utf-8") as f:
        v6 = json.load(f)["entries"]

    kept: list[dict[str, str]] = []
    seen: set[str] = set()
    dropped = {"slogan": 0, "unbalanced": 0, "long_prose": 0, "too_long_or_empty": 0, "dup": 0}

    # Priority order: curated_core -> vlm_train_extracted -> jmdict_food_cleaned -> context_phrase -> retty_text_scraped
    tier_order = {
        "curated_core": 0,
        "vlm_train_extracted": 1,
        "jmdict_food_cleaned": 2,
        "context_phrase": 3,
        "retty_text_scraped": 4,
    }
    v6_sorted = sorted(v6, key=lambda e: tier_order.get(e.get("source_tier") or "", 9))

    for e in v6_sorted:
        t = (e.get("canonical_term") or "").strip()
        tier = e.get("source_tier") or ""
        if not t or len(t) > 20:
            dropped["too_long_or_empty"] += 1
            continue
        if UNBALANCED_PAREN_RE.search(t):
            dropped["unbalanced"] += 1
            continue
        if tier == "retty_text_scraped":
            if SLOGAN_RE.search(t):
                dropped["slogan"] += 1
                continue
            if len(t) >= 10 and PROSE_PARTICLE_RE.search(t):
                dropped["long_prose"] += 1
                continue
        c = canonicalize_text(t)
        if c in seen:
            dropped["dup"] += 1
            continue
        seen.add(c)
        kept.append({"term": t, "source_tier": tier})

    if limit > 0:
        # For smoke tests, include a few key stress-test terms at the front
        smoke_seeds = [
            {"term": "丸干しこまい", "source_tier": "smoke_seed"},
            {"term": "赤牛クリミ", "source_tier": "smoke_seed"},
            {"term": "特選国産和牛とろもも", "source_tier": "smoke_seed"},
            {"term": "ちょっと刺激が欲しいあなたへ", "source_tier": "smoke_seed"},
            {"term": "甘エビの唐揚げ", "source_tier": "smoke_seed"},
            {"term": "新政 陽乃鳥(貴醸酒)", "source_tier": "smoke_seed"},
        ]
        seed_set = {x["term"] for x in smoke_seeds}
        rest = [x for x in kept if x["term"] not in seed_set][: max(0, limit - len(smoke_seeds))]
        kept = smoke_seeds + rest
    return kept, dropped


def post_validate_and_flag(it: dict[str, Any], input_text: str) -> dict[str, Any]:
    """Validate schema and auto-escalate katakana/Latin leaks in zh or missing fields to Gemini assist."""
    reasons: list[str] = []
    if it.get("needs_gemini_assist"):
        if it.get("assist_reason"):
            reasons.append(str(it["assist_reason"]))
        else:
            reasons.append("model_self_flagged")

    role = it.get("semantic_role")
    if role not in ALLOWED_ROLES:
        reasons.append(f"invalid_role:{role}")
        it["semantic_role"] = "dish" if it.get("is_exact_dish") else "other"

    zh_s = str(it.get("zh_hans") or "")
    zh_t = str(it.get("zh_hant") or "")
    en = str(it.get("en") or "")
    de = str(it.get("de") or "")

    # Auto-detect untranslated katakana or romaji leaked into Chinese (e.g. 赤牛クリミ, toro腿肉)
    if KATAKANA_RE.search(zh_s) or KATAKANA_RE.search(zh_t):
        reasons.append("katakana_leak_in_zh")
    if (LATIN_IN_ZH_RE.search(zh_s) or LATIN_IN_ZH_RE.search(zh_t)) and not LATIN_IN_ZH_RE.search(input_text):
        reasons.append("romaji_leak_in_zh")
    if CJK_RE.search(en) or HANGUL_RE.search(en) or CJK_RE.search(de) or HANGUL_RE.search(de):
        reasons.append("script_leak_in_en_or_de")
    if it.get("keep_in_dictionary", True) and any(not str(it.get(k) or "").strip() for k in ("en", "zh_hans", "zh_hant", "ko", "de")):
        reasons.append("empty_translation")

    # Sanitize cues & components
    cues = it.get("ingredient_cues")
    it["ingredient_cues"] = [c for c in cues if c in ALLOWED_CUES] if isinstance(cues, list) else []
    comps = it.get("components")
    if isinstance(comps, list):
        it["components"] = [
            {"text": str(c.get("text") or ""), "role": str(c.get("role") or "other")}
            for c in comps
            if isinstance(c, dict) and str(c.get("text") or "") and str(c.get("text") or "") in input_text
        ]
    else:
        it["components"] = []

    if reasons:
        it["needs_gemini_assist"] = True
        it["assist_reason"] = "; ".join(dict.fromkeys(reasons))
    else:
        it["needs_gemini_assist"] = False
        it["assist_reason"] = ""
    return it


def process_batch(
    client: OpenAI,
    model: str,
    batch_idx: int,
    batch: list[dict[str, str]],
    cache_dir: Path,
) -> tuple[int, list[dict[str, Any]], dict[str, int]]:
    payload = [{"id": str(i), "text": x["term"]} for i, x in enumerate(batch)]
    key_blob = json.dumps({"model": model, "v": "ds_full_v1", "payload": payload}, ensure_ascii=False, sort_keys=True)
    cache_file = cache_dir / f"b{batch_idx:05d}_{hashlib.sha256(key_blob.encode('utf-8')).hexdigest()[:16]}.json"

    if cache_file.is_file():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        return batch_idx, cached["items"], cached["usage"]

    content_str = PROMPT_HEADER + json.dumps(payload, ensure_ascii=False)
    last_err = ""
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": content_str}],
                temperature=0.0,
                response_format={"type": "json_object"},
                timeout=90.0,
            )
            u = resp.usage
            usage = {
                "prompt_tokens": int(getattr(u, "prompt_tokens", 0) or 0),
                "cache_hit_tokens": int(getattr(u, "prompt_cache_hit_tokens", 0) or 0),
                "output_tokens": int(getattr(u, "completion_tokens", 0) or 0),
            }
            raw_text = resp.choices[0].message.content or "{}"
            parsed = json.loads(raw_text)
            raw_items = parsed["items"] if isinstance(parsed, dict) and "items" in parsed else parsed
            by_id = {str(it.get("id")): it for it in raw_items if isinstance(it, dict)}

            out_items: list[dict[str, Any]] = []
            for i, src in enumerate(batch):
                it = by_id.get(str(i))
                if it is None:
                    out_items.append({
                        "input_text": src["term"],
                        "source_tier": src["source_tier"],
                        "keep_in_dictionary": True,
                        "needs_gemini_assist": True,
                        "assist_reason": "missing_from_deepseek_response",
                        "components": [],
                    })
                else:
                    it["input_text"] = src["term"]
                    it["source_tier"] = src["source_tier"]
                    out_items.append(post_validate_and_flag(it, src["term"]))

            tmp = cache_file.with_suffix(".tmp")
            tmp.write_text(json.dumps({"items": out_items, "usage": usage}, ensure_ascii=False), encoding="utf-8")
            tmp.replace(cache_file)
            return batch_idx, out_items, usage
        except Exception as exc:
            last_err = str(exc)
            if "402" in last_err or "Insufficient Balance" in last_err:
                raise RuntimeError(f"DeepSeek 402 Insufficient Balance: {last_err}") from exc
            time.sleep(2.0 * (attempt + 1))

    # Hard failure after 3 retries -> mark all items in batch for retry/assist
    fallback = [
        {
            "input_text": src["term"],
            "source_tier": src["source_tier"],
            "keep_in_dictionary": True,
            "needs_gemini_assist": True,
            "assist_reason": f"batch_error:{last_err[:80]}",
            "components": [],
        }
        for src in batch
    ]
    return batch_idx, fallback, {"prompt_tokens": 0, "cache_hit_tokens": 0, "output_tokens": 0}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0, help="0 = full pre-filtered corpus (~50k)")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args()

    ds_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not ds_key:
        raise RuntimeError("DEEPSEEK_API_KEY not found in environment")

    out_dir = args.out_dir
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    corpus, prefilter_dropped = load_corpus(limit=args.limit)
    batches = [corpus[i:i + args.batch_size] for i in range(0, len(corpus), args.batch_size)]
    print(f"Loaded {len(corpus)} terms in {len(batches)} batches (workers={args.workers}, model={args.model})", flush=True)

    client = OpenAI(api_key=ds_key, base_url="https://api.deepseek.com")
    t0 = time.perf_counter()

    results_by_idx: dict[int, list[dict[str, Any]]] = {}
    tot_in = tot_hit = tot_out = 0
    done_batches = 0

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [pool.submit(process_batch, client, args.model, idx, b, cache_dir) for idx, b in enumerate(batches)]
        for fut in as_completed(futs):
            bidx, items, usage = fut.result()
            results_by_idx[bidx] = items
            tot_in += usage["prompt_tokens"]
            tot_hit += usage["cache_hit_tokens"]
            tot_out += usage["output_tokens"]
            done_batches += 1
            if done_batches % 25 == 0 or done_batches == len(batches):
                elapsed = time.perf_counter() - t0
                miss_in = max(0, tot_in - tot_hit)
                cost_offpeak = (miss_in / 1e6) * 0.15 + (tot_hit / 1e6) * 0.003 + (tot_out / 1e6) * 0.60
                prog = {
                    "done_batches": done_batches,
                    "total_batches": len(batches),
                    "pct": round(100.0 * done_batches / max(1, len(batches)), 2),
                    "elapsed_s": round(elapsed, 1),
                    "prompt_tokens": tot_in,
                    "cache_hit_tokens": tot_hit,
                    "output_tokens": tot_out,
                    "est_offpeak_usd": round(cost_offpeak, 4),
                }
                (out_dir / "progress.json").write_text(json.dumps(prog, indent=2), encoding="utf-8")
                print(f"  [{done_batches}/{len(batches)}] {prog['pct']}% | {elapsed:.1f}s | out_tok={tot_out:,} | est_offpeak=${cost_offpeak:.4f}", flush=True)

    all_items: list[dict[str, Any]] = []
    for idx in range(len(batches)):
        all_items.extend(results_by_idx[idx])

    # Split outputs cleanly
    kept_records = [x for x in all_items if x.get("keep_in_dictionary", True)]
    rejected_records = [x for x in all_items if not x.get("keep_in_dictionary", True)]
    assist_queue = [x for x in kept_records if x.get("needs_gemini_assist")]

    # Harvest unique new components not already in corpus
    known_canon = {canonicalize_text(x["input_text"]) for x in kept_records}
    new_comp_counts: Counter[tuple[str, str]] = Counter()
    for x in kept_records:
        for c in x.get("components") or []:
            ct = canonicalize_text(c["text"])
            if len(ct) >= 2 and ct not in known_canon:
                new_comp_counts[(ct, c["role"])] += 1
    harvested_new = [
        {"text": t, "role": r, "freq": cnt}
        for (t, r), cnt in new_comp_counts.most_common()
    ]

    with open(out_dir / "refined_dictionary.jsonl", "w", encoding="utf-8") as f:
        for r in kept_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out_dir / "rejected_non_dish.jsonl", "w", encoding="utf-8") as f:
        for r in rejected_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out_dir / "gemini_assist_queue.jsonl", "w", encoding="utf-8") as f:
        for r in assist_queue:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out_dir / "harvested_new_components.json").write_text(
        json.dumps(harvested_new, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    elapsed = time.perf_counter() - t0
    miss_in = max(0, tot_in - tot_hit)
    cost_offpeak = (miss_in / 1e6) * 0.15 + (tot_hit / 1e6) * 0.003 + (tot_out / 1e6) * 0.60
    cost_peak = cost_offpeak * 2.0

    summary = {
        "model": args.model,
        "limit": args.limit,
        "prefilter_dropped": prefilter_dropped,
        "total_processed": len(all_items),
        "kept_in_dictionary": len(kept_records),
        "rejected_non_dish": len(rejected_records),
        "exact_dishes": sum(1 for x in kept_records if x.get("is_exact_dish")),
        "notable_specialties": sum(1 for x in kept_records if x.get("is_notable_specialty")),
        "needs_gemini_assist": len(assist_queue),
        "assist_rate_pct": round(100.0 * len(assist_queue) / max(1, len(kept_records)), 2),
        "harvested_new_unique_components": len(harvested_new),
        "role_counts": dict(Counter(x.get("semantic_role") for x in kept_records)),
        "prompt_tokens": tot_in,
        "cache_hit_tokens": tot_hit,
        "output_tokens": tot_out,
        "elapsed_seconds": round(elapsed, 2),
        "est_offpeak_usd": round(cost_offpeak, 4),
        "est_peak_usd": round(cost_peak, 4),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
