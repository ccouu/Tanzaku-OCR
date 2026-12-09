#!/usr/bin/env python3
"""100-term Compound Dictionary Refinement + Reusable Component Harvesting QA
using gemini-3.8-flash (thinking_budget=0).

Outputs to: outputs/recognition/evaluation/ad_hoc/dict_refine_components100_20261204/
  - summary.json
  - refined_100_with_components.json
  - harvested_components.json
  - index.html (2-tab interactive analysis page: Reusable Components + 100 Refined Terms)
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from google import genai
from google.genai import types
from openai import OpenAI
from src.recognition.lexicon_lookup.normalization import canonicalize_text

LEX_V5_PATH = ROOT / "data/processed/lexicon/lexicon_index_v5_20261203.json.gz"
LEX_V6_PATH = ROOT / "data/processed/lexicon/lexicon_index_v6_20261204.json.gz"
HELDOUT_V3_PATH = ROOT / "data/processed/recognition/clean_heldout_v3_20261203/clean_heldout_v3.jsonl"
DEFAULT_OUT_DIR = ROOT / "outputs/recognition/evaluation/ad_hoc/dict_refine_components100_20261204"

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

SEED_COMPOUNDS_25: list[str] = [
    "丸干しこまい",
    "めひかり丸干し",
    "甘エビの唐揚げ",
    "馬肉ユッケの土鍋",
    "木の芽田楽",
    "特選国産和牛とろもも",
    "赤牛クリミ",
    "和牛ほほ肉の刺し",
    "炙りチャーシュー麺",
    "おもに愛知県産",
    "北海道産サーモン刺し",
    "新政酒造",
    "グレイス甲州",
    "こまい一夜干し",
    "さんま丸干し炭火焼",
    "ホタルイカ丸干し",
    "あん肝ポン酢",
    "白子ポン酢",
    "明太チーズだし巻き",
    "鴨肉とフォアグラのパイ包み焼き",
    "九条ねぎ焼き",
    "黒豚ロースかつ定食",
    "銀鮭の照り焼き",
    "鮮魚のカルパッチョ",
    "自家製タルタルチキン南蛮",
]

PROMPT_HEADER = (
    "You are refining a Japanese restaurant menu dictionary AND harvesting reusable sub-components "
    "for offline compositional translation (en, zh_hans Mainland, zh_hant Taiwan-standard, ko, de).\n\n"
    "For EACH input item, return JSON: {\"items\":[{\n"
    "  \"id\": \"...\",\n"
    "  \"input_text\": \"exact input\",\n"
    "  \"canonical_jp\": \"standard kanji/kana form\",\n"
    "  \"reading_hiragana\": \"hiragana reading\",\n"
    "  \"is_menu_relevant\": true,\n"
    "  \"semantic_role\": \"dish|ingredient|preparation|sauce_flavor|qualifier|course_modifier|proper_origin|proper_brand|proper_shop|meta_notice|meta_phrase\",\n"
    "  \"is_proper_noun\": false,\n"
    "  \"en\": \"concise menu English (<=6 words, no Latin binomials)\",\n"
    "  \"zh_hans\": \"natural Mainland Simplified Chinese\",\n"
    "  \"zh_hant\": \"natural Taiwan Traditional Chinese (e.g. 鮭魚, 起司, 馬鈴薯, 酪梨, 干貝)\",\n"
    "  \"ko\": \"natural Korean\",\n"
    "  \"de\": \"natural German\",\n"
    "  \"description_en\": \"1 short diner sentence if notable dish/brand; else empty\",\n"
    "  \"aliases\": [\"common kana/kanji variants\"],\n"
    "  \"ingredient_cues\": [\"ONLY explicit cues from: pork,beef,chicken,seafood,shellfish,egg,dairy,wheat,alcohol,raw,spicy\"],\n"
    "  \"components\": [\n"
    "    {\"text\": \"exact reusable substring\", \"canonical_jp\": \"standard form\", \"role\": \"same role enum\", \"is_proper_noun\": false, "
    "\"en\": \"short reusable EN\", \"zh_hans\": \"short ZHS\", \"zh_hant\": \"short ZHT\", \"ko\": \"short KO\", \"de\": \"short DE\", \"aliases\": [\"kana/kanji variants\"]}\n"
    "  ]\n"
    "}]}.\n"
    "Rules:\n"
    "- If the input is a compound (2+ meaningful culinary/origin/brand/prep parts, e.g. 丸干しこまい -> 丸干し + こまい), list ALL reusable sub-components in `components` (omit particles like の/と).\n"
    "- If the input is already atomic (1 single indivisible term), set `components`: [].\n"
    "- Every component `text` MUST be an exact substring of `input_text`.\n"
    "- Set is_proper_noun=true iff role is proper_origin, proper_brand, or proper_shop.\n"
    "- Never mix scripts across languages (no Hangul in en/zh/de; no CJK in en/de).\n"
    "- Return valid JSON only.\n\nInputs:\n"
)

HANGUL_RE = re.compile(r"[\uac00-\ud7af\u1100-\u11ff\u3130-\u318f]")
CJK_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff]")
LATIN_BINOMIAL_RE = re.compile(r"\([A-Z][a-z]+\s+[a-z]+[^)]*\)")


def load_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    for cand in [
        Path.home() / ".config/credentials/gemini_api_key.txt",
        Path.home() / ".config/credentials/gemini.key",
        Path.home() / ".config/credentials/.env",
        ROOT / ".env",
    ]:
        if cand.is_file():
            txt = cand.read_text(encoding="utf-8").strip()
            if "GEMINI_API_KEY=" in txt:
                for line in txt.splitlines():
                    if line.startswith("GEMINI_API_KEY="):
                        return line.split("=", 1)[1].strip().strip('"').strip("'")
            elif txt and "\n" not in txt:
                return txt
    raise RuntimeError("GEMINI_API_KEY not found")


def build_compound_100() -> list[dict[str, str]]:
    seen = set(SEED_COMPOUNDS_25)
    terms: list[dict[str, str]] = [{"term": t, "bucket": "seed_compound"} for t in SEED_COMPOUNDS_25]

    with gzip.open(LEX_V6_PATH, "rt", encoding="utf-8") as f:
        v6_entries = json.load(f)["entries"]

    rng = random.Random(20261204)
    # 50 real Retty-scraped compound dishes (len 5..14, clean JP, no parens/prices)
    retty_pool = [
        e["canonical_term"]
        for e in v6_entries
        if e.get("source_tier") == "retty_text_scraped"
        and e.get("canonical_term") not in seen
        and 5 <= len(e.get("canonical_term") or "") <= 14
        and not re.search(r"[0-9¥￥()（）/\s]", e["canonical_term"])
        and CJK_RE.search(e["canonical_term"])
    ]
    for t in rng.sample(retty_pool, 50):
        seen.add(t)
        terms.append({"term": t, "bucket": "retty_v6_compound"})

    # 25 real lexicon_v5 compound/VLM terms (len 4..12)
    v5_pool = [
        e["canonical_term"]
        for e in v6_entries
        if e.get("source_tier") in ("vlm_train_extracted", "curated_core")
        and e.get("canonical_term") not in seen
        and 4 <= len(e.get("canonical_term") or "") <= 12
        and not re.search(r"[0-9¥￥()（）/\s]", e["canonical_term"])
    ]
    for t in rng.sample(v5_pool, 25):
        seen.add(t)
        terms.append({"term": t, "bucket": "lexicon_v5_compound"})
    return terms


def validate_record(it: dict[str, Any], input_text: str) -> list[str]:
    errs: list[str] = []
    role = it.get("semantic_role")
    if role not in ALLOWED_ROLES:
        errs.append(f"invalid_role:{role}")
    if (role in PROPER_ROLES) != bool(it.get("is_proper_noun")):
        errs.append("proper_noun_mismatch")
    for lang in ("en", "zh_hans", "zh_hant", "ko", "de"):
        val = str(it.get(lang) or "").strip()
        if it.get("is_menu_relevant", True) and not val:
            errs.append(f"empty_{lang}")
        if lang in ("en", "de"):
            if CJK_RE.search(val) or HANGUL_RE.search(val):
                errs.append(f"script_leak_{lang}")
            if LATIN_BINOMIAL_RE.search(val):
                errs.append(f"latin_binomial_{lang}")
        elif lang in ("zh_hans", "zh_hant") and HANGUL_RE.search(val):
            errs.append(f"hangul_leak_{lang}")
    cues = it.get("ingredient_cues")
    if not isinstance(cues, list) or any(c not in ALLOWED_CUES for c in cues):
        errs.append("invalid_cues")
    comps = it.get("components")
    if not isinstance(comps, list):
        errs.append("components_not_list")
    else:
        for c in comps:
            ct = str(c.get("text") or "")
            if not ct or ct not in input_text:
                errs.append(f"comp_not_substring:{ct}")
            if c.get("role") not in ALLOWED_ROLES:
                errs.append(f"comp_invalid_role:{c.get('role')}")
            if (c.get("role") in PROPER_ROLES) != bool(c.get("is_proper_noun")):
                errs.append(f"comp_pn_mismatch:{ct}")
    return errs


def call_batch(
    client: Any,
    provider: str,
    model: str,
    batch: list[dict[str, str]],
    cache_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    payload = [{"id": str(i), "text": x["term"]} for i, x in enumerate(batch)]
    key_blob = json.dumps({"provider": provider, "model": model, "prompt": PROMPT_HEADER, "payload": payload}, ensure_ascii=False, sort_keys=True)
    cache_file = cache_dir / f"batch_{hashlib.sha256(key_blob.encode('utf-8')).hexdigest()[:24]}.json"
    if cache_file.is_file():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        return cached["items"], cached["usage"]

    content_str = PROMPT_HEADER + json.dumps(payload, ensure_ascii=False)
    if provider == "gemini":
        cfg = types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json",
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        )
        resp = client.models.generate_content(
            model=model,
            contents=content_str,
            config=cfg,
        )
        um = getattr(resp, "usage_metadata", None)
        usage = {
            "prompt_tokens": int(getattr(um, "prompt_token_count", 0) or 0),
            "output_tokens": int(getattr(um, "candidates_token_count", 0) or 0),
            "thought_tokens": int(getattr(um, "thoughts_token_count", 0) or 0),
            "cache_hit_tokens": 0,
        }
        raw_text = resp.text
    elif provider == "deepseek":
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": content_str}],
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        u = resp.usage
        usage = {
            "prompt_tokens": int(getattr(u, "prompt_tokens", 0) or 0),
            "output_tokens": int(getattr(u, "completion_tokens", 0) or 0),
            "thought_tokens": 0,
            "cache_hit_tokens": int(getattr(u, "prompt_cache_hit_tokens", 0) or 0),
        }
        raw_text = resp.choices[0].message.content or "{}"
    else:
        raise ValueError(f"Unknown provider: {provider}")

    parsed = json.loads(raw_text)
    raw_items = parsed["items"] if isinstance(parsed, dict) and "items" in parsed else parsed
    by_id = {str(it.get("id")): it for it in raw_items if isinstance(it, dict)}

    out_items: list[dict[str, Any]] = []
    for i, src in enumerate(batch):
        it = by_id.get(str(i))
        if it is None:
            out_items.append({"input_text": src["term"], "bucket": src["bucket"], "components": [], "validation_errors": ["missing"]})
            continue
        errs = validate_record(it, src["term"])
        out_items.append({**it, "input_text": src["term"], "bucket": src["bucket"], "validation_errors": errs})
    cache_file.write_text(json.dumps({"items": out_items, "usage": usage}, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_items, usage


def analyze_components(all_items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    with gzip.open(LEX_V5_PATH, "rt", encoding="utf-8") as f:
        v5_terms = {canonicalize_text(e["canonical_term"]) for e in json.load(f)["entries"] if e.get("canonical_term")}

    heldout_texts = [
        canonicalize_text(json.loads(l)["text"].strip())
        for l in HELDOUT_V3_PATH.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]

    # Aggregate unique harvested components by canonical_jp (or text)
    comp_map: dict[str, dict[str, Any]] = {}
    total_mentions = 0
    for it in all_items:
        parent = it["input_text"]
        for c in it.get("components") or []:
            ct = str(c.get("text") or "").strip()
            if not ct:
                continue
            total_mentions += 1
            canon = canonicalize_text(str(c.get("canonical_jp") or ct).strip())
            key = canon or ct
            rec = comp_map.get(key)
            if rec is None:
                surfaces = {ct, canon} | {str(a).strip() for a in (c.get("aliases") or []) if str(a).strip()}
                in_v5 = any(canonicalize_text(s) in v5_terms for s in surfaces)
                comp_map[key] = {
                    "canonical_jp": key,
                    "role": c.get("role", "other"),
                    "is_proper_noun": bool(c.get("is_proper_noun")),
                    "en": c.get("en", ""),
                    "zh_hans": c.get("zh_hans", ""),
                    "zh_hant": c.get("zh_hant", ""),
                    "ko": c.get("ko", ""),
                    "de": c.get("de", ""),
                    "surfaces": sorted(surfaces),
                    "in_lexicon_v5": in_v5,
                    "parent_dishes": [parent],
                    "batch_freq": 1,
                }
            else:
                rec["batch_freq"] += 1
                if parent not in rec["parent_dishes"]:
                    rec["parent_dishes"].append(parent)
                s_set = set(rec["surfaces"]) | {ct} | {str(a).strip() for a in (c.get("aliases") or []) if str(a).strip()}
                rec["surfaces"] = sorted(s_set)

    # Measure real-world reuse on Clean Held-Out v3 (13,033 crops) for every harvested component (len >= 2)
    heldout_crops_hit_by_new: set[int] = set()
    heldout_crops_hit_by_any: set[int] = set()
    for rec in comp_map.values():
        search_forms = [canonicalize_text(s) for s in rec["surfaces"] if len(canonicalize_text(s)) >= 2]
        hit_idxs: list[int] = []
        sample_crops: list[str] = []
        if search_forms:
            for idx, txt in enumerate(heldout_texts):
                if any(sf in txt for sf in search_forms):
                    hit_idxs.append(idx)
                    if len(sample_crops) < 4:
                        sample_crops.append(txt)
        rec["heldout_v3_hits"] = len(hit_idxs)
        rec["heldout_v3_samples"] = sample_crops
        heldout_crops_hit_by_any.update(hit_idxs)
        if not rec["in_lexicon_v5"]:
            heldout_crops_hit_by_new.update(hit_idxs)

    comp_list = sorted(
        comp_map.values(),
        key=lambda x: (not x["in_lexicon_v5"], x["heldout_v3_hits"], x["batch_freq"]),
        reverse=True,
    )
    new_comps = [c for c in comp_list if not c["in_lexicon_v5"]]
    reused_in_batch = [c for c in comp_list if c["batch_freq"] >= 2]
    reused_in_heldout = [c for c in comp_list if c["heldout_v3_hits"] >= 1]
    new_reused_in_heldout = [c for c in new_comps if c["heldout_v3_hits"] >= 1]

    stats = {
        "compounds_with_components": sum(1 for it in all_items if len(it.get("components") or []) >= 2),
        "total_component_mentions": total_mentions,
        "unique_components_harvested": len(comp_list),
        "new_components_not_in_v5": len(new_comps),
        "components_reused_in_100_batch": len(reused_in_batch),
        "components_matching_heldout_v3": len(reused_in_heldout),
        "new_components_matching_heldout_v3": len(new_reused_in_heldout),
        "heldout_v3_crops_matched_by_any_harvested": len(heldout_crops_hit_by_any),
        "heldout_v3_crops_matched_by_new_components": len(heldout_crops_hit_by_new),
        "component_role_counts": dict(Counter(c["role"] for c in comp_list)),
    }
    return comp_list, stats


def render_html(summary: dict[str, Any], comp_list: list[dict[str, Any]], all_items: list[dict[str, Any]]) -> str:
    data_json = json.dumps({"summary": summary, "components": comp_list, "items": all_items}, ensure_ascii=False).replace("</", "<\\/")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Reusable Component Harvesting Analysis (100 Terms) — gemini-3.8-flash</title>
<style>
  :root {{ --bg: #0f172a; --card: #1e293b; --muted: #94a3b8; --text: #f1f5f9; --border: #334155; --accent: #38bdf8; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); padding: 22px; line-height: 1.45; }}
  h1 {{ margin: 0 0 6px; font-size: 21px; }}
  .sub {{ color: var(--muted); font-size: 13px; margin-bottom: 18px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 10px; margin-bottom: 18px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }}
  .kpi .label {{ color: var(--muted); font-size: 12px; }}
  .kpi .val {{ font-size: 20px; font-weight: 700; margin-top: 4px; }}
  .kpi .pct {{ font-size: 11px; color: var(--accent); margin-top: 2px; }}
  .tabs {{ display: flex; gap: 8px; margin-bottom: 14px; }}
  .tab-btn {{ background: var(--card); color: var(--muted); border: 1px solid var(--border); border-radius: 8px; padding: 8px 16px; cursor: pointer; font-weight: 600; font-size: 13px; }}
  .tab-btn.active {{ background: #0284c7; color: #fff; border-color: #38bdf8; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 14px; background: var(--card); padding: 12px; border-radius: 10px; border: 1px solid var(--border); }}
  input, select {{ background: #0f172a; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 7px 10px; font-size: 13px; }}
  input {{ min-width: 220px; flex: 1; }}
  .badge {{ display: inline-block; padding: 2px 7px; border-radius: 5px; font-size: 11px; font-weight: 600; margin: 1px 2px 1px 0; }}
  .role-dish {{ background: #065f46; color: #a7f3d0; }}
  .role-ingredient {{ background: #0f766e; color: #99f6e4; }}
  .role-preparation {{ background: #9a3412; color: #fed7aa; }}
  .role-sauce_flavor {{ background: #854d0e; color: #fef08a; }}
  .role-qualifier {{ background: #581c87; color: #e9d5ff; }}
  .role-course_modifier {{ background: #3730a3; color: #c7d2fe; }}
  .role-proper_origin {{ background: #0369a1; color: #bae6fd; }}
  .role-proper_brand {{ background: #1d4ed8; color: #dbeafe; }}
  .role-proper_shop {{ background: #4338ca; color: #e0e7ff; }}
  .role-meta_notice {{ background: #475569; color: #f1f5f9; }}
  .role-meta_phrase {{ background: #334155; color: #cbd5e1; }}
  .new-badge {{ background: #16a34a; color: #fff; }}
  .v5-badge {{ background: #334155; color: #cbd5e1; }}
  .pn-badge {{ background: #f59e0b; color: #0f172a; }}
  .err-badge {{ background: #991b1b; color: #fecaca; }}
  .chip {{ display: inline-flex; flex-direction: column; padding: 3px 7px; border-radius: 6px; margin: 2px 3px 2px 0; border: 1px solid rgba(255,255,255,0.08); }}
  .chip-jp {{ font-size: 12px; font-weight: 700; }}
  .chip-en {{ font-size: 10px; opacity: 0.9; }}
  table {{ width: 100%; border-collapse: collapse; background: var(--card); border-radius: 10px; overflow: hidden; border: 1px solid var(--border); }}
  th, td {{ text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--border); vertical-align: top; font-size: 13px; }}
  th {{ background: #162032; color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; }}
  .jp {{ font-size: 15px; font-weight: 700; }}
  .meta {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}
  .samples {{ font-size: 11px; color: #7dd3fc; margin-top: 3px; }}
  .hidden {{ display: none; }}
  .count-bar {{ color: var(--muted); font-size: 12px; margin-left: auto; }}
</style>
</head>
<body>
  <h1>Reusable Component Harvesting Analysis (100 Compound Terms) — <code>gemini-3.8-flash</code></h1>
  <div class="sub">Harvesting reusable role-tagged components + 5-language glosses (`en`, `zh-Hans`, `zh-Hant`, `ko`, `de`) + real-world reuse measured on Clean Held-Out v3 (13,033 crops)</div>

  <div class="grid" id="kpis"></div>

  <div class="tabs">
    <button class="tab-btn active" id="tabCompBtn" onclick="switchTab('comp')">1. Harvested Reusable Components (<span id="compCnt"></span>)</button>
    <button class="tab-btn" id="tabTermBtn" onclick="switchTab('term')">2. All 100 Compound Terms &amp; Splits</button>
  </div>

  <div id="compPane">
    <div class="controls">
      <input id="qComp" type="text" placeholder="Search component JP, EN, ZH, KO, DE, or parent dish..." />
      <select id="compStatus">
        <option value="all">All Harvested Components</option>
        <option value="new_only">NEW Only (Missing from Lexicon v5)</option>
        <option value="new_hit_heldout">NEW &amp; Matches Unseen Clean Held-Out v3</option>
        <option value="reused_batch">Reused ≥2× Inside 100-Term Batch</option>
        <option value="proper">Proper Nouns Only</option>
      </select>
      <select id="compRole">
        <option value="all">All Roles</option>
        <option value="ingredient">ingredient</option>
        <option value="dish">dish</option>
        <option value="preparation">preparation</option>
        <option value="sauce_flavor">sauce_flavor</option>
        <option value="qualifier">qualifier</option>
        <option value="course_modifier">course_modifier</option>
        <option value="proper_origin">proper_origin</option>
        <option value="proper_brand">proper_brand</option>
        <option value="proper_shop">proper_shop</option>
      </select>
      <span class="count-bar" id="compShown"></span>
    </div>
    <table>
      <thead>
        <tr>
          <th style="width:16%">Component &amp; Aliases</th>
          <th style="width:13%">Status &amp; Role</th>
          <th style="width:13%">Reuse Impact</th>
          <th style="width:32%">5-Language Reusable Glosses</th>
          <th style="width:26%">Harvested From &amp; Held-Out v3 Hits</th>
        </tr>
      </thead>
      <tbody id="compBody"></tbody>
    </table>
  </div>

  <div id="termPane" class="hidden">
    <div class="controls">
      <input id="qTerm" type="text" placeholder="Search 100 input dishes, English, ZH, KO, DE..." />
      <select id="termBucket">
        <option value="all">All 100 Terms</option>
        <option value="seed_compound">Seed Compounds (25)</option>
        <option value="retty_v6_compound">Retty v6 Compounds (50)</option>
        <option value="lexicon_v5_compound">Lexicon v5 Compounds (25)</option>
      </select>
      <span class="count-bar" id="termShown"></span>
    </div>
    <table>
      <thead>
        <tr>
          <th style="width:18%">Input Compound Term</th>
          <th style="width:32%">5-Language Whole Translation</th>
          <th style="width:50%">Harvested Reusable Components</th>
        </tr>
      </thead>
      <tbody id="termBody"></tbody>
    </table>
  </div>

<script>
const P = {data_json};
const S = P.summary;
const CS = P.component_stats || S.component_stats;
const COMPS = P.components;
const ITEMS = P.items;

function esc(s) {{ return String(s || "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;"); }}

function renderKpis() {{
  document.getElementById("compCnt").textContent = COMPS.length;
  const cards = [
    ["100-Term Validation", `${{S.valid_terms}}/${{S.total_terms}}`, `${{(S.valid_terms*100/S.total_terms).toFixed(1)}}% clean`],
    ["Compounds Split (≥2)", CS.compounds_with_components, `${{CS.total_component_mentions}} total mentions`],
    ["Unique Components", CS.unique_components_harvested, `${{CS.components_reused_in_100_batch}} reused ≥2× in 100`],
    ["NEW (Not in v5)", CS.new_components_not_in_v5, `${{CS.new_components_matching_heldout_v3}} hit Held-Out v3`],
    ["Held-Out v3 Crops Hit", CS.heldout_v3_crops_matched_by_any_harvested.toLocaleString(), `${{CS.heldout_v3_crops_matched_by_new_components}} by NEW comps`],
    ["100-Term Cost (3.8)", `$${{S.cost_100_intro_usd.toFixed(4)}}`, `in:${{S.prompt_tokens}} out:${{S.output_tokens}}`],
    ["Est. 30k Batch API", `$${{S.est_30k_intro_batch_usd.toFixed(2)}}`, `Std: $${{S.est_30k_intro_standard_usd.toFixed(2)}}`],
  ];
  document.getElementById("kpis").innerHTML = cards.map(([l,v,p]) =>
    `<div class="kpi"><div class="label">${{l}}</div><div class="val">${{v}}</div><div class="pct">${{p}}</div></div>`
  ).join("");
}}

function switchTab(t) {{
  document.getElementById("compPane").classList.toggle("hidden", t !== "comp");
  document.getElementById("termPane").classList.toggle("hidden", t !== "term");
  document.getElementById("tabCompBtn").classList.toggle("active", t === "comp");
  document.getElementById("tabTermBtn").classList.toggle("active", t === "term");
}}

function renderComps() {{
  const q = document.getElementById("qComp").value.trim().toLowerCase();
  const st = document.getElementById("compStatus").value;
  const rf = document.getElementById("compRole").value;
  const rows = COMPS.filter(c => {{
    if (st === "new_only" && c.in_lexicon_v5) return false;
    if (st === "new_hit_heldout" && (c.in_lexicon_v5 || c.heldout_v3_hits === 0)) return false;
    if (st === "reused_batch" && c.batch_freq < 2) return false;
    if (st === "proper" && !c.is_proper_noun) return false;
    if (rf !== "all" && c.role !== rf) return false;
    if (q) {{
      const hay = [c.canonical_jp, c.en, c.zh_hans, c.zh_hant, c.ko, c.de, c.surfaces.join(" "), c.parent_dishes.join(" ")].join(" ").toLowerCase();
      if (!hay.includes(q)) return false;
    }}
    return true;
  }});
  document.getElementById("compShown").textContent = `Showing ${{rows.length}} of ${{COMPS.length}} unique components`;
  document.getElementById("compBody").innerHTML = rows.map(c => {{
    const stBadge = c.in_lexicon_v5 ? `<span class="badge v5-badge">IN v5</span>` : `<span class="badge new-badge">NEW</span>`;
    const pnBadge = c.is_proper_noun ? `<span class="badge pn-badge">PROPER</span>` : "";
    const aliases = c.surfaces.filter(s => s !== c.canonical_jp);
    return `<tr>
      <td>
        <div class="jp">${{esc(c.canonical_jp)}}</div>
        ${{aliases.length ? `<div class="samples">aliases: ${{esc(aliases.join(", "))}}</div>` : ""}}
      </td>
      <td>
        ${{stBadge}} ${{pnBadge}}<br/>
        <span class="badge role-${{esc(c.role)}}">${{esc(c.role)}}</span>
      </td>
      <td>
        <div><strong>${{c.heldout_v3_hits}}</strong> Held-Out v3 crops</div>
        <div class="meta">${{c.batch_freq}}× in 100-term batch</div>
      </td>
      <td>
        <div><strong>EN:</strong> ${{esc(c.en)}}</div>
        <div class="meta"><strong>ZH-S:</strong> ${{esc(c.zh_hans)}} · <strong>ZH-T:</strong> ${{esc(c.zh_hant)}}</div>
        <div class="meta"><strong>KO:</strong> ${{esc(c.ko)}} · <strong>DE:</strong> ${{esc(c.de)}}</div>
      </td>
      <td>
        <div class="meta"><strong>From:</strong> ${{esc(c.parent_dishes.slice(0,3).join(" / "))}}</div>
        ${{c.heldout_v3_samples.length ? `<div class="samples"><strong>Unseen v3 hits:</strong> ${{esc(c.heldout_v3_samples.slice(0,3).join(" · "))}}</div>` : ""}}
      </td>
    </tr>`;
  }}).join("");
}}

function renderTerms() {{
  const q = document.getElementById("qTerm").value.trim().toLowerCase();
  const bk = document.getElementById("termBucket").value;
  const rows = ITEMS.filter(it => {{
    if (bk !== "all" && it.bucket !== bk) return false;
    if (q) {{
      const hay = [it.input_text, it.en, it.zh_hans, it.zh_hant, it.ko, it.de].join(" ").toLowerCase();
      if (!hay.includes(q)) return false;
    }}
    return true;
  }});
  document.getElementById("termShown").textContent = `Showing ${{rows.length}} of ${{ITEMS.length}} terms`;
  document.getElementById("termBody").innerHTML = rows.map(it => {{
    const comps = (it.components || []).map(c =>
      `<span class="chip role-${{esc(c.role)}}"><span class="chip-jp">${{esc(c.text)}}</span><span class="chip-en">${{esc(c.role)}} · ${{esc(c.en)}}</span></span>`
    ).join("");
    const errs = (it.validation_errors || []).length ? `<div style="margin-top:4px">${{it.validation_errors.map(e => `<span class="badge err-badge">${{esc(e)}}</span>`).join("")}}</div>` : "";
    return `<tr>
      <td>
        <div class="jp">${{esc(it.input_text)}}</div>
        <div class="meta">${{esc(it.reading_hiragana || "")}} · <span class="badge role-${{esc(it.semantic_role)}}">${{esc(it.semantic_role)}}</span></div>
        ${{errs}}
      </td>
      <td>
        <div><strong>${{esc(it.en)}}</strong></div>
        <div class="meta"><strong>ZH-S:</strong> ${{esc(it.zh_hans)}} · <strong>ZH-T:</strong> ${{esc(it.zh_hant)}}</div>
        <div class="meta"><strong>KO:</strong> ${{esc(it.ko)}} · <strong>DE:</strong> ${{esc(it.de)}}</div>
      </td>
      <td>${{comps || `<span class="meta">(atomic term)</span>`}}</td>
    </tr>`;
  }}).join("");
}}

renderKpis();
renderComps();
renderTerms();
document.getElementById("qComp").addEventListener("input", renderComps);
document.getElementById("compStatus").addEventListener("change", renderComps);
document.getElementById("compRole").addEventListener("change", renderComps);
document.getElementById("qTerm").addEventListener("input", renderTerms);
document.getElementById("termBucket").addEventListener("change", renderTerms);
</script>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--provider", choices=("gemini", "deepseek"), default="gemini")
    ap.add_argument("--model", default="gemini-3.8-flash")
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args()

    out_dir = args.out_dir
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    terms = build_compound_100()
    batches = [terms[i:i + args.batch_size] for i in range(0, len(terms), args.batch_size)]

    if args.provider == "gemini":
        client: Any = genai.Client(api_key=load_api_key())
    else:
        ds_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not ds_key:
            raise RuntimeError("DEEPSEEK_API_KEY not found in environment")
        client = OpenAI(api_key=ds_key, base_url="https://api.deepseek.com")

    t0 = time.perf_counter()
    all_items: list[dict[str, Any]] = []
    tot_in = tot_out = tot_th = tot_hit = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [pool.submit(call_batch, client, args.provider, args.model, b, cache_dir) for b in batches]
        for fut in futs:
            items, usage = fut.result()
            all_items.extend(items)
            tot_in += usage["prompt_tokens"]
            tot_out += usage["output_tokens"]
            tot_th += usage["thought_tokens"]
            tot_hit += usage.get("cache_hit_tokens", 0)
    elapsed = time.perf_counter() - t0

    comp_list, comp_stats = analyze_components(all_items)
    valid_terms = sum(1 for it in all_items if not it.get("validation_errors"))
    if args.provider == "gemini":
        cost_100 = (tot_in / 1e6) * 0.75 + ((tot_out + tot_th) / 1e6) * 3.75
        est_30k_std = cost_100 * (30000.0 / max(1, len(all_items)))
        est_30k_batch = est_30k_std * 0.5
    else:
        # DeepSeek peak ($0.30/1M in, $1.20/1M out) and off-peak (50% off: $0.15/$0.60)
        cost_100 = (tot_in / 1e6) * 0.30 + (tot_out / 1e6) * 1.20
        est_30k_std = cost_100 * (30000.0 / max(1, len(all_items)))
        est_30k_batch = est_30k_std * 0.5

    summary = {
        "provider": args.provider,
        "model": args.model,
        "total_terms": len(all_items),
        "valid_terms": valid_terms,
        "invalid_terms": len(all_items) - valid_terms,
        "prompt_tokens": tot_in,
        "cache_hit_tokens": tot_hit,
        "output_tokens": tot_out,
        "thought_tokens": tot_th,
        "elapsed_seconds": round(elapsed, 2),
        "cost_100_intro_usd": round(cost_100, 5),
        "est_30k_intro_standard_usd": round(est_30k_std, 2),
        "est_30k_intro_batch_usd": round(est_30k_batch, 2),
        "component_stats": comp_stats,
    }

    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "refined_100_with_components.json").write_text(json.dumps(all_items, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "harvested_components.json").write_text(json.dumps(comp_list, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "index.html").write_text(render_html(summary, comp_list, all_items), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\n--- Top 12 NEW Components (Not in v5) Matching Unseen Clean Held-Out v3 ---")
    for c in [x for x in comp_list if not x["in_lexicon_v5"] and x["heldout_v3_hits"] > 0][:12]:
        print(f"  {c['canonical_jp']:10s} ({c['role']:13s}) | v3_hits={c['heldout_v3_hits']:3d} | EN={c['en']} | from={c['parent_dishes'][:2]} | v3_ex={c['heldout_v3_samples'][:2]}")


if __name__ == "__main__":
    main()
