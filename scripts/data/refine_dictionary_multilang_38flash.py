#!/usr/bin/env python3
"""Multi-language (en, zh-Hans, zh-Hant, ko, de) menu dictionary refinement pipeline
using gemini-3.8-flash (thinking_budget=0) with automated post-validation and
interactive HTML QA inspection page.

Default mode: --mode golden100 (100 curated + stratified terms for pre-flight QA).
Outputs to: outputs/recognition/evaluation/ad_hoc/dict_refine_golden100_20261204/
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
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

LEX_V5_PATH = ROOT / "data/processed/lexicon/lexicon_index_v5_20261203.json.gz"
DEFAULT_OUT_DIR = ROOT / "outputs/recognition/evaluation/ad_hoc/dict_refine_golden100_20261204"

ALLOWED_ROLES = {
    "dish",
    "ingredient",
    "preparation",
    "sauce_flavor",
    "qualifier",
    "course_modifier",
    "proper_origin",
    "proper_brand",
    "proper_shop",
    "meta_notice",
    "meta_phrase",
}
PROPER_ROLES = {"proper_origin", "proper_brand", "proper_shop"}
ALLOWED_CUES = {
    "pork",
    "beef",
    "chicken",
    "seafood",
    "shellfish",
    "egg",
    "dairy",
    "wheat",
    "alcohol",
    "raw",
    "spicy",
}

# 60 hand-picked golden stress-test terms covering every edge case we audited
GOLDEN_CORE_60: list[str] = [
    # 1. Previously broken JMdict glosses
    "刺し", "ピザ", "唐揚げ", "田楽", "スープ", "スタッフ", "魚介", "温泉玉子",
    "和牛", "手羽先", "チャーシュー麺", "吸い物", "水炊き", "赤身", "タン",
    # 2. Regional & compound dishes + kana fish
    "丸干しこまい", "こまい", "丸干し", "めひかり丸干し", "ふーチャンプル",
    "馬肉ユッケの土鍋", "甘エビの唐揚げ", "木の芽田楽", "とろろ汁", "赤牛", "クリミ",
    # 3. Ambiguous homographs
    "もも", "バラ", "生", "梅", "かわ",
    # 4. Proper nouns: origins, sake/shochu/whisky/wine brands, shops
    "愛知県産", "北海道産", "三崎", "フランス産",
    "新政", "而今", "飛露喜", "八海山", "久保田", "黒霧島", "山崎", "グレイス甲州",
    "新政酒造", "石川亭",
    # 5. Kana idioms, menu notices & boilerplate verbs
    "おもに", "売り切れゴメン", "仕入れにより変更あり", "各種", "入ってます",
    "ご用意しております", "お召し上がりください", "少し", "たっぷり", "やわらか",
    # 6. High-divergence zh-Hans vs zh-Hant (Taiwan) food terms
    "サーモン", "チーズ", "ポテト", "アボカド", "ホタテ",
]

PROMPT_HEADER = (
    "You are refining a Japanese restaurant menu dictionary for an offline travel app.\n"
    "Target languages: English (en), Simplified Chinese Mainland (zh_hans), "
    "Traditional Chinese Taiwan-standard culinary terms (zh_hant, e.g. サーモン->鮭魚, チーズ->起司, ポテト->馬鈴薯, アボカド->酪梨, ホタテ->干貝), "
    "Korean (ko), and German (de).\n\n"
    "For EACH input item, return JSON: {\"items\":[{\n"
    "  \"id\": \"...\",\n"
    "  \"input_text\": \"exact input\",\n"
    "  \"canonical_jp\": \"standard kanji/kana form (e.g. おもに->主に, 売り切れゴメン->売り切れ御免)\",\n"
    "  \"reading_hiragana\": \"hiragana reading for pronunciation\",\n"
    "  \"is_menu_relevant\": true,\n"
    "  \"semantic_role\": \"one of: dish|ingredient|preparation|sauce_flavor|qualifier|course_modifier|proper_origin|proper_brand|proper_shop|meta_notice|meta_phrase\",\n"
    "  \"is_proper_noun\": false,\n"
    "  \"en\": \"concise menu-friendly English (<=5 words, NO botanical Latin, NO non-food slang)\",\n"
    "  \"zh_hans\": \"concise natural Mainland Simplified Chinese\",\n"
    "  \"zh_hant\": \"concise natural Taiwan Traditional Chinese\",\n"
    "  \"ko\": \"concise natural Korean\",\n"
    "  \"de\": \"concise natural German\",\n"
    "  \"description_en\": \"1 short diner-friendly sentence ONLY for notable dishes/regional specialties/brands; else empty string\",\n"
    "  \"aliases\": [\"common hiragana/katakana/kanji menu variants\"],\n"
    "  \"ingredient_cues\": [\"ONLY explicitly named cues from: pork,beef,chicken,seafood,shellfish,egg,dairy,wheat,alcohol,raw,spicy\"],\n"
    "  \"ambiguous_note\": \"brief note ONLY if term has 2+ conflicting menu senses (e.g. もも=thigh/round vs peach), else empty\"\n"
    "}]}.\n"
    "Rules:\n"
    "- Always interpret strictly in a Japanese restaurant/izakaya menu context (e.g. 刺し=sashimi, ピザ=pizza, 田楽=miso-glazed skewer, 唐揚げ=deep-fried karaage).\n"
    "- Set is_proper_noun=true iff semantic_role is proper_origin, proper_brand, or proper_shop.\n"
    "- Never mix scripts across languages (no Hangul in zh/de/en; no CJK in en/de).\n"
    "- Return valid JSON only, one item per input id.\n\nInputs:\n"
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
    raise RuntimeError("GEMINI_API_KEY not found in environment or ~/.config/credentials/")


def build_golden_100() -> list[dict[str, str]]:
    seen = set(GOLDEN_CORE_60)
    terms: list[dict[str, str]] = [{"term": t, "bucket": "golden_core"} for t in GOLDEN_CORE_60]

    # Sample 40 diverse additional terms from lexicon_v5 across tiers/categories
    with gzip.open(LEX_V5_PATH, "rt", encoding="utf-8") as f:
        entries = json.load(f)["entries"]
    rng = random.Random(20261204)
    pool = [
        e["canonical_term"]
        for e in entries
        if e.get("canonical_term")
        and e["canonical_term"] not in seen
        and 2 <= len(e["canonical_term"]) <= 12
    ]
    for t in rng.sample(pool, 40):
        terms.append({"term": t, "bucket": "lexicon_v5_random"})
    return terms


def validate_item(item: dict[str, Any], expected_input: str) -> list[str]:
    errs: list[str] = []
    role = item.get("semantic_role")
    if role not in ALLOWED_ROLES:
        errs.append(f"invalid_role:{role}")
    is_pn = bool(item.get("is_proper_noun"))
    if (role in PROPER_ROLES) != is_pn:
        errs.append(f"proper_noun_mismatch:role={role},flag={is_pn}")

    for lang in ("en", "zh_hans", "zh_hant", "ko", "de"):
        val = str(item.get(lang) or "").strip()
        if item.get("is_menu_relevant", True) and not val:
            errs.append(f"empty_{lang}")
        if lang in ("en", "de"):
            if CJK_RE.search(val):
                errs.append(f"cjk_leak_in_{lang}")
            if HANGUL_RE.search(val):
                errs.append(f"hangul_leak_in_{lang}")
            if LATIN_BINOMIAL_RE.search(val):
                errs.append(f"latin_binomial_in_{lang}")
        elif lang in ("zh_hans", "zh_hant"):
            if HANGUL_RE.search(val):
                errs.append(f"hangul_leak_in_{lang}")

    cues = item.get("ingredient_cues")
    if not isinstance(cues, list) or any(c not in ALLOWED_CUES for c in cues):
        errs.append(f"invalid_cues:{cues}")
    if not isinstance(item.get("aliases"), list):
        errs.append("aliases_not_list")
    return errs


def call_batch(
    client: genai.Client,
    model: str,
    batch: list[dict[str, str]],
    cache_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    payload = [{"id": str(i), "text": x["term"]} for i, x in enumerate(batch)]
    key_blob = json.dumps({"model": model, "prompt": PROMPT_HEADER, "payload": payload}, ensure_ascii=False, sort_keys=True)
    cache_key = hashlib.sha256(key_blob.encode("utf-8")).hexdigest()[:24]
    cache_file = cache_dir / f"batch_{cache_key}.json"

    if cache_file.is_file():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        return cached["items"], cached["usage"]

    cfg = types.GenerateContentConfig(
        temperature=0.0,
        response_mime_type="application/json",
        thinking_config=types.ThinkingConfig(thinking_budget=0),
    )
    resp = client.models.generate_content(
        model=model,
        contents=PROMPT_HEADER + json.dumps(payload, ensure_ascii=False),
        config=cfg,
    )
    um = getattr(resp, "usage_metadata", None)
    usage = {
        "prompt_tokens": int(getattr(um, "prompt_token_count", 0) or 0),
        "output_tokens": int(getattr(um, "candidates_token_count", 0) or 0),
        "thought_tokens": int(getattr(um, "thoughts_token_count", 0) or 0),
    }
    parsed = json.loads(resp.text)
    raw_items = parsed["items"] if isinstance(parsed, dict) and "items" in parsed else parsed
    by_id = {str(it.get("id")): it for it in raw_items if isinstance(it, dict)}

    out_items: list[dict[str, Any]] = []
    for i, src in enumerate(batch):
        it = by_id.get(str(i))
        if it is None:
            out_items.append({
                "input_text": src["term"],
                "bucket": src["bucket"],
                "validation_errors": ["missing_from_response"],
            })
            continue
        errs = validate_item(it, src["term"])
        out_items.append({
            **it,
            "input_text": src["term"],
            "bucket": src["bucket"],
            "validation_errors": errs,
        })

    cache_file.write_text(json.dumps({"items": out_items, "usage": usage}, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_items, usage


def render_html(summary: dict[str, Any], items: list[dict[str, Any]]) -> str:
    data_json = json.dumps({"summary": summary, "items": items}, ensure_ascii=False).replace("</", "<\\/")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Dictionary Refinement Golden 100 QA — gemini-3.8-flash</title>
<style>
  :root {{ --bg: #0f172a; --card: #1e293b; --muted: #94a3b8; --text: #f1f5f9; --border: #334155; --accent: #38bdf8; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); padding: 22px; line-height: 1.45; }}
  h1 {{ margin: 0 0 6px; font-size: 21px; }}
  .sub {{ color: var(--muted); font-size: 13px; margin-bottom: 18px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 10px; margin-bottom: 18px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }}
  .kpi .label {{ color: var(--muted); font-size: 12px; }}
  .kpi .val {{ font-size: 20px; font-weight: 700; margin-top: 4px; }}
  .kpi .pct {{ font-size: 11px; color: var(--accent); margin-top: 2px; }}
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
  .pn-badge {{ background: #f59e0b; color: #0f172a; }}
  .cue-badge {{ background: #7f1d1d; color: #fecaca; }}
  .ok-badge {{ background: #14532d; color: #86efac; }}
  .err-badge {{ background: #991b1b; color: #fecaca; }}
  .diff-badge {{ background: #0e7490; color: #cffafe; }}
  table {{ width: 100%; border-collapse: collapse; background: var(--card); border-radius: 10px; overflow: hidden; border: 1px solid var(--border); }}
  th, td {{ text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--border); vertical-align: top; font-size: 13px; }}
  th {{ background: #162032; color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; }}
  .jp {{ font-size: 15px; font-weight: 700; }}
  .reading {{ font-size: 11px; color: var(--muted); }}
  .aliases {{ font-size: 11px; color: #7dd3fc; margin-top: 2px; }}
  .desc {{ font-size: 12px; color: #cbd5e1; margin-top: 3px; }}
  .ambig {{ font-size: 11px; color: #fde047; margin-top: 3px; }}
  .count-bar {{ color: var(--muted); font-size: 12px; margin-left: auto; }}
</style>
</head>
<body>
  <h1>Dictionary Refinement Golden 100 QA — <code>gemini-3.8-flash</code></h1>
  <div class="sub">Top 5 Launch Languages (<code>en</code>, <code>zh-Hans</code>, <code>zh-Hant</code>, <code>ko</code>, <code>de</code>) + Explicit Proper Nouns + Reading + Ingredient Cues + Post-Validation</div>

  <div class="grid" id="kpis"></div>

  <div class="controls">
    <input id="q" type="text" placeholder="Search JP, reading, EN, ZH, KO, DE..." />
    <select id="roleFilter">
      <option value="all">All Roles</option>
      <option value="proper">Proper Nouns Only (origin/brand/shop)</option>
      <option value="dish">dish</option>
      <option value="ingredient">ingredient</option>
      <option value="preparation">preparation</option>
      <option value="sauce_flavor">sauce_flavor</option>
      <option value="qualifier">qualifier</option>
      <option value="course_modifier">course_modifier</option>
      <option value="proper_origin">proper_origin</option>
      <option value="proper_brand">proper_brand</option>
      <option value="proper_shop">proper_shop</option>
      <option value="meta_notice">meta_notice</option>
      <option value="meta_phrase">meta_phrase</option>
    </select>
    <select id="specialFilter">
      <option value="all">All Items</option>
      <option value="golden_core">Golden Core 60 Only</option>
      <option value="lexicon_v5_random">Random Lexicon v5 (40)</option>
      <option value="has_desc">Has Diner Description</option>
      <option value="has_cues">Has Ingredient Cues</option>
      <option value="has_ambig">Has Ambiguous Note</option>
      <option value="errors">Validation Errors Only</option>
    </select>
    <span class="count-bar" id="shownCount"></span>
  </div>

  <table>
    <thead>
      <tr>
        <th style="width:17%">Japanese / Reading / Aliases</th>
        <th style="width:15%">Role / Proper / Cues</th>
        <th style="width:20%">English &amp; Diner Info</th>
        <th style="width:12%">ZH-Hans (Mainland)</th>
        <th style="width:12%">ZH-Hant (Taiwan)</th>
        <th style="width:12%">Korean (KO)</th>
        <th style="width:12%">German (DE)</th>
      </tr>
    </thead>
    <tbody id="tbody"></tbody>
  </table>

<script>
const PAYLOAD = {data_json};
const S = PAYLOAD.summary;
const ITEMS = PAYLOAD.items;

function esc(s) {{
  return String(s || "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}}

function renderKpis() {{
  const cards = [
    ["Golden QA Terms", S.total_terms, `Core 60 + Random 40`],
    ["Validation Pass Rate", `${{S.valid_terms}}/${{S.total_terms}}`, `${{(S.valid_terms*100/S.total_terms).toFixed(1)}}% clean`],
    ["Proper Nouns Tagged", S.proper_noun_count, "origin / brand / shop"],
    ["Measured Tokens (100)", `${{(S.prompt_tokens+S.output_tokens).toLocaleString()}}`, `in: ${{S.prompt_tokens.toLocaleString()}} | out: ${{S.output_tokens.toLocaleString()}}`],
    ["Actual 100-Term Cost", `$${{S.cost_100_intro_usd.toFixed(4)}}`, `3.8-flash intro rate`],
    ["Est. 30k Standard Cost", `$${{S.est_30k_intro_standard_usd.toFixed(2)}}`, `Intro (to Dec 31, 2026)`],
    ["Est. 30k Batch API Cost", `$${{S.est_30k_intro_batch_usd.toFixed(2)}}`, `50% off Batch API`],
  ];
  document.getElementById("kpis").innerHTML = cards.map(([l,v,p]) =>
    `<div class="kpi"><div class="label">${{l}}</div><div class="val">${{v}}</div><div class="pct">${{p}}</div></div>`
  ).join("");
}}

function renderTable() {{
  const q = document.getElementById("q").value.trim().toLowerCase();
  const rf = document.getElementById("roleFilter").value;
  const sf = document.getElementById("specialFilter").value;
  const filtered = ITEMS.filter(it => {{
    if (rf === "proper" && !it.is_proper_noun) return false;
    if (rf !== "all" && rf !== "proper" && it.semantic_role !== rf) return false;
    if (sf === "golden_core" && it.bucket !== "golden_core") return false;
    if (sf === "lexicon_v5_random" && it.bucket !== "lexicon_v5_random") return false;
    if (sf === "has_desc" && !(it.description_en || "").trim()) return false;
    if (sf === "has_cues" && !(it.ingredient_cues || []).length) return false;
    if (sf === "has_ambig" && !(it.ambiguous_note || "").trim()) return false;
    if (sf === "errors" && !(it.validation_errors || []).length) return false;
    if (q) {{
      const hay = [it.input_text, it.canonical_jp, it.reading_hiragana, it.en, it.zh_hans, it.zh_hant, it.ko, it.de, (it.aliases||[]).join(" ")].join(" ").toLowerCase();
      if (!hay.includes(q)) return false;
    }}
    return true;
  }});
  document.getElementById("shownCount").textContent = `Showing ${{filtered.length}} of ${{ITEMS.length}} terms`;
  document.getElementById("tbody").innerHTML = filtered.map(it => {{
    const canonDiff = it.canonical_jp && it.canonical_jp !== it.input_text ? ` <span class="reading">→ ${{esc(it.canonical_jp)}}</span>` : "";
    const aliases = (it.aliases || []).filter(a => a !== it.input_text && a !== it.canonical_jp);
    const cues = (it.ingredient_cues || []).map(c => `<span class="badge cue-badge">${{esc(c)}}</span>`).join("");
    const pn = it.is_proper_noun ? `<span class="badge pn-badge">PROPER NOUN</span>` : "";
    const errs = (it.validation_errors || []).length
      ? it.validation_errors.map(e => `<span class="badge err-badge">${{esc(e)}}</span>`).join("")
      : `<span class="badge ok-badge">OK</span>`;
    return `<tr>
      <td>
        <div class="jp">${{esc(it.input_text)}}${{canonDiff}}</div>
        <div class="reading">${{esc(it.reading_hiragana || "")}}</div>
        ${{aliases.length ? `<div class="aliases">aliases: ${{esc(aliases.join(", "))}}</div>` : ""}}
      </td>
      <td>
        <span class="badge role-${{esc(it.semantic_role)}}">${{esc(it.semantic_role)}}</span>
        ${{pn}} ${{errs}}
        <div style="margin-top:4px">${{cues}}</div>
      </td>
      <td>
        <div><strong>${{esc(it.en)}}</strong></div>
        ${{it.description_en ? `<div class="desc">${{esc(it.description_en)}}</div>` : ""}}
        ${{it.ambiguous_note ? `<div class="ambig">⚠ ${{esc(it.ambiguous_note)}}</div>` : ""}}
      </td>
      <td>${{esc(it.zh_hans)}}</td>
      <td>${{esc(it.zh_hant)}}</td>
      <td>${{esc(it.ko)}}</td>
      <td>${{esc(it.de)}}</td>
    </tr>`;
  }}).join("");
}}

renderKpis();
renderTable();
document.getElementById("q").addEventListener("input", renderTable);
document.getElementById("roleFilter").addEventListener("change", renderTable);
document.getElementById("specialFilter").addEventListener("change", renderTable);
</script>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="gemini-3.8-flash")
    ap.add_argument("--batch-size", type=int, default=25)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args()

    out_dir = args.out_dir
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    terms = build_golden_100()
    batches = [terms[i:i + args.batch_size] for i in range(0, len(terms), args.batch_size)]

    client = genai.Client(api_key=load_api_key())
    t0 = time.perf_counter()
    all_items: list[dict[str, Any]] = []
    tot_in = 0
    tot_out = 0
    tot_th = 0

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [pool.submit(call_batch, client, args.model, b, cache_dir) for b in batches]
        for fut in futs:
            items, usage = fut.result()
            all_items.extend(items)
            tot_in += usage["prompt_tokens"]
            tot_out += usage["output_tokens"]
            tot_th += usage["thought_tokens"]
    elapsed = time.perf_counter() - t0

    valid_terms = sum(1 for it in all_items if not it.get("validation_errors"))
    role_counts = Counter(it.get("semantic_role") for it in all_items)
    pn_count = sum(1 for it in all_items if it.get("is_proper_noun"))

    # Exact intro pricing for gemini-3.8-flash ($0.75/1M in, $3.75/1M out)
    cost_100 = (tot_in / 1e6) * 0.75 + ((tot_out + tot_th) / 1e6) * 3.75
    scale_30k = 30000.0 / max(1, len(all_items))
    est_30k_std = cost_100 * scale_30k
    est_30k_batch = est_30k_std * 0.5

    summary = {
        "model": args.model,
        "total_terms": len(all_items),
        "valid_terms": valid_terms,
        "invalid_terms": len(all_items) - valid_terms,
        "proper_noun_count": pn_count,
        "role_counts": dict(role_counts),
        "prompt_tokens": tot_in,
        "output_tokens": tot_out,
        "thought_tokens": tot_th,
        "elapsed_seconds": round(elapsed, 2),
        "cost_100_intro_usd": round(cost_100, 5),
        "est_30k_intro_standard_usd": round(est_30k_std, 2),
        "est_30k_intro_batch_usd": round(est_30k_batch, 2),
    }

    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "golden100_refined.json").write_text(json.dumps(all_items, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "index.html").write_text(render_html(summary, all_items), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\n--- Validation Errors (if any) ---")
    for it in all_items:
        if it.get("validation_errors"):
            print(f"  {it['input_text']}: {it['validation_errors']}")


if __name__ == "__main__":
    main()
