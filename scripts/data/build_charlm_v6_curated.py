#!/usr/bin/env python3
"""Build curated candidate data/processed/lexicon/char_lm_4g_v6_2330.json.gz:
1. Patches ALL missed TRAIN-only menu batches (Batch 8 train + newly recovered Rank-5 MNv4 train OK
   + any prior train crops) with strict held-out restaurant exclusion.
2. Syncs CharLM vocab from 2,326 -> 2,330 chars (adding 嵐, 杜, 茨, 駒).
3. Applies deterministic hygiene + per-restaurant sub-linear capping (cap=5).
4. Runs a text-only Gemini 3.8 Flash nonsense/fragment filter on high-perplexity singletons (ppl >= 150)
   so broken fragments, ticket-machine noise, and nonsense are pruned before n-gram insertion.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

from google import genai
from google.genai import types

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.recognition.char_lm_beam import ImmutableCharNGramLM
from src.recognition.label_normalization import normalize_digits, normalize_parentheses

CHARLM_V5 = ROOT / "data/processed/lexicon/char_lm_4g_v5_2326.json.gz"
LEX_V6 = ROOT / "data/processed/lexicon/lexicon_index_v6_20261204.json.gz"
VOCAB_2330 = ROOT / "checkpoints/l5_v02/vocab.json"
OUT_CHARLM_V6 = ROOT / "data/processed/lexicon/char_lm_4g_v6_2330.json.gz"
OUT_AUDIT = ROOT / "data/processed/lexicon/char_lm_v6_curated_audit_20261209.json"

HELDOUT_MANIFESTS = [
    ROOT / "data/processed/recognition/clean_heldout_v3_20261203/clean_heldout_v3.jsonl",
    ROOT / "outputs/recognition/training_runs/l4_v15_batch7_20261203/evaluation/_b7_heldout_tmp.jsonl",
    ROOT / "outputs/recognition/training_runs/l5_v03_mnv4_r5new_5ep_20261209/manifests/val_eval.jsonl",
]

TRAIN_SOURCES = [
    ("b8_train", ROOT / "outputs/recognition/training_runs/l5_v03_mnv4_r5new_5ep_20261209/manifests/b8_1x_clean.jsonl"),
    ("r5_mnv4_new", ROOT / "outputs/recognition/training_runs/l5_v03_mnv4_r5new_5ep_20261209/manifests/r5_mnv4_new_train_ok.jsonl"),
    ("prior_train", ROOT / "outputs/recognition/training_runs/l5_v03_mnv4_r5new_5ep_20261209/manifests/prior_1x_clean.jsonl"),
]

JP_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff]")
CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")
PURE_NUM_RE = re.compile(r"^[\s0-9.,¥￥円()（）/\-~〜・&＆+%!！?？:：]+$")
BAD_SUBSTR = (
    "#NAME?", "http", "www.", "TEL", "tel", "instagram", "Instagram",
    "ご予約", "お受けしておりません", "変更可能", "のお客様",
    "食べ放題", "飲み放題", "分制", "写真はイメージ", "営業時間",
    "ラストオーダー", "定休日", "仕入れ状況により", "アレルギー",
    "スタッフまで", "お申し付け", "領収証", "領収書", "硬貨", "返却口",
)
BAD_CHARS = set("。！？!?#%@※♡♥★☆♪♫")
STRIP_CHARS = " \t\r\n\"'`*_~^#=|<>・●◆★☆■□▲△▼▽※♪♫◎○◇【】「」『』《》〈〉[]()、。"


def clean_item(raw: str, vocab_set: set[str]) -> str | None:
    s = CTRL_RE.sub("", raw).strip(STRIP_CHARS).strip()
    s = re.sub(r"\s+", " ", s)
    s = normalize_digits(normalize_parentheses(s))
    if not (2 <= len(s) <= 24):
        return None
    if PURE_NUM_RE.match(s) or not JP_RE.search(s):
        return None
    if any(b in s for b in BAD_SUBSTR) or any(ch in BAD_CHARS for ch in s):
        return None
    if any(ch not in vocab_set for ch in s):
        return None
    return s


def filter_high_ppl_batch(
    client: genai.Client,
    batch: list[str],
    model_name: str = "gemini-3.8-flash",
) -> tuple[set[str], int, int]:
    numbered = "\n".join(f"{i+1}. {t}" for i, t in enumerate(batch))
    prompt = (
        "You are curating a Japanese restaurant menu character language model.\n"
        "For each numbered string below, decide KEEP or DROP:\n"
        "- KEEP: genuine Japanese dish, drink, sake/shochu/wine brand, ingredient, flavor, cooking style, course name, or natural Japanese menu phrase.\n"
        "- DROP: broken/truncated OCR fragments (missing start/end), typos/nonsense, ticket-machine/signage/UI text, random person names, phone/address/boilerplate, or non-menu noise.\n"
        "Return ONLY the numbers of strings to KEEP as a JSON array of integers, e.g. [1, 3, 5]. No prose.\n\n"
        + numbered
    )
    resp = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.0,
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        ),
    )
    txt = (resp.text or "").strip()
    usage = getattr(resp, "usage_metadata", None)
    in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
    out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
    m = re.search(r"\[[\s\d,]*\]", txt)
    kept: set[str] = set()
    if m:
        try:
            idxs = json.loads(m.group(0))
            for idx in idxs:
                if isinstance(idx, int) and 1 <= idx <= len(batch):
                    kept.add(batch[idx - 1])
        except Exception:
            pass
    return kept, in_tok, out_tok


def main() -> None:
    t0 = time.perf_counter()
    vocab_obj = json.loads(VOCAB_2330.read_text(encoding="utf-8"))
    vocab_chars: list[str] = list(vocab_obj["characters"])
    vocab_set = set(vocab_chars)
    vocab_sha = hashlib.sha256(VOCAB_2330.read_bytes()).hexdigest()

    heldout_rids: set[str] = set()
    for hp in HELDOUT_MANIFESTS:
        if hp.exists():
            for m in re.findall(r"1000\d{8}", hp.read_text(encoding="utf-8")):
                heldout_rids.add(m)

    with gzip.open(LEX_V6, "rt", encoding="utf-8") as f:
        lex6 = {(e.get("canonical_term") or e.get("display_term") or "").strip() for e in json.load(f)["entries"]}

    # 1. Gather all missed + prior TRAIN-only menu strings (deduped per restaurant)
    term_rids: dict[str, set[str]] = defaultdict(set)
    source_counts: dict[str, int] = {}
    for sname, spath in TRAIN_SOURCES:
        kept = 0
        for line in spath.read_text(encoding="utf-8").splitlines():
            if not line:
                continue
            r = json.loads(line)
            if r.get("split") != "train" or r.get("is_negative"):
                continue
            pid = str(r.get("parent_id") or r.get("record_id") or "")
            m = re.search(r"1000\d{8}", pid)
            rid = m.group(0) if m else pid
            if rid in heldout_rids:
                continue
            c = clean_item(str(r.get("canonical_text") or r.get("original_text") or ""), vocab_set)
            if c:
                term_rids[c].add(rid)
                kept += 1
        source_counts[sname] = kept

    # 2. Perplexity gate using CharLM v5
    lm5 = ImmutableCharNGramLM.load_gz(CHARLM_V5)
    auto_keep: dict[str, int] = {}
    high_ppl_singletons: list[tuple[float, str]] = []
    auto_stats = Counter()

    for term, rids in term_rids.items():
        w = min(len(rids), 5)
        if len(rids) >= 2:
            auto_keep[term] = w
            auto_stats["multi_rest"] += 1
        elif term in lex6:
            auto_keep[term] = 1
            auto_stats["in_lex6"] += 1
        else:
            lp = lm5.score_seq(term, digit_neutral=True)
            ppl = math.exp(-lp / max(1, len(term)))
            if ppl < 150.0:
                auto_keep[term] = 1
                auto_stats["low_ppl_lt150"] += 1
            else:
                high_ppl_singletons.append((ppl, term))

    high_ppl_singletons.sort(reverse=True)
    singleton_terms = [t for _, t in high_ppl_singletons]
    print(
        f"[GATE] auto_keep={len(auto_keep):,} ({dict(auto_stats)}) | "
        f"high_ppl_singletons(>=150)={len(singleton_terms):,}",
        flush=True,
    )

    # 3. Text-only Gemini 3.8 Flash nonsense/fragment filter on high-perplexity singletons
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    batch_size = 120
    batches = [singleton_terms[i : i + batch_size] for i in range(0, len(singleton_terms), batch_size)]
    llm_kept: set[str] = set()
    tot_in = tot_out = 0
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(filter_high_ppl_batch, client, b) for b in batches]
        for fut in as_completed(futs):
            kset, itok, otok = fut.result()
            llm_kept.update(kset)
            tot_in += itok
            tot_out += otok

    llm_dropped = [t for t in singleton_terms if t not in llm_kept]
    print(
        f"[LLM FILTER] {len(batches)} text-only calls | kept={len(llm_kept):,} | dropped={len(llm_dropped):,} "
        f"| tokens in={tot_in:,} out={tot_out:,}",
        flush=True,
    )

    final_terms: dict[str, int] = dict(auto_keep)
    for t in llm_kept:
        final_terms[t] = 1

    # 4. Update CharLM v5 n-gram tables -> CharLM v6 (2,330 chars)
    with gzip.open(CHARLM_V5, "rt", encoding="utf-8") as f:
        lm_obj: dict[str, Any] = json.load(f)

    lm_obj["vocab_chars"] = vocab_chars
    lm_obj["vocab_sha256"] = vocab_sha
    uni: dict[str, int] = lm_obj["uni"]
    bi: dict[str, dict[str, int]] = lm_obj["bi"]
    tri: dict[str, dict[str, int]] = lm_obj["tri"]
    quad: dict[str, dict[str, int]] = lm_obj["quad"]

    # Ensure all 2,330 chars exist in unigram table
    for ch in vocab_chars:
        uni.setdefault(ch, 1)

    weighted_total = 0
    for term, weight in sorted(final_terms.items()):
        p3 = p2 = p1 = "<BOS>"
        for ch in term:
            if ch not in vocab_set:
                p3 = p2 = p1 = "<UNK>"
                continue
            uni[ch] = uni.get(ch, 0) + weight
            b_row = bi.setdefault(p1, {})
            b_row[ch] = b_row.get(ch, 0) + weight
            k2 = f"{p2}\t{p1}"
            t_row = tri.setdefault(k2, {})
            t_row[ch] = t_row.get(ch, 0) + weight
            k3 = f"{p3}\t{p2}\t{p1}"
            q_row = quad.setdefault(k3, {})
            q_row[ch] = q_row.get(ch, 0) + weight
            ctx_ch = "<DIG>" if ("0" <= ch <= "9") else ch
            p3, p2, p1 = p2, p1, ctx_ch
        weighted_total += weight

    prov = dict(lm_obj.get("provenance") or {})
    prov["v6_builder"] = "build_charlm_v6_curated.py"
    prov["vocab_size"] = len(vocab_chars)
    prov["v6_train_sources"] = source_counts
    prov["v6_heldout_rids_excluded"] = len(heldout_rids)
    prov["v6_auto_keep_stats"] = dict(auto_stats)
    prov["v6_high_ppl_singletons_tested"] = len(singleton_terms)
    prov["v6_llm_kept"] = len(llm_kept)
    prov["v6_llm_dropped"] = len(llm_dropped)
    prov["v6_final_unique_terms_added"] = len(final_terms)
    prov["v6_final_weighted_cap5"] = weighted_total
    lm_obj["provenance"] = prov

    with gzip.open(OUT_CHARLM_V6, "wt", encoding="utf-8", compresslevel=6) as f:
        json.dump(lm_obj, f, ensure_ascii=False, separators=(",", ":"))

    # Verify loadable via ImmutableCharNGramLM
    check_lm = ImmutableCharNGramLM.load_gz(OUT_CHARLM_V6)
    audit = {
        "out_path": str(OUT_CHARLM_V6),
        "vocab_size": check_lm.vocab_size,
        "uni": len(uni),
        "bi": len(bi),
        "tri": len(tri),
        "quad": len(quad),
        "source_counts": source_counts,
        "auto_stats": dict(auto_stats),
        "llm_tested": len(singleton_terms),
        "llm_kept": len(llm_kept),
        "llm_dropped": len(llm_dropped),
        "llm_tokens_in": tot_in,
        "llm_tokens_out": tot_out,
        "sample_kept": sorted(llm_kept)[:25],
        "sample_dropped": llm_dropped[:40],
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    OUT_AUDIT.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[DONE] Saved {OUT_CHARLM_V6} ({OUT_CHARLM_V6.stat().st_size/1e6:.2f} MB) in {audit['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
