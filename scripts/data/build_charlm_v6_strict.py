#!/usr/bin/env python3
"""Build strictly curated data/processed/lexicon/char_lm_4g_v6_strict_2330.json.gz:
- Strict deterministic hygiene (strips dotted leaders, rejects unbalanced parens/brackets,
  price/tax fragments, boilerplate notices, and non-Japanese text).
- Strict held-out restaurant exclusion (225 held-out restaurant IDs).
- Auto-accepts multi-restaurant (>=2 distinct restaurants) and Lexicon v6 exact matches.
- Runs text-only Gemini 3.8 Flash KEEP/DROP curation over ALL remaining singletons (both low
  and high perplexity) so every single new CharLM phrase is clean, complete, and menu-meaningful.
"""
from __future__ import annotations

from collections import Counter, defaultdict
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
OUT_CHARLM_V6_STRICT = ROOT / "data/processed/lexicon/char_lm_4g_v6_strict_2330.json.gz"
OUT_AUDIT = ROOT / "data/processed/lexicon/char_lm_v6_strict_audit_20261209.json"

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
LEADER_RE = re.compile(r"(?:[・\.]{2,}|…+)")
TRAILING_PRICE_RE = re.compile(r"[\s・\-ー]*(?:各[\s]*)?(?:[¥￥]\s*[0-9,]+|[0-9,]+\s*(?:円|えん|yen|YEN))[\s]*$")
BAD_SUBSTR = (
    "#NAME?", "http", "www.", "TEL", "tel", "instagram", "Instagram",
    "ご予約", "お受けしておりません", "変更可能", "のお客様",
    "食べ放題", "飲み放題", "分制", "写真はイメージ", "営業時間",
    "ラストオーダー", "定休日", "仕入れ状況により", "アレルギー",
    "スタッフまで", "お申し付け", "領収証", "領収書", "硬貨", "返却口",
    "場合がございます", "お時間頂", "グランドメニュー", "税込", "税抜", "税別",
    "円引き", "お会計", "お席", "チャージ", "お通し代",
)
BAD_CHARS = set("。！？!?#%@※♡♥★☆♪♫")
STRIP_CHARS = " \t\r\n\"'`*_~^#=|<>・●◆★☆■□▲△▼▽※♪♫◎○◇【】「」『』《》〈〉[]、。―ー-"


def has_unbalanced_brackets(s: str) -> bool:
    for op, cl in (("(", ")"), ("「", "」"), ("『", "』"), ("【", "】"), ("《", "》"), ("〈", "〉"), ("[", "]")):
        if s.count(op) != s.count(cl):
            return True
    return False


def clean_item_strict(raw: str, vocab_set: set[str]) -> str | None:
    s = CTRL_RE.sub("", raw)
    s = normalize_digits(normalize_parentheses(s))
    s = LEADER_RE.sub(" ", s)
    s = TRAILING_PRICE_RE.sub("", s)
    s = s.strip(STRIP_CHARS).strip()
    s = re.sub(r"\s+", " ", s)
    if not (2 <= len(s) <= 22):
        return None
    if has_unbalanced_brackets(s):
        return None
    if PURE_NUM_RE.match(s) or not JP_RE.search(s):
        return None
    if any(b in s for b in BAD_SUBSTR) or any(ch in BAD_CHARS for ch in s):
        return None
    if any(ch not in vocab_set for ch in s):
        return None
    return s


def filter_batch(
    client: genai.Client,
    batch: list[str],
    model_name: str = "gemini-3.8-flash",
) -> tuple[set[str], int, int]:
    numbered = "\n".join(f"{i+1}. {t}" for i, t in enumerate(batch))
    prompt = (
        "You are strictly curating a Japanese restaurant menu character language model.\n"
        "For each numbered string below, decide KEEP or DROP:\n"
        "- KEEP: ONLY complete, clean, meaningful Japanese dish names, drink/sake/wine names, ingredients, cooking styles, or natural menu item labels.\n"
        "- DROP: ANY truncated/incomplete line-wrapped fragment (missing start or end of a sentence), price/tax/portion-only clutter, typos/nonsense, boilerplate notices, store/person/city names alone, ticket-machine/UI text, or non-Japanese text.\n"
        "When in doubt, DROP. Return ONLY the numbers to KEEP as a JSON array of integers, e.g. [1, 3, 5]. No prose.\n\n"
        + numbered
    )
    for attempt in range(3):
        try:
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
                idxs = json.loads(m.group(0))
                for idx in idxs:
                    if isinstance(idx, int) and 1 <= idx <= len(batch):
                        kept.add(batch[idx - 1])
            return kept, in_tok, out_tok
        except Exception:
            if attempt == 2:
                return set(), 0, 0
            time.sleep(1.5 * (attempt + 1))
    return set(), 0, 0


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
            c = clean_item_strict(str(r.get("canonical_text") or r.get("original_text") or ""), vocab_set)
            if c:
                term_rids[c].add(rid)
                kept += 1
        source_counts[sname] = kept

    auto_keep: dict[str, int] = {}
    all_singletons: list[str] = []
    auto_stats = Counter()

    for term, rids in sorted(term_rids.items()):
        if len(rids) >= 2:
            auto_keep[term] = min(len(rids), 5)
            auto_stats["multi_rest"] += 1
        elif term in lex6:
            auto_keep[term] = 1
            auto_stats["in_lex6"] += 1
        else:
            all_singletons.append(term)

    print(
        f"[HYGIENE] total_unique={len(term_rids):,} | auto_keep={len(auto_keep):,} ({dict(auto_stats)}) | "
        f"singletons_for_llm={len(all_singletons):,}",
        flush=True,
    )

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    batch_size = 120
    batches = [all_singletons[i : i + batch_size] for i in range(0, len(all_singletons), batch_size)]
    llm_kept: set[str] = set()
    tot_in = tot_out = 0
    done = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(filter_batch, client, b) for b in batches]
        for fut in as_completed(futs):
            kset, itok, otok = fut.result()
            llm_kept.update(kset)
            tot_in += itok
            tot_out += otok
            done += 1
            if done % 60 == 0 or done == len(batches):
                print(
                    f"[LLM] {done}/{len(batches)} batches | kept={len(llm_kept):,} | in={tot_in:,} out={tot_out:,} ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

    llm_dropped = [t for t in all_singletons if t not in llm_kept]
    final_terms: dict[str, int] = dict(auto_keep)
    for t in llm_kept:
        final_terms[t] = 1

    with gzip.open(CHARLM_V5, "rt", encoding="utf-8") as f:
        lm_obj: dict[str, Any] = json.load(f)

    lm_obj["vocab_chars"] = vocab_chars
    lm_obj["vocab_sha256"] = vocab_sha
    uni: dict[str, int] = lm_obj["uni"]
    bi: dict[str, dict[str, int]] = lm_obj["bi"]
    tri: dict[str, dict[str, int]] = lm_obj["tri"]
    quad: dict[str, dict[str, int]] = lm_obj["quad"]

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
    prov["v6_strict_builder"] = "build_charlm_v6_strict.py"
    prov["vocab_size"] = len(vocab_chars)
    prov["v6_strict_train_sources"] = source_counts
    prov["v6_strict_heldout_rids_excluded"] = len(heldout_rids)
    prov["v6_strict_auto_keep_stats"] = dict(auto_stats)
    prov["v6_strict_singletons_tested"] = len(all_singletons)
    prov["v6_strict_llm_kept"] = len(llm_kept)
    prov["v6_strict_llm_dropped"] = len(llm_dropped)
    prov["v6_strict_final_unique_terms"] = len(final_terms)
    prov["v6_strict_final_weighted_cap5"] = weighted_total
    lm_obj["provenance"] = prov

    with gzip.open(OUT_CHARLM_V6_STRICT, "wt", encoding="utf-8", compresslevel=6) as f:
        json.dump(lm_obj, f, ensure_ascii=False, separators=(",", ":"))

    check_lm = ImmutableCharNGramLM.load_gz(OUT_CHARLM_V6_STRICT)
    audit = {
        "out_path": str(OUT_CHARLM_V6_STRICT),
        "vocab_size": check_lm.vocab_size,
        "uni": len(uni),
        "bi": len(bi),
        "tri": len(tri),
        "quad": len(quad),
        "source_counts": source_counts,
        "auto_stats": dict(auto_stats),
        "llm_tested": len(all_singletons),
        "llm_kept": len(llm_kept),
        "llm_dropped": len(llm_dropped),
        "llm_tokens_in": tot_in,
        "llm_tokens_out": tot_out,
        "sample_kept": sorted(llm_kept)[1000:1025],
        "sample_dropped": llm_dropped[1000:1030],
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    OUT_AUDIT.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[DONE] Saved {OUT_CHARLM_V6_STRICT} ({OUT_CHARLM_V6_STRICT.stat().st_size/1e6:.2f} MB) | "
        f"tri={len(tri):,} quad={len(quad):,} | kept={len(llm_kept):,}/{len(all_singletons):,} | "
        f"dropped={len(llm_dropped):,} ({audit['elapsed_sec']}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
