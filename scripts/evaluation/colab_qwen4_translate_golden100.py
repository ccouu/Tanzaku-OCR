#!/usr/bin/env python3
"""Run the exact Golden-100 5-language menu translation benchmark on the warm Colab Qwen4-35B-A3B server."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import time
from typing import Any
import urllib.request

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


def call_batch(endpoint: str, model: str, batch: list[dict[str, str]]) -> tuple[list[dict[str, Any]], dict[str, Any], float, str]:
    prompt = PROMPT_HEADER + json.dumps(batch, ensure_ascii=False)
    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 8192,
        "response_format": {"type": "json_object"},
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": prompt}],
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    raw = str(data["choices"][0]["message"].get("content") or "")
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    obj = json.loads(cleaned)
    items = obj.get("items", []) if isinstance(obj, dict) else []
    return items, (data.get("usage") or {}), dt, raw


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs-json", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--endpoint", default="http://127.0.0.1:8000/v1/chat/completions")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--batch-size", type=int, default=20)
    args = ap.parse_args()

    inputs: list[dict[str, str]] = json.loads(args.inputs_json.read_text(encoding="utf-8"))
    all_items: list[dict[str, Any]] = []
    total_dt = 0.0
    total_in = 0
    total_out = 0
    errors: list[str] = []

    for start in range(0, len(inputs), args.batch_size):
        batch = inputs[start : start + args.batch_size]
        try:
            items, usage, dt, _ = call_batch(args.endpoint, args.model, batch)
            total_dt += dt
            total_in += int(usage.get("prompt_tokens", 0))
            total_out += int(usage.get("completion_tokens", 0))
            all_items.extend(items)
            print(
                f"[QWEN4-TRANS] batch {start//args.batch_size + 1}/{(len(inputs)+args.batch_size-1)//args.batch_size}: "
                f"got={len(items)}/{len(batch)} dt={dt:.2f}s tok_out={usage.get('completion_tokens')}",
                flush=True,
            )
        except Exception as e:
            errors.append(f"batch_{start}: {e}")
            print(f"[QWEN4-TRANS] ERROR batch {start}: {e}", flush=True)

    out = {
        "model": args.model,
        "total_inputs": len(inputs),
        "total_outputs": len(all_items),
        "total_latency_sec": round(total_dt, 3),
        "terms_per_sec": round(len(all_items) / max(total_dt, 1e-6), 2),
        "total_prompt_tokens": total_in,
        "total_completion_tokens": total_out,
        "errors": errors,
        "items": all_items,
    }
    args.out_json.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[DONE] {len(all_items)}/{len(inputs)} terms in {total_dt:.2f}s ({out['terms_per_sec']} terms/s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
