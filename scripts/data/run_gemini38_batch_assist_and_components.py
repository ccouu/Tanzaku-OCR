#!/usr/bin/env python3
"""Submit, monitor, and download Gemini 3.8 Flash Batch API (50% off) jobs for:
  1. `gemini_assist_queue.jsonl` (4,843 uncertain / rare-cut / katakana-leak terms)
  2. `harvested_new_components.json` (freq >= 2 reusable new components)

Uses `gemini-3.8-flash` with `thinkingBudget=0`, `temperature=0.0`, JSON output.
Never modifies production `lexicon_v5` or `culinary_menu_v5.db`.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from google import genai
from google.genai import types

DEEPSEEK_DIR = ROOT / "outputs/recognition/evaluation/ad_hoc/dict_refine_deepseek_full_20261204"
OUT_DIR = ROOT / "outputs/recognition/evaluation/ad_hoc/dict_refine_gemini38_batch_20261204"

PURE_NUM_COUNTER_RE = re.compile(r"^[0-9０-９.,/~\-〜]+(?:g|G|kg|ml|mL|cc|L|円|年|本|個|枚|切|貫|合|名|人前|分|時間|%|％)?$")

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
    "  \"en\": \"concise menu English (<=6 words, no Latin binomials, translate rare cuts/fish accurately)\",\n"
    "  \"zh_hans\": \"natural Mainland Simplified Chinese (translate all katakana/romaji, no Japanese kana)\",\n"
    "  \"zh_hant\": \"natural Taiwan Traditional Chinese\",\n"
    "  \"ko\": \"natural Korean\",\n"
    "  \"de\": \"natural German\",\n"
    "  \"description_en\": \"1 short diner sentence ONLY if is_notable_specialty=true or proper_brand; else empty\",\n"
    "  \"aliases\": [\"common kana/kanji variants\"],\n"
    "  \"ingredient_cues\": [\"ONLY explicit cues from: pork,beef,chicken,seafood,shellfish,egg,dairy,wheat,alcohol,raw,spicy\"],\n"
    "  \"components\": [{\"text\": \"exact reusable substring\", \"role\": \"same role enum\"}]\n"
    "}]}.\n"
    "Rules:\n"
    "- Set keep_in_dictionary=false for one-off marketing slogans, non-menu junk, or gibberish.\n"
    "- Translate rare Japanese butcher cuts (e.g. クリミ=shoulder clod/嫩肩里肌), local fish (e.g. こまい=saffron cod/冰下魚), and sake/shochu brands accurately.\n"
    "- Set is_proper_noun=true for proper_origin, proper_brand, proper_shop (or branded dish/drink).\n"
    "- Never leave Japanese katakana or romaji untranslated inside zh_hans/zh_hant.\n"
    "- Return valid JSON only.\n\nInputs:\n"
)


def load_gemini_key() -> str:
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


def build_jsonl_requests(
    items: list[dict[str, Any]],
    batch_size: int,
    jsonl_path: Path,
    meta_path: Path,
) -> tuple[int, int]:
    """Write Gemini Batch API JSONL file and batch-key->inputs mapping."""
    key_map: dict[str, list[dict[str, Any]]] = {}
    n_reqs = 0
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for i in range(0, len(items), batch_size):
            chunk = items[i : i + batch_size]
            req_key = f"req_{n_reqs:04d}"
            payload = [{"id": str(j), "text": x["term"]} for j, x in enumerate(chunk)]
            key_map[req_key] = chunk
            line_obj = {
                "key": req_key,
                "request": {
                    "contents": [{"parts": [{"text": PROMPT_HEADER + json.dumps(payload, ensure_ascii=False)}]}],
                    "generationConfig": {
                        "temperature": 0.0,
                        "responseMimeType": "application/json",
                        "thinkingConfig": {"thinkingBudget": 0},
                    },
                },
            }
            f.write(json.dumps(line_obj, ensure_ascii=False) + "\n")
            n_reqs += 1
    meta_path.write_text(json.dumps(key_map, ensure_ascii=False), encoding="utf-8")
    return len(items), n_reqs


def submit_jobs(model: str, batch_size: int, min_comp_freq: int) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    client = genai.Client(api_key=load_gemini_key())

    # 1. Load Gemini assist queue (4,843 terms)
    assist_items: list[dict[str, Any]] = []
    seen_assist: set[str] = set()
    for line in (DEEPSEEK_DIR / "gemini_assist_queue.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        t = (r.get("input_text") or "").strip()
        if t and t not in seen_assist:
            seen_assist.add(t)
            assist_items.append({"term": t, "source_tier": r.get("source_tier", ""), "assist_reason": r.get("assist_reason", "")})

    # 2. Load harvested new components (freq >= min_comp_freq, excluding pure numbers/counters)
    raw_comps = json.loads((DEEPSEEK_DIR / "harvested_new_components.json").read_text(encoding="utf-8"))
    comp_items: list[dict[str, Any]] = []
    seen_comp: set[str] = set()
    for c in raw_comps:
        t = (c.get("text") or "").strip()
        if c.get("freq", 0) < min_comp_freq or not t or t in seen_comp or t in seen_assist:
            continue
        if PURE_NUM_COUNTER_RE.match(t):
            continue
        seen_comp.add(t)
        comp_items.append({"term": t, "role_hint": c.get("role", ""), "freq": c.get("freq", 0)})

    jobs_meta: dict[str, Any] = {"model": model, "batch_size": batch_size, "jobs": {}}

    for job_label, item_list in [("assist_queue", assist_items), ("harvested_components", comp_items)]:
        jsonl_path = OUT_DIR / f"{job_label}_requests.jsonl"
        meta_path = OUT_DIR / f"{job_label}_keymap.json"
        n_terms, n_reqs = build_jsonl_requests(item_list, batch_size, jsonl_path, meta_path)

        uploaded = client.files.upload(
            file=str(jsonl_path),
            config=types.UploadFileConfig(display_name=f"dict_{job_label}_20261204", mime_type="jsonl"),
        )
        batch_job = client.batches.create(
            model=model,
            src=uploaded.name,
            config=types.CreateBatchJobConfig(display_name=f"dict_refine_{job_label}_20261204"),
        )
        jobs_meta["jobs"][job_label] = {
            "job_name": batch_job.name,
            "state": str(batch_job.state),
            "uploaded_file": uploaded.name,
            "n_terms": n_terms,
            "n_requests": n_reqs,
            "jsonl_path": str(jsonl_path),
            "keymap_path": str(meta_path),
        }
        print(f"Submitted {job_label}: {n_terms} terms ({n_reqs} batch reqs) -> {batch_job.name} [{batch_job.state}]")

    (OUT_DIR / "batch_jobs.json").write_text(json.dumps(jobs_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved job registry to {OUT_DIR / 'batch_jobs.json'}")


def check_status(download_if_done: bool = False) -> None:
    reg_path = OUT_DIR / "batch_jobs.json"
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    client = genai.Client(api_key=load_gemini_key())

    for label, info in reg["jobs"].items():
        job = client.batches.get(name=info["job_name"])
        state = str(job.state)
        info["state"] = state
        print(f"{label:22s} | {info['job_name']} | state={state} | terms={info['n_terms']} ({info['n_requests']} reqs)")
        if download_if_done and "SUCCEEDED" in state:
            dest_file = getattr(getattr(job, "dest", None), "file_name", None)
            if dest_file:
                raw_bytes = client.files.download(file=dest_file)
                out_raw = OUT_DIR / f"{label}_responses.jsonl"
                out_raw.write_bytes(raw_bytes)
                info["responses_jsonl"] = str(out_raw)
                parsed_out = OUT_DIR / f"{label}_parsed.jsonl"
                n_ok = _parse_batch_responses(out_raw, Path(info["keymap_path"]), parsed_out)
                info["parsed_jsonl"] = str(parsed_out)
                info["parsed_terms"] = n_ok
                print(f"  -> Downloaded & parsed {n_ok}/{info['n_terms']} terms to {parsed_out}")

    reg_path.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")


def _parse_batch_responses(resp_jsonl: Path, keymap_path: Path, out_jsonl: Path) -> int:
    keymap = json.loads(keymap_path.read_text(encoding="utf-8"))
    written = 0
    with open(out_jsonl, "w", encoding="utf-8") as fout:
        for line in resp_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            req_key = row.get("key")
            chunk = keymap.get(req_key, [])
            resp = row.get("response") or {}
            cands = resp.get("candidates") or []
            if not cands:
                continue
            parts = (cands[0].get("content") or {}).get("parts") or []
            if not parts:
                continue
            txt = parts[0].get("text") or ""
            try:
                parsed = json.loads(txt)
                items = parsed["items"] if isinstance(parsed, dict) and "items" in parsed else parsed
                by_id = {str(it.get("id")): it for it in items if isinstance(it, dict)}
                for j, src in enumerate(chunk):
                    it = by_id.get(str(j))
                    if it is not None:
                        it["input_text"] = src["term"]
                        it["gemini_refined"] = True
                        fout.write(json.dumps(it, ensure_ascii=False) + "\n")
                        written += 1
            except Exception:
                continue
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--action", choices=("submit", "status", "download"), default="submit")
    ap.add_argument("--model", default="gemini-3.8-flash")
    ap.add_argument("--batch-size", type=int, default=25)
    ap.add_argument("--min-comp-freq", type=int, default=2)
    args = ap.parse_args()

    if args.action == "submit":
        submit_jobs(args.model, args.batch_size, args.min_comp_freq)
    elif args.action == "status":
        check_status(download_if_done=False)
    elif args.action == "download":
        check_status(download_if_done=True)


if __name__ == "__main__":
    main()
