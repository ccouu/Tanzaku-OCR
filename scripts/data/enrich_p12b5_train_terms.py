"""Text-only Gemini term + component + English translation enrichment for all un-enriched
Phase 1 + Phase 2 + Batch 5 TRAIN Rating 3-5 menu strings (zero image tokens, candidate-only).

Outputs:
  - data/processed/recognition/p1_p2_b5_train_term_candidates_20261201.jsonl
    (exact same candidate-only schema as Batch 6 term_candidates.jsonl)
  - data/processed/recognition/p1_p2_b5_train_term_enrichment_summary.json
    (including exact measured SDK prompt/output token counts)
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import time
from typing import Any

from google import genai
from google.genai import types

ROOT = Path(r"D:\profolio\japanese_translation")
LABELS_2259 = ROOT / "reviews/menu_2259_manual_labels.json"
BATCH6_TC = ROOT / "data/processed/recognition/retty_quality_batch6_ppv6_20261130/ppv6_crops_r35/term_candidates.jsonl"
OUT_JSONL = ROOT / "data/processed/recognition/p1_p2_b5_train_term_candidates_20261201.jsonl"
OUT_SUMMARY = ROOT / "data/processed/recognition/p1_p2_b5_train_term_enrichment_summary.json"

MANIFESTS = [
    ("phase1", ROOT / "outputs/recognition/training_runs/l2_phase1_8232_5ep_20261127/manifests/phase1_train_ppv6.jsonl"),
    ("phase2", ROOT / "outputs/recognition/training_runs/l2_v08_fixed_real30_2ep_20261128/manifests/phase2_train_ppv6_fixed.jsonl"),
    ("batch5", ROOT / "outputs/recognition/training_runs/l2_retty_batch5_200x7_20261128/manifests/batch5_train_ppv6.jsonl"),
]

MODEL_NAME = "gemini-3.8-flash"
BATCH_SIZE = 80
WORKERS = 6
JP_EN_RE = re.compile(r"[一-龥ぁ-んァ-ンa-zA-Z]{2,}")

SYSTEM_PROMPT = (
    "You are a Japanese restaurant menu culinary term extractor. "
    "For each numbered menu line, extract clean Japanese/English culinary dish names, ingredients, "
    "drinks, or menu phrases (ignoring dot-leaders, prices, decorative symbols, phone numbers, and noise). "
    "Return ONLY valid JSON: a list of objects, one per input index, with schema:\n"
    '[{"i": 0, "terms": [{"text": "exact substring from line", "components": ["sub1", "sub2"], "translation": "concise English"}]}]\n'
    "If a line has no culinary/menu term, return \"terms\": []. Do not wrap in markdown."
)


def extract_json_array(raw: str) -> list[dict[str, Any]]:
    s = raw.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    start = s.find("[")
    end = s.rfind("]")
    if start < 0 or end <= start:
        raise ValueError("No JSON array found")
    return json.loads(s[start : end + 1])


def process_batch(client: genai.Client, batch_idx: int, items: list[tuple[str, list[str]]]) -> dict[str, Any]:
    lines_txt = "\n".join(f"{i}: {txt}" for i, (txt, _) in enumerate(items))
    prompt = f"{SYSTEM_PROMPT}\n\nLines:\n{lines_txt}"
    last_err = None
    for attempt in range(3):
        try:
            resp = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                ),
            )
            parsed = extract_json_array(resp.text or "")
            by_i = {int(obj["i"]): obj.get("terms") or [] for obj in parsed if isinstance(obj, dict) and "i" in obj}
            usage = getattr(resp, "usage_metadata", None)
            in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
            out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)

            out_rows = []
            for i, (txt, srcs) in enumerate(items):
                raw_terms = by_i.get(i, [])
                clean_terms = []
                for t in raw_terms:
                    if not isinstance(t, dict):
                        continue
                    t_txt = str(t.get("text") or "").strip()
                    if not t_txt:
                        continue
                    pos = txt.find(t_txt)
                    comps = [str(c).strip() for c in (t.get("components") or []) if str(c).strip()]
                    tr_en = str(t.get("translation") or "").strip()
                    clean_terms.append({
                        "text": t_txt,
                        "start": pos if pos >= 0 else None,
                        "end": (pos + len(t_txt)) if pos >= 0 else None,
                        "components": comps,
                        "translation": tr_en,
                        "status": "OK" if tr_en else "NO_TRANSLATION",
                    })
                out_rows.append({
                    "text": txt,
                    "terms": clean_terms,
                    "target_language": "en",
                    "candidate_only": True,
                    "split": "train",
                    "model": MODEL_NAME,
                    "sources": srcs[:20],
                })
            return {"batch_idx": batch_idx, "rows": out_rows, "in_tok": in_tok, "out_tok": out_tok, "ok": True}
        except Exception as exc:
            last_err = f"{type(exc).__name__}"
            time.sleep(1.5 * (attempt + 1))
    return {"batch_idx": batch_idx, "rows": [], "in_tok": 0, "out_tok": 0, "ok": False, "error": last_err}


def main() -> int:
    t0 = time.perf_counter()
    labels_2259 = {
        v["page_id"]: v
        for v in json.loads(LABELS_2259.read_text(encoding="utf-8")).get("labels", {}).values()
    }

    done_texts: set[str] = set()
    for p in (BATCH6_TC, OUT_JSONL):
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        done_texts.add(json.loads(line).get("text", "").strip())
                    except Exception:
                        pass

    by_text_sources: dict[str, list[str]] = {}
    for cohort, mp in MANIFESTS:
        for line in mp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            pid = str(r.get("parent_id") or r.get("page_id") or r.get("source_page_id") or r.get("record_id", "").split("__")[0])
            rat = str(labels_2259.get(pid, {}).get("label") or "")
            if rat not in ("3", "4", "5"):
                continue
            txt = str(r.get("canonical_text") or r.get("original_text") or "").strip().replace("（", "(").replace("）", ")")
            if not txt or txt in done_texts or not JP_EN_RE.search(txt):
                continue
            by_text_sources.setdefault(txt, []).append(str(r.get("record_id") or f"{cohort}:{pid}"))

    todo_items = sorted(by_text_sources.items())
    batches = [todo_items[i : i + BATCH_SIZE] for i in range(0, len(todo_items), BATCH_SIZE)]
    print(f"[INIT] Todo unique TRAIN R3-5 strings={len(todo_items)} in {len(batches)} text-only batches (batch_size={BATCH_SIZE})", flush=True)

    if not batches:
        return 0

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    tot_in = tot_out = tot_rows = tot_terms = failed_batches = 0

    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSONL.open("a", encoding="utf-8") as fout:
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            futs = {ex.submit(process_batch, client, bi, b): bi for bi, b in enumerate(batches)}
            done_b = 0
            for fut in as_completed(futs):
                res = fut.result()
                done_b += 1
                if res["ok"]:
                    tot_in += res["in_tok"]
                    tot_out += res["out_tok"]
                    for row in res["rows"]:
                        fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                        tot_rows += 1
                        tot_terms += len(row["terms"])
                    fout.flush()
                else:
                    failed_batches += 1
                if done_b % 20 == 0 or done_b == len(batches):
                    print(
                        f"[PROGRESS] {done_b}/{len(batches)} batches | rows={tot_rows} | terms={tot_terms} | "
                        f"in_tok={tot_in:,} | out_tok={tot_out:,} | failed={failed_batches} ({time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )

    summary = {
        "model": MODEL_NAME,
        "batches_total": len(batches),
        "failed_batches": failed_batches,
        "strings_enriched": tot_rows,
        "term_mentions_extracted": tot_terms,
        "measured_prompt_tokens": tot_in,
        "measured_output_tokens": tot_out,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "out_jsonl": str(OUT_JSONL),
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[DONE]", json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0 if failed_batches == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
