#!/usr/bin/env python3
"""Run Qwen4-35B-A3B canvas transcription against a local vLLM OpenAI-compatible server on Colab."""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import re
import time
from typing import Any
import urllib.request

MENU_PREAMBLE = "These are proposed PP-OCRv6 text regions from Japanese restaurant menus.\n"


def parse_slots(text: str, count: int) -> tuple[dict[int, dict[str, str]], list[str]]:
    found: dict[int, dict[str, str]] = {}
    invalid: set[int] = set()
    errors: list[str] = []
    # Strip any <think>...</think> block if present
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    for line in cleaned.splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(r"\s*\[(\d+)\]\s*\|(.*)\|\s*(OK|NOISE|TRUNCATED|UNCERTAIN)\s*", line)
        if not match:
            errors.append("malformed_line")
            continue
        idx, value, status = int(match[1]), match[2].strip(), match[3]
        if idx < 1 or idx > count:
            errors.append("orphan_slot")
            continue
        if idx in found or idx in invalid:
            invalid.add(idx)
            found.pop(idx, None)
            errors.append(f"duplicate_slot:{idx}")
            continue
        if (status == "OK" and not value) or (status == "NOISE" and value) or "\t" in value:
            invalid.add(idx)
            errors.append(f"invalid_value:{idx}")
            continue
        found[idx] = {"text": value, "status": status}
    return found, errors


def call_vllm_canvas(
    endpoint: str,
    model: str,
    img_path: Path,
    prompt: str,
    max_tokens: int = 2048,
    enable_thinking: bool = False,
) -> tuple[str, dict[str, Any], float]:
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    }
    if not enable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}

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
    msg = data["choices"][0]["message"]
    content = str(msg.get("content") or "")
    usage = data.get("usage") or {}
    return content, usage, dt


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--endpoint", default="http://127.0.0.1:8000/v1/chat/completions")
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    manifest = json.loads((args.work_dir / "canvas_manifest.json").read_text(encoding="utf-8"))
    canvases = manifest.get("canvases", [])
    per_canvas: list[dict[str, Any]] = []
    labeled_rows: list[dict[str, Any]] = []
    total_dt = 0.0
    total_prompt_tok = 0
    total_comp_tok = 0

    for ci, c in enumerate(canvases, 1):
        img_path = args.work_dir / c["image"]
        prompt_path = args.work_dir / c["prompt_file"]
        prompt = MENU_PREAMBLE + prompt_path.read_text(encoding="utf-8")
        items = c["slots"]
        raw_text, usage, dt = call_vllm_canvas(
            args.endpoint,
            args.model,
            img_path,
            prompt,
            max_tokens=args.max_tokens,
            enable_thinking=args.enable_thinking,
        )
        parsed, errors = parse_slots(raw_text, len(items))
        total_dt += dt
        total_prompt_tok += int(usage.get("prompt_tokens", 0))
        total_comp_tok += int(usage.get("completion_tokens", 0))

        print(
            f"[QWEN4] canvas {ci}/{len(canvases)} ({c['canvas_id']}): "
            f"parsed={len(parsed)}/{len(items)} errors={len(errors)} "
            f"dt={dt:.2f}s tok_in={usage.get('prompt_tokens')} tok_out={usage.get('completion_tokens')}",
            flush=True,
        )
        per_canvas.append(
            {
                "canvas_id": c["canvas_id"],
                "num_items": len(items),
                "parsed_count": len(parsed),
                "errors": errors,
                "latency_sec": round(dt, 3),
                "usage": usage,
                "raw_text": raw_text,
            }
        )
        for slot_idx, it in enumerate(items, 1):
            p = parsed.get(slot_idx)
            labeled_rows.append(
                {
                    "crop_id": it["crop_id"],
                    "canvas_id": c["canvas_id"],
                    "slot_index": slot_idx,
                    "status": p["status"] if p else "MISSING",
                    "text": p["text"] if p else "",
                }
            )

    summary = {
        "model": args.model,
        "enable_thinking": args.enable_thinking,
        "total_canvases": len(canvases),
        "total_crops": len(labeled_rows),
        "total_latency_sec": round(total_dt, 3),
        "sec_per_canvas": round(total_dt / max(len(canvases), 1), 3),
        "crops_per_sec": round(len(labeled_rows) / max(total_dt, 1e-6), 2),
        "total_prompt_tokens": total_prompt_tok,
        "total_completion_tokens": total_comp_tok,
        "canvases": per_canvas,
        "labeled_crops": labeled_rows,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[DONE] total={len(labeled_rows)} crops in {total_dt:.2f}s "
        f"({summary['crops_per_sec']} crops/s) -> {args.out_json}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
