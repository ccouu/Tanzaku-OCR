"""Coarse source-page screening with bounded high-resolution escalation."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from src.data.source_page_screening import SCREENING_SCHEMA_VERSION, parse_page_screening_record
from src.data.vlm_efficiency import ResultCache, VLMGateway, atomic_json, digest, image_identity


def screen_page(
    client: Any, model_name: str, prompt_info: dict[str, Any], rec: dict[str, Any],
    raw_cache_dir: Path, confidence_threshold: float, retries: int = 4, *,
    low_max_side: int = 768, high_max_side: int = 1536,
    cache: ResultCache | None = None,
) -> tuple[str, dict[str, Any], str]:
    if low_max_side < 256 or high_max_side < low_max_side:
        raise ValueError("Invalid screening resolution limits")
    raw_cache_dir = Path(raw_cache_dir)
    cache = cache or ResultCache(raw_cache_dir / "content_cache")
    data = Path(rec["source_abs_path"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != rec["source_sha256"]:
        raise ValueError("Source file SHA differs from frozen source identity")
    with Image.open(io.BytesIO(data)) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
    split = rec.get("split")
    scope = split if split in ("train", "val", "test") else "unassigned:" + rec["source_id"]
    contract = {"version": "source_screen_coarse_zoom_v1", "model": model_name,
                "prompt": prompt_info["prompt_text"], "schema": SCREENING_SCHEMA_VERSION,
                "scope": scope, "visual": image_identity(rgb), "temperature": 0.0,
                "low_max_side": low_max_side, "high_max_side": high_max_side,
                "confidence_threshold": confidence_threshold}
    gateway = VLMGateway(cache, model_name, client, retries)
    with cache.lock(contract):
        result = cache.get("pages", contract)
        cached = result is not None
        if result is None:
            prompt = (prompt_info["prompt_text"] +
                      '\nReturn ONLY one raw JSON object. Use source_id="source" and '
                      'source_sha256="' + "0" * 64 + '". No markdown or extra prose.')
            resolution_history = []
            for level, limit in (("coarse", low_max_side), ("zoom", high_max_side)):
                view = rgb.copy()
                view.thumbnail((limit, limit), Image.Resampling.BICUBIC)
                response = gateway.request(prompt, image=view, scope=scope,
                                           json_output=True, variant=level)
                resolution_history.append({"level": level, "size": list(view.size)})
                try:
                    raw = json.loads(response)
                    if not isinstance(raw, dict):
                        raise ValueError("Page response is not an object")
                    # IDs are local provenance, not model-generated evidence.
                    bound = {**raw, "schema_version": SCREENING_SCHEMA_VERSION,
                             "source_id": rec["source_id"], "source_sha256": rec["source_sha256"]}
                    parsed = parse_page_screening_record(bound, confidence_threshold=confidence_threshold)
                except (ValueError, TypeError):
                    if level == "zoom":
                        raise ValueError("Invalid page screening after bounded zoom repair") from None
                    continue
                if parsed["effective_decision"] != "REVIEW" or level == "zoom":
                    result = {"raw": raw, "resolution_history": resolution_history}
                    cache.put("pages", contract, result)
                    break
            if result is None:
                raise ValueError("Page screening did not produce a valid decision")
        bound = {**result["raw"], "schema_version": SCREENING_SCHEMA_VERSION,
                 "source_id": rec["source_id"], "source_sha256": rec["source_sha256"],
                 "prompt_sha256": prompt_info["prompt_sha256"], "vlm_model": model_name,
                 "screening_cache_key": digest(contract),
                 "resolution_history": result["resolution_history"]}
        parsed = parse_page_screening_record(bound, confidence_threshold=confidence_threshold)
        atomic_json(raw_cache_dir / (rec["source_id"] + ".json"), bound)
        return rec["source_id"], {**parsed, "screening_cache_key": digest(contract),
                                  "resolution_history": result["resolution_history"]}, "cached" if cached else "ok"
