"""PP crop transcription with content caching, targeted repairs and text-only enrichment."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
from typing import Any

from PIL import Image, ImageOps

from src.data.vlm_efficiency import (
    ResultCache, VLMGateway, atomic_json, digest, image_identity, near_duplicate_pairs,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_ROOT = ROOT / "data/processed/recognition/magazine_ppv6_20261124/ppv6_crops"
POLICY_VERSION = "pp_crop_transcription_v4"
MAGAZINE_PREAMBLE = "These are proposed Japanese magazine text regions, not restaurant menus.\n"
MENU_PREAMBLE = "These are proposed PP-OCRv6 text regions from Japanese restaurant menus.\n"
STATUSES = {"OK", "NOISE", "TRUNCATED", "UNCERTAIN", "MULTILINE"}


def parse_slots(
    text: str,
    count: int,
    *,
    allow_multiline_without_newline: bool = False,
) -> tuple[dict[int, dict[str, str]], list[str]]:
    """Keep independently valid slots; duplicates invalidate that slot for repair."""
    found: dict[int, dict[str, str]] = {}
    invalid: set[int] = set()
    errors = []
    for line in text.splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(r"\s*\[(\d+)\]\s*\|(.*)\|\s*(OK|NOISE|TRUNCATED|UNCERTAIN|MULTILINE)\s*", line)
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
        if status == "MULTILINE" and ("\\n" not in value and "\n" not in value) and not allow_multiline_without_newline:
            invalid.add(idx)
            errors.append(f"invalid_multiline_no_newline:{idx}")
            continue
        if status == "OK" and ("\\n" in value or "\n" in value):
            status = "MULTILINE"
        found[idx] = {"text": value, "status": status}
    return found, errors


def crop_contract(root: Path, slot: dict[str, Any], model: str, domain: str) -> dict[str, Any]:
    from src.data.crop_canvas import build_vlm_prompt
    with Image.open(root / slot["display_crop"]) as im:
        visual = image_identity(im)
    # Geometry/orientation/policy changes invalidate reuse, while repacking/IDs do not.
    geometry = {k: slot.get(k) for k in (
        "obb_polygon", "padded_polygon", "raw_polygon", "orientation_flag", "is_vertical",
        "review_required", "minor_overlap_allowed", "detector_profile", "provider")}
    split = slot.get("split")
    scope = split if split in ("train", "val", "test") else "unassigned:" + str(slot["crop_id"])
    return {"version": POLICY_VERSION, "model": model, "domain": domain, "scope": scope,
            "visual": visual, "geometry": geometry, "temperature": 0.0,
            "prompt_sha256": digest((MENU_PREAMBLE if domain == "menu" else MAGAZINE_PREAMBLE)
                                   + build_vlm_prompt("canvas.png", [slot], include_hints=False))}


def _align_exact_span(text: str, surface: str, hint_start: Any) -> tuple[int, int] | None:
    """Deterministically align an exact substring `surface` in `text` to Python Unicode offsets."""
    if not isinstance(surface, str) or not surface or surface not in text:
        return None
    starts: list[int] = []
    pos = text.find(surface)
    while pos != -1:
        starts.append(pos)
        pos = text.find(surface, pos + 1)
    if not starts:
        return None
    if type(hint_start) is int:
        best = min(starts, key=lambda p: abs(p - hint_start))
    else:
        best = starts[0]
    return best, best + len(surface)


def _enrich_texts(rows: list[dict[str, Any]], gateway: VLMGateway, cache: ResultCache,
                  target_language: str, batch_size: int = 64, workers: int = 6) -> list[dict[str, Any]]:
    """TRAIN-only unique text -> semantic candidates. Never sends images or edits labels."""
    if not target_language.strip():
        raise ValueError("A target translation language is required")
    prompt = (
        "Extract culinary terms from each Japanese text. Return JSON {\"items\":["
        "{\"id\":\"...\",\"terms\":[{\"text\":\"exact substring\",\"start\":0,\"end\":2,"
        "\"components\":[\"exact component\"],\"translation\":\"...\","
        "\"status\":\"OK or UNCERTAIN\"}]}]}. Offsets are Python Unicode codepoint offsets "
        "into the exact input. Keep full terms and meaningful culinary subterms; no prices or "
        "unrelated prose. Use [] when no culinary terms exist. Do not correct transcriptions. "
        "Translate to " + target_language + ". Return one item per input ID, no extra prose.\n"
    )
    by_text: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row.get("split") == "train" and row["status"] == "OK":
            by_text.setdefault(row["text"], []).append(row)
    contracts = {t: {"version": "text_enrichment_v1", "model": gateway.model,
                     "prompt": prompt, "text": t, "scope": "train",
                     "target_language": target_language, "temperature": 0.0} for t in by_text}
    results = {t: cache.get("terms", c) for t, c in contracts.items()}
    missing = [t for t in by_text if results[t] is None]
    batches = [missing[start:start + batch_size] for start in range(0, len(missing), batch_size)]

    def _process_batch(batch_texts: list[str]) -> list[str]:
        pending = list(batch_texts)
        for repair in range(2):
            if not pending:
                break
            numbered = {str(i): t for i, t in enumerate(pending)}
            raw = gateway.request(prompt + json.dumps(
                [{"id": i, "text": t} for i, t in numbered.items()], ensure_ascii=False),
                scope="train:text-enrichment", json_output=True, variant=f"repair_{repair}")
            try:
                items = json.loads(raw)["items"]
                if not isinstance(items, list):
                    raise ValueError("items must be a list")
            except (ValueError, KeyError, TypeError):
                continue
            counts = Counter(str(item.get("id")) for item in items if isinstance(item, dict))
            for item in items:
                if not isinstance(item, dict):
                    continue
                idx = str(item.get("id"))
                if idx not in numbered or counts[idx] != 1:
                    continue
                text = numbered[idx]
                terms = item.get("terms")
                if not isinstance(terms, list):
                    continue
                valid = True
                normalized_terms: list[dict[str, Any]] = []
                for term in terms:
                    if not isinstance(term, dict):
                        valid = False
                        break
                    a, b, surface = term.get("start"), term.get("end"), term.get("text")
                    components = term.get("components")
                    if not isinstance(surface, str) or not surface:
                        valid = False
                        break
                    if (type(a) is int and type(b) is int
                            and 0 <= a < b <= len(text) and text[a:b] == surface):
                        span = (a, b)
                    else:
                        span = _align_exact_span(text, surface, a)
                    if (span is None
                            or not isinstance(components, list)
                            or any(not isinstance(c, str) or not c for c in components)
                            or term.get("status") not in ("OK", "UNCERTAIN")
                            or not isinstance(term.get("translation"), str)
                            or (term.get("status") == "OK" and not term["translation"].strip())):
                        valid = False
                        break
                    # Keep exact substring components; fall back to [surface] for atomic terms ([]) or lemmatized forms
                    norm_components = (
                        components if (components and all(c in surface for c in components)) else [surface]
                    )
                    normalized_terms.append({
                        **term,
                        "start": span[0],
                        "end": span[1],
                        "components": norm_components,
                    })
                if valid:
                    results[text] = {"text": text, "terms": normalized_terms, "target_language": target_language}
                    cache.put("terms", contracts[text], results[text])
            pending = [t for t in pending if results[t] is None]
        return pending

    unresolved: list[str] = []
    if batches:
        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(batches)))) as pool:
            for rem in pool.map(_process_batch, batches):
                unresolved.extend(rem)

    out_records: list[dict[str, Any]] = []
    for t, sources in by_text.items():
        base = results[t] if results[t] is not None else {
            "text": t, "terms": [], "target_language": target_language, "enrichment_status": "UNRESOLVED",
        }
        out_records.append({
            **base, "candidate_only": True, "split": "train",
            "model": gateway.model, "cache_key": digest(contracts[t]),
            "sources": [{"crop_id": r["crop_id"], "canvas_id": r["canvas_id"],
                         "source_id": r.get("source_id"), "source_sha256": r.get("source_sha256"),
                         "label_cache_key": r.get("label_cache_key"),
                         "restaurant_id": r.get("restaurant_id")}
                        for r in sources],
        })
    return out_records


def run_vlm_labeling(
    *, out_root: Path = DEFAULT_OUT_ROOT, model_name: str = "gemini-3.8-flash",
    workers: int = 6, domain: str = "magazine", cache_dir: Path | None = None,
    repair_rounds: int = 1, items_per_canvas: int = 25,
    enrich_terms: bool | None = None, target_language: str = "en", client: Any = None,
) -> dict[str, Any]:
    from src.data.crop_canvas import (
        build_vlm_prompt, render_horizontal_canvas, render_vertical_columns_canvas,
        parse_vlm_transcriptions,
    )
    if domain not in ("menu", "magazine") or workers < 1 or repair_rounds < 0 or items_per_canvas < 1:
        raise ValueError("Invalid domain, workers, repair rounds or canvas size")
    root = Path(out_root).resolve()
    manifest_path = root / "canvas_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("Expected shared pack_canvases root canvas_manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cache = ResultCache(cache_dir or root / "vlm_cache")
    gateway = VLMGateway(cache, model_name, client)
    entries = []
    keys_seen = set()
    pixels_by_split: dict[str, str] = {}
    for canvas in manifest["canvases"]:
        for slot in canvas["slots"]:
            identity = (canvas["canvas_id"], int(slot["slot_index"]))
            if identity in keys_seen:
                raise ValueError(f"Duplicate canvas slot: {identity}")
            keys_seen.add(identity)
            contract = crop_contract(root, slot, model_name, domain)
            visual_key = digest({"pixels": contract["visual"]["pixels"], "size": contract["visual"]["size"]})
            split = slot.get("split")
            if split in ("train", "val", "test"):
                if visual_key in pixels_by_split and pixels_by_split[visual_key] != split:
                    raise ValueError("Exact duplicate crop spans frozen splits; resolve source groups before VLM")
                pixels_by_split[visual_key] = split
            entries.append({"slot": slot, "canvas_id": canvas["canvas_id"],
                            "contract": contract, "key": digest(contract)})
    representatives = {e["key"]: e for e in entries}
    atomic_json(root / "vlm_dedup_audit.json", {
        "total_crops": len(entries), "unique_requests": len(representatives),
        "exact_aliases": [{"crop_id": e["slot"]["crop_id"], "key": e["key"]} for e in entries],
        "near_duplicates": near_duplicate_pairs([
            {"id": e["slot"]["crop_id"], "visual": e["contract"]["visual"]} for e in representatives.values()]),
        "near_duplicate_policy": "review_only_no_label_reuse",
        "near_duplicate_report_limit": 1000,
    })
    values = {k: cache.get("crops", e["contract"]) for k, e in representatives.items()}
    cached_count = sum(v is not None for v in values.values())
    preamble = MENU_PREAMBLE if domain == "menu" else MAGAZINE_PREAMBLE

    def transcribe(batch: list[dict[str, Any]], repair: int) -> None:
        batch_key = digest({"keys": [e["key"] for e in batch], "round": repair})
        work = root / "vlm_work" / batch_key
        work.mkdir(parents=True, exist_ok=True)
        image_path = work / "canvas.png"
        slots = []
        for entry in batch:
            slot = dict(entry["slot"])
            with Image.open(root / slot["display_crop"]) as source:
                snapshot = ImageOps.exif_transpose(source).convert("RGB")
            if image_identity(snapshot) != entry["contract"]["visual"]:
                raise ValueError("Crop pixels changed during VLM labeling; rebuild the manifest")
            snapshot_path = work / (entry["key"] + ".png")
            snapshot.save(snapshot_path, format="PNG")
            slot["display_crop"] = str(snapshot_path)
            slots.append(slot)
        renderer = render_vertical_columns_canvas if slots[0]["is_vertical"] else render_horizontal_canvas
        renderer(slots, root, image_path)
        prompt = preamble + build_vlm_prompt("canvas.png", slots, include_hints=False)
        (work / "prompt.txt").write_text(prompt, encoding="utf-8")
        with Image.open(image_path) as im:
            raw = gateway.request(prompt, image=im,
                                  scope=batch[0]["contract"]["scope"] + ":crops:" + batch_key,
                                  variant=f"repair_{repair}")
        (work / "response.txt").write_text(raw, encoding="utf-8")
        parsed, errors = parse_slots(
            raw,
            len(batch),
            allow_multiline_without_newline=(repair >= repair_rounds),
        )
        atomic_json(work / "validation.json", {"errors": errors, "valid_slots": sorted(parsed),
                                              "crop_keys": [e["key"] for e in batch]})
        for idx, value in parsed.items():
            entry = batch[idx - 1]
            result = {**value, "validated": True, "attempt": repair,
                      "request_key": batch_key}
            # A bad retry must not erase an earlier legitimate uncertain/truncated label.
            values[entry["key"]] = result
            cache.put("crops", entry["contract"], result)

    for repair in range(repair_rounds + 1):
        pending = [e for k, e in representatives.items()
                   if values[k] is None or (
                       values[k]["status"] in ("UNCERTAIN", "TRUNCATED")
                       and values[k].get("attempt", -1) < repair_rounds)]
        if not pending:
            break
        groups: dict[tuple[str, bool], list[dict[str, Any]]] = {}
        for e in pending:
            groups.setdefault((e["contract"]["scope"], bool(e["slot"]["is_vertical"])), []).append(e)
        batches = [group[i:i + items_per_canvas] for group in groups.values()
                   for i in range(0, len(group), items_per_canvas)]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(lambda batch: transcribe(batch, repair), batches))
    missing = [k for k, v in values.items() if v is None]
    if missing:
        raise RuntimeError(f"VLM labeling incomplete: {len(missing)} unresolved slots; valid slots cached")
    for entry in entries:
        if crop_contract(root, entry["slot"], model_name, domain) != entry["contract"]:
            raise ValueError("Crop content changed before label export; valid results remain content-cached")
    normalized = root / "vlm_responses_normalized.jsonl"
    rows = []
    with normalized.open("w", encoding="utf-8") as f:
        for entry in entries:
            value = values[entry["key"]]
            row = {**entry["slot"], "canvas_id": entry["canvas_id"], **value,
                   "label_cache_key": entry["key"]}
            rows.append(row)
            f.write(json.dumps({"canvas_id": entry["canvas_id"], "slot": entry["slot"]["slot"],
                                "text": value["text"], "status": value["status"]}, ensure_ascii=False) + "\n")
    parse_vlm_transcriptions(root, normalized)
    # Preserve cache/request provenance alongside the parser-compatible original slot metadata.
    (root / "labeled_crops.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    enrichment_enabled = domain == "menu" if enrich_terms is None else enrich_terms
    if enrichment_enabled:
        enriched = _enrich_texts(rows, gateway, cache, target_language, workers=workers)
        unresolved_count = sum(1 for r in enriched if r.get("enrichment_status") == "UNRESOLVED")
        (root / "term_candidates.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in enriched), encoding="utf-8")
    else:
        unresolved_count = 0
    summary = {"model_name": model_name, "total_canvases": len(manifest["canvases"]),
               "total_crops": len(entries), "unique_crops": len(representatives),
               "cached_unique_crops": cached_count, "api_calls": gateway.calls,
               "text_enrichment": enrichment_enabled, "target_language": target_language,
               "unresolved_enrichment_count": unresolved_count,
               "labeled_crops_jsonl": str(root / "labeled_crops.jsonl")}
    atomic_json(root / "vlm_efficiency_summary.json", summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    p.add_argument("--domain", choices=("magazine", "menu"), default="magazine")
    p.add_argument("--model", default="gemini-3.8-flash")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--cache-dir", type=Path)
    p.add_argument("--repair-rounds", type=int, default=1)
    p.add_argument("--items-per-canvas", type=int, default=25)
    p.add_argument("--enrich-terms", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--target-language", default="en")
    args = p.parse_args()
    print(json.dumps(run_vlm_labeling(
        out_root=args.out_root, domain=args.domain, model_name=args.model, workers=args.workers,
        cache_dir=args.cache_dir, repair_rounds=args.repair_rounds,
        items_per_canvas=args.items_per_canvas, enrich_terms=args.enrich_terms,
        target_language=args.target_language), ensure_ascii=False, indent=2))
