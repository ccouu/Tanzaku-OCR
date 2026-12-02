#!/usr/bin/env python3
"""Reusable selection-filtered source-page VLM screening (rotation-aware) and lossless
right-angle orientation normalization into a PP-OCRv6 `pages_manifest.jsonl`.

Uses shared:
- `src.data.source_page_screening`: `build_page_screening_prompt`, `parse_page_screening_record`,
  `apply_cw_rotation_pil`, `rotation_affine_matrices`
- `src.data.tabelog_quality`: `load_exif_transposed_rgb`, `sha256_file`
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.source_page_screening import (  # noqa: E402
    DEFAULT_ROTATION_CONFIDENCE_THRESHOLD,
    SCREENING_SCHEMA_VERSION,
    apply_cw_rotation_pil,
    build_page_screening_prompt,
    parse_page_screening_record,
    rotation_affine_matrices,
)
from src.data.tabelog_quality import load_exif_transposed_rgb, sha256_file  # noqa: E402
from src.data.vlm_page_screening import screen_page as _screen_one_page  # noqa: E402
from src.data.vlm_efficiency import ResultCache, atomic_json, image_identity, near_duplicate_pairs  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selection-manifest", type=Path, required=True)
    ap.add_argument("--splits-json", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--domain-type", default="retty_menu")
    ap.add_argument("--model", default="gemini-2.5-flash")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--confidence-threshold", type=float, default=DEFAULT_ROTATION_CONFIDENCE_THRESHOLD)
    ap.add_argument("--screen-low-max-side", type=int, default=768)
    ap.add_argument("--screen-high-max-side", type=int, default=1536)
    ap.add_argument("--cache-dir", type=Path)
    args = ap.parse_args()

    sel = json.loads(args.selection_manifest.read_text(encoding="utf-8"))
    splits_obj = json.loads(args.splits_json.read_text(encoding="utf-8"))
    splits_map = splits_obj.get("splits", {})

    out_dir = args.out_dir.resolve()
    screen_dir = out_dir / "page_screening"
    raw_cache_dir = screen_dir / "vlm_raw"
    oriented_dir = out_dir / "oriented_sources"
    raw_cache_dir.mkdir(parents=True, exist_ok=True)
    oriented_dir.mkdir(parents=True, exist_ok=True)

    # Select ONLY photos approved by the user's manual selection_manifest
    selected_records: list[dict[str, Any]] = []
    for sha, entry in sorted(sel["photos"].items(), key=lambda kv: (kv[1]["restaurant_id"], kv[1]["photo_id"])):
        if not entry.get("photo_selected"):
            continue
        rid = str(entry["restaurant_id"])
        pid = str(entry["photo_id"])
        sp_meta = splits_map.get(rid, {})
        split = str(entry.get("split") or sp_meta.get("split") or "unassigned")
        if split not in ("train", "val", "test"):
            continue
        alias0 = entry["aliases"][0]
        src_abs = (ROOT / alias0["repo_rel"]).resolve()
        if not src_abs.is_file():
            raise FileNotFoundError(f"Missing selected source image: {src_abs}")
        source_id = f"retty_{rid}_{pid}"
        selected_records.append(
            {
                "source_id": source_id,
                "source_sha256": sha,
                "restaurant_id": rid,
                "photo_id": pid,
                "namespaced_id": entry["namespaced_ids"][0],
                "split": split,
                "group_id": str(sp_meta.get("group_id") or f"retty_grp_{rid}"),
                "source_repo_rel": alias0["repo_rel"],
                "source_abs_path": str(src_abs),
            }
        )

    # Exact duplicates can share screening only inside the same frozen split.
    visuals = []
    splits_by_pixels = {}
    for rec in selected_records:
        with Image.open(rec["source_abs_path"]) as image:
            visual = image_identity(image)
        pixel_key = (tuple(visual["size"]), visual["pixels"])
        if pixel_key in splits_by_pixels and splits_by_pixels[pixel_key] != rec["split"]:
            raise ValueError("Exact duplicate source spans frozen splits; repair groups before VLM")
        splits_by_pixels[pixel_key] = rec["split"]
        visuals.append({"id": rec["source_id"], "visual": visual})
    atomic_json(screen_dir / "dedup_audit.json", {
        "source_count": len(selected_records), "unique_pixels": len(splits_by_pixels),
        "near_duplicates": near_duplicate_pairs(visuals),
        "near_duplicate_policy": "review_only_no_label_reuse",
        "near_duplicate_report_limit": 1000,
    })
    content_cache = ResultCache(args.cache_dir or raw_cache_dir / "content_cache")
    # The shared gateway loads credentials only if an uncached request is needed.
    client = None
    prompt_info = build_page_screening_prompt(confidence_threshold=args.confidence_threshold)

    print(
        f"[retty_screen] Screening {len(selected_records)} human-selected photos "
        f"(model={args.model}, workers={args.workers})...",
        flush=True,
    )
    results_by_id: dict[str, dict[str, Any]] = {}
    ok_cnt = 0
    cached_cnt = 0
    failed: list[str] = []

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(
                _screen_one_page,
                client,
                args.model,
                prompt_info,
                rec,
                raw_cache_dir,
                args.confidence_threshold,
                low_max_side=args.screen_low_max_side,
                high_max_side=args.screen_high_max_side,
                cache=content_cache,
            ): rec["source_id"]
            for rec in selected_records
        }
        for idx, fut in enumerate(as_completed(futs), 1):
            sid = futs[fut]
            try:
                _, parsed, st = fut.result()
                results_by_id[sid] = parsed
                if st == "cached":
                    cached_cnt += 1
                else:
                    ok_cnt += 1
            except Exception as exc:
                failed.append(f"{sid}: {exc}")
                print(f"[retty_screen] ERROR {sid}: {exc}", flush=True)
            if idx % 25 == 0 or idx == len(selected_records):
                print(
                    f"[retty_screen] Progress: {idx}/{len(selected_records)} "
                    f"(ok={ok_cnt}, cached={cached_cnt}, failed={len(failed)})",
                    flush=True,
                )

    if failed:
        raise RuntimeError(f"Page screening had {len(failed)} failures: {failed[:5]}")

    # Write validated source_quality.jsonl and losslessly orient eligible MENU pages
    sq_path = screen_dir / "source_quality.jsonl"
    pages_manifest_path = out_dir / "pages_manifest.jsonl"
    dec_counts: Counter[str] = Counter()
    rot_counts: Counter[int] = Counter()
    split_eligible: Counter[str] = Counter()
    pages_rows: list[dict[str, Any]] = []

    with sq_path.open("w", encoding="utf-8") as f_sq:
        for rec in selected_records:
            sid = rec["source_id"]
            parsed = results_by_id[sid]
            row = {**rec, **parsed}
            f_sq.write(json.dumps(row, ensure_ascii=False) + "\n")
            dec_counts[parsed["effective_decision"]] += 1

            if parsed["eligible_for_redetection"]:
                cw = int(parsed["applied_rotation_cw_degrees"] or 0)
                rot_counts[cw] += 1
                split_eligible[rec["split"]] += 1

                rgb, _ = load_exif_transposed_rgb(Path(rec["source_abs_path"]).read_bytes())
                orig_w, orig_h = rgb.size
                oriented = apply_cw_rotation_pil(rgb, cw)
                out_png = oriented_dir / f"{sid}.png"
                oriented.save(out_png, format="PNG", compress_level=3)
                up_sha = sha256_file(out_png)
                mat_info = rotation_affine_matrices(orig_w, orig_h, cw)

                pages_rows.append(
                    {
                        "page_id": sid,
                        "source_id": sid,
                        "restaurant_id": rec["restaurant_id"],
                        "photo_id": rec["photo_id"],
                        "namespaced_id": rec["namespaced_id"],
                        "split": rec["split"],
                        "group_id": rec["group_id"],
                        "domain_type": args.domain_type,
                        "original_repo_rel": rec["source_repo_rel"],
                        "original_sha256": rec["source_sha256"],
                        "upright_png_rel": out_png.relative_to(ROOT).as_posix(),
                        "upright_sha256": up_sha,
                        "applied_rotation_cw_degrees": cw,
                        "rotation_affine": mat_info,
                    }
                )

    with pages_manifest_path.open("w", encoding="utf-8") as f_pm:
        for r in pages_rows:
            f_pm.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "selection_manifest": str(args.selection_manifest),
        "human_selected_total": len(selected_records),
        "effective_decisions": dict(dec_counts),
        "eligible_for_ppv6": len(pages_rows),
        "eligible_by_split": dict(split_eligible),
        "applied_rotations_cw": {str(k): v for k, v in sorted(rot_counts.items())},
        "source_quality_jsonl": sq_path.relative_to(ROOT).as_posix(),
        "pages_manifest_jsonl": pages_manifest_path.relative_to(ROOT).as_posix(),
    }
    (screen_dir / "screening_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
