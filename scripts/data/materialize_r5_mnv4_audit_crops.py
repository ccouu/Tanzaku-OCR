#!/usr/bin/env python3
"""Materialize all MNv4-Med @960 Rank-5 missed + conflicted crops across all splits
using production 1.06x OBB perspective + neighbor masking, then pack 25-item VLM canvases
via src.data.crop_canvas.pack_canvases.
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import time
from typing import Any

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.detection.train_db_mobilenetv3_r5 import load_r5_dataset
from src.data.crop_canvas import pack_canvases
from src.data.overlap_mask import warp_pipeline_crop_pair
from src.data.vlm_efficiency import digest, image_identity

AUDIT_DIR = ROOT / "outputs/detection/r5_mnv4_vs_ppv6_audit_20261208"
OUT_ROOT = ROOT / "data/processed/recognition/r5_mnv4_new_and_conflicted_20261209"


def main() -> None:
    t0 = time.perf_counter()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    disp_dir = OUT_ROOT / "crops_display"
    ctc_dir = OUT_ROOT / "crops_ctc"
    disp_dir.mkdir(parents=True, exist_ok=True)
    ctc_dir.mkdir(parents=True, exist_ok=True)

    tr, va, te = load_r5_dataset(allowed_ratings={"5"})
    pages = {r["page_id"]: r for r in tr + va + te}

    missed = json.loads((AUDIT_DIR / "r5_missed_by_ppv6_candidates.json").read_text(encoding="utf-8"))
    conflicts = json.loads((AUDIT_DIR / "r5_conflicted_candidates.json").read_text(encoding="utf-8"))
    agreed_by_page = json.loads((AUDIT_DIR / "r5_agreed_by_page.json").read_text(encoding="utf-8"))

    targets_by_page: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in missed:
        row = dict(item)
        row["audit_category"] = "missed_by_ppv6"
        row["conflict_type"] = ""
        targets_by_page[row["page_id"]].append(row)
    for item in conflicts:
        row = dict(item)
        row["audit_category"] = "conflicted"
        targets_by_page[row["page_id"]].append(row)

    print(
        f"[INIT] Target pages: {len(targets_by_page)} | missed={len(missed)} | conflicted={len(conflicts)} | total={len(missed)+len(conflicts)}",
        flush=True,
    )

    def process_page(pid: str) -> list[dict[str, Any]]:
        rec = pages[pid]
        t_items = targets_by_page[pid]
        a_items = agreed_by_page.get(pid, [])
        all_polys = [x["polygon"] for x in t_items] + [x["polygon"] for x in a_items]

        with Image.open(rec["image_abs"]) as im:
            img_pil = ImageOps.exif_transpose(im).convert("RGB")

        out_rows: list[dict[str, Any]] = []
        split = str(rec.get("split", "train"))
        rel_src = str(Path(rec["image_abs"]).relative_to(ROOT)) if Path(rec["image_abs"]).is_relative_to(ROOT) else str(rec["image_abs"])

        for local_i, item in enumerate(t_items):
            pts = item["polygon"]
            ori_flag = int(item["orientation_flag"])
            is_vert = ori_flag == 1
            neighbors = [all_polys[j] for j in range(len(all_polys)) if j != local_i]
            cat_tag = "m" if item["audit_category"] == "missed_by_ppv6" else "c"
            crop_id = f"{pid}__mnv4_{cat_tag}{int(item['box_idx']):03d}"

            _, disp_masked, disp_meta = warp_pipeline_crop_pair(
                img_pil, pts, neighbors, ori_flag,
                margin=1.06, target_height=None, rotate_vertical=False,
            )
            _, ctc_masked, _ = warp_pipeline_crop_pair(
                img_pil, pts, neighbors, ori_flag,
                margin=1.06, target_height=64, rotate_vertical=True,
            )

            disp_rel = f"crops_display/{crop_id}.png"
            ctc_rel = f"crops_ctc/{crop_id}.png"
            disp_masked.save(OUT_ROOT / disp_rel, compress_level=1)
            ctc_masked.save(OUT_ROOT / ctc_rel, compress_level=1)

            vis = image_identity(disp_masked)
            vkey = digest({"pixels": vis["pixels"], "size": vis["size"]})

            out_rows.append({
                "crop_id": crop_id,
                "source_menu": pid,
                "source_page_id": pid,
                "source_image": rel_src,
                "split": split,
                "hw": bool(item.get("hw", False)),
                "group_id": str(rec.get("group_id", pid)),
                "domain_type": "menu",
                "detector_profile": "mnv4_med_960_3teacher_2ch",
                "provider": "mnv4_med_960_3teacher_2ch",
                "audit_category": item["audit_category"],
                "conflict_type": item.get("conflict_type", ""),
                "mnv4_score": round(float(item["score"]), 4),
                "is_vertical": is_vert,
                "orientation_flag": ori_flag,
                "raw_polygon": pts,
                "obb_polygon": pts,
                "display_crop": disp_rel,
                "display_wh": [disp_masked.width, disp_masked.height],
                "ctc_crop": ctc_rel,
                "ctc_wh": [ctc_masked.width, ctc_masked.height],
                "masked_applied": bool(disp_meta.get("masked_applied", False)),
                "_visual_key": vkey,
            })
        return out_rows

    all_rows: list[dict[str, Any]] = []
    pids = sorted(targets_by_page.keys())
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(process_page, pid): pid for pid in pids}
        done = 0
        for fut in as_completed(futs):
            all_rows.extend(fut.result())
            done += 1
            if done % 400 == 0 or done == len(pids):
                print(f"[WARP] {done}/{len(pids)} pages | crops={len(all_rows)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Sort deterministically and check for cross-split exact pixel collisions
    all_rows.sort(key=lambda r: (r["split"], r["crop_id"]))
    seen_split_vkey: dict[str, str] = {}
    clean_rows: list[dict[str, Any]] = []
    cross_split_dropped = 0
    for r in all_rows:
        vk = r.pop("_visual_key")
        sp = r["split"]
        if sp in ("train", "val", "test"):
            if vk in seen_split_vkey and seen_split_vkey[vk] != sp:
                cross_split_dropped += 1
                continue
            seen_split_vkey[vk] = sp
        clean_rows.append(r)

    manifest_jsonl = OUT_ROOT / "crops_manifest.jsonl"
    with manifest_jsonl.open("w", encoding="utf-8") as f:
        for r in clean_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"[PACK] Packing {len(clean_rows)} crops (dropped {cross_split_dropped} cross-split pixel duplicates)...",
        flush=True,
    )
    canvas_manifest = pack_canvases(
        clean_rows,
        OUT_ROOT,
        items_per_canvas=25,
        separate_vertical=True,
        include_hints=False,
    )
    summary = {
        "total_crops": len(clean_rows),
        "cross_split_pixel_duplicates_dropped": cross_split_dropped,
        "total_canvases": len(canvas_manifest["canvases"]),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (OUT_ROOT / "materialize_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] {summary}", flush=True)


if __name__ == "__main__":
    main()
