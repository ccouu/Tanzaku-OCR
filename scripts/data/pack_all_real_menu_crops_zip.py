#!/usr/bin/env python3
"""Pack all Real Menu Crops (Retty + Tabelog) that are Ranked 3-5 or Unranked
(strictly excluding Ranked 1-2) with full labels, ratings, and metadata into a single ZIP archive.

Output:
  outputs/deployment/real_menu_crops_retty_tabelog_r35_unranked_20261206.zip
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any
import zipfile

ROOT = Path(__file__).resolve().parents[2]
OUT_ZIP = ROOT / "outputs/deployment/real_menu_crops_retty_tabelog_r35_unranked_20261206.zip"

RATING_FILES = [
    ROOT / "reviews/menu_2259_manual_labels.json",
    ROOT / "reviews/menu_batch6_manual_labels.json",
    ROOT / "reviews/menu_batch7_manual_labels.json",
    ROOT / "reviews/menu_batch8_hi10_manual_labels.json",
]

# Ordered newest/cleanest first; deduplicated by (platform, dataset, crop_id) and physical ctc_path
SOURCES: list[dict[str, Any]] = [
    {
        "dataset": "retty_batch8_ppv6_r35",
        "platform": "retty",
        "manifest": ROOT / "data/processed/recognition/retty_batch8_500jp_20261205/final_dataset/batch8_r35_all_clean_ppv6.jsonl",
        "crops_root": ROOT / "data/processed/recognition/retty_batch8_500jp_20261205/ppv6_crops",
        "masked_dir": ROOT / "data/processed/recognition/retty_batch8_500jp_20261205/ppv6_crops/crops_ctc_masked",
        "is_b8_final": True,
    },
    {
        "dataset": "retty_batch8_ppv6_r35_blanks",
        "platform": "retty",
        "manifest": ROOT / "data/processed/recognition/retty_batch8_500jp_20261205/final_dataset/batch8_r35_verified_blanks.jsonl",
        "crops_root": ROOT / "data/processed/recognition/retty_batch8_500jp_20261205/ppv6_crops",
        "masked_dir": None,
        "is_b8_final": True,
    },
    {
        "dataset": "retty_batch7_ppv6_r45",
        "platform": "retty",
        "manifest": ROOT / "data/processed/recognition/retty_quality_batch7_ppv6_20261202/ppv6_crops_r45/labeled_crops.jsonl",
        "crops_root": ROOT / "data/processed/recognition/retty_quality_batch7_ppv6_20261202/ppv6_crops_r45",
    },
    {
        "dataset": "retty_batch6_ppv6_r35",
        "platform": "retty",
        "manifest": ROOT / "data/processed/recognition/retty_quality_batch6_ppv6_20261130/ppv6_crops_r35/labeled_crops.jsonl",
        "crops_root": ROOT / "data/processed/recognition/retty_quality_batch6_ppv6_20261130/ppv6_crops_r35",
    },
    {
        "dataset": "retty_batch5_ppv6",
        "platform": "retty",
        "manifest": ROOT / "data/processed/recognition/retty_quality_batch5_ppv6_20261128/ppv6_crops/labeled_crops.jsonl",
        "crops_root": ROOT / "data/processed/recognition/retty_quality_batch5_ppv6_20261128/ppv6_crops",
    },
    {
        "dataset": "retty_phase2_b3_b4_ppv6",
        "platform": "retty",
        "manifest": ROOT / "outputs/recognition/curation/selected_menu_recrop_20261127/phase2_retty_b3_b4_recrop/ppv6_crops/labeled_crops.jsonl",
        "crops_root": ROOT / "outputs/recognition/curation/selected_menu_recrop_20261127/phase2_retty_b3_b4_recrop/ppv6_crops",
    },
    {
        "dataset": "retty_phase1_selected_ppv6",
        "platform": "retty",
        "manifest": ROOT / "outputs/recognition/curation/selected_menu_recrop_20261127/ppv6_recrop_selected_yolo/ppv6_crops/labeled_crops.jsonl",
        "crops_root": ROOT / "outputs/recognition/curation/selected_menu_recrop_20261127/ppv6_recrop_selected_yolo/ppv6_crops",
    },
    {
        "dataset": "retty_batch4_ppv6",
        "platform": "retty",
        "manifest": ROOT / "data/processed/recognition/retty_quality_batch4_ppv6_20261126/ppv6_crops/labeled_crops.jsonl",
        "crops_root": ROOT / "data/processed/recognition/retty_quality_batch4_ppv6_20261126/ppv6_crops",
    },
    {
        "dataset": "retty_batch3_ppv6",
        "platform": "retty",
        "manifest": ROOT / "data/processed/recognition/retty_quality_batch3_ppv6_20261125/ppv6_crops/labeled_crops.jsonl",
        "crops_root": ROOT / "data/processed/recognition/retty_quality_batch3_ppv6_20261125/ppv6_crops",
    },
    {
        "dataset": "retty_quality300_yolo",
        "platform": "retty",
        "manifest": ROOT / "data/processed/recognition/retty_quality300_vlm_20261121/labeled_crops.jsonl",
        "crops_root": ROOT / "data/processed/recognition/retty_quality300_vlm_20261121",
    },
    {
        "dataset": "retty_quality_next300_yolo",
        "platform": "retty",
        "manifest": ROOT / "data/processed/recognition/retty_quality_next300_vlm_20261122/labeled_crops.jsonl",
        "crops_root": ROOT / "data/processed/recognition/retty_quality_next300_vlm_20261122",
    },
    {
        "dataset": "tabelog_quality200_yolo",
        "platform": "tabelog",
        "manifest": ROOT / "data/processed/recognition/tabelog_quality200_vlm_20261121/yolo_crops/labeled_crops.jsonl",
        "crops_root": ROOT / "data/processed/recognition/tabelog_quality200_vlm_20261121/yolo_crops",
    },
    {
        "dataset": "tabelog_quality500_yolo",
        "platform": "tabelog",
        "manifest": ROOT / "data/processed/recognition/tabelog_quality500_vlm_20261121/yolo_crops/labeled_crops.jsonl",
        "crops_root": ROOT / "data/processed/recognition/tabelog_quality500_vlm_20261121/yolo_crops",
    },
]


def load_all_menu_ratings() -> dict[str, dict[str, Any]]:
    by_pid: dict[str, dict[str, Any]] = {}
    for rf in RATING_FILES:
        if not rf.is_file():
            continue
        labels = json.loads(rf.read_text(encoding="utf-8")).get("labels", {})
        for uid, rec in labels.items():
            pid = str(rec.get("page_id") or uid.split("__", 1)[-1])
            lbl = str(rec.get("label") or "").strip()
            by_pid[pid] = {
                "rating": lbl if lbl else "unranked",
                "heavily_handwritten": bool(rec.get("heavily_handwritten", False)),
                "rotated": bool(rec.get("rotated", False)),
                "rating_source": rf.name,
            }
    return by_pid


def resolve_crop_path(crops_root: Path, rel_or_abs: str | None) -> Path | None:
    if not rel_or_abs:
        return None
    p = Path(rel_or_abs)
    if p.is_absolute() and p.is_file():
        return p
    cand = (crops_root / rel_or_abs).resolve()
    if cand.is_file():
        return cand
    cand2 = (ROOT / rel_or_abs).resolve()
    if cand2.is_file():
        return cand2
    return None


def main() -> int:
    t0 = time.perf_counter()
    ratings_by_pid = load_all_menu_ratings()
    print(f"[PACK] Loaded manual menu ratings for {len(ratings_by_pid)} pages", flush=True)

    OUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = OUT_ZIP.with_suffix(".zip.tmp")

    manifest_rows: list[dict[str, Any]] = []
    by_dataset = Counter()
    by_platform = Counter()
    by_rating = Counter()
    by_status = Counter()
    excluded_r12 = 0
    missing_imgs = 0
    files_written = 0
    written_arcnames: set[str] = set()

    # Use ZIP_STORED for PNGs (already compressed — 10x faster and same size!) and DEFLATED for JSON/JSONL/MD
    with zipfile.ZipFile(tmp_zip, "w", allowZip64=True) as zf:
        # Include manual menu rating ledgers
        for rf in RATING_FILES:
            if rf.is_file():
                arc = f"reviews/{rf.name}"
                zf.write(rf, arcname=arc, compress_type=zipfile.ZIP_DEFLATED)
                written_arcnames.add(arc)

        for src in SOURCES:
            ds = src["dataset"]
            plat = src["platform"]
            mp: Path = src["manifest"]
            crops_root: Path = src["crops_root"]
            masked_dir: Path | None = src.get("masked_dir")
            is_b8 = bool(src.get("is_b8_final", False))

            if not mp.is_file():
                print(f"[PACK] SKIP missing manifest: {mp}", flush=True)
                continue

            ds_added = 0
            for ln in mp.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                cid = str(r.get("crop_id") or r.get("record_id") or "")
                pid = str(r.get("page_id") or r.get("source_page_id") or r.get("source_menu") or cid.split("__")[0])

                # Determine menu rating
                m_info = ratings_by_pid.get(pid)
                if m_info is not None:
                    rat = m_info["rating"]
                    is_hw = m_info["heavily_handwritten"]
                    is_rot = m_info["rotated"]
                elif r.get("manual_rating"):
                    rat = str(r["manual_rating"])
                    is_hw = bool(r.get("heavily_handwritten", False))
                    is_rot = False
                else:
                    rat = "unranked"
                    is_hw = bool(r.get("heavily_handwritten", False))
                    is_rot = False

                # Strictly exclude Ranked 1 and 2; keep ONLY Ranked 3, 4, 5, and Unranked
                if rat in ("1", "2"):
                    excluded_r12 += 1
                    continue

                # Keep OK + verified blanks (skip UNCERTAIN / TRUNCATED / MULTILINE / UNLABELED)
                if is_b8:
                    status = "NOISE_BLANK" if not str(r.get("text") or "").strip() else "OK"
                    text = str(r.get("text") or "").strip()
                    label_source = str(r.get("label_source") or "batch8_r35")
                else:
                    status = str(r.get("status") or "OK").upper()
                    text = str(r.get("text") or r.get("canonical_text") or "").strip()
                    label_source = str(r.get("label_source") or r.get("provider") or ds)
                    if status not in ("OK", "NOISE"):
                        continue
                    if status == "OK" and not text:
                        continue

                # Resolve CTC crop image (and optional display / masked crop)
                ctc_p = resolve_crop_path(crops_root, r.get("image_abs") or r.get("ctc_crop") or r.get("image_rel") or r.get("image"))
                disp_p = resolve_crop_path(crops_root, r.get("display_crop"))
                if ctc_p is None and disp_p is None:
                    missing_imgs += 1
                    continue

                ctc_arc = ""
                if ctc_p is not None:
                    ctc_arc = f"crops/{ds}/ctc/{ctc_p.name}"
                    if ctc_arc not in written_arcnames:
                        zf.write(ctc_p, arcname=ctc_arc, compress_type=zipfile.ZIP_STORED)
                        written_arcnames.add(ctc_arc)
                        files_written += 1

                disp_arc = ""
                if disp_p is not None and disp_p != ctc_p:
                    disp_arc = f"crops/{ds}/display/{disp_p.name}"
                    if disp_arc not in written_arcnames:
                        zf.write(disp_p, arcname=disp_arc, compress_type=zipfile.ZIP_STORED)
                        written_arcnames.add(disp_arc)
                        files_written += 1

                masked_arc = ""
                if masked_dir is not None and cid:
                    mp_img = masked_dir / f"{cid}.png"
                    if mp_img.is_file():
                        masked_arc = f"crops/{ds}/ctc_masked/{mp_img.name}"
                        if masked_arc not in written_arcnames:
                            zf.write(mp_img, arcname=masked_arc, compress_type=zipfile.ZIP_STORED)
                            written_arcnames.add(masked_arc)
                            files_written += 1

                out_row = {
                    "crop_id": cid,
                    "dataset": ds,
                    "platform": plat,
                    "page_id": pid,
                    "restaurant_id": str(r.get("restaurant_id") or ""),
                    "split": str(r.get("split") or "unassigned"),
                    "menu_rating": rat,
                    "heavily_handwritten": is_hw,
                    "menu_rotated_originally": is_rot,
                    "orientation_flag": int(r.get("orientation_flag", 0)),
                    "status": status,
                    "text": text,
                    "label_source": label_source,
                    "ctc_crop_in_zip": ctc_arc,
                    "display_crop_in_zip": disp_arc,
                    "masked_crop_in_zip": masked_arc,
                }
                manifest_rows.append(out_row)
                by_dataset[ds] += 1
                by_platform[plat] += 1
                by_rating[rat] += 1
                by_status[status] += 1
                ds_added += 1

            print(f"[PACK] {ds:30s}: packed={ds_added:6d} crops (elapsed={time.perf_counter()-t0:.1f}s)", flush=True)

        # Write unified manifest, summary JSON, and README inside the ZIP
        manifest_bytes = ("\n".join(json.dumps(r, ensure_ascii=False) for r in manifest_rows) + "\n").encode("utf-8")
        zf.writestr("manifest_all_real_crops.jsonl", manifest_bytes, compress_type=zipfile.ZIP_DEFLATED)

        summary = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "total_crops": len(manifest_rows),
            "total_png_files_in_zip": files_written,
            "excluded_rating_1_or_2": excluded_r12,
            "missing_image_rows_skipped": missing_imgs,
            "by_platform": dict(by_platform),
            "by_menu_rating": dict(by_rating),
            "by_status": dict(by_status),
            "by_dataset": dict(by_dataset),
        }
        zf.writestr("dataset_summary.json", (json.dumps(summary, indent=2, ensure_ascii=False) + "\n").encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)

        readme = (
            "# Real Japanese Menu Crops Archive (Retty + Tabelog, Ranked 3-5 & Unranked)\n\n"
            f"- Created: {summary['created_at_utc']}\n"
            f"- Total labeled crops: {summary['total_crops']:,} ({summary['total_png_files_in_zip']:,} PNG files)\n"
            f"- Platforms: {summary['by_platform']}\n"
            f"- Ratings included: {summary['by_menu_rating']} (Rating 1-2 strictly excluded: {excluded_r12:,} skipped)\n\n"
            "## Contents\n"
            "- `manifest_all_real_crops.jsonl`: Unified metadata + exact labels + zip-relative image paths for every crop.\n"
            "- `dataset_summary.json`: Exact counts by platform, dataset, rating, and status.\n"
            "- `reviews/`: Original manual 1-5 menu rating ledgers.\n"
            "- `crops/<dataset>/ctc/`: 64px-height CTC training strips (`orientation_flag=1` is native vertical rotated 90 deg CCW).\n"
            "- `crops/<dataset>/display/`: Upright display crops (where available).\n"
            "- `crops/<dataset>/ctc_masked/`: Neighbor-contour masked CTC strips (Batch 8 overlapping boxes).\n"
        )
        zf.writestr("README.md", readme.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)

    tmp_zip.replace(OUT_ZIP)
    size_gb = OUT_ZIP.stat().st_size / (1024 ** 3)
    print(f"\n[DONE] Wrote {OUT_ZIP} ({size_gb:.2f} GB) in {time.perf_counter()-t0:.1f}s", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
