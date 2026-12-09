#!/usr/bin/env python3
"""Apply user-verified rotation angles to the 54 Batch 8 R3-5 rotated menus and purge stale crops/predictions.

Idempotent via `reviews/menu_batch8_r35_rotation_applied.json` so images are never double-rotated.
After running this script:
  1. Run `.venv-ppocrv6/Scripts/python.exe -m src.data.ppocrv6_magazine_crops --pages-manifest <pages_manifest_rot54.jsonl> --out-root <ppv6_crops_rot54_tmp>`
  2. Merge the new crops into `ppv6_crops/` via `--merge-recrops`
  3. Run `scripts/data/run_batch8_3model_consensus.py` (auto-runs only on the newly recropped crop_ids)
  4. Run `scripts/data/organize_batch8_r35_consensus.py`
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
ROT_ANGLES_JSON = ROOT / "reviews/menu_batch8_r35_rotation_angles.json"
ROT_APPLIED_JSON = ROOT / "reviews/menu_batch8_r35_rotation_applied.json"
PROC_DIR = ROOT / "data/processed/recognition/retty_batch8_500jp_20261205"
PAGES_MANIFEST = PROC_DIR / "pages_manifest_hi10.jsonl"
ROT54_PAGES_MANIFEST = PROC_DIR / "pages_manifest_rot54.jsonl"
CROPS_ROOT = PROC_DIR / "ppv6_crops"
ROT54_TMP_ROOT = PROC_DIR / "ppv6_crops_rot54_tmp"
CONSENSUS_DIR = PROC_DIR / "local_consensus_3model"

TRANSPOSE_BY_CW = {
    90: Image.Transpose.ROTATE_270,
    180: Image.Transpose.ROTATE_180,
    270: Image.Transpose.ROTATE_90,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def apply_rotations_and_purge() -> int:
    rot_data = json.loads(ROT_ANGLES_JSON.read_text(encoding="utf-8"))
    rotations: dict[str, dict[str, Any]] = rot_data.get("rotations", {})
    if not rotations:
        print("No rotation entries found.")
        return 0

    applied: dict[str, dict[str, Any]] = {}
    if ROT_APPLIED_JSON.is_file():
        applied = json.loads(ROT_APPLIED_JSON.read_text(encoding="utf-8")).get("applied", {})

    rotated_page_ids: set[str] = set()
    updated_meta: dict[str, dict[str, Any]] = {}
    newly_rotated = 0

    for uid, rec in rotations.items():
        pid = str(rec["page_id"])
        deg = int(rec.get("fix_rotate_cw_deg", 0))
        if deg not in (90, 180, 270):
            continue
        rotated_page_ids.add(pid)
        img_path = (ROOT / rec["upright_png_rel"]).resolve()
        if not img_path.is_file():
            raise FileNotFoundError(f"Missing oriented_sources image: {img_path}")

        if pid not in applied:
            old_sha = sha256_file(img_path)
            with Image.open(img_path) as im:
                old_wh = [im.width, im.height]
                fixed = im.transpose(TRANSPOSE_BY_CW[deg])
                new_wh = [fixed.width, fixed.height]
                tmp_img = img_path.with_suffix(".rot.tmp.png")
                fixed.save(tmp_img, format="PNG")
            tmp_img.replace(img_path)
            new_sha = sha256_file(img_path)
            applied[pid] = {
                "uid": uid,
                "page_id": pid,
                "fix_rotate_cw_deg": deg,
                "old_wh": old_wh,
                "new_wh": new_wh,
                "old_sha256": old_sha,
                "new_sha256": new_sha,
                "applied_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            newly_rotated += 1
        updated_meta[pid] = applied[pid]

    # Save idempotency receipt atomically
    tmp_app = ROT_APPLIED_JSON.with_suffix(".json.tmp")
    tmp_app.write_text(
        json.dumps(
            {
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                "total_applied": len(applied),
                "applied": applied,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    tmp_app.replace(ROT_APPLIED_JSON)
    print(f"Rotated {newly_rotated} menus in place (total applied receipt: {len(applied)}).")

    # Update pages_manifest_hi10.jsonl & write pages_manifest_rot54.jsonl
    all_pages: list[dict[str, Any]] = []
    rot54_pages: list[dict[str, Any]] = []
    for ln in PAGES_MANIFEST.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        pid = str(r.get("page_id") or r.get("source_id") or "")
        if pid in updated_meta:
            m = updated_meta[pid]
            r["source_sha256"] = m["new_sha256"]
            r["upright_sha256"] = m["new_sha256"]
            r["width"] = m["new_wh"][0]
            r["height"] = m["new_wh"][1]
            r["manual_fix_rotate_cw_deg"] = m["fix_rotate_cw_deg"]
            rot54_pages.append(r)
        all_pages.append(r)

    tmp_pm = PAGES_MANIFEST.with_suffix(".jsonl.tmp")
    with tmp_pm.open("w", encoding="utf-8") as f:
        for r in all_pages:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp_pm.replace(PAGES_MANIFEST)

    with ROT54_PAGES_MANIFEST.open("w", encoding="utf-8") as f:
        for r in rot54_pages:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Updated pages_manifest_hi10.jsonl and wrote {len(rot54_pages)} pages to {ROT54_PAGES_MANIFEST.name}.")

    # Purge old crops for those 54 pages from ppv6_crops/crops_manifest.jsonl and disk
    crops_manifest = CROPS_ROOT / "crops_manifest.jsonl"
    kept_crops: list[str] = []
    removed_crop_ids: set[str] = set()
    for ln in crops_manifest.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        pid = str(r.get("source_page_id") or r.get("source_menu") or "")
        if pid in rotated_page_ids:
            removed_crop_ids.add(str(r["crop_id"]))
            for key in ("display_crop", "ctc_crop"):
                rel = r.get(key)
                if rel:
                    p = CROPS_ROOT / rel
                    if p.is_file():
                        p.unlink()
        else:
            kept_crops.append(ln)

    tmp_cm = crops_manifest.with_suffix(".jsonl.tmp")
    tmp_cm.write_text("\n".join(kept_crops) + ("\n" if kept_crops else ""), encoding="utf-8")
    tmp_cm.replace(crops_manifest)
    print(f"Purged {len(removed_crop_ids)} stale crops from crops_manifest.jsonl (kept {len(kept_crops)}).")

    # Purge old predictions for those crop_ids from all 4 local_consensus_3model cache files
    for fname in ("preds_l4_v15.jsonl", "l4_char_conf.jsonl", "preds_qwen3vl.jsonl", "preds_paddleocr_vl.jsonl"):
        fp = CONSENSUS_DIR / fname
        if not fp.is_file():
            continue
        kept_lines: list[str] = []
        dropped = 0
        for ln in fp.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            cid = str(r.get("crop_id") or "")
            pid = cid.split("__ppv6_", 1)[0]
            if cid in removed_crop_ids or pid in rotated_page_ids:
                dropped += 1
            else:
                kept_lines.append(ln)
        tmp_f = fp.with_suffix(".jsonl.tmp")
        tmp_f.write_text("\n".join(kept_lines) + ("\n" if kept_lines else ""), encoding="utf-8")
        tmp_f.replace(fp)
        print(f"Purged {dropped} stale rows from {fname} (kept {len(kept_lines)}).")

    # Clean any previous tmp recrop directory
    if ROT54_TMP_ROOT.exists():
        shutil.rmtree(ROT54_TMP_ROOT)
    return 0


def merge_recrops() -> int:
    tmp_manifest = ROT54_TMP_ROOT / "crops_manifest.jsonl"
    if not tmp_manifest.is_file():
        raise FileNotFoundError(f"Missing temporary recrop manifest: {tmp_manifest}")

    new_lines: list[str] = []
    copied = 0
    for ln in tmp_manifest.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        for key in ("display_crop", "ctc_crop"):
            rel = r.get(key)
            if rel:
                src = ROT54_TMP_ROOT / rel
                dst = CROPS_ROOT / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                copied += 1
        new_lines.append(ln)

    crops_manifest = CROPS_ROOT / "crops_manifest.jsonl"
    with crops_manifest.open("a", encoding="utf-8") as f:
        for ln in new_lines:
            f.write(ln + "\n")

    shutil.rmtree(ROT54_TMP_ROOT)
    print(f"Merged {len(new_lines)} newly recropped crops ({copied} PNGs) into {crops_manifest} and cleaned tmp dir.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--merge-recrops", action="store_true", help="Merge tmp recrops into main ppv6_crops/")
    args = ap.parse_args()
    if args.merge_recrops:
        return merge_recrops()
    return apply_rotations_and_purge()


if __name__ == "__main__":
    raise SystemExit(main())
