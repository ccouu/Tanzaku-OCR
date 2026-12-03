"""Materialize upright oriented_sources/*.png (applying the 13 manual rotation angles),
restaurant-disjoint 80/10/10 train/val/test split, and pages_manifest_r45.jsonl
for Batch 7 Rank 4-5 menus (302 Rank 5 + 158 Rank 4 = 460 menus).
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys
from typing import Any

from PIL import Image, ImageOps

ROOT = Path(r"D:\profolio\japanese_translation")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LABELS_JSON = ROOT / "reviews/menu_batch7_manual_labels.json"
ROT_JSON = ROOT / "reviews/menu_batch7_rotation_angles.json"
OUT_ROOT = ROOT / "data/processed/recognition/retty_quality_batch7_ppv6_20261202"
ORIENTED_DIR = OUT_ROOT / "oriented_sources"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def apply_cw_rotation(im: Image.Image, cw_deg: int) -> Image.Image:
    cw_deg = cw_deg % 360
    if cw_deg == 0:
        return im
    if cw_deg == 90:
        return im.transpose(Image.Transpose.ROTATE_270)
    if cw_deg == 180:
        return im.transpose(Image.Transpose.ROTATE_180)
    if cw_deg == 270:
        return im.transpose(Image.Transpose.ROTATE_90)
    return im


def main() -> int:
    ORIENTED_DIR.mkdir(parents=True, exist_ok=True)
    labels = json.loads(LABELS_JSON.read_text(encoding="utf-8")).get("labels", {})
    rot_map = {
        v["page_id"]: int(v.get("fix_rotate_cw_deg", 0))
        for v in json.loads(ROT_JSON.read_text(encoding="utf-8")).get("rotations", {}).values()
    }

    # Filter strictly to Rank 4-5 (302 R5 + 158 R4 = 460 menus)
    r45_recs = []
    for uid, rec in labels.items():
        rat = str(rec.get("label") or "")
        if rat not in ("4", "5"):
            continue
        r45_recs.append(rec)

    # Restaurant-disjoint 80 / 10 / 10 split (deterministic seed)
    rids = sorted({str(r["restaurant_id"]) for r in r45_recs})
    rng = random.Random(20261202)
    rng.shuffle(rids)
    n_test = max(1, int(round(len(rids) * 0.10)))
    n_val = max(1, int(round(len(rids) * 0.10)))
    test_rids = set(rids[:n_test])
    val_rids = set(rids[n_test : n_test + n_val])

    splits_map: dict[str, dict[str, Any]] = {}
    for rid in sorted(rids):
        sp = "test" if rid in test_rids else ("val" if rid in val_rids else "train")
        splits_map[rid] = {"split": sp, "group_id": f"retty_grp_{rid}"}

    (OUT_ROOT / "frozen_group_splits.json").write_text(
        json.dumps({"cohort": "batch7_r45", "seed": 20261202, "restaurants": len(rids), "splits": splits_map}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # Priority sort: Rating 5 first, then Rating 4
    r45_recs.sort(key=lambda r: (0 if str(r["label"]) == "5" else 1, str(r["page_id"])))

    manifest_rows = []
    counts = Counter()
    rotated_applied = 0
    for rec in r45_recs:
        pid = str(rec["page_id"])
        rid = str(rec["restaurant_id"])
        raw_rel = str(rec["image_rel"])
        raw_abs = (ROOT / raw_rel).resolve()
        if not raw_abs.is_file():
            continue
        cw = rot_map.get(pid, 0)
        if cw != 0:
            rotated_applied += 1
        out_png = ORIENTED_DIR / f"{pid}.png"
        if not out_png.is_file():
            with Image.open(raw_abs) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                im = apply_cw_rotation(im, cw)
                im.save(out_png, format="PNG")
        sp = splits_map[rid]["split"]
        rat = str(rec["label"])
        hw = bool(rec.get("heavily_handwritten", False))
        counts[f"{sp}_R{rat}"] += 1
        counts[f"{sp}_{'hw' if hw else 'std'}"] += 1
        manifest_rows.append(
            {
                "page_id": pid,
                "restaurant_id": rid,
                "group_id": f"retty_grp_{rid}",
                "split": sp,
                "domain_type": "retty_menu",
                "source_raw_rel": raw_rel,
                "original_sha256": sha256_file(raw_abs),
                "upright_png_rel": out_png.relative_to(ROOT).as_posix(),
                "upright_sha256": sha256_file(out_png),
                "rotation_cw_applied": cw,
                "manual_rating": rat,
                "heavily_handwritten": hw,
            }
        )

    out_mf = OUT_ROOT / "pages_manifest_r45.jsonl"
    with out_mf.open("w", encoding="utf-8") as f:
        for row in manifest_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"[DONE] Materialized {len(manifest_rows)} Batch 7 R4-5 oriented menus ({rotated_applied} rotated) -> {out_mf}\n"
        f"Counts: {dict(sorted(counts.items()))}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
