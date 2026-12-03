"""Stage 2 Segmentation (`stage2_seg_l1_v01`) Full Data Inventory, Dedup, Locked Split & Rotation Normalization.

Inventories ALL original GenAI and scraped web menu collections (Retty, Tabelog, Hotpepper),
honors explicit Keep/Exclude ledgers and NON_MENU exclusions (never silently reviving excluded
or non-menu photos), groups pages by restaurant/source-page + transitive SHA-256 & perceptual
dHash duplicates, preserves all locked heldout splits (resolving conflicts conservatively to
heldout), assigns unassigned eligible groups deterministically 80/10/10, and applies confirmed
rotation corrections losslessly via `src.data.source_page_screening` while keeping original
`source_sha256` immutable.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.deployment.bundle_manifest import sha256_file

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
NON_MENU_COLLECTIONS = {"tabelog_interiors", "genai_seeds"}
GENAI_COLLECTIONS = {
    "gemini_banana_mobile_menus_50": "genai_banana_001_130",
    "gemini_banana_mobile_menus_train_50": "genai_banana_train50",
    "gemini_banana_mobile_menus_train_60": "genai_banana_train60",
}


def compute_dhash64(img: Image.Image) -> str:
    """64-bit perceptual difference hash (8x9 grayscale) for near-duplicate grouping."""
    gray = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    px = list(gray.get_flattened_data()) if hasattr(gray, "get_flattened_data") else list(gray.getdata())
    bits = 0
    for r in range(8):
        row = px[r * 9 : (r + 1) * 9]
        for c in range(8):
            bits = (bits << 1) | (1 if row[c] > row[c + 1] else 0)
    return f"{bits:016x}"


def _extract_restaurant_id(provider: str, cname: str, p: Path) -> str:
    stem = p.stem
    parts = stem.split("_")
    if provider == "retty" and len(parts) >= 2 and parts[0].lower() == "retty":
        return parts[1]
    if provider == "tabelog" and len(parts) >= 2 and parts[0].lower() == "menu":
        return parts[1]
    if cname == "tabelog_selected_menu_manual":
        return stem
    return stem


def _load_decision_ledger(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    obj = json.loads(path.read_text(encoding="utf-8"))
    decs = obj.get("decisions", obj) if isinstance(obj, dict) else {}
    return decs if isinstance(decs, dict) else {}


def _load_screening_ledger(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return out
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        sha = str(rec.get("source_sha256", "")).strip()
        if sha:
            out[sha] = rec
    return out


def _load_restaurant_splits(root: Path) -> dict[str, str]:
    """Map restaurant_id / source_id -> locked split ('train' | 'val' | 'test')."""
    rest_split: dict[str, str] = {}
    split_files = [
        root / "data/processed/recognition/retty_quality300_vlm_20261121/splits/restaurant_splits_20261121.json",
        root / "data/processed/recognition/retty_quality_next300_vlm_20261122/splits/restaurant_splits_20261122.json",
        root / "data/processed/recognition/tabelog_quality200_vlm_20261121/splits/restaurant_splits_20261121.json",
        root / "data/processed/recognition/tabelog_quality500_vlm_20261121/splits/restaurant_splits_20261121.json",
    ]
    priority = {"test": 3, "val": 2, "train": 1}
    for sf in split_files:
        if not sf.is_file():
            continue
        obj = json.loads(sf.read_text(encoding="utf-8"))
        # Handle {"train": [...], "val": [...], "test": [...]} or {"restaurant_to_split": {...}}
        r2s = obj.get("restaurant_to_split") or obj.get("splits") or obj
        if isinstance(r2s, dict):
            if all(k in ("train", "val", "test") for k in r2s.keys() if isinstance(r2s[k], list)):
                for sp in ("train", "val", "test"):
                    for rid in r2s.get(sp, []):
                        rid_s = str(rid)
                        if priority.get(sp, 0) > priority.get(rest_split.get(rid_s, ""), 0):
                            rest_split[rid_s] = sp
            else:
                for rid, sp in r2s.items():
                    if isinstance(sp, str) and sp in priority:
                        rid_s = str(rid)
                        if priority[sp] > priority.get(rest_split.get(rid_s, ""), 0):
                            rest_split[rid_s] = sp
    return rest_split


def _load_banana130_locked_splits(root: Path) -> dict[str, str]:
    """Map menu filename (e.g. menu-010.jpg) -> locked V5 OBB split."""
    out: dict[str, str] = {}
    b130 = root / "data/datasets/detection/banana130_v5"
    for sp in ("train", "val", "test"):
        im_dir = b130 / "images" / sp
        if im_dir.is_dir():
            for p in im_dir.iterdir():
                if p.is_file():
                    out[p.name] = sp
    return out


def _deterministic_split(group_key: str) -> str:
    h = int(hashlib.sha256(f"stage2_seg_l1_v01|{group_key}".encode("utf-8")).hexdigest()[:8], 16) % 100
    if h < 80:
        return "train"
    if h < 90:
        return "val"
    return "test"


def _apply_lossless_rotation(rgb: Image.Image, cw_degrees: int) -> Image.Image:
    rot = int(cw_degrees) % 360
    if rot == 90:
        return rgb.transpose(Image.Transpose.ROTATE_270)
    if rot == 180:
        return rgb.transpose(Image.Transpose.ROTATE_180)
    if rot == 270:
        return rgb.transpose(Image.Transpose.ROTATE_90)
    return rgb


def build_stage2_seg_inventory(
    *,
    root: Path = ROOT,
    out_dataset_dir: Path | None = None,
    out_exp_dir: Path | None = None,
) -> dict[str, Any]:
    """Build complete audited inventory, locked splits, and lossless normalized pages for `stage2_seg_l1_v01`."""
    root = Path(root).resolve()
    ds_dir = (out_dataset_dir or (root / "data/processed/detection/stage2_seg_l1_v01")).resolve()
    exp_dir = (out_exp_dir or (root / "outputs/detection/experiments/stage2_seg_l1_v01")).resolve()
    norm_dir = ds_dir / "normalized_pages"
    norm_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)

    retty_dec = _load_decision_ledger(root / "outputs/recognition/review/retty_all_menus_selection/decisions.json")
    tabelog_dec = _load_decision_ledger(root / "outputs/recognition/review/tabelog_all_menus_selection/decisions.json")
    all_dec = {**retty_dec, **tabelog_dec}
    screening = _load_screening_ledger(
        root / "outputs/recognition/training_runs/l2_selected_menus_rotation_vocab_real30_full4/page_screening/screening_decisions.jsonl"
    )
    rest_splits = _load_restaurant_splits(root)
    banana_splits = _load_banana130_locked_splits(root)

    # 1. Inventory ALL raw collections (counts & exclusions)
    raw_root = root / "data/raw"
    provider_counts: dict[str, dict[str, Any]] = {}
    eligible_candidates: list[dict[str, Any]] = []
    excluded_records: list[dict[str, Any]] = []

    for col_dir in sorted(raw_root.iterdir()):
        if not col_dir.is_dir():
            continue
        cname = col_dir.name
        imgs = sorted(
            p
            for p in col_dir.rglob("*")
            if p.is_file()
            and p.suffix.lower() in IMG_EXTS
            and "crop" not in p.parent.name.lower()
            and "canvas" not in p.parent.name.lower()
        )
        col_stats: dict[str, Any] = {
            "raw_image_count": len(imgs),
            "eligible_count": 0,
            "excluded_count": 0,
            "exclusion_reasons": Counter(),
        }

        if cname in NON_MENU_COLLECTIONS:
            col_stats["excluded_count"] = len(imgs)
            col_stats["exclusion_reasons"]["non_menu_collection"] = len(imgs)
            provider_counts[cname] = {**col_stats, "exclusion_reasons": dict(col_stats["exclusion_reasons"])}
            continue

        if cname in GENAI_COLLECTIONS:
            family = GENAI_COLLECTIONS[cname]
            for p in imgs:
                if not p.name.startswith("menu-"):
                    col_stats["excluded_count"] += 1
                    col_stats["exclusion_reasons"]["non_menu_filename"] += 1
                    continue
                sha = sha256_file(p)
                locked_sp = banana_splits.get(p.name) if cname == "gemini_banana_mobile_menus_50" else None
                eligible_candidates.append(
                    {
                        "page_id": f"{family}__{p.stem}",
                        "provider": "gemini_banana",
                        "collection": cname,
                        "rel_path": p.relative_to(root).as_posix(),
                        "original_sha256": sha,
                        "group_key": f"genai:{family}:{p.stem}",
                        "locked_split": locked_sp,
                        "rotation_cw_deg": 0,
                        "rotation_source": "pre_oriented_genai",
                        "has_existing_v5_obb_label": cname == "gemini_banana_mobile_menus_50",
                    }
                )
                col_stats["eligible_count"] += 1
            provider_counts[cname] = {**col_stats, "exclusion_reasons": dict(col_stats["exclusion_reasons"])}
            continue

        # Scraped real web collections (Retty / Tabelog / Hotpepper)
        # Only include pages explicitly KEPT in user Keep/Exclude ledgers, OR curated manual/test sets
        is_manual_or_test = cname in ("tabelog_selected_menu_manual", "tabelog_test_100")
        for p in imgs:
            low_name = p.name.lower()
            if "contact_sheet" in low_name or "contact-sheet" in low_name:
                col_stats["excluded_count"] += 1
                col_stats["exclusion_reasons"]["contact_sheet_non_menu"] += 1
                continue
            sha = sha256_file(p)
            dec_entry = all_dec.get(sha)
            scr_entry = screening.get(sha)

            if dec_entry is not None:
                decision = str(dec_entry.get("decision", "")).lower()
                if decision != "keep":
                    col_stats["excluded_count"] += 1
                    col_stats["exclusion_reasons"]["explicit_user_exclude"] += 1
                    excluded_records.append(
                        {"rel_path": p.relative_to(root).as_posix(), "original_sha256": sha, "reason": "explicit_user_exclude"}
                    )
                    continue
            elif not is_manual_or_test:
                # Unselected scraped restaurant photo (majority are food/interior NON_MENU photos)
                col_stats["excluded_count"] += 1
                col_stats["exclusion_reasons"]["not_in_kept_menu_ledger"] += 1
                continue

            # Check confirmed rotation screening decision
            rot_deg = 0
            rot_src = "exif_upright_default"
            if scr_entry is not None:
                pdec = str(scr_entry.get("page_decision", "MENU")).upper()
                if pdec in ("NON_MENU", "EXCLUDE", "SEVERE_DISTORTION"):
                    col_stats["excluded_count"] += 1
                    col_stats["exclusion_reasons"][f"screening_{pdec.lower()}"] += 1
                    excluded_records.append(
                        {"rel_path": p.relative_to(root).as_posix(), "original_sha256": sha, "reason": f"screening_{pdec.lower()}"}
                    )
                    continue
                rot_deg = int(scr_entry.get("rotation_correction_cw_degrees", 0) or 0)
                rot_src = f"confirmed_screening_v2:{pdec}"

            # Determine restaurant group key & locked split
            provider = "retty" if cname.startswith("retty") else ("tabelog" if cname.startswith("tabelog") else "hotpepper")
            rest_id = _extract_restaurant_id(provider, cname, p)
            locked_sp = "test" if cname == "tabelog_test_100" else rest_splits.get(rest_id)

            eligible_candidates.append(
                {
                    "page_id": f"{provider}__{cname}__{sha[:12]}",
                    "provider": provider,
                    "collection": cname,
                    "rel_path": p.relative_to(root).as_posix(),
                    "original_sha256": sha,
                    "group_key": f"{provider}:{rest_id}",
                    "locked_split": locked_sp,
                    "rotation_cw_deg": rot_deg,
                    "rotation_source": rot_src,
                    "has_existing_v5_obb_label": False,
                }
            )
            col_stats["eligible_count"] += 1

        provider_counts[cname] = {**col_stats, "exclusion_reasons": dict(col_stats["exclusion_reasons"])}

    # 2. Deduplicate by exact original_sha256 AND perceptual dHash (transitive grouping)
    seen_sha: set[str] = set()
    unique_pages: list[dict[str, Any]] = []
    sha_duplicates = 0
    dhash_to_group: dict[str, str] = {}

    for rec in eligible_candidates:
        sha = rec["original_sha256"]
        if sha in seen_sha:
            sha_duplicates += 1
            continue
        seen_sha.add(sha)

        src_path = root / rec["rel_path"]
        try:
            with Image.open(src_path) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                if rec["rotation_cw_deg"] in (90, 180, 270):
                    rgb = _apply_lossless_rotation(rgb, rec["rotation_cw_deg"])
                dh = compute_dhash64(rgb)
                w, h = rgb.size
                norm_name = f"{rec['page_id']}.png"
                norm_path = norm_dir / norm_name
                if not norm_path.is_file():
                    rgb.save(norm_path, format="PNG")
        except Exception as exc:
            excluded_records.append(
                {"rel_path": rec["rel_path"], "original_sha256": sha, "reason": f"corrupt_image:{exc}"}
            )
            continue

        # Transitive perceptual-duplicate grouping: merge group keys sharing exact dHash
        gkey = rec["group_key"]
        if dh in dhash_to_group:
            gkey = dhash_to_group[dh]
        else:
            dhash_to_group[dh] = gkey

        rec_out = {
            **rec,
            "group_key": gkey,
            "dhash64": dh,
            "normalized_rel_path": norm_path.relative_to(root).as_posix(),
            "width": w,
            "height": h,
        }
        unique_pages.append(rec_out)

    # 3. Assign locked splits at group level (conflicts resolve conservatively to heldout: test > val > train)
    split_prio = {"test": 3, "val": 2, "train": 1}
    group_locked: dict[str, str] = {}
    for rec in unique_pages:
        sp = rec["locked_split"]
        if sp in split_prio:
            gk = rec["group_key"]
            if split_prio[sp] > split_prio.get(group_locked.get(gk, ""), 0):
                group_locked[gk] = sp

    split_counts = Counter()
    provider_split_counts: dict[str, Counter] = defaultdict(Counter)
    for rec in unique_pages:
        gk = rec["group_key"]
        assigned = group_locked.get(gk) or _deterministic_split(gk)
        rec["split"] = assigned
        rec["split_source"] = "locked_existing" if gk in group_locked else "deterministic_80_10_10"
        split_counts[assigned] += 1
        provider_split_counts[rec["provider"]][assigned] += 1

    # Write manifest & audit
    manifest_jsonl = ds_dir / "pages_inventory.jsonl"
    with manifest_jsonl.open("w", encoding="utf-8") as f:
        for rec in unique_pages:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "lineage": "stage2_seg_l1_v01",
        "dataset_dir": ds_dir.relative_to(root).as_posix(),
        "total_unique_eligible_pages": len(unique_pages),
        "exact_sha_duplicates_collapsed": sha_duplicates,
        "explicit_excluded_logged": len(excluded_records),
        "split_counts": dict(split_counts),
        "provider_split_counts": {k: dict(v) for k, v in provider_split_counts.items()},
        "rotation_applied_counts": dict(Counter(r["rotation_cw_deg"] for r in unique_pages)),
        "provider_raw_inventory": provider_counts,
        "manifest_jsonl": manifest_jsonl.relative_to(root).as_posix(),
    }
    (exp_dir / "data_inventory_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (ds_dir / "excluded_pages_audit.json").write_text(
        json.dumps(excluded_records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    res = build_stage2_seg_inventory()
    print(json.dumps({k: v for k, v in res.items() if k != "provider_raw_inventory"}, indent=2))
