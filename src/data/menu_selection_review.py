"""Reusable non-destructive menu photo Keep/Exclude review server, catalog builder,
atomic decision ledger, and source->crop selection filter for future training preparation.

Key invariants:
- NEVER moves, deletes, or mutates original source photos or raw collection manifests.
- Deduplicates exact photo SHA-256 globally across collections (e.g., pilot20 imported into first300)
  while retaining every alias (`collection`, `namespaced_id`, `image_rel`, `imported_from_pilot`).
- Includes all VLM statuses (MENU, NON_MENU, SEVERE_DISTORTION, REVIEW) and separately filterable
  saved `non_qualifying` full-photo originals; excludes derived crops, canvases, and contact sheets.
- Thread-safe atomic JSON persistence (`decisions.json` + actionable `selection_manifest.json`).
- Held-out `val`/`test` photos NEVER migrate to `train` even when marked `keep`.
- Shared `filter_records_by_selection_manifest()` removes all derived crops/augmented views of
  excluded photos BEFORE character inventory / augmentation / sampling, without affecting
  out-of-scope providers/collections.
"""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import socket
import threading
import time
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Sequence

from PIL import Image, ImageOps

CATALOG_SCHEMA_VERSION = "menu_selection_catalog_v1"
DECISIONS_SCHEMA_VERSION = "menu_selection_decisions_v1"
MANIFEST_SCHEMA_VERSION = "menu_selection_manifest_v1"

VALID_DECISIONS = frozenset({"keep", "exclude", "unreviewed"})
VALID_MODES = frozenset({"only_marked_keep", "everything_except_exclude"})
DEFAULT_MODE = "only_marked_keep"


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_sha256(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _ensure_thumbnail(src_path: Path, thumb_path: Path, max_side: int = 360) -> None:
    if thumb_path.is_file():
        return
    thumb_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_path) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        rgb.thumbnail((max_side, max_side), Image.Resampling.BICUBIC)
        tmp = thumb_path.with_suffix(".jpg.tmp")
        rgb.save(tmp, format="JPEG", quality=84)
        os.replace(tmp, thumb_path)


def build_retty_all_menus_catalog(
    *,
    repo_root: Path,
    review_root: Path,
    collections: Sequence[dict[str, Any]] | None = None,
    generate_thumbnails: bool = True,
    scope_name: str = "retty_all_menus_selection",
    display_title: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build deduplicated full-photo catalog + inventory audit across all local Retty collections.

    Returns `(catalog_dict, audit_dict)` and writes `catalog.json` and `inventory_audit.json`.
    """
    repo_root = Path(repo_root).resolve()
    review_root = Path(review_root).resolve()
    review_root.mkdir(parents=True, exist_ok=True)
    thumbs_dir = review_root / "thumbnails"

    if collections is None:
        collections = [
            {
                "batch_id": "pilot20",
                "collection_name": "retty_menu_pilot_20_20261121",
                "raw_dir": repo_root / "data/raw/retty_menu_pilot_20_20261121",
                "screening_jsonl": None,
                "splits_json": None,
            },
            {
                "batch_id": "first300",
                "collection_name": "retty_menu_quality_300_20261121",
                "raw_dir": repo_root / "data/raw/retty_menu_quality_300_20261121",
                "screening_jsonl": repo_root / "data/processed/recognition/retty_quality300_vlm_20261121/page_screening/source_quality.jsonl",
                "splits_json": repo_root / "data/processed/recognition/retty_quality300_vlm_20261121/splits/restaurant_splits_20261121.json",
            },
            {
                "batch_id": "next300",
                "collection_name": "retty_menu_quality_next300_20261122",
                "raw_dir": repo_root / "data/raw/retty_menu_quality_next300_20261122",
                "screening_jsonl": repo_root / "data/processed/recognition/retty_quality_next300_vlm_20261122/page_screening/source_quality.jsonl",
                "splits_json": repo_root / "data/processed/recognition/retty_quality_next300_vlm_20261122/splits/restaurant_splits_20261122.json",
            },
        ]

    # Pre-load VLM screening & split metadata keyed by (collection_name, restaurant_id) and sha256
    screening_by_sha: dict[str, dict[str, Any]] = {}
    screening_by_rid: dict[tuple[str, str], dict[str, Any]] = {}
    splits_by_rid: dict[tuple[str, str], str] = {}
    near_dup_rids: set[str] = set()

    for col in collections:
        cname = col["collection_name"]
        sq_p = Path(col["screening_jsonl"]) if col.get("screening_jsonl") else None
        if sq_p and sq_p.is_file():
            for line in sq_p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("sha256"):
                    screening_by_sha[str(row["sha256"])] = row
                if row.get("restaurant_id") is not None:
                    screening_by_rid[(cname, str(row["restaurant_id"]))] = row
        sp_p = Path(col["splits_json"]) if col.get("splits_json") else None
        if sp_p and sp_p.is_file():
            sp_obj = json.loads(sp_p.read_text(encoding="utf-8"))
            if isinstance(sp_obj.get("restaurant_to_split"), dict):
                for rid, sp_name in sp_obj["restaurant_to_split"].items():
                    splits_by_rid[(cname, str(rid))] = str(sp_name)
            elif isinstance(sp_obj.get("splits"), dict):
                for rid, sp_val in sp_obj["splits"].items():
                    if isinstance(sp_val, dict) and sp_val.get("split"):
                        splits_by_rid[(cname, str(rid))] = str(sp_val["split"])
                    elif isinstance(sp_val, str) and sp_val:
                        splits_by_rid[(cname, str(rid))] = sp_val
            for pair in sp_obj.get("near_dup_pairs_dhash_le_6", []):
                if len(pair) >= 2:
                    near_dup_rids.add(str(pair[0]))
                    near_dup_rids.add(str(pair[1]))

    by_sha: dict[str, dict[str, Any]] = {}
    raw_accepted_seen = 0
    raw_nonq_seen = 0
    dedup_aliases_merged = 0
    missing_files: list[str] = []
    sha_mismatches: list[str] = []

    for col in collections:
        batch_id = str(col["batch_id"])
        cname = str(col["collection_name"])
        raw_dir = Path(col["raw_dir"]).resolve()
        mf_path = raw_dir / "manifest.json"
        if not mf_path.is_file():
            missing_files.append(str(mf_path))
            continue
        mf = json.loads(mf_path.read_text(encoding="utf-8"))

        for pool_kind, items_key in (("accepted", "accepted_items"), ("non_qualifying", "non_qualifying_items")):
            for it in mf.get(items_key, []):
                if pool_kind == "accepted":
                    raw_accepted_seen += 1
                else:
                    raw_nonq_seen += 1

                img_rel = str(it.get("image_rel", ""))
                # Strictly exclude derived crops/canvases/contact sheets if ever listed
                low_rel = img_rel.lower()
                if any(tok in low_rel for tok in ("crops/", "canvases/", "contact_sheet", "thumbnails/")):
                    continue

                img_abs = (raw_dir / img_rel).resolve()
                if not img_abs.is_file():
                    missing_files.append(str(img_abs))
                    continue

                actual_sha = _sha256_file(img_abs)
                decl_sha = str(it.get("sha256") or "")
                if decl_sha and decl_sha != actual_sha:
                    sha_mismatches.append(f"{cname}/{img_rel}: decl={decl_sha[:12]} actual={actual_sha[:12]}")

                rid = str(it.get("restaurant_id") or "")
                pid = str(it.get("photo_id") or "")
                ns_id = str(it.get("namespaced_id") or f"retty/{rid}/{pid}")
                try:
                    repo_rel = img_abs.relative_to(repo_root).as_posix()
                except ValueError:
                    repo_rel = img_abs.as_posix()

                alias_entry = {
                    "batch_id": batch_id,
                    "collection_name": cname,
                    "pool": pool_kind,
                    "namespaced_id": ns_id,
                    "restaurant_id": rid,
                    "photo_id": pid,
                    "image_rel": img_rel,
                    "repo_rel": repo_rel,
                    "imported_from_pilot": bool(it.get("imported_from_pilot", False)),
                }

                sq = screening_by_sha.get(actual_sha) or screening_by_rid.get((cname, rid))
                split_val = splits_by_rid.get((cname, rid)) or (sq.get("split") if sq else None)

                if actual_sha in by_sha:
                    dedup_aliases_merged += 1
                    existing = by_sha[actual_sha]
                    existing["aliases"].append(alias_entry)
                    if batch_id not in existing["batches"]:
                        existing["batches"].append(batch_id)
                    if ns_id not in existing["namespaced_ids"]:
                        existing["namespaced_ids"].append(ns_id)
                    # Prefer first300/next300 canonical primary over pilot20 when merged
                    if existing["primary_batch"] == "pilot20" and batch_id != "pilot20":
                        existing["primary_batch"] = batch_id
                        existing["primary_collection"] = cname
                        existing["primary_repo_rel"] = repo_rel
                        existing["primary_abs_path"] = str(img_abs)
                    if existing["split"] == "unassigned" and split_val:
                        existing["split"] = str(split_val)
                    if existing["vlm_status"] == "unscreened" and sq:
                        existing["vlm_status"] = str(sq.get("status") or "unscreened")
                        existing["vlm_initial_status"] = str(sq.get("initial_status") or existing["vlm_status"])
                        existing["vlm_reason"] = str(sq.get("reason") or "")
                    if pool_kind == "accepted" and existing["pool"] != "accepted":
                        existing["pool"] = "accepted"
                    continue

                if generate_thumbnails:
                    _ensure_thumbnail(img_abs, thumbs_dir / f"{actual_sha[:16]}.jpg")

                by_sha[actual_sha] = {
                    "photo_sha256": actual_sha,
                    "primary_batch": batch_id,
                    "batches": [batch_id],
                    "primary_collection": cname,
                    "pool": pool_kind,  # "accepted" | "non_qualifying"
                    "provider": str(it.get("provider") or "retty"),
                    "restaurant_id": rid,
                    "restaurant_name": str(it.get("restaurant_name") or ""),
                    "photo_id": pid,
                    "namespaced_id": ns_id,
                    "namespaced_ids": [ns_id],
                    "primary_repo_rel": repo_rel,
                    "primary_abs_path": str(img_abs),
                    "thumb_rel": f"thumbnails/{actual_sha[:16]}.jpg",
                    "width": int(it.get("width") or 0),
                    "height": int(it.get("height") or 0),
                    "exif_orientation": it.get("exif_orientation"),
                    "bytes": int(it.get("bytes") or img_abs.stat().st_size),
                    "photo_url": str(it.get("photo_url") or ""),
                    "gallery_url": str(it.get("gallery_url") or ""),
                    "public_url": str(it.get("public_url") or ""),
                    "area_code": str(it.get("area_code") or ""),
                    "collection_decision_reason": str(it.get("decision_reason") or ""),
                    "yolo_crop_counts": dict(it.get("crop_counts") or {}),
                    "split": str(split_val) if split_val else "unassigned",
                    "vlm_status": str(sq.get("status")) if sq and sq.get("status") else "unscreened",
                    "vlm_initial_status": str(sq.get("initial_status")) if sq and sq.get("initial_status") else "unscreened",
                    "vlm_reason": str(sq.get("reason") or "") if sq else "",
                    "near_dup_flagged": rid in near_dup_rids,
                    "aliases": [alias_entry],
                }

    # Deterministic ordering: accepted first, then batch, then restaurant_id, then photo_id
    batch_order = {"first300": 0, "next300": 1, "pilot20": 2}
    items = sorted(
        by_sha.values(),
        key=lambda x: (
            0 if x["pool"] == "accepted" else 1,
            batch_order.get(x["primary_batch"], 9),
            x["restaurant_id"],
            x["photo_id"],
            x["photo_sha256"],
        ),
    )

    catalog_body = {
        "schema_version": CATALOG_SCHEMA_VERSION,
        "provider": "retty",
        "scope_name": scope_name,
        "display_title": display_title or "Retty All Menus — Training Inclusion Review (Non-Destructive)",
        "generated_at_utc": _utc_now(),
        "total_unique_photos": len(items),
        "unique_restaurants_count": len({x["restaurant_id"] for x in items if x.get("restaurant_id")}),
        "items": items,
    }
    # Stable scope hash over immutable photo identities & splits (independent of generated_at_utc)
    scope_sig = _canonical_sha256([
        {"sha": x["photo_sha256"], "pool": x["pool"], "split": x["split"], "ns": x["namespaced_ids"]}
        for x in items
    ])
    catalog_body["catalog_sha256"] = scope_sig

    audit = {
        "schema_version": CATALOG_SCHEMA_VERSION,
        "generated_at_utc": catalog_body["generated_at_utc"],
        "catalog_sha256": scope_sig,
        "raw_accepted_seen": raw_accepted_seen,
        "raw_non_qualifying_seen": raw_nonq_seen,
        "dedup_aliases_merged": dedup_aliases_merged,
        "unique_total": len(items),
        "unique_accepted": sum(1 for x in items if x["pool"] == "accepted"),
        "unique_non_qualifying": sum(1 for x in items if x["pool"] == "non_qualifying"),
        "by_primary_batch": dict(Counter(x["primary_batch"] for x in items)),
        "by_split": dict(Counter(x["split"] for x in items)),
        "by_vlm_status": dict(Counter(x["vlm_status"] for x in items)),
        "by_pool_and_vlm": dict(Counter(f"{x['pool']}:{x['vlm_status']}" for x in items)),
        "items_with_multiple_aliases": sum(1 for x in items if len(x["aliases"]) > 1),
        "missing_files_count": len(missing_files),
        "missing_files": missing_files,
        "sha_mismatches_count": len(sha_mismatches),
        "sha_mismatches": sha_mismatches,
    }
    _write_json_atomic(review_root / "catalog.json", catalog_body)
    _write_json_atomic(review_root / "inventory_audit.json", audit)
    return catalog_body, audit


_TABELOG_EXCLUDED_PATH_TOKENS = (
    "crops/",
    "crops\\",
    "yolo_crops",
    "canvases/",
    "canvases\\",
    "contact_sheet",
    "thumbnails/",
    "thumbnails\\",
    "review/",
    "review\\",
    "diagnostics/",
    "diagnostics\\",
    "oriented_sources/",
    "oriented_sources\\",
)
_TABELOG_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def _is_derived_or_non_original_path(rel_posix: str) -> bool:
    low = rel_posix.lower()
    if any(tok in low for tok in _TABELOG_EXCLUDED_PATH_TOKENS):
        return True
    name = Path(low).name
    if name.startswith("contact_sheet") or name.startswith("overview_") or name.startswith("canvas_"):
        return True
    return False


def _resolve_conservative_split(observed: set[str]) -> tuple[str, bool]:
    """Conservatively resolve split across deduplicated aliases.

    - Any val/test history NEVER silently becomes train.
    - Cross-collection conflicts are flagged explicitly; heldout (test > val) wins over train.
    - Unassigned/unknown stays unassigned and cannot become training-eligible by Keep alone.
    """
    clean = {str(s).strip().lower() for s in observed if s and str(s).strip().lower() not in ("none", "null", "unassigned", "unknown")}
    if not clean:
        return "unassigned", False
    if len(clean) == 1:
        return next(iter(clean)), False
    # Conflict across aliases: held-out always dominates train
    if "test" in clean:
        return "test", True
    if "val" in clean:
        return "val", True
    return "conflict", True


def _probe_image_dims_and_exif(path: Path) -> tuple[int, int, int | None]:
    try:
        with Image.open(path) as im:
            exif_ori = None
            try:
                ex = im.getexif()
                if ex and 274 in ex:
                    exif_ori = int(ex[274])
            except Exception:
                exif_ori = None
            w, h = im.size
            return int(w), int(h), exif_ori
    except Exception:
        return 0, 0, None


def _count_jsonl_rows(path: Path) -> int:
    if not path.is_file():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def build_tabelog_all_menus_catalog(
    *,
    repo_root: Path,
    review_root: Path,
    collections: Sequence[dict[str, Any]] | None = None,
    generate_thumbnails: bool = True,
    discover_extra_raw: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Recursively discover and build deduplicated full-photo catalog + inventory audit across ALL
    locally available Tabelog source collections.

    - Includes legacy `tabelog_menus` (+ `rejected/`), `tabelog_selected_menu_manual` (dated subfolders),
      `tabelog_test_100` (held-out `test`), `tabelog_menu_quality_200_20261120`, `tabelog_menu_quality_500_20261121`,
      `tabelog_menu_quality_1000_20261121` (actual local files only, never counting target 1000),
      `tabelog_interiors` (+ `rejected/`, classified into separate `non_menu_interiors*` pools),
      and `live_smoke` pools, plus any extra `data/raw/*tabelog*` directories discovered dynamically.
    - Deduplicates identical originals by SHA-256 while preserving all aliases and provider-qualified IDs.
    - Applies conservative held-out split protection across aliases and flags split conflicts explicitly.
    - Never moves, deletes, or mutates originals; excludes crops, contact sheets, thumbnails, canvases.
    """
    repo_root = Path(repo_root).resolve()
    review_root = Path(review_root).resolve()
    review_root.mkdir(parents=True, exist_ok=True)
    thumbs_dir = review_root / "thumbnails"

    if collections is None:
        collections = [
            {
                "batch_id": "quality200",
                "collection_name": "tabelog_menu_quality_200_20261120",
                "raw_dir": repo_root / "data/raw/tabelog_menu_quality_200_20261120",
                "pool": "accepted",
                "screening_jsonl": repo_root / "data/processed/recognition/tabelog_quality200_vlm_20261121/page_screening/source_quality.jsonl",
                "splits_json": repo_root / "data/processed/recognition/tabelog_quality200_vlm_20261121/splits/restaurant_splits_20261121.json",
                "default_split": None,
                "scan_rejected_dir": True,
                "priority": 10,
            },
            {
                "batch_id": "quality500",
                "collection_name": "tabelog_menu_quality_500_20261121",
                "raw_dir": repo_root / "data/raw/tabelog_menu_quality_500_20261121",
                "pool": "accepted",
                "screening_jsonl": repo_root / "data/processed/recognition/tabelog_quality500_vlm_20261121/page_screening/source_quality.jsonl",
                "splits_json": repo_root / "data/processed/recognition/tabelog_quality500_vlm_20261121/splits/restaurant_splits_20261121.json",
                "default_split": None,
                "scan_rejected_dir": True,
                "priority": 10,
            },
            {
                "batch_id": "quality1000",
                "collection_name": "tabelog_menu_quality_1000_20261121",
                "raw_dir": repo_root / "data/raw/tabelog_menu_quality_1000_20261121",
                "pool": "accepted",
                "screening_jsonl": None,
                "splits_json": None,
                "default_split": None,
                "scan_rejected_dir": True,
                "priority": 10,
            },
            {
                "batch_id": "test100",
                "collection_name": "tabelog_test_100",
                "raw_dir": repo_root / "data/raw/tabelog_test_100",
                "pool": "accepted",
                "screening_jsonl": None,
                "splits_json": None,
                "default_split": "test",
                "scan_rejected_dir": True,
                "priority": 15,
            },
            {
                "batch_id": "legacy_menus400",
                "collection_name": "tabelog_menus",
                "raw_dir": repo_root / "data/raw/tabelog_menus",
                "pool": "accepted",
                "screening_jsonl": None,
                "splits_json": None,
                "default_split": None,
                "scan_rejected_dir": True,
                "rejected_pool": "rejected",
                "priority": 20,
            },
            {
                "batch_id": "manual_selected",
                "collection_name": "tabelog_selected_menu_manual",
                "raw_dir": repo_root / "data/raw/tabelog_selected_menu_manual",
                "pool": "manual_selected",
                "screening_jsonl": None,
                "splits_json": None,
                "default_split": None,
                "scan_unmanifested_subfolders": True,
                "priority": 25,
            },
            {
                "batch_id": "interiors",
                "collection_name": "tabelog_interiors",
                "raw_dir": repo_root / "data/raw/tabelog_interiors",
                "pool": "non_menu_interiors",
                "screening_jsonl": None,
                "splits_json": None,
                "default_split": None,
                "scan_rejected_dir": True,
                "rejected_pool": "non_menu_interiors_rejected",
                "priority": 50,
            },
            {
                "batch_id": "live_smoke_200",
                "collection_name": "tabelog_yolo_quality_200_live_smoke",
                "raw_dir": repo_root / "outputs/recognition/collection/tabelog_yolo_quality_200/live_smoke",
                "pool": "live_smoke",
                "screening_jsonl": None,
                "splits_json": None,
                "default_split": None,
                "scan_rejected_dir": False,
                "priority": 60,
            },
            {
                "batch_id": "live_smoke_500",
                "collection_name": "tabelog_yolo_quality_500_live_smoke",
                "raw_dir": repo_root / "outputs/recognition/collection/tabelog_yolo_quality_500/live_smoke",
                "pool": "live_smoke",
                "screening_jsonl": None,
                "splits_json": None,
                "default_split": None,
                "scan_rejected_dir": False,
                "priority": 60,
            },
        ]
        # Dynamically discover any additional data/raw/*tabelog* directories not listed above
        if discover_extra_raw and (repo_root / "data/raw").is_dir():
            known_dirs = {Path(c["raw_dir"]).resolve() for c in collections}
            for extra in sorted((repo_root / "data/raw").glob("*tabelog*")):
                if extra.is_dir() and extra.resolve() not in known_dirs:
                    collections.append(
                        {
                            "batch_id": extra.name,
                            "collection_name": extra.name,
                            "raw_dir": extra,
                            "pool": "non_menu_interiors" if "interior" in extra.name.lower() else "accepted",
                            "screening_jsonl": None,
                            "splits_json": None,
                            "default_split": "test" if "test" in extra.name.lower() else None,
                            "scan_rejected_dir": True,
                            "scan_unmanifested_subfolders": not (extra / "manifest.json").is_file(),
                            "priority": 40,
                        }
                    )

    # Pre-load VLM screening & split metadata
    screening_by_sha: dict[str, dict[str, Any]] = {}
    screening_by_rid: dict[tuple[str, str], dict[str, Any]] = {}
    splits_by_rid: dict[tuple[str, str], str] = {}

    for col in collections:
        cname = str(col["collection_name"])
        sq_p = Path(col["screening_jsonl"]) if col.get("screening_jsonl") else None
        if sq_p and sq_p.is_file():
            for line in sq_p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("sha256"):
                    screening_by_sha[str(row["sha256"])] = row
                if row.get("restaurant_id") is not None:
                    screening_by_rid[(cname, str(row["restaurant_id"]))] = row
        sp_p = Path(col["splits_json"]) if col.get("splits_json") else None
        if sp_p and sp_p.is_file():
            sp_obj = json.loads(sp_p.read_text(encoding="utf-8"))
            for rid, sp_name in sp_obj.get("restaurant_to_split", {}).items():
                splits_by_rid[(cname, str(rid))] = str(sp_name)

    by_sha: dict[str, dict[str, Any]] = {}
    observed_splits_by_sha: dict[str, set[str]] = {}
    priority_by_sha: dict[str, int] = {}

    raw_records_seen = 0
    dedup_aliases_merged = 0
    missing_files: list[str] = []
    sha_mismatches: list[str] = []
    unresolved_records: list[str] = []
    metadata_only_rejected_by_col: dict[str, int] = {}
    per_collection_stats: dict[str, dict[str, Any]] = {}

    def _register_photo(
        *,
        img_abs: Path,
        img_rel: str,
        batch_id: str,
        cname: str,
        pool_kind: str,
        priority: int,
        rid: str,
        pid: str,
        rname: str,
        decl_sha: str,
        width: int,
        height: int,
        exif_ori: Any,
        nbytes: int,
        photo_url: str,
        gallery_url: str,
        public_url: str,
        split_val: str | None,
        vlm_status: str,
        vlm_initial: str,
        vlm_reason: str,
    ) -> None:
        nonlocal raw_records_seen, dedup_aliases_merged
        raw_records_seen += 1
        actual_sha = _sha256_file(img_abs)
        if decl_sha and decl_sha != actual_sha:
            sha_mismatches.append(f"{cname}/{img_rel}: decl={decl_sha[:12]} actual={actual_sha[:12]}")
        if width <= 0 or height <= 0:
            pw, ph, pex = _probe_image_dims_and_exif(img_abs)
            width = width or pw
            height = height or ph
            if exif_ori is None:
                exif_ori = pex

        ns_id = f"tabelog/{rid or cname}/{pid or img_abs.stem}"
        try:
            repo_rel = img_abs.relative_to(repo_root).as_posix()
        except ValueError:
            repo_rel = img_abs.as_posix()

        alias_entry = {
            "batch_id": batch_id,
            "collection_name": cname,
            "pool": pool_kind,
            "namespaced_id": ns_id,
            "restaurant_id": rid,
            "photo_id": pid,
            "image_rel": img_rel,
            "repo_rel": repo_rel,
            "split": split_val or "unassigned",
        }

        obs = observed_splits_by_sha.setdefault(actual_sha, set())
        if split_val and str(split_val).strip().lower() not in ("none", "null", "unassigned", "unknown"):
            obs.add(str(split_val).strip().lower())

        if actual_sha in by_sha:
            dedup_aliases_merged += 1
            existing = by_sha[actual_sha]
            existing["aliases"].append(alias_entry)
            if batch_id not in existing["batches"]:
                existing["batches"].append(batch_id)
            if ns_id not in existing["namespaced_ids"]:
                existing["namespaced_ids"].append(ns_id)
            if priority < priority_by_sha[actual_sha]:
                priority_by_sha[actual_sha] = priority
                existing["primary_batch"] = batch_id
                existing["primary_collection"] = cname
                existing["primary_repo_rel"] = repo_rel
                existing["primary_abs_path"] = str(img_abs)
                if pool_kind == "accepted" or existing["pool"] not in ("accepted",):
                    existing["pool"] = pool_kind
                if rid and not existing["restaurant_id"]:
                    existing["restaurant_id"] = rid
                if rname and not existing["restaurant_name"]:
                    existing["restaurant_name"] = rname
            elif pool_kind == "accepted" and existing["pool"] != "accepted":
                existing["pool"] = "accepted"
            if existing["vlm_status"] == "unscreened" and vlm_status != "unscreened":
                existing["vlm_status"] = vlm_status
                existing["vlm_initial_status"] = vlm_initial
                existing["vlm_reason"] = vlm_reason
            return

        if generate_thumbnails:
            _ensure_thumbnail(img_abs, thumbs_dir / f"{actual_sha[:16]}.jpg")

        priority_by_sha[actual_sha] = priority
        by_sha[actual_sha] = {
            "photo_sha256": actual_sha,
            "primary_batch": batch_id,
            "batches": [batch_id],
            "primary_collection": cname,
            "pool": pool_kind,
            "provider": "tabelog",
            "restaurant_id": rid,
            "restaurant_name": rname,
            "photo_id": pid or img_abs.stem,
            "namespaced_id": ns_id,
            "namespaced_ids": [ns_id],
            "primary_repo_rel": repo_rel,
            "primary_abs_path": str(img_abs),
            "thumb_rel": f"thumbnails/{actual_sha[:16]}.jpg",
            "width": int(width),
            "height": int(height),
            "exif_orientation": exif_ori,
            "bytes": int(nbytes or img_abs.stat().st_size),
            "photo_url": photo_url,
            "gallery_url": gallery_url,
            "public_url": public_url,
            "split": "unassigned",
            "split_conflict": False,
            "observed_splits": [],
            "near_dup_flagged": False,
            "vlm_status": vlm_status,
            "vlm_initial_status": vlm_initial,
            "vlm_reason": vlm_reason,
            "aliases": [alias_entry],
        }

    for col in collections:
        batch_id = str(col["batch_id"])
        cname = str(col["collection_name"])
        raw_dir = Path(col["raw_dir"]).resolve()
        pool_default = str(col.get("pool") or "accepted")
        rejected_pool = str(col.get("rejected_pool") or "rejected")
        default_split = col.get("default_split")
        priority = int(col.get("priority", 30))

        col_stat: dict[str, Any] = {
            "batch_id": batch_id,
            "collection_name": cname,
            "raw_dir": str(raw_dir),
            "exists": raw_dir.is_dir(),
            "requested_target": None,
            "manifest_items_declared": 0,
            "actual_local_files_loaded": 0,
            "rejected_dir_files_loaded": 0,
            "metadata_only_rejected_candidates": 0,
            "missing_files_in_collection": 0,
        }

        if not raw_dir.is_dir():
            per_collection_stats[cname] = col_stat
            continue

        # Metadata-only rejected candidates JSONL (never counted as local photos, reported in audit)
        rej_jsonl_count = _count_jsonl_rows(raw_dir / "rejected_candidates.jsonl")
        if rej_jsonl_count:
            metadata_only_rejected_by_col[cname] = rej_jsonl_count
            col_stat["metadata_only_rejected_candidates"] = rej_jsonl_count

        # Optional review_rejections.json (e.g. tabelog_menus)
        review_rej_map: dict[str, Any] = {}
        rr_path = raw_dir / "review_rejections.json"
        if rr_path.is_file():
            try:
                rr_data = json.loads(rr_path.read_text(encoding="utf-8"))
                if isinstance(rr_data, dict):
                    review_rej_map = rr_data
            except Exception:
                pass

        mf_path = raw_dir / "manifest.json"
        if mf_path.is_file():
            mf = json.loads(mf_path.read_text(encoding="utf-8"))
            if isinstance(mf, dict):
                col_stat["requested_target"] = mf.get("requested_restaurants")
                manifest_items = list(mf.get("images") or mf.get("accepted_items") or [])
                col_stat["manifest_items_declared"] = len(manifest_items)
                for it in manifest_items:
                    img_rel = str(it.get("image") or it.get("image_rel") or "")
                    if not img_rel:
                        unresolved_records.append(f"{cname}:missing_image_field:{it.get('restaurant_id')}")
                        continue
                    if _is_derived_or_non_original_path(img_rel):
                        continue
                    img_abs = (raw_dir / img_rel).resolve()
                    if not img_abs.is_file():
                        missing_files.append(f"{cname}/{img_rel}")
                        col_stat["missing_files_in_collection"] += 1
                        continue
                    rid = str(it.get("restaurant_id") or "")
                    pid = str(it.get("photo_id") or img_abs.stem)
                    decl_sha = str(it.get("sha256") or "")
                    sq_local = screening_by_rid.get((cname, rid))
                    sq = sq_local or screening_by_sha.get(decl_sha)
                    split_val = (
                        splits_by_rid.get((cname, rid))
                        or (sq_local.get("split") if sq_local else None)
                        or it.get("split")
                        or default_split
                    )
                    if sq:
                        vlm_st = str(sq.get("status") or "unscreened")
                        vlm_init = str(sq.get("initial_status") or vlm_st)
                        vlm_rsn = str(sq.get("reason") or "")
                    elif it.get("menu_visual_review"):
                        vlm_st = f"visual_{it['menu_visual_review']}"
                        vlm_init = vlm_st
                        vlm_rsn = str(it.get("review_status") or "")
                    elif it.get("interior_visual_review"):
                        vlm_st = f"interior_{it['interior_visual_review']}"
                        vlm_init = vlm_st
                        vlm_rsn = str(it.get("review_status") or "")
                    else:
                        vlm_st = "unscreened"
                        vlm_init = "unscreened"
                        vlm_rsn = str(it.get("review_status") or "")

                    _register_photo(
                        img_abs=img_abs,
                        img_rel=img_rel,
                        batch_id=batch_id,
                        cname=cname,
                        pool_kind=pool_default,
                        priority=priority,
                        rid=rid,
                        pid=pid,
                        rname=str(it.get("restaurant_name") or ""),
                        decl_sha=decl_sha,
                        width=int(it.get("width") or 0),
                        height=int(it.get("height") or 0),
                        exif_ori=it.get("exif_orientation"),
                        nbytes=int(it.get("bytes") or 0),
                        photo_url=str(it.get("image_url") or it.get("photo_url") or ""),
                        gallery_url=str(it.get("gallery_url") or ""),
                        public_url=str(it.get("restaurant_url") or it.get("public_url") or ""),
                        split_val=str(split_val) if split_val else None,
                        vlm_status=vlm_st,
                        vlm_initial=vlm_init,
                        vlm_reason=vlm_rsn,
                    )
                    col_stat["actual_local_files_loaded"] += 1

        # Scan unmanifested subfolders (e.g. tabelog_selected_menu_manual/16112026/)
        if col.get("scan_unmanifested_subfolders"):
            for f in sorted(raw_dir.rglob("*")):
                if not f.is_file() or f.suffix.lower() not in _TABELOG_IMAGE_EXTS:
                    continue
                rel_posix = f.relative_to(raw_dir).as_posix()
                if _is_derived_or_non_original_path(rel_posix):
                    continue
                sub_tag = f.parent.name if f.parent != raw_dir else cname
                _register_photo(
                    img_abs=f.resolve(),
                    img_rel=rel_posix,
                    batch_id=batch_id,
                    cname=f"{cname}/{sub_tag}" if sub_tag != cname else cname,
                    pool_kind=pool_default,
                    priority=priority,
                    rid="",
                    pid=f.stem,
                    rname="",
                    decl_sha="",
                    width=0,
                    height=0,
                    exif_ori=None,
                    nbytes=0,
                    photo_url="",
                    gallery_url="",
                    public_url="",
                    split_val=str(default_split) if default_split else None,
                    vlm_status="unscreened",
                    vlm_initial="unscreened",
                    vlm_reason="manual_selected_subfolder",
                )
                col_stat["actual_local_files_loaded"] += 1

        # Scan saved rejected/ originals where available (e.g. tabelog_menus/rejected/, tabelog_interiors/rejected/)
        if col.get("scan_rejected_dir") and (raw_dir / "rejected").is_dir():
            for f in sorted((raw_dir / "rejected").rglob("*")):
                if not f.is_file() or f.suffix.lower() not in _TABELOG_IMAGE_EXTS:
                    continue
                rel_posix = f.relative_to(raw_dir).as_posix()
                stem = f.stem
                rid_guess = stem.split("_", 1)[1] if "_" in stem else ""
                rej_note = ""
                if rid_guess and rid_guess in review_rej_map:
                    rv = review_rej_map[rid_guess]
                    rej_note = str(rv.get("reason") if isinstance(rv, dict) else rv)
                _register_photo(
                    img_abs=f.resolve(),
                    img_rel=rel_posix,
                    batch_id=batch_id,
                    cname=cname,
                    pool_kind=rejected_pool,
                    priority=priority + 5,
                    rid=rid_guess,
                    pid=stem,
                    rname="",
                    decl_sha="",
                    width=0,
                    height=0,
                    exif_ori=None,
                    nbytes=0,
                    photo_url="",
                    gallery_url="",
                    public_url="",
                    split_val=str(default_split) if default_split else None,
                    vlm_status="previously_rejected",
                    vlm_initial="previously_rejected",
                    vlm_reason=rej_note or "saved_in_rejected_dir",
                )
                col_stat["rejected_dir_files_loaded"] += 1

        per_collection_stats[cname] = col_stat

    # Finalize conservative splits & record cross-collection split conflicts
    split_conflicts: list[dict[str, Any]] = []
    for sha, item in by_sha.items():
        obs = observed_splits_by_sha.get(sha, set())
        resolved_split, has_conflict = _resolve_conservative_split(obs)
        item["split"] = resolved_split
        item["split_conflict"] = has_conflict
        item["observed_splits"] = sorted(obs)
        if has_conflict:
            split_conflicts.append(
                {
                    "photo_sha256": sha,
                    "namespaced_ids": list(item["namespaced_ids"]),
                    "observed_splits": sorted(obs),
                    "resolved_conservative_split": resolved_split,
                }
            )

    pool_order = {
        "accepted": 0,
        "manual_selected": 1,
        "rejected": 2,
        "live_smoke": 3,
        "non_menu_interiors": 4,
        "non_menu_interiors_rejected": 5,
    }
    items = sorted(
        by_sha.values(),
        key=lambda x: (
            pool_order.get(x["pool"], 9),
            x["primary_batch"],
            x["split"],
            x["vlm_status"],
            x["restaurant_id"],
            x["photo_id"],
            x["photo_sha256"],
        ),
    )

    unique_restaurants = sorted({x["restaurant_id"] for x in items if x["restaurant_id"]})
    catalog_body = {
        "schema_version": CATALOG_SCHEMA_VERSION,
        "provider": "tabelog",
        "scope_providers": ["tabelog"],
        "scope_name": "tabelog_all_menus_selection",
        "display_title": "Tabelog All Local Photos — Training Inclusion Review (Non-Destructive)",
        "generated_at_utc": _utc_now(),
        "total_unique_photos": len(items),
        "unique_restaurants_count": len(unique_restaurants),
        "items": items,
    }
    scope_sig = _canonical_sha256([
        {"sha": x["photo_sha256"], "pool": x["pool"], "split": x["split"], "ns": x["namespaced_ids"]}
        for x in items
    ])
    catalog_body["catalog_sha256"] = scope_sig

    audit = {
        "schema_version": CATALOG_SCHEMA_VERSION,
        "provider": "tabelog",
        "scope_name": "tabelog_all_menus_selection",
        "generated_at_utc": catalog_body["generated_at_utc"],
        "catalog_sha256": scope_sig,
        "raw_records_seen": raw_records_seen,
        "dedup_aliases_merged": dedup_aliases_merged,
        "unique_total": len(items),
        "unique_restaurants_count": len(unique_restaurants),
        "unique_accepted": sum(1 for x in items if x["pool"] == "accepted"),
        "unique_manual_selected": sum(1 for x in items if x["pool"] == "manual_selected"),
        "unique_rejected_originals": sum(1 for x in items if x["pool"] == "rejected"),
        "unique_non_menu_interiors": sum(1 for x in items if x["pool"] in ("non_menu_interiors", "non_menu_interiors_rejected")),
        "unique_live_smoke": sum(1 for x in items if x["pool"] == "live_smoke"),
        "by_pool": dict(Counter(x["pool"] for x in items)),
        "by_primary_batch": dict(Counter(x["primary_batch"] for x in items)),
        "by_split": dict(Counter(x["split"] for x in items)),
        "by_vlm_status": dict(Counter(x["vlm_status"] for x in items)),
        "by_pool_and_vlm": dict(Counter(f"{x['pool']}:{x['vlm_status']}" for x in items)),
        "items_with_multiple_aliases": sum(1 for x in items if len(x["aliases"]) > 1),
        "split_conflicts_count": len(split_conflicts),
        "split_conflicts": split_conflicts,
        "missing_files_count": len(missing_files),
        "missing_files": missing_files,
        "sha_mismatches_count": len(sha_mismatches),
        "sha_mismatches": sha_mismatches,
        "unresolved_records_count": len(unresolved_records),
        "unresolved_records": unresolved_records,
        "metadata_only_rejected_candidates_total": sum(metadata_only_rejected_by_col.values()),
        "metadata_only_rejected_candidates_by_collection": metadata_only_rejected_by_col,
        "per_collection_stats": per_collection_stats,
    }
    _write_json_atomic(review_root / "catalog.json", catalog_body)
    _write_json_atomic(review_root / "inventory_audit.json", audit)
    return catalog_body, audit


class DecisionStore:
    """Thread-safe atomic disk store for Keep/Exclude/Unreviewed decisions + actionable selection_manifest.json."""

    def __init__(self, review_root: Path, catalog: dict[str, Any]):
        self.review_root = Path(review_root).resolve()
        self.catalog = catalog
        self.catalog_sha256 = str(catalog["catalog_sha256"])
        self.items_by_sha: dict[str, dict[str, Any]] = {x["photo_sha256"]: x for x in catalog["items"]}
        self.alias_to_sha: dict[str, str] = {}
        for x in catalog["items"]:
            sha = x["photo_sha256"]
            self.alias_to_sha[sha] = sha
            for ns in x["namespaced_ids"]:
                self.alias_to_sha[ns] = sha
            for al in x["aliases"]:
                self.alias_to_sha[f"{al['collection_name']}/{al['image_rel']}"] = sha
                self.alias_to_sha[al["repo_rel"]] = sha

        self.decisions_path = self.review_root / "decisions.json"
        self.manifest_path = self.review_root / "selection_manifest.json"
        self._lock = threading.Lock()
        self._state = self._load_or_init()
        # Ensure actionable selection_manifest.json exists and is in sync on startup
        self._write_selection_manifest_locked()

    def _load_or_init(self) -> dict[str, Any]:
        if self.decisions_path.is_file():
            try:
                data = json.loads(self.decisions_path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise ValueError(f"Corrupt decisions ledger {self.decisions_path}: {exc}") from exc
            if not isinstance(data, dict):
                raise ValueError(f"Invalid decisions ledger {self.decisions_path}: root must be a JSON object")
            if data.get("schema_version") != DECISIONS_SCHEMA_VERSION:
                raise ValueError(
                    f"Incompatible decisions ledger schema_version={data.get('schema_version')!r} "
                    f"(expected {DECISIONS_SCHEMA_VERSION!r}); refusing to overwrite {self.decisions_path}"
                )
            if data.get("catalog_sha256") != self.catalog_sha256:
                raise ValueError(
                    f"Stale decisions ledger catalog_sha256={data.get('catalog_sha256')!r} != active "
                    f"{self.catalog_sha256!r}; refusing to overwrite {self.decisions_path}"
                )
            if data.get("selection_mode") not in VALID_MODES:
                raise ValueError(
                    f"Invalid selection_mode={data.get('selection_mode')!r} in {self.decisions_path}"
                )
            decs = data.get("decisions")
            if not isinstance(decs, dict):
                raise ValueError(f"Invalid 'decisions' field in {self.decisions_path}: expected object")
            for k, v in decs.items():
                if k not in self.items_by_sha:
                    raise ValueError(
                        f"Unknown/stale photo_sha256={k!r} in {self.decisions_path}; refusing silent reset"
                    )
                if not isinstance(v, dict) or v.get("decision") not in VALID_DECISIONS:
                    raise ValueError(f"Invalid decision entry for {k!r} in {self.decisions_path}: {v!r}")
            if not isinstance(data.get("revision", 0), int) or data.get("revision", 0) < 0:
                raise ValueError(f"Invalid revision in {self.decisions_path}: {data.get('revision')!r}")
            return data
        init_state = {
            "schema_version": DECISIONS_SCHEMA_VERSION,
            "scope_name": self.catalog.get("scope_name", "retty_all_menus_selection"),
            "catalog_sha256": self.catalog_sha256,
            "selection_mode": DEFAULT_MODE,
            "revision": 0,
            "updated_at_utc": _utc_now(),
            "decisions": {},
        }
        _write_json_atomic(self.decisions_path, init_state)
        return init_state

    def _effective_status(self, item: dict[str, Any], dec: str, mode: str) -> dict[str, Any]:
        split = item["split"]
        is_heldout = split in ("val", "test")
        # Under only_marked_keep: ONLY explicitly marked 'keep' is selected.
        # Under everything_except_exclude: accepted items not marked 'exclude' are selected;
        # non_qualifying items still require explicit 'keep'.
        if mode == "only_marked_keep":
            photo_selected = (dec == "keep")
        else:
            if item["pool"] == "accepted":
                photo_selected = (dec != "exclude")
            else:
                photo_selected = (dec == "keep")

        # STRICT: Only split == "train" (and no cross-collection split conflict) can enter effective_for_next_train!
        # Held-out val/test NEVER migrate to train; unassigned/unknown/conflict needs explicit split assignment first.
        split_conflict = bool(item.get("split_conflict", False))
        effective_for_next_train = bool(photo_selected and split == "train" and not split_conflict)
        needs_split_assignment = bool(photo_selected and (split not in ("train", "val", "test") or split_conflict))
        needs_fresh_crop_labeling = bool(
            photo_selected and (item["pool"] != "accepted" or item["vlm_status"] != "MENU")
        )
        return {
            "photo_selected": photo_selected,
            "is_heldout": is_heldout,
            "effective_for_next_train": effective_for_next_train,
            "needs_split_assignment": needs_split_assignment,
            "heldout_retained": bool(photo_selected and is_heldout),
            "needs_fresh_crop_labeling": needs_fresh_crop_labeling,
        }

    def _build_selection_manifest_locked(self) -> dict[str, Any]:
        mode = self._state["selection_mode"]
        decs = self._state["decisions"]
        entries: dict[str, dict[str, Any]] = {}
        alias_index: dict[str, str] = {}
        rid_index: dict[str, list[str]] = {}
        counts = Counter()

        for sha, item in self.items_by_sha.items():
            drec = decs.get(sha, {})
            dec = str(drec.get("decision", "unreviewed"))
            note = str(drec.get("note", ""))
            eff = self._effective_status(item, dec, mode)
            counts[f"decision_{dec}"] += 1
            if eff["effective_for_next_train"]:
                counts["effective_next_train_photos"] += 1
            if eff["heldout_retained"]:
                counts["heldout_retained_photos"] += 1
            if eff["needs_fresh_crop_labeling"]:
                counts["needs_fresh_crop_labeling"] += 1

            entries[sha] = {
                "photo_sha256": sha,
                "provider": item["provider"],
                "restaurant_id": item["restaurant_id"],
                "photo_id": item["photo_id"],
                "namespaced_ids": list(item["namespaced_ids"]),
                "primary_batch": item["primary_batch"],
                "batches": list(item["batches"]),
                "pool": item["pool"],
                "split": item["split"],
                "vlm_status": item["vlm_status"],
                "decision": dec,
                "note": note,
                "updated_at_utc": drec.get("updated_at_utc"),
                **eff,
                "aliases": [
                    {
                        "collection_name": a["collection_name"],
                        "namespaced_id": a["namespaced_id"],
                        "image_rel": a["image_rel"],
                        "repo_rel": a["repo_rel"],
                    }
                    for a in item["aliases"]
                ],
            }
            alias_index[sha] = sha
            for ns in item["namespaced_ids"]:
                alias_index[ns] = sha
            for a in item["aliases"]:
                alias_index[f"{a['collection_name']}/{a['image_rel']}"] = sha
                alias_index[a["repo_rel"]] = sha
            if item["restaurant_id"]:
                key = f"{item['provider']}:{item['restaurant_id']}"
                rid_index.setdefault(key, []).append(sha)

        scope_collections = sorted({
            a["collection_name"]
            for item in self.items_by_sha.values()
            for a in item.get("aliases", [])
            if a.get("collection_name")
        })
        scope_batches = sorted({
            b
            for item in self.items_by_sha.values()
            for b in item.get("batches", [])
        })
        scope_providers = list(
            self.catalog.get("scope_providers")
            or sorted({str(it.get("provider") or "retty") for it in self.items_by_sha.values()})
            or ["retty"]
        )
        unique_restaurants = len({it["restaurant_id"] for it in self.items_by_sha.values() if it.get("restaurant_id")})
        manifest = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "scope_name": self.catalog.get("scope_name", "retty_all_menus_selection"),
            "scope_providers": scope_providers,
            "scope_collections": scope_collections,
            "scope_batches": scope_batches,
            "catalog_sha256": self.catalog_sha256,
            "decisions_revision": int(self._state["revision"]),
            "selection_mode": mode,
            "updated_at_utc": self._state["updated_at_utc"],
            "summary": {
                "total_unique_photos": len(self.items_by_sha),
                "unique_restaurants_count": unique_restaurants,
                "keep": int(counts["decision_keep"]),
                "exclude": int(counts["decision_exclude"]),
                "unreviewed": int(counts["decision_unreviewed"]),
                "effective_next_train_photos": int(counts["effective_next_train_photos"]),
                "heldout_retained_photos": int(counts["heldout_retained_photos"]),
                "needs_fresh_crop_labeling": int(counts["needs_fresh_crop_labeling"]),
            },
            "photos": entries,
            "alias_index": alias_index,
            "provider_restaurant_index": rid_index,
        }
        manifest["manifest_sha256"] = _canonical_sha256(
            {k: v for k, v in manifest.items() if k not in ("updated_at_utc", "manifest_sha256")}
        )
        return manifest

    def _write_selection_manifest_locked(self) -> dict[str, Any]:
        mf = self._build_selection_manifest_locked()
        _write_json_atomic(self.manifest_path, mf)
        return mf

    def get_state_payload(self) -> dict[str, Any]:
        with self._lock:
            mf = self._build_selection_manifest_locked()
            provider = str(self.catalog.get("provider") or (mf["scope_providers"][0] if mf.get("scope_providers") else "retty"))
            default_title = (
                "Tabelog All Local Photos — Training Inclusion Review (Non-Destructive)"
                if provider == "tabelog"
                else "Retty All Menus — Training Inclusion Review (Non-Destructive)"
            )
            return {
                "schema_version": DECISIONS_SCHEMA_VERSION,
                "provider": provider,
                "scope_name": self.catalog.get("scope_name", f"{provider}_all_menus_selection"),
                "display_title": self.catalog.get("display_title", default_title),
                "catalog_sha256": self.catalog_sha256,
                "revision": int(self._state["revision"]),
                "selection_mode": self._state["selection_mode"],
                "updated_at_utc": self._state["updated_at_utc"],
                "summary": mf["summary"],
                "decisions": dict(self._state["decisions"]),
                "items": self.catalog["items"],
            }

    def set_decision(self, photo_sha256: str, decision: str, note: str | None = None) -> dict[str, Any]:
        if decision not in VALID_DECISIONS:
            raise ValueError(f"Invalid decision={decision!r}; expected one of {sorted(VALID_DECISIONS)}")
        with self._lock:
            resolved = self.alias_to_sha.get(photo_sha256)
            if not resolved or resolved not in self.items_by_sha:
                raise KeyError(f"Unknown photo identifier: {photo_sha256!r}")
            now = _utc_now()
            prev = dict(self._state["decisions"].get(resolved, {}))
            new_note = str(note) if note is not None else str(prev.get("note", ""))
            if decision == "unreviewed" and not new_note.strip():
                self._state["decisions"].pop(resolved, None)
            else:
                self._state["decisions"][resolved] = {
                    "decision": decision,
                    "note": new_note,
                    "updated_at_utc": now,
                }
            self._state["revision"] = int(self._state["revision"]) + 1
            self._state["updated_at_utc"] = now
            _write_json_atomic(self.decisions_path, self._state)
            mf = self._write_selection_manifest_locked()
            return {
                "ok": True,
                "photo_sha256": resolved,
                "decision": decision,
                "note": new_note,
                "revision": self._state["revision"],
                "updated_at_utc": now,
                "summary": mf["summary"],
            }

    def set_mode(self, mode: str) -> dict[str, Any]:
        if mode not in VALID_MODES:
            raise ValueError(f"Invalid selection_mode={mode!r}; expected one of {sorted(VALID_MODES)}")
        with self._lock:
            now = _utc_now()
            self._state["selection_mode"] = mode
            self._state["revision"] = int(self._state["revision"]) + 1
            self._state["updated_at_utc"] = now
            _write_json_atomic(self.decisions_path, self._state)
            mf = self._write_selection_manifest_locked()
            return {
                "ok": True,
                "selection_mode": mode,
                "revision": self._state["revision"],
                "updated_at_utc": now,
                "summary": mf["summary"],
            }

    def bulk_set(self, photo_shas: Sequence[str], decision: str) -> dict[str, Any]:
        if decision not in VALID_DECISIONS:
            raise ValueError(f"Invalid decision={decision!r}")
        with self._lock:
            resolved_list: list[str] = []
            for s in photo_shas:
                r = self.alias_to_sha.get(str(s))
                if not r or r not in self.items_by_sha:
                    raise KeyError(f"Unknown photo identifier in bulk request: {s!r}")
                resolved_list.append(r)
            now = _utc_now()
            for sha in resolved_list:
                prev_note = str(self._state["decisions"].get(sha, {}).get("note", ""))
                if decision == "unreviewed" and not prev_note.strip():
                    self._state["decisions"].pop(sha, None)
                else:
                    self._state["decisions"][sha] = {
                        "decision": decision,
                        "note": prev_note,
                        "updated_at_utc": now,
                    }
            self._state["revision"] = int(self._state["revision"]) + 1
            self._state["updated_at_utc"] = now
            _write_json_atomic(self.decisions_path, self._state)
            mf = self._write_selection_manifest_locked()
            return {
                "ok": True,
                "updated_count": len(resolved_list),
                "decision": decision,
                "revision": self._state["revision"],
                "summary": mf["summary"],
            }

    def export_json(self, scope: str = "all") -> dict[str, Any]:
        with self._lock:
            mf = self._build_selection_manifest_locked()
            photos = mf["photos"]
            if scope == "reviewed":
                photos = {k: v for k, v in photos.items() if v["decision"] in ("keep", "exclude")}
            return {
                "schema_version": DECISIONS_SCHEMA_VERSION,
                "export_scope": scope,
                "catalog_sha256": self.catalog_sha256,
                "selection_mode": self._state["selection_mode"],
                "revision": self._state["revision"],
                "exported_at_utc": _utc_now(),
                "summary": mf["summary"],
                "decisions": {
                    sha: {
                        "photo_sha256": sha,
                        "namespaced_id": self.items_by_sha[sha]["namespaced_id"],
                        "restaurant_id": self.items_by_sha[sha]["restaurant_id"],
                        "photo_id": self.items_by_sha[sha]["photo_id"],
                        "primary_batch": self.items_by_sha[sha]["primary_batch"],
                        "pool": self.items_by_sha[sha]["pool"],
                        "split": self.items_by_sha[sha]["split"],
                        "vlm_status": self.items_by_sha[sha]["vlm_status"],
                        "decision": v["decision"],
                        "note": v["note"],
                        "effective_for_next_train": v["effective_for_next_train"],
                        "updated_at_utc": v["updated_at_utc"],
                    }
                    for sha, v in photos.items()
                },
            }

    def export_csv(self, scope: str = "all") -> str:
        exp = self.export_json(scope=scope)
        buf = io.StringIO()
        fields = [
            "photo_sha256", "namespaced_id", "restaurant_id", "photo_id",
            "primary_batch", "pool", "split", "vlm_status",
            "decision", "note", "effective_for_next_train", "updated_at_utc",
        ]
        writer = csv.DictWriter(buf, fieldnames=fields)
        writer.writeheader()
        for row in exp["decisions"].values():
            writer.writerow({k: row.get(k, "") for k in fields})
        return buf.getvalue()

    def import_decisions(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Strictly validate & import decisions JSON. Fails closed with ZERO partial mutations on any error."""
        if not isinstance(payload, dict):
            raise ValueError("Import payload must be a JSON object")
        if payload.get("schema_version") != DECISIONS_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported import schema_version={payload.get('schema_version')!r}; "
                f"expected {DECISIONS_SCHEMA_VERSION!r}"
            )
        if payload.get("catalog_sha256") and payload["catalog_sha256"] != self.catalog_sha256:
            raise ValueError(
                f"Stale import catalog_sha256={payload['catalog_sha256']} != active {self.catalog_sha256}"
            )
        raw_decs = payload.get("decisions")
        if not isinstance(raw_decs, dict):
            raise ValueError("Import payload missing 'decisions' object")
        mode_in = payload.get("selection_mode")
        if mode_in is not None and mode_in not in VALID_MODES:
            raise ValueError(f"Invalid selection_mode in import: {mode_in!r}")

        with self._lock:
            validated: dict[str, dict[str, Any]] = {}
            for key, rec in raw_decs.items():
                if not isinstance(rec, dict):
                    raise ValueError(f"Invalid decision entry for {key!r}")
                sha = self.alias_to_sha.get(str(key))
                if not sha or sha not in self.items_by_sha:
                    raise ValueError(f"Unknown or stale photo identifier in import: {key!r}")
                # Cross-check embedded photo_sha256 and namespaced_id if present
                emb_sha = rec.get("photo_sha256")
                if emb_sha and str(emb_sha) != sha:
                    raise ValueError(f"Mismatched photo_sha256 for {key!r}: {emb_sha!r} != {sha!r}")
                emb_ns = rec.get("namespaced_id")
                if emb_ns and str(emb_ns) not in self.items_by_sha[sha]["namespaced_ids"]:
                    raise ValueError(
                        f"Mismatched namespaced_id for {key!r}: {emb_ns!r} not in {self.items_by_sha[sha]['namespaced_ids']}"
                    )
                dec = str(rec.get("decision", "unreviewed"))
                if dec not in VALID_DECISIONS:
                    raise ValueError(f"Invalid decision {dec!r} for {key!r}")
                validated[sha] = {
                    "decision": dec,
                    "note": str(rec.get("note", "")),
                    "updated_at_utc": str(rec.get("updated_at_utc") or _utc_now()),
                }

            # Apply atomically only after 100% validation passed
            now = _utc_now()
            for sha, v in validated.items():
                if v["decision"] == "unreviewed" and not v["note"].strip():
                    self._state["decisions"].pop(sha, None)
                else:
                    self._state["decisions"][sha] = v
            if mode_in is not None:
                self._state["selection_mode"] = mode_in
            self._state["revision"] = int(self._state["revision"]) + 1
            self._state["updated_at_utc"] = now
            _write_json_atomic(self.decisions_path, self._state)
            mf = self._write_selection_manifest_locked()
            return {
                "ok": True,
                "imported_count": len(validated),
                "selection_mode": self._state["selection_mode"],
                "revision": self._state["revision"],
                "summary": mf["summary"],
            }


# ---------------------------------------------------------------------------
# Reusable Source -> Crop Selection Filter for Future Training Preparation
# ---------------------------------------------------------------------------


def filter_records_by_selection_manifest(
    records: Sequence[dict[str, Any]],
    selection_manifest_path: Path,
    *,
    target_split: str = "train",
    raise_on_unresolved: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter source/crop/view manifest records using saved `selection_manifest.json` BEFORE
    character inventory, augmentation, or epoch quota assembly.

    - Out-of-scope providers (e.g. tabelog, synthetic, old_yolo) pass through untouched.
    - Never merges unrelated restaurant IDs across providers.
    - Removes ALL derived crops/augmented views of excluded (or unreviewed under `only_marked_keep`) photos.
    - Refuses any held-out `val`/`test` photo from entering `target_split == "train"` even if marked `keep`.
    - Reports any in-scope Retty crop missing exact source association (and raises if `raise_on_unresolved=True`).
    """
    mf = json.loads(Path(selection_manifest_path).read_text(encoding="utf-8"))
    if mf.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError(f"Unsupported selection_manifest schema_version={mf.get('schema_version')!r}")

    scope_providers = {str(p).lower() for p in mf.get("scope_providers", ["retty"]) if p}
    scope_collections = {str(c).lower() for c in mf.get("scope_collections", [])}
    scope_batches = {str(b).lower() for b in mf.get("scope_batches", [])}
    # Canonical short source tags corresponding to the reviewed collections (provider-scoped)
    provider_alias_tags: set[str] = set()
    if "retty" in scope_providers:
        provider_alias_tags |= {
            "retty300", "retty_300", "retty_next300", "retty_pilot20", "retty_pilot_20",
            "retty300_vlm_verified_real_neg",
        }
    if "tabelog" in scope_providers:
        provider_alias_tags |= {
            "tabelog200", "tabelog_200", "tabelog_quality200", "tabelog_quality_200",
            "tabelog500", "tabelog_500", "tabelog_quality500", "tabelog_quality_500",
            "tabelog1000", "tabelog_1000", "tabelog_quality1000",
            "tabelog_menus", "tabelog_test_100", "tabelog_selected_menu_manual", "tabelog_interiors",
        }
    known_scoped_source_tags = scope_collections | scope_batches | provider_alias_tags
    photos: dict[str, dict[str, Any]] = mf["photos"]
    alias_index: dict[str, str] = mf["alias_index"]
    rid_index: dict[str, list[str]] = mf.get("provider_restaurant_index", {})

    kept: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    heldout_blocked: list[str] = []
    out_of_scope_kept = 0
    unresolved_in_scope: list[str] = []
    matched_kept_shas: set[str] = set()
    matched_excl_shas: set[str] = set()

    for rec in records:
        prov = str(rec.get("provider") or "").lower()
        src_field = str(rec.get("source") or "").lower()
        col_field = str(rec.get("collection_name") or rec.get("batch_id") or "").lower()
        rid_str = str(rec.get("record_id") or rec.get("crop_id") or "")
        rec_split = str(rec.get("split") or "").lower()

        # STRICT cross-provider isolation: an explicit foreign provider (e.g. 'retty' against a
        # 'tabelog' selection manifest or vice versa) NEVER matches this manifest's indexes.
        if prov and prov not in scope_providers:
            if target_split == "train" and rec_split in ("val", "test"):
                heldout_blocked.append(rid_str)
                excluded.append(rec)
                continue
            kept.append(rec)
            out_of_scope_kept += 1
            continue

        effective_prov = prov if prov in scope_providers else (next(iter(scope_providers)) if len(scope_providers) == 1 else "")

        # Check explicit photo-level identifiers first
        explicit_shas = [str(v) for v in (rec.get("source_sha256"), rec.get("photo_sha256")) if v]
        explicit_ns = str(rec.get("namespaced_id") or "")
        explicit_pid = str(rec.get("photo_id") or "")
        explicit_rid = str(rec.get("restaurant_id") or rec.get("parent_id") or "")
        explicit_paths = [str(v) for v in (rec.get("source_image"), rec.get("source_repo_rel")) if v]

        # Resolve exact photo_sha256 by explicit photo identifiers (NEVER cross-provider)
        sha: str | None = None
        for cand_key in (*explicit_shas, explicit_ns, *explicit_paths):
            if cand_key and cand_key in alias_index:
                sha = alias_index[cand_key]
                break
        if sha is None and explicit_rid and explicit_pid and effective_prov:
            ns_cand = f"{effective_prov}/{explicit_rid}/{explicit_pid}"
            if ns_cand in alias_index:
                sha = alias_index[ns_cand]

        # Determine whether this record belongs to the reviewed catalog scope
        claims_known_scope = (
            (src_field in known_scoped_source_tags)
            or (col_field in known_scoped_source_tags)
            or any(c in src_field for c in scope_collections if c)
        )
        has_explicit_photo_id = bool(explicit_shas or explicit_ns or explicit_pid)

        # If explicit photo_sha/namespaced_id/photo_id was provided and matched: check for conflicts!
        if sha is not None:
            if explicit_shas and any(s != sha for s in explicit_shas):
                unresolved_in_scope.append(f"{rid_str}:conflicting_sha")
                continue
            if explicit_pid and str(photos[sha]["photo_id"]) != explicit_pid:
                unresolved_in_scope.append(f"{rid_str}:conflicting_photo_id")
                continue

        # Fallback to unique restaurant_id ONLY when:
        # 1) provider is in-scope AND claims a known scoped collection/batch, AND
        # 2) NO explicit photo-level ID (source_sha256/photo_sha256/namespaced_id/photo_id) was provided!
        # (If an explicit photo_id/sha was given and didn't match, NEVER fall back to another photo of that restaurant!)
        if sha is None and not has_explicit_photo_id and claims_known_scope and effective_prov:
            if explicit_rid and f"{effective_prov}:{explicit_rid}" in rid_index:
                shas = rid_index[f"{effective_prov}:{explicit_rid}"]
                if len(shas) == 1:
                    sha = shas[0]

        if sha is None:
            # Known scoped collection/batch missing exact association -> unresolved error!
            if claims_known_scope:
                unresolved_in_scope.append(rid_str or "<unknown>")
                continue
            # Out-of-catalog record (including future Retty batches or other providers like Tabelog) -> preserve untouched!
            if target_split == "train" and rec_split in ("val", "test"):
                heldout_blocked.append(rid_str)
                excluded.append(rec)
                continue
            kept.append(rec)
            out_of_scope_kept += 1
            continue

        pinfo = photos[sha]
        if target_split == "train":
            if pinfo["is_heldout"] or rec_split in ("val", "test"):
                heldout_blocked.append(rid_str)
                excluded.append(rec)
                matched_excl_shas.add(sha)
            elif pinfo["effective_for_next_train"]:
                kept.append(rec)
                matched_kept_shas.add(sha)
            else:
                excluded.append(rec)
                matched_excl_shas.add(sha)
        else:
            if pinfo["photo_selected"] and pinfo["split"] == target_split:
                kept.append(rec)
                matched_kept_shas.add(sha)
            else:
                excluded.append(rec)
                matched_excl_shas.add(sha)

    audit = {
        "selection_manifest_sha256": mf.get("manifest_sha256"),
        "selection_mode": mf.get("selection_mode"),
        "decisions_revision": mf.get("decisions_revision"),
        "target_split": target_split,
        "input_records": len(records),
        "kept_records": len(kept),
        "excluded_records": len(excluded),
        "out_of_scope_preserved": out_of_scope_kept,
        "heldout_blocked_from_train": len(heldout_blocked),
        "unresolved_in_scope_count": len(unresolved_in_scope),
        "unresolved_in_scope_sample": unresolved_in_scope[:20],
        "unique_kept_scoped_photos": len(matched_kept_shas),
        "unique_excluded_scoped_photos": len(matched_excl_shas),
    }
    if raise_on_unresolved and unresolved_in_scope:
        raise ValueError(
            f"Selection filter found {len(unresolved_in_scope)} in-scope Retty record(s) with missing "
            f"exact source photo association (e.g. {unresolved_in_scope[:5]}). Refusing silent pass-through."
        )
    return kept, audit


# ---------------------------------------------------------------------------
# XSS-Safe Single-Page Web UI (Zero dynamic innerHTML with untrusted data)
# ---------------------------------------------------------------------------

REVIEW_HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title id="pageTitle">Menu Selection Review — Keep / Exclude</title>
<style>
  :root { --bg:#f8fafc; --card:#ffffff; --border:#cbd5e1; --ink:#0f172a; --muted:#475569; --keep:#15803d; --keep-bg:#dcfce7; --excl:#b91c1c; --excl-bg:#fee2e2; --warn:#b45309; --warn-bg:#fef3c7; --accent:#1d4ed8; }
  * { box-sizing: border-box; }
  body { margin:0; font-family: system-ui, -apple-system, Segoe UI, sans-serif; background:var(--bg); color:var(--ink); }
  header { background:#0f172a; color:#f8fafc; padding:12px 18px; display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:10px; }
  header h1 { margin:0; font-size:17px; }
  .pill { display:inline-block; padding:3px 9px; border-radius:999px; font-size:12px; font-weight:600; }
  .pill.saved { background:#166534; color:#dcfce7; }
  .pill.saving { background:#1d4ed8; color:#dbeafe; }
  .pill.error { background:#991b1b; color:#fee2e2; }
  .bar { background:var(--card); border-bottom:1px solid var(--border); padding:10px 18px; display:flex; flex-wrap:wrap; gap:10px; align-items:center; font-size:13px; }
  .bar select, .bar input, .bar button { font-size:13px; padding:5px 8px; border:1px solid var(--border); border-radius:6px; background:#fff; color:var(--ink); }
  .bar button { cursor:pointer; font-weight:600; }
  .bar button.primary { background:var(--accent); color:#fff; border-color:var(--accent); }
  .notice { background:var(--warn-bg); border-bottom:1px solid #f59e0b; padding:8px 18px; font-size:12.5px; color:#78350f; }
  .layout { display:grid; grid-template-columns: 1fr 480px; gap:14px; padding:14px 18px; align-items:start; }
  @media (max-width: 1120px) { .layout { grid-template-columns: 1fr; } }
  .grid { display:grid; grid-template-columns: repeat(auto-fill, minmax(185px, 1fr)); gap:10px; }
  .card { background:var(--card); border:2px solid var(--border); border-radius:8px; padding:7px; cursor:pointer; display:flex; flex-direction:column; gap:4px; font-size:12px; }
  .card.active { border-color:var(--accent); box-shadow:0 0 0 2px rgba(29,78,216,.2); }
  .card.dec-keep { background:var(--keep-bg); border-color:var(--keep); }
  .card.dec-exclude { background:var(--excl-bg); border-color:var(--excl); }
  .thumb-wrap { height:155px; background:#f1f5f9; border-radius:4px; display:flex; align-items:center; justify-content:center; overflow:hidden; }
  .thumb-wrap img { max-width:100%; max-height:100%; object-fit:contain; }
  .badges { display:flex; flex-wrap:wrap; gap:4px; }
  .b { font-size:10.5px; padding:1px 5px; border-radius:4px; font-weight:600; background:#e2e8f0; color:#334155; }
  .b.keep { background:#166534; color:#fff; }
  .b.exclude { background:#991b1b; color:#fff; }
  .b.heldout { background:#7c3aed; color:#fff; }
  .b.nonmenu { background:#d97706; color:#fff; }
  .b.nonq { background:#475569; color:#fff; }
  .viewer { position:sticky; top:12px; background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px; display:flex; flex-direction:column; gap:10px; }
  .img-stage { background:#0f172a; border-radius:6px; min-height:360px; max-height:58vh; overflow:auto; display:flex; align-items:center; justify-content:center; }
  .img-stage img.fit { max-width:100%; max-height:56vh; object-fit:contain; }
  .img-stage img.zoom { max-width:none; max-height:none; }
  .actions { display:flex; gap:8px; flex-wrap:wrap; }
  .actions button { flex:1; padding:8px 10px; border-radius:6px; border:1px solid var(--border); font-weight:700; cursor:pointer; font-size:13px; }
  .btn-keep { background:#dcfce7; color:#166534; border-color:#16a34a !important; }
  .btn-keep.on { background:#15803d; color:#fff; }
  .btn-excl { background:#fee2e2; color:#991b1b; border-color:#dc2626 !important; }
  .btn-excl.on { background:#b91c1c; color:#fff; }
  .btn-unrev { background:#f1f5f9; color:#334155; }
  .btn-unrev.on { background:#334155; color:#fff; }
  .meta-box { font-size:12px; color:var(--muted); background:#f8fafc; border:1px solid #e2e8f0; border-radius:6px; padding:8px; line-height:1.5; word-break:break-all; }
  textarea { width:100%; min-height:54px; padding:6px; border:1px solid var(--border); border-radius:6px; font-family:inherit; font-size:12.5px; }
  .pager { display:flex; gap:8px; align-items:center; justify-content:center; margin-top:12px; font-size:13px; }
  .pager button { padding:5px 10px; border:1px solid var(--border); border-radius:6px; background:#fff; cursor:pointer; }
</style>
</head>
<body>
<header>
  <h1 id="headerTitle">Menu Selection Review (Non-Destructive)</h1>
  <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap">
    <span id="countsText" style="font-size:13px">Loading...</span>
    <span id="savePill" class="pill saved">Saved</span>
  </div>
</header>

<div class="notice" id="modeBanner">
  <b>Policy:</b> Keep approves the <i>source photo</i> for future preparation (not crop OCR/vocab correctness).
  Held-out <b>VAL / TEST</b> menus stay in their locked split and <b>never migrate to TRAIN</b>.
  Unreviewed is NOT human approval. Shortcuts: <b>K</b>=Keep, <b>X</b>=Exclude, <b>U</b>=Unreviewed, <b>&larr;/&rarr;</b>=Prev/Next.
</div>

<div class="bar">
  <label>Search <input id="qSearch" placeholder="restaurant / photo / sha / note" style="width:200px"/></label>
  <label>Pool
    <select id="fPool">
      <option value="all">All Pools</option>
      <option value="accepted" selected>Accepted (600)</option>
      <option value="non_qualifying">Non-Qualifying</option>
    </select>
  </label>
  <label>Batch
    <select id="fBatch">
      <option value="all">All Batches</option>
      <option value="first300">first300</option>
      <option value="next300">next300</option>
      <option value="pilot20">pilot20 (alias)</option>
    </select>
  </label>
  <label>Split
    <select id="fSplit">
      <option value="all">All Splits</option>
      <option value="train">train</option>
      <option value="val">val (HELDOUT)</option>
      <option value="test">test (HELDOUT)</option>
      <option value="unassigned">unassigned</option>
    </select>
  </label>
  <label>VLM
    <select id="fVlm">
      <option value="all">All VLM</option>
      <option value="MENU">MENU</option>
      <option value="NON_MENU">NON_MENU</option>
      <option value="SEVERE_DISTORTION">SEVERE_DISTORTION</option>
      <option value="unscreened">unscreened</option>
    </select>
  </label>
  <label>Decision
    <select id="fDec">
      <option value="all">All</option>
      <option value="unreviewed">Unreviewed</option>
      <option value="keep">Keep</option>
      <option value="exclude">Exclude</option>
    </select>
  </label>
  <button id="btnNextUnrev">Next Unreviewed</button>
</div>

<div class="bar">
  <label><b>Next-Training Mode:</b>
    <select id="selMode">
      <option value="only_marked_keep">Only marked Keep (default)</option>
      <option value="everything_except_exclude">Everything except Exclude</option>
    </select>
  </label>
  <span id="trainCountInfo" style="font-weight:600;color:#1e3a8a"></span>
  <span style="flex:1"></span>
  <button id="btnExpAllJson">Export All JSON</button>
  <button id="btnExpRevJson">Export Reviewed JSON</button>
  <button id="btnExpCsv">Export CSV</button>
  <button id="btnImport">Import JSON</button>
  <input id="fileImport" type="file" accept=".json" style="display:none"/>
</div>

<div class="layout">
  <div>
    <div id="grid" class="grid"></div>
    <div class="pager">
      <button id="btnPrevPage">&larr; Prev Page</button>
      <span id="pageInfo">Page 1 / 1</span>
      <button id="btnNextPage">Next Page &rarr;</button>
    </div>
  </div>
  <div class="viewer" id="viewer">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:6px">
      <strong id="vTitle">Select a photo</strong>
      <div style="display:flex;gap:6px">
        <button id="btnPrevItem">&larr; Prev</button>
        <button id="btnNextItem">Next &rarr;</button>
        <button id="btnZoom">Zoom 100%</button>
        <a id="linkFull" href="#" target="_blank" rel="noopener" style="font-size:12px;align-self:center">Full Original</a>
      </div>
    </div>
    <div class="img-stage"><img id="vImg" class="fit" alt="Selected menu photo"/></div>
    <div class="actions">
      <button id="btnKeep" class="btn-keep">Keep (K)</button>
      <button id="btnExclude" class="btn-excl">Exclude (X)</button>
      <button id="btnUnrev" class="btn-unrev">Unreviewed (U)</button>
    </div>
    <div style="display:flex;gap:8px;align-items:flex-start">
      <textarea id="vNote" placeholder="Optional reason / note (e.g., blurry, non-menu food photo, good handwritten menu)..."></textarea>
      <button id="btnSave" class="primary" style="padding:10px 14px;background:#1d4ed8;color:#fff;border:none;border-radius:6px;cursor:pointer;font-weight:700">Save</button>
    </div>
    <div id="vWarn" style="display:none;background:#fef3c7;border:1px solid #f59e0b;border-radius:6px;padding:6px 8px;font-size:12px;color:#78350f"></div>
    <div id="vMeta" class="meta-box"></div>
  </div>
</div>

<script>
(function() {
  const PAGE_SIZE = 30;
  let state = { items: [], decisions: {}, summary: {}, selection_mode: "only_marked_keep", revision: 0 };
  let filtered = [];
  let page = 1;
  let selectedSha = null;
  let zoomed = false;

  const $ = (id) => document.getElementById(id);

  function setPill(kind, text) {
    const el = $("savePill");
    el.className = "pill " + kind;
    el.textContent = text;
  }

  function getDec(sha) {
    const d = state.decisions[sha];
    return d ? (d.decision || "unreviewed") : "unreviewed";
  }

  function getNote(sha) {
    const d = state.decisions[sha];
    return d ? (d.note || "") : "";
  }

  function persistHash() {
    const p = new URLSearchParams();
    p.set("pool", $("fPool").value);
    p.set("batch", $("fBatch").value);
    p.set("split", $("fSplit").value);
    p.set("vlm", $("fVlm").value);
    p.set("dec", $("fDec").value);
    if ($("qSearch").value.trim()) p.set("q", $("qSearch").value.trim());
    p.set("page", String(page));
    if (selectedSha) p.set("sha", selectedSha);
    history.replaceState(null, "", "#" + p.toString());
  }

  function restoreHash() {
    const h = (location.hash || "").replace(/^#/, "");
    if (!h) return;
    const p = new URLSearchParams(h);
    if (p.has("pool")) $("fPool").value = p.get("pool");
    if (p.has("batch")) $("fBatch").value = p.get("batch");
    if (p.has("split")) $("fSplit").value = p.get("split");
    if (p.has("vlm")) $("fVlm").value = p.get("vlm");
    if (p.has("dec")) $("fDec").value = p.get("dec");
    if (p.has("q")) $("qSearch").value = p.get("q");
    if (p.has("page")) page = Math.max(1, parseInt(p.get("page"), 10) || 1);
    if (p.has("sha")) selectedSha = p.get("sha");
  }

  function populateDynamicFilters() {
    const items = state.items || [];
    const countBy = (fn) => {
      const m = new Map();
      for (const it of items) {
        for (const k of fn(it)) {
          m.set(k, (m.get(k) || 0) + 1);
        }
      }
      return m;
    };
    const fillSelect = (el, allLabel, countsMap, preferredDefault) => {
      const prev = el.value;
      el.replaceChildren();
      const optAll = document.createElement("option");
      optAll.value = "all";
      optAll.textContent = `${allLabel} (${items.length})`;
      el.appendChild(optAll);
      for (const [k, cnt] of countsMap.entries()) {
        const opt = document.createElement("option");
        opt.value = k;
        opt.textContent = `${k} (${cnt})`;
        el.appendChild(opt);
      }
      if (prev && (prev === "all" || countsMap.has(prev))) {
        el.value = prev;
      } else if (preferredDefault && countsMap.has(preferredDefault)) {
        el.value = preferredDefault;
      } else {
        el.value = "all";
      }
    };
    fillSelect($("fPool"), "All Pools", countBy((it) => [it.pool || "accepted"]), "accepted");
    fillSelect($("fBatch"), "All Batches", countBy((it) => it.batches || [it.primary_batch]), null);
    fillSelect($("fSplit"), "All Splits", countBy((it) => [it.split || "unassigned"]), null);
    fillSelect($("fVlm"), "All VLM/Status", countBy((it) => [it.vlm_status || "unscreened"]), null);
  }

  function renderHeader() {
    const s = state.summary || {};
    if (state.display_title) {
      $("headerTitle").textContent = state.display_title;
      document.title = state.display_title;
    }
    const tot = s.total_unique_photos || 0;
    const rev = (s.keep || 0) + (s.exclude || 0);
    const pct = tot > 0 ? ((100 * rev) / tot).toFixed(1) : "0.0";
    const rests = s.unique_restaurants_count != null ? ` | Restaurants: ${s.unique_restaurants_count}` : "";
    $("countsText").textContent =
      `Photos: ${tot}${rests} | Reviewed: ${rev}/${tot} (${pct}%) | Keep: ${s.keep || 0} | Exclude: ${s.exclude || 0} | Unreviewed: ${s.unreviewed || 0} (rev ${state.revision})`;
    $("selMode").value = state.selection_mode || "only_marked_keep";
    const modeLabel = state.selection_mode === "only_marked_keep" ? "Only marked Keep" : "Everything except Exclude";
    $("trainCountInfo").textContent =
      `Effective Next-TRAIN photos (${modeLabel}): ${s.effective_next_train_photos || 0} | Heldout kept (not TRAIN): ${s.heldout_retained_photos || 0}`;
  }

  function applyFilters(resetPage) {
    const pool = $("fPool").value;
    const batch = $("fBatch").value;
    const split = $("fSplit").value;
    const vlm = $("fVlm").value;
    const decF = $("fDec").value;
    const q = $("qSearch").value.trim().toLowerCase();

    filtered = state.items.filter((it) => {
      if (pool !== "all" && it.pool !== pool) return false;
      if (batch !== "all" && !(it.batches || []).includes(batch)) return false;
      if (split !== "all" && it.split !== split) return false;
      if (vlm !== "all" && it.vlm_status !== vlm) return false;
      const d = getDec(it.photo_sha256);
      if (decF !== "all" && d !== decF) return false;
      if (q) {
        const hay = [
          it.restaurant_id, it.photo_id, it.namespaced_id, it.photo_sha256,
          it.restaurant_name, it.vlm_reason, getNote(it.photo_sha256)
        ].join(" ").toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    const maxPage = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
    if (resetPage) page = 1;
    if (page > maxPage) page = maxPage;

    if (!selectedSha || !filtered.some((x) => x.photo_sha256 === selectedSha)) {
      selectedSha = filtered.length ? filtered[(page - 1) * PAGE_SIZE]?.photo_sha256 || filtered[0].photo_sha256 : null;
    }
    renderGrid();
    renderViewer();
    persistHash();
  }

  function makeBadge(text, cls) {
    const sp = document.createElement("span");
    sp.className = "b" + (cls ? " " + cls : "");
    sp.textContent = text;
    return sp;
  }

  function renderGrid() {
    const grid = $("grid");
    grid.replaceChildren();
    const maxPage = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
    $("pageInfo").textContent = `Page ${page} / ${maxPage} (${filtered.length} shown)`;
    $("btnPrevPage").disabled = page <= 1;
    $("btnNextPage").disabled = page >= maxPage;

    const slice = filtered.slice((page - 1) * PAGE_SIZE, page * PAGE_SIZE);
    for (const it of slice) {
      const dec = getDec(it.photo_sha256);
      const card = document.createElement("div");
      card.className = "card dec-" + dec + (it.photo_sha256 === selectedSha ? " active" : "");
      card.dataset.sha = it.photo_sha256;
      card.addEventListener("click", () => {
        selectedSha = it.photo_sha256;
        renderGrid();
        renderViewer();
        persistHash();
      });

      const tw = document.createElement("div");
      tw.className = "thumb-wrap";
      const img = document.createElement("img");
      img.loading = "lazy";
      img.src = "/api/thumb/" + encodeURIComponent(it.photo_sha256);
      img.alt = it.namespaced_id;
      tw.appendChild(img);
      card.appendChild(tw);

      const title = document.createElement("div");
      title.style.fontWeight = "600";
      title.textContent = `r=${it.restaurant_id} / p=${it.photo_id}`;
      card.appendChild(title);

      const bRow = document.createElement("div");
      bRow.className = "badges";
      if (dec === "keep") bRow.appendChild(makeBadge("KEEP", "keep"));
      else if (dec === "exclude") bRow.appendChild(makeBadge("EXCLUDE", "exclude"));
      else bRow.appendChild(makeBadge("UNREVIEWED", ""));
      bRow.appendChild(makeBadge(it.primary_batch, ""));
      if (it.split === "val" || it.split === "test") bRow.appendChild(makeBadge(it.split.toUpperCase() + " HELDOUT", "heldout"));
      else bRow.appendChild(makeBadge(it.split, ""));
      bRow.appendChild(makeBadge(it.vlm_status, it.vlm_status === "MENU" ? "" : "nonmenu"));
      if (it.pool !== "accepted") bRow.appendChild(makeBadge("NON-QUAL", "nonq"));
      card.appendChild(bRow);

      grid.appendChild(card);
    }
  }

  function renderViewer() {
    const it = state.items.find((x) => x.photo_sha256 === selectedSha);
    if (!it) {
      $("vTitle").textContent = "No matching photo";
      $("vImg").removeAttribute("src");
      $("vMeta").textContent = "";
      $("vWarn").style.display = "none";
      return;
    }
    const dec = getDec(it.photo_sha256);
    $("vTitle").textContent = `${it.namespaced_id} (${it.primary_batch})`;
    const origUrl = "/api/photo/" + encodeURIComponent(it.photo_sha256);
    $("vImg").src = origUrl;
    $("vImg").className = zoomed ? "zoom" : "fit";
    $("btnZoom").textContent = zoomed ? "Fit Window" : "Zoom 100%";
    $("linkFull").href = origUrl;

    $("btnKeep").className = "btn-keep" + (dec === "keep" ? " on" : "");
    $("btnExclude").className = "btn-excl" + (dec === "exclude" ? " on" : "");
    $("btnUnrev").className = "btn-unrev" + (dec === "unreviewed" ? " on" : "");
    $("vNote").value = getNote(it.photo_sha256);

    const warns = [];
    if (it.split === "val" || it.split === "test") {
      warns.push(`HELDOUT (${it.split.toUpperCase()}): Keep retains this photo in ${it.split.toUpperCase()} only; it will NEVER migrate to TRAIN.`);
    }
    if (it.pool !== "accepted" || it.vlm_status !== "MENU") {
      warns.push(`Previously ${it.pool}/${it.vlm_status}: marking Keep approves this photo for future preparation and will require fresh crop labeling before training.`);
    }
    if (it.near_dup_flagged) warns.push("Near-duplicate cluster flagged (dHash <= 6).");
    if (warns.length) {
      $("vWarn").style.display = "block";
      $("vWarn").textContent = warns.join(" ");
    } else {
      $("vWarn").style.display = "none";
    }

    const metaLines = [
      `SHA-256: ${it.photo_sha256}`,
      `Batches: ${(it.batches || []).join(", ")} | Pool: ${it.pool} | Split: ${it.split}`,
      `VLM Status: ${it.vlm_status} (initial: ${it.vlm_initial_status}) | Reason: ${it.vlm_reason || "—"}`,
      `Restaurant: ${it.restaurant_name || "(unknown)"} | Area: ${it.area_code || "—"}`,
      `Dimensions: ${it.width}x${it.height} (EXIF=${it.exif_orientation ?? "—"}) | YOLO crops: ${JSON.stringify(it.yolo_crop_counts || {})}`,
      `Aliases (${(it.aliases || []).length}): ${(it.aliases || []).map((a) => a.collection_name + "/" + a.image_rel).join(" ; ")}`,
      `Source URL: ${it.photo_url || "—"}`,
    ];
    $("vMeta").textContent = metaLines.join("\n");
  }

  let writeQueue = Promise.resolve();
  let inFlightWrites = 0;

  function saveDecision(decision) {
    if (!selectedSha) return Promise.resolve();
    const targetSha = selectedSha;
    const targetNote = $("vNote").value;
    inFlightWrites += 1;
    setPill("saving", "Saving...");

    const run = async () => {
      try {
        const resp = await fetch("/api/decision", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ photo_sha256: targetSha, decision, note: targetNote }),
        });
        const data = await resp.json();
        if (!resp.ok || !data.ok) throw new Error(data.error || ("HTTP " + resp.status));
        if (typeof data.revision === "number" && data.revision >= state.revision) {
          if (decision === "unreviewed" && !targetNote.trim()) {
            delete state.decisions[targetSha];
          } else {
            state.decisions[targetSha] = { decision, note: targetNote, updated_at_utc: data.updated_at_utc };
          }
          state.revision = data.revision;
          state.summary = data.summary;
        }
        renderHeader();
        renderGrid();
        // Only update active viewer if still viewing targetSha; NEVER clobber another photo's unsaved note!
        if (selectedSha === targetSha) {
          const curDraft = $("vNote").value;
          renderViewer();
          if (curDraft !== targetNote) $("vNote").value = curDraft;
        }
        inFlightWrites = Math.max(0, inFlightWrites - 1);
        if (inFlightWrites === 0) {
          setPill("saved", `Saved (rev ${state.revision})`);
        }
      } catch (err) {
        inFlightWrites = Math.max(0, inFlightWrites - 1);
        setPill("error", "SAVE FAILED: " + err.message);
      }
    };
    writeQueue = writeQueue.then(run, run);
    return writeQueue;
  }

  function stepItem(delta) {
    if (!filtered.length) return;
    const idx = filtered.findIndex((x) => x.photo_sha256 === selectedSha);
    const nextIdx = Math.max(0, Math.min(filtered.length - 1, (idx < 0 ? 0 : idx) + delta));
    selectedSha = filtered[nextIdx].photo_sha256;
    page = Math.floor(nextIdx / PAGE_SIZE) + 1;
    renderGrid();
    renderViewer();
    persistHash();
  }

  function jumpNextUnreviewed() {
    if (!filtered.length) return;
    const start = Math.max(0, filtered.findIndex((x) => x.photo_sha256 === selectedSha) + 1);
    for (let off = 0; off < filtered.length; off++) {
      const idx = (start + off) % filtered.length;
      if (getDec(filtered[idx].photo_sha256) === "unreviewed") {
        selectedSha = filtered[idx].photo_sha256;
        page = Math.floor(idx / PAGE_SIZE) + 1;
        renderGrid();
        renderViewer();
        persistHash();
        return;
      }
    }
  }

  $("btnKeep").addEventListener("click", () => saveDecision("keep"));
  $("btnExclude").addEventListener("click", () => saveDecision("exclude"));
  $("btnUnrev").addEventListener("click", () => saveDecision("unreviewed"));
  $("btnSave").addEventListener("click", () => saveDecision(getDec(selectedSha)));
  $("btnPrevItem").addEventListener("click", () => stepItem(-1));
  $("btnNextItem").addEventListener("click", () => stepItem(1));
  $("btnNextUnrev").addEventListener("click", jumpNextUnreviewed);
  $("btnZoom").addEventListener("click", () => { zoomed = !zoomed; renderViewer(); });
  $("btnPrevPage").addEventListener("click", () => { if (page > 1) { page--; renderGrid(); persistHash(); } });
  $("btnNextPage").addEventListener("click", () => { page++; renderGrid(); persistHash(); });

  for (const id of ["fPool", "fBatch", "fSplit", "fVlm", "fDec"]) {
    $(id).addEventListener("change", () => applyFilters(true));
  }
  $("qSearch").addEventListener("input", () => applyFilters(true));

  $("selMode").addEventListener("change", async () => {
    setPill("saving", "Saving mode...");
    try {
      const resp = await fetch("/api/mode", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ selection_mode: $("selMode").value }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) throw new Error(data.error || ("HTTP " + resp.status));
      state.selection_mode = data.selection_mode;
      state.revision = data.revision;
      state.summary = data.summary;
      setPill("saved", `Saved (rev ${data.revision})`);
      renderHeader();
    } catch (err) {
      setPill("error", "MODE SAVE FAILED: " + err.message);
    }
  });

  $("btnExpAllJson").addEventListener("click", () => { location.href = "/api/export.json?scope=all"; });
  $("btnExpRevJson").addEventListener("click", () => { location.href = "/api/export.json?scope=reviewed"; });
  $("btnExpCsv").addEventListener("click", () => { location.href = "/api/export.csv?scope=all"; });
  $("btnImport").addEventListener("click", () => $("fileImport").click());
  $("fileImport").addEventListener("change", async (ev) => {
    const file = ev.target.files[0];
    ev.target.value = "";
    if (!file) return;
    setPill("saving", "Importing...");
    try {
      const text = await file.text();
      const resp = await fetch("/api/import", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: text,
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) throw new Error(data.error || ("HTTP " + resp.status));
      await loadInitial();
      setPill("saved", `Imported ${data.imported_count} (rev ${data.revision})`);
    } catch (err) {
      setPill("error", "IMPORT FAILED: " + err.message);
    }
  });

  document.addEventListener("keydown", (ev) => {
    const tag = (document.activeElement?.tagName || "").toLowerCase();
    if (tag === "input" || tag === "textarea" || tag === "select") return;
    if (ev.key === "k" || ev.key === "K") { ev.preventDefault(); saveDecision("keep"); }
    else if (ev.key === "x" || ev.key === "X") { ev.preventDefault(); saveDecision("exclude"); }
    else if (ev.key === "u" || ev.key === "U") { ev.preventDefault(); saveDecision("unreviewed"); }
    else if (ev.key === "ArrowRight") { ev.preventDefault(); stepItem(1); }
    else if (ev.key === "ArrowLeft") { ev.preventDefault(); stepItem(-1); }
  });

  async function loadInitial() {
    const resp = await fetch("/api/state");
    if (!resp.ok) throw new Error("Failed to load /api/state: HTTP " + resp.status);
    state = await resp.json();
    populateDynamicFilters();
    restoreHash();
    renderHeader();
    applyFilters(false);
  }

  loadInitial().catch((err) => setPill("error", "LOAD FAILED: " + err.message));
})();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Localhost HTTP Server (127.0.0.1 only, strict catalog-SHA path allowlist)
# ---------------------------------------------------------------------------


def find_free_localhost_port(preferred: int = 8780) -> int:
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return int(s.getsockname()[1])
            except OSError:
                continue
    raise RuntimeError("Could not bind any localhost port")


def create_review_server(store: DecisionStore, *, host: str = "127.0.0.1", port: int = 8780) -> ThreadingHTTPServer:
    if host != "127.0.0.1":
        raise ValueError("Review server must bind to 127.0.0.1 only")

    class ReviewHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            # Concise server log, never logging image bytes
            print(f"[{_utc_now()}] {self.address_string()} {fmt % args}", flush=True)

        def _send_bytes(self, status: int, content_type: str, body: bytes, extra_headers: dict[str, str] | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, obj: Any, extra_headers: dict[str, str] | None = None) -> None:
            self._send_bytes(status, "application/json; charset=utf-8", json.dumps(obj, ensure_ascii=False).encode("utf-8"), extra_headers)

        def _read_json_body(self) -> Any:
            clen = int(self.headers.get("Content-Length") or "0")
            if clen <= 0 or clen > 25 * 1024 * 1024:
                raise ValueError("Invalid or oversized request body")
            raw = self.rfile.read(clen)
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if path in ("/", "/index.html"):
                self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", REVIEW_HTML_PAGE.encode("utf-8"))
                return
            if path == "/api/health":
                st = store.get_state_payload()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "provider": st["provider"],
                        "scope_name": st["scope_name"],
                        "catalog_count": len(st["items"]),
                        "unique_restaurants_count": st["summary"].get("unique_restaurants_count"),
                        "revision": st["revision"],
                        "selection_mode": st["selection_mode"],
                    },
                )
                return
            if path == "/api/state":
                self._send_json(HTTPStatus.OK, store.get_state_payload())
                return
            prov_slug = str(store.catalog.get("provider") or "retty")
            if path == "/api/export.json":
                scope = (qs.get("scope") or ["all"])[0]
                if scope not in ("all", "reviewed"):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"Invalid scope={scope!r}"})
                    return
                self._send_json(
                    HTTPStatus.OK,
                    store.export_json(scope=scope),
                    {"Content-Disposition": f'attachment; filename="{prov_slug}_selection_{scope}.json"'},
                )
                return
            if path == "/api/export.csv":
                scope = (qs.get("scope") or ["all"])[0]
                if scope not in ("all", "reviewed"):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"Invalid scope={scope!r}"})
                    return
                self._send_bytes(
                    HTTPStatus.OK,
                    "text/csv; charset=utf-8",
                    store.export_csv(scope=scope).encode("utf-8"),
                    {"Content-Disposition": f'attachment; filename="{prov_slug}_selection_{scope}.csv"'},
                )
                return
            if path.startswith("/api/photo/") or path.startswith("/api/thumb/"):
                is_thumb = path.startswith("/api/thumb/")
                sha = urllib.parse.unquote(path.split("/", 3)[3]) if len(path.split("/", 3)) >= 4 else ""
                # Strict catalog SHA allowlist: no arbitrary path traversal possible
                item = store.items_by_sha.get(sha)
                if item is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Photo not in catalog"})
                    return
                if is_thumb:
                    target = (store.review_root / item["thumb_rel"]).resolve()
                    if not target.is_file():
                        _ensure_thumbnail(Path(item["primary_abs_path"]), target)
                    ctype = "image/jpeg"
                else:
                    target = Path(item["primary_abs_path"]).resolve()
                    ext = target.suffix.lower()
                    ctype = "image/png" if ext == ".png" else ("image/webp" if ext == ".webp" else "image/jpeg")
                if not target.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "File missing on disk"})
                    return
                self._send_bytes(HTTPStatus.OK, ctype, target.read_bytes())
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})

        def do_POST(self) -> None:
            path = urllib.parse.urlparse(self.path).path
            # Reject cross-origin and non-JSON POSTs on local write endpoints
            allowed_origins = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}
            origin = self.headers.get("Origin")
            if origin is not None and origin not in allowed_origins:
                self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": f"Cross-origin POST forbidden: {origin!r}"})
                return
            sec_site = (self.headers.get("Sec-Fetch-Site") or "").lower()
            if sec_site == "cross-site":
                self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Cross-site POST forbidden"})
                return
            ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if ctype != "application/json":
                self._send_json(
                    HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                    {"ok": False, "error": f"POST requires Content-Type: application/json (got {ctype!r})"},
                )
                return

            try:
                body = self._read_json_body()
                if path == "/api/decision":
                    res = store.set_decision(
                        str(body.get("photo_sha256", "")),
                        str(body.get("decision", "")),
                        body.get("note"),
                    )
                    self._send_json(HTTPStatus.OK, res)
                    return
                if path == "/api/mode":
                    res = store.set_mode(str(body.get("selection_mode", "")))
                    self._send_json(HTTPStatus.OK, res)
                    return
                if path == "/api/bulk":
                    res = store.bulk_set(list(body.get("photo_shas", [])), str(body.get("decision", "")))
                    self._send_json(HTTPStatus.OK, res)
                    return
                if path == "/api/import":
                    res = store.import_decisions(body)
                    self._send_json(HTTPStatus.OK, res)
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(exc)})

    server = ThreadingHTTPServer((host, port), ReviewHandler)
    server.daemon_threads = True
    return server
