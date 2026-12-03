from __future__ import annotations

import hashlib
import json
import os
import pathlib
import sys
import tarfile
from datetime import datetime, timezone
from typing import Any

WORKSPACE = pathlib.Path(r"D:\profolio\japanese_translation").resolve()
RAW_DIR = WORKSPACE / "data/raw/real_mangazine/drive-download-20261124T211046Z-1-001"
OLD_DS_DIR = WORKSPACE / "data/processed/recognition/magazine_ppv6_20261124"
OLD_EXP_DIR = WORKSPACE / "outputs/recognition/training_runs/l2_magazine_ppv6_real40_2x_full4"
NEW_EXP_DIR = WORKSPACE / "outputs/recognition/training_runs/l2_magazine_corrected_ppv6_real40_3x_bn_frozen4"
CLEANUP_DIR = NEW_EXP_DIR / "cleanup"

ALLOWED_DELETE_ROOTS = [
    (OLD_DS_DIR / "pages_12mp").resolve(),
    (OLD_DS_DIR / "pages_12mp_upright").resolve(),
    (OLD_DS_DIR / "ppv6_crops" / "crops_display").resolve(),
    (OLD_DS_DIR / "ppv6_crops" / "crops_ctc").resolve(),
    (OLD_DS_DIR / "ppv6_crops" / "canvases").resolve(),
    (OLD_DS_DIR / "ppv6_crops" / "vlm_responses").resolve(),
    (OLD_EXP_DIR / "chunks").resolve(),
    (OLD_EXP_DIR / "images" / "magazine_train_real").resolve(),
]


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def verify_safe_delete_target(path: pathlib.Path) -> pathlib.Path:
    if path.is_symlink():
        raise RuntimeError(f"Refusing symlink/reparse delete target: {path}")
    resolved = path.resolve(strict=True)
    # Verify inside workspace
    resolved.relative_to(WORKSPACE)
    # Verify inside allowed derived roots
    allowed = False
    for root in ALLOWED_DELETE_ROOTS:
        try:
            resolved.relative_to(root)
            allowed = True
            break
        except ValueError:
            continue
    if not allowed:
        raise RuntimeError(f"Refusing delete outside allowed derived roots: {resolved}")
    # Verify no ancestor symlink/reparse within workspace
    cur = path
    while cur != WORKSPACE and cur != cur.parent:
        if cur.is_symlink():
            raise RuntimeError(f"Refusing path with symlink ancestor: {cur}")
        cur = cur.parent
    return resolved


def atomic_write_text(path: pathlib.Path, content: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    CLEANUP_DIR.mkdir(parents=True, exist_ok=True)
    now_iso = datetime.now(timezone.utc).isoformat()

    # 1. Read prior manifest & current raw folder
    prior_manifest_path = OLD_DS_DIR / "magazine_pages_manifest.jsonl"
    prior_rows = [
        json.loads(line)
        for line in prior_manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cur_raw_files: dict[str, dict[str, Any]] = {}
    for p in sorted(RAW_DIR.iterdir()):
        if p.is_file():
            cur_raw_files[p.name] = {
                "filename": p.name,
                "resolved_path": str(p.resolve()),
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }

    affected_pages: dict[str, dict[str, Any]] = {}
    unchanged_pages: dict[str, dict[str, Any]] = {}
    prior_names: set[str] = set()

    for r in prior_rows:
        pid = r["page_id"]
        fname = r["source_filename"]
        prior_names.add(fname)
        if fname not in cur_raw_files:
            affected_pages[pid] = {
                "page_id": pid,
                "old_filename": fname,
                "old_sha256": r["original_sha256"],
                "reason": "absent_original_replaced",
                "split": r["split"],
                "group_id": r["group_id"],
                "old_rotation_cw": r.get("rotation_correction_cw_degrees", 0),
            }
        elif cur_raw_files[fname]["sha256"] != r["original_sha256"]:
            affected_pages[pid] = {
                "page_id": pid,
                "old_filename": fname,
                "old_sha256": r["original_sha256"],
                "new_sha256": cur_raw_files[fname]["sha256"],
                "reason": "hash_changed_original",
                "split": r["split"],
                "group_id": r["group_id"],
                "old_rotation_cw": r.get("rotation_correction_cw_degrees", 0),
            }
        else:
            unchanged_pages[pid] = {
                "page_id": pid,
                "filename": fname,
                "sha256": r["original_sha256"],
                "split": r["split"],
                "group_id": r["group_id"],
                "rotation_cw": r.get("rotation_correction_cw_degrees", 0),
            }

    new_filenames = sorted(set(cur_raw_files.keys()) - prior_names)
    replacement_map: list[dict[str, Any]] = []
    for nf in new_filenames:
        # Map v_IMG_XXXX.jpg -> mag_img_XXXX
        stem = pathlib.Path(nf).stem  # e.g. v_IMG_1036
        if stem.startswith("v_IMG_"):
            num = stem.replace("v_IMG_", "")
            pid = f"mag_img_{num}"
        else:
            raise RuntimeError(f"Unexpected new filename pattern: {nf}")
        if pid not in affected_pages:
            raise RuntimeError(f"Replacement {nf} mapped to {pid} which is not in affected_pages")
        affected_pages[pid]["replacement_filename"] = nf
        affected_pages[pid]["replacement_sha256"] = cur_raw_files[nf]["sha256"]
        affected_pages[pid]["replacement_bytes"] = cur_raw_files[nf]["bytes"]
        replacement_map.append({
            "page_id": pid,
            "old_filename": affected_pages[pid]["old_filename"],
            "old_sha256": affected_pages[pid]["old_sha256"],
            "replacement_filename": nf,
            "replacement_sha256": cur_raw_files[nf]["sha256"],
            "inherited_split": affected_pages[pid]["split"],
            "inherited_group_id": affected_pages[pid]["group_id"],
        })

    # Publish immutable before/after inventories FIRST
    (CLEANUP_DIR / "source_inventory_before.json").write_text(
        json.dumps(
            {
                "generated_at": now_iso,
                "prior_manifest": str(prior_manifest_path.resolve()),
                "page_count": len(prior_rows),
                "pages": prior_rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (CLEANUP_DIR / "source_inventory_after.json").write_text(
        json.dumps(
            {
                "generated_at": now_iso,
                "raw_dir": str(RAW_DIR.resolve()),
                "total_files": len(cur_raw_files),
                "unchanged_count": len(unchanged_pages),
                "affected_count": len(affected_pages),
                "replacement_count": len(replacement_map),
                "replacements": replacement_map,
                "files": list(cur_raw_files.values()),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    affected_pids = set(affected_pages.keys())
    print(f"[cleanup] Unchanged={len(unchanged_pages)}, Affected={len(affected_pids)}: {sorted(affected_pids)}")

    # 2. Identify all affected crops & canvases
    crops_manifest_path = OLD_DS_DIR / "ppv6_crops" / "crops_manifest.jsonl"
    crop_rows = [
        json.loads(line)
        for line in crops_manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    affected_crop_ids: set[str] = set()
    crop_to_pid: dict[str, str] = {}
    for cr in crop_rows:
        cid = cr["crop_id"]
        pid = cr.get("source_page_id") or cr.get("source_menu") or cr["page_id"]
        crop_to_pid[cid] = pid
        if pid in affected_pids:
            affected_crop_ids.add(cid)

    canvas_manifest_path = OLD_DS_DIR / "ppv6_crops" / "canvas_manifest.json"
    canvas_manifest = json.loads(canvas_manifest_path.read_text(encoding="utf-8"))
    affected_canvases: dict[str, list[str]] = {}
    for c_entry in canvas_manifest.get("canvases", []):
        cid_canvas = c_entry["canvas_id"]
        owners = sorted({
            crop_to_pid.get(s["crop_id"], "unknown")
            for s in c_entry.get("slots", [])
            if s["crop_id"] in affected_crop_ids
        })
        if owners:
            affected_canvases[cid_canvas] = owners

    # 3. Build scoped resolved-path deletion manifest FIRST (before deleting anything)
    delete_entries: list[dict[str, Any]] = []

    def add_target(p: pathlib.Path, owners: list[str], reason: str, category: str) -> None:
        if not p.exists():
            return
        resolved = verify_safe_delete_target(p)
        delete_entries.append({
            "resolved_path": str(resolved),
            "bytes": resolved.stat().st_size,
            "sha256": sha256_file(resolved),
            "owning_page_ids": sorted(set(owners)),
            "reason": reason,
            "category": category,
            "containment_verified": True,
        })

    # 3a. Normalized & upright 12MP page PNGs
    for pid in sorted(affected_pids):
        add_target(OLD_DS_DIR / "pages_12mp" / f"{pid}.png", [pid], "derived_12mp_of_replaced_dng", "pages_12mp")
        add_target(OLD_DS_DIR / "pages_12mp_upright" / f"{pid}.png", [pid], "derived_upright_of_replaced_dng", "pages_12mp_upright")

    # 3b. Affected crops (display + ctc + old experiment magazine_train_real copy)
    for cid in sorted(affected_crop_ids):
        pid = crop_to_pid[cid]
        add_target(OLD_DS_DIR / "ppv6_crops" / "crops_display" / f"{cid}.png", [pid], "derived_display_crop_of_replaced_dng", "crops_display")
        add_target(OLD_DS_DIR / "ppv6_crops" / "crops_ctc" / f"{cid}.png", [pid], "derived_ctc_crop_of_replaced_dng", "crops_ctc")
        add_target(OLD_EXP_DIR / "images" / "magazine_train_real" / f"{cid}.png", [pid], "derived_train_copy_of_replaced_dng", "old_exp_train_images")

    # 3c. Affected canvases & VLM response files containing affected crops
    for cid_canvas, owners in sorted(affected_canvases.items()):
        add_target(OLD_DS_DIR / "ppv6_crops" / "canvases" / f"{cid_canvas}.png", owners, "canvas_containing_replaced_page_crops", "canvases")
        add_target(OLD_DS_DIR / "ppv6_crops" / "canvases" / f"{cid_canvas}_prompt.txt", owners, "canvas_prompt_containing_replaced_page_crops", "canvases")
        add_target(OLD_DS_DIR / "ppv6_crops" / "vlm_responses" / f"{cid_canvas}.txt", owners, "vlm_response_containing_replaced_page_crops", "vlm_responses")

    # 3d. Shared upload bundle tar.gz — prove it contains stale data before adding
    old_bundle = OLD_EXP_DIR / "chunks" / "l2_magazine_ppv6_real40_2x_full4_bundle.tar.gz"
    bundle_stale_hits: list[str] = []
    if old_bundle.exists():
        with tarfile.open(old_bundle, "r:gz") as tf:
            for m in tf.getmembers():
                for pid in affected_pids:
                    if pid in m.name:
                        bundle_stale_hits.append(m.name)
                        break
                if len(bundle_stale_hits) >= 5:
                    break
        if bundle_stale_hits:
            add_target(
                old_bundle,
                sorted(affected_pids),
                f"reproducible_upload_bundle_containing_stale_crops (sample={bundle_stale_hits[:3]})",
                "old_exp_upload_bundle",
            )

    total_delete_bytes = sum(e["bytes"] for e in delete_entries)
    deletion_manifest = {
        "generated_at": now_iso,
        "workspace": str(WORKSPACE),
        "allowed_delete_roots": [str(r) for r in ALLOWED_DELETE_ROOTS],
        "affected_page_ids": sorted(affected_pids),
        "affected_crop_count": len(affected_crop_ids),
        "affected_canvas_count": len(affected_canvases),
        "total_targets": len(delete_entries),
        "total_bytes": total_delete_bytes,
        "targets": delete_entries,
    }
    deletion_manifest_path = CLEANUP_DIR / "deletion_manifest.json"
    deletion_manifest_path.write_text(json.dumps(deletion_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[cleanup] Published deletion_manifest.json: {len(delete_entries)} files, {total_delete_bytes/1e6:.2f} MB")

    # 4. Execute scoped deletions
    deleted_count = 0
    for entry in delete_entries:
        p = pathlib.Path(entry["resolved_path"])
        verify_safe_delete_target(p)
        p.unlink()
        deleted_count += 1
    print(f"[cleanup] Deleted {deleted_count} verified stale derived files.")

    # 5. Atomically filter mixed manifests & record row-level deletion ledger
    manifest_ledger: list[dict[str, Any]] = []

    def filter_jsonl(path: pathlib.Path, drop_fn, label: str) -> None:
        raw_lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        old_sha = sha256_file(path)
        kept, dropped_hashes = [], []
        for ln in raw_lines:
            rec = json.loads(ln)
            if drop_fn(rec):
                dropped_hashes.append(sha256_text(ln))
            else:
                kept.append(ln)
        atomic_write_text(path, ("\n".join(kept) + "\n") if kept else "")
        manifest_ledger.append({
            "label": label,
            "path": str(path.resolve()),
            "old_sha256": old_sha,
            "new_sha256": sha256_file(path),
            "old_rows": len(raw_lines),
            "kept_rows": len(kept),
            "removed_rows": len(dropped_hashes),
            "removed_row_hashes_sample": dropped_hashes[:10],
            "removed_row_hashes_digest": sha256_text("\n".join(dropped_hashes)),
        })

    filter_jsonl(
        prior_manifest_path,
        lambda r: r["page_id"] in affected_pids,
        "magazine_pages_manifest",
    )
    filter_jsonl(
        crops_manifest_path,
        lambda r: (r.get("source_page_id") or r.get("source_menu")) in affected_pids,
        "ppv6_crops_manifest",
    )
    filter_jsonl(
        OLD_DS_DIR / "ppv6_crops" / "labeled_crops.jsonl",
        lambda r: r.get("source_menu") in affected_pids or r.get("crop_id") in affected_crop_ids,
        "ppv6_labeled_crops",
    )
    filter_jsonl(
        OLD_EXP_DIR / "manifests" / "magazine_train_real_clean.jsonl",
        lambda r: any(pid in str(r.get("image_path", "")) or pid in str(r.get("id", "")) for pid in affected_pids),
        "old_exp_magazine_train_real_clean",
    )

    # Filter ctc_labels.txt atomically
    ctc_path = OLD_DS_DIR / "ppv6_crops" / "ctc_labels.txt"
    if ctc_path.exists():
        old_ctc_sha = sha256_file(ctc_path)
        ctc_lines = [ln for ln in ctc_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        kept_ctc, dropped_ctc = [], []
        for ln in ctc_lines:
            if any(pid in ln for pid in affected_pids):
                dropped_ctc.append(sha256_text(ln))
            else:
                kept_ctc.append(ln)
        atomic_write_text(ctc_path, ("\n".join(kept_ctc) + "\n") if kept_ctc else "")
        manifest_ledger.append({
            "label": "ppv6_ctc_labels",
            "path": str(ctc_path.resolve()),
            "old_sha256": old_ctc_sha,
            "new_sha256": sha256_file(ctc_path),
            "old_rows": len(ctc_lines),
            "kept_rows": len(kept_ctc),
            "removed_rows": len(dropped_ctc),
            "removed_row_hashes_digest": sha256_text("\n".join(dropped_ctc)),
        })

    # Rebuild canvas_manifest.json atomically excluding affected canvases (unaffected canvases preserved intact)
    old_cm_sha = sha256_file(canvas_manifest_path)
    kept_canvases = [c for c in canvas_manifest.get("canvases", []) if c["canvas_id"] not in affected_canvases]
    new_cm = dict(canvas_manifest)
    new_cm["canvases"] = kept_canvases
    new_cm["purged_affected_canvases"] = sorted(affected_canvases.keys())
    new_cm["status"] = "PARTIAL_UNAFFECTED_ONLY_V1_INVALIDATED"
    atomic_write_text(canvas_manifest_path, json.dumps(new_cm, indent=2, ensure_ascii=False))
    manifest_ledger.append({
        "label": "ppv6_canvas_manifest",
        "path": str(canvas_manifest_path.resolve()),
        "old_sha256": old_cm_sha,
        "new_sha256": sha256_file(canvas_manifest_path),
        "old_canvases": len(canvas_manifest.get("canvases", [])),
        "kept_canvases": len(kept_canvases),
        "removed_canvases": len(affected_canvases),
    })

    (CLEANUP_DIR / "manifest_cleanup_ledger.json").write_text(
        json.dumps({"generated_at": now_iso, "manifests": manifest_ledger}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # 6. Write prominent invalidation notices (fail-closed markers) on v1 dataset & v1 experiment
    invalidation_notice = {
        "status": "INVALIDATED_SUPERSEDED",
        "invalidated_at": now_iso,
        "invalidated_dataset_id": "magazine_ppv6_20261124",
        "invalidated_experiment_id": "l2_magazine_ppv6_real40_2x_full4",
        "reason": "8 source DNG pages (1036,1047,1050,1051,1056,1063,1065,1066) were replaced by user-corrected v_IMG_*.jpg photos. All stale derived crops/canvases/bundle purged; historical checkpoints and reports retained strictly as immutable audit evidence and MUST NOT be used for initialization.",
        "superseded_by_dataset_id": "magazine_ppv6_corrected_20261124",
        "superseded_by_experiment_id": "l2_magazine_corrected_ppv6_real40_3x_bn_frozen4",
        "mandatory_initialization_source": {
            "checkpoint": "outputs/recognition/training_runs/l2_selected2105_short_recovery_1000/downloads/short_recovery/step_1000.pt",
            "state": "raw",
            "sha256": "737cd2f82ebba5c85d95a3eb466040b5511de900db6e4ace3a7ee42de8b6c7c8",
        },
        "affected_page_ids": sorted(affected_pids),
    }
    (OLD_DS_DIR / "INVALIDATED_DATASET_VERSION.json").write_text(
        json.dumps(invalidation_notice, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (OLD_EXP_DIR / "INVALIDATED_INPUT_NOTICE.json").write_text(
        json.dumps(invalidation_notice, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 7. Final deletion completion audit
    still_present = [e["resolved_path"] for e in delete_entries if pathlib.Path(e["resolved_path"]).exists()]
    completion_audit = {
        "generated_at": now_iso,
        "targets_planned": len(delete_entries),
        "targets_deleted": deleted_count,
        "targets_still_present": len(still_present),
        "bytes_freed": total_delete_bytes,
        "preserved_raw_originals_verified": len(cur_raw_files),
        "historical_reports_preserved": {
            "old_eval_report": (OLD_EXP_DIR / "evaluation" / "report.json").exists(),
            "old_bn_swap_report": (OLD_EXP_DIR / "bn_swap_diagnostic" / "report.json").exists(),
            "old_downloads_dir": (OLD_EXP_DIR / "downloads").exists(),
        },
        "invalidation_markers_written": [
            str((OLD_DS_DIR / "INVALIDATED_DATASET_VERSION.json").resolve()),
            str((OLD_EXP_DIR / "INVALIDATED_INPUT_NOTICE.json").resolve()),
        ],
    }
    (CLEANUP_DIR / "deletion_completion_audit.json").write_text(
        json.dumps(completion_audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("[cleanup] COMPLETION AUDIT:", json.dumps(completion_audit, indent=2))
    assert len(still_present) == 0, f"Deletion incomplete: {still_present}"


if __name__ == "__main__":
    main()
