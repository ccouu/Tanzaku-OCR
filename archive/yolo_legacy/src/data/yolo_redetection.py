"""Archived YOLO redetection after detector-independent page screening."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image

from src.data.source_image_io import sha256_file, write_json_atomic
from src.data.source_page_screening import (
    DEFAULT_ROTATION_CONFIDENCE_THRESHOLD,
    NORMALIZATION_SCHEMA_VERSION,
    SCREENING_SCHEMA_VERSION,
    _assert_within_subtree,
    _identity_signature,
    _is_strict_int,
    _is_valid_sha256,
    _utc_now,
    build_page_screening_prompt,
    compute_stage_cache_key,
    map_oriented_to_source_points,
    normalize_source_image,
    parse_page_screening_record,
    validate_safe_source_id,
)
from archive.yolo_legacy.src.data.tabelog_quality import YoloMenuQualityEvaluator, evaluate_detections_for_photo
from archive.yolo_legacy.src.detection.line_crops import process as process_lines, recognition_input, rectify


def _detector_signature(evaluator: YoloMenuQualityEvaluator) -> dict[str, Any]:
    pol = evaluator.policy_dict()
    return {
        "weights_sha256": pol.get("weights_sha256"),
        "confidence_threshold": pol.get("confidence_threshold"),
        "imgsz": pol.get("imgsz"),
        "accepted_min_core_short_px": pol.get("accepted_min_core_short_px"),
        "accepted_min_core_long_px": pol.get("accepted_min_core_long_px"),
        "borderline_min_core_short_px": pol.get("borderline_min_core_short_px"),
        "closeup_min_core_short_px": pol.get("closeup_min_core_short_px"),
    }


def _extract_upright_display_crop(oriented_rgb: Image.Image, crop_polygon: Any, is_vertical: bool) -> Image.Image:
    """Extract upright RGB crop for VLM contact sheets.

    `line_crops.process` orders `dish_vertical` polygons with edge 0->1 along the top-to-bottom
    reading axis so `rectify()` yields a CCW-rotated horizontal strip. Rolling by +1 restores
    the upright vertical column for `crops_display`, matching `archive/yolo_legacy/scripts/yolo_crop_canvas_pipeline.py`.
    """
    q = np.asarray(crop_polygon, dtype=float)
    if is_vertical:
        q = np.roll(q, 1, axis=0)
    return rectify(oriented_rgb, q)


def _load_existing_orientation_manifest(manifest_path: Path) -> dict[str, Any] | None:
    if not manifest_path.is_file():
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Corrupt existing orientation_manifest.json at {manifest_path}: {exc}") from exc
    if not isinstance(data, dict) or data.get("schema_version") != NORMALIZATION_SCHEMA_VERSION:
        raise ValueError(
            f"Incompatible existing orientation_manifest.json schema_version={data.get('schema_version')!r}"
        )
    return data


def run_orientation_normalization_and_redetection(
    *,
    source_records: Sequence[Mapping[str, Any]],
    screening_records: Sequence[Mapping[str, Any]],
    evaluator: YoloMenuQualityEvaluator,
    output_dir: Path,
    confidence_threshold: float = DEFAULT_ROTATION_CONFIDENCE_THRESHOLD,
    items_per_canvas: int = 25,
    separate_vertical: bool = True,
    pack_borderline: bool = False,
) -> dict[str, Any]:
    """Execute the full ordered post-screening stage:
    1. Validate source records and screening decisions (fail closed on duplicate IDs,
       missing/stale hashes, legacy missing rotation metadata, malformed angles).
    2. For approved MENU photos with verified orientation (>= confidence_threshold):
       - Losslessly normalize EXIF-upright pixels into `oriented_sources/<source_id>.png`
       - Check idempotent cache; invalidate & rebuild on any hash/angle/schema/detector change
       - RE-RUN the unchanged YOLO detector (`evaluator.detect_rgb`) on the corrected pixels
       - Regenerate `crops_display/`, `crops_ctc/`, coordinates, flags, and inverse source-frame quads
    3. For rejected / REVIEW photos (`NON_MENU`, `SEVERE_DISTORTION`, `REVIEW`, low-confidence/mixed/unknown):
       - Produce zero eligible crops and zero rotated images; retain provisional first-round evidence
       - Propagate page-level rejection to `source_quality.jsonl` and `crop_quality.jsonl`
    4. Pack contact-sheet canvases via shared `src.data.crop_canvas.pack_canvases`.
    """
    from src.data.crop_canvas import pack_canvases

    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    oriented_dir = out_root / "oriented_sources"
    display_dir = out_root / "crops_display"
    ctc_dir = out_root / "crops_ctc"
    oriented_dir.mkdir(parents=True, exist_ok=True)
    display_dir.mkdir(parents=True, exist_ok=True)
    ctc_dir.mkdir(parents=True, exist_ok=True)

    # Validate unique source records
    src_by_id: dict[str, dict[str, Any]] = {}
    for rec in source_records:
        sid = validate_safe_source_id(rec.get("source_id"))
        if sid in src_by_id:
            raise ValueError(f"Duplicate source_id={sid!r} in source_records")
        src_path = Path(rec["source_path"])
        if not src_path.is_file():
            raise FileNotFoundError(f"[{sid}] Source image file not found: {src_path}")
        disk_sha = sha256_file(src_path)
        declared_sha = rec.get("source_sha256")
        if declared_sha is not None:
            if not _is_valid_sha256(declared_sha) or declared_sha.lower() != disk_sha:
                raise ValueError(
                    f"[{sid}] Source manifest SHA mismatch: manifest={declared_sha!r} != disk={disk_sha}"
                )
        entry = dict(rec)
        entry["source_id"] = sid
        entry["source_path"] = str(src_path.resolve())
        entry["source_sha256"] = disk_sha
        src_by_id[sid] = entry

    # Validate screening records strictly & require unique IDs
    parsed_screening: dict[str, dict[str, Any]] = {}
    for raw_sc in screening_records:
        sc = parse_page_screening_record(raw_sc, confidence_threshold=confidence_threshold)
        sid = sc["source_id"]
        if sid in parsed_screening:
            raise ValueError(f"Duplicate source_id={sid!r} in screening_records")
        if sid not in src_by_id:
            raise ValueError(f"Screening record references unknown source_id={sid!r}")
        if sc["source_sha256"] != src_by_id[sid]["source_sha256"]:
            raise ValueError(
                f"[{sid}] Stale screening record: screening source_sha256={sc['source_sha256'][:16]} "
                f"!= current disk source_sha256={src_by_id[sid]['source_sha256'][:16]}"
            )
        parsed_screening[sid] = sc

    missing_screening = sorted(set(src_by_id.keys()) - set(parsed_screening.keys()))
    if missing_screening:
        raise ValueError(
            f"Missing rotation-aware screening decisions for {len(missing_screening)} source(s): "
            f"{missing_screening[:5]}"
        )

    det_sig = _detector_signature(evaluator)
    prompt_info = build_page_screening_prompt(confidence_threshold=confidence_threshold)

    # Load previous manifest for idempotent resume / cache invalidation
    existing_manifest_path = out_root / "orientation_manifest.json"
    existing_manifest = _load_existing_orientation_manifest(existing_manifest_path)
    prev_sources_by_id: dict[str, dict[str, Any]] = {}
    prev_crops_by_source: dict[str, list[dict[str, Any]]] = {}
    if existing_manifest is not None:
        for item in existing_manifest.get("sources", []):
            prev_sources_by_id[item["source_id"]] = item
        prev_crops_path = out_root / "crops_manifest.json"
        if prev_crops_path.is_file():
            prev_crops_data = json.loads(prev_crops_path.read_text(encoding="utf-8"))
            for c in prev_crops_data.get("crops", []):
                prev_crops_by_source.setdefault(c["source_id"], []).append(c)

    source_entries: list[dict[str, Any]] = []
    source_quality_rows: list[dict[str, Any]] = []
    crop_quality_rows: list[dict[str, Any]] = []
    all_crops: list[dict[str, Any]] = []
    line_processing_records: list[dict[str, Any]] = []

    counts = {
        "total_sources": len(src_by_id),
        "approved_redetected": 0,
        "reused_from_cache": 0,
        "cache_invalidated_rebuilt": 0,
        "rotated_nonzero": 0,
        "rejected_non_menu": 0,
        "rejected_severe_distortion": 0,
        "routed_to_review": 0,
        "eligible_crops_total": 0,
        "vertical_crops_total": 0,
        "horizontal_crops_total": 0,
    }

    for sid in sorted(src_by_id.keys()):
        src = src_by_id[sid]
        sc = parsed_screening[sid]
        provisional_first_round = src.get("first_round_detections")

        base_identity = {
            "source_id": sid,
            "source_path": src["source_path"],
            "source_sha256": src["source_sha256"],
            "photo_sha256": src["source_sha256"],  # immutable original hash for selection continuity
            "provider": src.get("provider"),
            "collection_name": src.get("collection_name"),
            "batch_id": src.get("batch_id"),
            "restaurant_id": src.get("restaurant_id"),
            "photo_id": src.get("photo_id"),
            "namespaced_id": src.get("namespaced_id"),
            "split": src.get("split"),
            "source_repo_rel": src.get("source_repo_rel"),
        }

        if not sc["eligible_for_redetection"]:
            if sc["effective_action"] == "reject_non_menu":
                counts["rejected_non_menu"] += 1
            elif sc["effective_action"] == "reject_severe_distortion":
                counts["rejected_severe_distortion"] += 1
            else:
                counts["routed_to_review"] += 1

            # Ensure no stale derived oriented PNG remains for a now-rejected/review photo
            stale_png = _assert_within_subtree(oriented_dir / f"{sid}.png", oriented_dir)
            if stale_png.exists():
                stale_png.unlink()

            source_entries.append(
                {
                    **base_identity,
                    "screening": sc,
                    "normalization": None,
                    "cache_key": None,
                    "reused_cache": False,
                    "redetection": None,
                    "first_round_provisional_preserved": provisional_first_round is not None,
                    "first_round_detections_provisional": provisional_first_round,
                }
            )
            source_quality_rows.append(
                {
                    **base_identity,
                    "page_decision": sc["page_decision"],
                    "effective_decision": sc["effective_decision"],
                    "effective_action": sc["effective_action"],
                    "effective_reason": sc["effective_reason"],
                    "rotation_state": sc["rotation_state"],
                    "rotation_correction_cw_degrees": sc["rotation_correction_cw_degrees"],
                    "rotation_confidence": sc["rotation_confidence"],
                    "eligible_for_crop_labeling": False,
                }
            )
            if isinstance(provisional_first_round, list):
                for idx, pdet in enumerate(provisional_first_round):
                    crop_quality_rows.append(
                        {
                            **base_identity,
                            "crop_id": pdet.get("crop_id") or f"{sid}__provisional_{idx:03d}",
                            "stage": "first_round_provisional",
                            "eligible_for_training": False,
                            "exclusion_reason": f"parent_{sc['effective_action']}",
                        }
                    )
            continue

        cw_deg = int(sc["applied_rotation_cw_degrees"])
        if cw_deg != 0:
            counts["rotated_nonzero"] += 1

        derived_png = _assert_within_subtree(oriented_dir / f"{sid}.png", oriented_dir)
        effective_prompt_sha = sc.get("prompt_sha256") or prompt_info["prompt_sha256"]
        id_sig = _identity_signature(base_identity)

        # Check idempotent cache before re-normalizing / re-detecting
        prev_src = prev_sources_by_id.get(sid)
        reused_cache = False
        cache_invalidated_reason: str | None = None
        norm_info: dict[str, Any] | None = None
        cache_key: str | None = None

        if (
            prev_src is not None
            and prev_src.get("normalization") is not None
            and prev_src.get("cache_key")
            and derived_png.is_file()
        ):
            prev_norm = prev_src["normalization"]
            prev_redet = prev_src.get("redetection")
            disk_oriented_sha = sha256_file(derived_png)
            expected_cache_key = compute_stage_cache_key(
                source_sha256=src["source_sha256"],
                oriented_sha256=disk_oriented_sha,
                rotation_correction_cw_degrees=cw_deg,
                screening_schema_version=sc["schema_version"],
                prompt_sha256=effective_prompt_sha,
                detector_signature=det_sig,
                identity_signature=id_sig,
            )
            prev_crops = prev_crops_by_source.get(sid, [])

            # Verify expected per-source crop count & exact crop_id inventory (prevents all([]) false pass
            # when crops_manifest.json is missing/truncated for a previously non-zero crop source),
            # AND verify both display_sha256 and ctc_sha256 inside owned subtrees.
            inventory_matches = (
                isinstance(prev_redet, dict)
                and _is_strict_int(prev_redet.get("exported_crop_count"))
                and isinstance(prev_redet.get("expected_crop_ids"), list)
                and len(prev_crops) == int(prev_redet["exported_crop_count"])
                and [c.get("crop_id") for c in prev_crops] == list(prev_redet["expected_crop_ids"])
            )
            crops_intact = False
            if inventory_matches:
                crops_intact = True
                for c in prev_crops:
                    try:
                        disp_p = _assert_within_subtree(out_root / str(c["display_crop"]), display_dir)
                        ctc_p = _assert_within_subtree(out_root / str(c["ctc_crop"]), ctc_dir)
                    except (KeyError, ValueError):
                        crops_intact = False
                        break
                    disp_decl = c.get("display_sha256")
                    ctc_decl = c.get("ctc_sha256")
                    if (
                        not _is_valid_sha256(disp_decl)
                        or not _is_valid_sha256(ctc_decl)
                        or not disp_p.is_file()
                        or not ctc_p.is_file()
                        or sha256_file(disp_p) != disp_decl
                        or sha256_file(ctc_p) != ctc_decl
                    ):
                        crops_intact = False
                        break

            if (
                prev_src["cache_key"] == expected_cache_key
                and prev_norm.get("source_sha256") == src["source_sha256"]
                and prev_norm.get("oriented_sha256") == disk_oriented_sha
                and crops_intact
            ):
                reused_cache = True
                norm_info = prev_norm
                cache_key = expected_cache_key
                counts["reused_from_cache"] += 1
                source_crops = prev_crops
                redet_summary = prev_redet
                for c in source_crops:
                    crop_quality_rows.append(
                        {
                            **base_identity,
                            "oriented_sha256": norm_info["oriented_sha256"],
                            "rotation_correction_cw_degrees": cw_deg,
                            "crop_id": c["crop_id"],
                            "stage": "post_rotation_redetection",
                            "resolution_category": c.get("resolution_category"),
                            "orientation_flag": c.get("orientation_flag"),
                            "review_required": bool(c.get("review_required", False)),
                            "overlap_severity": c.get("overlap_severity"),
                            "eligible_for_training": not bool(c.get("review_required", False)),
                            "exclusion_reason": "major_core_overlap" if c.get("review_required") else None,
                        }
                    )
            else:
                cache_invalidated_reason = "cache_key_or_artifact_hash_changed"
                counts["cache_invalidated_rebuilt"] += 1

        if not reused_cache:
            norm_info = normalize_source_image(
                Path(src["source_path"]),
                derived_png,
                expected_source_sha256=src["source_sha256"],
                cw_degrees=cw_deg,
                source_id=sid,
            )
            cache_key = compute_stage_cache_key(
                source_sha256=norm_info["source_sha256"],
                oriented_sha256=norm_info["oriented_sha256"],
                rotation_correction_cw_degrees=cw_deg,
                screening_schema_version=sc["schema_version"],
                prompt_sha256=effective_prompt_sha,
                detector_signature=det_sig,
                identity_signature=id_sig,
            )
            # Clean any stale crop files for this source_id without glob metacharacter interpolation
            prefix = f"{sid}__line"
            for owned_dir in (display_dir, ctc_dir):
                for old_f in list(owned_dir.iterdir()):
                    if old_f.is_file() and old_f.name.startswith(prefix) and old_f.name.endswith(".png"):
                        _assert_within_subtree(old_f, owned_dir).unlink()

            # RE-RUN unchanged YOLO detector + line_crops.process on corrected pixels
            with Image.open(derived_png) as im_oriented:
                oriented_rgb = im_oriented.convert("RGB")
                raw_dets = evaluator.detect_rgb(oriented_rgb)
                ev = evaluate_detections_for_photo(oriented_rgb, raw_dets, rectify_crops=False)

                valid_raw = [d for d in raw_dets if len(d.get("points", [])) == 4]
                processed = (
                    process_lines(valid_raw, oriented_rgb.width, oriented_rgb.height)
                    if valid_raw
                    else {"crops": [], "decisions": [], "conflicts": [], "raw_count": 0, "processed_count": 0}
                )
                line_processing_records.append({"source_id": sid, "oriented_sha256": norm_info["oriented_sha256"], **processed})

                ev_by_id = {r["crop_id"]: r for r in ev["crop_records"]}
                source_crops = []
                line_idx = 0
                for item in processed["crops"]:
                    ev_rec = ev_by_id.get(item["id"], {})
                    res_cat = ev_rec.get("category", "too_small")
                    keep_for_canvas = (res_cat == "accepted") or (pack_borderline and res_cat == "borderline")
                    is_vert = bool(int(item["orientation_flag"]) == 1)
                    ori_flag = 1 if is_vert else 0

                    # Map oriented polygons back to immutable EXIF-upright source coordinate frame
                    src_core_poly = map_oriented_to_source_points(
                        item["core"],
                        norm_info["exif_upright_width"],
                        norm_info["exif_upright_height"],
                        cw_deg,
                    )
                    src_crop_poly = map_oriented_to_source_points(
                        item["crop_polygon"],
                        norm_info["exif_upright_width"],
                        norm_info["exif_upright_height"],
                        cw_deg,
                    )

                    if not keep_for_canvas:
                        crop_quality_rows.append(
                            {
                                **base_identity,
                                "oriented_sha256": norm_info["oriented_sha256"],
                                "rotation_correction_cw_degrees": cw_deg,
                                "crop_id": f"{sid}__{item['id']}",
                                "stage": "post_rotation_redetection",
                                "resolution_category": res_cat,
                                "orientation_flag": ori_flag,
                                "eligible_for_training": False,
                                "exclusion_reason": f"resolution_{res_cat}",
                            }
                        )
                        continue

                    line_idx += 1
                    crop_id = f"{sid}__line{line_idx:02d}"
                    display_rel = f"crops_display/{crop_id}.png"
                    ctc_rel = f"crops_ctc/{crop_id}.png"

                    # Display crop: upright for VLM contact sheets (vertical column stays upright)
                    disp_path = _assert_within_subtree(out_root / display_rel, display_dir)
                    disp_im = _extract_upright_display_crop(oriented_rgb, item["crop_polygon"], is_vert)
                    disp_im.save(disp_path, format="PNG", compress_level=3)
                    display_sha = sha256_file(disp_path)

                    # CTC crop: `rectify` reads along reading axis (applies single CCW step for flag1)
                    ctc_path = _assert_within_subtree(out_root / ctc_rel, ctc_dir)
                    strip_im = rectify(oriented_rgb, item["crop_polygon"])
                    ctc_im, ctc_meta = recognition_input(strip_im)
                    ctc_im.save(ctc_path, format="PNG", compress_level=3)
                    ctc_sha = sha256_file(ctc_path)

                    crop_rec = {
                        **base_identity,
                        "crop_id": crop_id,
                        "source_menu": sid,
                        "source_image": Path(src["source_path"]).name,
                        "oriented_image_rel": f"oriented_sources/{sid}.png",
                        "oriented_sha256": norm_info["oriented_sha256"],
                        "rotation_correction_cw_degrees": cw_deg,
                        "cache_key": cache_key,
                        "detector_class": item["label"],
                        "confidence": round(float(item["confidence"]), 4),
                        "is_vertical": is_vert,
                        "orientation_flag": ori_flag,
                        "display_crop": display_rel,
                        "display_sha256": display_sha,
                        "ctc_crop": ctc_rel,
                        "ctc_sha256": ctc_sha,
                        "display_size": [disp_im.width, disp_im.height],
                        "ctc_size": [ctc_im.width, ctc_im.height],
                        "resolution_category": res_cat,
                        "core_short_px": ev_rec.get("core_short_px"),
                        "core_long_px": ev_rec.get("core_long_px"),
                        "obb_polygon": item["core"],
                        "padded_polygon": item["crop_polygon"],
                        "source_frame_core_polygon": src_core_poly,
                        "source_frame_crop_polygon": src_crop_poly,
                        "source_ids": item["source_ids"],
                        "padding_scale": round(float(item["padding_scale"]), 4),
                        "review_required": bool(item.get("review_required", False)),
                        "legacy_review_required": bool(item.get("legacy_review_required", False)),
                        "overlap_severity": item.get("overlap_severity", "clear"),
                        "minor_overlap_allowed": bool(item.get("minor_overlap_allowed", False)),
                        "minor_overlap_policy_version": item.get("minor_overlap_policy_version"),
                        "overlap_source_ids": item.get("overlap_source_ids", []),
                        **ctc_meta,
                    }
                    source_crops.append(crop_rec)
                    crop_quality_rows.append(
                        {
                            **base_identity,
                            "oriented_sha256": norm_info["oriented_sha256"],
                            "rotation_correction_cw_degrees": cw_deg,
                            "crop_id": crop_id,
                            "stage": "post_rotation_redetection",
                            "resolution_category": res_cat,
                            "orientation_flag": ori_flag,
                            "review_required": crop_rec["review_required"],
                            "overlap_severity": crop_rec["overlap_severity"],
                            "eligible_for_training": not crop_rec["review_required"],
                            "exclusion_reason": "major_core_overlap" if crop_rec["review_required"] else None,
                        }
                    )

            redet_summary = {
                "photo_accepted_after_redetection": bool(ev["photo_accepted"]),
                "decision_reason": ev["decision_reason"],
                "raw_detection_count": ev["raw_detection_count"],
                "processed_line_count": ev["processed_line_count"],
                "counts": ev["counts"],
                "exported_crop_count": len(source_crops),
                "expected_crop_ids": [c["crop_id"] for c in source_crops],
            }

        counts["approved_redetected"] += 1
        for c in source_crops:
            all_crops.append(c)
            counts["eligible_crops_total"] += 1
            if c["orientation_flag"] == 1:
                counts["vertical_crops_total"] += 1
            else:
                counts["horizontal_crops_total"] += 1

        source_entries.append(
            {
                **base_identity,
                "screening": sc,
                "normalization": norm_info,
                "cache_key": cache_key,
                "reused_cache": reused_cache,
                "cache_invalidated_reason": cache_invalidated_reason,
                "redetection": redet_summary,
                "first_round_provisional_preserved": provisional_first_round is not None,
                "first_round_detections_provisional": provisional_first_round,
            }
        )
        source_quality_rows.append(
            {
                **base_identity,
                "oriented_sha256": norm_info["oriented_sha256"],
                "page_decision": sc["page_decision"],
                "effective_decision": sc["effective_decision"],
                "effective_action": sc["effective_action"],
                "effective_reason": sc["effective_reason"],
                "rotation_state": sc["rotation_state"],
                "rotation_correction_cw_degrees": cw_deg,
                "rotation_confidence": sc["rotation_confidence"],
                "eligible_for_crop_labeling": True,
                "exported_crop_count": len(source_crops),
            }
        )

    # Write crops_manifest.json, line_processing.json, source_quality.jsonl, crop_quality.jsonl, orientation_manifest.json
    crops_manifest = {
        "schema_version": NORMALIZATION_SCHEMA_VERSION,
        "screening_schema_version": SCREENING_SCHEMA_VERSION,
        "generated_at_utc": _utc_now(),
        "detector_signature": det_sig,
        "total_crops": len(all_crops),
        "crops": all_crops,
    }
    write_json_atomic(out_root / "crops_manifest.json", crops_manifest)
    write_json_atomic(out_root / "line_processing.json", {"sources": line_processing_records})

    sq_path = out_root / "source_quality.jsonl"
    sq_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in source_quality_rows),
        encoding="utf-8",
    )
    cq_path = out_root / "crop_quality.jsonl"
    cq_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in crop_quality_rows),
        encoding="utf-8",
    )

    # Pack contact-sheet canvases from regenerated crops (or write empty canvas manifest when 0 eligible crops)
    if all_crops:
        canvas_manifest = pack_canvases(
            all_crops,
            out_root,
            items_per_canvas=items_per_canvas,
            separate_vertical=separate_vertical,
            include_hints=False,
        )
    else:
        canvas_manifest = {
            "total_crops": 0,
            "total_canvases": 0,
            "items_per_canvas": items_per_canvas,
            "separate_vertical": separate_vertical,
            "canvases": [],
        }
        write_json_atomic(out_root / "canvas_manifest.json", canvas_manifest)

    orientation_manifest = {
        "schema_version": NORMALIZATION_SCHEMA_VERSION,
        "screening_schema_version": SCREENING_SCHEMA_VERSION,
        "prompt_sha256": prompt_info["prompt_sha256"],
        "confidence_threshold": float(confidence_threshold),
        "generated_at_utc": _utc_now(),
        "detector_signature": det_sig,
        "counts": counts,
        "canvas_summary": {
            "total_crops": canvas_manifest["total_crops"],
            "total_canvases": canvas_manifest["total_canvases"],
        },
        "sources": source_entries,
    }
    write_json_atomic(existing_manifest_path, orientation_manifest)
    return orientation_manifest
