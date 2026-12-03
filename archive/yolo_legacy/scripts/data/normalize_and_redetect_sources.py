"""Thin CLI entry point for rotation-aware source-page screening, lossless orientation
normalization, and YOLO11n-OBB re-detection before crop VLM transcription.

Consumes Retty/Tabelog collection manifests (`manifest.json` with `accepted_items` or
explicit JSON/JSONL source manifests) plus VLM `screening_decisions.jsonl` conforming to
`source_page_screening_v2_rotation_aware`, then delegates to
`archive.yolo_legacy.src.data.yolo_redetection.run_orientation_normalization_and_redetection`.

Does NOT call any paid VLM API or mutate original source files.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from archive.yolo_legacy.src.data.yolo_redetection import run_orientation_normalization_and_redetection
from src.data.source_page_screening import (
    DEFAULT_ROTATION_CONFIDENCE_THRESHOLD,
    build_page_screening_prompt,
    load_page_screening_jsonl,
)
from archive.yolo_legacy.src.data.tabelog_quality import (
    CONFIDENCE_DEFAULT,
    DEFAULT_YOLO_WEIGHTS,
    EXPECTED_YOLO_SHA_PREFIX,
    YoloMenuQualityEvaluator,
)


def load_source_records_from_manifest(
    manifest_path: Path,
    *,
    dataset_root: Path | None = None,
    include_non_qualifying: bool = False,
) -> list[dict[str, Any]]:
    """Load standardized source_records from a Retty/Tabelog `manifest.json` or JSONL source list."""
    mp = Path(manifest_path).resolve()
    if not mp.is_file():
        raise FileNotFoundError(f"Source manifest not found: {mp}")
    base_dir = Path(dataset_root).resolve() if dataset_root is not None else mp.parent

    if mp.suffix.lower() == ".jsonl":
        raw_items = [
            json.loads(line)
            for line in mp.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        collection_name = mp.parent.name
        provider_default = None
    else:
        data = json.loads(mp.read_text(encoding="utf-8"))
        if isinstance(data, list):
            raw_items = data
            collection_name = mp.parent.name
            provider_default = None
        elif isinstance(data, dict):
            collection_name = str(data.get("collection_name") or mp.parent.name)
            provider_default = data.get("provider")
            if "accepted_items" in data:
                raw_items = list(data.get("accepted_items") or [])
                if include_non_qualifying:
                    raw_items.extend(list(data.get("non_qualifying_items") or []))
            elif "sources" in data:
                raw_items = list(data["sources"])
            else:
                raise ValueError(
                    f"Unsupported manifest structure in {mp}; expected 'accepted_items', 'sources', or list"
                )
        else:
            raise ValueError(f"Unsupported JSON root in {mp}: {type(data).__name__}")

    records: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_items):
        if "source_path" in item and item["source_path"]:
            src_path = Path(item["source_path"])
            if not src_path.is_absolute():
                src_path = (base_dir / src_path).resolve()
        elif "image_rel" in item and item["image_rel"]:
            src_path = (base_dir / str(item["image_rel"])).resolve()
        elif "saved_image_relpath" in item and item["saved_image_relpath"]:
            src_path = (base_dir / str(item["saved_image_relpath"])).resolve()
        else:
            raise ValueError(f"Manifest entry #{idx} missing 'source_path' / 'image_rel' / 'saved_image_relpath'")

        sid = str(
            item.get("source_id")
            or item.get("namespaced_id")
            or item.get("photo_id")
            or item.get("restaurant_id")
            or src_path.stem
        ).replace("/", "__")

        try:
            repo_rel = src_path.relative_to(ROOT).as_posix()
        except ValueError:
            repo_rel = None

        records.append(
            {
                "source_id": sid,
                "source_path": str(src_path),
                "source_sha256": item.get("source_sha256") or item.get("sha256"),
                "provider": item.get("provider") or provider_default,
                "collection_name": item.get("collection_name") or collection_name,
                "batch_id": item.get("batch_id"),
                "restaurant_id": item.get("restaurant_id"),
                "photo_id": item.get("photo_id"),
                "namespaced_id": item.get("namespaced_id"),
                "split": item.get("split"),
                "source_repo_rel": item.get("source_repo_rel") or repo_rel,
                "first_round_detections": item.get("first_round_detections") or item.get("crop_records"),
            }
        )
    return records


def cmd_emit_prompt(args: argparse.Namespace) -> int:
    info = build_page_screening_prompt(confidence_threshold=args.confidence_threshold)
    if args.out:
        out_path = Path(args.out).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(info["prompt_text"], encoding="utf-8")
        meta = {k: v for k, v in info.items() if k != "prompt_text"}
        meta["prompt_file"] = str(out_path)
        print(json.dumps(meta, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


def cmd_validate_screening(args: argparse.Namespace) -> int:
    sources = load_source_records_from_manifest(
        Path(args.collection_manifest),
        dataset_root=Path(args.dataset_root) if args.dataset_root else None,
        include_non_qualifying=bool(args.include_non_qualifying),
    )
    screening = load_page_screening_jsonl(
        Path(args.screening_jsonl),
        confidence_threshold=args.confidence_threshold,
    )
    src_ids = {s["source_id"] for s in sources}
    sc_ids = {s["source_id"] for s in screening}
    summary = {
        "total_sources": len(sources),
        "total_screening_records": len(screening),
        "missing_screening_ids": sorted(src_ids - sc_ids),
        "unknown_screening_ids": sorted(sc_ids - src_ids),
        "eligible_for_redetection": sum(1 for s in screening if s["eligible_for_redetection"]),
        "rotated_nonzero": sum(
            1
            for s in screening
            if s["eligible_for_redetection"] and s["applied_rotation_cw_degrees"] != 0
        ),
        "routed_to_review": sum(1 for s in screening if s["effective_action"] == "review"),
        "rejected_non_menu": sum(1 for s in screening if s["effective_action"] == "reject_non_menu"),
        "rejected_severe_distortion": sum(
            1 for s in screening if s["effective_action"] == "reject_severe_distortion"
        ),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary["missing_screening_ids"] or summary["unknown_screening_ids"]:
        return 2
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    sources = load_source_records_from_manifest(
        Path(args.collection_manifest),
        dataset_root=Path(args.dataset_root) if args.dataset_root else None,
        include_non_qualifying=bool(args.include_non_qualifying),
    )
    screening = load_page_screening_jsonl(
        Path(args.screening_jsonl),
        confidence_threshold=args.confidence_threshold,
    )
    evaluator = YoloMenuQualityEvaluator(
        weights_path=Path(args.weights),
        expected_sha_prefix=None if args.allow_custom_weights else EXPECTED_YOLO_SHA_PREFIX,
        confidence=float(args.yolo_conf),
        imgsz=int(args.imgsz),
        device=args.device,
    )
    manifest = run_orientation_normalization_and_redetection(
        source_records=sources,
        screening_records=screening,
        evaluator=evaluator,
        output_dir=Path(args.output),
        confidence_threshold=float(args.confidence_threshold),
        items_per_canvas=int(args.items_per_canvas),
        separate_vertical=not bool(args.mixed_orientation),
        pack_borderline=bool(args.pack_borderline),
    )
    print(
        json.dumps(
            {
                "output_dir": str(Path(args.output).resolve()),
                "schema_version": manifest["schema_version"],
                "counts": manifest["counts"],
                "canvas_summary": manifest["canvas_summary"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Rotation-aware source-page screening, lossless orientation normalization, and YOLO re-detection."
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_prompt = sub.add_parser("emit-prompt", help="Emit canonical source_page_screening_v2_rotation_aware VLM prompt.")
    p_prompt.add_argument("--confidence-threshold", type=float, default=DEFAULT_ROTATION_CONFIDENCE_THRESHOLD)
    p_prompt.add_argument("--out", type=str, default=None, help="Optional file path to write prompt text.")
    p_prompt.set_defaults(func=cmd_emit_prompt)

    p_val = sub.add_parser("validate-screening", help="Dry-run validate screening JSONL against source manifest.")
    p_val.add_argument("--collection-manifest", required=True, help="Path to collection manifest.json or sources.jsonl")
    p_val.add_argument("--dataset-root", default=None, help="Optional root directory for resolving relative image paths")
    p_val.add_argument("--screening-jsonl", required=True, help="Path to VLM screening_decisions.jsonl")
    p_val.add_argument("--confidence-threshold", type=float, default=DEFAULT_ROTATION_CONFIDENCE_THRESHOLD)
    p_val.add_argument("--include-non-qualifying", action="store_true")
    p_val.set_defaults(func=cmd_validate_screening)

    p_run = sub.add_parser("run", help="Normalize confirmed orientations, re-run YOLO11n-OBB, and rebuild crops/canvases.")
    p_run.add_argument("--collection-manifest", required=True, help="Path to collection manifest.json or sources.jsonl")
    p_run.add_argument("--dataset-root", default=None, help="Optional root directory for resolving relative image paths")
    p_run.add_argument("--screening-jsonl", required=True, help="Path to VLM screening_decisions.jsonl")
    p_run.add_argument("--output", required=True, help="Output directory for oriented_sources, crops, canvases, manifests")
    p_run.add_argument("--weights", default=str(DEFAULT_YOLO_WEIGHTS), help="YOLO11n-OBB checkpoint path")
    p_run.add_argument("--allow-custom-weights", action="store_true", help="Skip default V5 SHA prefix check")
    p_run.add_argument("--yolo-conf", type=float, default=CONFIDENCE_DEFAULT)
    p_run.add_argument("--imgsz", type=int, default=1024)
    p_run.add_argument("--device", default=None)
    p_run.add_argument("--confidence-threshold", type=float, default=DEFAULT_ROTATION_CONFIDENCE_THRESHOLD)
    p_run.add_argument("--items-per-canvas", type=int, default=25)
    p_run.add_argument("--mixed-orientation", action="store_true")
    p_run.add_argument("--pack-borderline", action="store_true")
    p_run.add_argument("--include-non-qualifying", action="store_true")
    p_run.set_defaults(func=cmd_run)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
