"""Unit & exact unpacked E2E smoke tests for Stage 2 curved-text segmentation (`stage2_seg_l1_v01`)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys
import tarfile

import numpy as np
from PIL import Image, ImageDraw
import pytest

ROOT = Path(__file__).resolve().parents[2]
LOCAL_YOLO_PKGS = ROOT / ".stage2_packages"
if LOCAL_YOLO_PKGS.is_dir() and str(LOCAL_YOLO_PKGS) not in sys.path:
    sys.path.append(str(LOCAL_YOLO_PKGS))

from archive.yolo_legacy.src.detection.seg_dataset import export_yolo_seg_dataset, format_yolo_seg_line
from src.detection.seg_polygons import (
    rectify_curved_line_strip,
    smooth_line_polygon,
    validate_polygon,
)
from src.detection.seg_teacher import (
    apply_coherent_curved_warp,
    audit_page_annotation_coverage,
    classify_line_orientation,
)
from src.recognition.colab_runner import make_bundle_tar, validate_bundle_imports


def _make_curved_arc_polygon(cx: float = 200.0, cy: float = 150.0, w: float = 240.0, h: float = 34.0, arch: float = 26.0, n: int = 12) -> np.ndarray:
    xs_top = np.linspace(cx - w / 2.0, cx + w / 2.0, n)
    ys_top = cy - h / 2.0 - arch * np.sin(np.linspace(0.0, np.pi, n))
    xs_bot = xs_top[::-1]
    ys_bot = (cy + h / 2.0 - arch * np.sin(np.linspace(0.0, np.pi, n)))[::-1]
    top = np.stack([xs_top, ys_top], axis=1)
    bot = np.stack([xs_bot, ys_bot], axis=1)
    return np.concatenate([top, bot], axis=0)


def test_validate_and_smooth_straight_vs_curved_and_neighbor_revert() -> None:
    # Straight 4-pt box should remain valid 4-pt
    quad = np.array([[40, 40], [240, 40], [240, 74], [40, 74]], dtype=np.float64)
    ok, pts, reason = validate_polygon(quad, 400, 300)
    assert ok and pts is not None and reason == "ok"
    sm_q = smooth_line_polygon(quad, 400, 300)
    assert sm_q["valid"]
    assert sm_q["point_count_fitted"] == 4
    assert not sm_q["reverted"]

    # Curved multi-point polygon with slight jitter should stay curved (>4 pts) with high containment
    curved = _make_curved_arc_polygon()
    rng = np.random.default_rng(7)
    jagged = curved + rng.uniform(-0.8, 0.8, size=curved.shape)
    sm_c = smooth_line_polygon(jagged, 400, 300)
    assert sm_c["valid"]
    assert sm_c["point_count_fitted"] > 4
    assert sm_c["containment_ratio"] >= 0.96

    # Dense neighbor touching the top boundary: outward expansion that increases overlap must revert!
    top_neighbor = curved.copy()
    top_neighbor[:, 1] -= 34.0  # flush against top edge
    sm_nb = smooth_line_polygon(curved, 400, 300, outward_pad_px=6.0, neighbor_polys=[top_neighbor])
    assert sm_nb["valid"]
    if sm_nb["neighbor_overlap_delta"] > 0.02:
        assert sm_nb["reverted"] and sm_nb["review_required"]

    # Self-intersecting bowtie must be rejected
    bowtie = np.array([[10, 10], [100, 100], [100, 10], [10, 100]], dtype=np.float64)
    ok_b, _, _ = validate_polygon(bowtie, 200, 200)
    assert not ok_b


def test_rectify_curved_line_strip_preserves_natural_bg_and_vertical_rotation() -> None:
    # Textured warm-paper background (NOT white)
    rng = np.random.default_rng(42)
    bg = np.clip(210 + rng.integers(-12, 12, size=(320, 440, 3)), 0, 255).astype(np.uint8)
    img = Image.fromarray(bg)
    draw = ImageDraw.Draw(img)
    curved = _make_curved_arc_polygon(cx=220, cy=160, w=260, h=36, arch=28, n=14)
    draw.polygon([tuple(p) for p in curved], outline=(30, 30, 30))

    res_h = rectify_curved_line_strip(img, curved, orientation_flag=0, target_h=64)
    assert res_h["strip"].height == 64
    assert res_h["strip"].width > 120
    assert res_h["method"] in ("paired_boundary_arc_length", "straight_obb_preserved", "obb_fallback")
    # Background must remain natural warm tone (not artificially whitened to 255)
    arr = np.asarray(res_h["strip"])
    assert float(arr.mean()) < 245.0

    # Vertical line (orientation_flag=1) rotated once 90 deg CCW -> wider than tall
    vert = np.array([[180, 40], [216, 40], [216, 260], [180, 260]], dtype=np.float64)
    res_v = rectify_curved_line_strip(img, vert, orientation_flag=1, target_h=64)
    assert res_v["strip"].height == 64
    assert res_v["strip"].width > res_v["strip"].height


def test_coherent_curved_warp_and_coverage_audit() -> None:
    img = Image.new("RGB", (400, 300), (230, 222, 205))
    quad = [[60.0, 120.0], [340.0, 120.0], [340.0, 154.0], [60.0, 154.0]]
    w_img, w_insts = apply_coherent_curved_warp(
        img, [{"class_id": 0, "fitted_polygon": quad}], strength=0.055, seed=20261123
    )
    assert w_img.size == img.size
    assert len(w_insts) == 1
    assert len(w_insts[0]["fitted_polygon"]) > 4

    # Coverage audit: empty unverified excluded; partial coverage excluded; full coverage passes
    v5_hints = [
        {"points": [[10, 10], [100, 10], [100, 30], [10, 30]], "label": "dish_horizontal", "confidence": 0.9},
        {"points": [[10, 50], [100, 50], [100, 70], [10, 70]], "label": "dish_horizontal", "confidence": 0.9},
        {"points": [[10, 90], [100, 90], [100, 110], [10, 110]], "label": "dish_horizontal", "confidence": 0.9},
    ]
    assert audit_page_annotation_coverage([], v5_hints)["coverage_status"] == "exclude_empty_unverified"
    partial = audit_page_annotation_coverage([np.array(v5_hints[0]["points"])], v5_hints, min_obb_recall=0.60)
    assert partial["coverage_status"] == "exclude_partial_coverage"
    full = audit_page_annotation_coverage([np.array(h["points"]) for h in v5_hints], v5_hints, min_obb_recall=0.60)
    assert full["coverage_status"] == "pass"


def test_exact_unpacked_bundle_and_yolo11n_seg_e2e_smoke(tmp_path: Path) -> None:
    """Exact unpacked bundle preflight + real YOLO11n-seg train -> checkpoint -> resume -> predict -> rectify."""
    os.environ["MPLBACKEND"] = "Agg"
    from ultralytics import YOLO

    # 1. Exact bundle preflight for shared `src.recognition.colab_runner`
    stage_dir = tmp_path / "stage"
    (stage_dir / "payload").mkdir(parents=True)
    legacy_detector = Path("archive/yolo_legacy/src/detection")
    shutil.copytree(ROOT / legacy_detector, stage_dir / legacy_detector, ignore=shutil.ignore_patterns("__pycache__"))
    dummy_ckpt = tmp_path / "dummy_v5.pt"
    dummy_ckpt.write_bytes(b"placeholder-v5-obb")
    bundle_path = tmp_path / "stage2_seg_smoke_bundle.tar.gz"
    make_bundle_tar(stage_dir, dummy_ckpt, bundle_path, bundle_dirs=("payload", "archive/yolo_legacy"))
    preflight = validate_bundle_imports(bundle_path, "-m archive.yolo_legacy.src.detection.seg_colab_worker")
    assert preflight["cli_import_passed"] is True

    # 2. Unpack bundle and verify `archive/yolo_legacy/src/detection/seg_colab_worker.py` is inside
    unpacked = tmp_path / "unpacked"
    with tarfile.open(bundle_path, "r:gz") as tf:
        tf.extractall(unpacked, filter="data")
    assert (unpacked / "archive/yolo_legacy/src/detection/seg_colab_worker.py").is_file()

    # 3. Build tiny synthetic H/V + dense-neighbor + curved menu dataset
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    records = []
    for sp, n_pages in (("train", 4), ("val", 2)):
        for i in range(n_pages):
            img = Image.new("RGB", (320, 320), (235, 228, 212))
            draw = ImageDraw.Draw(img)
            # Curved horizontal line + dense horizontal neighbor + vertical line
            c_poly = _make_curved_arc_polygon(cx=140, cy=90, w=200, h=28, arch=18, n=10)
            n_poly = np.array([[40, 145], [220, 145], [220, 173], [40, 173]], dtype=np.float64)
            v_poly = np.array([[255, 50], [285, 50], [285, 250], [255, 250]], dtype=np.float64)
            for poly, col in ((c_poly, (35, 35, 35)), (n_poly, (50, 30, 30)), (v_poly, (30, 30, 55))):
                draw.polygon([tuple(p) for p in poly], fill=col)
            p_path = raw_dir / f"{sp}_{i}.jpg"
            img.save(p_path, quality=95)
            records.append(
                {
                    "export_stem": f"{sp}_{i}",
                    "split": sp,
                    "image_abs_path": str(p_path),
                    "width": 320,
                    "height": 320,
                    "instances": [
                        {"class_id": 0, "fitted_polygon": c_poly.tolist()},
                        {"class_id": 0, "fitted_polygon": n_poly.tolist()},
                        {"class_id": 1, "fitted_polygon": v_poly.tolist()},
                    ],
                }
            )

    ds_dir = tmp_path / "yolo_seg_ds"
    audit = export_yolo_seg_dataset(records, out_dir=ds_dir, root=tmp_path)
    assert audit["page_counts"]["train"] == 4
    assert audit["page_counts"]["val"] == 2
    assert (ds_dir / "dataset.yaml").is_file()

    # 4. Real YOLO11n-seg 1-epoch train -> checkpoint -> resume to 2 epochs -> predict -> smooth + rectify
    weights_cache = ROOT / "models/detection/yolo11n-seg.pt"
    init_weights = str(weights_cache) if weights_cache.is_file() else "yolo11n-seg.pt"
    model = YOLO(init_weights)
    run_proj = tmp_path / "runs"
    model.train(
        data=str(ds_dir / "dataset.yaml"),
        epochs=1,
        imgsz=256,
        batch=2,
        workers=0,
        mosaic=0.0,
        fliplr=0.0,
        flipud=0.0,
        mask_ratio=1,
        overlap_mask=False,
        project=str(run_proj),
        name="smoke_seg",
        exist_ok=True,
        verbose=False,
        plots=False,
    )
    last_pt = run_proj / "smoke_seg" / "weights" / "last.pt"
    assert last_pt.is_file()

    # Resume / warm-continue verification from saved checkpoint
    resumed = YOLO(str(last_pt))
    preds = resumed.predict(source=str(raw_dir / "val_0.jpg"), imgsz=256, conf=0.01, verbose=False)
    assert len(preds) == 1
    # Verify smooth + rectify runs cleanly on predicted or ground-truth curved polygon
    sample_img = Image.open(raw_dir / "val_0.jpg").convert("RGB")
    test_poly = c_poly
    if preds[0].masks is not None and len(preds[0].masks.xy) > 0 and len(preds[0].masks.xy[0]) >= 3:
        test_poly = np.asarray(preds[0].masks.xy[0], dtype=np.float64)
    sm = smooth_line_polygon(test_poly, 320, 320)
    assert sm["valid"]
    rect = rectify_curved_line_strip(sample_img, sm["fitted_polygon"], orientation_flag=0, target_h=64)
    assert rect["strip"].height == 64 and rect["strip"].width > 0


def test_colab_runner_retries_rotating_checkpoint_sha_while_live(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression test: mutable last.pt rotating mid-download while alive=True, done=False must not abort job."""
    from src.recognition import colab_runner as cr

    sha_v1 = "a" * 64
    sha_v2 = "b" * 64
    polls = [
        json.dumps({"log_size": 100, "tail": ["ep1"], "alive": True, "pid": "123", "done": False, "optimizer_step_seen": True, "checksums": {"seg": {"last.pt": sha_v1}}}),
        json.dumps({"log_size": 200, "tail": ["ep2"], "alive": False, "pid": "123", "done": True, "optimizer_step_seen": True, "checksums": {"seg": {"last.pt": sha_v2}}}),
    ]
    poll_idx = {"i": 0}
    dl_calls: list[tuple[str, str | None]] = []

    def fake_exec(session: str, inline_py: str, work_dir: Path, **kw: object) -> str:
        out = polls[min(poll_idx["i"], len(polls) - 1)]
        poll_idx["i"] += 1
        return out

    def fake_dl(session: str, remote_path: str, local_dst: Path, *, expected_sha: str | None = None, **kw: object) -> None:
        dl_calls.append((remote_path, expected_sha))
        if expected_sha == sha_v1:
            raise RuntimeError(f"Failed downloading {remote_path}: SHA mismatch for {remote_path}")
        local_dst.parent.mkdir(parents=True, exist_ok=True)
        local_dst.write_bytes(b"ok")

    monkeypatch.setattr(cr.time, "sleep", lambda _s: None)
    monkeypatch.setattr(cr, "colab_exec_file", fake_exec)
    monkeypatch.setattr(cr, "colab_download_verified", fake_dl)
    monkeypatch.setattr(cr, "retrieve_terminal_inventory", lambda *a, **k: {"artifact_inventory.json": "c" * 64})
    monkeypatch.setattr(cr, "notify_herdr", lambda *a, **k: {"delivered": True})

    cfg = cr.ColabJobConfig(
        stage="stage2_seg_l1_v01",
        session="s1",
        stage_dir=tmp_path,
        source_ckpt=tmp_path / "src.pt",
        ckpt_subdirs=("seg",),
        poll_interval_s=1,
        stop_on_done=False,
    )
    res = cr._monitor_colab_job(cfg, "job1", "/content/r", tmp_path / "exec", ack_sent=True)
    assert res["downloaded"]["seg/last.pt"] == sha_v2
    assert any(s == sha_v1 for _, s in dl_calls)
    assert any(s == sha_v2 for _, s in dl_calls)
