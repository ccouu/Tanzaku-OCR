"""Stage 2 Segmentation Teacher Adapter (PP-OCRv5_server_det polygon/DB contours),
Full-Page Coverage Audit, and Coherent Train-Only Curved Warp Augmentation.

Contract (`docs/stage2_detection/seg_l1_v01_curved_text_plan.md`):
  - Default teacher: `PP-OCRv5_server_det` extracting true multi-point polygons (`box_type='poly'`
    or DB probability-map contours — never silently collapsing curved lines to 4-point quads).
  - Preserves raw teacher outputs alongside smoothed validated polygons.
  - Cross-checks teacher proposals against frozen V5 OBB proposals to detect partial coverage;
    excludes partially annotated/unreliable pages from full-page supervised loss and NEVER emits
    empty YOLO labels unless independently verified text-free.
  - Bounded train-only curved warp augmentation transforms image AND polygons coherently.
"""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from PIL import Image

from src.detection.seg_polygons import smooth_line_polygon, split_packed_multiline_polygon, validate_polygon

SEG_CLASSES: dict[int, str] = {0: "dish_horizontal", 1: "dish_vertical"}


class PaddleOCRDetAdapter:
    """Generic reusable PaddleOCR v3 `TextDetection` adapter (supports PP-OCRv5_server_det, PP-OCRv6_small_det, etc.).

    - When `use_official_defaults=True`, passes only `model_name` and `device` (plus optional
      explicit `limit_side_len`/`limit_type`) so the model's released `inference.yml` defaults are
      never silently overridden.
    - When `box_type` is `None`, preserves the model's official `DBPostProcess.box_type` untouched;
      explicitly setting `box_type="poly"` or `box_type="quad"` records the override in provenance.
    """

    def __init__(
        self,
        *,
        model_name: str = "PP-OCRv5_server_det",
        thresh: float | None = None,
        box_thresh: float | None = None,
        unclip_ratio: float | None = None,
        limit_side_len: int | None = None,
        limit_type: str | None = None,
        box_type: str | None = None,
        use_official_defaults: bool = True,
        device: str = "gpu:0",
        anisotropic_multiline_split: bool = False,
        cross_thresh: float = 0.48,
        valley_thresh: float = 0.45,
    ) -> None:
        self.model_name = model_name
        self.thresh = float(thresh) if thresh is not None else None
        self.box_thresh = float(box_thresh) if box_thresh is not None else None
        self.unclip_ratio = float(unclip_ratio) if unclip_ratio is not None else None
        self.limit_side_len = int(limit_side_len) if limit_side_len is not None else None
        self.limit_type = str(limit_type) if limit_type is not None else None
        self.box_type = str(box_type) if box_type is not None else None
        self.use_official_defaults = bool(use_official_defaults)
        self.device = device
        self.anisotropic_multiline_split = bool(anisotropic_multiline_split)
        self.cross_thresh = float(cross_thresh)
        self.valley_thresh = float(valley_thresh)
        self._det: Any = None
        self._api_mode: str = "uninitialized"
        self._resolved_runtime_config: dict[str, Any] = {}
        self._last_prob_map: np.ndarray | None = None
        self._last_orig_shape: tuple[int, int] | None = None

    def _build_init_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"model_name": self.model_name, "device": self.device}
        if not self.use_official_defaults:
            if self.thresh is not None:
                kwargs["thresh"] = self.thresh
            if self.box_thresh is not None:
                kwargs["box_thresh"] = self.box_thresh
            if self.unclip_ratio is not None:
                kwargs["unclip_ratio"] = self.unclip_ratio
        if self.limit_side_len is not None:
            kwargs["limit_side_len"] = self.limit_side_len
        if self.limit_type is not None:
            kwargs["limit_type"] = self.limit_type
        return kwargs

    def _ensure_loaded(self) -> None:
        if self._det is not None:
            return
        try:
            from paddleocr import TextDetection  # type: ignore

            kwargs = self._build_init_kwargs()
            self._det = TextDetection(**kwargs)
            paddlex_pred = getattr(self._det, "paddlex_predictor", None)
            post_op = getattr(paddlex_pred, "post_op", None) if paddlex_pred is not None else None
            if post_op is not None:
                if not self.use_official_defaults:
                    if self.thresh is not None and hasattr(post_op, "thresh"):
                        post_op.thresh = float(self.thresh)
                    if self.box_thresh is not None and hasattr(post_op, "box_thresh"):
                        post_op.box_thresh = float(self.box_thresh)
                    if self.unclip_ratio is not None and hasattr(post_op, "unclip_ratio"):
                        post_op.unclip_ratio = float(self.unclip_ratio)
                if self.box_type is not None and hasattr(post_op, "box_type"):
                    post_op.box_type = self.box_type
                    self._api_mode = f"paddleocr_v3_TextDetection_DBPostProcess_{self.box_type}"
                else:
                    actual_bt = getattr(post_op, "box_type", "unknown")
                    self._api_mode = f"paddleocr_v3_TextDetection_official_default_{actual_bt}"
                if self.anisotropic_multiline_split and paddlex_pred is not None:
                    self._install_prob_map_hook(paddlex_pred, post_op)
            else:
                self._api_mode = "paddleocr_v3_TextDetection_default"
            self._resolved_runtime_config = self.inspect_runtime_config()
        except ImportError as exc:
            raise RuntimeError(
                f"PaddleOCR v3 (TextDetection) is required for {self.model_name}."
            ) from exc

    def _install_prob_map_hook(self, paddlex_pred: Any, post_op: Any) -> None:
        """Transparently capture DBNet's raw `prob_map` right before `DBPostProcess` discards it."""
        orig_post_op = post_op
        adapter_ref = self

        class _ProbMapCapturingPostOp:
            def __call__(self, preds: Any, img_shapes: Any, *args: Any, **kwargs: Any) -> Any:
                try:
                    if preds and len(preds) > 0:
                        pm = np.asarray(preds[0], dtype=np.float32)
                        while pm.ndim > 2:
                            pm = pm[0]
                        adapter_ref._last_prob_map = pm
                    if img_shapes and len(img_shapes) > 0:
                        sh = np.asarray(img_shapes[0]).reshape(-1)
                        if sh.size >= 2:
                            adapter_ref._last_orig_shape = (int(round(float(sh[1]))), int(round(float(sh[0]))))
                except Exception:
                    adapter_ref._last_prob_map = None
                return orig_post_op(preds, img_shapes, *args, **kwargs)

            def __getattr__(self, name: str) -> Any:
                return getattr(orig_post_op, name)

        paddlex_pred.post_op = _ProbMapCapturingPostOp()

    def inspect_runtime_config(self) -> dict[str, Any]:
        """Inspect actual resolved runtime config, pre/post transforms, and weight hashes."""
        import hashlib
        from pathlib import Path

        if self._det is None:
            return {"loaded": False, "model_name": self.model_name}
        p = getattr(self._det, "paddlex_predictor", None)
        post_op = getattr(p, "post_op", None) if p is not None else None
        post_cfg = {}
        if post_op is not None:
            for attr in ("thresh", "box_thresh", "unclip_ratio", "max_candidates", "min_size", "score_mode", "box_type", "use_dilation"):
                if hasattr(post_op, attr):
                    post_cfg[attr] = getattr(post_op, attr)
        pre_cfg: list[dict[str, Any]] = []
        raw_tfs = getattr(p, "pre_tfs", None) or []
        tf_iter = raw_tfs.values() if isinstance(raw_tfs, dict) else raw_tfs
        for tf in tf_iter:
            tname = type(tf).__name__
            entry: dict[str, Any] = {"op": tname}
            for attr in ("limit_side_len", "limit_type", "max_side_limit", "resize_long", "scale", "mean", "std", "order"):
                if hasattr(tf, attr):
                    val = getattr(tf, attr)
                    entry[attr] = val.tolist() if hasattr(val, "tolist") else val
            pre_cfg.append(entry)

        model_dir_val = getattr(p, "_model_dir", None) if p is not None else None
        weight_hashes: dict[str, dict[str, Any]] = {}
        if model_dir_val and Path(model_dir_val).is_dir():
            mdir = Path(model_dir_val)
            for f in sorted(mdir.iterdir()):
                if f.is_file() and f.suffix.lower() in (".yml", ".yaml", ".json", ".pdiparams", ".pdmodel", ".onnx"):
                    h = hashlib.sha256()
                    with f.open("rb") as fh:
                        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                            h.update(chunk)
                    weight_hashes[f.name] = {"bytes": f.stat().st_size, "sha256": h.hexdigest()}
        return {
            "loaded": True,
            "model_name": self.model_name,
            "api_mode": self._api_mode,
            "device": self.device,
            "model_dir": str(model_dir_val) if model_dir_val else None,
            "predictor_limit_side_len": getattr(p, "limit_side_len", None) if p is not None else None,
            "predictor_limit_type": getattr(p, "limit_type", None) if p is not None else None,
            "predictor_max_side_limit": getattr(p, "max_side_limit", None) if p is not None else None,
            "post_op": post_cfg,
            "pre_tfs": pre_cfg,
            "weight_files": weight_hashes,
        }

    def predict_page(self, image_path: str) -> dict[str, Any]:
        """Run detection on a single full menu page and return raw polygons + scores + runtime provenance."""
        self._ensure_loaded()
        self._last_prob_map = None
        self._last_orig_shape = None
        res_list = list(self._det.predict(image_path, batch_size=1))
        polys, scores = [], []
        if res_list:
            r0 = res_list[0]
            data = r0.json.get("res", r0.json) if hasattr(r0, "json") and isinstance(r0.json, dict) else dict(r0)
            polys = data.get("dt_polys") or data.get("polygons") or []
            scores = data.get("dt_scores") or data.get("scores") or [1.0] * len(polys)
        polygons = self.finalize_polygons(
            polys, scores, self._last_prob_map if self.anisotropic_multiline_split else None,
            self._last_orig_shape,
        )
        post_op = self._resolved_runtime_config.get("post_op", {})
        return {
            "teacher_model": self.model_name,
            "api_mode": self._api_mode,
            "box_type": post_op.get("box_type", self.box_type or "unknown"),
            "thresh": post_op.get("thresh", self.thresh),
            "box_thresh": post_op.get("box_thresh", self.box_thresh),
            "unclip_ratio": post_op.get("unclip_ratio", self.unclip_ratio),
            "anisotropic_multiline_split": self.anisotropic_multiline_split,
            **polygons,
        }

    def probability_snapshot(self) -> tuple[np.ndarray, tuple[int, int]]:
        """Return the detector map and the source width and height used by DBNet."""
        if self._last_prob_map is None or self._last_orig_shape is None:
            raise ValueError("PP-OCRv6 did not return a probability map for this image.")
        return self._last_prob_map, self._last_orig_shape

    def finalize_polygons(self, polygons, scores, prob_map, source_size):
        raw_polys, raw_scores = [], []
        split_count = 0
        for polygon, score in zip(polygons, scores):
            points = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
            if len(points) < 3 or not np.all(np.isfinite(points)):
                continue
            parts = [points]
            if prob_map is not None and source_size is not None:
                candidates = split_packed_multiline_polygon(
                    points, prob_map, *source_size,
                    cross_thresh=self.cross_thresh, valley_thresh=self.valley_thresh,
                )
                if len(candidates) > 1:
                    parts = candidates
                    split_count += 1
            raw_polys.extend(part.tolist() for part in parts)
            raw_scores.extend([float(score)] * len(parts))
        return {"raw_polygons": raw_polys, "raw_scores": raw_scores, "anisotropic_splits": split_count}


class PPOCRv5PolygonTeacher(PaddleOCRDetAdapter):
    """Backwards-compatible wrapper around PaddleOCR v3 `PP-OCRv5_server_det` with `box_type='poly'`."""

    def __init__(
        self,
        *,
        model_name: str = "PP-OCRv5_server_det",
        thresh: float = 0.30,
        box_thresh: float = 0.50,
        unclip_ratio: float = 1.30,
        limit_side_len: int = 1536,
        device: str = "gpu:0",
    ) -> None:
        super().__init__(
            model_name=model_name,
            thresh=thresh,
            box_thresh=box_thresh,
            unclip_ratio=unclip_ratio,
            limit_side_len=limit_side_len,
            limit_type="max",
            box_type="poly",
            use_official_defaults=False,
            device=device,
        )


def _poly_bbox(pts: np.ndarray) -> tuple[float, float, float, float]:
    return (float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max()))


def _bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    ua = max(0.0, (a[2] - a[0]) * (a[3] - a[1])) + max(0.0, (b[2] - b[0]) * (b[3] - b[1])) - inter
    return inter / max(ua, 1e-6)


def classify_line_orientation(
    pts: np.ndarray,
    *,
    v5_obb_hints: list[dict[str, Any]] | None = None,
) -> tuple[int, str]:
    """Classify line as 0 (dish_horizontal) or 1 (dish_vertical).

    Uses matched V5 OBB hint when IoU >= 0.40 (critical for short/square/curved lines);
    falls back to PCA major-axis angle when elongated (aspect >= 1.35), else horizontal default.
    """
    bb = _poly_bbox(pts)
    if v5_obb_hints:
        best_iou = 0.0
        best_lbl = None
        for h in v5_obb_hints:
            hpts = np.asarray(h.get("points", []), dtype=np.float64)
            if hpts.ndim == 2 and len(hpts) >= 3:
                iou = _bbox_iou(bb, _poly_bbox(hpts))
                if iou > best_iou:
                    best_iou = iou
                    best_lbl = str(h.get("label", ""))
        if best_iou >= 0.40 and best_lbl in ("dish_horizontal", "dish_vertical"):
            cls_id = 1 if best_lbl == "dish_vertical" else 0
            return cls_id, f"v5_obb_hint(iou={best_iou:.2f})"

    rect = cv2.minAreaRect(pts.astype(np.float32))
    rw, rh = rect[1]
    long_side = max(rw, rh)
    short_side = max(1.0, min(rw, rh))
    if long_side / short_side >= 1.35:
        centered = pts - pts.mean(axis=0)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        major = vt[0]
        angle_deg = abs(math.degrees(math.atan2(major[1], major[0])))
        if 55.0 <= angle_deg <= 125.0:
            return 1, "pca_vertical"
        return 0, "pca_horizontal"
    return 0, "short_default_horizontal"


def audit_page_annotation_coverage(
    teacher_polys: list[np.ndarray],
    v5_obb_hints: list[dict[str, Any]],
    *,
    min_obb_recall: float = 0.60,
) -> dict[str, Any]:
    """Full-page annotation coverage audit before training.

    - Never emits empty labels for unverified pages.
    - Flags pages where teacher missed >40% of high-confidence V5 OBB text lines so
      teacher-missed text is NOT silently treated as background in full-page supervised loss!
    """
    n_teacher = len(teacher_polys)
    high_conf_obb = [d for d in v5_obb_hints if float(d.get("confidence", 0.0)) >= 0.45]
    n_obb = len(high_conf_obb)

    if n_teacher == 0:
        return {
            "coverage_status": "exclude_empty_unverified",
            "teacher_count": 0,
            "v5_obb_high_conf_count": n_obb,
            "v5_obb_matched": 0,
            "v5_obb_recall": 0.0 if n_obb > 0 else None,
        }

    t_boxes = [_poly_bbox(p) for p in teacher_polys]
    matched = 0
    for d in high_conf_obb:
        hpts = np.asarray(d.get("points", []), dtype=np.float64)
        if hpts.ndim != 2 or len(hpts) < 3:
            continue
        hb = _poly_bbox(hpts)
        if any(_bbox_iou(hb, tb) >= 0.25 for tb in t_boxes):
            matched += 1

    obb_recall = (matched / float(n_obb)) if n_obb > 0 else 1.0
    if n_obb >= 3 and obb_recall < min_obb_recall:
        status = "exclude_partial_coverage"
    else:
        status = "pass"

    return {
        "coverage_status": status,
        "teacher_count": n_teacher,
        "v5_obb_high_conf_count": n_obb,
        "v5_obb_matched": matched,
        "v5_obb_recall": round(obb_recall, 4),
    }


def apply_coherent_curved_warp(
    rgb_image: Image.Image,
    instances: list[dict[str, Any]],
    *,
    strength: float = 0.055,
    seed: int = 20261123,
) -> tuple[Image.Image, list[dict[str, Any]]]:
    """Bounded train-only sinusoidal arch/wave warp transforming image AND every polygon coherently.

    Subdivides straight polygon edges before warping so warped envelopes become genuinely curved
    multi-point polygons (8..24 points) matching the exact pixel deformation!
    """
    rng = np.random.default_rng(seed)
    rgb_np = np.asarray(rgb_image.convert("RGB"))
    h, w = rgb_np.shape[:2]

    # Smooth vertical wave dy(x) = amp_y * sin(2*pi*freq*x/w + phase) + subtle quadratic arch
    amp_y = float(rng.uniform(0.025, strength)) * h * float(rng.choice([-1.0, 1.0]))
    arch_y = float(rng.uniform(-0.025, 0.025)) * h
    freq = float(rng.uniform(0.65, 1.35))
    phase = float(rng.uniform(0.0, 2.0 * math.pi))

    def _dy(x_arr: np.ndarray) -> np.ndarray:
        xn = x_arr / max(float(w), 1.0)
        return amp_y * np.sin(2.0 * math.pi * freq * xn + phase) + arch_y * (4.0 * (xn - 0.5) ** 2 - 1.0)

    # Forward map: (x, y) -> (x, y + dy(x)). Therefore inverse remap for dst (x, y_dst) reads src (x, y_dst - dy(x))!
    xs = np.arange(w, dtype=np.float32)[None, :].repeat(h, axis=0)
    ys = np.arange(h, dtype=np.float32)[:, None].repeat(w, axis=1)
    dy_map = _dy(xs.astype(np.float64)).astype(np.float32)
    map_x = xs
    map_y = ys - dy_map

    warped_np = cv2.remap(rgb_np, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    warped_im = Image.fromarray(warped_np)

    warped_instances: list[dict[str, Any]] = []
    for inst in instances:
        pts = np.asarray(inst["fitted_polygon"], dtype=np.float64)
        # Densify edges so straight horizontal segments follow the curve smoothly
        dense = []
        n = len(pts)
        for i in range(n):
            p0, p1 = pts[i], pts[(i + 1) % n]
            edge_len = float(np.linalg.norm(p1 - p0))
            steps = max(1, min(6, int(math.ceil(edge_len / 48.0))))
            for k in range(steps):
                t = k / float(steps)
                dense.append(p0 * (1.0 - t) + p1 * t)
        d_arr = np.asarray(dense, dtype=np.float64)
        d_arr[:, 1] = d_arr[:, 1] + _dy(d_arr[:, 0])
        # Drop instances that warp outside the image bounds
        if d_arr[:, 1].max() < 2.0 or d_arr[:, 1].min() > h - 2.0:
            continue
        sm = smooth_line_polygon(d_arr, w, h, simplify_ratio=0.006, max_disp_px=2.0, outward_pad_px=0.5)
        if not sm["valid"]:
            continue
        warped_instances.append(
            {
                **inst,
                "raw_polygon": sm["raw_polygon"],
                "fitted_polygon": sm["fitted_polygon"],
                "is_curved": True,
                "warped_augmented": True,
            }
        )
    return warped_im, warped_instances
