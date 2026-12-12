"""Interactive CIE-Lab Color-Pick Pixel-Level Stroke & Distractor Annotator (port 8778).

Produces pixel-exact uint16 `inst_maps/<page_id>.png` (0=paper, 1..K=text lines, 65535=distractor)
for real menus, directly compatible with `run_colab_l4_embed_head.py`!

Workflow:
  1. Pick a menu (showcase menus, `retty_selected`, or upload any custom menu like sumi-e calligraphy).
  2. Click a pixel to color-pick in CIE Lab space; tune `Color Dist (ΔE)` and `Min Area (CC px)` sliders.
  3. Scope modes:
       - `Page-Wide Distractor (65535)`: 1 click labels ALL orange highlighters / gray usuzumi washes on the page!
       - `Auto-Stroke All Polygons (1..K)`: 1 click on main ink color extracts exact strokes inside every polygon!
       - `Active Polygon Only`: click a polygon box, then color-pick its exact ink color (great for red vs black crossing lines!).
       - `Manual Brush / Eraser`: quick touch-up for same-color touching edges.
  4. Click `Save Verified Mask` -> writes uint16 PNG + manifest under `outputs/detection/real_pixel_gold_inst_maps/`.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import sys
import threading
import time
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detection.db_mobilenetv3 import DBMobileNetV4ConvMedium, DISTRACTOR_INST_ID, decode_2ch_dbnet

OUT_ROOT = ROOT / "outputs/detection/real_pixel_gold_inst_maps"
INST_DIR = OUT_ROOT / "inst_maps"
IMG_DIR = OUT_ROOT / "images"
MANIFEST_PATH = OUT_ROOT / "manifest.json"
DEFAULT_DET_CKPT = ROOT / "outputs/detection/db_mnv4_medium_960_hardprice_polish_20261209/best_val_f1.pt"
HW2_GOLD_SAVE = ROOT / "reviews/det_gold_hw2_retty_selected.json"
HW2_PROPOSALS = ROOT / "outputs/detection/annotator_proposals_retty_selected.json"

SHOWCASE_FILES: list[tuple[str, Path]] = [
    ("37045053 (Orange Highlighters)", ROOT / "data/processed/recognition/retty_batch8_500jp_20261205/oriented_sources/retty_100001410924_37045053.png"),
    ("a.jpg (Black+Red Calligraphy)", ROOT / "data/raw/manual_download/a.jpg"),
    ("13389428 (Red Apple + Underlines)", ROOT / "data/processed/recognition/retty_batch8_500jp_20261205/oriented_sources/retty_100000006139_13389428.png"),
    ("33119634 (Black Chalkboard)", ROOT / "data/processed/recognition/retty_batch8_500jp_20261205/oriented_sources/retty_100000002694_33119634.png"),
    ("33867763 (Packed Micro Red)", ROOT / "data/processed/recognition/retty_batch8_500jp_20261205/oriented_sources/retty_100001582629_33867763.png"),
]

PALETTE_RGB = np.random.default_rng(2026).integers(75, 250, size=(1024, 3), dtype=np.uint8)
PALETTE_RGB[0] = (0, 0, 0)


def _filter_cc(mask_bool: np.ndarray, min_area: int) -> np.ndarray:
    if min_area <= 1 or not mask_bool.any():
        return mask_bool
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_bool.astype(np.uint8), connectivity=8)
    if n_labels <= 1:
        return np.zeros_like(mask_bool)
    keep = stats[:, cv2.CC_STAT_AREA] >= int(min_area)
    keep[0] = False
    return keep[labels]


class PixelAnnotatorEngine:
    def __init__(self, det_ckpt: Path) -> None:
        OUT_ROOT.mkdir(parents=True, exist_ok=True)
        INST_DIR.mkdir(parents=True, exist_ok=True)
        IMG_DIR.mkdir(parents=True, exist_ok=True)

        self.det_ckpt = det_ckpt.resolve()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.lock = threading.Lock()
        self._det_model: DBMobileNetV4ConvMedium | None = None

        self.manifest: dict[str, dict[str, Any]] = {}
        if MANIFEST_PATH.is_file():
            try:
                self.manifest = {r["page_id"]: r for r in json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))}
            except Exception:
                self.manifest = {}

        # Load verified polygons from HW2 gold annotator (takes priority over proposals)
        self.poly_cache: dict[str, list[dict[str, Any]]] = {}
        verified_hw2: set[str] = set()
        for p in (HW2_PROPOSALS, HW2_GOLD_SAVE):
            if p.is_file():
                try:
                    pages = json.loads(p.read_text(encoding="utf-8")).get("pages", {})
                    for pid, obj in pages.items():
                        boxes = obj.get("boxes") or []
                        if boxes:
                            self.poly_cache[pid] = [
                                {"points": b["points"], "orientation_flag": int(b.get("orientation_flag", 0))}
                                for b in boxes if not b.get("ignore") and len(b.get("points", [])) >= 3
                            ]
                        if p == HW2_GOLD_SAVE and obj.get("status") == "verified":
                            verified_hw2.add(pid)
                except Exception:
                    pass

        self.menus: list[dict[str, str]] = []
        self.img_paths: dict[str, Path] = {}
        seen_sha: set[str] = set()

        def _add_img(pid: str, label: str, p: Path) -> None:
            if not p.is_file():
                return
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            if h in seen_sha:
                return
            seen_sha.add(h)
            self.img_paths[pid] = p.resolve()
            self.menus.append({"id": pid, "label": label})

        # 1. Verified retty_selected HW2 menus FIRST (with exact human-verified polygons!)
        hw2_dir = ROOT / "data/raw/retty_selected"
        hw2_files = sorted(hw2_dir.iterdir(), key=lambda x: (" (1)" in x.stem, x.name)) if hw2_dir.is_dir() else []
        for p in hw2_files:
            if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp") and p.stem in verified_hw2:
                nb = len(self.poly_cache.get(p.stem, []))
                _add_img(p.stem, f"✅ HW2 · {p.stem} ({nb} boxes)", p)
        # 2. Remaining unverified retty_selected menus
        for p in hw2_files:
            if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp") and p.stem not in verified_hw2:
                nb = len(self.poly_cache.get(p.stem, []))
                _add_img(p.stem, f"HW2 · {p.stem} ({nb} boxes)", p)
        # 3. Showcase & uploaded menus
        for lbl, p in SHOWCASE_FILES:
            _add_img(p.stem, f"★ {lbl}", p)
        for p in sorted(IMG_DIR.iterdir()):
            if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
                _add_img(p.stem, f"⬆ {p.stem}", p)

        # Active per-page working state (in-memory with undo stack)
        self.sessions: dict[str, dict[str, Any]] = {}

    def _get_det(self) -> DBMobileNetV4ConvMedium:
        if self._det_model is None:
            ck = torch.load(str(self.det_ckpt), map_location="cpu", weights_only=False)
            sd = ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck
            has_embed = any(k.startswith("embed_head.") for k in sd.keys())
            acfg = ck.get("arch_cfg", {"embed_dim": 8}) if (isinstance(ck, dict) and has_embed) else {}
            m = DBMobileNetV4ConvMedium(pretrained=False, inner_ch=128, out_ch=2, enable_embed=has_embed, **acfg).to(self.device).eval()
            m.load_state_dict(sd, strict=True)
            self._det_model = m
            print(f"[PIXEL ANNOTATOR] Loaded MNv4-Med detector on {self.device}", flush=True)
        return self._det_model

    def _detect_polys(self, rgb: np.ndarray) -> list[dict[str, Any]]:
        m = self._get_det()
        H, W = rgb.shape[:2]
        S = 960
        scale = min(S / float(W), S / float(H))
        nw, nh = max(1, int(round(W * scale))), max(1, int(round(H * scale)))
        canvas = np.zeros((S, S, 3), dtype=np.float32)
        canvas[:nh, :nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        x = torch.from_numpy(((canvas - mean) / std).transpose(2, 0, 1))[None].to(self.device)
        with self.lock, torch.inference_mode():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                prob = m(x)["prob"][0].float().cpu().numpy()
        preds = decode_2ch_dbnet(prob, W, H, nw, nh, thresh=0.22, box_thresh=0.45, unclip_cross=2.10, unclip_along=1.10, split_v_tail_h_price=True)
        return [
            {"points": [[round(float(px), 1), round(float(py), 1)] for px, py in p["polygon"]], "orientation_flag": int(p["orientation_flag"])}
            for p in preds
        ]

    def load_page(self, pid: str) -> dict[str, Any]:
        if pid in self.sessions:
            return self.sessions[pid]
        p = self.img_paths[pid]
        with Image.open(p) as im:
            rgb_orig = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
        H0, W0 = rgb_orig.shape[:2]
        # Work at max_side=960 for crisp 1px stroke editing and fast Lab ops
        scale = min(1.0, 960.0 / float(max(H0, W0)))
        W, H = int(round(W0 * scale)), int(round(H0 * scale))
        rgb = cv2.resize(rgb_orig, (W, H), interpolation=cv2.INTER_AREA) if scale < 1.0 else rgb_orig
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

        polys_orig = self.poly_cache.get(pid)
        if not polys_orig:
            polys_orig = self._detect_polys(rgb_orig)
            self.poly_cache[pid] = polys_orig
        polys = [
            {
                "id": idx + 1,
                "points": [[round(x * scale, 1), round(y * scale, 1)] for x, y in poly["points"]],
                "orientation_flag": int(poly.get("orientation_flag", 0)),
            }
            for idx, poly in enumerate(polys_orig)
        ]

        inst_p = INST_DIR / f"{pid}.png"
        saved_ops: list[dict[str, Any]] = []
        if inst_p.is_file():
            raw_inst = cv2.imread(str(inst_p), cv2.IMREAD_UNCHANGED)
            inst = cv2.resize(raw_inst, (W, H), interpolation=cv2.INTER_NEAREST).astype(np.uint16)
            saved_ops = list(self.manifest.get(pid, {}).get("ops") or [])
        else:
            inst = np.zeros((H, W), dtype=np.uint16)

        sess = {
            "pid": pid,
            "path": p,
            "W0": W0, "H0": H0, "W": W, "H": H, "scale": scale,
            "rgb": rgb,
            "lab": lab,
            "polys": polys,
            "polys_orig": polys_orig,
            "inst": inst,
            "base_inst": np.zeros((H, W), dtype=np.uint16) if saved_ops else inst.copy(),
            "ops": saved_ops,
            "undo": [],
        }
        if len(self.sessions) >= 12:
            self.sessions.pop(next(iter(self.sessions)))
        self.sessions[pid] = sess
        return sess

    @staticmethod
    def _encode_jpg(bgr: np.ndarray, q: int = 88) -> str:
        _, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

    @staticmethod
    def _render_overlay(sess: dict[str, Any], preview_mask: np.ndarray | None = None, active_poly: int | None = None) -> str:
        rgb = sess["rgb"]
        inst = sess["inst"]
        vis = rgb.astype(np.float32).copy()

        # Blend committed text lines (vivid palette) and distractors (bright magenta-red)
        fg = (inst > 0) & (inst != DISTRACTOR_INST_ID)
        dist = inst == DISTRACTOR_INST_ID
        if fg.any():
            cols = PALETTE_RGB[inst[fg] % 1024].astype(np.float32)
            vis[fg] = vis[fg] * 0.28 + cols * 0.72
        if dist.any():
            vis[dist] = vis[dist] * 0.22 + np.array([255.0, 55.0, 45.0], dtype=np.float32) * 0.78
        if preview_mask is not None and preview_mask.any():
            # Vivid neon cyan preview so user sees exact color-pick selection before committing!
            vis[preview_mask] = vis[preview_mask] * 0.15 + np.array([0.0, 255.0, 230.0], dtype=np.float32) * 0.85

        bgr = cv2.cvtColor(np.clip(vis, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        # Draw subtle polygon outlines (highlight active polygon in bright yellow)
        for poly in sess["polys"]:
            pts = np.rint(np.asarray(poly["points"], dtype=np.float32)).astype(np.int32)
            is_act = active_poly is not None and poly["id"] == active_poly
            color = (0, 255, 255) if is_act else (110, 145, 110)
            thick = 2 if is_act else 1
            cv2.polylines(bgr, [pts], True, color, thickness=thick, lineType=cv2.LINE_AA)
        return PixelAnnotatorEngine._encode_jpg(bgr, q=90)

    def _compute_pick_mask(
        self,
        sess: dict[str, Any],
        x_norm: float,
        y_norm: float,
        delta_e: float,
        min_cc: int,
        scope: str,
        active_poly: int | None,
    ) -> tuple[np.ndarray, list[int]]:
        H, W = sess["H"], sess["W"]
        cx = int(np.clip(round(x_norm * (W - 1)), 0, W - 1))
        cy = int(np.clip(round(y_norm * (H - 1)), 0, H - 1))
        # Use the exact clicked pixel (a 3x3 median on thin 2-3px strokes gets pulled toward anti-aliased gray edges!)
        seed_lab = sess["lab"][cy, cx]
        seed_rgb = sess["rgb"][cy, cx].astype(int).tolist()

        dist = np.linalg.norm(sess["lab"] - seed_lab[None, None, :], axis=2)
        sel = dist <= float(delta_e)

        if scope == "active_poly" and active_poly is not None:
            pmask = np.zeros((H, W), dtype=np.uint8)
            for poly in sess["polys"]:
                if poly["id"] == active_poly:
                    pts = np.rint(np.asarray(poly["points"], dtype=np.float32)).astype(np.int32)
                    cv2.fillPoly(pmask, [pts], 1)
                    break
            sel = sel & (pmask > 0)
        elif scope == "all_polys":
            pmask = np.zeros((H, W), dtype=np.uint8)
            for poly in sess["polys"]:
                pts = np.rint(np.asarray(poly["points"], dtype=np.float32)).astype(np.int32)
                cv2.fillPoly(pmask, [pts], 1)
            sel = sel & (pmask > 0)

        sel_raw = sel.copy()
        sel = _filter_cc(sel, min_cc)
        return sel, seed_rgb, int(sel_raw.sum()) - int(sel.sum())

    def _apply_op_to_inst(self, sess: dict[str, Any], op: dict[str, Any], inst: np.ndarray) -> None:
        if op["kind"] == "pick":
            sel, _, _ = self._compute_pick_mask(
                sess, op["x"], op["y"], op["delta_e"], op["min_cc"], op["scope"], op.get("active_poly"),
            )
            role = op["role"]
            protect_fg = bool(op.get("protect_fg", False))
            if role == "distractor":
                target = sel & ((inst == 0) | (inst == DISTRACTOR_INST_ID)) if protect_fg else sel
                inst[target] = DISTRACTOR_INST_ID
            elif role == "erase":
                inst[sel] = 0
            elif role == "active_line" and op.get("active_poly"):
                inst[sel] = int(op["active_poly"])
            elif role == "auto_lines":
                H, W = sess["H"], sess["W"]
                for poly in sess["polys"]:
                    pm = np.zeros((H, W), dtype=np.uint8)
                    pts = np.rint(np.asarray(poly["points"], dtype=np.float32)).astype(np.int32)
                    cv2.fillPoly(pm, [pts], 1)
                    m = sel & (pm > 0)
                    if protect_fg:
                        m = m & (inst != DISTRACTOR_INST_ID)
                    inst[m] = int(poly["id"])
        elif op["kind"] == "brush":
            H, W = sess["H"], sess["W"]
            mask = np.zeros((H, W), dtype=np.uint8)
            rad = max(1, int(op.get("radius", 10)))
            pts = [[int(round(p[0] * (W - 1))), int(round(p[1] * (H - 1)))] for p in op.get("points", [])]
            if len(pts) == 1:
                cv2.circle(mask, tuple(pts[0]), rad, 255, thickness=-1)
            elif len(pts) >= 2:
                cv2.polylines(mask, [np.array(pts, dtype=np.int32)], False, 255, thickness=rad * 2, lineType=cv2.LINE_AA)
            role = op["role"]
            m_b = mask > 0
            if role == "distractor":
                inst[m_b] = DISTRACTOR_INST_ID
            elif role == "active_line" and op.get("active_poly"):
                inst[m_b] = int(op["active_poly"])
            elif role == "erase_distractor":
                inst[m_b & (inst == DISTRACTOR_INST_ID)] = 0
            elif role == "erase_stroke":
                inst[m_b & (inst > 0) & (inst != DISTRACTOR_INST_ID)] = 0
            else:
                inst[m_b] = 0

    def _rebuild_from_ops(self, sess: dict[str, Any]) -> None:
        inst = sess["base_inst"].copy()
        for op in sess["ops"]:
            self._apply_op_to_inst(sess, op, inst)
        sess["inst"] = inst

    def handle_pick(self, body: dict[str, Any]) -> dict[str, Any]:
        sess = self.load_page(body["pid"])
        sel, seed_rgb, cc_dropped = self._compute_pick_mask(
            sess,
            float(body["x"]), float(body["y"]),
            float(body.get("delta_e", 22.0)),
            int(body.get("min_cc", 3)),
            str(body.get("scope", "page")),
            body.get("active_poly"),
        )
        commit = bool(body.get("commit", False))
        role = str(body.get("role", "distractor"))
        protect_fg = bool(body.get("protect_fg", False))

        if commit:
            op = {
                "id": f"op_{int(time.time()*1000)}_{len(sess['ops'])}",
                "kind": "pick",
                "x": float(body["x"]), "y": float(body["y"]),
                "delta_e": float(body.get("delta_e", 22.0)),
                "min_cc": int(body.get("min_cc", 8)),
                "scope": str(body.get("scope", "page")),
                "role": role,
                "active_poly": body.get("active_poly"),
                "protect_fg": protect_fg,
                "seed_rgb": seed_rgb,
                "px": int(sel.sum()),
            }
            sess["ops"].append(op)
            self._apply_op_to_inst(sess, op, sess["inst"])
            preview = None
        else:
            preview = sel

        return self._page_payload(sess, preview_mask=preview, active_poly=body.get("active_poly"), extra={
            "selected_px": int(sel.sum()),
            "cc_dropped_px": cc_dropped,
            "seed_rgb": seed_rgb,
        })

    def handle_brush(self, body: dict[str, Any]) -> dict[str, Any]:
        sess = self.load_page(body["pid"])
        op = {
            "id": f"op_{int(time.time()*1000)}_{len(sess['ops'])}",
            "kind": "brush",
            "points": body.get("points", []),
            "radius": max(1, int(body.get("radius", 10))),
            "role": str(body.get("role", "erase")),
            "active_poly": body.get("active_poly"),
            "seed_rgb": [255, 70, 50] if body.get("role") == "distractor" else ([240, 220, 60] if body.get("role") == "active_line" else [90, 90, 90]),
            "px": len(body.get("points", [])),
        }
        sess["ops"].append(op)
        self._apply_op_to_inst(sess, op, sess["inst"])
        return self._page_payload(sess, active_poly=body.get("active_poly"))

    def handle_delete_op(self, pid: str, op_id: str, active_poly: int | None) -> dict[str, Any]:
        sess = self.load_page(pid)
        sess["ops"] = [o for o in sess["ops"] if o["id"] != op_id]
        self._rebuild_from_ops(sess)
        return self._page_payload(sess, active_poly=active_poly)

    def handle_undo(self, pid: str, active_poly: int | None) -> dict[str, Any]:
        sess = self.load_page(pid)
        if sess["ops"]:
            sess["ops"].pop()
            self._rebuild_from_ops(sess)
        return self._page_payload(sess, active_poly=active_poly)

    def handle_clear(self, pid: str, active_poly: int | None) -> dict[str, Any]:
        sess = self.load_page(pid)
        sess["base_inst"][:] = 0
        sess["ops"] = []
        sess["inst"][:] = 0
        return self._page_payload(sess, active_poly=active_poly)

    def handle_save(self, pid: str) -> dict[str, Any]:
        sess = self.load_page(pid)
        inst_p = INST_DIR / f"{pid}.png"
        cv2.imwrite(str(inst_p), sess["inst"])  # uint16 PNG
        inst = sess["inst"]
        fg_ids = np.unique(inst[(inst > 0) & (inst != DISTRACTOR_INST_ID)])
        rec = {
            "page_id": pid,
            "image_abs": str(sess["path"]),
            "inst_map_abs": str(inst_p.resolve()),
            "split": "train",
            "source": "real_pixel_gold_colorpick",
            "n_text_lines": int(len(fg_ids)),
            "fg_px": int(((inst > 0) & (inst != DISTRACTOR_INST_ID)).sum()),
            "distractor_px": int((inst == DISTRACTOR_INST_ID).sum()),
            "polygons": sess["polys_orig"],
            "ops": sess["ops"],
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        self.manifest[pid] = rec
        tmp = MANIFEST_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(list(self.manifest.values()), ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(MANIFEST_PATH)
        return {"ok": True, "saved_count": len(self.manifest), "record": rec}

    def handle_upload(self, raw: bytes, filename: str) -> dict[str, Any]:
        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Invalid image file")
        stem = "".join(c if c.isalnum() or c in "_-" else "_" for c in Path(filename).stem)[:48] or f"upload_{int(time.time())}"
        dst = IMG_DIR / f"{stem}.png"
        cv2.imwrite(str(dst), bgr)
        if stem not in self.img_paths:
            self.img_paths[stem] = dst.resolve()
            self.menus.insert(0, {"id": stem, "label": f"⬆ {stem}"})
        self.sessions.pop(stem, None)
        return {"id": stem}

    def _page_payload(self, sess: dict[str, Any], preview_mask: np.ndarray | None = None, active_poly: int | None = None, extra: dict | None = None) -> dict[str, Any]:
        inst = sess["inst"]
        fg_px = int(((inst > 0) & (inst != DISTRACTOR_INST_ID)).sum())
        dist_px = int((inst == DISTRACTOR_INST_ID).sum())
        n_lines = int(len(np.unique(inst[(inst > 0) & (inst != DISTRACTOR_INST_ID)])))
        ops_summary = [
            {
                "id": o["id"], "kind": o["kind"], "role": o["role"],
                "scope": o.get("scope", "brush"), "delta_e": o.get("delta_e"),
                "min_cc": o.get("min_cc"), "active_poly": o.get("active_poly"),
                "seed_rgb": o.get("seed_rgb", [128, 128, 128]), "px": o.get("px", 0),
            }
            for o in sess["ops"]
        ]
        out = {
            "pid": sess["pid"],
            "W": sess["W"], "H": sess["H"],
            "polys": sess["polys"],
            "saved": sess["pid"] in self.manifest,
            "saved_total": len(self.manifest),
            "fg_px": fg_px, "dist_px": dist_px, "n_lines": n_lines,
            "undo_depth": len(sess["ops"]),
            "ops": ops_summary,
            "overlay_b64": self._render_overlay(sess, preview_mask=preview_mask, active_poly=active_poly),
        }
        if extra:
            out.update(extra)
        return out


HTML_UI = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Pixel Stroke & Distractor Color-Pick Annotator</title>
<style>
  :root { --bg:#0d1117; --card:#161b22; --bd:#30363d; --tx:#e6edf3; --mut:#8b949e; --acc:#58a6ff; --grn:#2ea043; --red:#f85149; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--tx); font-family:Inter,system-ui,sans-serif; display:flex; flex-direction:column; height:100vh; }
  header { padding:10px 14px; background:var(--card); border-bottom:1px solid var(--bd); display:flex; flex-wrap:wrap; gap:8px; align-items:center; }
  h1 { margin:0; font-size:14px; color:var(--acc); margin-right:6px; }
  select, button, input[type="text"] { background:#0d1117; color:var(--tx); border:1px solid var(--bd); border-radius:6px; padding:5px 9px; font-size:12px; }
  button { cursor:pointer; font-weight:600; }
  button:hover { border-color:var(--acc); }
  button.primary { background:var(--grn); border-color:#3fb950; color:#fff; }
  button.accent { background:#1f6feb; border-color:#388bfd; color:#fff; }
  button.danger { background:#6e2121; border-color:var(--red); color:#fff; }
  .main { display:flex; flex:1; overflow:hidden; }
  .sidebar { width:310px; background:var(--card); border-right:1px solid var(--bd); padding:12px; overflow-y:auto; display:flex; flex-direction:column; gap:12px; font-size:12px; }
  .sec { background:#0d1117; border:1px solid var(--bd); border-radius:8px; padding:10px; display:flex; flex-direction:column; gap:8px; }
  .sec h3 { margin:0; font-size:12px; color:var(--acc); text-transform:uppercase; letter-spacing:0.4px; }
  .row { display:flex; justify-content:space-between; align-items:center; gap:6px; }
  .swatch { width:20px; height:20px; border-radius:4px; border:1px solid #fff; display:inline-block; vertical-align:middle; }
  .stage { flex:1; background:#05070a; display:flex; justify-content:flex-start; align-items:flex-start; overflow:auto; position:relative; padding:12px; }
  .stage-inner { margin:auto; display:inline-block; }
  #viewImg { display:block; cursor:crosshair; user-select:none; border:1px solid var(--bd); max-width:none; max-height:none; }
  #brushCursor { position:fixed; pointer-events:none; border-radius:50%; transform:translate(-50%,-50%); display:none; z-index:9999; box-shadow:0 0 0 1px rgba(0,0,0,0.85); }
  .stat { font-size:11px; color:var(--mut); line-height:1.5; }
  .stat b { color:var(--tx); }
  .btn-group { display:grid; grid-template-columns:1fr 1fr; gap:6px; }
</style>
</head>
<body>
<header>
  <h1>Pixel Stroke Color-Pick Annotator</h1>
  <select id="menuSel" style="max-width:280px;"></select>
  <button id="prevBtn">◀</button>
  <button id="nextBtn">▶</button>
  <label style="cursor:pointer;padding:5px 9px;border:1px solid var(--bd);border-radius:6px;font-size:12px;background:#0d1117;">
    📁 Upload Menu <input type="file" id="uploadInput" accept="image/*" style="display:none;">
  </label>
  <button id="undoBtn">↩ Undo</button>
  <button id="clearBtn" class="danger">Clear Mask</button>
  <button id="zoomOutBtn">➖</button>
  <span id="zoomVal" style="font-size:12px;min-width:42px;text-align:center;">Fit</span>
  <button id="zoomInBtn">➕</button>
  <button id="zoomFitBtn">Fit</button>
  <button id="saveBtn" class="primary">💾 Save Verified uint16 Mask</button>
  <span id="statusTxt" style="font-size:12px;color:#8b949e;margin-left:auto;">Loading...</span>
</header>

<div class="main">
  <div class="sidebar">
    <div class="sec">
      <h3>1. Tool Mode</h3>
      <div class="btn-group">
        <button id="toolPick" class="accent">🎯 Color-Pick</button>
        <button id="toolPoly">📦 Select Poly</button>
        <button id="toolBrush">🖌️ Brush</button>
        <button id="toolErase">🧹 Eraser</button>
      </div>
    </div>

    <div class="sec">
      <h3>2. Color-Pick Target & Scope</h3>
      <label>Assign picked pixels to:</label>
      <select id="roleSel">
        <option value="distractor">🔴 Distractor (65535: Wash / Highlighter / Underline)</option>
        <option value="auto_lines">🟢 Auto-Stroke ALL Polygons (1..K)</option>
        <option value="active_line">🟡 Active Polygon Only (1 line)</option>
        <option value="erase">⬛ Erase to Paper (0)</option>
      </select>
      <label>Search scope:</label>
      <select id="scopeSel">
        <option value="page">Whole Page (best for page-wide distractors)</option>
        <option value="all_polys">Inside All Polygons (best for Auto-Stroke)</option>
        <option value="active_poly">Inside Active Polygon Only</option>
      </select>
      <label style="display:flex;align-items:center;gap:6px;cursor:pointer;">
        <input type="checkbox" id="protectFg" checked> Protect existing text/distractor pixels
      </label>
    </div>

    <div class="sec">
      <h3>3. Color Distance & Noise Filter</h3>
      <div class="row"><span>CIE Lab Dist (ΔE):</span><b id="deVal">22</b></div>
      <input type="range" id="deRange" min="4" max="75" value="22">
      <div class="row"><span>Min Connected Area (px):</span><b id="ccVal">3</b></div>
      <input type="range" id="ccRange" min="1" max="80" value="3">
      <div class="row"><span>Brush Radius (px):</span><b id="brVal">10</b></div>
      <input type="range" id="brRange" min="2" max="40" value="10">
      <div class="row">
        <span>Picked Color: <span id="swatch" class="swatch" style="background:#000"></span></span>
        <span id="selPx">0 px</span>
      </div>
      <button id="commitBtn" class="accent" disabled>✅ Apply Previewed Selection (Space)</button>
    </div>

    <div class="sec">
      <h3>4. Applied Mask Layers (<span id="opsCount">0</span>)</h3>
      <div id="opsList" style="display:flex;flex-direction:column;gap:5px;max-height:170px;overflow-y:auto;"></div>
    </div>

    <div class="sec">
      <h3>Stats & Shortcuts</h3>
      <div class="stat" id="statsBox">
        Lines labeled: <b>0</b><br>
        Text stroke px: <b>0</b><br>
        Distractor px: <b>0</b><br>
        Saved real menus: <b>0</b>
      </div>
      <div class="stat">
        <b>Tip (Fast 15s Workflow):</b><br>
        1. Set <b>Auto-Stroke ALL Polygons</b> + <b>Inside All Polygons</b>, click dark text ink, tune ΔE, press <b>Space</b>.<br>
        2. Set <b>Distractor (65535)</b> + <b>Whole Page</b>, click orange highlight / gray wash, tune ΔE, press <b>Space</b>.<br>
        3. Click <b>Save Verified uint16 Mask</b>!
      </div>
    </div>
  </div>

  <div class="stage" id="stage">
    <div class="stage-inner"><img id="viewImg" draggable="false" /></div>
  </div>
</div>
<div id="brushCursor"></div>

<script>
const el = id => document.getElementById(id);
let curPid = null, curTool = "pick", activePoly = null, curPolys = [], imgW = 1, imgH = 1;
let lastPick = null, brushing = false, brushPts = [], zoomScale = null;

function applyZoom() {
  const img = el("viewImg"), st = el("stage");
  if (!imgW || !imgH) return;
  if (zoomScale === null) {
    const availW = Math.max(200, st.clientWidth - 28);
    const availH = Math.max(200, st.clientHeight - 28);
    const fit = Math.min(availW / imgW, availH / imgH, 1.0);
    img.style.width = Math.round(imgW * fit) + "px";
    img.style.height = Math.round(imgH * fit) + "px";
    el("zoomVal").textContent = "Fit";
  } else {
    img.style.width = Math.round(imgW * zoomScale) + "px";
    img.style.height = Math.round(imgH * zoomScale) + "px";
    el("zoomVal").textContent = Math.round(zoomScale * 100) + "%";
  }
}

function stepZoom(mult) {
  const st = el("stage");
  const cur = zoomScale !== null ? zoomScale : Math.min((st.clientWidth - 28) / imgW, (st.clientHeight - 28) / imgH, 1.0);
  zoomScale = Math.max(0.4, Math.min(5.0, cur * mult));
  applyZoom();
}

el("zoomInBtn").onclick = () => stepZoom(1.25);
el("zoomOutBtn").onclick = () => stepZoom(0.8);
el("zoomFitBtn").onclick = () => { zoomScale = null; applyZoom(); };
el("stage").addEventListener("wheel", ev => {
  if (ev.ctrlKey || ev.altKey) {
    ev.preventDefault();
    stepZoom(ev.deltaY < 0 ? 1.18 : 0.85);
  }
}, { passive: false });

async function api(url, body=null) {
  const opt = body ? { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body) } : {};
  const r = await fetch(url, opt);
  return await r.json();
}

function updateBrushCursor(ev) {
  const bc = el("brushCursor");
  if (curTool !== "brush" && curTool !== "erase") { bc.style.display = "none"; return; }
  const r = el("viewImg").getBoundingClientRect();
  if (!r.width || !imgW) { bc.style.display = "none"; return; }
  const scale = r.width / imgW;
  const diam = Math.max(4, Number(el("brRange").value) * 2 * scale);
  bc.style.width = diam + "px";
  bc.style.height = diam + "px";
  bc.style.border = curTool === "erase" ? "2px dashed #58a6ff" : "2px solid #ff5544";
  bc.style.left = ev.clientX + "px";
  bc.style.top = ev.clientY + "px";
  bc.style.display = "block";
}

function setTool(t) {
  curTool = t;
  for (const [k, id] of [["pick","toolPick"],["poly","toolPoly"],["brush","toolBrush"],["erase","toolErase"]]) {
    el(id).classList.toggle("accent", k === t);
  }
  el("viewImg").style.cursor = (t === "brush" || t === "erase") ? "none" : "crosshair";
  if (t !== "brush" && t !== "erase") el("brushCursor").style.display = "none";
}
el("toolPick").onclick = () => setTool("pick");
el("toolPoly").onclick = () => setTool("poly");
el("toolBrush").onclick = () => setTool("brush");
el("toolErase").onclick = () => setTool("erase");

el("roleSel").onchange = () => {
  const r = el("roleSel").value;
  if (r === "auto_lines") el("scopeSel").value = "all_polys";
  else if (r === "active_line") el("scopeSel").value = "active_poly";
  else if (r === "distractor") el("scopeSel").value = "page";
  if (lastPick) runPick(false);
};

function applyPayload(d) {
  if (d.error) { el("statusTxt").textContent = "Error: " + d.error; return; }
  el("viewImg").src = d.overlay_b64;
  curPolys = d.polys || [];
  imgW = d.W; imgH = d.H;
  applyZoom();
  el("statsBox").innerHTML =
    `Lines labeled: <b>${d.n_lines}</b> / ${curPolys.length}<br>` +
    `Text stroke px: <b>${d.fg_px.toLocaleString()}</b><br>` +
    `Distractor px: <b>${d.dist_px.toLocaleString()}</b><br>` +
    `Active poly: <b>${activePoly ?? "None"}</b> · Saved menus: <b>${d.saved_total}</b> ${d.saved ? "✅" : ""}`;
  if (d.selected_px !== undefined) {
    const dropTxt = d.cc_dropped_px ? ` (${d.cc_dropped_px} dropped by cc)` : "";
    el("selPx").textContent = `${d.selected_px.toLocaleString()} px${dropTxt}`;
    if (d.seed_rgb) el("swatch").style.background = `rgb(${d.seed_rgb.join(",")})`;
  }
  el("statusTxt").textContent = `${d.pid} (${d.W}×${d.H}) · layers=${d.undo_depth}`;
  const ops = d.ops || [];
  el("opsCount").textContent = ops.length;
  el("opsList").innerHTML = ops.length ? ops.map((o, idx) => {
    const tag = o.role === "distractor" ? "🔴 Dist"
      : (o.role === "auto_lines" ? "🟢 AllLines"
      : (o.role === "active_line" ? `🟡 Poly#${o.active_poly}`
      : (o.role === "erase_distractor" ? "🧹 Erase Dist"
      : (o.role === "erase_stroke" ? "🧹 Erase Stroke" : "⬛ Erase"))));
    const meta = o.kind === "pick" ? `ΔE=${o.delta_e} cc≥${o.min_cc} (${o.px.toLocaleString()}px)` : `brush`;
    return `<div style="display:flex;align-items:center;gap:6px;background:#161b22;border:1px solid #30363d;border-radius:5px;padding:4px 6px;font-size:11px;">` +
      `<span class="swatch" style="width:14px;height:14px;background:rgb(${o.seed_rgb.join(",")})"></span>` +
      `<span style="flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;"><b>#${idx+1} ${tag}</b> ${meta}</span>` +
      `<button style="padding:2px 5px;font-size:10px;" onclick="delOp('${o.id}')">✕</button></div>`;
  }).join("") : '<span style="color:#8b949e;font-size:11px;">No layers yet — pick a color & press Space to add!</span>';
}

window.delOp = async function(opId) {
  if (!curPid) return;
  applyPayload(await api("/api/delete_op", { pid: curPid, op_id: opId, active_poly: activePoly }));
};

async function loadMenus(selectId=null) {
  const list = await api("/api/menus");
  const sel = el("menuSel");
  sel.innerHTML = list.map(m => `<option value="${m.id}">${m.label}</option>`).join("");
  if (selectId) sel.value = selectId;
  if (sel.value) loadPage(sel.value);
}

async function loadPage(pid) {
  curPid = pid; lastPick = null; activePoly = null; el("commitBtn").disabled = true;
  el("statusTxt").textContent = `Loading ${pid}...`;
  const d = await api(`/api/page?id=${encodeURIComponent(pid)}`);
  applyPayload(d);
}

async function runPick(commit=false) {
  if (!curPid || !lastPick) return;
  const d = await api("/api/pick", {
    pid: curPid, x: lastPick.x, y: lastPick.y,
    delta_e: Number(el("deRange").value),
    min_cc: Number(el("ccRange").value),
    scope: el("scopeSel").value,
    role: el("roleSel").value,
    active_poly: activePoly,
    protect_fg: el("protectFg").checked,
    commit,
  });
  applyPayload(d);
  if (commit) { lastPick = null; el("commitBtn").disabled = true; el("selPx").textContent = "Applied!"; }
  else { el("commitBtn").disabled = false; }
}

function normCoords(ev) {
  const r = el("viewImg").getBoundingClientRect();
  return {
    x: Math.max(0, Math.min(1, (ev.clientX - r.left) / r.width)),
    y: Math.max(0, Math.min(1, (ev.clientY - r.top) / r.height)),
  };
}

function findPolyAt(xn, yn) {
  const px = xn * imgW, py = yn * imgH;
  for (const poly of curPolys) {
    const xs = poly.points.map(p => p[0]), ys = poly.points.map(p => p[1]);
    if (px >= Math.min(...xs) && px <= Math.max(...xs) && py >= Math.min(...ys) && py <= Math.max(...ys)) {
      return poly.id;
    }
  }
  return null;
}

el("viewImg").addEventListener("mousedown", ev => {
  const pt = normCoords(ev);
  if (curTool === "pick") {
    lastPick = pt;
    runPick(false);
  } else if (curTool === "poly") {
    activePoly = findPolyAt(pt.x, pt.y);
    if (activePoly) { el("roleSel").value = "active_line"; el("scopeSel").value = "active_poly"; }
    api(`/api/page?id=${encodeURIComponent(curPid)}&active_poly=${activePoly||""}`).then(applyPayload);
  } else if (curTool === "brush" || curTool === "erase") {
    brushing = true; brushPts = [[pt.x, pt.y]];
  }
});

el("viewImg").addEventListener("mousemove", ev => {
  updateBrushCursor(ev);
  if (!brushing) return;
  const pt = normCoords(ev);
  brushPts.push([pt.x, pt.y]);
});
el("viewImg").addEventListener("mouseleave", () => { el("brushCursor").style.display = "none"; });

window.addEventListener("mouseup", async () => {
  if (!brushing) return;
  brushing = false;
  const selRole = el("roleSel").value;
  let role = "erase";
  if (curTool === "erase") {
    role = selRole === "distractor" ? "erase_distractor"
      : ((selRole === "auto_lines" || selRole === "active_line") ? "erase_stroke" : "erase");
  } else {
    role = selRole === "distractor" ? "distractor" : "active_line";
  }
  const d = await api("/api/brush", {
    pid: curPid, points: brushPts, radius: Number(el("brRange").value), role, active_poly: activePoly,
  });
  applyPayload(d);
});

el("deRange").oninput = () => { el("deVal").textContent = el("deRange").value; };
el("deRange").onchange = () => { if (lastPick) runPick(false); };
el("ccRange").oninput = () => { el("ccVal").textContent = el("ccRange").value; };
el("ccRange").onchange = () => { if (lastPick) runPick(false); };
el("brRange").oninput = () => { el("brVal").textContent = el("brRange").value; };
el("scopeSel").onchange = () => { if (lastPick) runPick(false); };
el("commitBtn").onclick = () => runPick(true);

el("undoBtn").onclick = async () => { if (curPid) applyPayload(await api("/api/undo", { pid:curPid, active_poly:activePoly })); };
el("clearBtn").onclick = async () => { if (curPid && confirm("Clear mask for this page?")) applyPayload(await api("/api/clear", { pid:curPid, active_poly:activePoly })); };
el("saveBtn").onclick = async () => {
  if (!curPid) return;
  const r = await api("/api/save", { pid:curPid });
  if (r.ok) { el("statusTxt").textContent = `✅ Saved ${curPid}.png (${r.saved_count} verified menus)`; loadPage(curPid); }
};

el("menuSel").onchange = () => loadPage(el("menuSel").value);
el("prevBtn").onclick = () => { const s = el("menuSel"); if (s.selectedIndex > 0) { s.selectedIndex--; loadPage(s.value); } };
el("nextBtn").onclick = () => { const s = el("menuSel"); if (s.selectedIndex < s.options.length - 1) { s.selectedIndex++; loadPage(s.value); } };

el("uploadInput").onchange = async ev => {
  const f = ev.target.files[0];
  if (!f) return;
  const r = await fetch("/api/upload", { method:"POST", body: await f.arrayBuffer(), headers:{"X-Filename": encodeURIComponent(f.name)} });
  const d = await r.json();
  if (d.id) loadMenus(d.id);
};

window.addEventListener("keydown", ev => {
  if (ev.code === "Space" && lastPick) { ev.preventDefault(); runPick(true); }
  if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "z") { ev.preventDefault(); el("undoBtn").click(); }
});

loadMenus();
</script>
</body>
</html>
"""


def make_handler(engine: PixelAnnotatorEngine):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _json(self, obj: Any, status: int = 200) -> None:
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            return json.loads(self.rfile.read(n).decode("utf-8"))

        def do_GET(self) -> None:
            u = urlparse(self.path)
            if u.path in ("/", "/index.html"):
                body = HTML_UI.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if u.path == "/api/menus":
                tagged = [
                    {"id": m["id"], "label": ("💾 " if m["id"] in engine.manifest else "") + m["label"]}
                    for m in engine.menus
                ]
                return self._json(tagged)
            if u.path == "/api/page":
                qs = parse_qs(u.query)
                pid = (qs.get("id") or [""])[0]
                ap = int(qs["active_poly"][0]) if qs.get("active_poly") and qs["active_poly"][0] else None
                sess = engine.load_page(pid)
                return self._json(engine._page_payload(sess, active_poly=ap))
            self.send_error(404)

        def do_POST(self) -> None:
            u = urlparse(self.path)
            try:
                if u.path == "/api/pick":
                    return self._json(engine.handle_pick(self._read_json()))
                if u.path == "/api/brush":
                    return self._json(engine.handle_brush(self._read_json()))
                if u.path == "/api/undo":
                    b = self._read_json()
                    return self._json(engine.handle_undo(b["pid"], b.get("active_poly")))
                if u.path == "/api/delete_op":
                    b = self._read_json()
                    return self._json(engine.handle_delete_op(b["pid"], b["op_id"], b.get("active_poly")))
                if u.path == "/api/clear":
                    b = self._read_json()
                    return self._json(engine.handle_clear(b["pid"], b.get("active_poly")))
                if u.path == "/api/save":
                    b = self._read_json()
                    return self._json(engine.handle_save(b["pid"]))
                if u.path == "/api/upload":
                    n = int(self.headers.get("Content-Length", "0"))
                    fn = unquote(self.headers.get("X-Filename", "upload.png"))
                    return self._json(engine.handle_upload(self.rfile.read(n), fn))
            except Exception as exc:
                return self._json({"error": str(exc)}, status=400)
            self.send_error(404)

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8778)
    ap.add_argument("--det-checkpoint", type=Path, default=DEFAULT_DET_CKPT)
    args = ap.parse_args()

    engine = PixelAnnotatorEngine(args.det_checkpoint)

    class ReusableServer(ThreadingHTTPServer):
        allow_reuse_address = True
        address_family = socket.AF_INET

    srv = ReusableServer(("127.0.0.1", args.port), make_handler(engine))
    print(f"[PIXEL STROKE ANNOTATOR] Serving {len(engine.menus)} menus on http://127.0.0.1:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
