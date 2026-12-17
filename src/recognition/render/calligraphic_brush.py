"""Reusable Heavy-Handwritten Japanese Calligraphic Brush Engine for `src/recognition/render/`.

Supports two complementary stroke-synthesis approaches, both sharing physically consistent
single-brush physics locked per line:
  - Approach A ("approach_a"): Vector-First using KanjiVG cubic-Bezier strokes (with Approach B
    fallback for characters outside KanjiVG).
  - Approach B ("approach_b"): Pixel Skeletonization (Zhang-Suen + 2x2 L-corner pruning +
    colinear junction merging + endpoint-pinned Gaussian curve smoothing) on ANY `.ttf`/`.otf` font.

Features:
  - 4 physically consistent Brush-Size Buckets ("fine", "medium", "thick", "extra_thick")
  - Non-linear center-belly thickening, straight-momentum tangent tail extension (harai) with
    physical tip floor, and continuous dry-brush (kasure) depletion
  - Parallel-stroke ink-merge clearance guard (allows controlled 2-3 stroke kissing in extra_thick)
  - Sloped migi-agari (右上がり) vertical shear (horizontal strokes tilt upward-right, vertical
    strokes stay upright and reposition along y)
  - +-20% variable stroke length on ~42% of strokes
  - Tight variable ink-bbox inter-character spacing ([-2px, +5px] ink gap)
  - Strictly NO inter-character head-to-tail linking strokes (tails extend cleanly along their own
    end tangent without merging into the next character's head)
  - Optional real-menu distractor & camera-degradation layer (watermark strokes/hanko rings,
    colored/ink underlines & column rules, random ink speckles, uneven lighting, downsize->upsize blur)
"""
from __future__ import annotations

import gzip
import io
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_KANJIVG_PATH = REPO_ROOT / "data/resources/kanjivg/kanjivg.xml.gz"

CALLIGRAPHIC_MODES: tuple[str, ...] = ("approach_a", "approach_b", "auto")

# Physically consistent brush-size buckets (one brush per line; realistic ~1.8x-2.2x min/max ratio)
BRUSH_BUCKETS: dict[str, dict[str, float | bool]] = {
    "fine": dict(
        base_r=2.1,
        belly=0.22,
        taper=0.38,
        min_tip_ratio=0.45,
        tail=0.14,
        kasure=0.28,
        jitter=0.65,
        bend=1.8,
        final_boost=1.35,
        clearance_ratio=0.42,
        clearance_floor=0.72,
    ),
    "medium": dict(
        base_r=2.95,
        belly=0.30,
        taper=0.44,
        min_tip_ratio=0.42,
        tail=0.18,
        kasure=0.42,
        jitter=0.85,
        bend=2.4,
        final_boost=1.45,
        clearance_ratio=0.42,
        clearance_floor=0.72,
    ),
    "thick": dict(
        base_r=3.85,
        belly=0.36,
        taper=0.48,
        min_tip_ratio=0.40,
        tail=0.20,
        kasure=0.50,
        jitter=1.00,
        bend=2.8,
        final_boost=1.50,
        clearance_ratio=0.44,
        clearance_floor=0.75,
    ),
    # Extra-Thick Poster Brush (Gokubuto-fude): juicy wet ink, allows 2-3 strokes to kiss/merge naturally
    "extra_thick": dict(
        base_r=5.45,
        belly=0.42,
        taper=0.46,
        min_tip_ratio=0.36,
        tail=0.22,
        kasure=0.18,
        jitter=1.20,
        bend=3.4,
        final_boost=1.55,
        clearance_ratio=0.64,
        clearance_floor=0.84,
    ),
}

BRUSH_BUCKET_NAMES: tuple[str, ...] = tuple(BRUSH_BUCKETS.keys())

_TOKEN_RE = re.compile(r"[MmLlHhVvCcSsQqTtZz]|[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?")
_KVG_STORE_CACHE: dict[str, dict[str, list[np.ndarray]]] = {}
_SKEL_CACHE: dict[tuple[str, str, int], list[tuple[np.ndarray, np.ndarray, bool]]] = {}


# ---------------------------------------------------------------------------
# 1. KanjiVG Archive Loader & SVG Path Parser
# ---------------------------------------------------------------------------

def _sample_cubic(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, steps: int = 16) -> list[np.ndarray]:
    ts = np.linspace(0.0, 1.0, steps + 1)[1:]
    omt = 1.0 - ts
    pts = (
        (omt ** 3)[:, None] * p0
        + (3 * (omt ** 2) * ts)[:, None] * p1
        + (3 * omt * (ts ** 2))[:, None] * p2
        + (ts ** 3)[:, None] * p3
    )
    return [pts[i] for i in range(len(pts))]


def parse_svg_path_d(d: str) -> list[np.ndarray]:
    tokens = _TOKEN_RE.findall(d)
    idx = 0
    cmd = ""
    cur = np.array([0.0, 0.0], dtype=np.float64)
    start = cur.copy()
    last_ctrl = None
    polylines: list[list[np.ndarray]] = []
    cur_poly: list[np.ndarray] = []

    def next_f() -> float:
        nonlocal idx
        val = float(tokens[idx])
        idx += 1
        return val

    def is_cmd(tok: str) -> bool:
        return len(tok) == 1 and tok.isalpha()

    while idx < len(tokens):
        if is_cmd(tokens[idx]):
            cmd = tokens[idx]
            idx += 1
        if cmd in ("M", "m"):
            if cur_poly:
                polylines.append(cur_poly)
                cur_poly = []
            x, y = next_f(), next_f()
            cur = np.array([x, y]) if cmd == "M" else cur + np.array([x, y])
            start = cur.copy()
            cur_poly.append(cur.copy())
            last_ctrl = None
            cmd = "L" if cmd == "M" else "l"
        elif cmd in ("L", "l"):
            x, y = next_f(), next_f()
            nxt = np.array([x, y]) if cmd == "L" else cur + np.array([x, y])
            for s in np.linspace(0.0, 1.0, 10)[1:]:
                cur_poly.append(cur * (1 - s) + nxt * s)
            cur = nxt
            last_ctrl = None
        elif cmd in ("H", "h"):
            x = next_f()
            nxt = np.array([x, cur[1]]) if cmd == "H" else np.array([cur[0] + x, cur[1]])
            for s in np.linspace(0.0, 1.0, 8)[1:]:
                cur_poly.append(cur * (1 - s) + nxt * s)
            cur = nxt
            last_ctrl = None
        elif cmd in ("V", "v"):
            y = next_f()
            nxt = np.array([cur[0], y]) if cmd == "V" else np.array([cur[0], cur[1] + y])
            for s in np.linspace(0.0, 1.0, 8)[1:]:
                cur_poly.append(cur * (1 - s) + nxt * s)
            cur = nxt
            last_ctrl = None
        elif cmd in ("C", "c"):
            x1, y1, x2, y2, x3, y3 = next_f(), next_f(), next_f(), next_f(), next_f(), next_f()
            if cmd == "C":
                p1, p2, p3 = np.array([x1, y1]), np.array([x2, y2]), np.array([x3, y3])
            else:
                p1, p2, p3 = cur + np.array([x1, y1]), cur + np.array([x2, y2]), cur + np.array([x3, y3])
            cur_poly.extend(_sample_cubic(cur, p1, p2, p3, steps=16))
            last_ctrl = p2
            cur = p3
        elif cmd in ("S", "s"):
            x2, y2, x3, y3 = next_f(), next_f(), next_f(), next_f()
            p1 = (2 * cur - last_ctrl) if last_ctrl is not None else cur.copy()
            if cmd == "S":
                p2, p3 = np.array([x2, y2]), np.array([x3, y3])
            else:
                p2, p3 = cur + np.array([x2, y2]), cur + np.array([x3, y3])
            cur_poly.extend(_sample_cubic(cur, p1, p2, p3, steps=16))
            last_ctrl = p2
            cur = p3
        elif cmd in ("Z", "z"):
            cur_poly.append(start.copy())
            cur = start.copy()
            last_ctrl = None
        else:
            break

    if cur_poly:
        polylines.append(cur_poly)
    return [np.asarray(p, dtype=np.float64) for p in polylines if len(p) >= 2]


def load_kanjivg_archive(gz_path: Path | None = None) -> dict[str, list[np.ndarray]]:
    """Load KanjiVG XML archive into a process-local cache (empty dict if archive absent)."""
    path = Path(gz_path) if gz_path is not None else DEFAULT_KANJIVG_PATH
    key = str(path.resolve())
    if key in _KVG_STORE_CACHE:
        return _KVG_STORE_CACHE[key]
    if not path.is_file():
        _KVG_STORE_CACHE[key] = {}
        return {}
    with gzip.open(path, "rb") as f:
        root = ET.fromstring(f.read())
    store: dict[str, list[np.ndarray]] = {}
    for kanji_el in root.findall("kanji"):
        kid = kanji_el.attrib.get("id", "")
        if not kid.startswith("kvg:kanji_"):
            continue
        hex_cp = kid.split("kvg:kanji_")[-1]
        try:
            ch = chr(int(hex_cp, 16))
        except Exception:
            continue
        strokes: list[np.ndarray] = []
        for el in kanji_el.iter():
            if el.tag.endswith("path") and "d" in el.attrib:
                strokes.extend(parse_svg_path_d(el.attrib["d"]))
        if strokes:
            store[ch] = strokes
    _KVG_STORE_CACHE[key] = store
    return store


# ---------------------------------------------------------------------------
# 2. Geometric Transforms & Shared Single-Brush Physics
# ---------------------------------------------------------------------------

def apply_migi_agari_shear(pts: np.ndarray, cx: float, slope_deg: float) -> np.ndarray:
    """Japanese calligraphy 'migi-agari' (右上がり) vertical shear around x = cx."""
    if abs(slope_deg) < 1e-4 or len(pts) == 0:
        return pts
    out = pts.copy()
    k = math.tan(math.radians(slope_deg))
    out[:, 1] = out[:, 1] - k * (out[:, 0] - cx)
    return out


def apply_variable_stroke_length(
    pts: np.ndarray,
    rng: np.random.Generator,
    prob: float = 0.42,
    min_scale: float = 0.80,
    max_scale: float = 1.20,
    is_free_end: bool = True,
) -> np.ndarray:
    """Randomly vary stroke length by +-20% on ~42% of strokes."""
    if len(pts) < 2 or rng.random() > prob:
        return pts
    scale = float(rng.uniform(min_scale, 0.94)) if rng.random() < 0.5 else float(rng.uniform(1.06, max_scale))
    anchor = pts[0].copy() if (is_free_end and rng.random() < 0.65) else pts[len(pts) // 2].copy()
    return anchor + (pts - anchor) * scale


def bend_polyline(pts: np.ndarray, bend_amp: float, rng: np.random.Generator) -> np.ndarray:
    if len(pts) < 3 or abs(bend_amp) < 1e-4:
        return pts
    chord = pts[-1] - pts[0]
    clen = float(np.linalg.norm(chord))
    if clen < 6.0:
        return pts
    normal = np.array([-chord[1], chord[0]], dtype=np.float64) / clen
    diffs = np.diff(pts, axis=0)
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(diffs, axis=1))])
    t = cum / max(1e-5, float(cum[-1]))
    sign = float(rng.choice([-1.0, 1.0]))
    arch = np.sin(math.pi * (t ** 0.9)) * bend_amp * sign * min(1.0, clen / 45.0)
    return pts + normal[None, :] * arch[:, None]


def resample_polyline(pts: np.ndarray, step_px: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    if len(pts) < 2:
        return pts, np.array([0.0])
    diffs = np.diff(pts, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = float(cum[-1])
    if total < 1e-4:
        return pts[:1], np.array([0.0])
    n_samples = max(4, int(math.ceil(total / step_px)) + 1)
    target_s = np.linspace(0.0, total, n_samples)
    xs = np.interp(target_s, cum, pts[:, 0])
    ys = np.interp(target_s, cum, pts[:, 1])
    return np.stack([xs, ys], axis=1), target_s / total


def extend_tail_along_tangent(
    pts: np.ndarray,
    tail_ratio: float = 0.18,
    max_tail_px: float = 14.0,
    min_stroke_len: float = 10.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, int]:
    """Trace end tangent and extend a straight-momentum brush lift (harai)."""
    if len(pts) < 4:
        return pts, len(pts)
    diffs = np.diff(pts, axis=0)
    total_len = float(np.sum(np.linalg.norm(diffs, axis=1)))
    if total_len < min_stroke_len or tail_ratio <= 0.0:
        return pts, len(pts)

    k = max(4, min(16, len(pts) // 4))
    tail_seg = pts[-k:]
    seg_vecs = np.diff(tail_seg, axis=0)
    weights = np.linspace(0.6, 2.0, len(seg_vecs))[:, None]
    tangent = np.sum(seg_vecs * weights, axis=0)
    t_norm = float(np.linalg.norm(tangent))
    if t_norm < 1e-5:
        return pts, len(pts)
    tangent /= t_norm

    jitter = float(rng.uniform(0.85, 1.15)) if rng is not None else 1.0
    tail_len = min(max_tail_px, total_len * tail_ratio * jitter)
    n_ext = max(4, int(math.ceil(tail_len / 0.5)))

    ext_pts = []
    cur = pts[-1].copy()
    step = tail_len / n_ext
    for _ in range(n_ext):
        cur = cur + tangent * step
        ext_pts.append(cur.copy())
    return np.vstack([pts, np.asarray(ext_pts)]), len(pts)


def compute_parallel_clearance_caps(
    strokes: list[np.ndarray],
    target_r: float,
    belly_strength: float,
    clearance_ratio: float = 0.42,
    clearance_floor: float = 0.72,
) -> list[float]:
    n = len(strokes)
    if n <= 1:
        return [target_r] * n
    mids, dirs = [], []
    for pts in strokes:
        if len(pts) < 2:
            mids.append(pts)
            dirs.append(np.array([1.0, 0.0]))
            continue
        k0 = max(0, len(pts) // 5)
        k1 = max(k0 + 1, len(pts) - len(pts) // 5)
        mids.append(pts[k0:k1])
        v = pts[-1] - pts[0]
        vn = float(np.linalg.norm(v))
        dirs.append(v / vn if vn > 1e-4 else np.array([1.0, 0.0]))

    peak_factor = 1.0 + belly_strength * 0.75
    caps = []
    for i in range(n):
        min_par_dist = 1e9
        mi, di = mids[i], dirs[i]
        for j in range(n):
            if i == j or abs(float(np.dot(di, dirs[j]))) < 0.65:
                continue
            mj = mids[j]
            diff = mi[:, None, :] - mj[None, :, :]
            d = float(np.min(np.linalg.norm(diff, axis=-1)))
            if 1.5 < d < min_par_dist:
                min_par_dist = d
        if min_par_dist < 1e8:
            max_base = (min_par_dist * clearance_ratio) / peak_factor
            caps.append(max(target_r * clearance_floor, min(target_r, max_base)))
        else:
            caps.append(target_r)
    return caps


def render_brush_stroke(
    canvas: np.ndarray,
    pts: np.ndarray,
    base_radius: float,
    orig_radii: np.ndarray | None = None,
    belly_strength: float = 0.30,
    end_taper: float = 0.44,
    min_tip_ratio: float = 0.42,
    tail_ratio: float = 0.18,
    kasure_strength: float = 0.40,
    hand_jitter: float = 0.7,
    rng: np.random.Generator | None = None,
) -> None:
    if rng is None:
        rng = np.random.default_rng(42)
    h, w = canvas.shape
    step_px = 0.5
    pts_u, t_u = resample_polyline(pts, step_px=step_px)
    if len(pts_u) < 2:
        return

    if orig_radii is not None and len(orig_radii) == len(pts):
        diffs = np.diff(pts, axis=0)
        cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(diffs, axis=1))])
        tot = float(cum[-1])
        r_raw = np.interp(t_u * tot, cum, orig_radii) if tot > 1e-4 else np.full_like(t_u, base_radius)
        if len(r_raw) >= 5:
            r_raw = gaussian_filter1d(r_raw, sigma=max(2.5, len(r_raw) * 0.10), mode="nearest")
        med = float(np.median(r_raw)) if len(r_raw) else base_radius
        r_u = base_radius * np.clip(r_raw / max(1e-4, med), 0.85, 1.15)
    else:
        r_u = np.full_like(t_u, base_radius)

    if hand_jitter > 0.0 and len(pts_u) >= 8:
        tang = np.gradient(pts_u, axis=0)
        tn = np.linalg.norm(tang, axis=1, keepdims=True) + 1e-6
        norm_v = np.stack([-tang[:, 1] / tn[:, 0], tang[:, 0] / tn[:, 0]], axis=1)
        phase1 = float(rng.uniform(0, 2 * math.pi))
        wave = np.sin(math.pi * t_u * rng.uniform(0.8, 1.3) + phase1 * 0.3)
        pts_u = pts_u + norm_v * (wave * np.sin(math.pi * t_u) * hand_jitter * 0.55)[:, None]

    pts_ext, n_orig = extend_tail_along_tangent(
        pts_u, tail_ratio=tail_ratio, max_tail_px=max(8.0, base_radius * 2.8), rng=rng
    )
    if len(pts_ext) > n_orig:
        orig_len = float(np.sum(np.linalg.norm(np.diff(pts_ext[:n_orig], axis=0), axis=1)))
        pts_ext, t_all = resample_polyline(pts_ext, step_px=step_px)
        tot_len = float(np.sum(np.linalg.norm(np.diff(pts_ext, axis=0), axis=1)))
        orig_frac = orig_len / max(1e-5, tot_len)
        r_ext = np.interp(np.minimum(t_all / max(1e-5, orig_frac), 1.0), t_u, r_u)
    else:
        t_all = t_u
        orig_frac = 1.0
        r_ext = r_u

    n_tot = len(pts_ext)
    if n_tot >= 7:
        pts_ext[:, 0] = gaussian_filter1d(pts_ext[:, 0], sigma=1.2, mode="nearest")
        pts_ext[:, 1] = gaussian_filter1d(pts_ext[:, 1], sigma=1.2, mode="nearest")

    radii = np.zeros(n_tot, dtype=np.float32)
    alphas = np.zeros(n_tot, dtype=np.float32)
    min_tip_r = max(0.85, base_radius * min_tip_ratio)

    for i in range(n_tot):
        t_g = float(t_all[i])
        if t_g <= orig_frac:
            t = t_g / max(1e-5, orig_frac)
            belly = 1.0 + belly_strength * (math.sin(math.pi * (t ** 0.88)) ** 1.4)
            uchikomi = 0.14 * math.exp(-((t / 0.12) ** 2))
            taper = 1.0 - end_taper * (t ** 1.55)
            radii[i] = max(min_tip_r * 1.18, float(r_ext[i]) * (belly * taper + uchikomi))
            alphas[i] = float(np.clip(1.0 - 0.25 * kasure_strength * (t ** 1.8), 0.56, 1.0))
        else:
            s = (t_g - orig_frac) / max(1e-5, 1.0 - orig_frac)
            r_join = max(min_tip_r * 1.18, float(r_ext[i]) * (1.0 - end_taper))
            a_join = float(np.clip(1.0 - 0.25 * kasure_strength, 0.56, 1.0))
            radii[i] = min_tip_r + (r_join - min_tip_r) * ((1.0 - s) ** 1.30)
            alphas[i] = float(np.clip(a_join * ((1.0 - s) ** 1.60), 0.06, 0.95))

    if n_tot >= 7:
        sig_r = max(1.8, n_tot * 0.045)
        radii = gaussian_filter1d(radii, sigma=sig_r, mode="nearest").astype(np.float32)
        alphas = gaussian_filter1d(alphas, sigma=sig_r, mode="nearest").astype(np.float32)

    tang_ext = np.gradient(pts_ext, axis=0)
    tn_ext = np.linalg.norm(tang_ext, axis=1, keepdims=True) + 1e-6
    tang_ext = tang_ext / tn_ext

    b_freq = float(rng.uniform(3.2, 5.2))
    b_phase = float(rng.uniform(0.0, 2 * math.pi))
    b_freq2 = float(rng.uniform(6.5, 9.5))
    b_phase2 = float(rng.uniform(0.0, 2 * math.pi))

    for i in range(n_tot):
        cx, cy = float(pts_ext[i, 0]), float(pts_ext[i, 1])
        r = float(radii[i])
        a = float(alphas[i])
        t_prog = i / max(1, n_tot - 1)

        pad = int(math.ceil(r + 2.0))
        x0, x1 = max(0, int(cx) - pad), min(w, int(cx) + pad + 1)
        y0, y1 = max(0, int(cy) - pad), min(h, int(cy) + pad + 1)
        if x0 >= x1 or y0 >= y1:
            continue

        yy, xx = np.mgrid[y0:y1, x0:x1]
        dx = xx - cx
        dy = yy - cy
        tx, ty = float(tang_ext[i, 0]), float(tang_ext[i, 1])
        across = -dx * ty + dy * tx

        c40, s40 = 0.766, 0.643
        u = dx * c40 + dy * s40
        v = -dx * s40 + dy * c40
        dist = np.sqrt((u / (r * 1.12 + 1e-4)) ** 2 + (v / (r * 0.88 + 1e-4)) ** 2)
        edge = np.clip((1.0 - dist) * (r * 1.35 + 1.1), 0.0, 1.0)

        if kasure_strength > 0.05 and t_prog > 0.48 and r > 1.3:
            dry_amt = kasure_strength * ((t_prog - 0.48) / 0.52) ** 1.6
            norm_across = across / (r + 1e-4)
            bristle_wave = (
                0.5
                + 0.35 * np.sin(norm_across * b_freq + b_phase)
                + 0.15 * np.sin(norm_across * b_freq2 + b_phase2)
            )
            bristle_keep = np.clip(1.0 - dry_amt * 0.78 * (1.0 - bristle_wave), 0.28, 1.0)
            edge = edge * bristle_keep

        canvas[y0:y1, x0:x1] = np.maximum(canvas[y0:y1, x0:x1], edge * a)


# ---------------------------------------------------------------------------
# 3. Approach B Skeleton Extraction (Zhang-Suen + L-Corner Pruning + Smoothing)
# ---------------------------------------------------------------------------

def _zhang_suen_thinning(binary: np.ndarray) -> np.ndarray:
    img = (binary > 0).astype(np.uint8)
    while True:
        changed = False
        for step in (0, 1):
            p2, p3, p4 = img[:-2, 1:-1], img[:-2, 2:], img[1:-1, 2:]
            p5, p6, p7 = img[2:, 2:], img[2:, 1:-1], img[2:, :-2]
            p8, p9 = img[1:-1, :-2], img[:-2, :-2]
            center = img[1:-1, 1:-1]
            neighbors = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            transitions = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )
            cond3 = (p2 * p4 * p6) == 0 if step == 0 else (p2 * p4 * p8) == 0
            cond4 = (p4 * p6 * p8) == 0 if step == 0 else (p2 * p6 * p8) == 0
            rm = (center == 1) & (neighbors >= 2) & (neighbors <= 6) & (transitions == 1) & cond3 & cond4
            if np.any(rm):
                img[1:-1, 1:-1][rm] = 0
                changed = True
        if not changed:
            break
    return img


def _prune_skeleton_l_corners(skel: np.ndarray) -> np.ndarray:
    s = skel.copy()
    h, w = s.shape
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            if s[y, x] == 0:
                continue
            n_up, n_dn = s[y - 1, x], s[y + 1, x]
            n_lt, n_rt = s[y, x - 1], s[y, x + 1]
            if (
                (n_up and n_lt and not n_dn and not n_rt and not s[y + 1, x + 1])
                or (n_up and n_rt and not n_dn and not n_lt and not s[y + 1, x - 1])
                or (n_dn and n_lt and not n_up and not n_rt and not s[y - 1, x + 1])
                or (n_dn and n_rt and not n_up and not n_lt and not s[y - 1, x - 1])
            ):
                s[y, x] = 0
    return s


def _extract_skeleton_strokes(skel: np.ndarray, dist_map: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, bool]]:
    skel = _prune_skeleton_l_corners(skel)
    ys, xs = np.nonzero(skel)
    if len(ys) == 0:
        return []
    pts_set = set(zip(xs.tolist(), ys.tolist()))

    adj: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for x, y in pts_set:
        adj[(x, y)] = [
            (x + dx, y + dy)
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            if not (dx == 0 and dy == 0) and (x + dx, y + dy) in pts_set
        ]

    endpoints = {p for p, nbs in adj.items() if len(nbs) == 1}
    special = {p for p, nbs in adj.items() if len(nbs) != 2}
    visited_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    raw_branches: list[list[tuple[int, int]]] = []

    def edge_key(a, b):
        return (a, b) if a < b else (b, a)

    for node in special:
        for nb in adj[node]:
            ek = edge_key(node, nb)
            if ek in visited_edges:
                continue
            path = [node, nb]
            visited_edges.add(ek)
            prev, cur = node, nb
            while cur not in special:
                nexts = [p for p in adj[cur] if p != prev]
                if not nexts:
                    break
                nxt = nexts[0]
                ek2 = edge_key(cur, nxt)
                if ek2 in visited_edges:
                    break
                visited_edges.add(ek2)
                path.append(nxt)
                prev, cur = cur, nxt
            if len(path) >= 2:
                raw_branches.append(path)

    visited_nodes = {p for br in raw_branches for p in br}
    for p in pts_set:
        if p in visited_nodes or len(adj[p]) != 2:
            continue
        path = [p]
        visited_nodes.add(p)
        prev, cur = p, adj[p][0]
        while cur not in visited_nodes:
            path.append(cur)
            visited_nodes.add(cur)
            nbs = [q for q in adj[cur] if q != prev]
            if not nbs:
                break
            prev, cur = cur, nbs[0]
        if len(path) >= 4:
            path.append(path[0])
            raw_branches.append(path)

    merged = [list(b) for b in raw_branches]
    did_merge = True
    while did_merge:
        did_merge = False
        for i in range(len(merged)):
            if not merged[i]:
                continue
            for j in range(i + 1, len(merged)):
                if not merged[j]:
                    continue
                bi, bj = merged[i], merged[j]
                configs = [
                    (bi[-1] == bj[0], bi, bj),
                    (bi[-1] == bj[-1], bi, bj[::-1]),
                    (bi[0] == bj[0], bi[::-1], bj),
                    (bi[0] == bj[-1], bj, bi),
                ]
                for cond, first, second in configs:
                    if not cond:
                        continue
                    k1, k2 = min(6, len(first) - 1), min(6, len(second) - 1)
                    v1 = np.array(first[-1], dtype=np.float64) - np.array(first[-1 - k1], dtype=np.float64)
                    v2 = np.array(second[k2], dtype=np.float64) - np.array(second[0], dtype=np.float64)
                    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
                    if n1 > 1e-4 and n2 > 1e-4 and float(np.dot(v1, v2) / (n1 * n2)) > 0.65:
                        merged[i] = first + second[1:]
                        merged[j] = []
                        did_merge = True
                        break
                if did_merge:
                    break
            if did_merge:
                break

    def _smooth_poly(arr: np.ndarray, sigma: float = 2.6) -> np.ndarray:
        n = len(arr)
        if n < 5:
            return arr
        sm = np.empty_like(arr, dtype=np.float64)
        sig = min(sigma, max(1.0, (n - 1) * 0.22))
        sm[:, 0] = gaussian_filter1d(arr[:, 0], sigma=sig, mode="nearest")
        sm[:, 1] = gaussian_filter1d(arr[:, 1], sigma=sig, mode="nearest")
        t = np.linspace(0.0, 1.0, n)[:, None]
        return sm + (1.0 - t) * (arr[0] - sm[0]) + t * (arr[-1] - sm[-1])

    strokes: list[tuple[np.ndarray, np.ndarray, bool]] = []
    for br in merged:
        if len(br) < 3:
            continue
        arr = np.asarray(br, dtype=np.float64)
        dx, dy = arr[-1, 0] - arr[0, 0], arr[-1, 1] - arr[0, 1]
        if abs(dx) >= abs(dy):
            if dx < 0:
                arr = arr[::-1].copy()
        else:
            if dy < 0:
                arr = arr[::-1].copy()
        r_vals = np.array([float(dist_map[int(p[1]), int(p[0])]) for p in arr], dtype=np.float64)
        is_free_end = (int(arr[-1, 0]), int(arr[-1, 1])) in endpoints
        arr = _smooth_poly(arr, sigma=2.6)
        if len(r_vals) >= 5:
            r_vals = gaussian_filter1d(r_vals, sigma=2.5, mode="nearest")
        strokes.append((arr, r_vals, is_free_end))

    strokes.sort(key=lambda s: (s[0][0, 1] * 0.7 + s[0][0, 0] * 0.3))
    return strokes


def _render_font_glyph_mask(ch: str, font_path: str | Path, size: int) -> np.ndarray:
    img = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(str(font_path), int(size * 0.74))
    bbox = draw.textbbox((0, 0), ch, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (size - tw) * 0.5 - bbox[0]
    y = (size - th) * 0.5 - bbox[1]
    draw.text((x, y), ch, fill=255, font=font)
    return np.asarray(img, dtype=np.float32) / 255.0


def _get_cached_skeleton_strokes(ch: str, font_path: str | Path, size: int) -> list[tuple[np.ndarray, np.ndarray, bool]]:
    key = (ch, str(font_path), size)
    if key in _SKEL_CACHE:
        return _SKEL_CACHE[key]
    base_mask = _render_font_glyph_mask(ch, font_path, size=size)
    bin_mask = (base_mask > 0.35).astype(np.uint8)
    if np.sum(bin_mask) < 10:
        _SKEL_CACHE[key] = []
        return []
    dist_map = cv2.distanceTransform(bin_mask, cv2.DIST_L2, 5)
    skel = _zhang_suen_thinning(bin_mask)
    strokes = _extract_skeleton_strokes(skel, dist_map)
    _SKEL_CACHE[key] = strokes
    return strokes


# ---------------------------------------------------------------------------
# 4. Character & Line Renderers (No Inter-Character Linking!)
# ---------------------------------------------------------------------------

def _sample_jittered_brush_cfg(brush_bucket: str, rng: np.random.Generator) -> dict[str, float | bool]:
    """Continuously jitter brush physics around a bucket preset so even the same char has diverse styles."""
    base = BRUSH_BUCKETS[brush_bucket]
    r_lo = 0.95 if brush_bucket == "fine" else 0.82
    k_cap = 0.55 if brush_bucket == "fine" else 0.78
    return {
        "base_r": float(base["base_r"]) * float(rng.uniform(r_lo, 1.24)),
        "belly": float(np.clip(float(base["belly"]) * float(rng.uniform(0.70, 1.32)), 0.10, 0.60)),
        "taper": float(np.clip(float(base["taper"]) * float(rng.uniform(0.75, 1.25)), 0.22, 0.65)),
        "min_tip_ratio": float(np.clip(float(base["min_tip_ratio"]) * float(rng.uniform(0.82, 1.18)), 0.28, 0.62)),
        "tail": float(np.clip(float(base["tail"]) * float(rng.uniform(0.65, 1.35)), 0.06, 0.30)),
        "kasure": float(np.clip(float(base["kasure"]) * float(rng.uniform(0.45, 1.35)), 0.05, k_cap)),
        "jitter": float(base["jitter"]) * float(rng.uniform(0.65, 1.35)),
        "bend": float(base["bend"]) * float(rng.uniform(0.60, 1.40)),
        "final_boost": float(base["final_boost"]) * float(rng.uniform(0.90, 1.10)),
        "clearance_ratio": float(base["clearance_ratio"]),
        "clearance_floor": float(base["clearance_floor"]),
    }


def _render_char_approach_a(
    ch: str,
    kvg_store: dict[str, list[np.ndarray]],
    font_path: str | Path,
    size: int,
    brush_bucket: str,
    seed: int,
    slope_deg: float,
    var_len_prob: float,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    cfg = _sample_jittered_brush_cfg(brush_bucket, rng)
    strokes = kvg_store.get(ch)
    if not strokes:
        return _render_char_approach_b(ch, font_path, size, brush_bucket, seed, slope_deg, var_len_prob)

    s_scale = size / 160.0
    pad = size * 0.16
    scale_x = (size - 2 * pad) / 109.0 * rng.uniform(0.84, 1.14)
    scale_y = (size - 2 * pad) / 109.0 * rng.uniform(0.86, 1.12)
    cx_off = (size - 109.0 * scale_x) * 0.5
    cy_off = (size - 109.0 * scale_y) * 0.5

    density_scale = 1.0 if len(strokes) <= 10 else max(0.78, 1.0 - 0.015 * (len(strokes) - 10))
    base_r = float(cfg["base_r"]) * s_scale * density_scale
    char_slope = slope_deg + (float(rng.uniform(-1.5, 1.5)) if abs(slope_deg) > 0.1 else 0.0)
    cx_mid = size * 0.5

    transformed: list[np.ndarray] = []
    n_strokes = len(strokes)
    for s_idx, raw_pts in enumerate(strokes):
        is_final = (s_idx == n_strokes - 1)
        pts = raw_pts.copy()
        pts[:, 0] = pts[:, 0] * scale_x + cx_off
        pts[:, 1] = pts[:, 1] * scale_y + cy_off

        if var_len_prob > 0.0 and not is_final:
            pts = apply_variable_stroke_length(pts, rng, prob=var_len_prob, min_scale=0.80, max_scale=1.20, is_free_end=True)

        jitter = float(cfg["jitter"])
        if jitter > 0:
            shift = rng.normal(0.0, jitter * 0.70 * s_scale, size=2)
            centroid = pts.mean(axis=0)
            ang = rng.normal(0.0, 0.025 * jitter)
            ca, sa = math.cos(ang), math.sin(ang)
            rel = pts - centroid
            pts = np.stack([rel[:, 0] * ca - rel[:, 1] * sa, rel[:, 0] * sa + rel[:, 1] * ca], axis=1) + centroid + shift

        bend = float(cfg["bend"])
        if bend > 0:
            pts = bend_polyline(pts, bend * s_scale * (1.20 if is_final else 1.0), rng)

        final_boost = float(cfg["final_boost"])
        if is_final and final_boost > 1.05 and len(pts) >= 2:
            anchor = pts[0].copy()
            pts = anchor + (pts - anchor) * rng.uniform(1.10, 1.20)

        if abs(char_slope) > 0.1:
            pts = apply_migi_agari_shear(pts, cx=cx_mid, slope_deg=char_slope)
        # Subtle gyosho-style cursive corner rounding on ~40% of strokes
        if len(pts) >= 5 and rng.random() < 0.40:
            pts = np.stack([
                gaussian_filter1d(pts[:, 0], sigma=0.75, mode="nearest"),
                gaussian_filter1d(pts[:, 1], sigma=0.75, mode="nearest"),
            ], axis=1)
        transformed.append(pts)

    caps = compute_parallel_clearance_caps(
        transformed,
        target_r=base_r,
        belly_strength=float(cfg["belly"]),
        clearance_ratio=float(cfg["clearance_ratio"]),
        clearance_floor=float(cfg["clearance_floor"]),
    )

    canvas = np.zeros((size, size), dtype=np.float32)
    for s_idx, pts in enumerate(transformed):
        is_final = (s_idx == n_strokes - 1)
        f_boost = float(cfg["final_boost"]) if is_final else 1.0
        stroke_r = caps[s_idx] * rng.uniform(0.94, 1.06)
        if is_final and f_boost > 1.05:
            stroke_r = min(base_r * 1.14, stroke_r * 1.12)
        stroke_kasure = min(0.82, float(cfg["kasure"]) * (0.80 + 0.4 * (s_idx / max(1, n_strokes - 1))))
        render_brush_stroke(
            canvas,
            pts,
            base_radius=stroke_r,
            belly_strength=float(cfg["belly"]) * (1.15 if (is_final and f_boost > 1.05) else 1.0),
            end_taper=float(cfg["taper"]),
            min_tip_ratio=float(cfg["min_tip_ratio"]),
            tail_ratio=float(cfg["tail"]) * f_boost,
            kasure_strength=stroke_kasure,
            hand_jitter=float(cfg["jitter"]) * s_scale,
            rng=rng,
        )
    return canvas


def _render_char_approach_b(
    ch: str,
    font_path: str | Path,
    size: int,
    brush_bucket: str,
    seed: int,
    slope_deg: float,
    var_len_prob: float,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    cfg = _sample_jittered_brush_cfg(brush_bucket, rng)
    strokes = _get_cached_skeleton_strokes(ch, font_path, size)
    if not strokes:
        return _render_font_glyph_mask(ch, font_path, size=size)

    s_scale = size / 160.0
    density_scale = 1.0 if len(strokes) <= 10 else max(0.78, 1.0 - 0.015 * (len(strokes) - 10))
    target_r = float(cfg["base_r"]) * s_scale * density_scale
    char_slope = slope_deg + (float(rng.uniform(-1.5, 1.5)) if abs(slope_deg) > 0.1 else 0.0)
    cx_mid = size * 0.5

    xform = []
    for pts, r_orig, is_free_end in strokes:
        p2 = pts.copy()
        if var_len_prob > 0.0 and is_free_end:
            p2 = apply_variable_stroke_length(p2, rng, prob=var_len_prob, min_scale=0.80, max_scale=1.20, is_free_end=True)
        if abs(char_slope) > 0.1:
            p2 = apply_migi_agari_shear(p2, cx=cx_mid, slope_deg=char_slope)
        xform.append((p2, r_orig, is_free_end))

    caps = compute_parallel_clearance_caps(
        [p for p, _, _ in xform],
        target_r=target_r,
        belly_strength=float(cfg["belly"]),
        clearance_ratio=float(cfg["clearance_ratio"]),
        clearance_floor=float(cfg["clearance_floor"]),
    )

    canvas = np.zeros((size, size), dtype=np.float32)
    for s_idx, (pts, r_orig, is_free_end) in enumerate(xform):
        stroke_r = caps[s_idx] * rng.uniform(0.94, 1.06)
        stroke_kasure = min(0.82, float(cfg["kasure"]) * (0.80 + 0.4 * (s_idx / max(1, len(xform) - 1))))
        render_brush_stroke(
            canvas,
            pts,
            base_radius=stroke_r,
            orig_radii=r_orig,
            belly_strength=float(cfg["belly"]),
            end_taper=float(cfg["taper"]),
            min_tip_ratio=float(cfg["min_tip_ratio"]),
            tail_ratio=float(cfg["tail"]) if is_free_end else 0.0,
            kasure_strength=stroke_kasure,
            hand_jitter=float(cfg["jitter"]) * s_scale * 0.8,
            rng=rng,
        )
    return canvas


def render_calligraphic_mask(
    text: str,
    *,
    font_path: str | Path,
    mode: str = "auto",
    brush_bucket: str = "auto",
    is_vertical: bool = False,
    seed: int = 42,
    glyph_size: int = 84,
    slope_deg: float | None = None,
    var_len_prob: float = 0.42,
    kanjivg_path: Path | None = None,
    min_gap_px: int = -2,
    max_gap_px: int = 6,
) -> np.ndarray:
    """Render a full Japanese menu line as a uint8 ink alpha mask (0..255).

    Tails extend cleanly along each stroke's own end tangent, with strictly NO linking stroke
    bridging the last stroke of one character into the head of the next character.
    """
    rng = np.random.default_rng(seed)
    resolved_mode = mode if mode in ("approach_a", "approach_b") else str(rng.choice(["approach_a", "approach_b"]))
    resolved_bucket = (
        brush_bucket if brush_bucket in BRUSH_BUCKETS else str(rng.choice(BRUSH_BUCKET_NAMES))
    )
    resolved_slope = float(slope_deg) if slope_deg is not None else float(rng.uniform(-4.0, 11.5))
    kvg_store = load_kanjivg_archive(kanjivg_path) if resolved_mode == "approach_a" else {}

    use_hierarchy = rng.random() < 0.72
    use_renmentai = rng.random() < 0.38
    small_particles = set("のとでをにがはもや・〜()（）小")
    vert_rotate_chars = set("()（）「」『』【】[]〈〉《》ー〜～-−—…=")

    def _is_hira_ch(c: str) -> bool:
        return "\u3041" <= c <= "\u3096"

    glyphs = []
    for idx, ch in enumerate(text):
        if ch.isspace():
            glyphs.append((" ", None, 0, int(glyph_size * 0.25), 0, int(glyph_size * 0.25)))
            continue
        c_seed = int(rng.integers(0, 2**31 - 1))
        if resolved_mode == "approach_a":
            g = _render_char_approach_a(
                ch, kvg_store, font_path, glyph_size, resolved_bucket, c_seed, resolved_slope, var_len_prob
            )
        else:
            g = _render_char_approach_b(
                ch, font_path, glyph_size, resolved_bucket, c_seed, resolved_slope, var_len_prob
            )
        # Rotate brackets, dashes, and prolonged-sound marks 90 deg CW into proper vertical Japanese forms (︵ ︶ ﹁ ﹂ ｜)
        if is_vertical and ch in vert_rotate_chars:
            g = np.rot90(g, k=-1).copy()
        # Upgrade 1: Intra-line organic character size hierarchy (smaller hiragana/particles vs bold kanji)
        if use_hierarchy and (_is_hira_ch(ch) or ch in small_particles):
            sc = float(rng.uniform(0.62, 0.84))
            ns = max(16, int(round(glyph_size * sc)))
            g_small = cv2.resize(g, (ns, ns), interpolation=cv2.INTER_AREA)
            g_pad = np.zeros((glyph_size, glyph_size), dtype=np.float32)
            off = (glyph_size - ns) // 2
            g_pad[off : off + ns, off : off + ns] = g_small
            g = g_pad
        ys, xs = np.nonzero(g > 0.12)
        if len(xs) > 0:
            bx0, bx1 = int(xs.min()), int(xs.max()) + 1
            by0, by1 = int(ys.min()), int(ys.max()) + 1
        else:
            bx0, bx1 = int(glyph_size * 0.25), int(glyph_size * 0.75)
            by0, by1 = int(glyph_size * 0.25), int(glyph_size * 0.75)
        glyphs.append((ch, g, bx0, bx1, by0, by1))

    positions = []
    cursor = 14
    wave_amp = glyph_size * 0.045
    wave_phase = float(rng.uniform(0.0, math.pi))
    n = len(glyphs)

    for idx, (ch, g, bx0, bx1, by0, by1) in enumerate(glyphs):
        t_line = idx / max(1, n - 1)
        bend_off = int(round(math.sin(math.pi * t_line + wave_phase * 0.35) * wave_amp))
        perp_j = int(rng.integers(-2, 3))
        gap = int(rng.integers(min_gap_px, max_gap_px))
        if is_vertical:
            oy = cursor - by0
            ox = 14 + bend_off + perp_j
            cursor = oy + by1 + gap
        else:
            ox = cursor - bx0
            oy = 14 + bend_off + perp_j
            cursor = ox + bx1 + gap
        positions.append((ox, oy))

    if is_vertical:
        W = glyph_size + 28
        H = max(glyph_size + 28, cursor + 16)
    else:
        W = max(glyph_size + 28, cursor + 16)
        H = glyph_size + 28

    canvas = np.zeros((H, W), dtype=np.float32)
    placed_centers: list[tuple[str, float, float, int, int, int, int]] = []
    for (ch, g, bx0, bx1, by0, by1), (ox, oy) in zip(glyphs, positions):
        if g is None:
            continue
        x0, y0 = max(0, ox), max(0, oy)
        x1, y1 = min(W, ox + glyph_size), min(H, oy + glyph_size)
        gx0, gy0 = x0 - ox, y0 - oy
        gx1, gy1 = gx0 + (x1 - x0), gy0 + (y1 - y0)
        if x1 > x0 and y1 > y0:
            canvas[y0:y1, x0:x1] = np.maximum(canvas[y0:y1, x0:x1], g[gy0:gy1, gx0:gx1])
            placed_centers.append((ch, ox + 0.5 * (bx0 + bx1), oy + 0.5 * (by0 + by1), ox + bx0, ox + bx1, oy + by0, oy + by1))

    # Upgrade 5: Subtle renmentai connecting hairline ONLY between consecutive hiragana
    if use_renmentai and len(placed_centers) >= 2:
        for k in range(len(placed_centers) - 1):
            c1, cx1, cy1, l1, r1, t1, b1 = placed_centers[k]
            c2, cx2, cy2, l2, r2, t2, b2 = placed_centers[k + 1]
            if _is_hira_ch(c1) and _is_hira_ch(c2) and rng.random() < 0.45:
                if is_vertical:
                    p_a = (int(cx1 + rng.uniform(-4, 4)), int(min(H - 1, b1 - 2)))
                    p_b = (int(cx2 + rng.uniform(-4, 4)), int(max(0, t2 + 2)))
                else:
                    p_a = (int(min(W - 1, r1 - 2)), int(cy1 + rng.uniform(-4, 4)))
                    p_b = (int(max(0, l2 + 2)), int(cy2 + rng.uniform(-4, 4)))
                hair = np.zeros_like(canvas)
                cv2.line(hair, p_a, p_b, float(rng.uniform(0.22, 0.42)), thickness=1, lineType=cv2.LINE_AA)
                canvas = np.maximum(canvas, hair)

    ys, xs = np.nonzero(canvas > 0.08)
    if len(xs) > 0:
        m = 4
        cx0, cx1 = max(0, int(xs.min()) - m), min(W, int(xs.max()) + 1 + m)
        cy0, cy1 = max(0, int(ys.min()) - m), min(H, int(ys.max()) + 1 + m)
        canvas = canvas[cy0:cy1, cx0:cx1]

    return np.clip(canvas * 255.0, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 5. Real-Menu Distractors, Ink Noise & Mild Camera Blur (Downsize -> Upsize)
# ---------------------------------------------------------------------------

def apply_menu_distractors_and_blur(
    strip_rgb: np.ndarray,
    *,
    is_vertical: bool = False,
    rng: np.random.Generator | None = None,
    return_distractor_mask: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Apply realistic izakaya menu distractors (watermark strokes/hanko rings, colored/ink
    underlines & column rules, random ink speckles, uneven lighting, and mild downsize->upsize blur).
    Operates on an already-oriented CTC strip RGB uint8 array (H, W, 3).
    When `return_distractor_mask=True`, also returns a uint8 (H, W) mask of distractor pixels.
    """
    if rng is None:
        rng = np.random.default_rng(42)
    img = strip_rgb.astype(np.float32)
    h, w, _ = img.shape
    dist_mask = np.zeros((h, w), dtype=np.float32)

    # 1. Subtle uneven overhead lighting gradient
    if rng.random() < 0.85:
        gx = np.linspace(rng.uniform(-14, 8), rng.uniform(-8, 14), w, dtype=np.float32)[None, :]
        gy = np.linspace(rng.uniform(-12, 6), rng.uniform(-6, 12), h, dtype=np.float32)[:, None]
        img = np.clip(img + (gx + gy)[:, :, None], 0, 255)

    # 2. Watermark strokes / faint hanko stamp crossing behind/across text
    if rng.random() < 0.70:
        wm_mask = np.zeros((h, w), dtype=np.float32)
        wm_style = str(rng.choice(["brush_sweep", "hanko_ring", "diagonal_cross"]))
        palette = [(195, 70, 50), (150, 120, 85), (95, 105, 115), (190, 130, 55)]
        col = np.array(palette[int(rng.integers(0, len(palette)))], dtype=np.float32)

        if wm_style == "brush_sweep":
            for _ in range(int(rng.integers(1, 3))):
                p0 = (int(rng.integers(-8, max(1, w // 3))), int(rng.integers(0, h)))
                p1 = (int(rng.integers(w // 3, max(w // 3 + 1, 2 * w // 3))), int(rng.integers(0, h)))
                p2 = (int(rng.integers(2 * w // 3, w + 8)), int(rng.integers(0, h)))
                ts = np.linspace(0.0, 1.0, 32)
                pts = np.array(
                    [
                        (
                            (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t ** 2 * p2[0],
                            (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t ** 2 * p2[1],
                        )
                        for t in ts
                    ],
                    dtype=np.int32,
                )
                cv2.polylines(wm_mask, [pts], False, 1.0, thickness=int(rng.integers(3, 10)), lineType=cv2.LINE_AA)
        elif wm_style == "hanko_ring":
            cx = int(rng.integers(max(1, int(w * 0.15)), max(2, int(w * 0.85))))
            cy = int(rng.integers(max(1, int(h * 0.15)), max(2, int(h * 0.85))))
            rad = int(rng.integers(max(10, min(h, w) // 3), max(14, int(min(h, w) * 0.80))))
            cv2.circle(wm_mask, (cx, cy), rad, 1.0, thickness=int(rng.integers(2, 4)), lineType=cv2.LINE_AA)
        else:
            for _ in range(int(rng.integers(1, 3))):
                x0, y0 = int(rng.integers(0, w)), int(rng.integers(0, h))
                ang = float(rng.uniform(-0.8, 0.8))
                length = max(h, w) * 0.65
                cv2.line(
                    wm_mask,
                    (x0, y0),
                    (int(x0 + math.cos(ang) * length), int(y0 + math.sin(ang) * length)),
                    1.0,
                    thickness=int(rng.integers(2, 6)),
                    lineType=cv2.LINE_AA,
                )

        wm_mask = cv2.GaussianBlur(wm_mask, (5, 5), 1.0)
        wm_strength = float(rng.uniform(0.12, 0.26))
        alpha = (wm_mask * wm_strength)[:, :, None]
        img = img * (1.0 - alpha) + col[None, None, :] * alpha
        dist_mask = np.maximum(dist_mask, np.clip(wm_mask * 1.1, 0.0, 1.0))

    # 2b. Upgrade 4: Translucent colored izakaya watercolor highlight wash behind text on light menus (like a3.jpg!)
    if float(img.mean()) > 135.0 and rng.random() < 0.38:
        wash_palette = [
            (235, 130, 62),  # warm izakaya orange
            (225, 88, 72),   # vermilion red
            (238, 198, 78),  # warm gold-yellow
            (132, 178, 108), # matcha green
            (122, 152, 205), # pale indigo
        ]
        wcol = np.array(wash_palette[int(rng.integers(0, len(wash_palette)))], dtype=np.float32)
        wash_m = np.zeros((h, w), dtype=np.float32)
        y_mid = int(rng.integers(max(4, h // 4), max(5, 3 * h // 4)))
        x_s = int(rng.integers(0, max(1, w // 4)))
        x_e = int(rng.integers(max(x_s + 8, 3 * w // 4), w))
        cv2.line(wash_m, (x_s, y_mid), (x_e, int(np.clip(y_mid + rng.integers(-6, 7), 4, h - 5))), 1.0, thickness=int(rng.integers(max(12, h // 3), max(16, int(h * 0.72)))), lineType=cv2.LINE_AA)
        wash_m = cv2.GaussianBlur(wash_m, (11, 11), 3.0)
        # Multiply-tint light paper while preserving dark ink strokes underneath!
        luma = (0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2])
        paper_weight = np.clip((luma - 75.0) / 110.0, 0.0, 1.0)
        w_alpha = (wash_m * paper_weight * float(rng.uniform(0.24, 0.48)))[:, :, None]
        img = img * (1.0 - w_alpha) + wcol[None, None, :] * w_alpha
        dist_mask = np.maximum(dist_mask, np.clip(wash_m * 0.7, 0.0, 1.0))

    # 3. Colored or ink underline / rule-line along top/bottom edge of the CTC strip
    if rng.random() < 0.65:
        rule_colors = [(215, 78, 35), (178, 42, 42), (45, 42, 44), (185, 138, 52)]
        rcol = tuple(int(c) for c in rule_colors[int(rng.integers(0, len(rule_colors)))])
        thick = int(rng.integers(2, 5))
        tilt = int(rng.integers(-3, 4))
        rule_img = img.copy()
        rule_m = np.zeros((h, w), dtype=np.float32)
        on_bottom = (rng.random() < 0.75) if not is_vertical else (rng.random() < 0.50)
        y_base = int(h - rng.integers(2, 6)) if on_bottom else int(rng.integers(1, 6))
        cv2.line(rule_img, (0, y_base), (w - 1, y_base + tilt), rcol, thickness=thick, lineType=cv2.LINE_AA)
        cv2.line(rule_m, (0, y_base), (w - 1, y_base + tilt), 1.0, thickness=thick, lineType=cv2.LINE_AA)
        r_alpha = float(rng.uniform(0.65, 0.92))
        img = img * (1.0 - r_alpha) + rule_img * r_alpha
        dist_mask = np.maximum(dist_mask, rule_m * r_alpha)

    # 4. Upgrade 3: Toned-down rare paper specks (18% instead of 80% so dots don't mimic dakuten) + natural sensor grain
    if rng.random() < 0.18:
        for _ in range(int(rng.integers(2, 6))):
            sx, sy = int(rng.integers(0, w)), int(rng.integers(0, h))
            dark = float(rng.uniform(65, 130))
            cv2.circle(img, (sx, sy), 1, (dark, dark, dark + 3), -1, lineType=cv2.LINE_AA)
            cv2.circle(dist_mask, (sx, sy), 1, 1.0, -1, lineType=cv2.LINE_AA)
    if rng.random() < 0.75:
        grain = rng.normal(0.0, float(rng.uniform(2.0, 5.5)), size=(h, w, 1)).astype(np.float32)
        img = np.clip(img + grain, 0, 255)

    out_u8 = np.clip(img, 0, 255).astype(np.uint8)

    # 4b. Upgrade 2: Mild DBNet perspective trapezoid skew OR subtle page-curl wave + asymmetric crop jitter
    if w >= 48 and rng.random() < 0.45:
        jx = float(rng.uniform(1.0, min(4.0, w * 0.03)))
        jy = float(rng.uniform(1.0, 3.2))
        src_pts = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
        dst_pts = np.array([
            [rng.uniform(0, jx), rng.uniform(-jy, jy)],
            [w - 1 - rng.uniform(0, jx), rng.uniform(-jy, jy)],
            [w - 1 - rng.uniform(0, jx), h - 1 + rng.uniform(-jy, jy)],
            [rng.uniform(0, jx), h - 1 + rng.uniform(-jy, jy)],
        ], dtype=np.float32)
        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        out_u8 = cv2.warpPerspective(out_u8, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if return_distractor_mask:
            dist_mask = cv2.warpPerspective(dist_mask, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    elif w >= 64 and rng.random() < 0.35:
        # Subtle sinusoidal page-curl bow
        amp = float(rng.uniform(1.2, 2.8)) * float(rng.choice([-1.0, 1.0]))
        phase = float(rng.uniform(0.0, math.pi))
        xs_map, ys_map = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        ys_map = ys_map + amp * np.sin(math.pi * (xs_map / max(1.0, w - 1)) + phase)
        out_u8 = cv2.remap(out_u8, xs_map, ys_map, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if return_distractor_mask:
            dist_mask = cv2.remap(dist_mask, xs_map, ys_map, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # 5. Mild camera blur via downsize -> upsize (0.56x .. 0.80x) + spatially varying defocus + real JPEG
    scale = float(rng.uniform(0.56, 0.80))
    dw, dh = max(8, int(round(w * scale))), max(8, int(round(h * scale)))
    small = cv2.resize(out_u8, (dw, dh), interpolation=cv2.INTER_AREA)
    up_interp = cv2.INTER_LINEAR if rng.random() < 0.6 else cv2.INTER_CUBIC
    blurred = cv2.resize(small, (w, h), interpolation=up_interp)

    if rng.random() < 0.40:
        # Spatially varying depth-of-field blur (sharp on one side, soft on the other)
        ramp = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
        if rng.random() < 0.5:
            ramp = 1.0 - ramp
        blurred = np.clip(out_u8.astype(np.float32) * (1.0 - ramp) + blurred.astype(np.float32) * ramp, 0, 255).astype(np.uint8)

    if rng.random() < 0.70:
        buf = io.BytesIO()
        Image.fromarray(blurred, mode="RGB").save(buf, format="JPEG", quality=int(rng.integers(48, 84)))
        buf.seek(0)
        blurred = np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)
    if return_distractor_mask:
        return blurred, np.clip(dist_mask * 255.0, 0, 255).astype(np.uint8)
    return blurred


def composite_packed_neighbors_into_strip(
    strip_rgb: np.ndarray,
    target_alpha_full: np.ndarray,
    neighbor_alphas: list[np.ndarray],
    *,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Composite 1-2 closely-packed / slightly-overlapping Heavy-HW neighbor text strips
    into the top and/or bottom margins of `strip_rgb` (H=64, W, 3) so the total scene contains
    2-3 tightly packed lines (realistic chaotic izakaya menus).

    Returns:
        (composited_rgb_u8, neighbor_ink_mask_u8) where `neighbor_ink_mask_u8` is (H, W) uint8 0..255.
    """
    if rng is None:
        rng = np.random.default_rng(42)
    h, w, _ = strip_rgb.shape
    out = strip_rgb.astype(np.float32)
    nb_mask = np.zeros((h, w), dtype=np.uint8)
    if not neighbor_alphas:
        return strip_rgb, nb_mask

    ys = np.where(target_alpha_full > 35)[0]
    y_top_fg = int(ys.min()) if ys.size else int(h * 0.14)
    y_bot_fg = int(ys.max()) if ys.size else int(h * 0.86)

    # Order placements: 1 neighbor -> randomly top or bottom; 2 neighbors -> both top & bottom
    if len(neighbor_alphas) == 1:
        sides = ["top" if rng.random() < 0.5 else "bottom"]
    else:
        sides = ["top", "bottom"]

    # Realistic neighbor ink palette (75% sumi black, 25% colored subline ink)
    accent_inks = [
        np.array([175.0, 38.0, 32.0], dtype=np.float32),   # vermilion red
        np.array([32.0, 52.0, 128.0], dtype=np.float32),   # indigo
        np.array([88.0, 54.0, 32.0], dtype=np.float32),    # sepia
        np.array([34.0, 88.0, 48.0], dtype=np.float32),    # deep green
    ]

    for nb_a, side in zip(neighbor_alphas[: len(sides)], sides):
        if nb_a is None or nb_a.size == 0:
            continue
        nh, nw = nb_a.shape
        # Slightly vary neighbor scale (0.72x .. 1.08x) so sublines & equal-size lines both occur
        sc = float(rng.uniform(0.72, 1.08))
        sh = max(20, int(round(nh * sc)))
        sw = max(16, int(round(nw * sc)))
        nb_rs = cv2.resize(nb_a, (sw, sh), interpolation=cv2.INTER_AREA)

        # Find active ink rows inside neighbor strip
        nys = np.where(nb_rs > 35)[0]
        if nys.size == 0:
            continue
        ny0, ny1 = int(nys.min()), int(nys.max()) + 1
        nb_crop = nb_rs[ny0:ny1, :]
        ch, cw = nb_crop.shape

        # Overlap by -2px (tiny 2px gap) .. +6px (slight real stroke touch/overlap!)
        overlap = int(rng.integers(-2, 7))
        if side == "top":
            # Bottom of neighbor sits at y_top_fg + overlap (clamped to show at least 8..22px intrusion)
            intrude_y = max(8, min(int(h * 0.36), y_top_fg + overlap))
            dst_y1 = intrude_y
            dst_y0 = dst_y1 - ch
        else:
            # Top of neighbor sits at y_bot_fg - overlap (clamped to show at least 8..22px intrusion)
            intrude_top = min(h - 8, max(int(h * 0.64), y_bot_fg - overlap))
            dst_y0 = intrude_top
            dst_y1 = dst_y0 + ch

        # Random horizontal shift so neighbor characters don't artificially align with target columns
        x_off = int(rng.integers(-min(40, cw // 2), max(1, w - min(24, cw // 3))))
        dst_x0 = x_off
        dst_x1 = x_off + cw

        # Clip to strip bounds
        sy0 = max(0, -dst_y0)
        sx0 = max(0, -dst_x0)
        dy0 = max(0, dst_y0)
        dx0 = max(0, dst_x0)
        dy1 = min(h, dst_y1)
        dx1 = min(w, dst_x1)
        if dy1 <= dy0 or dx1 <= dx0:
            continue
        patch = nb_crop[sy0 : sy0 + (dy1 - dy0), sx0 : sx0 + (dx1 - dx0)]
        if patch.size == 0:
            continue

        # Choose ink color matching paper polarity (dark ink on light paper, chalk/light ink on dark board)
        bg_luma = float(np.median(strip_rgb))
        is_dark_bg = bg_luma < 110.0
        if is_dark_bg:
            if rng.random() < 0.75:
                bright = float(rng.uniform(195.0, 245.0))
                ink_col = np.array([bright, bright - 4.0, bright - 10.0], dtype=np.float32)
            else:
                light_accents = [
                    np.array([235.0, 120.0, 95.0], dtype=np.float32),
                    np.array([235.0, 205.0, 105.0], dtype=np.float32),
                ]
                ink_col = light_accents[int(rng.integers(0, len(light_accents)))]
        elif rng.random() < 0.75:
            dark = float(rng.uniform(16.0, 48.0))
            ink_col = np.array([dark, dark, dark + 2.0], dtype=np.float32)
        else:
            ink_col = accent_inks[int(rng.integers(0, len(accent_inks)))]
        opacity = float(rng.uniform(0.75, 0.98))
        pa = (patch.astype(np.float32) / 255.0) * opacity

        # Natural polarity-aware blend (preserves target ink on overlap pixels)
        region = out[dy0:dy1, dx0:dx1, :]
        blended = region * (1.0 - pa[:, :, None]) + ink_col[None, None, :] * pa[:, :, None]
        if is_dark_bg:
            out[dy0:dy1, dx0:dx1, :] = np.maximum(region, blended) if rng.random() < 0.85 else blended
        else:
            out[dy0:dy1, dx0:dx1, :] = np.minimum(region, blended) if rng.random() < 0.85 else blended
        nb_mask[dy0:dy1, dx0:dx1] = np.maximum(nb_mask[dy0:dy1, dx0:dx1], (pa * 255.0).clip(0, 255).astype(np.uint8))

    return np.clip(out, 0, 255).astype(np.uint8), nb_mask
