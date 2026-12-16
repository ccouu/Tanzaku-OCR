"""Reusable Chaotic & Grid Handwritten Synthetic Menu Generator for 2-ch DBNet & Recognition Training.

Combines two verified real-menu layouts backed by `src.recognition.render.calligraphic_brush`:
  1. `chaotic_izakaya`: Multi-zone horizontal-dominant seafood/izakaya menu with orange brush swirls,
     dry-brush underlines, skyline-packed 3-5px tilted lines, +-2px floor jitter, and circular badges.
  2. `grid_sushi`: Wall-to-wall 3x9 vertical grid sushi poster with extra_thick vertical dish names,
     contour-hugging 1-5px companion vertical sub-lines, 1-5px top/bottom horizontal captions, and
     hand-drawn grid borders.

Outputs native `train_db_mobilenetv3_r5.py` JSONL records (`page_id`, `image_abs`, `split`, `hw`,
`gold`, `polygons` with `crop_id`, `points`, `orientation_flag`, `ignore`, and `text`).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from src.recognition.render.calligraphic_brush import (
    _render_char_approach_a,
    _render_char_approach_b,
    load_kanjivg_archive,
    render_brush_stroke,
    render_calligraphic_mask,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FONTS: tuple[Path, ...] = (
    REPO_ROOT / "data/resources/fonts/KouzanBrushFont.ttf",
    REPO_ROOT / "data/resources/fonts/YujiBoku-Regular.ttf",
    REPO_ROOT / "data/resources/fonts/KleeOne-SemiBold.ttf",
    REPO_ROOT / "data/resources/fonts_v26/Yomogi-Regular.ttf",
)

# Diverse authentic Japanese menu vocabularies for procedural page synthesis
# Authentic subline/annotation ink colors (smaller line next to main black sumi dish line)
SUBLINE_INK_PALETTE: tuple[tuple[int, int, int], ...] = (
    (18, 18, 22),     # sumi black (baseline)
    (188, 34, 28),    # vermilion / shu-iro red (furigana, recommendations, prices)
    (28, 56, 118),    # deep indigo / aizome navy
    (34, 92, 52),     # pine / matcha dark green
    (118, 62, 28),    # warm sepia / burnt umber
    (138, 28, 68),    # dark crimson / plum
    (68, 72, 82),     # muted slate gray
)

# Diverse distractor / brush-accent palettes (swirls, underlines, watermarks, highlights)
ACCENT_PALETTE: tuple[tuple[int, int, int], ...] = (
    (232, 108, 48),   # izakaya orange
    (210, 56, 42),    # vermilion red
    (92, 152, 74),    # bamboo / matcha green
    (58, 96, 158),    # aizome indigo blue
    (208, 158, 48),   # ochre / gold wash
    (165, 162, 156),  # soft sumi-wash gray
)


def _pick_subline_ink(rng: np.random.Generator, page_accent_ink: tuple[int, int, int] | None = None) -> tuple[int, int, int]:
    """Pick an ink color for a smaller companion/subline next to a main black line.
    ~78% colored (red/navy/green/brown/crimson/slate), ~22% classic black.
    """
    r = float(rng.random())
    if r < 0.22:
        return (18, 18, 22)
    if page_accent_ink is not None and r < 0.65:
        return page_accent_ink
    return SUBLINE_INK_PALETTE[int(rng.integers(1, len(SUBLINE_INK_PALETTE)))]


HERO_TITLES = ["鬼盛", "特盛", "大漁", "刺身", "極上", "名物", "豪快", "鮮魚", "厳選", "限定"]
HERO_PRICES = ["1800", "1980", "2200", "2500", "2800", "2980", "3200", "3400", "3800"]
BANNERS = ["神奈川県三浦から!!", "豊洲市場直送!!", "北海道函館直送!!", "本日入荷鮮魚!!", "朝獲れ地魚!!"]
HERO_BOTTOMS = ["活あおりいか刺", "活かわはぎ姿造り", "本鮪大トロ刺", "特選刺身五点盛", "金目鯛姿造り"]
RIGHT_HEADERS = ["本日のおすすめ!!", "今夜の特選一品", "板前おすすめ", "旬の逸品料理", "本日のお品書き"]
SUB_NOTES_POOL = [
    "本日の鬼盛・特盛", "本日のおすすめ鮮魚", "マグロ タコ サワラ ブリ",
    "本鮪 真鯛 勘八 鯵たたき", "昆布〆 なめろう 貝4種 玉子焼", "生雲丹 いくら 帆立 甘海老",
]
PACKED_LINES_POOL = [
    "静岡県 金目鯛姿煮又は焼 5480", "北海道 生きんき姿煮又は焼 3480", "石川県 のどぐろ姿煮又は焼 3600",
    "千葉県 極鮮さばのひらき 980", "北海道 しらうおのつまみ 680", "丸かじり セロリ 150 エシャレット 380",
    "目鯛のカブト煮又は焼 680 真鱈白子", "ふぐの唐揚 980 極上くじらベーコン", "メジマグロの中落ち 780 マグロカマ焼",
    "活ハマグリ酒蒸 880 活白みる貝刺", "なめろうしそはさみ天 680 活さざえ", "青森県 大間本まぐろ赤身 1480",
    "富山県 白えび唐揚げ 880", "宮城県 活ほや酢 680 あん肝ポン酢", "北海道 真鱈白子ポン酢 980",
    "千葉県 活はまぐり浜焼き 780", "自家製 鯖の味噌煮 650 ぶり大根", "炭火焼 のどぐろ塩焼き 2980",
    "名物 出し巻き玉子 580 明太入り", "鶏の唐揚げ 580 軟骨揚げ 480", "牛すじどて煮 620 もつ煮込み 550",
    "エイヒレ炙り 520 ほっけ開き 880", "長崎県 活あじ姿造り 980", "三重県 伊勢海老鬼殻焼 3980",
]
BADGE_TRIPLETS = [
    ("おまかせ", "5種握り", "800"), ("おまかせ", "10種握り", "1580"),
    ("特選", "上握り", "1200"), ("豪華", "海鮮丼", "1680"),
    ("名物", "鉄火巻", "680"), ("極上", "うに丼", "2400"),
]
FOOTERS = ["日本酒飲み放題 90分", "生ビール・地酒各種", "焼酎ボトルキープ可", "本日の地酒 580円~"]

GRID_HEADERS = [
    ("今日は寿司の日! どれでも1カン", "100エン"),
    ("本日大特価! 握り一貫", "150円"),
    ("特選ネタ祭り! 全品", "200エン"),
]
GRID_DISH_POOL: list[tuple[str, str | None, str | None, str | None]] = [
    ("天然ぶり", "王道の", None, None), ("寒サワラ", "旬です", None, None),
    ("ヒラマサ", "特選", None, None), ("カンパチ", "天然", None, None),
    ("ホウボウ", "極上白身", None, "ほうぼう"), ("カッポレ", "何者!?", "さあ食べてみよう", None),
    ("マカジキ", "旬の旨い", None, None), ("ホタルイカ", "わさび和え", None, None),
    ("ズワイガニ", "限定ネタ", None, None), ("トロ", "主役は", "インドマグロ", None),
    ("赤身", "やっぱり", "天然マグロ", None), ("ネギトロ", "本物の", None, None),
    ("蒸海老", "むしえび", "ぷりぷり", None), ("柳タコ", "かむほど旨", None, "ヤナギタコ"),
    ("穴子", "あなご", "ふわふわ", None), ("サーモン", "みんなの", None, None),
    ("つぶ貝", None, "コリコリ", None), ("ホッキ貝", "とり貝", "甘い", None),
    ("ウニ", "うに", "とろける", None), ("イクラ", "旬", None, "小ぶり"),
    ("タラコ", "好きです", None, None), ("トビコ", "ぷちぷち", None, None),
    ("クジラ", "日本の文化", None, "生"), ("カツオ", None, "やっぱり", None),
    ("鯖", None, "自家製", "サバ"), ("鰯", None, "脂のってます", "イワシ"),
    ("小肌", None, "江戸前", "コハダ"), ("中トロ", "絶品", "本マグロ", None),
    ("甘えび", "とろり", "北海道産", None), ("真鯛", "天然", "活〆", "マダイ"),
]


def _make_paper(h: int, w: int, warm: bool, rng: np.random.Generator) -> np.ndarray:
    base_rgb = [243, 237, 224] if warm else [240, 240, 236]
    base = np.full((h, w, 3), base_rgb, dtype=np.float32)
    grain = rng.normal(0.0, 2.6, size=(h, w, 1)).astype(np.float32)
    low_h, low_w = max(4, h // 48), max(4, w // 48)
    clouds = cv2.resize(rng.normal(0.0, 4.5, size=(low_h, low_w)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    clouds = cv2.GaussianBlur(clouds, (0, 0), 28.0)[:, :, None]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx = w * float(rng.uniform(0.38, 0.58))
    cy = h * float(rng.uniform(0.32, 0.52))
    dist2 = ((xx - cx) / (w * 0.75)) ** 2 + ((yy - cy) / (h * 0.75)) ** 2
    vignette = -np.clip(dist2, 0.0, 1.4) * float(rng.uniform(16.0, 30.0))
    return np.clip(base + grain + clouds + vignette[:, :, None], 0, 255)


def _paint_orange_swirl(
    paper: np.ndarray, cx: float, cy: float, rx: float, ry: float, rng: np.random.Generator,
    loops: float = 1.6, radius: float = 10.0, alpha_scale: float = 0.72,
    color_rgb: tuple[int, int, int] | None = None,
) -> None:
    h, w, _ = paper.shape
    n_pts = 80
    t = np.linspace(0.0, loops * 2.0 * math.pi, n_pts)
    r_grow = np.linspace(0.68, 1.06, n_pts)
    ang0 = float(rng.uniform(0, 2 * math.pi))
    pts = np.stack([
        cx + np.cos(t + ang0) * rx * r_grow + rng.normal(0.0, 1.8, size=n_pts),
        cy + np.sin(t + ang0) * ry * r_grow + rng.normal(0.0, 1.8, size=n_pts),
    ], axis=1)
    mask = np.zeros((h, w), dtype=np.float32)
    render_brush_stroke(
        mask, pts, base_radius=radius, belly_strength=0.25, end_taper=0.55,
        min_tip_ratio=0.35, tail_ratio=0.08, kasure_strength=0.68, hand_jitter=1.4, rng=rng,
    )
    col = np.array(color_rgb if color_rgb is not None else (232, 108, 48), dtype=np.float32)
    a = np.clip(mask * alpha_scale, 0.0, 0.85)[:, :, None]
    paper[:] = paper * (1.0 - a) + col[None, None, :] * a


def _paint_orange_underline(
    paper: np.ndarray, x0: float, y0: float, x1: float, y1: float, rng: np.random.Generator,
    radius: float = 8.0, alpha_scale: float = 0.75,
    color_rgb: tuple[int, int, int] | None = None,
) -> None:
    h, w, _ = paper.shape
    ts = np.linspace(0.0, 1.0, 20)
    pts = np.stack([
        x0 + (x1 - x0) * ts,
        y0 + (y1 - y0) * ts + np.sin(math.pi * ts) * float(rng.uniform(-2.5, 2.5)),
    ], axis=1)
    mask = np.zeros((h, w), dtype=np.float32)
    render_brush_stroke(
        mask, pts, base_radius=radius, belly_strength=0.20, end_taper=0.35,
        min_tip_ratio=0.50, tail_ratio=0.05, kasure_strength=0.55, hand_jitter=0.7, rng=rng,
    )
    col = np.array(color_rgb if color_rgb is not None else (235, 112, 52), dtype=np.float32)
    a = np.clip(mask * alpha_scale, 0.0, 0.82)[:, :, None]
    paper[:] = paper * (1.0 - a) + col[None, None, :] * a


def _paint_hanko_stamp(paper: np.ndarray, cx: int, cy: int, size: int, rng: np.random.Generator) -> None:
    """Paint a small red hanko/seal distractor (square or circular decorative stamp)."""
    h, w, _ = paper.shape
    mask = np.zeros((h, w), dtype=np.float32)
    is_circle = bool(rng.random() < 0.5)
    thick = max(2, int(round(size * 0.11)))
    if is_circle:
        cv2.circle(mask, (cx, cy), size // 2, 1.0, thickness=thick, lineType=cv2.LINE_AA)
        # Decorative inner cross-lines resembling seal script (non-text distractor)
        r_in = max(4, size // 3)
        cv2.line(mask, (cx - r_in, cy), (cx + r_in, cy), 0.9, thickness=max(1, thick - 1), lineType=cv2.LINE_AA)
        cv2.line(mask, (cx, cy - r_in), (cx, cy + r_in), 0.9, thickness=max(1, thick - 1), lineType=cv2.LINE_AA)
    else:
        r = size // 2
        cv2.rectangle(mask, (cx - r, cy - r), (cx + r, cy + r), 1.0, thickness=thick, lineType=cv2.LINE_AA)
        cv2.line(mask, (cx - r + 4, cy - r // 3), (cx + r - 4, cy - r // 3), 0.85, thickness=max(1, thick - 1))
        cv2.line(mask, (cx - r + 4, cy + r // 3), (cx + r - 4, cy + r // 3), 0.85, thickness=max(1, thick - 1))
    # Add dry-stamp texture noise
    noise = rng.uniform(0.55, 1.0, size=(h, w)).astype(np.float32)
    a = np.clip(mask * noise * float(rng.uniform(0.55, 0.82)), 0.0, 0.85)[:, :, None]
    col = np.array([196, 38, 34], dtype=np.float32)
    paper[:] = paper * (1.0 - a) + col[None, None, :] * a


def _paint_watermark_sweep(paper: np.ndarray, rng: np.random.Generator) -> None:
    """Paint a broad translucent diagonal/curved brush watermark sweep across the paper."""
    h, w, _ = paper.shape
    x0 = float(rng.uniform(0.05 * w, 0.35 * w))
    y0 = float(rng.uniform(0.15 * h, 0.85 * h))
    x1 = float(rng.uniform(0.60 * w, 0.95 * w))
    y1 = float(rng.uniform(0.10 * h, 0.85 * h))
    ts = np.linspace(0.0, 1.0, 36)
    curve = float(rng.uniform(-90.0, 90.0))
    pts = np.stack([
        x0 + (x1 - x0) * ts,
        y0 + (y1 - y0) * ts + np.sin(math.pi * ts) * curve,
    ], axis=1)
    mask = np.zeros((h, w), dtype=np.float32)
    render_brush_stroke(
        mask, pts, base_radius=float(rng.uniform(22.0, 44.0)), belly_strength=0.35, end_taper=0.50,
        min_tip_ratio=0.25, tail_ratio=0.10, kasure_strength=0.72, hand_jitter=2.5, rng=rng,
    )
    col = np.array(ACCENT_PALETTE[int(rng.integers(0, len(ACCENT_PALETTE)))], dtype=np.float32)
    a = np.clip(mask * float(rng.uniform(0.14, 0.28)), 0.0, 0.32)[:, :, None]
    paper[:] = paper * (1.0 - a) + col[None, None, :] * a


def _paint_paper_wear(paper: np.ndarray, rng: np.random.Generator) -> None:
    """Add authentic menu paper distractors: washi fibers, subtle fold crease, and faint ring stain."""
    h, w, _ = paper.shape
    # 1. Washi fibers (thin faint curved strands)
    n_fibers = int(rng.integers(8, 22))
    for _ in range(n_fibers):
        fx = float(rng.uniform(0, w))
        fy = float(rng.uniform(0, h))
        ang = float(rng.uniform(0, 2 * math.pi))
        flen = float(rng.uniform(18, 65))
        ts = np.linspace(0.0, 1.0, 8)
        bend = float(rng.uniform(-8.0, 8.0))
        px = fx + np.cos(ang) * flen * ts - np.sin(ang) * np.sin(math.pi * ts) * bend
        py = fy + np.sin(ang) * flen * ts + np.cos(ang) * np.sin(math.pi * ts) * bend
        pts = np.stack([px, py], axis=1).astype(np.int32)
        shade = float(rng.uniform(175, 215))
        cv2.polylines(paper, [pts], False, (shade, shade - 4, shade - 10), thickness=1, lineType=cv2.LINE_AA)

    # 2. Optional subtle paper fold / crease line
    if rng.random() < 0.55:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        if rng.random() < 0.5:
            pos = float(rng.uniform(0.25 * w, 0.75 * w))
            d = np.abs(xx - pos)
        else:
            pos = float(rng.uniform(0.25 * h, 0.75 * h))
            d = np.abs(yy - pos)
        crease = np.exp(-0.5 * (d / float(rng.uniform(5.0, 12.0))) ** 2) * float(rng.uniform(10.0, 22.0))
        paper[:] = np.clip(paper - crease[:, :, None], 0, 255)

    # 3. Optional faint tea/soy ring stain
    if rng.random() < 0.45:
        sx, sy = int(rng.integers(int(0.1 * w), int(0.9 * w))), int(rng.integers(int(0.1 * h), int(0.9 * h)))
        sr = int(rng.integers(32, 85))
        ring = np.zeros((h, w), dtype=np.float32)
        cv2.circle(ring, (sx, sy), sr, 1.0, thickness=int(rng.integers(3, 8)), lineType=cv2.LINE_AA)
        ring = cv2.GaussianBlur(ring, (0, 0), 4.0)
        a = np.clip(ring * float(rng.uniform(0.12, 0.24)), 0.0, 0.28)[:, :, None]
        stain_col = np.array([172, 138, 96], dtype=np.float32)
        paper[:] = paper * (1.0 - a) + stain_col[None, None, :] * a


def _paint_highlighter_wash(
    paper: np.ndarray, x0: int, y0: int, x1: int, y1: int, rng: np.random.Generator,
    color_rgb: tuple[int, int, int] | None = None, alpha: float = 0.24,
) -> None:
    """Paint a translucent marker/highlighter wash band behind a text region."""
    h, w, _ = paper.shape
    xa, xb = max(0, min(x0, x1)), min(w, max(x0, x1))
    ya, yb = max(0, min(y0, y1)), min(h, max(y0, y1))
    if xb <= xa + 2 or yb <= ya + 2:
        return
    col = np.array(color_rgb if color_rgb is not None else ACCENT_PALETTE[int(rng.integers(0, len(ACCENT_PALETTE)))], dtype=np.float32)
    paper[ya:yb, xa:xb] = paper[ya:yb, xa:xb] * (1.0 - alpha) + col[None, None, :] * alpha


def _tight_envelope_polygon(xs: np.ndarray, ys: np.ndarray, ori: int) -> list[list[float]]:
    """Build a single tight-wrapping, non-self-intersecting multi-vertex envelope polygon
    around the ink pixels `(xs, ys)` along the line's principal reading axis.

    Unlike a 4-point minAreaRect, this pinches tightly around shorter kana/prices and avoids
    empty corner padding around protruding brush tails while staying 100% compatible with DBNet.
    """
    pts = np.stack([xs, ys], axis=1).astype(np.float64)
    center = pts.mean(axis=0)
    rel = pts - center

    # Fit line reading-axis angle via PCA (aligned with horizontal for ori=0, vertical for ori=1)
    cov = np.cov(rel.T) if len(pts) >= 3 else np.eye(2)
    eigvals, eigvecs = np.linalg.eigh(cov)
    axis_u = eigvecs[:, int(np.argmax(eigvals))]  # principal direction
    # Ensure canonical reading direction: +x for horizontal, +y for vertical
    if ori == 0:
        if abs(axis_u[0]) < 0.5:
            axis_u = np.array([1.0, 0.0])
        elif axis_u[0] < 0:
            axis_u = -axis_u
    else:
        if abs(axis_u[1]) < 0.5:
            axis_u = np.array([0.0, 1.0])
        elif axis_u[1] < 0:
            axis_u = -axis_u
    axis_v = np.array([-axis_u[1], axis_u[0]], dtype=np.float64)

    u = rel @ axis_u
    v = rel @ axis_v
    u_min, u_max = float(u.min()), float(u.max())
    span = max(1.0, u_max - u_min)

    # Very short 1-char boxes: use tight 8-point convex hull / minAreaRect
    if span < 36.0:
        hull = cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2)
        approx = cv2.approxPolyDP(hull.astype(np.float32), epsilon=1.5, closed=True).reshape(-1, 2)
        if len(approx) >= 4:
            return [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in approx]
        box = cv2.boxPoints(cv2.minAreaRect(pts.astype(np.float32)))
        return [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in box]

    # Multi-slice envelope along principal axis (~1 slice per 22-28px)
    n_slices = min(14, max(4, int(round(span / 24.0))))
    edges = np.linspace(u_min, u_max, n_slices + 1)
    u_nodes, v_lo, v_hi = [], [], []
    for k in range(n_slices):
        e0, e1 = edges[k], edges[k + 1]
        sel = (u >= e0) & (u <= e1) if k == n_slices - 1 else (u >= e0) & (u < e1)
        if np.any(sel):
            vs = v[sel]
            # Use 2nd/98th percentile to hug real stroke body while ignoring 1px stray tail tips
            lo = float(np.percentile(vs, 2)) - 1.0
            hi = float(np.percentile(vs, 98)) + 1.0
            u_pos = e0 if k == 0 else (e1 if k == n_slices - 1 else 0.5 * (e0 + e1))
            u_nodes.append(u_pos)
            v_lo.append(lo)
            v_hi.append(hi)

    if len(u_nodes) < 2:
        box = cv2.boxPoints(cv2.minAreaRect(pts.astype(np.float32)))
        return [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in box]

    # Ensure endpoints cover exact [u_min, u_max]
    u_nodes[0] = u_min - 0.5
    u_nodes[-1] = u_max + 0.5

    # Build closed simple polygon: top edge forward + bottom edge backward
    poly_uv = [(u_nodes[i], v_lo[i]) for i in range(len(u_nodes))] + [
        (u_nodes[i], v_hi[i]) for i in range(len(u_nodes) - 1, -1, -1)
    ]
    poly_xy = np.array([center + uu * axis_u + vv * axis_v for uu, vv in poly_uv], dtype=np.float32)
    approx = cv2.approxPolyDP(poly_xy, epsilon=1.2, closed=True).reshape(-1, 2)
    if len(approx) < 4:
        approx = poly_xy
    return [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in approx]


def _stamp_ink(paper: np.ndarray, mask: np.ndarray, x: int, y: int, ink_rgb=(18, 18, 22), ori: int = 0) -> list[list[float]] | None:
    ph, pw, _ = paper.shape
    mh, mw = mask.shape
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(pw, x + mw), min(ph, y + mh)
    if x1 <= x0 or y1 <= y0:
        return None
    sub = mask[y0 - y : y1 - y, x0 - x : x1 - x].astype(np.float32)
    if sub.max() > 1.5:
        sub = sub / 255.0
    bleed = cv2.GaussianBlur(sub, (3, 3), 0.45)
    alpha = np.clip(sub * 0.95 + bleed * 0.10, 0.0, 1.0)[:, :, None]
    col = np.array(ink_rgb, dtype=np.float32)[None, None, :]
    paper[y0:y1, x0:x1] = paper[y0:y1, x0:x1] * (1.0 - alpha) + col * alpha
    ys, xs = np.nonzero(sub > 0.15)
    if len(xs) < 8:
        return None
    return _tight_envelope_polygon(xs + x0, ys + y0, ori=ori)


def _render_tilted_h_line(
    text: str, kvg_store: dict, font_path: Path, mode: str, brush_bucket: str,
    glyph_size: int, slope_deg: float, seed: int, tight_gap_range=(-3, 2),
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    glyphs = []
    for ch in text:
        if ch.isspace():
            glyphs.append((" ", None, 0, int(glyph_size * 0.22), 0, int(glyph_size * 0.22)))
            continue
        is_small = ("\u3040" <= ch <= "\u30ff") or ch.isdigit() or ch in "()（）!！・〆"
        g_sz = max(28, int(round(glyph_size * (rng.uniform(0.82, 0.96) if is_small else rng.uniform(0.94, 1.08)))))
        c_seed = int(rng.integers(0, 2**31 - 1))
        if mode == "approach_a":
            g = _render_char_approach_a(ch, kvg_store, font_path, g_sz, brush_bucket, c_seed, slope_deg, 0.42)
        else:
            g = _render_char_approach_b(ch, font_path, g_sz, brush_bucket, c_seed, slope_deg, 0.42)
        ys, xs = np.nonzero(g > 0.12)
        bx0, bx1 = (int(xs.min()), int(xs.max()) + 1) if len(xs) else (int(g_sz * 0.2), int(g_sz * 0.8))
        by0, by1 = (int(ys.min()), int(ys.max()) + 1) if len(ys) else (int(g_sz * 0.2), int(g_sz * 0.8))
        glyphs.append((ch, g, bx0, bx1, by0, by1))

    tilt_rad = math.radians(float(rng.uniform(2.0, 4.2)))
    positions = []
    cursor_x, base_y = 16, int(glyph_size * 0.70) + 28
    for ch, g, bx0, bx1, by0, by1 in glyphs:
        rise_y = -math.tan(tilt_rad) * (cursor_x - 16)
        jy = float(rng.uniform(-2.0, 2.0))
        ox = cursor_x - bx0
        oy = int(round(base_y + rise_y + jy - (by1 - by0) * 0.5 - by0))
        positions.append((ox, oy, g.shape[0] if g is not None else 0))
        cursor_x = ox + bx1 + int(rng.integers(tight_gap_range[0], tight_gap_range[1] + 1))

    min_y = min((oy for _, oy, _ in positions), default=0)
    max_y = max((oy + gs for _, oy, gs in positions), default=glyph_size + 40)
    shift_y = max(0, 12 - min_y)
    H, W = max(glyph_size + 32, max_y + shift_y + 16), max(glyph_size + 32, cursor_x + 20)
    canvas = np.zeros((H, W), dtype=np.float32)
    for (_, g, *_), (ox, oy, gs) in zip(glyphs, positions):
        if g is None:
            continue
        oy_s = oy + shift_y
        x0, y0, x1, y1 = max(0, ox), max(0, oy_s), min(W, ox + gs), min(H, oy_s + gs)
        if x1 > x0 and y1 > y0:
            canvas[y0:y1, x0:x1] = np.maximum(canvas[y0:y1, x0:x1], g[y0 - oy_s : y1 - oy_s, x0 - ox : x1 - ox])

    if any(c.isdigit() for c in text[-4:]):
        ys_i, xs_i = np.nonzero(canvas > 0.15)
        if len(xs_i) > 0:
            px1 = int(xs_i.max())
            px0 = max(int(xs_i.min()), px1 - int(glyph_size * 1.4))
            sub_y = ys_i[xs_i >= px0]
            if len(sub_y) > 0:
                py = min(H - 5, int(sub_y.max()) + 3)
                for dy in (0, 4):
                    if py + dy < H - 1:
                        render_brush_stroke(
                            canvas, np.array([[px0, py + dy], [px1, max(1, py + dy - 2)]], dtype=np.float64),
                            base_radius=max(1.2, glyph_size * 0.025), belly_strength=0.1, end_taper=0.3,
                            tail_ratio=0.0, kasure_strength=0.3, rng=rng,
                        )
    ys, xs = np.nonzero(canvas > 0.08)
    if len(xs) > 0:
        canvas = canvas[max(0, int(ys.min()) - 2) : min(H, int(ys.max()) + 3), max(0, int(xs.min()) - 2) : min(W, int(xs.max()) + 3)]
    return canvas


def _place_skyline_y(skyline: np.ndarray, ink: np.ndarray, lx: int, min_y: int, gap_px: int) -> int:
    has_ink = ink > 0.15
    W = len(skyline)
    req_y = min_y
    for col in range(ink.shape[1]):
        gx = lx + col
        if 0 <= gx < W and skyline[gx] > 0:
            ys = np.nonzero(has_ink[:, col])[0]
            if len(ys) > 0:
                req_y = max(req_y, int(skyline[gx]) + gap_px - int(ys[0]))
    return req_y


def _update_skyline_y(skyline: np.ndarray, ink: np.ndarray, lx: int, ly: int) -> None:
    has_ink = ink > 0.15
    W = len(skyline)
    for col in range(ink.shape[1]):
        gx = lx + col
        if 0 <= gx < W:
            ys = np.nonzero(has_ink[:, col])[0]
            if len(ys) > 0:
                skyline[gx] = max(skyline[gx], ly + int(ys[-1]))


def _scale_to_fill(mask_u8: np.ndarray, target_w: int, target_h: int, max_stretch: float = 1.30) -> np.ndarray:
    mh, mw = mask_u8.shape
    sx, sy = target_w / max(1.0, float(mw)), target_h / max(1.0, float(mh))
    s_min = min(sx, sy)
    nw = max(6, int(round(mw * min(sx, s_min * max_stretch))))
    nh = max(6, int(round(mh * min(sy, s_min * max_stretch))))
    return cv2.resize(mask_u8, (nw, nh), interpolation=cv2.INTER_AREA if (nw < mw or nh < mh) else cv2.INTER_CUBIC)


def _pack_side_x(m_main: np.ndarray, main_y: int, m_side: np.ndarray, side_y: int, gap_px: int) -> int:
    y0, y1 = max(main_y, side_y), min(main_y + m_main.shape[0], side_y + m_side.shape[0])
    if y1 <= y0:
        return m_main.shape[1] + gap_px
    mi, si = m_main > 38, m_side > 38
    req_x = -10**9
    for y in range(y0, y1):
        mx, sx = np.nonzero(mi[y - main_y])[0], np.nonzero(si[y - side_y])[0]
        if len(mx) > 0 and len(sx) > 0:
            req_x = max(req_x, int(mx[-1]) + gap_px - int(sx[0]))
    return req_x if req_x > -10**8 else (m_main.shape[1] + gap_px)


def _pack_top_y(m_top: np.ndarray, top_x: int, verts: list[tuple[np.ndarray, int, int]], gap_px: int) -> int:
    ti = m_top > 38
    best_y = 10**9
    for vm, vx, vy in verts:
        vi = vm > 38
        for x in range(max(top_x, vx), min(top_x + m_top.shape[1], vx + vm.shape[1])):
            ty, vy_c = np.nonzero(ti[:, x - top_x])[0], np.nonzero(vi[:, x - vx])[0]
            if len(ty) > 0 and len(vy_c) > 0:
                best_y = min(best_y, vy + int(vy_c[0]) - gap_px - int(ty[-1]) - 1)
    return best_y if best_y < 10**8 else (min(vy for _, _, vy in verts) - gap_px - m_top.shape[0])


def _pack_bot_y(m_bot: np.ndarray, bot_x: int, verts: list[tuple[np.ndarray, int, int]], gap_px: int) -> int:
    bi = m_bot > 38
    best_y = -10**9
    for vm, vx, vy in verts:
        vi = vm > 38
        for x in range(max(bot_x, vx), min(bot_x + m_bot.shape[1], vx + vm.shape[1])):
            by, vy_c = np.nonzero(bi[:, x - bot_x])[0], np.nonzero(vi[:, x - vx])[0]
            if len(by) > 0 and len(vy_c) > 0:
                best_y = max(best_y, vy + int(vy_c[-1]) + gap_px - int(by[0]) + 1)
    return best_y if best_y > -10**8 else (max(vy + vm.shape[0] for vm, _, vy in verts) + gap_px)


def generate_chaotic_izakaya_page(
    page_id: str,
    out_img_path: Path,
    seed: int,
    kvg_store: dict[str, list[np.ndarray]] | None = None,
    fonts: tuple[Path, ...] = DEFAULT_FONTS,
) -> dict[str, Any]:
    """Generate one chaotic izakaya page and return a native `train_db_mobilenetv3_r5.py` record."""
    if kvg_store is None:
        kvg_store = load_kanjivg_archive()
    rng = np.random.default_rng(seed)
    W, H = 1200, 1200
    paper = _make_paper(H, W, warm=True, rng=rng)
    # Page-level varied distractor palette & subline accent ink
    page_accent = ACCENT_PALETTE[int(rng.integers(0, len(ACCENT_PALETTE)))]
    page_sub_ink = SUBLINE_INK_PALETTE[int(rng.integers(1, len(SUBLINE_INK_PALETTE)))]
    _paint_paper_wear(paper, rng)
    if rng.random() < 0.70:
        _paint_watermark_sweep(paper, rng)
    if rng.random() < 0.55:
        _paint_hanko_stamp(paper, int(rng.integers(360, 445)), int(rng.integers(40, 110)), int(rng.integers(34, 54)), rng)
    polys: list[dict[str, Any]] = []

    def add_poly(text: str, pts: list[list[float]] | None, ori: int = 0) -> None:
        if pts is not None:
            polys.append({
                "crop_id": f"{page_id}__p{len(polys):03d}",
                "points": pts,
                "orientation_flag": ori,
                "ignore": False,
                "text": text,
            })

    # Left column
    left_sky = np.zeros(W, dtype=np.int32)
    h_titles = rng.choice(HERO_TITLES, size=2, replace=False).tolist()
    h_prices = rng.choice(HERO_PRICES, size=2, replace=False).tolist()
    for i, (t_txt, p_txt) in enumerate(zip(h_titles, h_prices)):
        m_t = _render_tilted_h_line(t_txt, kvg_store, fonts[0], "approach_a", "extra_thick", 156, 8.0, seed * 100 + i, (-8, 2))
        ty = 20 if i == 0 else _place_skyline_y(left_sky, m_t, 20, 20, int(rng.integers(10, 18)))
        _paint_orange_swirl(paper, 150, ty + m_t.shape[0] * 0.5, 95, 86, rng, loops=1.5, radius=10.5, color_rgb=page_accent)
        add_poly(t_txt, _stamp_ink(paper, m_t, 20, ty), 0)
        _update_skyline_y(left_sky, m_t, 20, ty)

        m_p = _render_tilted_h_line(p_txt, kvg_store, fonts[1], "approach_b", "thick", 58, 5.0, seed * 100 + i + 50, (-2, 2))
        px = 20 + m_t.shape[1] + 6
        py = ty + m_t.shape[0] - m_p.shape[0]
        p_ink = _pick_subline_ink(rng, page_sub_ink)
        add_poly(p_txt, _stamp_ink(paper, m_p, px, py, ink_rgb=p_ink), 0)
        _update_skyline_y(left_sky, m_p, px, py)

    sub_notes = rng.choice(SUB_NOTES_POOL, size=3, replace=False).tolist()
    for i, note in enumerate(sub_notes):
        m_n = _render_tilted_h_line(note, kvg_store, fonts[2], "approach_a" if i % 2 == 0 else "approach_b", "fine", 46, 7.0, seed * 200 + i)
        ny = _place_skyline_y(left_sky, m_n, 16, 300, int(rng.integers(3, 6)))
        if rng.random() < 0.70:
            _paint_orange_underline(paper, 20, ny + m_n.shape[0] - 4, min(440, 20 + m_n.shape[1] * 0.8), ny + m_n.shape[0] - 12, rng, radius=7.5, color_rgb=page_accent)
        else:
            _paint_highlighter_wash(paper, 16, ny + 4, min(450, 16 + m_n.shape[1]), ny + m_n.shape[0] - 2, rng, color_rgb=page_accent, alpha=0.20)
        n_ink = _pick_subline_ink(rng, page_sub_ink)
        add_poly(note, _stamp_ink(paper, m_n, 16, ny, ink_rgb=n_ink), 0)
        _update_skyline_y(left_sky, m_n, 16, ny)

    ban = str(rng.choice(BANNERS))
    m_b = _render_tilted_h_line(ban, kvg_store, fonts[1], "approach_a", "thick", 80, 8.5, seed * 300)
    by = max(650, int(left_sky[:450].max()) + 30)
    swirl_col = ACCENT_PALETTE[int(rng.integers(0, len(ACCENT_PALETTE)))]
    _paint_orange_swirl(paper, 235, by + 170, 138, 115, rng, loops=1.8, radius=10.5, alpha_scale=0.68, color_rgb=swirl_col)
    add_poly(ban, _stamp_ink(paper, m_b, 12, by, ink_rgb=_pick_subline_ink(rng, page_sub_ink)), 0)
    _update_skyline_y(left_sky, m_b, 12, by)

    hb = str(rng.choice(HERO_BOTTOMS))
    m_hb = _render_tilted_h_line(hb, kvg_store, fonts[0], "approach_a", "extra_thick", 104, 8.0, seed * 310)
    hby = _place_skyline_y(left_sky, m_hb, 14, by + 60, int(rng.integers(8, 16)))
    add_poly(hb, _stamp_ink(paper, m_hb, 14, hby), 0)
    _update_skyline_y(left_sky, m_hb, 14, hby)

    hbp = str(rng.choice(HERO_PRICES))
    m_hbp = _render_tilted_h_line(hbp, kvg_store, fonts[1], "approach_b", "thick", 68, 5.0, seed * 320)
    hbpy = _place_skyline_y(left_sky, m_hbp, 240, hby + 40, int(rng.integers(6, 12)))
    if hbpy + m_hbp.shape[0] < H - 8:
        add_poly(hbp, _stamp_ink(paper, m_hbp, 240, hbpy, ink_rgb=_pick_subline_ink(rng, page_sub_ink)), 0)

    # Right packed skyline column
    rx_base = 475
    right_sky = np.zeros(W, dtype=np.int32)
    r_head = str(rng.choice(RIGHT_HEADERS))
    m_rh = _render_tilted_h_line(r_head, kvg_store, fonts[0], "approach_a", "extra_thick", 86, 6.0, seed * 400)
    add_poly(r_head, _stamp_ink(paper, m_rh, rx_base, 12), 0)
    _update_skyline_y(right_sky, m_rh, rx_base, 12)

    lines_pick = rng.choice(PACKED_LINES_POOL, size=11, replace=False).tolist()
    for i, ltxt in enumerate(lines_pick):
        m_l = _render_tilted_h_line(
            ltxt, kvg_store, fonts[i % len(fonts)], "approach_a" if i % 2 == 0 else "approach_b",
            "fine" if i % 3 != 0 else "medium", int(rng.integers(52, 60)), float(rng.uniform(5.5, 9.0)), seed * 500 + i * 19,
        )
        lx = rx_base + int(rng.integers(-10, 16))
        ly = _place_skyline_y(right_sky, m_l, lx, 20, int(rng.integers(3, 6)))
        if ly + m_l.shape[0] > 810:
            break
        if rng.random() < 0.78:
            u0, u1 = lx + int(rng.integers(50, 130)), min(W - 8, lx + int(m_l.shape[1] * rng.uniform(0.68, 0.96)))
            if u1 > u0 + 30:
                if rng.random() < 0.72:
                    _paint_orange_underline(paper, u0, ly + m_l.shape[0] - 8, u1, ly + m_l.shape[0] - 20, rng, radius=8.5, color_rgb=page_accent)
                else:
                    _paint_highlighter_wash(paper, u0, ly + 8, u1, ly + m_l.shape[0] - 4, rng, color_rgb=page_accent, alpha=0.18)
        # Occasional colored alternating line (e.g. featured daily special in red/navy/brown)
        l_ink = _pick_subline_ink(rng, page_sub_ink) if (i % 4 == 1 and rng.random() < 0.55) else (18, 18, 22)
        add_poly(ltxt, _stamp_ink(paper, m_l, lx, ly, ink_rgb=l_ink), 0)
        _update_skyline_y(right_sky, m_l, lx, ly)

    # Bottom-right circular badges + footer
    badge_y = max(int(right_sky[rx_base:].max()) + 20, 825)
    b_idxs = rng.choice(len(BADGE_TRIPLETS), size=2, replace=False)
    for b_i, bi in enumerate(b_idxs):
        bcx, bcy = 740 + b_i * 265, badge_y + 85
        _paint_orange_swirl(paper, bcx, bcy, 105, 92, rng, loops=1.45, radius=10.0, color_rgb=page_accent)
        bsky = np.zeros(W, dtype=np.int32)
        for s_i, stxt in enumerate(BADGE_TRIPLETS[int(bi)]):
            m_s = _render_tilted_h_line(stxt, kvg_store, fonts[1], "approach_a" if s_i < 2 else "approach_b", "medium" if s_i < 2 else "thick", 48 if s_i < 2 else 52, 6.0, seed * 700 + b_i * 30 + s_i)
            bx = int(bcx - m_s.shape[1] * 0.5)
            sy = (badge_y + 12) if s_i == 0 else _place_skyline_y(bsky, m_s, bx, badge_y + 12, 3)
            s_ink = _pick_subline_ink(rng, page_sub_ink) if s_i != 1 else (18, 18, 22)
            add_poly(stxt, _stamp_ink(paper, m_s, bx, sy, ink_rgb=s_ink), 0)
            _update_skyline_y(bsky, m_s, bx, sy)

    ftxt = str(rng.choice(FOOTERS))
    m_f = _render_tilted_h_line(ftxt, kvg_store, fonts[0], "approach_a", "thick", 78, 6.5, seed * 800)
    fy = min(H - m_f.shape[0] - 12, badge_y + 200)
    _paint_orange_underline(paper, 680, fy + m_f.shape[0] - 8, W - 16, fy + m_f.shape[0] - 16, rng, radius=9.5, color_rgb=page_accent)
    add_poly(ftxt, _stamp_ink(paper, m_f, 585, fy), 0)

    out_u8 = np.clip(paper, 0, 255).astype(np.uint8)
    for _ in range(30):
        cv2.circle(out_u8, (int(rng.integers(0, W)), int(rng.integers(0, H))), int(rng.integers(1, 3)), (38, 35, 36), -1, lineType=cv2.LINE_AA)
    sc = float(rng.uniform(0.72, 0.86))
    final_u8 = cv2.resize(cv2.resize(out_u8, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA), (W, H), interpolation=cv2.INTER_LINEAR)
    out_img_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(final_u8, mode="RGB").save(out_img_path)

    return {
        "page_id": page_id,
        "image_abs": str(out_img_path.resolve()),
        "split": "train",
        "hw": True,
        "gold": False,
        "layout": "chaotic_izakaya",
        "polygons": polys,
    }


def generate_grid_sushi_page(
    page_id: str,
    out_img_path: Path,
    seed: int,
    kvg_store: dict[str, list[np.ndarray]] | None = None,
    fonts: tuple[Path, ...] = DEFAULT_FONTS,
) -> dict[str, Any]:
    """Generate one wall-to-wall 3x9 extra-thick vertical grid sushi poster with 1-5px contour gaps."""
    if kvg_store is None:
        load_kanjivg_archive()
    rng = np.random.default_rng(seed)
    W, H = 1440, 1080
    paper = _make_paper(H, W, warm=bool(rng.random() < 0.35), rng=rng)
    # Page-level distractors + subline color scheme
    page_accent = ACCENT_PALETTE[int(rng.integers(0, len(ACCENT_PALETTE)))]
    page_sub_ink = SUBLINE_INK_PALETTE[int(rng.integers(1, len(SUBLINE_INK_PALETTE)))]
    _paint_paper_wear(paper, rng)
    if rng.random() < 0.65:
        _paint_watermark_sweep(paper, rng)
    if rng.random() < 0.60:
        _paint_hanko_stamp(paper, int(rng.integers(W - 95, W - 40)), int(rng.integers(45, 105)), int(rng.integers(36, 56)), rng)
    polys: list[dict[str, Any]] = []

    def add_poly(text: str, pts: list[list[float]] | None, ori: int) -> None:
        if pts is not None:
            polys.append({
                "crop_id": f"{page_id}__p{len(polys):03d}",
                "points": pts,
                "orientation_flag": ori,
                "ignore": False,
                "text": text,
            })

    h1_txt, h2_txt = GRID_HEADERS[int(rng.integers(0, len(GRID_HEADERS)))]
    m_h1 = _scale_to_fill(render_calligraphic_mask(h1_txt, font_path=fonts[0], mode="approach_a", brush_bucket="extra_thick", is_vertical=False, seed=seed + 1, glyph_size=82, slope_deg=3.0, min_gap_px=-3, max_gap_px=2), 1050, 106, 1.12)
    add_poly(h1_txt, _stamp_ink(paper, m_h1, 40, 18), 0)
    m_h2 = _scale_to_fill(render_calligraphic_mask(h2_txt, font_path=fonts[1], mode="approach_b", brush_bucket="extra_thick", is_vertical=False, seed=seed + 2, glyph_size=86, slope_deg=3.0, min_gap_px=-2, max_gap_px=2), 290, 106, 1.12)
    add_poly(h2_txt, _stamp_ink(paper, m_h2, 40 + m_h1.shape[1] + 14, 20, ink_rgb=(190, 35, 35)), 0)

    def hand_line(p0, p1, col, thick):
        xs = np.linspace(p0[0], p1[0], 20) + rng.normal(0.0, 0.7, size=20)
        ys = np.linspace(p0[1], p1[1], 20) + rng.normal(0.0, 0.7, size=20)
        cv2.polylines(paper, [np.stack([xs, ys], axis=1).astype(np.int32)], False, col, thickness=thick, lineType=cv2.LINE_AA)

    hand_line((32, 132), (W - 32, 142), (185, 36, 36), 4)
    n_rows, n_cols = 3, 9
    gx0, gy0 = 26, 148
    gw, gh = (W - 52) // n_cols, (H - 166) // n_rows
    for r in range(1, n_rows):
        hand_line((gx0, gy0 + r * gh), (gx0 + n_cols * gw, gy0 + r * gh + int(rng.integers(-3, 4))), (55, 55, 58), 2)
    for c in range(1, n_cols):
        hand_line((gx0 + c * gw, gy0 + gh), (gx0 + c * gw + int(rng.integers(-3, 4)), gy0 + n_rows * gh), (60, 60, 64), 2)

    cell_idxs = rng.choice(len(GRID_DISH_POOL), size=n_rows * n_cols, replace=False)
    for idx, di in enumerate(cell_idxs):
        main_v, side_v, top_h, bot_h = GRID_DISH_POOL[int(di)]
        r, c = divmod(idx, n_cols)
        cx0, cy0, cw, ch = gx0 + c * gw + 2, gy0 + r * gh + 2, gw - 4, gh - 4
        top_gap = int(rng.integers(1, 6)) if top_h else 0
        bot_gap = int(rng.integers(1, 6)) if bot_h else 0

        m_top = _scale_to_fill(render_calligraphic_mask(top_h, font_path=fonts[idx % len(fonts)], mode="approach_a" if idx % 2 == 0 else "approach_b", brush_bucket="thick", is_vertical=False, seed=seed + 100 + idx, glyph_size=44, slope_deg=3.0, min_gap_px=-3, max_gap_px=1), cw - 4, 42, 1.20) if top_h else None
        m_bot = _scale_to_fill(render_calligraphic_mask(bot_h, font_path=fonts[(idx + 1) % len(fonts)], mode="approach_b" if idx % 2 == 0 else "approach_a", brush_bucket="thick", is_vertical=False, seed=seed + 200 + idx, glyph_size=42, slope_deg=2.5, min_gap_px=-3, max_gap_px=1), cw - 4, 40, 1.20) if bot_h else None
        top_bh = m_top.shape[0] if m_top is not None else 0
        bot_bh = m_bot.shape[0] if m_bot is not None else 0

        avail_h = max(100, ch - (top_bh + top_gap) - (bot_bh + bot_gap))
        vy0 = cy0 + top_bh + top_gap
        g_main = 132 if len(main_v) <= 1 else (112 if len(main_v) == 2 else (96 if len(main_v) == 3 else 84))
        m_main = _scale_to_fill(render_calligraphic_mask(main_v, font_path=fonts[idx % 2], mode="approach_a" if idx % 3 != 0 else "approach_b", brush_bucket="extra_thick", is_vertical=True, seed=seed + 300 + idx, glyph_size=g_main, slope_deg=6.0, min_gap_px=-5, max_gap_px=1), int(cw * (0.72 if side_v else 0.96)), avail_h, 1.35)

        verts: list[tuple[np.ndarray, int, int]] = []
        if side_v:
            m_side = _scale_to_fill(render_calligraphic_mask(side_v, font_path=fonts[(idx + 2) % len(fonts)], mode="approach_a" if idx % 2 == 1 else "approach_b", brush_bucket="thick", is_vertical=True, seed=seed + 400 + idx, glyph_size=62, slope_deg=5.0, min_gap_px=-3, max_gap_px=1), max(34, int(cw * 0.44)), int(avail_h * 0.88), 1.30)
            gap_px = int(rng.integers(1, 5))
            main_y = vy0 + max(0, (avail_h - m_main.shape[0]) // 2)
            side_y = vy0 + int(rng.integers(0, max(1, avail_h - m_side.shape[0] + 1)))
            rel_sx = _pack_side_x(m_main, main_y, m_side, side_y, gap_px)
            tot_w = max(m_main.shape[1], rel_sx + m_side.shape[1])
            if tot_w > cw:
                sc = cw / float(tot_w)
                m_main = cv2.resize(m_main, (max(6, int(m_main.shape[1] * sc)), max(6, int(m_main.shape[0] * sc))), interpolation=cv2.INTER_AREA)
                m_side = cv2.resize(m_side, (max(6, int(m_side.shape[1] * sc)), max(6, int(m_side.shape[0] * sc))), interpolation=cv2.INTER_AREA)
                rel_sx = _pack_side_x(m_main, main_y, m_side, side_y, gap_px)
                tot_w = max(m_main.shape[1], rel_sx + m_side.shape[1])
            main_x = cx0 + max(0, (cw - tot_w) // 2)
            side_x = main_x + rel_sx
            # Optional subtle cell highlight wash behind featured cells
            if rng.random() < 0.14:
                _paint_highlighter_wash(paper, cx0 + 2, cy0 + 2, cx0 + cw - 2, cy0 + ch - 2, rng, color_rgb=page_accent, alpha=0.12)
            add_poly(main_v, _stamp_ink(paper, m_main, main_x, main_y, ori=1), 1)
            # Contrasting color on the smaller companion subline next to the main line
            side_ink = _pick_subline_ink(rng, page_sub_ink)
            add_poly(side_v, _stamp_ink(paper, m_side, side_x, side_y, ink_rgb=side_ink, ori=1), 1)
            verts.extend([(m_main, main_x, main_y), (m_side, side_x, side_y)])
        else:
            main_x = cx0 + max(0, (cw - m_main.shape[1]) // 2)
            main_y = vy0 + max(0, (avail_h - m_main.shape[0]) // 2)
            if rng.random() < 0.12:
                _paint_orange_swirl(paper, cx0 + cw * 0.5, cy0 + ch * 0.5, cw * 0.36, ch * 0.30, rng, loops=1.2, radius=7.5, alpha_scale=0.35, color_rgb=page_accent)
            add_poly(main_v, _stamp_ink(paper, m_main, main_x, main_y, ori=1), 1)
            verts.append((m_main, main_x, main_y))

        if m_top is not None:
            tx = cx0 + max(0, (cw - m_top.shape[1]) // 2)
            ty = max(cy0, _pack_top_y(m_top, tx, verts, top_gap))
            add_poly(top_h, _stamp_ink(paper, m_top, tx, ty, ink_rgb=_pick_subline_ink(rng, page_sub_ink)), 0)
        if m_bot is not None:
            bx = cx0 + max(0, (cw - m_bot.shape[1]) // 2)
            by = min(cy0 + ch - m_bot.shape[0], _pack_bot_y(m_bot, bx, verts, bot_gap))
            add_poly(bot_h, _stamp_ink(paper, m_bot, bx, by, ink_rgb=_pick_subline_ink(rng, page_sub_ink)), 0)

    out_u8 = np.clip(paper, 0, 255).astype(np.uint8)
    sc = float(rng.uniform(0.72, 0.86))
    final_u8 = cv2.resize(cv2.resize(out_u8, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA), (W, H), interpolation=cv2.INTER_LINEAR)
    out_img_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(final_u8, mode="RGB").save(out_img_path)

    return {
        "page_id": page_id,
        "image_abs": str(out_img_path.resolve()),
        "split": "train",
        "hw": True,
        "gold": False,
        "layout": "grid_sushi",
        "polygons": polys,
    }


def generate_dbnet_chaotic_dataset(
    out_dir: Path,
    num_pages: int = 200,
    chaotic_ratio: float = 0.5,
    seed: int = 20261214,
) -> Path:
    """Generate `num_pages` synthetic chaotic/grid HW menu pages and write `train_pages.jsonl`
    compatible with `scripts/detection/train_db_mobilenetv3_r5.py --chaotic-synth-jsonl`."""
    out_dir = Path(out_dir).resolve()
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    kvg_store = load_kanjivg_archive()
    records: list[dict[str, Any]] = []
    n_chaotic = int(round(num_pages * chaotic_ratio))

    for i in range(num_pages):
        is_chaotic = i < n_chaotic
        pid = f"chaotic_hw_{i:04d}" if is_chaotic else f"grid_sushi_{i:04d}"
        img_p = img_dir / f"{pid}.png"
        if is_chaotic:
            rec = generate_chaotic_izakaya_page(pid, img_p, seed=seed + i * 17, kvg_store=kvg_store)
        else:
            rec = generate_grid_sushi_page(pid, img_p, seed=seed + i * 17, kvg_store=kvg_store)
        records.append(rec)

    jsonl_p = out_dir / "train_pages.jsonl"
    jsonl_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    return jsonl_p
