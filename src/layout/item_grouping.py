"""Tilt-invariant 5-stage Menu Item Grouping & 2D Section Grouping engine.

Stages:
  1. Role pre-tagging (price, tier_token, heading, dish/description candidate)
  2. Local OBB basis (u_d, v_d) + virtual page deskew (theta_page mod 90 deg)
  3. Line-of-sight & asymmetric reading-order edge scoring (H right/below, V below/left)
  4. Exact Hungarian min-cost bipartite matching + 1-to-many multi-tier price expansion
     + wrapped-name & smaller-shortSide description attachment
  5. Margin confidence + 2D section assignment & lexicon/VLM category voting
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import math
import re
from typing import Any

import numpy as np

from src.layout.schema import (
    ItemGroup,
    LayoutSuggestionPage,
    RegionInput,
    RegionRole,
    SECTION_HEADING_KEYWORDS,
    SectionGroup,
)

PRICE_RE = re.compile(
    r"^(?:[¥￥]\s*)?[0-9０-９]{1,2}(?:[,，][0-9０-９]{3})+(?:\s*(?:円|税込|税抜|〜|~))?$"
    r"|^(?:[¥￥]\s*)?[0-9０-９]{2,5}\s*(?:円|税込|税抜|\(税込\)|\(税抜\)|〜|~)?$"
    r"|^(?:税込|税抜)?\s*[¥￥]\s*[0-9０-９,，]+(?:\s*円)?$"
    r"|^\(\s*[¥￥]?\s*[0-9０-９,，]+\s*円?\s*\)$"
)
UNIFORM_PRICE_RE = re.compile(r"(?:全品|各|均一|ALL)\s*[¥￥]?\s*[0-9０-９,，]+\s*円?")
TIER_TOKENS: frozenset[str] = frozenset({
    "並", "上", "特上", "特", "小", "中", "大", "特大", "メガ",
    "S", "M", "L", "LL", "R", "SS", "HOT", "ICE", "ホット", "アイス",
    "グラス", "ボトル", "デキャンタ", "カラフェ", "ジョッキ", "ピッチャー",
    "1合", "2合", "一合", "二合", "半合", "単品", "セット", "定食",
    "税込", "税抜", "1本", "2本", "3本", "5本", "ハーフ", "レギュラー",
})
JP_CHAR_RE = re.compile(r"[一-龥ぁ-んァ-ン]")


@dataclass
class _BoxGeom:
    inp: RegionInput
    pts: np.ndarray        # (4, 2) ordered corners
    cx: float
    cy: float
    long_side: float
    short_side: float
    ori: int               # 0 = horizontal, 1 = vertical
    u: np.ndarray          # unit reading direction vector (2,)
    v: np.ndarray          # unit cross-axis normal vector (2,)
    angle_rad: float       # reading-axis angle in radians
    # Virtual deskewed coordinates (filled after page angle estimation)
    dcx: float = 0.0
    dcy: float = 0.0
    dx0: float = 0.0
    dy0: float = 0.0
    dx1: float = 0.0
    dy1: float = 0.0


def _order_quad_local(pts: np.ndarray) -> np.ndarray:
    """Order 4 polygon corners around centroid in clockwise image order starting from top-left."""
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    order = np.argsort(ang)
    p = pts[order]
    # Rotate so index 0 is closest to top-left (min x + y)
    tl = int(np.argmin(p[:, 0] + p[:, 1]))
    return np.roll(p, -tl, axis=0)


def _build_box_geom(inp: RegionInput) -> _BoxGeom:
    raw = np.asarray(inp.polygon, dtype=np.float64).reshape(-1, 2)
    pts = _order_quad_local(raw[:4]) if len(raw) >= 4 else np.zeros((4, 2), dtype=np.float64)
    e01 = pts[1] - pts[0]
    e12 = pts[2] - pts[1]
    e32 = pts[2] - pts[3]
    e03 = pts[3] - pts[0]
    w_vec = 0.5 * (e01 + e32)
    h_vec = 0.5 * (e12 + e03)
    w_len = float(np.linalg.norm(w_vec))
    h_len = float(np.linalg.norm(h_vec))
    short_side = max(1.0, min(w_len, h_len))
    long_side = max(1.0, max(w_len, h_len))

    ori = int(inp.orientation_flag)
    if ori == 1:
        # Vertical reading direction: top -> bottom along longer vertical edge
        raw_u = h_vec if h_len >= w_len else w_vec
        if raw_u[1] < 0:
            raw_u = -raw_u
    else:
        # Horizontal reading direction: left -> right along longer horizontal edge
        raw_u = w_vec if w_len >= h_len else h_vec
        if raw_u[0] < 0:
            raw_u = -raw_u
    un = float(np.linalg.norm(raw_u))
    u = raw_u / un if un > 1e-6 else (np.array([0.0, 1.0]) if ori == 1 else np.array([1.0, 0.0]))
    v = np.array([-u[1], u[0]], dtype=np.float64)
    angle_rad = float(math.atan2(u[1], u[0]))
    cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
    return _BoxGeom(
        inp=inp,
        pts=pts,
        cx=cx,
        cy=cy,
        long_side=long_side,
        short_side=short_side,
        ori=ori,
        u=u,
        v=v,
        angle_rad=angle_rad,
    )


def _estimate_page_angle_rad(boxes: list[_BoxGeom]) -> float:
    """Length-weighted circular median page tilt angle modulo 90 degrees (in [-pi/4, pi/4])."""
    if not boxes:
        return 0.0
    angles: list[float] = []
    weights: list[float] = []
    for b in boxes:
        # Fold angle into [-pi/4, pi/4] so horizontal (0) and vertical (pi/2) agree
        a = b.angle_rad
        while a > math.pi / 4:
            a -= math.pi / 2
        while a < -math.pi / 4:
            a += math.pi / 2
        angles.append(a)
        weights.append(max(1.0, b.long_side))
    order = np.argsort(angles)
    w_tot = sum(weights)
    acc = 0.0
    for idx in order:
        acc += weights[idx]
        if acc >= 0.5 * w_tot:
            return float(angles[idx])
    return 0.0


def _apply_virtual_deskew(boxes: list[_BoxGeom], theta: float) -> None:
    """Rotate box coordinates by -theta into virtual upright page space (no image warp)."""
    c, s = math.cos(-theta), math.sin(-theta)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    for b in boxes:
        rp = (rot @ b.pts.T).T
        b.dcx = float(rp[:, 0].mean())
        b.dcy = float(rp[:, 1].mean())
        b.dx0 = float(rp[:, 0].min())
        b.dy0 = float(rp[:, 1].min())
        b.dx1 = float(rp[:, 0].max())
        b.dy1 = float(rp[:, 1].max())


def _match_heading_category(text: str) -> str | None:
    s = text.strip().strip("【】「」『』[]()（）・-ー〜~★☆◆◇■□●○ ")
    if not s:
        return None
    if s in SECTION_HEADING_KEYWORDS:
        return SECTION_HEADING_KEYWORDS[s]
    # Exact substring match for short decorative headings (<= 8 chars)
    if len(s) <= 8:
        for kw, cat in SECTION_HEADING_KEYWORDS.items():
            if len(kw) >= 2 and kw in s:
                return cat
    return None


# Pure category words that are almost always section headings even at moderate font size.
# Specific item names (e.g. 生ビール, ハイボール, 唐揚げ, ラーメン) only become headings
# when visually prominent (short_side >= 1.25 * page_median).
PURE_SECTION_HEADINGS: frozenset[str] = frozenset({
    "刺身", "お造り", "造り", "鮮魚", "海鮮",
    "焼き物", "焼物", "串焼き", "串焼", "焼き鳥", "焼鳥", "炭火焼", "焼肉", "鉄板",
    "揚げ物", "揚物", "麺類", "ご飯物", "御飯", "丼物", "お食事", "食事",
    "鍋物", "煮物", "汁物", "前菜", "先付", "一品", "一品料理", "おつまみ", "つまみ", "肴", "酒の肴", "冷菜",
    "日本酒", "地酒", "清酒", "焼酎", "果実酒", "お酒", "ドリンク", "お飲み物", "飲み物",
    "ソフトドリンク", "ノンアルコール", "デザート", "甘味", "スイーツ", "コース", "定食", "ランチ", "トッピング",
})


def _classify_roles(boxes: list[_BoxGeom]) -> dict[str, RegionRole]:
    med_s = float(np.median([b.short_side for b in boxes])) if boxes else 20.0
    roles: dict[str, RegionRole] = {}
    for b in boxes:
        txt = b.inp.text.strip()
        if UNIFORM_PRICE_RE.search(txt):
            roles[b.inp.crop_id] = RegionRole(role="heading", conf=0.88, source="uniform_price_header")
            continue
        if txt and PRICE_RE.match(txt) and not JP_CHAR_RE.search(re.sub(r"[円税込抜]", "", txt)):
            roles[b.inp.crop_id] = RegionRole(role="price", conf=0.98, source="regex")
            continue
        if txt in TIER_TOKENS:
            roles[b.inp.crop_id] = RegionRole(role="tier_token", conf=0.92, source="tier_lexicon")
            continue
        h_cat = _match_heading_category(txt)
        is_prominent = b.short_side >= 1.25 * med_s
        clean_s = txt.strip("【】「」『』[]()（）・-ー〜~★☆◆◇■□●○ ")
        if h_cat is not None and (is_prominent or clean_s in PURE_SECTION_HEADINGS):
            roles[b.inp.crop_id] = RegionRole(
                role="heading",
                conf=0.95 if is_prominent else 0.88,
                source="geometry+heading_lexicon" if is_prominent else "heading_lexicon",
            )
            continue
        if b.short_side >= 1.35 * med_s and len(txt) <= 10:
            roles[b.inp.crop_id] = RegionRole(role="heading", conf=0.78, source="geometry_prominence")
            continue
        roles[b.inp.crop_id] = RegionRole(role="dish_name", conf=0.80, source="geometry_default")
    return roles


def _hungarian_min_cost(cost: np.ndarray) -> list[tuple[int, int]]:
    """Exact O(N^3) Hungarian algorithm for rectangular min-cost assignment (pure NumPy)."""
    n_rows, n_cols = cost.shape
    if n_rows == 0 or n_cols == 0:
        return []
    transposed = n_rows > n_cols
    c = cost.T.copy() if transposed else cost.copy()
    nr, nc = c.shape
    u = np.zeros(nr + 1, dtype=np.float64)
    v = np.zeros(nc + 1, dtype=np.float64)
    p = np.zeros(nc + 1, dtype=np.int64)
    way = np.zeros(nc + 1, dtype=np.int64)

    for i in range(1, nr + 1):
        p[0] = i
        j0 = 0
        minv = np.full(nc + 1, np.inf, dtype=np.float64)
        used = np.zeros(nc + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = np.inf
            j1 = 0
            for j in range(1, nc + 1):
                if not used[j]:
                    cur = c[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(nc + 1):
                if used[j]:
                    u[int(p[j])] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    pairs: list[tuple[int, int]] = []
    for j in range(1, nc + 1):
        if p[j] > 0:
            r_idx = int(p[j]) - 1
            c_idx = j - 1
            pairs.append((c_idx, r_idx) if transposed else (r_idx, c_idx))
    return pairs


def _line_of_sight_clear(
    d: _BoxGeom,
    p: _BoxGeom,
    blockers: list[_BoxGeom],
    mode: str,
) -> bool:
    """Verify no intervening dish/heading lies directly between `d` and `p` in local basis."""
    delta = np.array([p.cx - d.cx, p.cy - d.cy], dtype=np.float64)
    dist = float(np.linalg.norm(delta))
    if dist < 1e-6:
        return True
    axis = delta / dist
    norm = np.array([-axis[1], axis[0]], dtype=np.float64)
    corridor_half = 0.55 * min(d.short_side, p.short_side)
    for b in blockers:
        if b.inp.crop_id in (d.inp.crop_id, p.inp.crop_id):
            continue
        bd = np.array([b.cx - d.cx, b.cy - d.cy], dtype=np.float64)
        proj = float(np.dot(bd, axis))
        if 0.15 * dist < proj < 0.85 * dist:
            perp = abs(float(np.dot(bd, norm)))
            if perp < corridor_half:
                return False
    return True


def _dish_price_edge_cost(
    d: _BoxGeom,
    p: _BoxGeom,
    blockers: list[_BoxGeom],
    *,
    max_cost: float = 3.2,
) -> float | None:
    """Compute asymmetric reading-order edge cost in `d`'s local rotated basis (tilt-invariant)."""
    # Scale consistency (avoid linking tiny footnote to huge banner across perspective)
    scale_ratio = max(d.short_side, p.short_side) / max(1.0, min(d.short_side, p.short_side))
    if scale_ratio > 2.6:
        return None

    # Angle consistency modulo 90 deg (supports mixed-ori price below vertical dish)
    ang_diff = abs((d.angle_rad - p.angle_rad + math.pi / 4) % (math.pi / 2) - math.pi / 4)
    if ang_diff > math.radians(18.0):
        return None

    delta = np.array([p.cx - d.cx, p.cy - d.cy], dtype=np.float64)
    s = max(4.0, d.short_side)
    along = float(np.dot(delta, d.u))
    cross = float(np.dot(delta, d.v))

    candidates: list[tuple[float, str]] = []
    if d.ori == 0:
        # 1. Horizontal same-line right: dish -> price
        gap_x = along - 0.5 * (d.long_side + p.long_side)
        if along > 0.0 and gap_x >= -0.5 * s and abs(cross) <= 0.80 * s and gap_x <= 18.0 * s:
            # Bidirectional ray check (helps under 3D table perspective!)
            cross_p = abs(float(np.dot(-delta, p.v))) / max(4.0, p.short_side)
            align_term = 0.5 * (abs(cross) / s + cross_p)
            cost = 1.6 * align_term + 0.14 * max(0.0, gap_x) / s
            candidates.append((cost, "h_right"))
        # 2. Below-dish price (photo-grid / card menus): cross > 0 is downward in image coords
        gap_y = cross - 0.5 * (d.short_side + p.short_side)
        if 0.0 <= gap_y <= 2.0 * s and abs(along) <= 0.65 * d.long_side:
            cost = 0.95 + 0.9 * (abs(along) / max(1.0, d.long_side)) + 0.45 * (gap_y / s)
            candidates.append((cost, "h_below"))
    else:
        # 1. Vertical same-column below: dish ↓ price
        gap_y = along - 0.5 * (d.long_side + p.long_side)
        if along > 0.0 and gap_y >= -0.5 * s and abs(cross) <= 0.85 * s and gap_y <= 10.0 * s:
            align_term = abs(cross) / s
            cost = 1.5 * align_term + 0.18 * max(0.0, gap_y) / s
            candidates.append((cost, "v_below"))
        # 2. Traditional R->L vertical: price immediately to the left (cross > 0 since u=(0,1), v=(-1,0))
        gap_left = cross - 0.5 * (d.short_side + p.short_side)
        if 0.0 <= gap_left <= 1.6 * s and abs(along) <= 0.70 * d.long_side:
            cost = 0.85 + 0.8 * (abs(along) / max(1.0, d.long_side)) + 0.45 * (gap_left / s)
            candidates.append((cost, "v_left"))

    if not candidates:
        return None
    best_cost, best_mode = min(candidates, key=lambda x: x[0])
    if best_cost > max_cost:
        return None
    if not _line_of_sight_clear(d, p, blockers, best_mode):
        return None
    return best_cost


def group_menu_page(
    regions: list[RegionInput],
    *,
    page_id: str,
    split: str = "train",
    crop_policy_version: str = "ppv6_poly960_v2_fsplit",
    term_categories: dict[str, list[str]] | None = None,
    vlm_model: str | None = None,
) -> LayoutSuggestionPage:
    """Run full 5-stage tilt-invariant item & 2D section grouping on a menu page."""
    boxes = [_build_box_geom(r) for r in regions]
    by_id = {b.inp.crop_id: b for b in boxes}
    theta_page = _estimate_page_angle_rad(boxes)
    _apply_virtual_deskew(boxes, theta_page)

    roles = _classify_roles(boxes)
    headings = [b for b in boxes if roles[b.inp.crop_id].role == "heading"]
    prices = [b for b in boxes if roles[b.inp.crop_id].role == "price"]
    tiers = [b for b in boxes if roles[b.inp.crop_id].role == "tier_token"]
    texts = [b for b in boxes if roles[b.inp.crop_id].role == "dish_name"]

    # Stage 1b: Identify descriptions (smaller shortSide directly below [H] or left [V] of a larger dish)
    desc_parent: dict[str, str] = {}
    for cand in texts:
        best_p: tuple[float, str] | None = None
        for parent in texts:
            if parent.inp.crop_id == cand.inp.crop_id:
                continue
            if cand.short_side >= 0.80 * parent.short_side:
                continue
            delta = np.array([cand.cx - parent.cx, cand.cy - parent.cy], dtype=np.float64)
            s = max(4.0, parent.short_side)
            along = float(np.dot(delta, parent.u))
            cross = float(np.dot(delta, parent.v))
            gap = cross - 0.5 * (parent.short_side + cand.short_side)
            if -0.2 * s <= gap <= 1.3 * s and abs(along) <= 0.65 * parent.long_side:
                score = gap / s + 0.5 * abs(along) / max(1.0, parent.long_side)
                if best_p is None or score < best_p[0]:
                    best_p = (score, parent.inp.crop_id)
        if best_p is not None:
            desc_parent[cand.inp.crop_id] = best_p[1]
            roles[cand.inp.crop_id] = RegionRole(role="description", conf=0.84, source="geometry_smaller_neighbor")

    dishes = [b for b in texts if b.inp.crop_id not in desc_parent]
    blockers = dishes + headings

    # Stage 3 & 4a: Exact Hungarian min-cost bipartite matching (dishes <-> prices)
    BIG = 1e6
    n_d, n_p = len(dishes), len(prices)
    cost_mat = np.full((n_d, n_p), BIG, dtype=np.float64)
    for i, d in enumerate(dishes):
        for j, p in enumerate(prices):
            c = _dish_price_edge_cost(d, p, blockers)
            if c is not None:
                cost_mat[i, j] = c

    assigned_price_to_dish: dict[str, str] = {}
    dish_to_prices: dict[str, list[str]] = {d.inp.crop_id: [] for d in dishes}
    dish_margin: dict[str, float] = {d.inp.crop_id: 1.0 for d in dishes}

    if n_d > 0 and n_p > 0:
        for i, j in _hungarian_min_cost(cost_mat):
            if cost_mat[i, j] < BIG * 0.5:
                did = dishes[i].inp.crop_id
                pid = prices[j].inp.crop_id
                assigned_price_to_dish[pid] = did
                dish_to_prices[did].append(pid)
                # Compute margin against second-best dish for this price
                col_costs = sorted(cost_mat[:, j])
                second = col_costs[1] if len(col_costs) > 1 and col_costs[1] < BIG * 0.5 else cost_mat[i, j] + 1.0
                dish_margin[did] = round(float(second - cost_mat[i, j]), 3)

    # Stage 4b: 1-to-Many multi-tier price expansion (collinear extra prices on same dish row/col)
    for j, p in enumerate(prices):
        pid = p.inp.crop_id
        if pid in assigned_price_to_dish:
            continue
        best_extra: tuple[float, str] | None = None
        for i, d in enumerate(dishes):
            if not dish_to_prices[d.inp.crop_id]:
                continue
            # Allow passing through already-linked sibling prices on the same dish
            c = _dish_price_edge_cost(d, p, blockers, max_cost=4.2)
            if c is not None and (best_extra is None or c < best_extra[0]):
                best_extra = (c, d.inp.crop_id)
        if best_extra is not None:
            assigned_price_to_dish[pid] = best_extra[1]
            dish_to_prices[best_extra[1]].append(pid)

    # Attach tier tokens (並/上/特上, グラス/ボトル) to nearest price
    price_tier: dict[str, str] = {}
    for t in tiers:
        best_tp: tuple[float, str] | None = None
        for p in prices:
            dist = math.hypot(t.cx - p.cx, t.cy - p.cy) / max(4.0, p.short_side)
            if dist <= 3.5 and (best_tp is None or dist < best_tp[0]):
                best_tp = (dist, p.inp.crop_id)
        if best_tp is not None:
            price_tier[best_tp[1]] = t.inp.text.strip()

    # Stage 4c: Merge wrapped 2-line dish names (line1 has no price, line2 directly below has price & similar size)
    merged_into: dict[str, str] = {}
    dish_names: dict[str, list[str]] = {d.inp.crop_id: [d.inp.crop_id] for d in dishes}
    for d1 in dishes:
        if dish_to_prices[d1.inp.crop_id]:
            continue
        best_d2: tuple[float, _BoxGeom] | None = None
        for d2 in dishes:
            if d2.inp.crop_id == d1.inp.crop_id or not dish_to_prices[d2.inp.crop_id]:
                continue
            if d1.ori != d2.ori:
                continue
            sr = max(d1.short_side, d2.short_side) / max(1.0, min(d1.short_side, d2.short_side))
            if sr > 1.30:
                continue
            delta = np.array([d2.cx - d1.cx, d2.cy - d1.cy], dtype=np.float64)
            s = max(4.0, d1.short_side)
            cross = float(np.dot(delta, d1.v))
            gap = cross - 0.5 * (d1.short_side + d2.short_side)
            along = abs(float(np.dot(delta, d1.u)))
            if -0.15 * s <= gap <= 0.75 * s and along <= 0.50 * max(d1.long_side, d2.long_side):
                if best_d2 is None or gap < best_d2[0]:
                    best_d2 = (gap, d2)
        if best_d2 is not None:
            d2_id = best_d2[1].inp.crop_id
            dish_names[d2_id].insert(0, d1.inp.crop_id)
            merged_into[d1.inp.crop_id] = d2_id

    # Build ItemGroups
    item_groups: list[ItemGroup] = []
    item_anchor: dict[str, _BoxGeom] = {}
    for idx, d in enumerate(dishes):
        did = d.inp.crop_id
        if did in merged_into:
            continue
        descs = [cid for cid, pid in desc_parent.items() if pid == did or pid in dish_names[did]]
        pids = dish_to_prices[did]
        tmap = {pid: price_tier[pid] for pid in pids if pid in price_tier}
        margin = dish_margin.get(did, 1.0)
        needs_rev = bool((pids and margin < 0.35) or (not pids and len(prices) > 0))
        iid = f"item_{len(item_groups) + 1:03d}"
        item_groups.append(
            ItemGroup(
                item_id=iid,
                section_id=None,
                name_ids=dish_names[did],
                desc_ids=descs,
                price_ids=pids,
                tier_map=tmap,
                edge_margin=margin,
                needs_review=needs_rev,
            )
        )
        item_anchor[iid] = d

    # Stage 5: 2D Section Grouping (in virtual deskewed page space) + Category Voting
    sections: list[SectionGroup] = []
    if headings:
        # Sort headings top-to-bottom, right-to-left (matches both H and V Japanese menus)
        sorted_h = sorted(headings, key=lambda h: (round(h.dcy / max(1.0, h.short_side * 2.0)), -h.dcx))
        for si, h in enumerate(sorted_h):
            h_cat = _match_heading_category(h.inp.text) or "other"
            uniform_p = [h.inp.crop_id] if UNIFORM_PRICE_RE.search(h.inp.text) else []
            sections.append(
                SectionGroup(
                    section_id=f"sec_{si + 1:02d}",
                    heading_ids=[h.inp.crop_id],
                    category=h_cat,
                    uniform_price_ids=uniform_p,
                    source="heading_lexicon" if h_cat != "other" else "geometry_heading",
                )
            )
        # Assign each item to the nearest heading ABOVE it (or to its right for vertical columns)
        for item in item_groups:
            anc = item_anchor[item.item_id]
            best_sec: tuple[float, int] | None = None
            for si, h in enumerate(sorted_h):
                dy = anc.dcy - h.dcy
                dx = anc.dcx - h.dcx
                if dy >= -0.5 * h.short_side:
                    dist = dy + 0.85 * abs(dx)
                    if best_sec is None or dist < best_sec[0]:
                        best_sec = (dist, si)
            if best_sec is None:
                best_sec = (0.0, 0)
            sec = sections[best_sec[1]]
            item.section_id = sec.section_id
            sec.item_ids.append(item.item_id)
    else:
        sec = SectionGroup(
            section_id="sec_01",
            heading_ids=[],
            category="other",
            item_ids=[it.item_id for it in item_groups],
            source="single_section_default",
        )
        for it in item_groups:
            it.section_id = sec.section_id
        sections.append(sec)

    # Category voting from term_categories (from lexicon_index_v4 / culinary_menu_v4.db)
    if term_categories:
        item_by_id = {it.item_id: it for it in item_groups}
        for sec in sections:
            votes: Counter[str] = Counter()
            for iid in sec.item_ids:
                it = item_by_id[iid]
                for cid in it.name_ids:
                    txt = by_id[cid].inp.text.strip()
                    for term, cats in term_categories.items():
                        if term and len(term) >= 2 and term in txt:
                            for c in cats:
                                votes[c] += 1
            if votes:
                tot = sum(votes.values())
                sec.category_candidates = [
                    {"category": c, "score": round(cnt / tot, 3)}
                    for c, cnt in votes.most_common(3)
                ]
                if sec.category == "other":
                    sec.category = votes.most_common(1)[0][0]
                    sec.source = "term_category_vote"

    return LayoutSuggestionPage(
        page_id=page_id,
        split=split,
        crop_policy_version=crop_policy_version,
        provenance={
            "geometry_algo": "layout_align_v1",
            "page_tilt_deg": round(math.degrees(theta_page), 2),
            "vlm_model": vlm_model,
            "candidate_only": True,
            "created_utc": datetime.now(timezone.utc).isoformat(),
        },
        region_roles=roles,
        sections=sections,
        item_groups=item_groups,
    )
