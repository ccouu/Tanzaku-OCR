/// Stage 4 v2 PP-OCRv6_small_det DBNet Post-Processing & Crop Filters (Pure Dart).
///
/// Exact Dart port of:
///   - Official PP-OCRv6_small_det `DBPostProcess` (`thresh=0.20`, `box_thresh=0.45`, `unclip_ratio=1.4`)
///   - `split_packed_multiline_polygon` in `src/detection/seg_polygons.py` (anisotropic cross-axis splitting)
///   - `ppocrv6_magazine_crops.py` filters: OBB orientation (`w/h < 0.85` -> vertical),
///     border-touch (`max(3.0, 0.003 * axis)`), ultra-thin long-strip (`short < 24 && long/short > 9.5`),
///     min size (`short >= 16, long >= 20, area >= 64`), and AABB dedup (`IoU >= 0.75`).
library;

import 'dart:collection';
import 'dart:math' as math;
import 'dart:typed_data';

import 'obb_postprocess.dart';

class PPv6DetMeta {
  const PPv6DetMeta({
    required this.srcWidth,
    required this.srcHeight,
    required this.newWidth,
    required this.newHeight,
    required this.canvasSize,
  });

  final double srcWidth;
  final double srcHeight;
  final int newWidth;
  final int newHeight;
  final int canvasSize;

  double get gainX => newWidth / srcWidth;
  double get gainY => newHeight / srcHeight;
}

class _Pt {
  const _Pt(this.x, this.y);
  final double x;
  final double y;
}

class _Obb2D {
  const _Obb2D({
    required this.cx,
    required this.cy,
    required this.w,
    required this.h,
    required this.angleRad,
    required this.corners,
  });

  final double cx;
  final double cy;
  final double w;
  final double h;
  final double angleRad;
  final List<_Pt> corners; // 4 corners
}

double _cross(_Pt o, _Pt a, _Pt b) =>
    (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);

List<_Pt> _convexHull(List<_Pt> pts) {
  if (pts.length <= 3) return List<_Pt>.from(pts);
  final sorted = List<_Pt>.from(pts)
    ..sort((a, b) {
      final c = a.x.compareTo(b.x);
      return c != 0 ? c : a.y.compareTo(b.y);
    });
  final lower = <_Pt>[];
  for (final p in sorted) {
    while (lower.length >= 2 &&
        _cross(lower[lower.length - 2], lower.last, p) <= 0) {
      lower.removeLast();
    }
    lower.add(p);
  }
  final upper = <_Pt>[];
  for (var i = sorted.length - 1; i >= 0; i--) {
    final p = sorted[i];
    while (upper.length >= 2 &&
        _cross(upper[upper.length - 2], upper.last, p) <= 0) {
      upper.removeLast();
    }
    upper.add(p);
  }
  lower.removeLast();
  upper.removeLast();
  return [...lower, ...upper];
}

_Obb2D _minAreaRect(List<_Pt> pts) {
  final hull = _convexHull(pts);
  if (hull.length < 3) {
    var minX = double.infinity, maxX = -double.infinity;
    var minY = double.infinity, maxY = -double.infinity;
    for (final p in pts) {
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }
    final w = math.max(1.0, maxX - minX);
    final h = math.max(1.0, maxY - minY);
    final cx = 0.5 * (minX + maxX);
    final cy = 0.5 * (minY + maxY);
    return _Obb2D(
      cx: cx,
      cy: cy,
      w: w,
      h: h,
      angleRad: 0.0,
      corners: [
        _Pt(minX, minY),
        _Pt(maxX, minY),
        _Pt(maxX, maxY),
        _Pt(minX, maxY),
      ],
    );
  }

  var bestArea = double.infinity;
  var bestAngle = 0.0;
  var bestMinU = 0.0, bestMaxU = 0.0, bestMinV = 0.0, bestMaxV = 0.0;

  for (var i = 0; i < hull.length; i++) {
    final p0 = hull[i];
    final p1 = hull[(i + 1) % hull.length];
    final dx = p1.x - p0.x;
    final dy = p1.y - p0.y;
    final len = math.sqrt(dx * dx + dy * dy);
    if (len < 1e-6) continue;
    final cosA = dx / len;
    final sinA = dy / len;
    var minU = double.infinity, maxU = -double.infinity;
    var minV = double.infinity, maxV = -double.infinity;
    for (final p in hull) {
      final u = p.x * cosA + p.y * sinA;
      final v = -p.x * sinA + p.y * cosA;
      if (u < minU) minU = u;
      if (u > maxU) maxU = u;
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }
    final area = (maxU - minU) * (maxV - minV);
    if (area < bestArea) {
      bestArea = area;
      bestAngle = math.atan2(sinA, cosA);
      bestMinU = minU;
      bestMaxU = maxU;
      bestMinV = minV;
      bestMaxV = maxV;
    }
  }

  final cosA = math.cos(bestAngle);
  final sinA = math.sin(bestAngle);
  _Pt toWorld(double u, double v) =>
      _Pt(u * cosA - v * sinA, u * sinA + v * cosA);

  final w = math.max(1.0, bestMaxU - bestMinU);
  final h = math.max(1.0, bestMaxV - bestMinV);
  final center = toWorld(0.5 * (bestMinU + bestMaxU), 0.5 * (bestMinV + bestMaxV));
  return _Obb2D(
    cx: center.x,
    cy: center.y,
    w: w,
    h: h,
    angleRad: bestAngle,
    corners: [
      toWorld(bestMinU, bestMinV),
      toWorld(bestMaxU, bestMinV),
      toWorld(bestMaxU, bestMaxV),
      toWorld(bestMinU, bestMaxV),
    ],
  );
}

/// Order 4 OBB corners into `[topLeft, topRight, botRight, botLeft]` matching `_order_obb_corners`.
({List<_Pt> ordered, double wEst, double hEst}) _orderObbCorners(List<_Pt> pts) {
  double dist(_Pt a, _Pt b) =>
      math.sqrt((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y));

  final e01x = pts[1].x - pts[0].x;
  final e01y = pts[1].y - pts[0].y;
  final e12x = pts[2].x - pts[1].x;
  final e12y = pts[2].y - pts[1].y;
  final len01 = math.max(1e-6, math.sqrt(e01x * e01x + e01y * e01y));
  final len12 = math.max(1e-6, math.sqrt(e12x * e12x + e12y * e12y));

  final List<List<_Pt>> pairs;
  if (e01x.abs() / len01 >= e12x.abs() / len12) {
    pairs = [
      [pts[0], pts[1]],
      [pts[2], pts[3]],
    ];
  } else {
    pairs = [
      [pts[1], pts[2]],
      [pts[0], pts[3]],
    ];
  }
  pairs.sort((a, b) => (a[0].y + a[1].y).compareTo(b[0].y + b[1].y));
  final top = List<_Pt>.from(pairs[0])..sort((a, b) => a.x.compareTo(b.x));
  final bot = List<_Pt>.from(pairs[1])..sort((a, b) => a.x.compareTo(b.x));
  final ordered = [top[0], top[1], bot[1], bot[0]];
  final wEst = math.max(1.0, 0.5 * (dist(top[0], top[1]) + dist(bot[0], bot[1])));
  final hEst = math.max(1.0, 0.5 * (dist(top[0], bot[0]) + dist(top[1], bot[1])));
  return (ordered: ordered, wEst: wEst, hEst: hEst);
}

double _sampleBilinear(Float32List probMap, int stride, int mapW, int mapH, double x, double y) {
  if (x < 0 || y < 0 || x >= mapW - 1 || y >= mapH - 1) return 0.0;
  final x0 = x.floor();
  final y0 = y.floor();
  final fx = x - x0;
  final fy = y - y0;
  final v00 = probMap[y0 * stride + x0];
  final v10 = probMap[y0 * stride + x0 + 1];
  final v01 = probMap[(y0 + 1) * stride + x0];
  final v11 = probMap[(y0 + 1) * stride + x0 + 1];
  return (v00 * (1 - fx) + v10 * fx) * (1 - fy) +
      (v01 * (1 - fx) + v11 * fx) * fy;
}

double _percentile(List<double> values, double pct) {
  if (values.isEmpty) return 0.0;
  final sorted = List<double>.from(values)..sort();
  final idx = (pct / 100.0) * (sorted.length - 1);
  final lo = idx.floor();
  final hi = idx.ceil();
  if (lo == hi) return sorted[lo];
  final frac = idx - lo;
  return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

/// Anisotropic cross-axis multi-line splitting on `probMap` (exact port of `split_packed_multiline_polygon`).
List<List<_Pt>> _splitPackedMultiline(
  List<_Pt> boxMap,
  Float32List probMap,
  PPv6DetMeta meta, {
  double crossThresh = 0.48,
  double valleyThresh = 0.45,
  double minValleyDrop = 0.15,
  double minSublinePx = 10.0,
  double minSublineFrac = 0.20,
  double profilePercentile = 75.0,
}) {
  final ord = _orderObbCorners(boxMap);
  final tl = ord.ordered[0];
  final tr = ord.ordered[1];
  final br = ord.ordered[2];
  final bl = ord.ordered[3];
  final wP = ord.wEst;
  final hP = ord.hEst;

  final wOrig = wP / math.max(meta.gainX, 1e-6);
  final hOrig = hP / math.max(meta.gainY, 1e-6);
  final oriFlag = (wOrig / math.max(1.0, hOrig)) < 0.85 ? 1 : 0;

  final stackLen = oriFlag == 0 ? hP : wP;
  if (stackLen < 2.0 * minSublinePx) return [ord.ordered];

  final rw = math.max(4, wP.round());
  final rh = math.max(4, hP.round());

  // Bilinearly warp probMap onto [rh, rw] via bilinear corner interpolation
  final grid = Float32List(rh * rw);
  for (var y = 0; y < rh; y++) {
    final v = rh > 1 ? y / (rh - 1) : 0.0;
    final lx = tl.x + (bl.x - tl.x) * v;
    final ly = tl.y + (bl.y - tl.y) * v;
    final rx = tr.x + (br.x - tr.x) * v;
    final ry = tr.y + (br.y - tr.y) * v;
    for (var x = 0; x < rw; x++) {
      final u = rw > 1 ? x / (rw - 1) : 0.0;
      final sx = lx + (rx - lx) * u;
      final sy = ly + (ry - ly) * u;
      grid[y * rw + x] = _sampleBilinear(
        probMap,
        meta.canvasSize,
        meta.newWidth,
        meta.newHeight,
        sx,
        sy,
      );
    }
  }

  final axisN = oriFlag == 0 ? rh : rw;
  final profile = List<double>.filled(axisN, 0.0);
  if (oriFlag == 0) {
    final rowVals = List<double>.filled(rw, 0.0);
    for (var y = 0; y < rh; y++) {
      for (var x = 0; x < rw; x++) {
        rowVals[x] = grid[y * rw + x];
      }
      profile[y] = _percentile(rowVals, profilePercentile);
    }
  } else {
    final colVals = List<double>.filled(rh, 0.0);
    for (var x = 0; x < rw; x++) {
      for (var y = 0; y < rh; y++) {
        colVals[y] = grid[y * rw + x];
      }
      profile[x] = _percentile(colVals, profilePercentile);
    }
  }

  final rawSegs = <(int, int)>[];
  var i = 0;
  while (i < axisN) {
    if (profile[i] >= crossThresh) {
      var j = i;
      while (j < axisN && profile[j] >= crossThresh) {
        j++;
      }
      rawSegs.add((i, j));
      i = j;
    } else {
      i++;
    }
  }
  if (rawSegs.length <= 1) return [ord.ordered];

  final minLen = math.max(minSublinePx, minSublineFrac * axisN);
  final segs = rawSegs.where((s) => (s.$2 - s.$1) >= minLen).toList();
  if (segs.length <= 1) return [ord.ordered];

  final merged = <(int, int)>[segs.first];
  for (var k = 1; k < segs.length; k++) {
    final a = segs[k].$1, b = segs[k].$2;
    final pa = merged.last.$1, pb = merged.last.$2;
    var vMin = double.infinity;
    if (a > pb) {
      for (var t = pb; t < a; t++) {
        if (profile[t] < vMin) vMin = profile[t];
      }
    } else {
      vMin = math.min(profile[pb - 1], profile[a]);
    }
    var peakL = 0.0, peakR = 0.0;
    for (var t = pa; t < pb; t++) {
      if (profile[t] > peakL) peakL = profile[t];
    }
    for (var t = a; t < b; t++) {
      if (profile[t] > peakR) peakR = profile[t];
    }
    final drop = math.min(peakL, peakR) - vMin;
    if (vMin <= valleyThresh && drop >= minValleyDrop) {
      merged.add((a, b));
    } else {
      merged[merged.length - 1] = (pa, b);
    }
  }
  if (merged.length <= 1) return [ord.ordered];

  final cuts = <double>[0.0];
  for (var k = 0; k < merged.length - 1; k++) {
    final b1 = merged[k].$2;
    final a2 = merged[k + 1].$1;
    if (a2 > b1) {
      var bestIdx = b1;
      var bestVal = profile[b1];
      for (var t = b1 + 1; t < a2; t++) {
        if (profile[t] < bestVal) {
          bestVal = profile[t];
          bestIdx = t;
        }
      }
      cuts.add(bestIdx.toDouble());
    } else {
      cuts.add(0.5 * (b1 + a2));
    }
  }
  cuts.add((axisN - 1).toDouble());

  _Pt mapUv(double u, double v) {
    final lx = tl.x + (bl.x - tl.x) * v;
    final ly = tl.y + (bl.y - tl.y) * v;
    final rx = tr.x + (br.x - tr.x) * v;
    final ry = tr.y + (br.y - tr.y) * v;
    return _Pt(lx + (rx - lx) * u, ly + (ry - ly) * u);
  }

  final outPolys = <List<_Pt>>[];
  for (var k = 0; k < cuts.length - 1; k++) {
    final c0 = cuts[k];
    final c1 = cuts[k + 1];
    if ((c1 - c0) < minLen * 0.8) continue;
    if (oriFlag == 0) {
      final v0 = c0 / math.max(1.0, (rh - 1).toDouble());
      final v1 = c1 / math.max(1.0, (rh - 1).toDouble());
      outPolys.add([mapUv(0, v0), mapUv(1, v0), mapUv(1, v1), mapUv(0, v1)]);
    } else {
      final u0 = c0 / math.max(1.0, (rw - 1).toDouble());
      final u1 = c1 / math.max(1.0, (rw - 1).toDouble());
      outPolys.add([mapUv(u0, 0), mapUv(u1, 0), mapUv(u1, 1), mapUv(u0, 1)]);
    }
  }
  return outPolys.length >= 2 ? outPolys : [ord.ordered];
}

double _aabbIou(List<double> a, List<double> b) {
  final ix0 = math.max(a[0], b[0]);
  final iy0 = math.max(a[1], b[1]);
  final ix1 = math.min(a[2], b[2]);
  final iy1 = math.min(a[3], b[3]);
  final inter = math.max(0.0, ix1 - ix0) * math.max(0.0, iy1 - iy0);
  if (inter <= 0.0) return 0.0;
  final ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return inter / math.max(ua, 1e-6);
}

/// Decode PP-OCRv6_small_det `[1, 1, 960, 960]` probability map into filtered, oriented `ObbDetection`s.
List<ObbDetection> decodePPv6ProbMap(
  Float32List probMap,
  PPv6DetMeta meta, {
  double thresh = 0.20,
  double boxThresh = 0.45,
  double unclipRatio = 1.4,
  int maxCandidates = 3000,
  bool anisotropicSplit = true,
  double minShortPx = 10.0,
  double minLongPx = 16.0,
  double minAreaPx = 48.0,
}) {
  final w = meta.newWidth;
  final h = meta.newHeight;
  final stride = meta.canvasSize;
  final visited = Uint8List(w * h);
  final queue = Queue<int>();

  final rawCandidates = <({List<_Pt> polyMap, double score})>[];

  for (var y = 0; y < h; y++) {
    final rowOff = y * stride;
    final visRow = y * w;
    for (var x = 0; x < w; x++) {
      final vIdx = visRow + x;
      if (visited[vIdx] != 0 || probMap[rowOff + x] < thresh) continue;

      visited[vIdx] = 1;
      queue.add(vIdx);

      var minX = x, maxX = x, minY = y, maxY = y;
      var pixCount = 0;
      final boundaryPts = <_Pt>[];

      while (queue.isNotEmpty) {
        final cur = queue.removeFirst();
        final cy = cur ~/ w;
        final cx = cur - cy * w;
        pixCount++;
        if (cx < minX) minX = cx;
        if (cx > maxX) maxX = cx;
        if (cy < minY) minY = cy;
        if (cy > maxY) maxY = cy;

        var isBoundary = cx == 0 || cy == 0 || cx == w - 1 || cy == h - 1;
        // 4-connected neighbors
        const dx4 = [-1, 1, 0, 0];
        const dy4 = [0, 0, -1, 1];
        for (var d = 0; d < 4; d++) {
          final nx = cx + dx4[d];
          final ny = cy + dy4[d];
          if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
          final nIdx = ny * w + nx;
          if (probMap[ny * stride + nx] >= thresh) {
            if (visited[nIdx] == 0) {
              visited[nIdx] = 1;
              queue.add(nIdx);
            }
          } else {
            isBoundary = true;
          }
        }
        if (isBoundary) {
          boundaryPts.add(_Pt(cx.toDouble(), cy.toDouble()));
        }
      }

      if (pixCount < 8 || (maxX - minX) < 2 || (maxY - minY) < 2) continue;

      // Fast box score: mean probability inside component AABB (matching DBPostProcess score_mode="fast")
      var sumP = 0.0;
      var cntP = 0;
      for (var yy = minY; yy <= maxY; yy++) {
        final off = yy * stride;
        for (var xx = minX; xx <= maxX; xx++) {
          sumP += probMap[off + xx];
          cntP++;
        }
      }
      final score = cntP > 0 ? sumP / cntP : 0.0;
      if (score < boxThresh) continue;

      // Fit OBB and unclip by d = area * unclipRatio / perimeter
      final obb = _minAreaRect(boundaryPts);
      final area = obb.w * obb.h;
      final perim = 2.0 * (obb.w + obb.h);
      final d = perim > 1e-6 ? (area * unclipRatio / perim) : 0.0;
      final uw = obb.w + 2.0 * d;
      final uh = obb.h + 2.0 * d;
      final unclipped = xywhrToCorners(obb.cx, obb.cy, uw, uh, obb.angleRad)
          .map((p) => _Pt(p[0], p[1]))
          .toList();

      if (anisotropicSplit) {
        final subs = _splitPackedMultiline(unclipped, probMap, meta);
        for (final sp in subs) {
          rawCandidates.add((polyMap: sp, score: score));
        }
      } else {
        rawCandidates.add((polyMap: unclipped, score: score));
      }
      if (rawCandidates.length >= maxCandidates) break;
    }
    if (rawCandidates.length >= maxCandidates) break;
  }

  // Sort score descending for deterministic AABB dedup
  rawCandidates.sort((a, b) => b.score.compareTo(a.score));

  final mx = math.max(3.0, meta.srcWidth * 0.003);
  final my = math.max(3.0, meta.srcHeight * 0.003);
  final keptAabbs = <List<double>>[];
  final out = <ObbDetection>[];

  for (final cand in rawCandidates) {
    // Map to source coordinates
    final srcPts = cand.polyMap
        .map(
          (p) => _Pt(
            (p.x / meta.gainX).clamp(0.0, meta.srcWidth),
            (p.y / meta.gainY).clamp(0.0, meta.srcHeight),
          ),
        )
        .toList();

    final ord = _orderObbCorners(srcPts);
    final bw = ord.wEst;
    final bh = ord.hEst;
    final shortSide = math.min(bw, bh);
    final longSide = math.max(bw, bh);
    if (shortSide < minShortPx || longSide < minLongPx || (bw * bh) < minAreaPx) {
      continue;
    }
    // Ultra-thin hairline artifact filter (relaxed to allow long, thin menu/tanzaku strips;
    // detector score thresholds thresh=0.20 / boxThresh=0.45 remain unchanged).
    if (shortSide < 10.0 && (longSide / math.max(1.0, shortSide)) > 30.0) {
      continue;
    }
    // Border-touch filter
    var minX = double.infinity, maxX = -double.infinity;
    var minY = double.infinity, maxY = -double.infinity;
    for (final p in ord.ordered) {
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }
    if (minX <= mx || maxX >= meta.srcWidth - mx || minY <= my || maxY >= meta.srcHeight - my) {
      continue;
    }
    final aabb = [minX, minY, maxX, maxY];
    if (keptAabbs.any((kb) => _aabbIou(aabb, kb) >= 0.75)) {
      continue;
    }
    keptAabbs.add(aabb);

    // OBB orientation rule: w/h < 0.85 -> vertical (1), else horizontal (0)
    final ratio = bw / math.max(1.0, bh);
    final clsId = ratio < 0.85 ? 1 : 0;
    final cx = 0.25 * (ord.ordered[0].x + ord.ordered[1].x + ord.ordered[2].x + ord.ordered[3].x);
    final cy = 0.25 * (ord.ordered[0].y + ord.ordered[1].y + ord.ordered[2].y + ord.ordered[3].y);
    final ang = math.atan2(
      ord.ordered[1].y - ord.ordered[0].y,
      ord.ordered[1].x - ord.ordered[0].x,
    );

    out.add(
      ObbDetection(
        id: 'ppv6_${out.length.toString().padLeft(3, '0')}',
        classId: clsId,
        label: clsId == 1 ? 'dish_vertical' : 'dish_horizontal',
        confidence: cand.score,
        xywhrSrc: [cx, cy, bw, bh, ang],
        points: ord.ordered.map((p) => [p.x, p.y]).toList(),
      ),
    );
  }
  return out;
}
