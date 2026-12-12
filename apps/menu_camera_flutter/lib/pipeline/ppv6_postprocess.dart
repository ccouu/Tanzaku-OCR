/// Stage 4 v2 PP-OCRv6_small_det DBNet Post-Processing & Crop Filters (Pure Dart).
///
/// Exact Dart port of:
///   - Official PP-OCRv6_small_det `DBPostProcess` (`thresh=0.20`, `box_thresh=0.45`, `unclip_ratio=1.4`)
///   - `split_packed_multiline_polygon` and `split_mixed_fontsize_polygon` in
///     `src/detection/seg_polygons.py` (anisotropic cross-axis + along-axis font-size splitting)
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
  double crossThresh = 0.70,
  double valleyThresh = 0.65,
  double minValleyDrop = 0.10,
  double minSublinePx = 4.0,
  double minSublineFrac = 0.10,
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

double _histMedian(Int32List hist, int total) {
  if (total <= 0) return 0.0;
  final mid1 = (total - 1) ~/ 2;
  final mid2 = total ~/ 2;
  var acc = 0;
  var v1 = 0;
  var v2 = 0;
  var found1 = false;
  for (var val = 1; val < hist.length; val++) {
    final c = hist[val];
    if (c == 0) continue;
    acc += c;
    if (!found1 && acc > mid1) {
      v1 = val;
      found1 = true;
    }
    if (acc > mid2) {
      v2 = val;
      break;
    }
  }
  return 0.5 * (v1 + v2);
}

double _histL1(Int32List hist, double center) {
  var err = 0.0;
  for (var val = 1; val < hist.length; val++) {
    final c = hist[val];
    if (c != 0) {
      err += c * (val.toDouble() - center).abs();
    }
  }
  return err;
}

/// Along-axis font-size step-change splitting on `probMap` (exact port of `split_mixed_fontsize_polygon`).
List<List<_Pt>> _splitMixedFontSize(
  List<_Pt> boxMap,
  Float32List probMap,
  PPv6DetMeta meta, {
  int? orientationFlag,
  double activeThresh = 0.50,
  double colPeakThresh = 0.45,
  double valleyThresh = 0.45,
  double minValleyDrop = 0.15,
  double supportThresh = 0.30,
  double minRatio = 1.60,
  double minSustainedAspect = 1.8,
  double searchMarginFrac = 0.15,
  int maxDepth = 2,
  double padFrac = 0.10,
  double minPadPx = 1.0,
}) {
  final ord = _orderObbCorners(boxMap);
  if (maxDepth <= 0) return [ord.ordered];

  final tl = ord.ordered[0];
  final tr = ord.ordered[1];
  final br = ord.ordered[2];
  final bl = ord.ordered[3];
  final wP = ord.wEst;
  final hP = ord.hEst;

  final int oriFlag;
  if (orientationFlag != null) {
    oriFlag = orientationFlag;
  } else {
    final wOrig = wP / math.max(meta.gainX, 1e-6);
    final hOrig = hP / math.max(meta.gainY, 1e-6);
    oriFlag = (wOrig / math.max(1.0, hOrig)) < 0.85 ? 1 : 0;
  }

  final rw = math.max(4, wP.round());
  final rh = math.max(4, hP.round());
  final lenU = oriFlag == 0 ? rw : rh;
  final lenV = oriFlag == 0 ? rh : rw;
  if (lenU < 8 || lenV < 4) return [ord.ordered];

  // Bilinearly warp probMap onto [rh, rw]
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

  double uvAt(int u, int v) =>
      oriFlag == 0 ? grid[v * rw + u] : grid[u * rw + v];

  final pMax = Float32List(lenU);
  final hActive = Int32List(lenU);
  for (var u = 0; u < lenU; u++) {
    var colMax = 0.0;
    for (var v = 0; v < lenV; v++) {
      final val = uvAt(u, v);
      if (val > colMax) colMax = val;
    }
    pMax[u] = colMax;
    if (colMax < colPeakThresh) continue;
    var vMin = -1;
    var vMax = -1;
    for (var v = 0; v < lenV; v++) {
      if (uvAt(u, v) >= activeThresh) {
        if (vMin < 0) vMin = v;
        vMax = v;
      }
    }
    if (vMin >= 0) {
      hActive[u] = vMax - vMin + 1;
    }
  }

  final uLo = math.max(1, (searchMarginFrac * lenU).floor());
  final uHi = math.min(lenU - 2, ((1.0 - searchMarginFrac) * lenU).ceil());
  if (uLo >= uHi) return [ord.ordered];

  final leftHist = Int32List(lenV + 1);
  final rightHist = Int32List(lenV + 1);
  var leftCnt = 0;
  var rightCnt = 0;
  for (var u = 0; u < lenU; u++) {
    final hv = hActive[u];
    if (hv > 0) {
      rightHist[hv]++;
      rightCnt++;
    }
  }
  if (rightCnt < 6) return [ord.ordered];

  final hAll = _histMedian(rightHist, rightCnt);
  final errUnsplit = _histL1(rightHist, hAll);

  for (var u = 0; u < uLo; u++) {
    final hv = hActive[u];
    if (hv > 0) {
      rightHist[hv]--;
      rightCnt--;
      leftHist[hv]++;
      leftCnt++;
    }
  }

  var bestU = -1;
  var bestErr = double.infinity;
  var bestRatio = 0.0;
  var bestHl = 0.0;
  var bestHr = 0.0;

  for (var u = uLo; u <= uHi; u++) {
    if (leftCnt >= 3 && rightCnt >= 3) {
      final hL = _histMedian(leftHist, leftCnt);
      final hR = _histMedian(rightHist, rightCnt);
      final loH = math.min(hL, hR);
      final hiH = math.max(hL, hR);
      if (loH >= 1.0) {
        final ratio = hiH / loH;
        if (ratio >= minRatio &&
            u.toDouble() >= minSustainedAspect * hL &&
            (lenU - u).toDouble() >= minSustainedAspect * hR) {
          final err = _histL1(leftHist, hL) + _histL1(rightHist, hR);
          if (err < bestErr - 1e-6 ||
              ((err - bestErr).abs() <= 1e-6 && ratio > bestRatio)) {
            bestErr = err;
            bestU = u;
            bestRatio = ratio;
            bestHl = hL;
            bestHr = hR;
          }
        }
      }
    }
    final hv = hActive[u];
    if (hv > 0) {
      rightHist[hv]--;
      rightCnt--;
      leftHist[hv]++;
      leftCnt++;
    }
  }

  if (bestU < 0 || (errUnsplit > 1e-6 && bestErr > 0.75 * errUnsplit)) {
    return [ord.ordered];
  }

  // Snap bestU to the cleanest local valley of pMax(u)
  final snapRad = math.max(3, (0.4 * math.min(bestHl, bestHr)).round());
  final wLo = math.max(uLo, bestU - snapRad);
  final wHi = math.min(uHi, bestU + snapRad);
  var minP = double.infinity;
  for (var u = wLo; u <= wHi; u++) {
    if (pMax[u] < minP) minP = pMax[u];
  }
  final runs = <List<int>>[];
  for (var u = wLo; u <= wHi; u++) {
    if (pMax[u] <= minP + 0.02) {
      if (runs.isEmpty || u > runs.last.last + 1) {
        runs.add([u]);
      } else {
        runs.last.add(u);
      }
    }
  }
  if (runs.isEmpty) return [ord.ordered];
  var bestRun = runs.first;
  var bestDist = (0.5 * (bestRun.first + bestRun.last) - bestU).abs();
  for (var k = 1; k < runs.length; k++) {
    final d = (0.5 * (runs[k].first + runs[k].last) - bestU).abs();
    if (d < bestDist) {
      bestDist = d;
      bestRun = runs[k];
    }
  }
  final uStar = (0.5 * (bestRun.first + bestRun.last)).round();

  // Re-verify ratio and sustained length at snapped uStar
  final lHist = Int32List(lenV + 1);
  final rHist = Int32List(lenV + 1);
  var lCnt = 0;
  var rCnt = 0;
  for (var u = 0; u < uStar; u++) {
    final hv = hActive[u];
    if (hv > 0) {
      lHist[hv]++;
      lCnt++;
    }
  }
  for (var u = uStar; u < lenU; u++) {
    final hv = hActive[u];
    if (hv > 0) {
      rHist[hv]++;
      rCnt++;
    }
  }
  if (lCnt < 3 || rCnt < 3) return [ord.ordered];
  final hL = _histMedian(lHist, lCnt);
  final hR = _histMedian(rHist, rCnt);
  if (math.min(hL, hR) < 1.0) return [ord.ordered];
  if ((math.max(hL, hR) / math.min(hL, hR)) < minRatio) return [ord.ordered];
  if (uStar.toDouble() < minSustainedAspect * hL ||
      (lenU - uStar).toDouble() < minSustainedAspect * hR) {
    return [ord.ordered];
  }

  // Valley guardrail: never slice through a kanji glyph
  final pAtCut = pMax[uStar];
  final peakWin = math.max(4, (0.8 * math.max(hL, hR)).round());
  var peakL = 0.0;
  for (var u = math.max(0, uStar - peakWin); u < uStar; u++) {
    if (pMax[u] > peakL) peakL = pMax[u];
  }
  var peakR = 0.0;
  for (var u = uStar + 1; u < math.min(lenU, uStar + 1 + peakWin); u++) {
    if (pMax[u] > peakR) peakR = pMax[u];
  }
  final isCleanValley = pAtCut <= valleyThresh ||
      (math.min(peakL, peakR) - pAtCut) >= minValleyDrop;
  if (!isCleanValley) return [ord.ordered];

  _Pt mapUv(double nx, double ny) {
    final lx = tl.x + (bl.x - tl.x) * ny;
    final ly = tl.y + (bl.y - tl.y) * ny;
    final rx = tr.x + (br.x - tr.x) * ny;
    final ry = tr.y + (br.y - tr.y) * ny;
    return _Pt(lx + (rx - lx) * nx, ly + (ry - ly) * nx);
  }

  List<_Pt>? tightHalfPoly(int u0, int u1, int supU0, int supU1) {
    if (u1 <= u0 || supU1 <= supU0) return null;
    var vMin = -1;
    var vMax = -1;
    for (var v = 0; v < lenV; v++) {
      var rowPeak = 0.0;
      for (var u = supU0; u < supU1; u++) {
        final val = uvAt(u, v);
        if (val > rowPeak) rowPeak = val;
      }
      if (rowPeak >= supportThresh) {
        if (vMin < 0) vMin = v;
        vMax = v;
      }
    }
    if (vMin < 0) return null;
    final hSup = (vMax - vMin + 1).toDouble();
    final pad = math.max(minPadPx, padFrac * hSup);
    final v0 = math.max(0.0, vMin.toDouble() - pad);
    final v1 = math.min((lenV - 1).toDouble(), vMax.toDouble() + pad);
    if ((v1 - v0) < 2.0) return null;

    final denomX = math.max(1.0, (rw - 1).toDouble());
    final denomY = math.max(1.0, (rh - 1).toDouble());
    if (oriFlag == 0) {
      final x0 = u0 / denomX;
      final x1 = u1 / denomX;
      final y0 = v0 / denomY;
      final y1 = v1 / denomY;
      return [mapUv(x0, y0), mapUv(x1, y0), mapUv(x1, y1), mapUv(x0, y1)];
    } else {
      final x0 = v0 / denomX;
      final x1 = v1 / denomX;
      final y0 = u0 / denomY;
      final y1 = u1 / denomY;
      return [mapUv(x0, y0), mapUv(x1, y0), mapUv(x1, y1), mapUv(x0, y1)];
    }
  }

  final leftPoly = tightHalfPoly(0, uStar, 0, math.max(1, uStar));
  final rightPoly =
      tightHalfPoly(uStar, lenU - 1, math.min(lenU - 1, uStar + 1), lenU);
  if (leftPoly == null || rightPoly == null) return [ord.ordered];

  if (maxDepth <= 1) return [leftPoly, rightPoly];

  final out = <List<_Pt>>[];
  for (final sub in [leftPoly, rightPoly]) {
    out.addAll(
      _splitMixedFontSize(
        sub,
        probMap,
        meta,
        orientationFlag: oriFlag,
        activeThresh: activeThresh,
        colPeakThresh: colPeakThresh,
        valleyThresh: valleyThresh,
        minValleyDrop: minValleyDrop,
        supportThresh: supportThresh,
        minRatio: minRatio,
        minSustainedAspect: minSustainedAspect,
        searchMarginFrac: searchMarginFrac,
        maxDepth: maxDepth - 1,
        padFrac: padFrac,
        minPadPx: minPadPx,
      ),
    );
  }
  return out;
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

/// Cut touching parallel lines ('H', 'n', 'h', slanted arches) on a binary mask (`w * h`)
/// by fitting a clamped diagonal seam `x(y) = slope * y + intercept` through gap-row midpoints.
/// Exact Dart port of `cut_touching_bridges_mask` (`P_diag_r62_p72`) in `db_mobilenetv3.py`.
void cutDiagonalGapMask(
  Uint8List mask,
  int w,
  int h, {
  required bool isVertical,
  int minRunPx = 4,
  int minGapRows = 10,
  int minLegPx = 20,
  double minLegFrac = 0.28,
  double maxConnectRatio = 0.62,
  int maxConnectPx = 72,
  double minAlongOverlap = 0.25,
  double maxSlope = 0.45,
  int maxDepth = 2,
}) {
  final nPix = w * h;
  if (nPix <= 0) return;
  final labels = Int32List(nPix);
  final bfsQueue = Int32List(nPix);
  const dx8 = [-1, 0, 1, -1, 1, -1, 0, 1];
  const dy8 = [-1, -1, -1, 0, 0, 1, 1, 1];

  for (var depth = 0; depth < maxDepth; depth++) {
    var changed = false;
    labels.fillRange(0, nPix, 0);
    var nextLabel = 0;

    for (var sy = 0; sy < h; sy++) {
      final sRow = sy * w;
      for (var sx = 0; sx < w; sx++) {
        final sIdx = sRow + sx;
        if (mask[sIdx] == 0 || labels[sIdx] != 0) continue;

        final lbl = ++nextLabel;
        var qHead = 0;
        var qTail = 0;
        labels[sIdx] = lbl;
        bfsQueue[qTail++] = sIdx;

        var minX = sx, maxX = sx, minY = sy, maxY = sy;
        while (qHead < qTail) {
          final cur = bfsQueue[qHead++];
          final cy = cur ~/ w;
          final cx = cur - cy * w;
          if (cx < minX) minX = cx;
          if (cx > maxX) maxX = cx;
          if (cy < minY) minY = cy;
          if (cy > maxY) maxY = cy;
          for (var d = 0; d < 8; d++) {
            final nx = cx + dx8[d];
            final ny = cy + dy8[d];
            if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
            final nIdx = ny * w + nx;
            if (mask[nIdx] != 0 && labels[nIdx] == 0) {
              labels[nIdx] = lbl;
              bfsQueue[qTail++] = nIdx;
            }
          }
        }

        final bw = maxX - minX + 1;
        final bh = maxY - minY + 1;
        final L = isVertical ? bh : bw;
        final C = isVertical ? bw : bh;
        if (L < 28 || C < 14) continue;

        // Accessor in local reading-axis (r in 0..L-1) x cross-axis (c in 0..C-1) frame
        bool isOn(int r, int c) {
          final gx = isVertical ? (minX + c) : (minX + r);
          final gy = isVertical ? (minY + r) : (minY + c);
          return labels[gy * w + gx] == lbl;
        }

        // 1. Collect gap-row midpoints (rows with >=2 runs of width >= minRunPx)
        var gapCount = 0;
        var minGapY = L;
        var maxGapY = -1;
        var sumY = 0.0;
        var sumX = 0.0;
        final gapYs = <int>[];
        final gapXs = <double>[];

        for (var r = 0; r < L; r++) {
          var prevEnd = -1;
          var bestGapW = -1;
          var bestMid = 0.0;
          var runStart = -1;
          var validRuns = 0;

          for (var c = 0; c <= C; c++) {
            final on = c < C && isOn(r, c);
            if (on) {
              if (runStart < 0) runStart = c;
            } else if (runStart >= 0) {
              final runEnd = c - 1;
              if (runEnd - runStart + 1 >= minRunPx) {
                if (validRuns > 0) {
                  final gw = runStart - prevEnd;
                  if (gw > bestGapW) {
                    bestGapW = gw;
                    bestMid = 0.5 * (prevEnd + runStart);
                  }
                }
                prevEnd = runEnd;
                validRuns++;
              }
              runStart = -1;
            }
          }
          if (validRuns >= 2 && bestGapW > 0) {
            gapCount++;
            if (r < minGapY) minGapY = r;
            if (r > maxGapY) maxGapY = r;
            sumY += r;
            sumX += bestMid;
            gapYs.add(r);
            gapXs.add(bestMid);
          }
        }

        if (gapCount < minGapRows) continue;

        // 2. OLS linear fit x(y) = slope * y + intercept, clamped to [-maxSlope, +maxSlope]
        final meanY = sumY / gapCount;
        final meanX = sumX / gapCount;
        var slope = 0.0;
        if (maxGapY - minGapY >= 4) {
          var num = 0.0;
          var den = 0.0;
          for (var i = 0; i < gapCount; i++) {
            final dy = gapYs[i] - meanY;
            num += dy * (gapXs[i] - meanX);
            den += dy * dy;
          }
          if (den > 1e-6) {
            slope = (num / den).clamp(-maxSlope, maxSlope);
          }
        }
        final intercept = meanX - slope * meanY;

        // 3. Measure exact connecting pixels along diagonal + left/right leg spans
        var onDiag = 0;
        var leftCount = 0, leftFirst = -1, leftLast = -1;
        var rightCount = 0, rightFirst = -1, rightLast = -1;
        final seamXs = Int32List(L);

        for (var r = 0; r < L; r++) {
          final cx = (slope * r + intercept).round();
          seamXs[r] = cx;
          if (cx >= 0 && cx < C) {
            if (isOn(r, cx)) onDiag++;
            var hasL = false;
            for (var c = 0; c < cx; c++) {
              if (isOn(r, c)) {
                hasL = true;
                break;
              }
            }
            if (hasL) {
              leftCount++;
              if (leftFirst < 0) leftFirst = r;
              leftLast = r;
            }
            var hasR = false;
            for (var c = cx + 1; c < C; c++) {
              if (isOn(r, c)) {
                hasR = true;
                break;
              }
            }
            if (hasR) {
              rightCount++;
              if (rightFirst < 0) rightFirst = r;
              rightLast = r;
            }
          }
        }

        if (onDiag <= 0 || leftCount == 0 || rightCount == 0) continue;
        final minLeg = math.min(leftCount, rightCount);
        final legReq = math.max(minLegPx, (minLegFrac * L).round());
        if (minLeg < legReq) continue;

        final ov = math.min(leftLast, rightLast) - math.max(leftFirst, rightFirst) + 1;
        final minSpan = math.max(
          1,
          math.min(leftLast - leftFirst + 1, rightLast - rightFirst + 1),
        );
        if (ov / minSpan < minAlongOverlap) continue;
        if (onDiag > maxConnectRatio * minLeg || onDiag > maxConnectPx) continue;

        // 4. Carve 3-px seam along x(y) on this component's pixels
        for (var r = 0; r < L; r++) {
          final cx = seamXs[r];
          if (cx < 0 || cx >= C) continue;
          final c0 = math.max(0, cx - 1);
          final c1 = math.min(C - 1, cx + 1);
          for (var c = c0; c <= c1; c++) {
            final gx = isVertical ? (minX + c) : (minX + r);
            final gy = isVertical ? (minY + r) : (minY + c);
            final idx = gy * w + gx;
            if (labels[idx] == lbl) {
              mask[idx] = 0;
            }
          }
        }
        changed = true;
      }
    }
    if (!changed) break;
  }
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
  bool splitFontSizeJump = true,
  bool cutTouchingBridges = false,
  double minShortPx = 10.0,
  double minLongPx = 16.0,
  double minAreaPx = 48.0,
}) {
  final w = meta.newWidth;
  final h = meta.newHeight;
  final stride = meta.canvasSize;
  final planeSize = stride * stride;
  final isTwoChannel = probMap.length == 2 * planeSize;
  final numCh = isTwoChannel ? 2 : 1;
  final effThresh = isTwoChannel ? 0.22 : thresh;
  final effBoxThresh = isTwoChannel ? 0.45 : boxThresh;

  final rawCandidates = <({List<_Pt> polyMap, double score, int? forceCls})>[];

  for (var ch = 0; ch < numCh; ch++) {
    final chMap = isTwoChannel
        ? Float32List.sublistView(probMap, ch * planeSize, (ch + 1) * planeSize)
        : probMap;
    Uint8List? cutMask;
    if (cutTouchingBridges && isTwoChannel) {
      cutMask = Uint8List(w * h);
      for (var y = 0; y < h; y++) {
        final rowOff = y * stride;
        final mRow = y * w;
        for (var x = 0; x < w; x++) {
          if (chMap[rowOff + x] >= effThresh) {
            cutMask[mRow + x] = 1;
          }
        }
      }
      cutDiagonalGapMask(cutMask, w, h, isVertical: ch == 1);
    }
    final visited = Uint8List(w * h);
    final queue = Queue<int>();

    for (var y = 0; y < h; y++) {
      final rowOff = y * stride;
      final visRow = y * w;
      for (var x = 0; x < w; x++) {
        final vIdx = visRow + x;
        final isFg = cutMask != null ? cutMask[vIdx] != 0 : chMap[rowOff + x] >= effThresh;
        if (visited[vIdx] != 0 || !isFg) continue;

        visited[vIdx] = 1;
        queue.add(vIdx);

        var minX = x, maxX = x, minY = y, maxY = y;
        var pixCount = 0;
        var compSumP = 0.0;
        final boundaryPts = <_Pt>[];

        while (queue.isNotEmpty) {
          final cur = queue.removeFirst();
          final cy = cur ~/ w;
          final cx = cur - cy * w;
          pixCount++;
          compSumP += chMap[cy * stride + cx];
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
            final nFg = cutMask != null ? cutMask[nIdx] != 0 : chMap[ny * stride + nx] >= effThresh;
            if (nFg) {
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

        // 2-channel anisotropic DBNet uses component-interior mean probability (matches Python
        // cv2.fillPoly contour score and avoids AABB background dilution on tilted thin kernels).
        // 1-channel legacy PP-OCRv6 keeps AABB mean for backwards compatibility.
        final double score;
        if (isTwoChannel) {
          score = pixCount > 0 ? compSumP / pixCount : 0.0;
        } else {
          var sumP = 0.0;
          var cntP = 0;
          for (var yy = minY; yy <= maxY; yy++) {
            final off = yy * stride;
            for (var xx = minX; xx <= maxX; xx++) {
              sumP += chMap[off + xx];
              cntP++;
            }
          }
          score = cntP > 0 ? sumP / cntP : 0.0;
        }
        if (score < effBoxThresh) continue;

        final obb = _minAreaRect(boundaryPts);
        final List<_Pt> unclipped;
        if (isTwoChannel) {
          // 2-channel anisotropic unclip: cross=2.10x, along=1.10x (Ch0=H, Ch1=V)
          final wIsHoriz = math.cos(obb.angleRad).abs() >= math.sin(obb.angleRad).abs();
          final double uw;
          final double uh;
          if ((ch == 0 && wIsHoriz) || (ch == 1 && !wIsHoriz)) {
            uw = math.max(2.0, obb.w * 1.10);
            uh = math.max(4.0, obb.h * 2.10);
          } else {
            uw = math.max(4.0, obb.w * 2.10);
            uh = math.max(2.0, obb.h * 1.10);
          }
          unclipped = xywhrToCorners(obb.cx, obb.cy, uw, uh, obb.angleRad)
              .map((p) => _Pt(p[0], p[1]))
              .toList();
          rawCandidates.add((polyMap: unclipped, score: score, forceCls: ch));
        } else {
          final area = obb.w * obb.h;
          final perim = 2.0 * (obb.w + obb.h);
          final d = perim > 1e-6 ? (area * unclipRatio / perim) : 0.0;
          final uw = obb.w + 2.0 * d;
          final uh = obb.h + 2.0 * d;
          unclipped = xywhrToCorners(obb.cx, obb.cy, uw, uh, obb.angleRad)
              .map((p) => _Pt(p[0], p[1]))
              .toList();
          var subs = anisotropicSplit
              ? _splitPackedMultiline(unclipped, chMap, meta)
              : [unclipped];
          if (splitFontSizeJump) {
            final expanded = <List<_Pt>>[];
            for (final sp in subs) {
              expanded.addAll(_splitMixedFontSize(sp, chMap, meta));
            }
            subs = expanded;
          }
          for (final sp in subs) {
            rawCandidates.add((polyMap: sp, score: score, forceCls: null));
          }
        }
        if (rawCandidates.length >= maxCandidates) break;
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

    // OBB orientation rule: 2-channel DBNet provides native H/V channel; 1-channel uses w/h < 0.85
    final ratio = bw / math.max(1.0, bh);
    final clsId = cand.forceCls ?? (ratio < 0.85 ? 1 : 0);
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
