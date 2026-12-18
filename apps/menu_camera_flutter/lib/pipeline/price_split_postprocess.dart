/// Individual Dish & Price Box Splitting, Kanji/Arabic Price Parsing,
/// Role + Price-Anchor Auto-Merge, and Missing-Dictionary Fraction Calculator.
library;

import 'dart:math' as math;

import '../models/contracts.dart';

final RegExp kJpCharRe = RegExp(r'[\u3040-\u30ff\u4e00-\u9fffー々]');
final RegExp kPriceOnlyRe = RegExp(
  r'^[\s0-9.,，、・¥￥円()（）/\-~〜～+税込税抜YENyen一二三四五六七八九十〇零百千万]+$',
);
final RegExp kBrokenZeroPriceRe = RegExp(
  r'[・…\s,，、]*[〇零0]{2,}\s*(?:円|えん|YEN|yen)',
);
final RegExp kPriceTokenRe = RegExp(
  r'(?:[¥￥]\s*\d[\d,，、\.]{1,}(?:\s*(?:円|えん|YEN|yen|税込|税抜))?)'
  r'|(?:\d[\d,，、\.]{2,}\s*(?:円|えん|YEN|yen|税込|税抜)?)'
  r'|(?:[一二三四五六七八九十〇零百千万][一二三四五六七八九十〇零百千万,，、\.・]{1,}\s*(?:円|えん))'
  r'|(?:[一二三四五六七八九][,，、\.・]?[〇零一二三四五六七八九]{2,})'
  r'|(?:[一二三四五六七八九][百千][一二三四五六七八九十百〇零]*)',
);

const Map<String, int> _kKanjiDigit = {
  '〇': 0, '零': 0, '一': 1, '二': 2, '三': 3, '四': 4,
  '五': 5, '六': 6, '七': 7, '八': 8, '九': 9,
};
const Map<String, int> _kKanjiUnit = {
  '十': 10, '百': 100, '千': 1000, '万': 10000,
};

const Set<String> _kModifierRoles = {
  'qualifier',
  'course_modifier',
  'proper_origin',
};
const Set<String> _kDishRoles = {
  'dish',
  'ingredient',
};
final RegExp _kSectionHeaderRe = RegExp(r'(?:もの|類|の部|一品|おつまみ|お飲物|ドリンク)$');

/// Parse an Arabic or Kanji Japanese price token (including , ， 、 . ・ separators) into JPY.
int? parseJpyPrice(String token) {
  final s = token.replaceAll(
    RegExp(r'[\s,，、\.・…¥￥円えんYENyen税込税抜()（）]'),
    '',
  );
  if (s.isEmpty) return null;
  if (RegExp(r'^\d+$').hasMatch(s)) {
    final val = int.tryParse(s);
    if (val != null && val >= 50 && val <= 200000) return val;
    return null;
  }
  // Positional kanji digits (e.g. 八五〇 -> 850, 二〇〇〇 -> 2000)
  var allDigits = true;
  for (var i = 0; i < s.length; i++) {
    if (!_kKanjiDigit.containsKey(s[i])) {
      allDigits = false;
      break;
    }
  }
  if (allDigits) {
    var val = 0;
    for (var i = 0; i < s.length; i++) {
      val = val * 10 + _kKanjiDigit[s[i]]!;
    }
    return (val >= 50 && val <= 200000) ? val : null;
  }
  // Standard kanji numerals (e.g. 五百八十 -> 580, 千二百 -> 1200)
  var total = 0;
  var cur = 0;
  for (var i = 0; i < s.length; i++) {
    final ch = s[i];
    if (_kKanjiDigit.containsKey(ch)) {
      cur = _kKanjiDigit[ch]!;
    } else if (_kKanjiUnit.containsKey(ch)) {
      final u = _kKanjiUnit[ch]!;
      if (u == 10000) {
        total = (total + (cur == 0 ? 1 : cur)) * 10000;
        cur = 0;
      } else {
        total += (cur == 0 ? 1 : cur) * u;
        cur = 0;
      }
    } else {
      return null;
    }
  }
  total += cur;
  return (total >= 50 && total <= 200000) ? total : null;
}

class SplitPriceBox {
  const SplitPriceBox({
    required this.id,
    required this.sourceCropId,
    required this.rawText,
    required this.priceJpy,
    required this.confidence,
    required this.isVertical,
    required this.polygon,
    required this.cx,
    required this.cy,
    this.numericDisagreement = false,
  });

  final String id;
  final String sourceCropId;
  final String rawText;
  final int priceJpy;
  final double confidence;
  final bool isVertical;
  final List<List<double>> polygon;
  final double cx;
  final double cy;
  final bool numericDisagreement;
}

const Map<String, String> _kOpenToCloseBracket = {
  '(': ')',
  '（': '）',
  '「': '」',
  '『': '』',
  '【': '】',
  '〔': '〕',
  '[': ']',
  '［': '］',
  '《': '》',
  '〈': '〉',
  '｛': '｝',
  '{': '}',
};

const Map<String, Set<String>> _kCloseBracketEquiv = {
  ')': {')', '）'},
  '）': {')', '）'},
  ']': {']', '］'},
  '］': {']', '］'},
  '}': {'}', '｝'},
  '｝': {'}', '｝'},
};

/// Appends matching closing brackets (in LIFO order) for any unmatched opening
/// brackets in [text] (e.g. `生ビール(中` -> `生ビール(中)`, `【名物` -> `【名物】`).
/// Already-balanced text and stray closing brackets are left untouched.
String closeUnmatchedBrackets(String text) {
  if (text.isEmpty) return text;
  final stack = <String>[];
  final closeSet = _kOpenToCloseBracket.values.toSet();
  for (final rune in text.runes) {
    final ch = String.fromCharCode(rune);
    final expectedClose = _kOpenToCloseBracket[ch];
    if (expectedClose != null) {
      stack.add(expectedClose);
    } else if (closeSet.contains(ch) && stack.isNotEmpty) {
      final top = stack.last;
      final equiv = _kCloseBracketEquiv[top];
      if (top == ch || (equiv != null && equiv.contains(ch))) {
        stack.removeLast();
      }
    }
  }
  if (stack.isEmpty) return text;
  final buf = StringBuffer(text);
  for (var i = stack.length - 1; i >= 0; i--) {
    buf.write(stack[i]);
  }
  return buf.toString();
}

class SplitDishBox {
  const SplitDishBox({
    required this.id,
    required this.sourceCrop,
    required this.text,
    required this.isVertical,
    required this.polygon,
    required this.cx,
    required this.cy,
    this.mergedFromIds = const [],
    this.translationOverride,
  });

  final String id;
  final CropResult sourceCrop;
  final String text;
  final bool isVertical;
  final List<List<double>> polygon;
  final double cx;
  final double cy;
  final List<String> mergedFromIds;
  final String? translationOverride;

  String get japanese => closeUnmatchedBrackets(text);
  String get translation => closeUnmatchedBrackets(
        translationOverride ?? (sourceCrop.translation?.primaryEnglish ?? ''),
      );
  double get confidence => sourceCrop.confidence;
  List<String> get mergedIds =>
      mergedFromIds.isEmpty ? <String>[id] : mergedFromIds;
}

/// Union bounding-box quad of two polygons (used for manual & auto box merging).
List<List<double>> unionPolygonBbox(
  List<List<double>> a,
  List<List<double>> b,
) {
  final pts = [...a, ...b];
  if (pts.isEmpty) return const [];
  var minX = pts.first[0];
  var maxX = pts.first[0];
  var minY = pts.first[1];
  var maxY = pts.first[1];
  for (final p in pts) {
    if (p[0] < minX) minX = p[0];
    if (p[0] > maxX) maxX = p[0];
    if (p[1] < minY) minY = p[1];
    if (p[1] > maxY) maxY = p[1];
  }
  return [
    [minX, minY],
    [maxX, minY],
    [maxX, maxY],
    [minX, maxY],
  ];
}

class SplitMenuResult {
  const SplitMenuResult({
    required this.dishes,
    required this.prices,
  });

  final List<SplitDishBox> dishes;
  final List<SplitPriceBox> prices;
}

String _cleanDishSegment(String raw) {
  final noZero = raw.replaceAll(kBrokenZeroPriceRe, '');
  return noZero
      .replaceAll(RegExp(r'^[ ・….\-~〜～¥￥/()（）,，、]+'), '')
      .replaceAll(RegExp(r'[ ・….\-~〜～¥￥/()（）,，、]+$'), '');
}

List<List<double>> _slicePoly(
  List<List<double>> pts,
  bool isVertical,
  int c0,
  int c1,
  int totalLen,
) {
  if (pts.isEmpty) return pts;
  final axis = isVertical ? 1 : 0;
  var lo = double.infinity;
  var hi = -double.infinity;
  for (final p in pts) {
    if (p[axis] < lo) lo = p[axis];
    if (p[axis] > hi) hi = p[axis];
  }
  final span = math.max(1.0, hi - lo);
  final n = math.max(1, totalLen);
  final f0 = (c0 / n).clamp(0.0, 0.95);
  final f1 = (c1 / n).clamp(f0 + 0.08, 1.0);
  final clipLo = lo + f0 * span;
  final clipHi = lo + f1 * span;
  return pts.map((p) {
    final nx = axis == 0 ? p[0].clamp(clipLo, clipHi) : p[0];
    final ny = axis == 1 ? p[1].clamp(clipLo, clipHi) : p[1];
    return <double>[nx, ny];
  }).toList(growable: false);
}

({double cx, double cy}) _centroid(List<List<double>> pts) {
  if (pts.isEmpty) return (cx: 0.0, cy: 0.0);
  var sx = 0.0;
  var sy = 0.0;
  for (final p in pts) {
    sx += p[0];
    sy += p[1];
  }
  return (cx: sx / pts.length, cy: sy / pts.length);
}

/// A sub-box produced by breaking a multi-segment decoded crop (e.g. "唐揚げ 600円" or
/// "生ビール 550円 枝豆 380円") into independent dish/price boxes BEFORE translation.
class PreTranslationSubBox {
  const PreTranslationSubBox({
    required this.text,
    required this.polygon,
    required this.isPrice,
  });

  final String text;
  final List<List<double>> polygon;
  final bool isPrice;
}

/// Break a single decoded OCR crop into separate sub-boxes (each with its sliced polygon)
/// BEFORE Lexicon lookup and Apple On-Device Translation, so split lines never remain
/// trapped inside one bounding box sharing a single merged translation.
List<PreTranslationSubBox> splitDecodedLineIntoSubBoxes(
  String text,
  List<List<double>> polygon, {
  required bool isVertical,
}) {
  final s = text.trim();
  if (s.isEmpty || polygon.isEmpty) {
    return [PreTranslationSubBox(text: s, polygon: polygon, isPrice: false)];
  }
  final matches = kPriceTokenRe
      .allMatches(s)
      .where((m) => parseJpyPrice(m.group(0) ?? '') != null)
      .toList(growable: false);
  if (matches.isEmpty) {
    return [PreTranslationSubBox(text: s, polygon: polygon, isPrice: false)];
  }
  // If the entire string is just one standalone price token, keep it as a single box.
  if (matches.length == 1 && matches.first.start == 0 && matches.first.end == s.length) {
    return [PreTranslationSubBox(text: s, polygon: polygon, isPrice: true)];
  }

  final out = <PreTranslationSubBox>[];
  var cur = 0;
  for (final m in matches) {
    if (m.start > cur) {
      final rawSeg = s.substring(cur, m.start);
      final seg = _cleanDishSegment(rawSeg);
      if (seg.isNotEmpty && kJpCharRe.hasMatch(seg) && !kPriceOnlyRe.hasMatch(seg)) {
        out.add(PreTranslationSubBox(
          text: seg,
          polygon: _slicePoly(polygon, isVertical, cur, m.start, s.length),
          isPrice: false,
        ));
      }
    }
    final rawTok = (m.group(0) ?? '').trim();
    if (rawTok.isNotEmpty) {
      out.add(PreTranslationSubBox(
        text: rawTok,
        polygon: _slicePoly(polygon, isVertical, m.start, m.end, s.length),
        isPrice: true,
      ));
    }
    cur = m.end;
  }
  if (cur < s.length) {
    final seg = _cleanDishSegment(s.substring(cur));
    if (seg.isNotEmpty && kJpCharRe.hasMatch(seg) && !kPriceOnlyRe.hasMatch(seg)) {
      out.add(PreTranslationSubBox(
        text: seg,
        polygon: _slicePoly(polygon, isVertical, cur, s.length, s.length),
        isPrice: false,
      ));
    }
  }
  return out.isEmpty
      ? [PreTranslationSubBox(text: s, polygon: polygon, isPrice: false)]
      : out;
}

/// Deterministic non-expanding Y-shelf/row geometry sorter:
/// - Vertical-majority Japanese menu (`isVerticalMenu == true`):
///   Groups boxes into horizontal Y-shelves (top -> bottom),
///   then drains each shelf Right-to-Left (`cx` descending, tie-break `y0` ascending)
///   matching traditional vertical Japanese reading order (e.g. お飲み物 -> 麦酒 -> 瓶ビール -> ...).
/// - Horizontal-majority menu (`isVerticalMenu == false`):
///   Groups boxes into horizontal Y-rows (top -> bottom),
///   then drains each row Left-to-Right (`cx` ascending, tie-break `y0` ascending).
List<T> sortByGeometryOverlap<T>(
  List<T> items, {
  required List<List<double>> Function(T) polygonOf,
  required bool isVerticalMenu,
}) {
  if (items.length <= 1) return List<T>.from(items);
  final boxes = List.generate(items.length, (i) {
    final bb = _aabb(polygonOf(items[i]));
    return (
      idx: i,
      // Primary axis is always Y (horizontal shelves/rows top -> bottom).
      p0: bb.y0,
      p1: bb.y1,
      // Secondary axis is X (Right -> Left for vertical Japanese menus, Left -> Right for horizontal).
      s0: bb.x0,
      s1: bb.x1,
      sc: 0.5 * (bb.x0 + bb.x1),
    );
  });

  final used = List<bool>.filled(items.length, false);
  final orderedIndices = <int>[];

  bool overlapsBlock(
    double blockP0,
    double blockP1,
    ({int idx, double p0, double p1, double s0, double s1, double sc}) cand,
  ) {
    final ov = math.min(blockP1, cand.p1) - math.max(blockP0, cand.p0);
    if (ov <= 0) return false;
    final cLen = math.max(1e-6, cand.p1 - cand.p0);
    final bLen = math.max(1e-6, blockP1 - blockP0);
    return (ov / math.min(bLen, cLen)) >= 0.30;
  }

  while (orderedIndices.length < items.length) {
    // Pick the next unvisited shelf/row seed: top-most leading edge (smallest y0).
    var seedIdx = -1;
    for (var i = 0; i < boxes.length; i++) {
      if (used[i]) continue;
      if (seedIdx < 0) {
        seedIdx = i;
      } else {
        final a = boxes[i];
        final b = boxes[seedIdx];
        if (a.p0 < b.p0 || (a.p0 == b.p0 && (isVerticalMenu ? a.sc > b.sc : a.sc < b.sc))) {
          seedIdx = i;
        }
      }
    }
    if (seedIdx < 0) break;

    // Collect every unvisited box whose Y-interval overlaps this block's FIXED seed Y-span.
    // Anchoring strictly to the seed (no transitive expansion) keeps short top-shelf headers
    // (e.g. 麦酒) and tall items (ノンアルコールビール) in the same Y-shelf while preventing a
    // single tall box from transitively bridging two distinct shelves into one block.
    final block = <int>[seedIdx];
    used[seedIdx] = true;
    final blkP0 = boxes[seedIdx].p0;
    final blkP1 = boxes[seedIdx].p1;
    for (var i = 0; i < boxes.length; i++) {
      if (used[i]) continue;
      if (overlapsBlock(blkP0, blkP1, boxes[i])) {
        used[i] = true;
        block.add(i);
      }
    }

    // Sort within the shelf/row:
    // - Vertical Japanese menu: Right-to-Left (X center descending), tie-break top-to-bottom (Y0 ascending).
    // - Horizontal menu: Left-to-Right (X center ascending), tie-break top-to-bottom (Y0 ascending).
    block.sort((ia, ib) {
      final a = boxes[ia];
      final b = boxes[ib];
      final xc = isVerticalMenu ? b.sc.compareTo(a.sc) : a.sc.compareTo(b.sc);
      return xc != 0 ? xc : a.p0.compareTo(b.p0);
    });
    orderedIndices.addAll(block);
  }

  return [for (final idx in orderedIndices) items[idx]];
}

/// Sort dish boxes deterministically by overlap-chained geometry blocks (top-left to bottom-right):
///   - Vertical-majority menu: X-overlapping columns left-to-right, drained top-to-bottom.
///   - Horizontal-majority menu: Y-overlapping rows top-to-bottom, drained left-to-right.
List<SplitDishBox> sortDishesByGeometry(List<SplitDishBox> dishes) {
  if (dishes.length <= 1) return dishes;
  final vertCount = dishes.where((d) => d.isVertical).length;
  final isVerticalMenu = vertCount > dishes.length / 2;
  return sortByGeometryOverlap<SplitDishBox>(
    dishes,
    polygonOf: (d) => d.polygon,
    isVerticalMenu: isVerticalMenu,
  );
}

/// Split completed `CropResult`s into individual dish boxes and individual price boxes,
/// then run conservative Role + Price-Anchor auto-merge on pure modifier lines.
SplitMenuResult splitDishesAndPrices(
  List<CropResult> crops, {
  required double imageWidth,
  required double imageHeight,
  bool enableAutoMerge = true,
}) {
  final dishes = <SplitDishBox>[];
  final prices = <SplitPriceBox>[];
  final w = math.max(1.0, imageWidth);
  final h = math.max(1.0, imageHeight);

  for (final crop in crops) {
    if (crop.status != 'completed') continue;
    final s = crop.decodedOcr.trim();
    if (s.isEmpty || crop.polygon.isEmpty) continue;
    final isVert = crop.orientation == 'vertical';
    final matches = kPriceTokenRe
        .allMatches(s)
        .where((m) => parseJpyPrice(m.group(0) ?? '') != null)
        .toList(growable: false);

    if (matches.isEmpty) {
      final cleaned = _cleanDishSegment(s);
      if (cleaned.isEmpty || kPriceOnlyRe.hasMatch(cleaned) || !kJpCharRe.hasMatch(cleaned)) {
        continue;
      }
      var poly = crop.polygon;
      if (cleaned != s) {
        final c0 = math.max(0, s.indexOf(cleaned));
        poly = _slicePoly(crop.polygon, isVert, c0, c0 + cleaned.length, s.length);
      }
      final ctr = _centroid(poly);
      dishes.add(SplitDishBox(
        id: crop.cropId,
        sourceCrop: crop,
        text: cleaned,
        isVertical: isVert,
        polygon: poly,
        cx: ctr.cx / w,
        cy: ctr.cy / h,
      ));
      continue;
    }

    var cur = 0;
    var subIdx = 0;
    for (final m in matches) {
      if (m.start > cur) {
        final seg = _cleanDishSegment(s.substring(cur, m.start));
        if (seg.isNotEmpty && kJpCharRe.hasMatch(seg) && !kPriceOnlyRe.hasMatch(seg)) {
          final poly = _slicePoly(crop.polygon, isVert, cur, m.start, s.length);
          final ctr = _centroid(poly);
          dishes.add(SplitDishBox(
            id: '${crop.cropId}_d${subIdx++}',
            sourceCrop: crop,
            text: seg,
            isVertical: isVert,
            polygon: poly,
            cx: ctr.cx / w,
            cy: ctr.cy / h,
          ));
        }
      }
      final rawTok = (m.group(0) ?? '').trim();
      final val = parseJpyPrice(rawTok);
      if (val != null) {
        final poly = _slicePoly(crop.polygon, isVert, m.start, m.end, s.length);
        final ctr = _centroid(poly);
        prices.add(SplitPriceBox(
          id: 'p_${prices.length}_${crop.cropId}',
          sourceCropId: crop.cropId,
          rawText: rawTok,
          priceJpy: val,
          confidence: crop.ocrConfidence ?? crop.confidence,
          isVertical: isVert,
          polygon: poly,
          cx: ctr.cx / w,
          cy: ctr.cy / h,
          numericDisagreement: crop.numericDisagreement,
        ));
      }
      cur = m.end;
    }

    if (cur < s.length) {
      final seg = _cleanDishSegment(s.substring(cur));
      if (seg.isNotEmpty && kJpCharRe.hasMatch(seg) && !kPriceOnlyRe.hasMatch(seg)) {
        final poly = _slicePoly(crop.polygon, isVert, cur, s.length, s.length);
        final ctr = _centroid(poly);
        dishes.add(SplitDishBox(
          id: '${crop.cropId}_d${subIdx++}',
          sourceCrop: crop,
          text: seg,
          isVertical: isVert,
          polygon: poly,
          cx: ctr.cx / w,
          cy: ctr.cy / h,
        ));
      }
    }
  }

  final mergedDishes = enableAutoMerge
      ? autoMergeModifierDishes(dishes, prices, imageWidth: w, imageHeight: h)
      : dishes;
  final finalDishes = sortDishesByGeometry(mergedDishes);
  final vertCount = finalDishes.where((d) => d.isVertical).length;
  final isVertMenu = finalDishes.isNotEmpty
      ? vertCount > finalDishes.length / 2
      : prices.where((p) => p.isVertical).length > prices.length / 2;
  final finalPrices = sortByGeometryOverlap<SplitPriceBox>(
    prices,
    polygonOf: (p) => p.polygon,
    isVerticalMenu: isVertMenu,
  );
  return SplitMenuResult(dishes: finalDishes, prices: finalPrices);
}

/// Find the closest aligned high-confidence (`> 0.90`) price box for a dish.
SplitPriceBox? findAutoPairedPrice(
  SplitDishBox dish,
  List<SplitPriceBox> prices, {
  double minConfidence = 0.90,
}) {
  SplitPriceBox? best;
  var bestScore = double.infinity;
  for (final pr in prices) {
    if (pr.confidence <= minConfidence) continue;
    final dx = pr.cx - dish.cx;
    final dy = pr.cy - dish.cy;
    if (dish.isVertical) {
      if (dx.abs() > 0.14 || dy < -0.06 || dy > 0.48) continue;
      final sc = dx.abs() * 3.5 + dy.abs();
      if (sc < bestScore) {
        bestScore = sc;
        best = pr;
      }
    } else {
      if (dy.abs() > 0.08 || dx < -0.05 || dx > 0.58) continue;
      final sc = dy.abs() * 4.0 + dx.abs();
      if (sc < bestScore) {
        bestScore = sc;
        best = pr;
      }
    }
  }
  return best;
}

({double x0, double y0, double x1, double y1}) _aabb(List<List<double>> pts) {
  var x0 = double.infinity, y0 = double.infinity;
  var x1 = -double.infinity, y1 = -double.infinity;
  for (final p in pts) {
    if (p[0] < x0) x0 = p[0];
    if (p[0] > x1) x1 = p[0];
    if (p[1] < y0) y0 = p[1];
    if (p[1] > y1) y1 = p[1];
  }
  return (x0: x0, y0: y0, x1: x1, y1: y1);
}

bool _isPureModifier(SplitDishBox box) {
  if (_kSectionHeaderRe.hasMatch(box.text)) return false;
  final comps = box.sourceCrop.translation?.components ?? const <TranslationComponent>[];
  if (comps.isEmpty) return false;
  var hasModifier = false;
  for (final c in comps) {
    if (c.kind == 'particle' || c.kind == 'symbol') continue;
    if (_kDishRoles.contains(c.semanticRole) || c.semanticRole == 'meta_notice') {
      return false;
    }
    if (_kModifierRoles.contains(c.semanticRole)) {
      hasModifier = true;
    }
  }
  return hasModifier;
}

bool _isMainDish(SplitDishBox box) {
  final comps = box.sourceCrop.translation?.components ?? const <TranslationComponent>[];
  if (comps.isEmpty) return true;
  return comps.any((c) => _kDishRoles.contains(c.semanticRole));
}

bool _hasOwnAlignedPrice(SplitDishBox box, List<SplitPriceBox> prices) {
  final ba = _aabb(box.polygon);
  for (final pr in prices) {
    if (pr.confidence <= 0.50) continue;
    final bp = _aabb(pr.polygon);
    if (box.isVertical) {
      final dy = pr.cy - box.cy;
      if (dy < -0.06 || dy > 0.48) continue;
      final ov = math.min(ba.x1, bp.x1) - math.max(ba.x0, bp.x0);
      final minW = math.max(1.0, math.min(ba.x1 - ba.x0, bp.x1 - bp.x0));
      if (ov / minW >= 0.40) return true;
    } else {
      final dx = pr.cx - box.cx;
      if (dx < -0.05 || dx > 0.58) continue;
      final ov = math.min(ba.y1, bp.y1) - math.max(ba.y0, bp.y0);
      final minH = math.max(1.0, math.min(ba.y1 - ba.y0, bp.y1 - bp.y0));
      if (ov / minH >= 0.40) return true;
    }
  }
  return false;
}

/// Conservative Role + Price-Anchor Auto-Merge:
/// Merges a pure non-dish modifier (with NO aligned price) into its immediately adjacent
/// dish/ingredient neighbor (WITH an aligned price), skipping section headers and large-font titles.
List<SplitDishBox> autoMergeModifierDishes(
  List<SplitDishBox> dishes,
  List<SplitPriceBox> prices, {
  required double imageWidth,
  required double imageHeight,
}) {
  if (dishes.length < 2) return dishes;
  final consumed = <int>{};
  final mergedInto = <int, List<int>>{};

  for (var i = 0; i < dishes.length; i++) {
    final mod = dishes[i];
    if (!_isPureModifier(mod)) continue;
    // Price-Anchor Guard: if modifier has its OWN aligned price (e.g. 特選 3,500円), never merge!
    if (_hasOwnAlignedPrice(mod, prices)) continue;

    final ba = _aabb(mod.polygon);
    final modThick = mod.isVertical ? (ba.x1 - ba.x0) : (ba.y1 - ba.y0);

    var bestJ = -1;
    var bestGap = double.infinity;

    for (var j = 0; j < dishes.length; j++) {
      if (i == j || consumed.contains(j)) continue;
      final target = dishes[j];
      if (target.isVertical != mod.isVertical) continue;
      if (!_isMainDish(target)) continue;
      // Require target to have an aligned price (Price-Anchor Guard)
      if (!_hasOwnAlignedPrice(target, prices)) continue;

      final bb = _aabb(target.polygon);
      final tgtThick = target.isVertical ? (bb.x1 - bb.x0) : (bb.y1 - bb.y0);
      final refThick = math.max(1.0, math.min(modThick, tgtThick));
      const maxMergeGapPx = 5.0; // Hard 5px max gap so distant topics/modifiers never merge across columns/rows
      final maxGap = math.min(maxMergeGapPx, 0.55 * refThick);
      // Header font-size guard
      if (modThick > 1.35 * math.max(1.0, tgtThick)) continue;

      if (mod.isVertical) {
        // Vertical Japanese reads right-to-left: modifier sits immediately to the RIGHT of dish
        final gap = ba.x0 - bb.x1;
        if (gap < -0.30 * refThick || gap > maxGap) continue;
        final ov = math.min(ba.y1, bb.y1) - math.max(ba.y0, bb.y0);
        final minSpan = math.max(1.0, math.min(ba.y1 - ba.y0, bb.y1 - bb.y0));
        if (ov / minSpan < 0.50) continue;
        // Intervening-box & union-enclosure guard: NEVER jump across or enclose another dish box!
        final corrX0 = math.min(bb.x1, ba.x0);
        final corrX1 = math.max(bb.x1, ba.x0);
        final corrY0 = math.max(ba.y0, bb.y0);
        final corrY1 = math.min(ba.y1, bb.y1);
        final ux0 = math.min(ba.x0, bb.x0);
        final ux1 = math.max(ba.x1, bb.x1);
        final uy0 = math.min(ba.y0, bb.y0);
        final uy1 = math.max(ba.y1, bb.y1);
        var blocked = false;
        for (var k = 0; k < dishes.length; k++) {
          if (k == i || k == j) continue;
          final bk = _aabb(dishes[k].polygon);
          final kcx = 0.5 * (bk.x0 + bk.x1);
          final kcy = 0.5 * (bk.y0 + bk.y1);
          // Union-enclosure guard: reject if merged box would swallow dish k's center
          if (kcx >= ux0 && kcx <= ux1 && kcy >= uy0 && kcy <= uy1) {
            blocked = true;
            break;
          }
          final ovY = math.min(corrY1, bk.y1) - math.max(corrY0, bk.y0);
          if (ovY > 0.25 * math.max(1.0, corrY1 - corrY0) &&
              ((kcx > bb.x0 && kcx < ba.x1) || (bk.x1 > corrX0 && bk.x0 < corrX1))) {
            blocked = true;
            break;
          }
        }
        if (blocked) continue;
        if (gap.abs() < bestGap) {
          bestGap = gap.abs();
          bestJ = j;
        }
      } else {
        // Horizontal Japanese reads top-to-bottom: modifier sits immediately ABOVE dish
        final gap = bb.y0 - ba.y1;
        if (gap < -0.30 * refThick || gap > maxGap) continue;
        final ov = math.min(ba.x1, bb.x1) - math.max(ba.x0, bb.x0);
        final minSpan = math.max(1.0, math.min(ba.x1 - ba.x0, bb.x1 - bb.x0));
        if (ov / minSpan < 0.50) continue;
        // Intervening-box & union-enclosure guard: NEVER jump across or enclose another dish box!
        final corrY0 = math.min(ba.y1, bb.y0);
        final corrY1 = math.max(ba.y1, bb.y0);
        final corrX0 = math.max(ba.x0, bb.x0);
        final corrX1 = math.min(ba.x1, bb.x1);
        final ux0 = math.min(ba.x0, bb.x0);
        final ux1 = math.max(ba.x1, bb.x1);
        final uy0 = math.min(ba.y0, bb.y0);
        final uy1 = math.max(ba.y1, bb.y1);
        var blocked = false;
        for (var k = 0; k < dishes.length; k++) {
          if (k == i || k == j) continue;
          final bk = _aabb(dishes[k].polygon);
          final kcx = 0.5 * (bk.x0 + bk.x1);
          final kcy = 0.5 * (bk.y0 + bk.y1);
          // Union-enclosure guard: reject if merged box would swallow dish k's center
          if (kcx >= ux0 && kcx <= ux1 && kcy >= uy0 && kcy <= uy1) {
            blocked = true;
            break;
          }
          final ovX = math.min(corrX1, bk.x1) - math.max(corrX0, bk.x0);
          if (ovX > 0.25 * math.max(1.0, corrX1 - corrX0) &&
              ((kcy > ba.y0 && kcy < bb.y1) || (bk.y1 > corrY0 && bk.y0 < corrY1))) {
            blocked = true;
            break;
          }
        }
        if (blocked) continue;
        if (gap.abs() < bestGap) {
          bestGap = gap.abs();
          bestJ = j;
        }
      }
    }

    if (bestJ >= 0) {
      consumed.add(i);
      mergedInto.putIfAbsent(bestJ, () => <int>[]).add(i);
    }
  }

  if (consumed.isEmpty) return dishes;
  final out = <SplitDishBox>[];
  for (var j = 0; j < dishes.length; j++) {
    if (consumed.contains(j)) continue;
    final base = dishes[j];
    final modIdxs = mergedInto[j];
    if (modIdxs == null || modIdxs.isEmpty) {
      out.add(base);
      continue;
    }
    final allPts = <List<double>>[...base.polygon];
    final prefixTexts = <String>[];
    final mergedIds = <String>[base.id];
    for (final mi in modIdxs) {
      allPts.addAll(dishes[mi].polygon);
      prefixTexts.add(dishes[mi].text);
      mergedIds.add(dishes[mi].id);
    }
    final ub = _aabb(allPts);
    final unionPoly = <List<double>>[
      [ub.x0, ub.y0],
      [ub.x1, ub.y0],
      [ub.x1, ub.y1],
      [ub.x0, ub.y1],
    ];
    final ctr = _centroid(unionPoly);
    out.add(SplitDishBox(
      id: base.id,
      sourceCrop: base.sourceCrop,
      text: '${prefixTexts.join(' ')} ${base.text}'.trim(),
      isVertical: base.isVertical,
      polygon: unionPoly,
      cx: ctr.cx / math.max(1.0, imageWidth),
      cy: ctr.cy / math.max(1.0, imageHeight),
      mergedFromIds: mergedIds,
    ));
  }
  return out;
}

/// Fraction of Japanese characters in `jp` that are missing/unmatched in our offline lexicon.
double computeMissingDictFraction(CropResult crop) {
  final jpChars = kJpCharRe.allMatches(crop.decodedOcr).length;
  if (jpChars == 0) return 0.0;
  final tr = crop.translation;
  if (tr == null) return 1.0;
  if (tr.translationStatus == 'exact_db_english' ||
      tr.translationStatus == 'reviewed_whole_phrase') {
    return 0.0;
  }
  if (tr.translationStatus == 'await_for_translation' ||
      tr.translationStatus == 'no_lexicon_match') {
    return 1.0;
  }
  var unknownChars = 0;
  for (final sp in tr.unknownJpSpans) {
    unknownChars += kJpCharRe.allMatches(sp).length;
  }
  if (unknownChars == 0 && tr.primaryEnglish.trim().isEmpty) {
    return 1.0;
  }
  return (unknownChars / jpChars).clamp(0.0, 1.0);
}
