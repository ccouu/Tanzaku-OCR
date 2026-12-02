/// Optional Stage 4 Layout Grouping (Level 1 dish<->price + wrapped names + 2D section voting)
/// and Layout-Inferred Price-Column Confidence (`p_price`).
///
/// Dart port of `src/layout/item_grouping.py` and `compute_price_layout_confidence` from
/// `src/layout/price_bias_decoder.py`.
library;

import 'dart:math' as math;

const Set<String> kPureSectionHeadings = {
  'お刺身', '刺身', 'お造り', '造り', '海鮮', '寿司', '握り', 'お寿司',
  '焼き物', '焼物', '串焼き', '焼鳥', '焼き鳥', '焼肉', '鉄板焼き', '炉端焼き',
  '揚げ物', '揚物', '天ぷら', '天婦羅', '唐揚げ', 'フライ',
  '麺類', 'ラーメン', 'うどん', 'そば', '蕎麦', 'パスタ',
  'ご飯物', 'ごはん物', 'お食事', '食事', '丼物', '丼', 'チャーハン', 'お茶漬け',
  '鍋物', 'お鍋', '汁物', 'おでん', '煮物', '蒸し物',
  '前菜', '一品', '一品料理', 'おつまみ', 'つまみ', '肴', '酒肴', 'サラダ', '小鉢', '珍味',
  '日本酒', '地酒', '焼酎', '梅酒', '果実酒',
  'ビール', 'サワー', '酎ハイ', 'ハイボール', 'カクテル', 'ワイン', 'お飲み物', 'お飲物', 'ドリンク', 'アルコール',
  'ソフトドリンク', 'お茶', 'コーヒー', 'カフェ',
  'デザート', '甘味', 'スイーツ', 'アイス',
  'コース', '定食', 'ランチ', 'セット', 'トッピング', 'おすすめ', '本日のおすすめ', '名物',
};

const Map<String, String> kHeadingCategoryKeywords = {
  '刺': 'sashimi_seafood', '造り': 'sashimi_seafood', '海鮮': 'sashimi_seafood', '寿司': 'sashimi_seafood', '握り': 'sashimi_seafood',
  '焼': 'yakitori_grill', '串': 'yakitori_grill', '鉄板': 'yakitori_grill', '炉端': 'yakitori_grill',
  '揚': 'fried_tempura', '天ぷら': 'fried_tempura', '天婦羅': 'fried_tempura', '唐揚': 'fried_tempura', 'フライ': 'fried_tempura',
  '麺': 'noodles', 'ラーメン': 'noodles', 'うどん': 'noodles', 'そば': 'noodles', '蕎麦': 'noodles', 'パスタ': 'noodles',
  'ご飯': 'rice_donburi', 'ごはん': 'rice_donburi', '丼': 'rice_donburi', '食事': 'rice_donburi', '茶漬': 'rice_donburi',
  '鍋': 'soup_nabe', '汁': 'soup_nabe', 'おでん': 'soup_nabe', '煮物': 'soup_nabe',
  '前菜': 'appetizer_salad', '一品': 'appetizer_salad', 'つまみ': 'appetizer_salad', 'サラダ': 'appetizer_salad', '肴': 'appetizer_salad', '小鉢': 'appetizer_salad',
  '日本酒': 'alcohol_sake_shochu', '地酒': 'alcohol_sake_shochu', '焼酎': 'alcohol_sake_shochu', '梅酒': 'alcohol_sake_shochu',
  'ビール': 'alcohol_beer_cocktail', 'サワー': 'alcohol_beer_cocktail', 'ハイボール': 'alcohol_beer_cocktail', 'カクテル': 'alcohol_beer_cocktail', 'ワイン': 'alcohol_beer_cocktail', 'ドリンク': 'alcohol_beer_cocktail', '飲物': 'alcohol_beer_cocktail', '飲み物': 'alcohol_beer_cocktail',
  'ソフトドリンク': 'soft_drink_cafe', 'コーヒー': 'soft_drink_cafe', 'カフェ': 'soft_drink_cafe', 'お茶': 'soft_drink_cafe',
  'デザート': 'dessert', '甘味': 'dessert', 'スイーツ': 'dessert', 'アイス': 'dessert',
  'コース': 'course_set_modifier', '定食': 'course_set_modifier', 'ランチ': 'course_set_modifier', 'セット': 'course_set_modifier', 'トッピング': 'course_set_modifier',
};

final RegExp _strictPriceRe = RegExp(
  r'^(?:[¥￥$]\s*)?[0-9０-９〇一二三四五六七八九十百千万,，\.]+(?:\s*(?:円|税込|税抜|税別|〜|~|\+|＋))?(?:\s*[（(][^）)]*[）)])?$',
);
final RegExp _hasDigitOrKanjiNumRe = RegExp(r'[0-9０-９一二三四五六七八九十百千]');
final RegExp _hasPriceCueRe = RegExp(r'[¥￥$円]|税込|税抜|税別');
final RegExp _hasDishLettersRe = RegExp(r'[\u3040-\u309F\u30A0-\u30FF]');

bool isPriceText(String text) {
  final t = text.trim();
  if (t.isEmpty || t.runes.length > 18) return false;
  if (!_hasDigitOrKanjiNumRe.hasMatch(t)) return false;
  if (_strictPriceRe.hasMatch(t)) {
    final cleaned = t.replaceAll(RegExp(r'[^0-9０-９〇一二三四五六七八九十百千万]'), '');
    if (_hasPriceCueRe.hasMatch(t)) return cleaned.isNotEmpty;
    return cleaned.runes.length >= 2 && cleaned.runes.length <= 5 && !_hasDishLettersRe.hasMatch(t);
  }
  return false;
}

class LayoutRegion {
  LayoutRegion({
    required this.cropId,
    required this.text,
    required this.polygon,
    required this.isVertical,
  }) {
    var sx = 0.0;
    var sy = 0.0;
    for (final pt in polygon) {
      sx += pt[0];
      sy += pt[1];
    }
    final n = polygon.isEmpty ? 1 : polygon.length;
    cx = sx / n;
    cy = sy / n;

    if (polygon.length >= 4) {
      final dx0 = polygon[1][0] - polygon[0][0];
      final dy0 = polygon[1][1] - polygon[0][1];
      final dx1 = polygon[2][0] - polygon[1][0];
      final dy1 = polygon[2][1] - polygon[1][1];
      final e0 = math.sqrt(dx0 * dx0 + dy0 * dy0);
      final e1 = math.sqrt(dx1 * dx1 + dy1 * dy1);
      if (e0 >= e1) {
        longSide = math.max(1.0, e0);
        shortSide = math.max(1.0, e1);
        ux = dx0 / longSide;
        uy = dy0 / longSide;
      } else {
        longSide = math.max(1.0, e1);
        shortSide = math.max(1.0, e0);
        ux = dx1 / longSide;
        uy = dy1 / longSide;
      }
      // Canonical reading direction: left->right for H, top->bottom for V
      if (!isVertical && ux < 0) {
        ux = -ux;
        uy = -uy;
      } else if (isVertical && uy < 0) {
        ux = -ux;
        uy = -uy;
      }
      // Cross-axis normal
      vx = -uy;
      vy = ux;
      if (!isVertical && vy < 0) {
        vx = -vx;
        vy = -vy;
      } else if (isVertical && vx > 0) {
        vx = -vx;
        vy = -vy;
      }
    } else {
      longSide = 40.0;
      shortSide = 20.0;
      ux = isVertical ? 0.0 : 1.0;
      uy = isVertical ? 1.0 : 0.0;
      vx = isVertical ? -1.0 : 0.0;
      vy = isVertical ? 0.0 : 1.0;
    }
  }

  final String cropId;
  final String text;
  final List<List<double>> polygon;
  final bool isVertical;

  late final double cx;
  late final double cy;
  late final double longSide;
  late final double shortSide;
  late final double ux;
  late final double uy;
  late final double vx;
  late final double vy;
}

class CropLayoutAnnotation {
  const CropLayoutAnnotation({
    required this.cropId,
    required this.role, // 'dish' | 'price' | 'heading' | 'other'
    this.linkedPriceTexts = const [],
    this.linkedDishText,
    this.sectionCategory,
    this.priceLayoutConfidence = 0.0,
  });

  final String cropId;
  final String role;
  final List<String> linkedPriceTexts;
  final String? linkedDishText;
  final String? sectionCategory;
  final double priceLayoutConfidence;
}

double _median(List<double> vals) {
  if (vals.isEmpty) return 24.0;
  final sorted = List<double>.from(vals)..sort();
  final mid = sorted.length ~/ 2;
  return sorted.length.isOdd
      ? sorted[mid]
      : 0.5 * (sorted[mid - 1] + sorted[mid]);
}

String? _headingCategory(String text) {
  final t = text.trim();
  for (final e in kHeadingCategoryKeywords.entries) {
    if (t.contains(e.key)) return e.value;
  }
  return null;
}

/// Compute layout-only price confidence `p_price in [0, 1]` for every region based on:
///   1. Alignment with >= 2 other confirmed prices in the same column (H) or row (V)
///   2. Sitting in a clean `dish -> price` slot right/below an adjacent dish
Map<String, double> computePriceLayoutConfidence(List<LayoutRegion> regions) {
  final out = <String, double>{for (final r in regions) r.cropId: 0.0};
  if (regions.length < 2) return out;

  final medS = math.max(8.0, _median(regions.map((r) => r.shortSide).toList()));
  final confirmedPrices = regions.where((r) => isPriceText(r.text)).toList();
  final likelyDishes = regions
      .where((r) =>
          !isPriceText(r.text) &&
          r.text.trim().runes.length >= 2 &&
          !kPureSectionHeadings.contains(r.text.trim()))
      .toList();

  for (final r in regions) {
    var colNeighbors = 0;
    for (final p in confirmedPrices) {
      if (p.cropId == r.cropId) continue;
      if (p.isVertical != r.isVertical) continue;
      final dx = (r.cx - p.cx).abs();
      final dy = (r.cy - p.cy).abs();
      if (!r.isVertical) {
        // Horizontal menus: prices align vertically in a column (similar X, separated in Y)
        if (dx <= math.max(1.8 * medS, 0.55 * p.longSide) &&
            dy >= 0.6 * medS &&
            dy <= 22.0 * medS) {
          colNeighbors++;
        }
      } else {
        // Vertical menus: prices align horizontally along a bottom row (similar Y, separated in X)
        if (dy <= math.max(1.8 * medS, 0.55 * p.longSide) &&
            dx >= 0.6 * medS &&
            dx <= 22.0 * medS) {
          colNeighbors++;
        }
      }
    }

    var dishAligned = false;
    for (final d in likelyDishes) {
      if (d.cropId == r.cropId) continue;
      final dx = r.cx - d.cx;
      final dy = r.cy - d.cy;
      final along = dx * d.ux + dy * d.uy;
      final cross = (dx * d.vx + dy * d.vy).abs();
      final scaleRatio = math.max(r.shortSide, d.shortSide) /
          math.max(1.0, math.min(r.shortSide, d.shortSide));
      if (scaleRatio > 2.6) continue;
      if (along > 0.3 * d.longSide &&
          along < d.longSide * 0.5 + 14.0 * medS &&
          cross <= 0.95 * math.max(d.shortSide, r.shortSide)) {
        dishAligned = true;
        break;
      }
    }

    double conf = 0.0;
    if (colNeighbors >= 2 && dishAligned) {
      conf = 0.92;
    } else if (colNeighbors >= 2) {
      conf = 0.80;
    } else if (colNeighbors == 1 && dishAligned) {
      conf = 0.72;
    } else if (dishAligned && r.longSide <= 6.5 * r.shortSide) {
      conf = 0.55;
    }
    out[r.cropId] = conf;
  }
  return out;
}

/// Run Level 1 Grouping (`dish <-> price` + tier expansion + wrapped names)
/// and optional 12-category 2D section voting.
Map<String, CropLayoutAnnotation> groupMenuRegions(
  List<LayoutRegion> regions, {
  Map<String, List<String>> termCategories = const {},
  bool computeSectionCategories = false,
}) {
  if (regions.isEmpty) return const {};
  final medS = math.max(8.0, _median(regions.map((r) => r.shortSide).toList()));
  final priceConf = computePriceLayoutConfidence(regions);

  final roles = <String, String>{};
  final dishes = <LayoutRegion>[];
  final prices = <LayoutRegion>[];
  final headings = <LayoutRegion>[];

  for (final r in regions) {
    final t = r.text.trim();
    if (isPriceText(t)) {
      roles[r.cropId] = 'price';
      prices.add(r);
    } else if (kPureSectionHeadings.contains(t) ||
        (r.shortSide >= 1.35 * medS && _headingCategory(t) != null)) {
      roles[r.cropId] = 'heading';
      headings.add(r);
    } else if (t.isNotEmpty) {
      roles[r.cropId] = 'dish';
      dishes.add(r);
    } else {
      roles[r.cropId] = 'other';
    }
  }

  // Score candidate (dish -> price) pairs in local OBB basis
  final edges = <({int dIdx, int pIdx, double cost})>[];
  for (var di = 0; di < dishes.length; di++) {
    final d = dishes[di];
    for (var pi = 0; pi < prices.length; pi++) {
      final p = prices[pi];
      final scaleRatio = math.max(d.shortSide, p.shortSide) /
          math.max(1.0, math.min(d.shortSide, p.shortSide));
      if (scaleRatio > 2.6) continue;
      final dx = p.cx - d.cx;
      final dy = p.cy - d.cy;
      final along = dx * d.ux + dy * d.uy;
      final cross = dx * d.vx + dy * d.vy;

      double? cost;
      // Same-line right (H) or same-column below (V)
      final maxAlong = d.longSide * 0.5 + p.longSide * 0.5 + 14.0 * medS;
      if (along > 0.25 * d.longSide &&
          along <= maxAlong &&
          cross.abs() <= 0.95 * math.max(d.shortSide, p.shortSide)) {
        final gap = math.max(0.0, along - 0.5 * (d.longSide + p.longSide));
        cost = (gap / medS) * 0.18 + (cross.abs() / medS) * 0.90;
      } else if (!d.isVertical &&
          cross > 0.4 * d.shortSide &&
          cross <= 3.2 * d.shortSide &&
          along.abs() <= 0.7 * math.max(d.longSide, p.longSide)) {
        // Photo-card below
        cost = 0.8 + (cross / medS) * 0.35 + (along.abs() / medS) * 0.20;
      } else if (d.isVertical &&
          cross > 0.4 * d.shortSide &&
          cross <= 3.2 * d.shortSide &&
          along.abs() <= 0.7 * math.max(d.longSide, p.longSide)) {
        // Traditional vertical R->L price to the left of dish
        cost = 0.7 + (cross / medS) * 0.35 + (along.abs() / medS) * 0.20;
      }
      if (cost != null && cost < 4.5) {
        edges.add((dIdx: di, pIdx: pi, cost: cost));
      }
    }
  }
  edges.sort((a, b) => a.cost.compareTo(b.cost));

  // Global greedy 1-to-1 min-cost matching (fast & exact for non-crossing menu pairs)
  final matchedDishToPrices = <String, List<LayoutRegion>>{};
  final matchedPriceToDish = <String, LayoutRegion>{};
  final usedPrices = <int>{};
  final usedDishes = <int>{};
  for (final e in edges) {
    if (usedDishes.contains(e.dIdx) || usedPrices.contains(e.pIdx)) continue;
    usedDishes.add(e.dIdx);
    usedPrices.add(e.pIdx);
    final d = dishes[e.dIdx];
    final p = prices[e.pIdx];
    (matchedDishToPrices[d.cropId] ??= <LayoutRegion>[]).add(p);
    matchedPriceToDish[p.cropId] = d;
  }

  // 1-to-many tier expansion: attach remaining collinear sibling prices
  for (final e in edges) {
    if (usedPrices.contains(e.pIdx)) continue;
    final d = dishes[e.dIdx];
    if (!matchedDishToPrices.containsKey(d.cropId)) continue;
    final existing = matchedDishToPrices[d.cropId]!;
    if (existing.length >= 3) continue;
    if (e.cost <= 3.2) {
      usedPrices.add(e.pIdx);
      final p = prices[e.pIdx];
      existing.add(p);
      matchedPriceToDish[p.cropId] = d;
    }
  }

  // Optional 12-category 2D section voting
  final sectionCategoryByCrop = <String, String>{};
  if (computeSectionCategories) {
    if (headings.isNotEmpty) {
      // Assign each region to nearest preceding/above heading, then vote categories
      final secMembers = <String, List<LayoutRegion>>{
        for (final h in headings) h.cropId: <LayoutRegion>[],
      };
      for (final r in regions) {
        if (roles[r.cropId] == 'heading') continue;
        LayoutRegion? bestH;
        var bestDist = double.infinity;
        for (final h in headings) {
          final dx = r.cx - h.cx;
          final dy = r.cy - h.cy;
          final dist = math.sqrt(dx * dx + dy * dy);
          // Favor headings above (H) or to the right (V)
          final pen = (!r.isVertical && dy < -0.5 * medS)
              ? 3.0
              : (r.isVertical && dx > 0.5 * medS ? 3.0 : 1.0);
          final score = dist * pen;
          if (score < bestDist) {
            bestDist = score;
            bestH = h;
          }
        }
        if (bestH != null) {
          secMembers[bestH.cropId]!.add(r);
        }
      }
      for (final h in headings) {
        var cat = _headingCategory(h.text);
        if (cat == null) {
          final votes = <String, int>{};
          for (final m in secMembers[h.cropId]!) {
            final cats = termCategories[m.text.trim()];
            if (cats != null) {
              for (final c in cats) {
                votes[c] = (votes[c] ?? 0) + 1;
              }
            }
          }
          if (votes.isNotEmpty) {
            final sorted = votes.entries.toList()
              ..sort((a, b) => b.value.compareTo(a.value));
            if (sorted.first.value >= 2) {
              cat = sorted.first.key;
            }
          }
        }
        if (cat != null) {
          sectionCategoryByCrop[h.cropId] = cat;
          for (final m in secMembers[h.cropId]!) {
            sectionCategoryByCrop[m.cropId] = cat;
          }
        }
      }
    } else if (termCategories.isNotEmpty) {
      // Fallback: page-level majority category if >= 3 dishes agree
      final votes = <String, int>{};
      for (final d in dishes) {
        final cats = termCategories[d.text.trim()];
        if (cats != null) {
          for (final c in cats) {
            votes[c] = (votes[c] ?? 0) + 1;
          }
        }
      }
      if (votes.isNotEmpty) {
        final sorted = votes.entries.toList()
          ..sort((a, b) => b.value.compareTo(a.value));
        final total = votes.values.fold<int>(0, (a, b) => a + b);
        if (sorted.first.value >= 3 && sorted.first.value / total >= 0.45) {
          for (final r in regions) {
            sectionCategoryByCrop[r.cropId] = sorted.first.key;
          }
        }
      }
    }
  }

  final out = <String, CropLayoutAnnotation>{};
  for (final r in regions) {
    final linkedP = matchedDishToPrices[r.cropId];
    final linkedD = matchedPriceToDish[r.cropId];
    out[r.cropId] = CropLayoutAnnotation(
      cropId: r.cropId,
      role: roles[r.cropId] ?? 'other',
      linkedPriceTexts: linkedP != null
          ? linkedP.map((p) => p.text).toList(growable: false)
          : const [],
      linkedDishText: linkedD?.text,
      sectionCategory: sectionCategoryByCrop[r.cropId],
      priceLayoutConfidence: priceConf[r.cropId] ?? 0.0,
    );
  }
  return out;
}
