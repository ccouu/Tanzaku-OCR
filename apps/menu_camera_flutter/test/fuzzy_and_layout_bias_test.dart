import 'package:flutter_test/flutter_test.dart';
import 'package:menu_camera_flutter/models/contracts.dart';
import 'package:menu_camera_flutter/pipeline/canonical_ctc_decoder.dart';
import 'package:menu_camera_flutter/pipeline/contextual_price_bias.dart';
import 'package:menu_camera_flutter/pipeline/layout_grouping.dart';
import 'package:menu_camera_flutter/pipeline/lexicon_lookup.dart';

List<List<double>> _buildFrameLogp(
  int numClasses,
  List<Map<int, double>> frameSpecs,
) {
  final raw = frameSpecs.map((spec) {
    final row = List<double>.filled(numClasses, -6.0);
    for (final e in spec.entries) {
      row[e.key] = e.value;
    }
    return row;
  }).toList();
  return foldParenthesisAndLogSoftmax(raw, const {});
}

void main() {
  group('CTC-Rescored Fuzzy Dictionary Lookup', () {
    test('Recovers 1-edit dish translation when visually supported by CTC logits', () async {
      // Vocab: 1=唐, 2=揚, 3=げ, 4=場 (visual confusion with 揚)
      const c2i = {'唐': 1, '揚': 2, 'げ': 3, '場': 4};
      // Frame 2 has 場 slightly ahead of 揚 (-0.2 gap), so greedy/unbiased reads 唐場げ
      final logp = _buildFrameLogp(5, [
        {1: 6.0},
        {0: 6.0},
        {4: 3.1, 2: 2.9},
        {0: 6.0},
        {3: 6.0},
      ]);
      final idx = LexiconV3Index.fromTerms(['唐揚げ', '焼き鳥']);
      final store = InMemoryTranslationStore(
        terms: const {
          '唐揚げ': TranslationRecord(canonicalJp: '唐揚げ', nameEn: 'Fried Chicken'),
          '焼き鳥': TranslationRecord(canonicalJp: '焼き鳥', nameEn: 'Yakitori'),
        },
      );
      final pipe = LexiconV3Pipeline(idx, store);
      final tr = await pipe.lookupAndFormat('唐場げ', logpTC: logp, charToId: c2i);
      expect(tr.suggestions, isNotEmpty);
      expect(tr.suggestions.first.suggestedTerm, '唐揚げ');
      expect(tr.suggestions.first.suggestedEnglish, 'Fried Chicken');
      expect(tr.translationStatus, 'fuzzy_suggestion_english');
      expect(tr.primaryEnglish, contains('Fried Chicken'));
    });

    test('Rejects fuzzy candidate when CTC visual NLL drop exceeds gate', () async {
      const c2i = {'唐': 1, '揚': 2, 'げ': 3, '場': 4};
      // Frame 2 is overwhelmingly 場 (10.0 vs -6.0)
      final logp = _buildFrameLogp(5, [
        {1: 8.0},
        {0: 8.0},
        {4: 10.0},
        {0: 8.0},
        {3: 8.0},
      ]);
      final idx = LexiconV3Index.fromTerms(['唐揚げ']);
      final store = InMemoryTranslationStore(
        terms: const {
          '唐揚げ': TranslationRecord(canonicalJp: '唐揚げ', nameEn: 'Fried Chicken'),
        },
      );
      final pipe = LexiconV3Pipeline(idx, store);
      final tr = await pipe.lookupAndFormat('唐場げ', logpTC: logp, charToId: c2i);
      expect(tr.suggestions, isEmpty);
      expect(tr.translationStatus, 'no_lexicon_match');
    });
  });

  group('Optional Level 1 Grouping & Price-Column Bias', () {
    test('Links horizontal dishes to aligned price column and computes high p_price', () {
      List<List<double>> rect(double x, double y, double w, double h) => [
            [x, y],
            [x + w, y],
            [x + w, y + h],
            [x, y + h],
          ];
      final regions = [
        LayoutRegion(cropId: 'd1', text: '生ビール', polygon: rect(100, 100, 140, 30), isVertical: false),
        LayoutRegion(cropId: 'p1', text: '550円', polygon: rect(360, 100, 90, 30), isVertical: false),
        LayoutRegion(cropId: 'd2', text: '枝豆', polygon: rect(100, 160, 100, 30), isVertical: false),
        LayoutRegion(cropId: 'p2', text: '380円', polygon: rect(360, 160, 90, 30), isVertical: false),
        LayoutRegion(cropId: 'd3', text: '唐揚げ', polygon: rect(100, 220, 120, 30), isVertical: false),
        LayoutRegion(cropId: 'p3', text: 'B80円', polygon: rect(360, 220, 90, 30), isVertical: false),
      ];
      final grouped = groupMenuRegions(regions);
      expect(grouped['d1']!.linkedPriceTexts, ['550円']);
      expect(grouped['p1']!.linkedDishText, '生ビール');
      expect(grouped['p3']!.priceLayoutConfidence, greaterThanOrEqualTo(0.80));
    });

    test('Price bias repairs ambiguous B80円 -> 880円 and preserves 時価 allowlist', () {
      const c2i = {'B': 1, '8': 2, '0': 3, '円': 4, '時': 5, '価': 6};
      const i2c = {1: 'B', 2: '8', 3: '0', 4: '円', 5: '時', 6: '価'};
      final logp = _buildFrameLogp(7, [
        {1: 3.1, 2: 2.9},
        {0: 6.0},
        {2: 6.0},
        {0: 6.0},
        {3: 6.0},
        {0: 6.0},
        {4: 6.0},
      ]);
      final res = decodeWithPriceBias(
        logpTC: logp,
        idToChar: i2c,
        charToId: c2i,
        unbiasedText: 'B80円',
        pPrice: 0.90,
        alphaLm: 0.0,
      );
      expect(res.applied, isTrue);
      expect(res.text, '880円');

      final allowRes = decodeWithPriceBias(
        logpTC: logp,
        idToChar: i2c,
        charToId: c2i,
        unbiasedText: '時価',
        pPrice: 0.95,
        alphaLm: 0.0,
      );
      expect(allowRes.applied, isFalse);
      expect(allowRes.reason, 'price_column_allowlist');
    });
  });

  group('Optional Category Prefix-Trie Bias & AppSettings toggles', () {
    test('CategoryPrefixTrie rewards matching prefix and caps at maxBonus', () {
      final trie = CategoryPrefixTrie(['生ビール', '焼酎ロック']);
      expect(trie.prefixBonus('生'), 0.0);
      expect(trie.prefixBonus('生ビ'), closeTo(0.22, 1e-6));
      expect(trie.prefixBonus('生ビール'), greaterThan(0.5));
      expect(trie.prefixBonus('ラーメン'), 0.0);
    });

    test('AppSettings defaults optional layout and category toggles to false', () {
      expect(AppSettings.defaults.enableLayoutGroupingAndPriceBias, isFalse);
      expect(AppSettings.defaults.enableCategoryBiasDecoding, isFalse);
      final on = AppSettings.defaults.copyWith(
        enableLayoutGroupingAndPriceBias: true,
        enableCategoryBiasDecoding: true,
      );
      expect(on.enableLayoutGroupingAndPriceBias, isTrue);
      expect(on.enableCategoryBiasDecoding, isTrue);
      expect(on == AppSettings.defaults, isFalse);
    });
  });
}
