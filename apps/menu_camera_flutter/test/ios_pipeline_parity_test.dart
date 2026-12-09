import 'dart:convert';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:menu_camera_flutter/models/contracts.dart';
import 'package:menu_camera_flutter/pipeline/canonical_ctc_decoder.dart';
import 'package:menu_camera_flutter/pipeline/lexicon_lookup.dart';
import 'package:menu_camera_flutter/services/ios_coreml_backend.dart';
import 'package:menu_camera_flutter/services/settings_store.dart';
import 'package:shared_preferences/shared_preferences.dart';

class _MockIosCoreMLBridge implements IosCoreMLNativeBridge {
  int detectorCalls = 0;
  int recognizerCalls = 0;

  @override
  Future<Map<String, dynamic>> initialize() async => {
        'status': 'ready',
        'backend_id': 'ios_coreml_native',
        'device_name': 'Mock iPhone 15',
        'bundle_id': 'stage4_step1000_raw_2105_v5_lmv2_lexv3_20261123',
        'capabilities': {
          'avfoundation_stream_camera': true,
          'coreml_split_recognizer': true,
          'coreml_obb_1024_detector': true,
          'readonly_sqlite_store': true,
          'compiled_models_present': true,
        },
      };

  @override
  Future<Map<String, dynamic>> runDetectorOBB1024(Uint8List imageBytes) async {
    detectorCalls++;
    // 2 anchors: anchor 0 = dish_horizontal (conf 0.92), anchor 1 = duplicate overlapping (conf 0.60)
    const n = 2;
    final raw = Float32List(7 * n);
    // cx, cy, w, h, p0, p1, angle_rad
    raw[0 * n + 0] = 512.0;
    raw[1 * n + 0] = 300.0;
    raw[2 * n + 0] = 400.0;
    raw[3 * n + 0] = 60.0;
    raw[4 * n + 0] = 0.92;
    raw[5 * n + 0] = 0.05;
    raw[6 * n + 0] = 0.0;

    raw[0 * n + 1] = 514.0;
    raw[1 * n + 1] = 301.0;
    raw[2 * n + 1] = 398.0;
    raw[3 * n + 1] = 60.0;
    raw[4 * n + 1] = 0.60;
    raw[5 * n + 1] = 0.02;
    raw[6 * n + 1] = 0.0;

    return {
      'raw_obb_f32': raw.buffer.asUint8List(),
      'num_anchors': n,
      'letterbox': {'gain': 1.0, 'pad_x': 0.0, 'pad_y': 0.0, 'src_w': 1024.0, 'src_h': 1024.0},
    };
  }

  @override
  Future<Map<String, dynamic>> runRecognizerCrop({
    required Uint8List imageBytes,
    required List<List<double>> polygon,
    required int orientationFlag,
  }) async {
    recognizerCalls++;
    // Emit crisp logits for "季節の先付と前菜" (8 chars, 16 frames interleaved with blank=0)
    // Vocab IDs in test: 1=季, 2=節, 3=の, 4=先, 5=付, 6=と, 7=前, 8=菜, 9=(, 10=（, 11=), 12=）
    const classes = 13;
    const seq = [1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0, 7, 0, 8, 0];
    final logits = Float32List(seq.length * classes);
    for (var t = 0; t < seq.length; t++) {
      for (var c = 0; c < classes; c++) {
        logits[t * classes + c] = (c == seq[t]) ? 8.0 : -4.0;
      }
    }
    return {
      'multi_window': false,
      'window_count': 1,
      'window_ranges': const [],
      'window_paths': const [],
      'valid_T': seq.length,
      'logits_f32': logits.buffer.asUint8List(),
      'crop_preview_png': Uint8List(0),
    };
  }

  @override
  Future<Map<String, TranslationRecord>> lookupSqlTerms(Set<String> terms) async {
    const db = {
      '季節': TranslationRecord(canonicalJp: '季節', nameEn: 'seasonal'),
      '先付': TranslationRecord(canonicalJp: '先付', nameEn: 'seasonal course starter (sakizuke)'),
      '前菜': TranslationRecord(canonicalJp: '前菜', nameEn: 'appetizers'),
    };
    return {for (final t in terms) if (db.containsKey(t)) t: db[t]!};
  }

  @override
  Future<PhrasePlanRecord?> lookupPhrasePlan(String canonicalPhrase) async {
    if (canonicalPhrase == '季節の先付と前菜') {
      return const PhrasePlanRecord(
        canonicalPhrase: '季節の先付と前菜',
        phraseEn: 'Seasonal Starter (Sakizuke) and Appetizers',
        provenanceSource: 'gemini_argon_v1',
      );
    }
    return null;
  }

  @override
  Future<Uint8List> loadBundledAssetBytes(String filename) async =>
      Uint8List.fromList(utf8.encode('{}'));
}

void main() {
  group('Canonical CTC + CharLM V2 R1 + Long-line overlap merger', () {
    test('Parenthesis logit pooling merges fullwidth into ASCII before CTC collapse', () {
      const c2i = {'（': 1, '(': 2, '）': 3, ')': 4, '税': 5};
      const i2c = {1: '（', 2: '(', 3: '）', 4: ')', 5: '税'};
      // Frame 0 has split mass on （ and ( that together beats blank=0
      final raw = [
        [0.4, 0.2, 0.2, -5.0, -5.0, -5.0],
        [-5.0, -5.0, -5.0, -5.0, -5.0, 5.0],
        [0.4, -5.0, -5.0, 0.2, 0.2, -5.0],
      ];
      final logp = foldParenthesisAndLogSoftmax(raw, c2i);
      expect(logp[0][1], double.negativeInfinity);
      expect(logp[2][3], double.negativeInfinity);
      expect(canonicalizeOcrText(ctcGreedyDecode(logp, i2c)), '(税)');
    });

    test('CharNGramLMV2 supports dig_unk_v2 and 326 expanded-char Unicode fallback', () {
      final lm = CharNGramLMV2(
        schemaVersion: 2,
        contextTransform: 'dig_unk_v2',
        vocabChars: const ['和', '牛', '円', '0', '1'],
        uni: const {'和': 10, '牛': 10, '円': 20},
        bi: const {'和': {'牛': 10}, '<DIG>': {'円': 15}},
        tri: const {},
        quad: const {},
      );
      // Digits share the exact same context-aware digit-neutral log-prob (no flat log(0.1) boost)
      expect(
        lm.stepLogp('<BOS>', '<BOS>', '<BOS>', '5'),
        closeTo(lm.stepLogp('<BOS>', '<BOS>', '<BOS>', '0'), 1e-9),
      );
      expect(lm.stepLogp('<BOS>', '<BOS>', '<BOS>', '5'), lessThan(lm.uniformDigitLp));
      // Expanded char not in LM vocab uses finite defaultUni fallback (no NaN / crash)
      final lpExp = lm.stepLogp('<BOS>', '<BOS>', '和', '𩸽');
      expect(lpExp.isFinite, isTrue);
      // Digit context maps to <DIG> -> 円 gets boosted
      final lpYenAfterDig = lm.stepLogp('<BOS>', '<BOS>', '8', '円');
      final lpYenAfterBos = lm.stepLogp('<BOS>', '<BOS>', '<BOS>', '円');
      expect(lpYenAfterDig, greaterThan(lpYenAfterBos));
    });

    test('R1 routing uses greedy for <=2 Unicode chars and beam4g_dn for longer lines', () {
      const i2c = {1: '鯛', 2: '刺', 3: '身'};
      final lm = CharNGramLMV2(
        schemaVersion: 2,
        contextTransform: 'dig_unk_v2',
        vocabChars: const ['鯛', '刺', '身'],
        uni: const {'鯛': 5, '刺': 5, '身': 5},
        bi: const {},
        tri: const {},
        quad: const {},
      );
      final shortLogp = [[-5.0, 0.0, -5.0, -5.0]];
      final resShort = decodeWithR1Routing(
        logpTC: shortLogp,
        idToChar: i2c,
        mode: 'charlm_r1',
        alphaLm: 0.30,
        lm: lm,
      );
      expect(resShort.routeUsed, 'r1_short_greedy');
      expect(resShort.text, '鯛');

      final longLogp = [
        [-5.0, 0.0, -5.0, -5.0],
        [0.0, -5.0, -5.0, -5.0],
        [-5.0, -5.0, 0.0, -5.0],
        [0.0, -5.0, -5.0, -5.0],
        [-5.0, -5.0, -5.0, 0.0],
      ];
      final resLong = decodeWithR1Routing(
        logpTC: longLogp,
        idToChar: i2c,
        mode: 'charlm_r1',
        alphaLm: 0.30,
        lm: lm,
      );
      expect(resLong.routeUsed, 'beam4g_dn');
      expect(resLong.text, '鯛刺身');
    });

    test('computeWindowRanges and mergeOwnedWindowTokens match >512px overlap-100', () {
      final ranges = computeWindowRanges(640, maxWidth: 512, overlap: 100);
      expect(ranges, [[0, 512], [128, 640]]);
      final p0 = List<int>.filled(128, 0)..[10] = 1..[100] = 2;
      final p1 = List<int>.filled(128, 0)..[68] = 2..[110] = 3;
      final merged = mergeOwnedWindowTokens([p0, p1], ranges);
      expect(merged, [1, 2, 3]);
    });
  });

  group('Lexicon V3 segmentation + Read-Only SQLite translation parity', () {
    test('Segments 季節の先付と前菜 cleanly while protecting compounds and prices', () async {
      final idx = LexiconV3Index.fromTerms([
        '季節', '先付', '前菜', '胡麻豆腐', '胡麻', '豆腐', '親子丼', '和牛ロース', '未翻訳料理',
      ]);
      final store = InMemoryTranslationStore(
        terms: const {
          '季節': TranslationRecord(canonicalJp: '季節', nameEn: 'seasonal'),
          '先付': TranslationRecord(canonicalJp: '先付', nameEn: 'seasonal course starter (sakizuke)'),
          '前菜': TranslationRecord(canonicalJp: '前菜', nameEn: 'appetizers'),
          '胡麻豆腐': TranslationRecord(canonicalJp: '胡麻豆腐', nameEn: 'sesame tofu'),
          '和牛ロース': TranslationRecord(canonicalJp: '和牛ロース', nameEn: 'wagyu loin'),
          '未翻訳料理': TranslationRecord(canonicalJp: '未翻訳料理', nameEn: ''),
        },
        phrasePlans: const {
          '季節の先付と前菜': PhrasePlanRecord(
            canonicalPhrase: '季節の先付と前菜',
            phraseEn: 'Seasonal Starter (Sakizuke) and Appetizers',
          ),
        },
      );
      final pipe = LexiconV3Pipeline(idx, store);

      final tr1 = await pipe.lookupAndFormat('季節の先付と前菜');
      expect(tr1.components.map((c) => '${c.text}:${c.kind}').toList(),
          ['季節:exact', 'の:particle', '先付:exact', 'と:particle', '前菜:exact']);
      expect(tr1.primaryEnglish, 'Seasonal Starter (Sakizuke) and Appetizers');

      final trComp = await pipe.lookupAndFormat('胡麻豆腐');
      expect(trComp.components.length, 1);
      expect(trComp.components.first.text, '胡麻豆腐');

      final trPrice = await pipe.lookupAndFormat('和牛ロース 1800円');
      expect(trPrice.components.map((c) => '${c.text}:${c.kind}').toList(),
          ['和牛ロース:exact', '1800円:number_or_price']);

      final trAwait = await pipe.lookupAndFormat('未翻訳料理');
      expect(trAwait.translationStatus, 'await_for_translation');
      expect(trAwait.primaryEnglish, 'Await for translation');

      final trUnk = await pipe.lookupAndFormat('謎の未知語');
      expect(trUnk.translationStatus, 'no_lexicon_match');
    });

    test('Ignores spurious OCR spaces inside Japanese terms while preserving ASCII word/number spaces', () async {
      expect(LexiconV3Pipeline.stripMenuSpaces('枝 豆'), '枝豆');
      expect(LexiconV3Pipeline.stripMenuSpaces('焼　鳥 500円'), '焼鳥500円');
      expect(LexiconV3Pipeline.stripMenuSpaces('500 600'), '500 600');
      expect(LexiconV3Pipeline.stripMenuSpaces('Hi Ball'), 'Hi Ball');

      final idx = LexiconV3Index.fromTerms(['枝豆', '枝', '豆', '焼鳥', '獺祭']);
      final store = InMemoryTranslationStore(
        terms: const {
          '枝豆': TranslationRecord(canonicalJp: '枝豆', nameEn: 'Edamame', readingHiragana: 'えだまめ', dbId: 1),
          '枝': TranslationRecord(canonicalJp: '枝', nameEn: 'Branch', readingHiragana: 'えだ', dbId: 2),
          '豆': TranslationRecord(canonicalJp: '豆', nameEn: 'Bean', readingHiragana: 'まめ', dbId: 3),
          '焼鳥': TranslationRecord(canonicalJp: '焼鳥', nameEn: 'Yakitori', readingHiragana: 'やきとり', dbId: 4),
          '獺祭': TranslationRecord(canonicalJp: '獺祭', nameEn: 'Dassai', readingHiragana: 'だっさい', dbId: 5),
        },
      );
      final pipe = LexiconV3Pipeline(idx, store);
      final tr1 = await pipe.lookupAndFormat('枝 豆');
      expect(tr1.primaryEnglish, 'Edamame');
      expect(tr1.components.map((c) => c.text).toList(), ['枝豆']);

      final tr2 = await pipe.lookupAndFormat('獺　祭 700円');
      expect(tr2.primaryEnglish, 'Dassai 700円');
      expect(tr2.components.map((c) => c.text).toList(), ['獺祭', '700円']);
    });

    test('Reorders English dish phrases using semantic_role tags (PREP, TOPPING, MOD, COUNT)', () async {
      final idx = LexiconV3Index.fromTerms([
        '鶏もも', '炭火焼き', '真鯛', '刺身', 'ポン酢', '添え', 'チーズ', '入り', 'つくね',
        '本日', '3点盛り', 'イタリアン', '風', 'サラダ', 'マグロ', 'アボカド', 'カルパッチョ',
      ]);
      final store = InMemoryTranslationStore(
        terms: const {
          '鶏もも': TranslationRecord(canonicalJp: '鶏もも', nameEn: 'Chicken Thigh', semanticRole: 'ingredient'),
          '炭火焼き': TranslationRecord(canonicalJp: '炭火焼き', nameEn: 'Charcoal-Grilled', semanticRole: 'preparation'),
          '真鯛': TranslationRecord(canonicalJp: '真鯛', nameEn: 'Sea Bream', semanticRole: 'ingredient'),
          '刺身': TranslationRecord(canonicalJp: '刺身', nameEn: 'Sashimi', semanticRole: 'preparation'),
          'ポン酢': TranslationRecord(canonicalJp: 'ポン酢', nameEn: 'Ponzu', semanticRole: 'sauce_flavor'),
          '添え': TranslationRecord(canonicalJp: '添え', nameEn: 'Garnish', semanticRole: 'qualifier'),
          'チーズ': TranslationRecord(canonicalJp: 'チーズ', nameEn: 'Cheese', semanticRole: 'ingredient'),
          '入り': TranslationRecord(canonicalJp: '入り', nameEn: 'Included', semanticRole: 'qualifier'),
          'つくね': TranslationRecord(canonicalJp: 'つくね', nameEn: 'Chicken Meatball', semanticRole: 'dish'),
          '本日': TranslationRecord(canonicalJp: '本日', nameEn: "Today's", semanticRole: 'qualifier'),
          '3点盛り': TranslationRecord(canonicalJp: '3点盛り', nameEn: '3-Piece Assortment', semanticRole: 'dish'),
          'イタリアン': TranslationRecord(canonicalJp: 'イタリアン', nameEn: 'Italian', semanticRole: 'qualifier'),
          '風': TranslationRecord(canonicalJp: '風', nameEn: 'Style', semanticRole: 'qualifier'),
          'サラダ': TranslationRecord(canonicalJp: 'サラダ', nameEn: 'Salad', semanticRole: 'dish'),
          'マグロ': TranslationRecord(canonicalJp: 'マグロ', nameEn: 'Tuna', semanticRole: 'ingredient'),
          'アボカド': TranslationRecord(canonicalJp: 'アボカド', nameEn: 'Avocado', semanticRole: 'ingredient'),
          'カルパッチョ': TranslationRecord(canonicalJp: 'カルパッチョ', nameEn: 'Carpaccio', semanticRole: 'preparation'),
        },
      );
      final pipe = LexiconV3Pipeline(idx, store);

      // [HEAD] + の + [PREP] -> [PREP] [HEAD]
      expect((await pipe.lookupAndFormat('鶏ももの炭火焼き')).primaryEnglish, 'Charcoal-Grilled Chicken Thigh');
      // Post-head noun prep (Sashimi / Carpaccio) stays AFTER fish + sauce -> `with Ponzu`
      expect((await pipe.lookupAndFormat('真鯛の刺身ポン酢添え')).primaryEnglish, 'Sea Bream Sashimi with Ponzu');
      expect((await pipe.lookupAndFormat('真鯛のポン酢')).primaryEnglish, 'Sea Bream with Ponzu');
      // [TOPPING] + 入り + [HEAD] -> [HEAD] with [TOPPING]
      expect((await pipe.lookupAndFormat('チーズ入りつくね')).primaryEnglish, 'Chicken Meatball with Cheese');
      // [MOD] + [HEAD] + [COUNT] -> [MOD] [HEAD] ([COUNT])
      expect((await pipe.lookupAndFormat('本日の刺身3点盛り')).primaryEnglish, "Today's Sashimi (3-Piece Assortment)");
      // X + 風 -> X-Style
      expect((await pipe.lookupAndFormat('イタリアン風サラダ')).primaryEnglish, 'Italian-Style Salad');
      // A + と + B + の + [HEAD] -> A & B [HEAD]
      expect((await pipe.lookupAndFormat('マグロとアボカドのカルパッチョ')).primaryEnglish, 'Tuna & Avocado Carpaccio');
    });

    test('Handles real-menu polish rules (v1.15.2): [A]の[B][PREP], [COUNT]+[ASSORT], 冷製, 〆, 蟹カマ, ASCII, ×, multi-ing prep', () async {
      final idx = LexiconV3Index.fromTerms([
        '燻製', 'お造り', '2種', '盛り合せ', 'マッシュポテト', 'スモークチーズ', '焼き',
        '浅利', '豆腐', '紹興酒', '蒸し', '冷製', 'ローストビーフ', '〆', 'いわし',
        'カニカマ', '磯辺揚げ', '白しょうゆ', '鶏', '野菜', 'セット', 'トントロ', 'ガーリックチーズ',
      ]);
      final store = InMemoryTranslationStore(
        terms: const {
          '燻製': TranslationRecord(canonicalJp: '燻製', nameEn: 'smoked', semanticRole: 'preparation'),
          'お造り': TranslationRecord(canonicalJp: 'お造り', nameEn: 'sashimi', semanticRole: 'dish'),
          '2種': TranslationRecord(canonicalJp: '2種', nameEn: '2 varieties', semanticRole: 'course_modifier'),
          '盛り合せ': TranslationRecord(canonicalJp: '盛り合せ', nameEn: 'assorted platter', semanticRole: 'preparation'),
          'マッシュポテト': TranslationRecord(canonicalJp: 'マッシュポテト', nameEn: 'Mashed potatoes', semanticRole: 'dish'),
          'スモークチーズ': TranslationRecord(canonicalJp: 'スモークチーズ', nameEn: 'smoked cheese', semanticRole: 'ingredient'),
          '焼き': TranslationRecord(canonicalJp: '焼き', nameEn: 'grilled', semanticRole: 'preparation'),
          '浅利': TranslationRecord(canonicalJp: '浅利', nameEn: 'short-neck clam', semanticRole: 'ingredient'),
          '豆腐': TranslationRecord(canonicalJp: '豆腐', nameEn: 'tofu', semanticRole: 'ingredient'),
          '紹興酒': TranslationRecord(canonicalJp: '紹興酒', nameEn: 'Shaoxing wine', semanticRole: 'ingredient'),
          '蒸し': TranslationRecord(canonicalJp: '蒸し', nameEn: 'Steamed', semanticRole: 'preparation'),
          '冷製': TranslationRecord(canonicalJp: '冷製', nameEn: 'chilled preparation', semanticRole: 'qualifier'),
          'ローストビーフ': TranslationRecord(canonicalJp: 'ローストビーフ', nameEn: 'Roast Beef', semanticRole: 'dish'),
          '〆': TranslationRecord(canonicalJp: '〆', nameEn: 'finishing dish', semanticRole: 'course_modifier'),
          'いわし': TranslationRecord(canonicalJp: 'いわし', nameEn: 'Sardine', semanticRole: 'ingredient'),
          'カニカマ': TranslationRecord(canonicalJp: 'カニカマ', nameEn: 'imitation crab stick', semanticRole: 'ingredient'),
          '磯辺揚げ': TranslationRecord(canonicalJp: '磯辺揚げ', nameEn: 'Nori tempura', semanticRole: 'preparation'),
          '白しょうゆ': TranslationRecord(canonicalJp: '白しょうゆ', nameEn: 'white soy sauce', semanticRole: 'sauce_flavor'),
          '鶏': TranslationRecord(canonicalJp: '鶏', nameEn: 'chicken', semanticRole: 'ingredient'),
          '野菜': TranslationRecord(canonicalJp: '野菜', nameEn: 'vegetables', semanticRole: 'ingredient'),
          'セット': TranslationRecord(canonicalJp: 'セット', nameEn: 'set', semanticRole: 'course_modifier'),
          'トントロ': TranslationRecord(canonicalJp: 'トントロ', nameEn: 'fatty pork', semanticRole: 'ingredient'),
          'ガーリックチーズ': TranslationRecord(canonicalJp: 'ガーリックチーズ', nameEn: 'Garlic cheese', semanticRole: 'sauce_flavor'),
        },
      );
      final pipe = LexiconV3Pipeline(idx, store);

      expect((await pipe.lookupAndFormat('燻製お造り2種盛り合せ')).primaryEnglish, 'smoked sashimi assorted platter (2 varieties)');
      expect((await pipe.lookupAndFormat('マッシュポテトのスモークチーズ焼き')).primaryEnglish, 'grilled Mashed potatoes with smoked cheese');
      expect((await pipe.lookupAndFormat('浅利豆腐の紹興酒蒸し')).primaryEnglish, 'Steamed short-neck clam tofu in Shaoxing wine');
      expect((await pipe.lookupAndFormat('冷製ローストビーフの燻製')).primaryEnglish, 'Chilled smoked Roast Beef');
      expect((await pipe.lookupAndFormat('〆いわし')).primaryEnglish, 'Cured Sardine');
      expect((await pipe.lookupAndFormat('〆')).primaryEnglish, 'Final Course (Shime)');
      expect((await pipe.lookupAndFormat('蟹カマ磯辺揚げ')).primaryEnglish, 'imitation crab stick Nori tempura');
      expect((await pipe.lookupAndFormat('白しょうゆ RED')).primaryEnglish, 'white soy sauce RED');
      expect((await pipe.lookupAndFormat('鶏野菜蒸しセット')).primaryEnglish, 'Steamed chicken vegetables set');
      expect((await pipe.lookupAndFormat('トントロ×ガーリックチーズ')).primaryEnglish, 'fatty pork with Garlic cheese');
    });

    test('Handles を-clause boundary (漁師焼き 鮮魚の肝と中落ちをホイル焼きに) without jumping prep across を', () async {
      final idx = LexiconV3Index.fromTerms([
        '漁師焼き', '鮮魚', '肝', '中落ち', 'ホイル焼き', 'オジサン',
      ]);
      final store = InMemoryTranslationStore(
        terms: const {
          '漁師焼き': TranslationRecord(canonicalJp: '漁師焼き', nameEn: 'Fisherman-style grilled', semanticRole: 'preparation'),
          '鮮魚': TranslationRecord(canonicalJp: '鮮魚', nameEn: 'Fresh fish', semanticRole: 'ingredient'),
          '肝': TranslationRecord(canonicalJp: '肝', nameEn: 'liver', semanticRole: 'ingredient'),
          '中落ち': TranslationRecord(canonicalJp: '中落ち', nameEn: 'meat off the bone (nakaochi)', semanticRole: 'ingredient'),
          'ホイル焼き': TranslationRecord(canonicalJp: 'ホイル焼き', nameEn: 'foil-grilled', semanticRole: 'preparation'),
          'オジサン': TranslationRecord(canonicalJp: 'オジサン', nameEn: 'Goatfish (Ojisan)', semanticRole: 'ingredient'),
        },
      );
      final pipe = LexiconV3Pipeline(idx, store);

      expect(
        (await pipe.lookupAndFormat('漁師焼き 鮮魚の肝と中落ちをホイル焼きに')).primaryEnglish,
        'Fisherman-style grilled Fresh fish liver & meat off the bone (nakaochi), foil-grilled',
      );
      expect((await pipe.lookupAndFormat('オジサン')).primaryEnglish, 'Goatfish (Ojisan)');
    });
  });

  group('V5 OBB 1024 rotated NMS + IosCoreMLBackend E2E whole-page flow', () {
    test('IosCoreMLBackend runs fresh capture then cached-logits reprocess cleanly', () async {
      final bridge = _MockIosCoreMLBridge();
      const c2i = {
        '季': 1, '節': 2, 'の': 3, '先': 4, '付': 5, 'と': 6, '前': 7, '菜': 8,
        '(': 9, '（': 10, ')': 11, '）': 12,
      };
      final lm = CharNGramLMV2(
        schemaVersion: 2,
        contextTransform: 'dig_unk_v2',
        vocabChars: c2i.keys.toList(),
        uni: const {'季': 10, '節': 10, 'の': 20, '先': 10, '付': 10, 'と': 20, '前': 10, '菜': 10},
        bi: const {},
        tri: const {},
        quad: const {},
      );
      final lex = LexiconV3Index.fromTerms(['季節', '先付', '前菜']);
      final backend = IosCoreMLBackend(bridge: bridge, charToId: c2i, lm: lm, lexiconIndex: lex);

      final init = await backend.initialize();
      expect(init['status'], 'ready');

      final r1 = await backend.startCapture(
        imageBytes: Uint8List.fromList([1, 2, 3, 4]),
        filename: 'iphone_shutter.png',
        streamWidth: 1024,
        streamHeight: 1024,
        captureSource: 'ios_avfoundation_stream_buffer',
        settings: AppSettings.defaults,
      );
      // Wait for serialized execution
      PageRun cur = r1;
      for (var i = 0; i < 40 && !cur.isTerminal; i++) {
        await Future<void>.delayed(const Duration(milliseconds: 10));
        cur = await backend.fetchRun(r1.runId);
      }
      expect(cur.status, 'completed');
      expect(cur.cacheStatus, 'fresh_full_inference');
      // Overlapping duplicate OBB box suppressed by rotated ProbIoU NMS -> 1 crop
      expect(cur.crops.length, 1);
      expect(cur.crops.first.decodedOcr, '季節の先付と前菜');
      expect(cur.crops.first.translation?.primaryEnglish,
          'Seasonal Starter (Sakizuke) and Appetizers');
      expect(bridge.detectorCalls, 1);
      expect(bridge.recognizerCalls, 1);

      // Reprocess with different alpha (same conf=0.35) MUST reuse cached logits!
      final r2 = await backend.startReprocess(
        captureId: cur.captureId,
        settings: AppSettings.defaults.copyWith(charLmAlpha: 0.15),
      );
      PageRun cur2 = r2;
      for (var i = 0; i < 40 && !cur2.isTerminal; i++) {
        await Future<void>.delayed(const Duration(milliseconds: 10));
        cur2 = await backend.fetchRun(r2.runId);
      }
      expect(cur2.status, 'completed');
      expect(cur2.cacheStatus, 'reused_cached_logits');
      expect(cur2.reusedCachedLogits, isTrue);
      expect(cur2.timingsMs.detectMs, 0.0);
      expect(cur2.timingsMs.recognizeMs, 0.0);
      expect(bridge.detectorCalls, 1);
      expect(bridge.recognizerCalls, 1);
    });
  });

  group('Adaptive CharLM Beam + Top-10 Logit Trie with CTC Pitch Rescue', () {
    List<List<double>> makeLogp(List<List<double>> raw) {
      return raw.map((r) {
        final mx = r.reduce((a, b) => a > b ? a : b);
        var sum = 0.0;
        for (final v in r) {
          sum += math.exp(v - mx);
        }
        final lse = mx + math.log(sum);
        return r.map((v) => v - lse).toList();
      }).toList();
    }

    test('Adaptive CharLM beam skips Tier 0 confident crops and rescues Tier 2 uncertain crops', () {
      const i2c = {1: '焼', 2: '餃', 3: '子', 4: '塩'};
      final lm = CharNGramLMV2(
        schemaVersion: 2,
        contextTransform: 'dig_unk_v2',
        vocabChars: i2c.values.toList(),
        uni: const {'焼': 50, '餃': 50, '子': 50, '塩': 5},
        bi: const {'<BOS>': {'焼': 50}, '焼': {'餃': 50}, '餃': {'子': 50}},
        tri: const {'<BOS>\t焼': {'餃': 50}, '焼\t餃': {'子': 50}},
        quad: const {'<BOS>\t<BOS>\t焼': {'餃': 50}, '<BOS>\t焼\t餃': {'子': 50}},
      );

      final hi = makeLogp([
        [0.0, -12.0, -12.0, -12.0, -12.0],
        [-12.0, 0.0, -12.0, -12.0, -12.0],
        [-12.0, -12.0, 0.0, -12.0, -12.0],
        [-12.0, -12.0, -12.0, 0.0, -12.0],
        [0.0, -12.0, -12.0, -12.0, -12.0],
      ]);
      final r0 = decodeWithR1Routing(
        logpTC: hi,
        idToChar: i2c,
        mode: 'charlm_r1',
        alphaLm: 0.30,
        lm: lm,
        adaptiveConfidence: true,
      );
      expect(r0.routeUsed, 'adaptive_tier0_greedy_skip');
      expect(r0.confidenceTier, 0);
      expect(r0.text, '焼餃子');

      final lo = makeLogp([
        [0.0, -10.0, -10.0, -10.0, -10.0],
        [-10.0, 0.0, -10.0, -10.0, -10.0],
        [-10.0, -10.0, -0.25, -10.0, 0.0],
        [-10.0, -10.0, -10.0, 0.0, -10.0],
        [0.0, -10.0, -10.0, -10.0, -10.0],
      ]);
      final r2 = decodeWithR1Routing(
        logpTC: lo,
        idToChar: i2c,
        mode: 'charlm_r1',
        alphaLm: 0.30,
        lm: lm,
        adaptiveConfidence: true,
      );
      expect(r2.routeUsed, 'adaptive_tier2_deep_charlm_beam');
      expect(r2.confidenceTier, 2);
      expect(r2.text, '焼餃子');
    });

    test('Top-10 Logit Trie rescues both substitutions and CTC pitch-gap deletions', () {
      const i2c = {1: '焼', 2: '餃', 3: '子', 4: '塩'};
      final lex = LexiconV3Index.fromTerms(['焼餃子', '塩ラーメン']);

      final subLp = makeLogp([
        [-10.0, 0.0, -10.0, -10.0, -10.0],
        [-10.0, -10.0, -0.4, -10.0, 0.0],
        [-10.0, -10.0, -10.0, 0.0, -10.0],
      ]);
      final subHits = lex.searchLogitConstrainedTrie(subLp, i2c);
      expect(subHits.map((h) => h.term), contains('焼餃子'));

      final delLp = makeLogp([
        [-10.0, 0.0, -10.0, -10.0, -10.0],
        [0.0, -10.0, -10.0, -10.0, -10.0],
        [0.0, -10.0, -10.0, -10.0, -10.0],
        [0.0, -10.0, -1.2, -10.0, -10.0],
        [0.0, -10.0, -10.0, -10.0, -10.0],
        [-10.0, -10.0, -10.0, 0.0, -10.0],
      ]);
      final delHits = lex.searchLogitConstrainedTrie(delLp, i2c, enablePitchDeletionRescue: true);
      expect(delHits.map((h) => h.term), contains('焼餃子'));
    });

    test('Spotlight batch chunking drains all detected boxes in Progressive (3->4->4->...) and All-at-once', () {
      expect(IosCoreMLBackend.spotlightBatchChunkSizes(10, 'progressive'), [3, 4, 3]);
      expect(IosCoreMLBackend.spotlightBatchChunkSizes(12, 'progressive'), [3, 4, 4, 1]);
      expect(IosCoreMLBackend.spotlightBatchChunkSizes(15, 'progressive'), [3, 4, 4, 4]);
      expect(IosCoreMLBackend.spotlightBatchChunkSizes(7, 'progressive'), [3, 4]);
      expect(IosCoreMLBackend.spotlightBatchChunkSizes(5, 'progressive'), [3, 2]);
      expect(IosCoreMLBackend.spotlightBatchChunkSizes(2, 'progressive'), [2]);
      expect(IosCoreMLBackend.spotlightBatchChunkSizes(0, 'progressive'), isEmpty);

      expect(IosCoreMLBackend.spotlightBatchChunkSizes(10, 'all_at_once'), [10]);
      expect(IosCoreMLBackend.spotlightBatchChunkSizes(12, 'all_at_once'), [12]);
      expect(IosCoreMLBackend.spotlightBatchChunkSizes(5, 'all_at_once'), [5]);
      expect(IosCoreMLBackend.spotlightBatchChunkSizes(0, 'all_at_once'), isEmpty);
    });

    test('SettingsStore persists spotlightBatchMode & spotlightStillThreshold with defaults', () async {
      SharedPreferences.setMockInitialValues({});
      final store = SettingsStore();
      final def = await store.load();
      expect(def.spotlightBatchMode, 'progressive');
      expect(def.spotlightStillThreshold, closeTo(0.06, 1e-6));

      await store.save(
        def.copyWith(
          spotlightBatchMode: 'all_at_once',
          spotlightStillThreshold: 0.11,
        ),
      );
      final loaded = await store.load();
      expect(loaded.spotlightBatchMode, 'all_at_once');
      expect(loaded.spotlightStillThreshold, closeTo(0.11, 1e-6));

      final reset = await store.reset();
      expect(reset.spotlightBatchMode, 'progressive');
      expect(reset.spotlightStillThreshold, closeTo(0.06, 1e-6));
      final afterReset = await store.load();
      expect(afterReset.spotlightBatchMode, 'progressive');
      expect(afterReset.spotlightStillThreshold, closeTo(0.06, 1e-6));
    });

    test('Native frame ID, watchRun push, 1s dwell/drift, progressive 3->2 (150ms gap), suspend/resume, invalidation, no repeated detect, & stale rejection', () async {
      var fakeNow = DateTime.utc(2026, 12, 3, 21, 0, 0);
      final bridge = _FakeSpotlightAndNativeBridge();
      final backend = IosCoreMLBackend(
        bridge: bridge,
        clock: () => fakeNow,
        charToId: const {'焼': 1, '餃': 2, '子': 3},
        lm: CharNGramLMV2(
          schemaVersion: 2,
          contextTransform: 'dig_unk_v2',
          vocabChars: const ['焼', '餃', '子'],
          uni: const {'焼': 10, '餃': 10, '子': 10},
          bi: const {'焼': {'餃': 10}, '餃': {'子': 10}},
          tri: const {},
          quad: const {},
        ),
        lexiconIndex: LexiconV3Index.fromTerms(['焼餃子']),
      );

      // 1. Shutter with nativeFrameId uses native frame methods & pushes completion via watchRun
      final initial = await backend.startCapture(
        imageBytes: Uint8List.fromList([1, 2, 3, 4]),
        filename: 'shutter.jpg',
        streamWidth: 1080,
        streamHeight: 1920,
        captureSource: 'ios_avfoundation_stream_buffer',
        settings: AppSettings.defaults,
        nativeFrameId: 'ios_frame_77',
      );
      final terminal = await backend.watchRun(initial.runId)!.firstWhere((r) => r.isTerminal);
      expect(terminal.status, 'completed');
      expect(bridge.nativeDetectorCalls, 1);
      expect(bridge.byteDetectorCalls, 0);

      // 2. Stability dwell: 0ms, +500ms, +900ms with slow-pan break resets dwell -> 0 detector calls
      bridge.boxCount = 10;
      bridge.stabilityStable = true;
      bridge.keyframeValid = false;
      final d0 = await backend.runLiveSpotlightStep(
        roiX: 0.14, roiY: 0.22, roiW: 0.72, roiH: 0.34, settings: AppSettings.defaults,
      );
      expect(d0.phase, 'dwelling');
      expect(bridge.fullDetectCalls, 0);

      fakeNow = fakeNow.add(const Duration(milliseconds: 800));
      bridge.stabilityStable = false; // slow-pan accumulated drift exceeds threshold -> resets dwell
      final dReset = await backend.runLiveSpotlightStep(
        roiX: 0.14, roiY: 0.22, roiW: 0.72, roiH: 0.34, settings: AppSettings.defaults,
      );
      expect(dReset.phase, 'dwelling');
      expect(dReset.dwellProgress, 0.0);
      expect(bridge.fullDetectCalls, 0);

      // Fresh 500ms stability dwell (jitter stays within stability anchor)
      fakeNow = fakeNow.add(const Duration(milliseconds: 50));
      bridge.stabilityStable = true;
      await backend.runLiveSpotlightStep(
        roiX: 0.14, roiY: 0.22, roiW: 0.72, roiH: 0.34, settings: AppSettings.defaults,
      );
      expect(bridge.fullDetectCalls, 0);

      // +400ms (< 500ms) -> still dwelling
      fakeNow = fakeNow.add(const Duration(milliseconds: 400));
      final d400 = await backend.runLiveSpotlightStep(
        roiX: 0.14, roiY: 0.22, roiW: 0.72, roiH: 0.34, settings: AppSettings.defaults,
      );
      expect(d400.phase, 'dwelling');
      expect(bridge.fullDetectCalls, 0);

      // +100ms more (500ms continuous stability) -> ONE detect pass + IMMEDIATE first bucket batch of 8
      fakeNow = fakeNow.add(const Duration(milliseconds: 100));
      final p1 = await backend.runLiveSpotlightStep(
        roiX: 0.14, roiY: 0.22, roiW: 0.72, roiH: 0.34, settings: AppSettings.defaults,
      );
      expect(bridge.fullDetectCalls, 1);
      expect(bridge.recBatchSizes, [8]);
      expect(p1.phase, 'progressive_batch');
      expect(p1.items, hasLength(8));
      expect(p1.remainingCrops, 2);
      expect(p1.items.first.english, 'Pan-fried Gyoza');

      // 3. +8ms after first batch (< 16ms inter-batch gap) -> waits without running batch 2
      fakeNow = fakeNow.add(const Duration(milliseconds: 8));
      bridge.keyframeValid = true;
      final pWait = await backend.runLiveSpotlightStep(
        roiX: 0.14, roiY: 0.22, roiW: 0.72, roiH: 0.34, settings: AppSettings.defaults,
      );
      expect(pWait.phase, 'progressive_waiting');
      expect(bridge.recBatchSizes, [8]);

      // 4. Meaningful motion while keyframe still valid -> suspends batch 2 & shifts 8 polygons smoothly
      fakeNow = fakeNow.add(const Duration(milliseconds: 20));
      bridge.stabilityStable = false;
      bridge.motionDxPx = 6.0;
      final pSusp = await backend.runLiveSpotlightStep(
        roiX: 0.14, roiY: 0.22, roiW: 0.72, roiH: 0.34, settings: AppSettings.defaults,
      );
      expect(pSusp.phase, 'suspended_motion');
      expect(bridge.recBatchSizes, [8]);
      expect(
        pSusp.items.first.normalizedPolygon.first[0],
        greaterThan(p1.items.first.normalizedPolygon.first[0]),
      );

      // 5. Same keyframe settles (>= 16ms since batch 1) -> resumes and drains remaining 2 crops
      fakeNow = fakeNow.add(const Duration(milliseconds: 20));
      bridge.stabilityStable = true;
      final p2 = await backend.runLiveSpotlightStep(
        roiX: 0.14, roiY: 0.22, roiW: 0.72, roiH: 0.34, settings: AppSettings.defaults,
      );
      expect(bridge.fullDetectCalls, 1); // still only ONE detector pass!
      expect(bridge.recBatchSizes, [8, 2]);
      expect(p2.phase, 'locked');
      expect(p2.items, hasLength(10));
      expect(p2.remainingCrops, 0);

      // 6. Stable drained target: 3 more steps over +5000ms -> ZERO repeated detector or recognizer calls!
      for (var k = 0; k < 3; k++) {
        fakeNow = fakeNow.add(const Duration(seconds: 2));
        final pLock = await backend.runLiveSpotlightStep(
          roiX: 0.14, roiY: 0.22, roiW: 0.72, roiH: 0.34, settings: AppSettings.defaults,
        );
        expect(pLock.phase, 'locked');
        expect(pLock.items, hasLength(10));
      }
      expect(bridge.fullDetectCalls, 1);
      expect(bridge.recBatchSizes, [8, 2]);

      // 7. Tracking loss / safety threshold exceeded -> invalidates immediately & requires fresh 1s dwell
      bridge.keyframeValid = false;
      bridge.stabilityStable = false;
      final pInv = await backend.runLiveSpotlightStep(
        roiX: 0.14, roiY: 0.22, roiW: 0.72, roiH: 0.34, settings: AppSettings.defaults,
      );
      expect(pInv.invalidated, isTrue);
      expect(pInv.items, isEmpty);
      expect(pInv.phase, 'invalidated_reacquiring');

      // 8. All-at-once mode recognizes all 10 boxes in a single native batch after fresh dwell
      final allMode = AppSettings.defaults.copyWith(spotlightBatchMode: 'all_at_once');
      bridge.stabilityStable = true;
      await backend.runLiveSpotlightStep(
        roiX: 0.14, roiY: 0.22, roiW: 0.72, roiH: 0.34, settings: allMode,
      );
      fakeNow = fakeNow.add(const Duration(milliseconds: 1050));
      final pAll = await backend.runLiveSpotlightStep(
        roiX: 0.14, roiY: 0.22, roiW: 0.72, roiH: 0.34, settings: allMode,
      );
      expect(bridge.fullDetectCalls, 2);
      expect(bridge.recBatchSizes, [8, 2, 10]);
      expect(pAll.phase, 'locked');
      expect(pAll.items, hasLength(10));

      // 9. Stale result rejection: clearing spotlight mid-flight discards the in-flight response
      bridge.onDetectHook = () {
        backend.clearLiveSpotlightCache();
      };
      final staleRes = await backend.runLiveSpotlightStep(
        roiX: 0.14, roiY: 0.22, roiW: 0.72, roiH: 0.34, settings: allMode,
      );
      bridge.onDetectHook = null;
      expect(staleRes.stale, isTrue);
      expect(staleRes.items, isEmpty);
    });
  });
}

class _FakeSpotlightAndNativeBridge
    implements
        IosCoreMLNativeBridge,
        NativeFrameCapableIosCoreMLBridge,
        LiveSpotlightCapableIosCoreMLBridge {
  int byteDetectorCalls = 0;
  int nativeDetectorCalls = 0;
  int trackCalls = 0;
  int fullDetectCalls = 0;
  final List<int> recBatchSizes = [];
  int boxCount = 1;
  bool keyframeValid = false;
  bool stabilityStable = true;
  double motionDxPx = 0.0;
  double motionDyPx = 0.0;
  void Function()? onDetectHook;

  Uint8List _makeProbMapWithBoxes(int count) {
    const sz = 256;
    final floats = Float32List(sz * sz);
    for (var b = 0; b < count; b++) {
      final col = b % 2;
      final row = b ~/ 2;
      final x0 = col == 0 ? 16 : 136;
      final x1 = x0 + 96;
      final y0 = 16 + row * 42;
      final y1 = y0 + 16;
      if (y1 >= sz - 12) break;
      for (var y = y0; y < y1; y++) {
        for (var x = x0; x < x1; x++) {
          floats[y * sz + x] = 0.95;
        }
      }
    }
    return floats.buffer.asUint8List();
  }

  Uint8List _makeGyozaLogits() {
    // 3 frames x 4 classes (0=blank, 1=焼, 2=餃, 3=子)
    final floats = Float32List.fromList([
      -10, 10, -10, -10,
      -10, -10, 10, -10,
      -10, -10, -10, 10,
    ]);
    return floats.buffer.asUint8List();
  }

  @override
  Future<Map<String, dynamic>> initialize() async => {'status': 'ready'};

  @override
  Future<Map<String, dynamic>> runDetectorOBB1024(Uint8List imageBytes) async {
    byteDetectorCalls++;
    return {
      'detector_type': 'ppocrv6_dbnet_960',
      'prob_map_f32': _makeProbMapWithBoxes(1),
      'canvas_size': 256,
      'ppv6_meta': {'src_w': 256.0, 'src_h': 256.0, 'new_w': 256.0, 'new_h': 256.0},
    };
  }

  @override
  Future<Map<String, dynamic>> runDetectorByNativeFrame(String nativeFrameId) async {
    nativeDetectorCalls++;
    return {
      'detector_type': 'ppocrv6_dbnet_960',
      'prob_map_f32': _makeProbMapWithBoxes(1),
      'canvas_size': 256,
      'ppv6_meta': {'src_w': 256.0, 'src_h': 256.0, 'new_w': 256.0, 'new_h': 256.0},
    };
  }

  @override
  Future<Map<String, dynamic>> runRecognizerCrop({
    required Uint8List imageBytes,
    required List<List<double>> polygon,
    required int orientationFlag,
  }) async => {
    'multi_window': false,
    'valid_T': 3,
    'logits_f32': _makeGyozaLogits(),
  };

  @override
  Future<List<Map<String, dynamic>>> runRecognizerBatchByNativeFrame({
    required String nativeFrameId,
    required List<Map<String, dynamic>> crops,
  }) async => [
    for (var i = 0; i < crops.length; i++)
      {
        'multi_window': false,
        'valid_T': 3,
        'logits_f32': _makeGyozaLogits(),
      },
  ];

  @override
  Future<Map<String, dynamic>> runLiveSpotlightDetect({
    required double roiX,
    required double roiY,
    required double roiW,
    required double roiH,
    bool allowSkipDetect = false,
    bool? requestDetect,
    double stabilityDriftThreshold = 0.06,
  }) async {
    final doDetect = requestDetect ?? !allowSkipDetect;
    onDetectHook?.call();
    if (!doDetect) {
      trackCalls++;
      return {
        'skipped_detect': true,
        'unchanged_frame': false,
        'motion_tracked': keyframeValid,
        'motion_dx_px': motionDxPx,
        'motion_dy_px': motionDyPx,
        'motion_mad': stabilityStable ? 3.5 : 16.0,
        'stability_stable': stabilityStable,
        'stability_drift_norm': stabilityStable ? 0.005 : 0.05,
        'blurry': false,
        'roi_px_x': 100.0,
        'roi_px_y': 200.0,
        'roi_px_w': 128.0,
        'roi_px_h': 128.0,
        'stream_width': 1080,
        'stream_height': 1920,
      };
    }
    fullDetectCalls++;
    keyframeValid = true;
    motionDxPx = 0.0;
    motionDyPx = 0.0;
    return {
      'skipped_detect': false,
      'unchanged_frame': false,
      'motion_tracked': true,
      'motion_dx_px': 0.0,
      'motion_dy_px': 0.0,
      'motion_mad': 0.0,
      'stability_stable': stabilityStable,
      'stability_drift_norm': 0.0,
      'blurry': false,
      'detector_type': 'ppocrv6_dbnet_960',
      'prob_map_f32': _makeProbMapWithBoxes(boxCount),
      'canvas_size': 256,
      'ppv6_meta': {'src_w': 256.0, 'src_h': 256.0, 'new_w': 256.0, 'new_h': 256.0},
      'roi_px_x': 100.0,
      'roi_px_y': 200.0,
      'roi_px_w': 256.0,
      'roi_px_h': 256.0,
      'stream_width': 1080,
      'stream_height': 1920,
    };
  }

  @override
  Future<List<Map<String, dynamic>>> runLiveSpotlightRecognizeBatch({
    required List<Map<String, dynamic>> crops,
  }) async {
    recBatchSizes.add(crops.length);
    return [
      for (var i = 0; i < crops.length; i++)
        {
          'multi_window': false,
          'valid_T': 3,
          'logits_f32': _makeGyozaLogits(),
        },
    ];
  }

  @override
  Future<void> clearLiveSpotlightCache() async {}

  @override
  Future<Map<String, TranslationRecord>> lookupSqlTerms(Set<String> terms) async {
    if (terms.contains('焼餃子')) {
      return {
        '焼餃子': const TranslationRecord(
          canonicalJp: '焼餃子',
          nameEn: 'Pan-fried Gyoza',
          readingHiragana: 'やきぎょうざ',
          dbId: 1,
        ),
      };
    }
    return const {};
  }

  @override
  Future<PhrasePlanRecord?> lookupPhrasePlan(String canonicalPhrase) async => null;

  @override
  Future<Uint8List> loadBundledAssetBytes(String filename) async => Uint8List(0);
}
