import 'dart:convert';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:menu_camera_flutter/models/contracts.dart';
import 'package:menu_camera_flutter/pipeline/canonical_ctc_decoder.dart';
import 'package:menu_camera_flutter/pipeline/lexicon_lookup.dart';
import 'package:menu_camera_flutter/services/ios_coreml_backend.dart';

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

    test('Native frame ID bypasses byte transfer, watchRun pushes completion, and Live Spotlight translates ROI', () async {
      final bridge = _FakeSpotlightAndNativeBridge();
      final backend = IosCoreMLBackend(
        bridge: bridge,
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

      // 2. Live Spotlight frame 1: fresh keyframe detect + recognize + translate
      expect(backend.supportsLiveSpotlight, isTrue);
      final spot1 = await backend.runLiveSpotlightStep(
        roiX: 0.14,
        roiY: 0.22,
        roiW: 0.72,
        roiH: 0.34,
        settings: AppSettings.defaults,
      );
      expect(bridge.spotlightDetectCalls, 1);
      expect(bridge.spotlightRecCalls, 1);
      expect(bridge.lastAllowSkipDetect, isFalse);
      expect(spot1.trackedFullSkip, isFalse);
      expect(spot1.items, hasLength(1));
      expect(spot1.items.first.japanese, '焼餃子');
      expect(spot1.items.first.english, 'Pan-fried Gyoza');
      for (final pt in spot1.items.first.normalizedPolygon) {
        expect(pt[0], inInclusiveRange(0.0, 1.0));
        expect(pt[1], inInclusiveRange(0.0, 1.0));
      }

      // 3. Live Spotlight frame 2: Level 1 full-skip when high-confidence & motion-tracked
      bridge.simulateSkippedTrack = true;
      final spot2 = await backend.runLiveSpotlightStep(
        roiX: 0.14,
        roiY: 0.22,
        roiW: 0.72,
        roiH: 0.34,
        settings: AppSettings.defaults,
      );
      expect(bridge.lastAllowSkipDetect, isTrue);
      expect(spot2.trackedFullSkip, isTrue);
      expect(spot2.reusedCount, 1);
      expect(spot2.freshCount, 0);
      expect(bridge.spotlightRecCalls, 1); // zero new recognizer calls!
      expect(spot2.items.first.japanese, '焼餃子');
      expect(spot2.items.first.english, 'Pan-fried Gyoza');
      expect(
        spot2.items.first.normalizedPolygon.first[0],
        greaterThan(spot1.items.first.normalizedPolygon.first[0]),
      );

      // 4. Live Spotlight frame 3: Level 2 keyframe re-detect reuses high-conf crop (zero rec calls)
      bridge.simulateSkippedTrack = false;
      bridge.simulateMotionTrackedKeyframe = true;
      final spot3 = await backend.runLiveSpotlightStep(
        roiX: 0.14,
        roiY: 0.22,
        roiW: 0.72,
        roiH: 0.34,
        settings: AppSettings.defaults,
      );
      expect(spot3.trackedFullSkip, isFalse);
      expect(spot3.reusedCount, 1);
      expect(spot3.freshCount, 0);
      expect(bridge.spotlightRecCalls, 1);

      // 5. Threshold gate: if threshold exceeds cached confidence, recomputes fresh
      final spot4 = await backend.runLiveSpotlightStep(
        roiX: 0.14,
        roiY: 0.22,
        roiW: 0.72,
        roiH: 0.34,
        settings: AppSettings.defaults,
        reuseConfidenceThreshold: 1.01,
      );
      expect(bridge.lastAllowSkipDetect, isFalse);
      expect(spot4.freshCount, 1);
      expect(bridge.spotlightRecCalls, 2);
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
  int spotlightDetectCalls = 0;
  int spotlightRecCalls = 0;
  bool lastAllowSkipDetect = false;
  bool simulateSkippedTrack = false;
  bool simulateMotionTrackedKeyframe = false;

  Uint8List _makeProbMapWithBox() {
    const sz = 64;
    final floats = Float32List(sz * sz);
    for (var y = 20; y < 44; y++) {
      for (var x = 16; x < 48; x++) {
        floats[y * sz + x] = 0.95;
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
      'prob_map_f32': _makeProbMapWithBox(),
      'canvas_size': 64,
      'ppv6_meta': {'src_w': 64.0, 'src_h': 64.0, 'new_w': 64.0, 'new_h': 64.0},
    };
  }

  @override
  Future<Map<String, dynamic>> runDetectorByNativeFrame(String nativeFrameId) async {
    nativeDetectorCalls++;
    return {
      'detector_type': 'ppocrv6_dbnet_960',
      'prob_map_f32': _makeProbMapWithBox(),
      'canvas_size': 64,
      'ppv6_meta': {'src_w': 64.0, 'src_h': 64.0, 'new_w': 64.0, 'new_h': 64.0},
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
  }) async {
    spotlightDetectCalls++;
    lastAllowSkipDetect = allowSkipDetect;
    if (simulateSkippedTrack && allowSkipDetect) {
      return {
        'skipped_detect': true,
        'motion_tracked': true,
        'motion_dx_px': 4.0,
        'motion_dy_px': -2.0,
        'motion_mad': 3.5,
        'roi_px_x': 100.0,
        'roi_px_y': 200.0,
        'roi_px_w': 64.0,
        'roi_px_h': 64.0,
        'stream_width': 1080,
        'stream_height': 1920,
      };
    }
    return {
      'skipped_detect': false,
      'motion_tracked': simulateMotionTrackedKeyframe,
      'motion_dx_px': 0.0,
      'motion_dy_px': 0.0,
      'motion_mad': simulateMotionTrackedKeyframe ? 6.0 : 255.0,
      'detector_type': 'ppocrv6_dbnet_960',
      'prob_map_f32': _makeProbMapWithBox(),
      'canvas_size': 64,
      'ppv6_meta': {'src_w': 64.0, 'src_h': 64.0, 'new_w': 64.0, 'new_h': 64.0},
      'roi_px_x': 100.0,
      'roi_px_y': 200.0,
      'roi_px_w': 64.0,
      'roi_px_h': 64.0,
      'stream_width': 1080,
      'stream_height': 1920,
    };
  }

  @override
  Future<List<Map<String, dynamic>>> runLiveSpotlightRecognizeBatch({
    required List<Map<String, dynamic>> crops,
  }) async {
    spotlightRecCalls++;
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
