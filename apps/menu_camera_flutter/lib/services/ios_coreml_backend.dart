/// Full in-process iOS Core ML Whole-Page Backend (`MenuBackend` implementation).
///
/// Combines:
///   - Native Swift Core ML + AVFoundation + read-only SQLite via `IosCoreMLNativeBridge`
///   - Shared Dart ProbIoU rotated OBB NMS (`obb_postprocess.dart`)
///   - Shared Dart Canonical CTC + Unicode-scalar CharLM V2 R1 decoder (`canonical_ctc_decoder.dart`)
///   - Shared Dart Lexicon V3 Trie/DP + read-only SQLite translation formatting (`lexicon_lookup.dart`)
///   - Serialized single-slot job coordinator, immutable settings-keyed caches, ordered capture
///     resolution parity validation, and monotonic per-stage timings.
///
/// Zero Python, zero localhost server, zero cloud APIs on iOS.
library;

import 'dart:async';
import 'dart:convert';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter/services.dart';

import '../geometry/overlay_geometry.dart';
import '../models/contracts.dart';
import '../pipeline/canonical_ctc_decoder.dart';
import '../pipeline/contextual_price_bias.dart';
import '../pipeline/layout_grouping.dart';
import '../pipeline/lexicon_lookup.dart';
import '../pipeline/obb_postprocess.dart';
import '../pipeline/ppv6_postprocess.dart';
import '../pipeline/price_split_postprocess.dart';
import 'menu_backend.dart';

/// MethodChannel byte views need not start at a four-byte boundary.
/// Read explicit little-endian IEEE754 bytes, respecting the Uint8List subview.
Float32List decodeNativeFloat32Bytes(Uint8List bytes) {
  if (bytes.lengthInBytes % 4 != 0) {
    throw FormatException(
      'Float32 payload byte count is not divisible by four',
    );
  }
  final data = ByteData.sublistView(bytes);
  return Float32List.fromList(
    List<double>.generate(
      bytes.lengthInBytes ~/ 4,
      (i) => data.getFloat32(i * 4, Endian.little),
    ),
  );
}

/// Injectable native Swift bridge interface (implemented by MethodChannel on iOS and mocks in tests).
abstract class IosCoreMLNativeBridge {
  Future<Map<String, dynamic>> initialize();
  Future<Map<String, dynamic>> runDetectorOBB1024(Uint8List imageBytes);
  Future<Map<String, dynamic>> runRecognizerCrop({
    required Uint8List imageBytes,
    required List<List<double>> polygon,
    required int orientationFlag,
  });
  Future<Map<String, TranslationRecord>> lookupSqlTerms(Set<String> terms);
  Future<PhrasePlanRecord?> lookupPhrasePlan(String canonicalPhrase);
  Future<Uint8List> loadBundledAssetBytes(String filename);
}

/// Optional batching capability implemented by [MethodChannelIosCoreMLBridge] on iOS.
abstract class BatchCapableIosCoreMLBridge {
  Future<List<Map<String, dynamic>>> runRecognizerBatch({
    required Uint8List imageBytes,
    required List<Map<String, dynamic>> crops,
  });
}

/// Optional native-frame-ID capability so Shutter Core ML inference uses the lossless
/// native CGImage retained in Swift without PNG encode/decode across MethodChannel.
abstract class NativeFrameCapableIosCoreMLBridge {
  Future<Map<String, dynamic>> runDetectorByNativeFrame(String nativeFrameId);
  Future<List<Map<String, dynamic>>> runRecognizerBatchByNativeFrame({
    required String nativeFrameId,
    required List<Map<String, dynamic>> crops,
  });
}

/// Optional v6 Multi-Language + Sakenowa Sake capability implemented by [MethodChannelIosCoreMLBridge].
abstract class MultiLangV6CapableIosCoreMLBridge {
  Future<Map<String, TranslationRecord>> lookupSqlTermsV6(
    Set<String> terms, {
    required String lang,
  });
  Future<Map<String, SakeCardInfo>> lookupSakeBrands(
    Set<String> names, {
    required String lang,
  });
  Future<Map<String, FishCardInfo>> lookupFishProfiles(Set<String> names);
  Future<Map<String, List<AmbiguousSenseRule>>> loadAmbiguousSenses();
}

/// Optional Live Spotlight capability (zero-PNG ROI detect + batch recognition + motion tracking).
abstract class LiveSpotlightCapableIosCoreMLBridge {
  Future<Map<String, dynamic>> runLiveSpotlightDetect({
    required double roiX,
    required double roiY,
    required double roiW,
    required double roiH,
    bool allowSkipDetect = false,
    bool? requestDetect,
    double stabilityDriftThreshold = 0.06,
  });
  Future<List<Map<String, dynamic>>> runLiveSpotlightRecognizeBatch({
    required List<Map<String, dynamic>> crops,
  });
  Future<void> clearLiveSpotlightCache();
}

class LiveSpotlightItem {
  const LiveSpotlightItem({
    required this.japanese,
    required this.english,
    required this.reading,
    required this.matchMethod,
    required this.confidence,
    required this.normalizedPolygon,
  });

  final String japanese;
  final String english;
  final String reading;
  final String matchMethod;
  final double confidence;

  /// Polygon points normalized to [0, 1] in full preview stream coordinates.
  final List<List<double>> normalizedPolygon;
}

class LiveSpotlightResult {
  const LiveSpotlightResult({
    required this.items,
    required this.totalMs,
    required this.detectMs,
    required this.recMs,
    required this.decodeLookupMs,
    required this.streamWidth,
    required this.streamHeight,
    this.trackedFullSkip = false,
    this.unchangedFrame = false,
    this.stale = false,
    this.invalidated = false,
    this.phase = 'scanning',
    this.dwellProgress = 0.0,
    this.remainingCrops = 0,
    this.reusedCount = 0,
    this.freshCount = 0,
  });

  final List<LiveSpotlightItem> items;
  final double totalMs;
  final double detectMs;
  final double recMs;
  final double decodeLookupMs;
  final int streamWidth;
  final int streamHeight;
  final bool trackedFullSkip;
  final bool unchangedFrame;
  final bool stale;
  final bool invalidated;
  final String phase;
  final double dwellProgress;
  final int remainingCrops;
  final int reusedCount;
  final int freshCount;
}

class MethodChannelIosCoreMLBridge
    implements
        IosCoreMLNativeBridge,
        BatchCapableIosCoreMLBridge,
        NativeFrameCapableIosCoreMLBridge,
        LiveSpotlightCapableIosCoreMLBridge,
        MultiLangV6CapableIosCoreMLBridge {
  MethodChannelIosCoreMLBridge({MethodChannel? channel})
    : _channel =
          channel ??
          const MethodChannel('com.menucamera.stage4/coreml_backend');

  final MethodChannel _channel;

  @override
  Future<Map<String, dynamic>> initialize() async {
    final res = await _channel.invokeMapMethod<String, dynamic>('initialize');
    return res ?? const <String, dynamic>{};
  }

  @override
  Future<Map<String, dynamic>> runDetectorOBB1024(Uint8List imageBytes) async {
    final res = await _channel.invokeMapMethod<String, dynamic>(
      'runDetectorOBB1024',
      {'image_bytes': imageBytes},
    );
    if (res == null) throw StateError('runDetectorOBB1024 returned null');
    return res;
  }

  @override
  Future<Map<String, dynamic>> runRecognizerCrop({
    required Uint8List imageBytes,
    required List<List<double>> polygon,
    required int orientationFlag,
  }) async {
    final res = await _channel.invokeMapMethod<String, dynamic>(
      'runRecognizerCrop',
      {
        'image_bytes': imageBytes,
        'polygon': polygon,
        'orientation_flag': orientationFlag,
      },
    );
    if (res == null) throw StateError('runRecognizerCrop returned null');
    return res;
  }

  @override
  Future<List<Map<String, dynamic>>> runRecognizerBatch({
    required Uint8List imageBytes,
    required List<Map<String, dynamic>> crops,
  }) async {
    if (crops.isEmpty) return const [];
    final res = await _channel.invokeListMethod<dynamic>(
      'runRecognizerBatch',
      {
        'image_bytes': imageBytes,
        'crops': crops,
      },
    );
    if (res == null) throw StateError('runRecognizerBatch returned null');
    return res
        .map((e) => Map<String, dynamic>.from(e as Map))
        .toList(growable: false);
  }

  @override
  Future<Map<String, dynamic>> runDetectorByNativeFrame(
    String nativeFrameId,
  ) async {
    final res = await _channel.invokeMapMethod<String, dynamic>(
      'runDetectorOBB1024',
      {'native_frame_id': nativeFrameId},
    );
    if (res == null) throw StateError('runDetectorOBB1024 returned null');
    return res;
  }

  @override
  Future<List<Map<String, dynamic>>> runRecognizerBatchByNativeFrame({
    required String nativeFrameId,
    required List<Map<String, dynamic>> crops,
  }) async {
    if (crops.isEmpty) return const [];
    final res = await _channel.invokeListMethod<dynamic>(
      'runRecognizerBatch',
      {
        'native_frame_id': nativeFrameId,
        'crops': crops,
      },
    );
    if (res == null) throw StateError('runRecognizerBatch returned null');
    return res
        .map((e) => Map<String, dynamic>.from(e as Map))
        .toList(growable: false);
  }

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
    final res = await _channel.invokeMapMethod<String, dynamic>(
      'runLiveSpotlightDetect',
      {
        'roi_x': roiX,
        'roi_y': roiY,
        'roi_w': roiW,
        'roi_h': roiH,
        'allow_skip_detect': allowSkipDetect,
        'request_detect': requestDetect ?? !allowSkipDetect,
        'stability_drift_threshold': stabilityDriftThreshold,
      },
    );
    if (res == null) throw StateError('runLiveSpotlightDetect returned null');
    return res;
  }

  @override
  Future<List<Map<String, dynamic>>> runLiveSpotlightRecognizeBatch({
    required List<Map<String, dynamic>> crops,
  }) async {
    if (crops.isEmpty) return const [];
    final res = await _channel.invokeListMethod<dynamic>(
      'runLiveSpotlightRecognizeBatch',
      {'crops': crops},
    );
    if (res == null) {
      throw StateError('runLiveSpotlightRecognizeBatch returned null');
    }
    return res
        .map((e) => Map<String, dynamic>.from(e as Map))
        .toList(growable: false);
  }

  @override
  Future<void> clearLiveSpotlightCache() async {
    await _channel.invokeMethod<dynamic>('clearLiveSpotlightCache');
  }

  @override
  Future<Map<String, TranslationRecord>> lookupSqlTerms(
    Set<String> terms,
  ) async {
    if (terms.isEmpty) return const {};
    final res = await _channel.invokeMapMethod<String, dynamic>(
      'lookupSqlTerms',
      {'terms': terms.toList()},
    );
    if (res == null) return const {};
    final out = <String, TranslationRecord>{};
    for (final e in res.entries) {
      final m = e.value as Map?;
      if (m == null) continue;
      out[e.key] = TranslationRecord(
        canonicalJp: (m['canonical_jp'] ?? e.key).toString(),
        nameEn: (m['name_en'] ?? '').toString(),
        readingHiragana: (m['reading_hiragana'] ?? '').toString(),
        dbId: (m['db_id'] as num?)?.toInt(),
      );
    }
    return out;
  }

  @override
  Future<Map<String, TranslationRecord>> lookupSqlTermsV6(
    Set<String> terms, {
    required String lang,
  }) async {
    if (terms.isEmpty) return const {};
    final res = await _channel.invokeMapMethod<String, dynamic>(
      'lookupSqlTermsV6',
      {'terms': terms.toList(), 'lang': lang},
    );
    if (res == null) return const {};
    final out = <String, TranslationRecord>{};
    for (final e in res.entries) {
      final m = e.value as Map?;
      if (m == null) continue;
      List<String> cues = const [];
      final rawCues = m['ingredient_cues_json']?.toString() ?? '[]';
      try {
        final decoded = jsonDecode(rawCues);
        if (decoded is List) {
          cues = decoded.map((x) => x.toString()).where((x) => x.isNotEmpty).toList(growable: false);
        }
      } catch (_) {}
      out[e.key] = TranslationRecord(
        canonicalJp: (m['canonical_jp'] ?? e.key).toString(),
        nameEn: (m['name_en'] ?? '').toString(),
        readingHiragana: (m['reading_hiragana'] ?? '').toString(),
        dbId: (m['db_id'] as num?)?.toInt(),
        description: (m['description'] ?? '').toString(),
        semanticRole: (m['semantic_role'] ?? '').toString(),
        isProperNoun: m['is_proper_noun'] == true,
        isExactDish: m['is_exact_dish'] == true,
        isNotableSpecialty: m['is_notable_specialty'] == true,
        region: (m['region'] ?? '').toString(),
        season: (m['season'] ?? '').toString(),
        ingredientCues: cues,
      );
    }
    return out;
  }

  @override
  Future<Map<String, SakeCardInfo>> lookupSakeBrands(
    Set<String> names, {
    required String lang,
  }) async {
    if (names.isEmpty) return const {};
    final res = await _channel.invokeMapMethod<String, dynamic>(
      'lookupSakeBrands',
      {'names': names.toList(), 'lang': lang},
    );
    if (res == null) return const {};
    final out = <String, SakeCardInfo>{};
    for (final e in res.entries) {
      final m = e.value as Map?;
      if (m == null) continue;
      out[e.key] = SakeCardInfo.fromJson(Map<String, dynamic>.from(m));
    }
    return out;
  }

  @override
  Future<Map<String, FishCardInfo>> lookupFishProfiles(Set<String> names) async {
    if (names.isEmpty) return const {};
    final res = await _channel.invokeMapMethod<String, dynamic>(
      'lookupFishProfiles',
      {'names': names.toList()},
    );
    if (res == null) return const {};
    final out = <String, FishCardInfo>{};
    for (final e in res.entries) {
      final m = e.value as Map?;
      if (m == null) continue;
      out[e.key] = FishCardInfo.fromJson(Map<String, dynamic>.from(m));
    }
    return out;
  }

  @override
  Future<Map<String, List<AmbiguousSenseRule>>> loadAmbiguousSenses() async {
    final res = await _channel.invokeMapMethod<String, dynamic>(
      'loadAmbiguousSenses',
    );
    if (res == null) return const {};
    final out = <String, List<AmbiguousSenseRule>>{};
    for (final e in res.entries) {
      final m = e.value as Map?;
      if (m == null) continue;
      final rawJson = m['senses_json']?.toString() ?? '[]';
      try {
        final decoded = jsonDecode(rawJson);
        if (decoded is List) {
          final rules = <AmbiguousSenseRule>[];
          for (final item in decoded) {
            if (item is! Map) continue;
            final en = (item['en'] ?? '').toString().trim();
            if (en.isEmpty) continue;
            final kws = ((item['when_keywords'] as List?) ?? const [])
                .map((x) => x.toString())
                .toList(growable: false);
            final cats = ((item['when_categories'] as List?) ?? const [])
                .map((x) => x.toString())
                .toList(growable: false);
            rules.add(AmbiguousSenseRule(
              whenKeywords: kws,
              whenCategories: cats,
              en: en,
            ));
          }
          if (rules.isNotEmpty) out[e.key] = rules;
        }
      } catch (_) {}
    }
    return out;
  }

  @override
  Future<PhrasePlanRecord?> lookupPhrasePlan(String canonicalPhrase) async {
    final res = await _channel.invokeMapMethod<String, dynamic>(
      'lookupPhrasePlan',
      {'phrase': canonicalPhrase},
    );
    if (res == null) return null;
    return PhrasePlanRecord(
      canonicalPhrase: (res['canonical_phrase'] ?? canonicalPhrase).toString(),
      phraseEn: (res['phrase_en'] ?? '').toString(),
      provenanceSource: res['provenance_source']?.toString(),
    );
  }

  @override
  Future<Uint8List> loadBundledAssetBytes(String filename) async {
    final bytes = await _channel.invokeMethod<Uint8List>(
      'loadBundledAssetBytes',
      {'filename': filename},
    );
    if (bytes == null) throw StateError('Missing bundled asset $filename');
    return bytes;
  }
}

class _BridgeTranslationStore implements ReadOnlyTranslationStoreV6 {
  _BridgeTranslationStore(this._bridge);
  final IosCoreMLNativeBridge _bridge;

  @override
  Future<Map<String, TranslationRecord>> lookupTerms(Set<String> terms) =>
      _bridge.lookupSqlTerms(terms);

  @override
  Future<Map<String, TranslationRecord>> lookupTermsV6(
    Set<String> terms, {
    required String lang,
  }) {
    if (_bridge is MultiLangV6CapableIosCoreMLBridge) {
      return (_bridge as MultiLangV6CapableIosCoreMLBridge)
          .lookupSqlTermsV6(terms, lang: lang);
    }
    return _bridge.lookupSqlTerms(terms);
  }

  @override
  Future<Map<String, SakeCardInfo>> lookupSakeBrands(
    Set<String> names, {
    required String lang,
  }) {
    if (_bridge is MultiLangV6CapableIosCoreMLBridge) {
      return (_bridge as MultiLangV6CapableIosCoreMLBridge)
          .lookupSakeBrands(names, lang: lang);
    }
    return Future<Map<String, SakeCardInfo>>.value(const {});
  }

  @override
  Future<Map<String, FishCardInfo>> lookupFishProfiles(Set<String> names) {
    if (_bridge is MultiLangV6CapableIosCoreMLBridge) {
      return (_bridge as MultiLangV6CapableIosCoreMLBridge)
          .lookupFishProfiles(names);
    }
    return Future<Map<String, FishCardInfo>>.value(const {});
  }

  @override
  Future<Map<String, List<AmbiguousSenseRule>>> loadAmbiguousSenses() {
    if (_bridge is MultiLangV6CapableIosCoreMLBridge) {
      return (_bridge as MultiLangV6CapableIosCoreMLBridge).loadAmbiguousSenses();
    }
    return Future<Map<String, List<AmbiguousSenseRule>>>.value(const {});
  }

  @override
  Future<PhrasePlanRecord?> lookupPhrasePlan(String canonicalPhrase) =>
      _bridge.lookupPhrasePlan(canonicalPhrase);
}

class _CachedCropOcr {
  const _CachedCropOcr({
    required this.detection,
    required this.multiWindow,
    required this.windowCount,
    required this.windowRanges,
    required this.windowPaths,
    required this.logpTC,
    required this.previewPngB64,
  });

  final ObbDetection detection;
  final bool multiWindow;
  final int windowCount;
  final List<List<int>> windowRanges;
  final List<List<int>> windowPaths;
  final List<List<double>>? logpTC;
  final String? previewPngB64;
}

class _CachedCapture {
  _CachedCapture({
    required this.captureId,
    required this.imageBytes,
    required this.meta,
    this.nativeFrameId,
  });

  final String captureId;
  final Uint8List imageBytes;
  final CapturedPageMeta meta;
  final String? nativeFrameId;
  final Map<String, List<_CachedCropOcr>> ocrCacheByConf = {};
  final Map<String, List<ObbDetection>> detsByConf = {};
}

class IosCoreMLBackend implements MenuBackend {
  IosCoreMLBackend({
    IosCoreMLNativeBridge? bridge,
    Map<String, int>? charToId,
    CharNGramLMV2? lm,
    LexiconV3Index? lexiconIndex,
    DateTime Function()? clock,
  }) : _bridge = bridge ?? MethodChannelIosCoreMLBridge(),
       _clock = clock ?? DateTime.now {
    _charToId = charToId;
    _lm = lm;
    _lexiconIndex = lexiconIndex;
    if (_charToId != null) {
      _idToChar = {for (final e in _charToId!.entries) e.value: e.key};
    }
    if (_lexiconIndex != null) {
      _lexPipe = LexiconV3Pipeline(
        _lexiconIndex!,
        _BridgeTranslationStore(_bridge),
      );
    }
  }

  final IosCoreMLNativeBridge _bridge;
  final DateTime Function() _clock;
  String _deviceName = 'iOS Device (Core ML)';
  String _bundleId = 'stage4_l2v09_ema_2250_ppv6_lmv2_lexv3_20261128';
  String _status = 'initializing';

  Map<String, int>? _charToId;
  Map<int, String>? _idToChar;
  CharNGramLMV2? _lm;
  LexiconV3Index? _lexiconIndex;
  LexiconV3Pipeline? _lexPipe;
  final Map<String, CategoryPrefixTrie> _catTries = {};
  Future<void>? _textAssetsLoadFuture;

  final Map<String, _CachedCapture> _captures = {};
  final Map<String, PageRun> _runs = {};
  final Map<String, StreamController<PageRun>> _runControllers = {};
  final Set<String> _cancelledRunIds = {};
  int _runCounter = 0;
  int _capCounter = 0;
  String? _activeRunId;
  Future<void> _serialChain = Future<void>.value();

  bool _hasL6Recognizer = false;
  String _activeRecognizerVariant = 'l5';

  @override
  bool get hasL6Recognizer => _hasL6Recognizer;

  @override
  Future<bool> setRecognizerVariant(String variant) async {
    final norm = variant.toLowerCase() == 'l6' ? 'l6' : 'l5';
    _activeRecognizerVariant = norm;
    try {
      final res = await const MethodChannel('com.menucamera.stage4/coreml_backend')
          .invokeMapMethod<String, dynamic>('setRecognizerVariant', {'variant': norm});
      if (res != null) {
        _hasL6Recognizer = res['l6_recognizer_present'] == true;
        _activeRecognizerVariant =
            (res['active_recognizer_variant'] as String?) ?? norm;
      }
      return true;
    } catch (_) {
      return false;
    }
  }

  // Live Spotlight stability dwell, keyframe tracking, progressive (3->4->3) queue, & stale rejection
  bool _spotlightHasActiveKeyframe = false;
  bool _spotlightTargetDrained = false;
  List<ObbDetection> _spotlightKeyframeDets = const [];
  List<List<({LiveSpotlightItem item, List<List<double>> roiPoly})>?> _spotlightKeyframeItems = const [];
  List<int> _spotlightPendingIndices = const [];
  List<int> _spotlightBatchPlan = const [];
  DateTime? _spotlightStableSince;
  DateTime? _spotlightLastBatchCompletedAt;
  int _spotlightSessionEpoch = 0;
  String? _spotlightSettingsKey;
  static const int spotlightStabilityDwellMs = 500;
  static const int spotlightInterBatchGapMs = 16;
  static const int spotlightMaxCrops = 300;

  void _emitRunUpdate(String runId, PageRun run) {
    _runs[runId] = run;
    final ctrl = _runControllers[runId];
    if (ctrl != null && !ctrl.isClosed) {
      ctrl.add(run);
      if (run.isTerminal) {
        unawaited(ctrl.close());
        _runControllers.remove(runId);
      }
    }
  }

  @override
  String get backendLabel =>
      'iOS Core ML Native ($_deviceName • $_status) • $_bundleId';

  String _confKey(AppSettings s) =>
      '${s.yoloConfidence.toStringAsFixed(2)}_pt${s.detPixelThresh.toStringAsFixed(2)}';
  String _configId(AppSettings s) =>
      '${s.yoloConfidence.toStringAsFixed(2)}_pt${s.detPixelThresh.toStringAsFixed(2)}_${s.charLmAlpha.toStringAsFixed(2)}_${s.decodeMode}_lp${s.enableLayoutGroupingAndPriceBias ? 1 : 0}_cb${s.enableCategoryBiasDecoding ? 1 : 0}_lang_${s.targetLanguage}_apple_${s.appleTranslationMode}_rec_${s.recognizerVariant}';

  @override
  Future<Map<String, dynamic>> initialize() async {
    final info = await _bridge.initialize();
    _deviceName = (info['device_name'] as String?) ?? _deviceName;
    _bundleId = (info['bundle_id'] as String?) ?? _bundleId;
    _status = (info['status'] as String?) ?? 'unknown';
    final caps = info['capabilities'];
    if (caps is Map) {
      _hasL6Recognizer = caps['l6_recognizer_present'] == true;
      _activeRecognizerVariant =
          (caps['active_recognizer_variant'] as String?) ?? _activeRecognizerVariant;
    }
    if (_status == 'ready') {
      // Background pre-load vocab, CharLM, and Lexicon while the user aims the camera.
      unawaited(_ensureTextAssetsLoaded().catchError((_) {}));
    }
    return info;
  }

  /// Opens the native iOS Photo Library (PHPickerViewController) to select a menu photo.
  /// Returns null if the user cancels.
  Future<({Uint8List bytes, String filename, int width, int height, String? nativeFrameId, double encodeMs})?>
      pickPhotoFromLibrary() async {
    final raw = await const MethodChannel('com.menucamera.stage4/coreml_backend')
        .invokeMapMethod<String, dynamic>('pickPhotoFromLibrary');
    if (raw == null) return null;
    final bytes = raw['bytes'] as Uint8List?;
    if (bytes == null || bytes.isEmpty) return null;
    return (
      bytes: bytes,
      filename: (raw['filename'] as String?) ?? 'photo_library.jpg',
      width: (raw['width'] as num?)?.toInt() ?? 0,
      height: (raw['height'] as num?)?.toInt() ?? 0,
      nativeFrameId: raw['native_frame_id'] as String?,
      encodeMs: (raw['encode_ms'] as num?)?.toDouble() ?? 0.0,
    );
  }

  /// Runs Apple's iOS 18+ on-device Translation framework in a single batch call.
  /// Returns a list aligned with [texts] (empty strings on fallback/error/iOS<18).
  Future<List<String>> _translateBatchAppleOnDevice(
    List<String> texts, {
    required String targetLanguage,
  }) async {
    if (texts.isEmpty || _bridge is! MethodChannelIosCoreMLBridge) {
      return const [];
    }
    try {
      final raw = await const MethodChannel('com.menucamera.stage4/coreml_backend')
          .invokeMapMethod<String, dynamic>(
        'translateBatchAppleOnDevice',
        {'texts': texts, 'target_lang': targetLanguage},
      );
      if (raw == null || raw['status'] != 'ok') return const [];
      final list = raw['translations'] as List?;
      if (list == null) return const [];
      return list.map((e) => e.toString().trim()).toList(growable: false);
    } catch (_) {
      return const [];
    }
  }

  /// Translate a single Japanese phrase via Apple's iOS 18+ on-device Translation
  /// framework (also triggers the system offline pack download sheet if needed).
  Future<String?> translateSingleWithApple(
    String text, {
    required String targetLanguage,
  }) async {
    final trimmed = text.trim();
    if (trimmed.isEmpty) return null;
    final out = await _translateBatchAppleOnDevice(
      [trimmed],
      targetLanguage: targetLanguage,
    );
    if (out.isEmpty || out.first.isEmpty) return null;
    return out.first;
  }

  /// Wildcard lexicon search for the Character Mask / Fix tray.
  /// Matches `?` / `？` against the loaded offline trie and resolves translations
  /// in [targetLanguage] from the bundled SQLite dictionary.
  Future<List<Map<String, String>>> searchMaskedPattern(
    String pattern, {
    required String targetLanguage,
    int maxResults = 8,
  }) async {
    final idx = _lexiconIndex;
    if (idx == null) return const [];
    final trimmed = pattern.trim();
    if (trimmed.isEmpty) return const [];

    // Try exact/wildcard match on the whole pattern first, then on contiguous
    // sub-spans if the user masked part of a multi-word dish.
    final matchedTerms = <String>[];
    final seen = <String>{};
    void addAll(List<String> list) {
      for (final t in list) {
        if (seen.add(t)) {
          matchedTerms.add(t);
          if (matchedTerms.length >= maxResults) return;
        }
      }
    }

    addAll(idx.wildcardMatch(trimmed, maxResults: maxResults));
    if (matchedTerms.length < maxResults) {
      final chars = trimmed.runes.map(String.fromCharCode).toList(growable: false);
      if (chars.length >= 3) {
        for (var len = chars.length - 1; len >= 2 && matchedTerms.length < maxResults; len--) {
          for (var s = 0; s + len <= chars.length && matchedTerms.length < maxResults; s++) {
            final sub = chars.sublist(s, s + len).join();
            if (!sub.contains('?') && !sub.contains('？')) continue;
            addAll(idx.wildcardMatch(sub, maxResults: maxResults - matchedTerms.length));
          }
        }
      }
    }
    if (matchedTerms.isEmpty) return const [];

    Map<String, TranslationRecord> records;
    if (_bridge is MultiLangV6CapableIosCoreMLBridge) {
      records = await (_bridge as MultiLangV6CapableIosCoreMLBridge)
          .lookupSqlTermsV6(matchedTerms.toSet(), lang: targetLanguage);
    } else {
      records = await _bridge.lookupSqlTerms(matchedTerms.toSet());
    }
    return matchedTerms.map((term) {
      final rec = records[term];
      return {
        'jp': term,
        'translation': rec?.nameEn ?? '',
        'reading': rec?.readingHiragana ?? '',
      };
    }).toList(growable: false);
  }

  /// Detection-only device probe. No recognizer, vocabulary, LM or DB is loaded.
  Future<Map<String, dynamic>> runDetectorDiagnostic(
    Uint8List? imageBytes, {
    required double confidence,
    bool cpuOnly = false,
  }) async {
    final sw = Stopwatch()..start();
    final report = <String, dynamic>{
      'schema_version': 1,
      'test': imageBytes == null ? 'bundled_menu101' : 'current_capture',
      'expected_reference_boxes': imageBytes == null ? 15 : null,
      'reference_confidence': 0.35,
      'effective_confidence': confidence,
      'cpu_only': cpuOnly,
      'precision': 'fp32',
      'status': 'running',
      'stage': 'native_detector',
      'decoded_boxes': <Map<String, dynamic>>[],
      'post_nms_count': 0,
    };
    try {
      if (!confidence.isFinite || confidence < 0 || confidence > 1) {
        throw ArgumentError('Confidence must be in [0,1]');
      }
      final raw =
          await const MethodChannel('com.menucamera.stage4/coreml_backend')
              .invokeMapMethod<String, dynamic>('runDetectorDiagnostic', {
                'image_bytes': ?imageBytes,
                'cpu_only': cpuOnly,
              });
      if (raw == null) throw StateError('Native diagnostic returned no report');
      final native = Map<String, dynamic>.from((raw['native'] as Map?) ?? {});
      report['native'] = native;
      for (final key in ['source_preview_png_b64', 'detector_input_png_b64']) {
        if (native.containsKey(key)) {
          report[key] = native.remove(key);
        }
      }
      if (raw['status'] == 'failed') {
        report['stage'] = native['stage'] ?? raw['stage'];
        throw StateError(raw['error']?.toString() ?? 'Native detector failed');
      }
      report['stage'] = 'dart_decode_nms';
      final List<ObbDetection> dets;
      final Uint8List bytes;
      if (raw['detector_type'] == 'ppocrv6_dbnet_960' ||
          raw.containsKey('prob_map_f32')) {
        bytes = raw['prob_map_f32'] as Uint8List;
        final values = decodeNativeFloat32Bytes(bytes);
        final canvasSz = (raw['canvas_size'] as num).toInt();
        if (canvasSz <= 0 || values.length != canvasSz * canvasSz) {
          throw FormatException('Invalid PP-OCRv6 prob_map tensor length');
        }
        final pm = raw['ppv6_meta'] as Map;
        dets = decodePPv6ProbMap(
          values,
          PPv6DetMeta(
            srcWidth: (pm['src_w'] as num).toDouble(),
            srcHeight: (pm['src_h'] as num).toDouble(),
            newWidth: (pm['new_w'] as num).round(),
            newHeight: (pm['new_h'] as num).round(),
            canvasSize: canvasSz,
          ),
          boxThresh: confidence,
        );
      } else {
        bytes = raw['raw_obb_f32'] as Uint8List;
        final values = decodeNativeFloat32Bytes(bytes);
        final n = (raw['num_anchors'] as num).toInt();
        if (n <= 0 || values.length != 7 * n) {
          throw FormatException('Invalid detector tensor length');
        }
        if (values.any((v) => !v.isFinite)) {
          throw FormatException('Non-finite detector output');
        }
        final lb = raw['letterbox'] as Map;
        dets = decodeAndRotatedNmsObb(
          values,
          n,
          ObbLetterboxMeta(
            gain: (lb['gain'] as num).toDouble(),
            padX: (lb['pad_x'] as num).toDouble(),
            padY: (lb['pad_y'] as num).toDouble(),
            srcWidth: (lb['src_w'] as num).toDouble(),
            srcHeight: (lb['src_h'] as num).toDouble(),
          ),
          confidence: confidence,
        );
      }
      report['decoded_boxes'] = dets
          .map(
            (d) => {
              'points': d.points,
              'confidence': d.confidence,
              'class_id': d.classId,
            },
          )
          .toList();
      report['post_nms_count'] = dets.length;
      if (imageBytes == null && (confidence - 0.35).abs() < 0.0001) {
        report['reference_count_matches'] = dets.length == 15;
      }
      report['raw_payload_bytes'] = bytes.lengthInBytes;
      report['raw_byte_offset_mod4'] = bytes.offsetInBytes % 4;
      report['stage'] = 'complete';
      report['status'] = 'passed';
      if (dets.isEmpty) {
        report['warning'] = 'Detector completed but no boxes passed filtering';
      }
    } catch (e, st) {
      report['status'] = 'failed';
      report['error'] = e.toString();
      report['stack_trace'] = st.toString();
    }
    report['elapsed_ms'] = sw.elapsedMicroseconds / 1000.0;
    return report;
  }

  Future<void> _ensureTextAssetsLoaded() {
    if (_charToId != null && _lm != null && _lexiconIndex != null) {
      return Future<void>.value();
    }
    _textAssetsLoadFuture ??= _loadTextAssetsInternal().whenComplete(() {
      if (_charToId == null || _lm == null || _lexiconIndex == null) {
        _textAssetsLoadFuture = null;
      }
    });
    return _textAssetsLoadFuture!;
  }

  Future<void> _loadTextAssetsInternal() async {
    if (_charToId == null) {
      final raw = await _bridge.loadBundledAssetBytes(
        'target_vocab_active.json',
      );
      final obj = jsonDecode(utf8.decode(raw)) as Map<String, dynamic>;
      final chars = ((obj['characters'] as List?) ?? const [])
          .map((e) => e.toString())
          .toList();
      _charToId = {for (var i = 0; i < chars.length; i++) chars[i]: i + 1};
      _idToChar = {for (final e in _charToId!.entries) e.value: e.key};
    }
    if (_lm == null) {
      final raw = await _bridge.loadBundledAssetBytes(
        'char_lm_4g_hp1010_v2.json',
      );
      _lm = CharNGramLMV2.fromJsonString(utf8.decode(raw));
    }
    if (_lexiconIndex == null) {
      final raw = await _bridge.loadBundledAssetBytes(
        'lexicon_index_v3_22112026.json',
      );
      _lexiconIndex = LexiconV3Index.fromJsonString(utf8.decode(raw));
      _lexPipe = LexiconV3Pipeline(
        _lexiconIndex!,
        _BridgeTranslationStore(_bridge),
      );
    }
  }

  @override
  Future<PageRun> startCapture({
    required Uint8List imageBytes,
    required String filename,
    required int streamWidth,
    required int streamHeight,
    required String captureSource,
    required AppSettings settings,
    String? nativeFrameId,
  }) async {
    final parityOk = verifyStreamSavedParity(
      streamWidth: streamWidth,
      streamHeight: streamHeight,
      savedWidth: streamWidth,
      savedHeight: streamHeight,
    );
    if (!parityOk) {
      throw ArgumentError(
        'Invalid capture stream dimensions ${streamWidth}x$streamHeight',
      );
    }
    _capCounter++;
    final capId = 'ios_cap_$_capCounter';
    final meta = CapturedPageMeta(
      captureId: capId,
      filename: filename,
      captureSource: captureSource,
      streamWidth: streamWidth,
      streamHeight: streamHeight,
      savedWidth: streamWidth,
      savedHeight: streamHeight,
      streamSavedParity: true,
      streamSavedParityMode: 'exact',
      imageSha256: 'ios_local_${imageBytes.length}',
    );
    final cap = _CachedCapture(
      captureId: capId,
      imageBytes: imageBytes,
      meta: meta,
      nativeFrameId: nativeFrameId,
    );
    if (_captures.length >= 4) {
      _captures.remove(_captures.keys.first);
    }
    _captures[capId] = cap;
    return _enqueueRun(cap, settings, isReprocess: false);
  }

  @override
  Future<PageRun> startReprocess({
    required String captureId,
    required AppSettings settings,
  }) async {
    final cap = _captures[captureId];
    if (cap == null) {
      throw StateError('Capture $captureId not found in bounded iOS cache');
    }
    return _enqueueRun(cap, settings, isReprocess: true);
  }

  Future<PageRun> _enqueueRun(
    _CachedCapture cap,
    AppSettings settings, {
    required bool isReprocess,
  }) async {
    if (_activeRunId != null) {
      _cancelledRunIds.add(_activeRunId!);
    }
    _runCounter++;
    final runId = 'ios_run_$_runCounter';
    _activeRunId = runId;
    final reqSw = Stopwatch()..start();

    final initial = _buildRun(
      runId: runId,
      cap: cap,
      settings: settings,
      isReprocess: isReprocess,
      status: 'running',
      stage: 'queued',
      cacheStatus: 'pending',
      reusedLogits: false,
      reusedDets: false,
      counts: const CropCounts(
        rawDetections: 0,
        postprocessedLines: 0,
        completedCrops: 0,
        failedCrops: 0,
        totalWindows: 0,
        cropsTruncated: false,
      ),
      timings: const StageTimings(
        coldLoadMs: 0,
        decodeNormalizeMs: 0,
        persistMs: 0,
        detectMs: 0,
        postprocessMs: 0,
        recognizeMs: 0,
        decodeMs: 0,
        lookupMs: 0,
        firstResultMs: null,
        totalWallMs: null,
        summedCropWorkMs: 0,
      ),
      crops: const [],
    );
    _runs[runId] = initial;

    // Serialize execution strictly (max 1 in-flight model run)
    _serialChain = _serialChain.then(
      (_) => _executeRun(runId, cap, settings, isReprocess, reqSw),
    );
    return initial;
  }

  Future<void> _executeRun(
    String runId,
    _CachedCapture cap,
    AppSettings settings,
    bool isReprocess,
    Stopwatch reqSw,
  ) async {
    if (_cancelledRunIds.contains(runId)) {
      _emitRunUpdate(
        runId,
        _markCancelled(
          runId,
          cap,
          settings,
          isReprocess,
          reqSw,
          0.0,
          'cancelled_before_start',
        ),
      );
      return;
    }

    final pipeSw = Stopwatch()..start();
    final ck = _confKey(settings);
    try {
      await _ensureTextAssetsLoaded();
      final charToId = _charToId!;
      final idToChar = _idToChar!;
      final lexPipe = _lexPipe!;

      var detectMs = 0.0;
      var postMs = 0.0;
      var recMs = 0.0;
      String? recBreakdown;
      var decMs = 0.0;
      var lookMs = 0.0;
      double? firstResultMs;

      final cachedOcr = cap.ocrCacheByConf[ck];
      final canReuseLogits = cachedOcr != null;
      final cacheStatus = canReuseLogits
          ? 'reused_cached_logits'
          : 'fresh_full_inference';

      List<_CachedCropOcr> cropOcrList;
      int rawDetCount;

      if (canReuseLogits) {
        cropOcrList = cachedOcr;
        rawDetCount = cachedOcr.length;
      } else {
        final dSw = Stopwatch()..start();
        final useNativeFrame =
            cap.nativeFrameId != null &&
            _bridge is NativeFrameCapableIosCoreMLBridge;
        final detRaw = useNativeFrame
            ? await (_bridge as NativeFrameCapableIosCoreMLBridge)
                .runDetectorByNativeFrame(cap.nativeFrameId!)
            : await _bridge.runDetectorOBB1024(cap.imageBytes);
        detectMs = dSw.elapsedMicroseconds / 1000.0;
        if (_cancelledRunIds.contains(runId)) {
          _emitRunUpdate(
            runId,
            _markCancelled(
              runId,
              cap,
              settings,
              isReprocess,
              reqSw,
              pipeSw.elapsedMicroseconds / 1000.0,
              'cancelled',
            ),
          );
          return;
        }

        final pSw = Stopwatch()..start();
        final List<ObbDetection> dets;
        if (detRaw['detector_type'] == 'ppocrv6_dbnet_960' ||
            detRaw.containsKey('prob_map_f32')) {
          final probBytes = detRaw['prob_map_f32'] as Uint8List;
          final probFloats = decodeNativeFloat32Bytes(probBytes);
          final canvasSz = (detRaw['canvas_size'] as num).toInt();
          final pm = detRaw['ppv6_meta'] as Map;
          dets = decodePPv6ProbMap(
            probFloats,
            PPv6DetMeta(
              srcWidth: (pm['src_w'] as num).toDouble(),
              srcHeight: (pm['src_h'] as num).toDouble(),
              newWidth: (pm['new_w'] as num).round(),
              newHeight: (pm['new_h'] as num).round(),
              canvasSize: canvasSz,
            ),
            thresh: settings.detPixelThresh,
            boxThresh: settings.yoloConfidence,
            cutTouchingBridges: settings.enableDiagonalBridgeSplit,
          );
        } else {
          final rawBytes = detRaw['raw_obb_f32'] as Uint8List;
          final rawFloats = decodeNativeFloat32Bytes(rawBytes);
          final numAnchors = (detRaw['num_anchors'] as num).toInt();
          final lb = detRaw['letterbox'] as Map;
          final lbMeta = ObbLetterboxMeta(
            gain: (lb['gain'] as num).toDouble(),
            padX: (lb['pad_x'] as num).toDouble(),
            padY: (lb['pad_y'] as num).toDouble(),
            srcWidth: (lb['src_w'] as num).toDouble(),
            srcHeight: (lb['src_h'] as num).toDouble(),
          );
          dets = decodeAndRotatedNmsObb(
            rawFloats,
            numAnchors,
            lbMeta,
            confidence: settings.yoloConfidence,
            iouThreshold: 0.70,
          );
        }
        postMs = pSw.elapsedMicroseconds / 1000.0;
        rawDetCount = dets.length;

        cropOcrList = [];
        if (dets.isNotEmpty) {
          if (_cancelledRunIds.contains(runId)) {
            _emitRunUpdate(
              runId,
              _markCancelled(
                runId,
                cap,
                settings,
                isReprocess,
                reqSw,
                pipeSw.elapsedMicroseconds / 1000.0,
                'cancelled',
              ),
            );
            return;
          }
          final rSw = Stopwatch()..start();
          final batchReq = dets
              .map(
                (d) => <String, dynamic>{
                  'polygon': d.points,
                  'orientation_flag': d.orientationFlag,
                },
              )
              .toList(growable: false);
          if (_activeRecognizerVariant != settings.recognizerVariant) {
            await setRecognizerVariant(settings.recognizerVariant);
          }
          final batchOut = useNativeFrame
              ? await (_bridge as NativeFrameCapableIosCoreMLBridge)
                  .runRecognizerBatchByNativeFrame(
                    nativeFrameId: cap.nativeFrameId!,
                    crops: batchReq,
                  )
              : (_bridge is BatchCapableIosCoreMLBridge
                    ? await (_bridge as BatchCapableIosCoreMLBridge)
                        .runRecognizerBatch(
                          imageBytes: cap.imageBytes,
                          crops: batchReq,
                        )
                    : [
                        for (final d in dets)
                          await _bridge.runRecognizerCrop(
                            imageBytes: cap.imageBytes,
                            polygon: d.points,
                            orientationFlag: d.orientationFlag,
                          ),
                      ]);
          recMs += rSw.elapsedMicroseconds / 1000.0;
          if (batchOut.isNotEmpty) {
            final bt = batchOut.first['batch_timing_ms'];
            if (bt is Map) {
              final rMs = ((bt['rect_ms'] as num?) ?? 0).round();
              final fMs = ((bt['feat_ms'] as num?) ?? 0).round();
              final hMs = ((bt['head_ms'] as num?) ?? 0).round();
              final cMs = ((bt['copy_ms'] as num?) ?? 0).round();
              final b8 = ((bt['b8_calls'] as num?) ?? 0).toInt();
              final b1 = ((bt['b1_calls'] as num?) ?? 0).toInt();
              recBreakdown = hMs > 0
                  ? 'rect=$rMs,feat=$fMs,head=$hMs,copy=$cMs,b8=$b8/b1=$b1'
                  : 'rect=$rMs,nn=$fMs,copy=$cMs,b8=$b8/b1=$b1';
            }
          }

          final unpackSw = Stopwatch()..start();
          for (var i = 0; i < dets.length; i++) {
            final d = dets[i];
            final recOut = batchOut[i];

            final isMulti = recOut['multi_window'] as bool? ?? false;
            final winCount = (recOut['window_count'] as num?)?.toInt() ?? 1;
            final previewBytes = recOut['crop_preview_png'] as Uint8List?;
            final previewB64 = (previewBytes != null && previewBytes.isNotEmpty)
                ? base64Encode(previewBytes)
                : null;

            if (isMulti) {
              final ranges = ((recOut['window_ranges'] as List?) ?? const [])
                  .map((r) => (r as List).map((v) => (v as num).toInt()).toList())
                  .toList();
              final paths = ((recOut['window_paths'] as List?) ?? const [])
                  .map((p) => (p as List).map((v) => (v as num).toInt()).toList())
                  .toList();
              cropOcrList.add(
                _CachedCropOcr(
                  detection: d,
                  multiWindow: true,
                  windowCount: winCount,
                  windowRanges: ranges,
                  windowPaths: paths,
                  logpTC: null,
                  previewPngB64: previewB64,
                ),
              );
            } else {
              final logpTC = _decodeLogpFramesFromNative(recOut, charToId);
              cropOcrList.add(
                _CachedCropOcr(
                  detection: d,
                  multiWindow: false,
                  windowCount: 1,
                  windowRanges: const [],
                  windowPaths: const [],
                  logpTC: logpTC,
                  previewPngB64: previewB64,
                ),
              );
            }
          }
          decMs += unpackSw.elapsedMicroseconds / 1000.0;
        }
        if (!_cancelledRunIds.contains(runId)) {
          cap.ocrCacheByConf[ck] = List.unmodifiable(cropOcrList);
          cap.detsByConf[ck] = List.unmodifiable(dets);
        }
      }

      // Decode + optional Layout/Price/Category Bias + Lexicon V4 CTC-Fuzzy + SQLite lookup
      final cropsOut = <CropResult>[];
      var totalWindows = 0;
      var completed = 0;
      var failed = 0;

      // Pass 1: Unbiased decode for all crops (Confidence-Gated Adaptive CharLM Beam Search)
      final pass1Greedy = List<String?>.filled(cropOcrList.length, null);
      final pass1Decoded = List<String?>.filled(cropOcrList.length, null);
      final pass1Route = List<String?>.filled(cropOcrList.length, null);
      final pass1NumDis = List<bool>.filled(cropOcrList.length, false);
      final pass1MinProb = List<double?>.filled(cropOcrList.length, null);
      final pass1MinMargin = List<double?>.filled(cropOcrList.length, null);
      final pass1Err = List<String?>.filled(cropOcrList.length, null);

      for (var i = 0; i < cropOcrList.length; i++) {
        if (_cancelledRunIds.contains(runId)) {
          _emitRunUpdate(
            runId,
            _markCancelled(
              runId,
              cap,
              settings,
              isReprocess,
              reqSw,
              pipeSw.elapsedMicroseconds / 1000.0,
              'cancelled',
            ),
          );
          return;
        }
        final item = cropOcrList[i];
        totalWindows += item.windowCount;
        try {
          final decSw = Stopwatch()..start();
          if (item.multiWindow) {
            final mergedIds = mergeOwnedWindowTokens(
              item.windowPaths,
              item.windowRanges,
            );
            final rawMerged = mergedIds.map((id) => idToChar[id] ?? '').join();
            final greedyTxt = canonicalizeOcrText(rawMerged);
            pass1Greedy[i] = greedyTxt;
            pass1Decoded[i] = greedyTxt;
            pass1Route[i] = 'overlap512_merged_canonical_greedy_no_joint_lm';
            pass1NumDis[i] = false;
          } else {
            final dRes = decodeWithR1Routing(
              logpTC: item.logpTC!,
              idToChar: idToChar,
              mode: settings.decodeMode,
              alphaLm: settings.charLmAlpha,
              lm: _lm,
              adaptiveConfidence: true,
            );
            pass1Greedy[i] = dRes.greedy;
            pass1Decoded[i] = dRes.text;
            pass1Route[i] = dRes.routeUsed;
            pass1NumDis[i] = dRes.numericDisagreement;
            pass1MinProb[i] = dRes.minProb;
            pass1MinMargin[i] = dRes.minMargin;
          }
          decMs += decSw.elapsedMicroseconds / 1000.0;
        } catch (e) {
          pass1Err[i] = e.toString();
        }
      }

      // Optional Layout Grouping (Level 1 dish<->price + 12-category section voting)
      Map<String, CropLayoutAnnotation> layoutMap = const {};
      final runLayout = settings.enableLayoutGroupingAndPriceBias ||
          settings.enableCategoryBiasDecoding;
      if (runLayout && cropOcrList.isNotEmpty) {
        final laySw = Stopwatch()..start();
        final regions = <LayoutRegion>[];
        for (var i = 0; i < cropOcrList.length; i++) {
          if (pass1Err[i] != null) continue;
          final det = cropOcrList[i].detection;
          regions.add(
            LayoutRegion(
              cropId: 'crop_${i + 1}',
              text: pass1Decoded[i] ?? '',
              polygon: det.points,
              isVertical: det.orientationFlag == 1,
            ),
          );
        }
        layoutMap = groupMenuRegions(
          regions,
          termCategories: _lexiconIndex?.termCategories ?? const {},
          computeSectionCategories: settings.enableCategoryBiasDecoding,
        );
        postMs += laySw.elapsedMicroseconds / 1000.0;
      }

      // Pre-fetch all exact SQLite terms across the page in a single bridge call
      if (cropOcrList.isNotEmpty) {
        final preSw = Stopwatch()..start();
        await lexPipe.prefetchPageTerms(
          pass1Decoded.whereType<String>(),
          targetLanguage: settings.targetLanguage,
        );
        lookMs += preSw.elapsedMicroseconds / 1000.0;
      }

      // Pass 2: Optional Price/Category Bias + Lexicon V4 CTC-Fuzzy + SQLite lookup
      for (var i = 0; i < cropOcrList.length; i++) {
        if (_cancelledRunIds.contains(runId)) {
          _emitRunUpdate(
            runId,
            _markCancelled(
              runId,
              cap,
              settings,
              isReprocess,
              reqSw,
              pipeSw.elapsedMicroseconds / 1000.0,
              'cancelled',
            ),
          );
          return;
        }
        final item = cropOcrList[i];
        final cropId = 'crop_${i + 1}';
        if (pass1Err[i] != null) {
          cropsOut.add(
            CropResult(
              cropId: cropId,
              cropIndex: i + 1,
              status: 'failed',
              confidence: item.detection.confidence,
              orientation: item.detection.orientationLabel,
              polygon: item.detection.points,
              windowCount: item.windowCount,
              multiWindowFallback: item.multiWindow,
              cropPreviewPngB64: null,
              greedyOcr: '',
              decodedOcr: '',
              decoderRoute: 'failed',
              numericDisagreement: false,
              translation: null,
              error: pass1Err[i],
            ),
          );
          failed++;
          firstResultMs ??= reqSw.elapsedMicroseconds / 1000.0;
          continue;
        }

        try {
          final greedyTxt = pass1Greedy[i] ?? '';
          var decodedTxt = pass1Decoded[i] ?? '';
          var routeUsed = pass1Route[i] ?? 'greedy';
          final numDisagree = pass1NumDis[i];
          final ann = layoutMap[cropId];

          if (!item.multiWindow &&
              item.logpTC != null &&
              _charToId != null &&
              ann != null) {
            final decSw = Stopwatch()..start();
            if (settings.enableLayoutGroupingAndPriceBias &&
                ann.priceLayoutConfidence >= 0.65) {
              final pRes = decodeWithPriceBias(
                logpTC: item.logpTC!,
                idToChar: idToChar,
                charToId: _charToId!,
                unbiasedText: decodedTxt,
                pPrice: ann.priceLayoutConfidence,
                alphaLm: settings.charLmAlpha,
                lm: settings.decodeMode == 'greedy' ? null : _lm,
              );
              if (pRes.applied) {
                decodedTxt = pRes.text;
                routeUsed = '$routeUsed+price_bias';
              }
            } else if (settings.enableCategoryBiasDecoding &&
                ann.role == 'dish' &&
                ann.sectionCategory != null &&
                _lexiconIndex != null) {
              final cat = ann.sectionCategory!;
              final catTerms = _lexiconIndex!.termsByCategory[cat];
              if (catTerms != null && catTerms.isNotEmpty) {
                final trie = _catTries.putIfAbsent(
                  cat,
                  () => CategoryPrefixTrie(catTerms),
                );
                final cRes = decodeWithCategoryBias(
                  logpTC: item.logpTC!,
                  idToChar: idToChar,
                  charToId: _charToId!,
                  unbiasedText: decodedTxt,
                  trie: trie,
                  alphaLm: settings.charLmAlpha,
                  lm: settings.decodeMode == 'greedy' ? null : _lm,
                );
                if (cRes.applied) {
                  decodedTxt = cRes.text;
                  routeUsed = '$routeUsed+cat_bias($cat)';
                }
              }
            }
            decMs += decSw.elapsedMicroseconds / 1000.0;
          }

          final isVertCrop = item.detection.orientationLabel == 'vertical';
          final subBoxes = splitDecodedLineIntoSubBoxes(
            decodedTxt,
            item.detection.points,
            isVertical: isVertCrop,
          );
          final marginVal = pass1MinMargin[i];
          final charOcrConf = (marginVal != null && marginVal.isFinite)
              ? (1.0 / (1.0 + math.exp(-marginVal))).clamp(0.0, 1.0)
              : null;

          final isMultiSub = subBoxes.length > 1;
          for (var subIdx = 0; subIdx < subBoxes.length; subIdx++) {
            final sub = subBoxes[subIdx];
            final lkSw = Stopwatch()..start();
            final tr = await lexPipe.lookupAndFormat(
              sub.text,
              logpTC: (!isMultiSub && !item.multiWindow) ? item.logpTC : null,
              charToId: _charToId,
              idToChar: idToChar,
              minProb: pass1MinProb[i],
              minMargin: pass1MinMargin[i],
              targetLanguage: settings.targetLanguage,
              sectionCategory: ann?.sectionCategory,
            );
            lookMs += lkSw.elapsedMicroseconds / 1000.0;

            cropsOut.add(
              CropResult(
                cropId: isMultiSub ? '${cropId}_s$subIdx' : cropId,
                cropIndex: cropsOut.length + 1,
                status: 'completed',
                confidence: item.detection.confidence,
                orientation: item.detection.orientationLabel,
                polygon: sub.polygon,
                windowCount: item.windowCount,
                multiWindowFallback: item.multiWindow,
                cropPreviewPngB64: item.previewPngB64,
                greedyOcr: isMultiSub ? sub.text : greedyTxt,
                decodedOcr: sub.text,
                decoderRoute: routeUsed,
                numericDisagreement: numDisagree,
                translation: tr,
                error: null,
                layoutRole: sub.isPrice ? 'price' : ann?.role,
                linkedPrices: ann?.linkedPriceTexts ?? const [],
                linkedDish: ann?.linkedDishText,
                sectionCategory: ann?.sectionCategory,
                ocrConfidence: charOcrConf,
              ),
            );
          }
          completed++;
        } catch (e) {
          cropsOut.add(
            CropResult(
              cropId: cropId,
              cropIndex: i + 1,
              status: 'failed',
              confidence: item.detection.confidence,
              orientation: item.detection.orientationLabel,
              polygon: item.detection.points,
              windowCount: item.windowCount,
              multiWindowFallback: item.multiWindow,
              cropPreviewPngB64: null,
              greedyOcr: '',
              decodedOcr: '',
              decoderRoute: 'failed',
              numericDisagreement: false,
              translation: null,
              error: e.toString(),
            ),
          );
          failed++;
        }
        firstResultMs ??= reqSw.elapsedMicroseconds / 1000.0;
      }

      // Optional Apple iOS 18+ On-Device Translation pass (single batch call)
      if (settings.appleTranslationMode != 'off' && cropsOut.isNotEmpty) {
        final appleIndices = <int>[];
        final appleTexts = <String>[];
        for (var idx = 0; idx < cropsOut.length; idx++) {
          final c = cropsOut[idx];
          if (c.status != 'completed' || c.decodedOcr.trim().isEmpty) continue;
          final st = c.translation?.translationStatus ?? 'no_lexicon_match';
          if (st == 'numeric_or_symbol_only' || st == 'no_readable_text') {
            continue;
          }
          final needApple = settings.appleTranslationMode == 'always' ||
              (settings.appleTranslationMode == 'fallback' &&
                  (st == 'no_lexicon_match' ||
                      st == 'partial_segment_english' ||
                      st == 'fuzzy_suggestion_english'));
          if (needApple) {
            appleIndices.add(idx);
            appleTexts.add(c.decodedOcr.trim());
          }
        }
        if (appleTexts.isNotEmpty) {
          final aSw = Stopwatch()..start();
          final appleRes = await _translateBatchAppleOnDevice(
            appleTexts,
            targetLanguage: settings.targetLanguage,
          );
          lookMs += aSw.elapsedMicroseconds / 1000.0;
          for (var j = 0; j < appleIndices.length && j < appleRes.length; j++) {
            final translated = appleRes[j];
            if (translated.isEmpty) continue;
            final idx = appleIndices[j];
            final c = cropsOut[idx];
            final prevTr = c.translation;
            final mergedBadges = <String>[
              ...(prevTr?.badges ?? const []),
              settings.appleTranslationMode == 'always'
                  ? 'Apple On-Device'
                  : 'Apple Fallback',
            ];
            cropsOut[idx] = CropResult(
              cropId: c.cropId,
              cropIndex: c.cropIndex,
              status: c.status,
              confidence: c.confidence,
              orientation: c.orientation,
              polygon: c.polygon,
              windowCount: c.windowCount,
              multiWindowFallback: c.multiWindowFallback,
              cropPreviewPngB64: c.cropPreviewPngB64,
              greedyOcr: c.greedyOcr,
              decodedOcr: c.decodedOcr,
              decoderRoute: c.decoderRoute,
              numericDisagreement: c.numericDisagreement,
              translation: CropTranslation(
                primaryEnglish: translated,
                reviewedWholePhraseEn: null,
                translationStatus: settings.appleTranslationMode == 'always'
                    ? 'apple_on_device'
                    : 'apple_fallback',
                components: prevTr?.components ?? const [],
                suggestions: prevTr?.suggestions ?? const [],
                targetLanguage: settings.targetLanguage,
                unknownJpSpans: const [],
                ingredientCues: prevTr?.ingredientCues ?? const [],
                badges: mergedBadges,
                description: prevTr?.description,
                sakeCard: prevTr?.sakeCard,
                fishCard: prevTr?.fishCard,
              ),
              error: c.error,
              layoutRole: c.layoutRole,
              linkedPrices: c.linkedPrices,
              linkedDish: c.linkedDish,
              sectionCategory: c.sectionCategory,
            );
          }
        }
      }

      final reqTotMs = reqSw.elapsedMicroseconds / 1000.0;
      final pipeTotMs = pipeSw.elapsedMicroseconds / 1000.0;
      _emitRunUpdate(
        runId,
        _buildRun(
        runId: runId,
        cap: cap,
        settings: settings,
        isReprocess: isReprocess,
        status: 'completed',
        stage: 'done',
        cacheStatus: cacheStatus,
        reusedLogits: canReuseLogits,
        reusedDets: canReuseLogits,
        counts: CropCounts(
          rawDetections: rawDetCount,
          postprocessedLines: cropOcrList.length,
          completedCrops: completed,
          failedCrops: failed,
          totalWindows: totalWindows,
          cropsTruncated: false,
        ),
        timings: StageTimings(
          coldLoadMs: 0,
          decodeNormalizeMs: 0,
          persistMs: 0,
          detectMs: double.parse(detectMs.toStringAsFixed(2)),
          postprocessMs: double.parse(postMs.toStringAsFixed(2)),
          recognizeMs: double.parse(recMs.toStringAsFixed(2)),
          recognizeBreakdown: recBreakdown,
          decodeMs: double.parse(decMs.toStringAsFixed(2)),
          lookupMs: double.parse(lookMs.toStringAsFixed(2)),
          firstResultMs: firstResultMs != null
              ? double.parse(firstResultMs.toStringAsFixed(2))
              : null,
          serverPipelineWallMs: double.parse(pipeTotMs.toStringAsFixed(2)),
          serverRequestTotalMs: double.parse(reqTotMs.toStringAsFixed(2)),
          totalWallMs: double.parse(reqTotMs.toStringAsFixed(2)),
          summedCropWorkMs: double.parse(
            (recMs + decMs + lookMs).toStringAsFixed(2),
          ),
        ),
        crops: cropsOut,
      ),
      );
    } catch (e) {
      final reqTotMs = reqSw.elapsedMicroseconds / 1000.0;
      final pipeTotMs = pipeSw.elapsedMicroseconds / 1000.0;
      _emitRunUpdate(
        runId,
        _buildRun(
        runId: runId,
        cap: cap,
        settings: settings,
        isReprocess: isReprocess,
        status: 'failed',
        stage: 'error',
        cacheStatus: 'failed',
        reusedLogits: false,
        reusedDets: false,
        counts: const CropCounts(
          rawDetections: 0,
          postprocessedLines: 0,
          completedCrops: 0,
          failedCrops: 0,
          totalWindows: 0,
          cropsTruncated: false,
        ),
        timings: StageTimings(
          coldLoadMs: 0,
          decodeNormalizeMs: 0,
          persistMs: 0,
          detectMs: 0,
          postprocessMs: 0,
          recognizeMs: 0,
          decodeMs: 0,
          lookupMs: 0,
          firstResultMs: null,
          serverPipelineWallMs: double.parse(pipeTotMs.toStringAsFixed(2)),
          serverRequestTotalMs: double.parse(reqTotMs.toStringAsFixed(2)),
          totalWallMs: double.parse(reqTotMs.toStringAsFixed(2)),
          summedCropWorkMs: 0,
        ),
        crops: const [],
        error: e.toString(),
      ),
      );
    }
  }

  PageRun _markCancelled(
    String runId,
    _CachedCapture cap,
    AppSettings settings,
    bool isReprocess,
    Stopwatch reqSw,
    double pipeMs,
    String stage,
  ) {
    final reqMs = reqSw.elapsedMicroseconds / 1000.0;
    return _buildRun(
      runId: runId,
      cap: cap,
      settings: settings,
      isReprocess: isReprocess,
      status: 'cancelled',
      stage: stage,
      cacheStatus: stage,
      reusedLogits: false,
      reusedDets: false,
      counts: const CropCounts(
        rawDetections: 0,
        postprocessedLines: 0,
        completedCrops: 0,
        failedCrops: 0,
        totalWindows: 0,
        cropsTruncated: false,
      ),
      timings: StageTimings(
        coldLoadMs: 0,
        decodeNormalizeMs: 0,
        persistMs: 0,
        detectMs: 0,
        postprocessMs: 0,
        recognizeMs: 0,
        decodeMs: 0,
        lookupMs: 0,
        firstResultMs: null,
        serverPipelineWallMs: double.parse(pipeMs.toStringAsFixed(2)),
        serverRequestTotalMs: double.parse(reqMs.toStringAsFixed(2)),
        totalWallMs: double.parse(reqMs.toStringAsFixed(2)),
        summedCropWorkMs: 0,
      ),
      crops: const [],
    );
  }

  PageRun _buildRun({
    required String runId,
    required _CachedCapture cap,
    required AppSettings settings,
    required bool isReprocess,
    required String status,
    required String stage,
    required String cacheStatus,
    required bool reusedLogits,
    required bool reusedDets,
    required CropCounts counts,
    required StageTimings timings,
    required List<CropResult> crops,
    String? error,
  }) {
    return PageRun(
      runId: runId,
      captureId: cap.captureId,
      configId: _configId(settings),
      backendId: 'ios_coreml_native',
      deviceName: _deviceName,
      precision: 'fp32',
      bundleId: _bundleId,
      status: status,
      stage: stage,
      cacheStatus: cacheStatus,
      reusedCachedLogits: reusedLogits,
      reusedCachedDetections: reusedDets,
      coldOrWarm: 'warm',
      isReprocess: isReprocess,
      capture: cap.meta,
      counts: counts,
      timingsMs: timings,
      crops: crops,
      error: error,
    );
  }

  bool get supportsLiveSpotlight =>
      _bridge is LiveSpotlightCapableIosCoreMLBridge;

  int get spotlightSessionEpoch => _spotlightSessionEpoch;

  /// Decode either compact unified Top-K payload (`is_topk == true`) into O(1)/O(K)
  /// `SparseLogpFrame`s or legacy dense `logits_f32` into zero-copy `Float32List` views.
  static List<List<double>> _decodeLogpFramesFromNative(
    Map<String, dynamic> recOut,
    Map<String, int> charToId,
  ) {
    final validT = (recOut['valid_T'] as num).toInt();
    if (recOut['is_topk'] == true) {
      final topk = (recOut['topk'] as num?)?.toInt() ?? 12;
      final blanks = decodeNativeFloat32Bytes(recOut['blank_f32'] as Uint8List);
      final vals = decodeNativeFloat32Bytes(recOut['topk_vals_f32'] as Uint8List);
      final idsBytes = recOut['topk_ids_u16'] as Uint8List;
      final ids = (idsBytes.offsetInBytes % 2 == 0)
          ? idsBytes.buffer.asUint16List(idsBytes.offsetInBytes, idsBytes.lengthInBytes ~/ 2)
          : Uint8List.fromList(idsBytes).buffer.asUint16List();
      final numClasses = charToId.length + 1;
      return List<List<double>>.generate(
        validT,
        (t) => SparseLogpFrame(
          numClasses: numClasses,
          blankLogp: blanks[t],
          topIds: Uint16List.sublistView(ids, t * topk, (t + 1) * topk),
          topVals: Float32List.sublistView(vals, t * topk, (t + 1) * topk),
        ),
        growable: false,
      );
    }
    final lbBytes = recOut['logits_f32'] as Uint8List;
    final floats = decodeNativeFloat32Bytes(lbBytes);
    final classes = validT > 0 ? floats.length ~/ validT : (charToId.length + 1);
    final isLogProbs = (recOut['is_log_probs'] as bool?) ??
        (validT > 0 && classes > 0 && _firstFrameIsLogProbs(floats, classes));
    if (isLogProbs) {
      return List<List<double>>.generate(
        validT,
        (t) => Float32List.sublistView(floats, t * classes, (t + 1) * classes),
        growable: false,
      );
    }
    final rawTC = List<List<double>>.generate(
      validT,
      (t) => Float32List.sublistView(floats, t * classes, (t + 1) * classes),
      growable: false,
    );
    return foldParenthesisAndLogSoftmax(rawTC, charToId);
  }

  static bool _firstFrameIsLogProbs(Float32List floats, int classes) {
    final n = math.min(floats.length, classes);
    if (n <= 0) return false;
    var maxV = -double.infinity;
    for (var i = 0; i < n; i++) {
      final v = floats[i];
      if (v > maxV) maxV = v;
    }
    return maxV <= 1e-3;
  }

  static int _estimateDetBucketWidth(ObbDetection d) {
    final bw = d.xywhrSrc.length >= 3 ? d.xywhrSrc[2].abs() : 64.0;
    final bh = d.xywhrSrc.length >= 4 ? d.xywhrSrc[3].abs() : 64.0;
    final shortS = math.max(1.0, math.min(bw, bh));
    final longS = math.max(bw, bh);
    final estW = (longS / shortS) * 64.0;
    if (estW <= 64) return 64;
    if (estW <= 128) return 128;
    if (estW <= 256) return 256;
    if (estW <= 384) return 384;
    return 512;
  }

  /// Compute progressive (`3 -> 4 -> 4 -> ...`, draining all detected boxes) or `all_at_once` chunk sizes.
  static List<int> spotlightBatchChunkSizes(int totalCount, String mode) {
    final capped = totalCount.clamp(0, spotlightMaxCrops);
    if (capped <= 0) return const [];
    if (mode == 'all_at_once') return <int>[capped];
    final out = <int>[];
    var remaining = capped;
    final first = remaining < 3 ? remaining : 3;
    out.add(first);
    remaining -= first;
    while (remaining > 0) {
      final take = remaining < 4 ? remaining : 4;
      out.add(take);
      remaining -= take;
    }
    return out;
  }

  String _spotlightConfigKey(AppSettings s) =>
      '${_configId(s)}_sb_${s.spotlightBatchMode}_st_${(s.spotlightStillThreshold * 100).round()}';

  void _resetSpotlightKeyframe({bool resetDwell = false}) {
    _spotlightHasActiveKeyframe = false;
    _spotlightTargetDrained = false;
    _spotlightKeyframeDets = const [];
    _spotlightKeyframeItems = const [];
    _spotlightPendingIndices = const [];
    _spotlightBatchPlan = const [];
    _spotlightLastBatchCompletedAt = null;
    if (resetDwell) {
      _spotlightStableSince = null;
    }
  }

  Future<void> clearLiveSpotlightCache() async {
    _spotlightSessionEpoch++;
    _resetSpotlightKeyframe(resetDwell: true);
    _spotlightSettingsKey = null;
    if (_bridge is LiveSpotlightCapableIosCoreMLBridge) {
      await (_bridge as LiveSpotlightCapableIosCoreMLBridge)
          .clearLiveSpotlightCache();
    }
  }

  List<LiveSpotlightItem> _buildShiftedSpotlightItems({
    required double roiPxX,
    required double roiPxY,
    required double dxPx,
    required double dyPx,
    required int streamW,
    required int streamH,
  }) {
    if (streamW <= 0 || streamH <= 0) return const [];
    final out = <LiveSpotlightItem>[];
    for (var i = 0; i < _spotlightKeyframeItems.length; i++) {
      final group = _spotlightKeyframeItems[i];
      if (group == null) continue;
      for (final entry in group) {
        final item = entry.item;
        final pts = entry.roiPoly;
        final normPoly = pts
            .map(
              (p) => <double>[
                ((roiPxX + p[0] + dxPx) / streamW).clamp(0.0, 1.0),
                ((roiPxY + p[1] + dyPx) / streamH).clamp(0.0, 1.0),
              ],
            )
            .toList(growable: false);
        out.add(
          LiveSpotlightItem(
            japanese: item.japanese,
            english: item.english,
            reading: item.reading,
            matchMethod: item.matchMethod,
            confidence: item.confidence,
            normalizedPolygon: normPoly,
          ),
        );
      }
    }
    if (out.length > 1) {
      // Geometry sort: top-left -> bottom-right (X-axis first if vertical-majority, Y-axis first if horizontal)
      var vertCnt = 0;
      final centers = <(double cx, double cy)>[];
      for (final it in out) {
        var minX = 1.0, maxX = 0.0, minY = 1.0, maxY = 0.0;
        for (final p in it.normalizedPolygon) {
          if (p[0] < minX) minX = p[0];
          if (p[0] > maxX) maxX = p[0];
          if (p[1] < minY) minY = p[1];
          if (p[1] > maxY) maxY = p[1];
        }
        if ((maxY - minY) > (maxX - minX) * 1.15) vertCnt++;
        centers.add(((minX + maxX) * 0.5, (minY + maxY) * 0.5));
      }
      final isVertMenu = vertCnt > out.length / 2;
      final idxs = List<int>.generate(out.length, (i) => i);
      const bandStep = 0.04;
      idxs.sort((ia, ib) {
        final a = centers[ia];
        final b = centers[ib];
        if (isVertMenu) {
          final ax = (a.$1 / bandStep).floor();
          final bx = (b.$1 / bandStep).floor();
          if (ax != bx) return ax.compareTo(bx);
          final cyCmp = a.$2.compareTo(b.$2);
          return cyCmp != 0 ? cyCmp : a.$1.compareTo(b.$1);
        } else {
          final ay = (a.$2 / bandStep).floor();
          final by = (b.$2 / bandStep).floor();
          if (ay != by) return ay.compareTo(by);
          final cxCmp = a.$1.compareTo(b.$1);
          return cxCmp != 0 ? cxCmp : a.$2.compareTo(b.$2);
        }
      });
      return [for (final idx in idxs) out[idx]];
    }
    return out;
  }

  Future<({double recMs, double decodeLookupMs, int count, bool stale})>
      _runSpotlightRecognizeChunk({
    required LiveSpotlightCapableIosCoreMLBridge liveBridge,
    required List<int> indices,
    required AppSettings settings,
    required int startEpoch,
    required double roiPxX,
    required double roiPxY,
    required int streamW,
    required int streamH,
  }) async {
    final charToId = _charToId!;
    final idToChar = _idToChar!;
    final lm = _lm!;
    final lexPipe = _lexPipe!;

    final rSw = Stopwatch()..start();
    final batchReq = indices
        .map(
          (idx) => <String, dynamic>{
            'polygon': _spotlightKeyframeDets[idx].points,
            'orientation_flag': _spotlightKeyframeDets[idx].orientationFlag,
          },
        )
        .toList(growable: false);
    if (_activeRecognizerVariant != settings.recognizerVariant) {
      await setRecognizerVariant(settings.recognizerVariant);
    }
    final batchOut = await liveBridge.runLiveSpotlightRecognizeBatch(
      crops: batchReq,
    );
    final recMs = rSw.elapsedMicroseconds / 1000.0;
    if (startEpoch != _spotlightSessionEpoch) {
      return (recMs: recMs, decodeLookupMs: 0.0, count: 0, stale: true);
    }

    final dlSw = Stopwatch()..start();
    final decodedTexts = <String>[];
    final decodedLogps = <List<List<double>>?>[];
    final decodedMinProbs = <double?>[];
    final decodedMinMargins = <double?>[];
    final decodedConfs = <double>[];

    for (var k = 0; k < indices.length && k < batchOut.length; k++) {
      final selIdx = indices[k];
      final recOut = batchOut[k];
      final isMulti = recOut['multi_window'] as bool? ?? false;
      if (isMulti) {
        final ranges = ((recOut['window_ranges'] as List?) ?? const [])
            .map((r) => (r as List).map((v) => (v as num).toInt()).toList())
            .toList();
        final paths = ((recOut['window_paths'] as List?) ?? const [])
            .map((p) => (p as List).map((v) => (v as num).toInt()).toList())
            .toList();
        final mergedIds = mergeOwnedWindowTokens(paths, ranges);
        final rawMerged = mergedIds.map((id) => idToChar[id] ?? '').join();
        decodedTexts.add(canonicalizeOcrText(rawMerged));
        decodedLogps.add(null);
        decodedMinProbs.add(null);
        decodedMinMargins.add(null);
        decodedConfs.add(_spotlightKeyframeDets[selIdx].confidence);
      } else {
        final logpTC = _decodeLogpFramesFromNative(recOut, charToId);
        final dRes = decodeWithR1Routing(
          logpTC: logpTC,
          idToChar: idToChar,
          mode: settings.decodeMode,
          alphaLm: settings.charLmAlpha,
          lm: lm,
          adaptiveConfidence: true,
        );
        decodedTexts.add(dRes.text);
        decodedLogps.add(logpTC);
        decodedMinProbs.add(dRes.minProb);
        decodedMinMargins.add(dRes.minMargin);
        decodedConfs.add(dRes.minProb);
      }
    }

    await lexPipe.prefetchPageTerms(
      decodedTexts,
      targetLanguage: settings.targetLanguage,
    );
    if (startEpoch != _spotlightSessionEpoch) {
      return (
        recMs: recMs,
        decodeLookupMs: dlSw.elapsedMicroseconds / 1000.0,
        count: 0,
        stale: true,
      );
    }

    final results = <int, List<({LiveSpotlightItem item, List<List<double>> roiPoly})>>{};
    for (var k = 0; k < decodedTexts.length; k++) {
      final rawText = decodedTexts[k].trim();
      if (rawText.isEmpty) continue;
      final selIdx = indices[k];
      final det = _spotlightKeyframeDets[selIdx];
      final subBoxes = splitDecodedLineIntoSubBoxes(
        rawText,
        det.points,
        isVertical: det.orientationLabel == 'vertical',
      );
      final isMultiSub = subBoxes.length > 1;
      final groupOut = <({LiveSpotlightItem item, List<List<double>> roiPoly})>[];
      for (final sub in subBoxes) {
        if (isMultiSub && sub.isPrice) continue;
        final tr = await lexPipe.lookupAndFormat(
          sub.text,
          logpTC: isMultiSub ? null : decodedLogps[k],
          charToId: charToId,
          idToChar: idToChar,
          minProb: decodedMinProbs[k],
          minMargin: decodedMinMargins[k],
          targetLanguage: settings.targetLanguage,
        );
        if (startEpoch != _spotlightSessionEpoch) {
          return (
            recMs: recMs,
            decodeLookupMs: dlSw.elapsedMicroseconds / 1000.0,
            count: 0,
            stale: true,
          );
        }
        final normPoly = sub.polygon
            .map(
              (p) => <double>[
                ((roiPxX + p[0]) / streamW).clamp(0.0, 1.0),
                ((roiPxY + p[1]) / streamH).clamp(0.0, 1.0),
              ],
            )
            .toList(growable: false);
        final bestEn =
            (tr.reviewedWholePhraseEn != null &&
                tr.reviewedWholePhraseEn!.isNotEmpty)
            ? tr.reviewedWholePhraseEn!
            : tr.primaryEnglish;
        final reading = tr.components
            .map((c) => c.reading)
            .where((r) => r.isNotEmpty)
            .join(' ');
        groupOut.add((
          item: LiveSpotlightItem(
            japanese: sub.text,
            english: bestEn,
            reading: reading,
            matchMethod: tr.translationStatus,
            confidence: decodedConfs[k],
            normalizedPolygon: normPoly,
          ),
          roiPoly: sub.polygon,
        ));
      }
      if (groupOut.isNotEmpty) {
        results[selIdx] = groupOut;
      }
    }
    if (settings.appleTranslationMode != 'off' && results.isNotEmpty) {
      final appleRefs = <({int key, int subIdx})>[];
      final appleTexts = <String>[];
      for (final entry in results.entries) {
        for (var si = 0; si < entry.value.length; si++) {
          final it = entry.value[si].item;
          if (it.matchMethod == 'numeric_or_symbol_only' ||
              it.matchMethod == 'no_readable_text') {
            continue;
          }
          final needApple = settings.appleTranslationMode == 'always' ||
              (settings.appleTranslationMode == 'fallback' &&
                  (it.matchMethod == 'no_lexicon_match' ||
                      it.matchMethod == 'partial_segment_english' ||
                      it.matchMethod == 'fuzzy_suggestion_english'));
          if (needApple) {
            appleRefs.add((key: entry.key, subIdx: si));
            appleTexts.add(it.japanese);
          }
        }
      }
      if (appleTexts.isNotEmpty) {
        final appleRes = await _translateBatchAppleOnDevice(
          appleTexts,
          targetLanguage: settings.targetLanguage,
        );
        for (var j = 0; j < appleRefs.length && j < appleRes.length; j++) {
          final translated = appleRes[j];
          if (translated.isEmpty) continue;
          final ref = appleRefs[j];
          final grp = results[ref.key]!;
          final prev = grp[ref.subIdx];
          grp[ref.subIdx] = (
            item: LiveSpotlightItem(
              japanese: prev.item.japanese,
              english: translated,
              reading: prev.item.reading,
              matchMethod: settings.appleTranslationMode == 'always'
                  ? 'apple_on_device'
                  : 'apple_fallback',
              confidence: prev.item.confidence,
              normalizedPolygon: prev.item.normalizedPolygon,
            ),
            roiPoly: prev.roiPoly,
          );
        }
      }
    }
    final decodeLookupMs = dlSw.elapsedMicroseconds / 1000.0;

    for (final entry in results.entries) {
      _spotlightKeyframeItems[entry.key] = entry.value;
    }
    return (
      recMs: recMs,
      decodeLookupMs: decodeLookupMs,
      count: indices.length,
      stale: false,
    );
  }

  /// Runs a single Live Spotlight step (~50 ms tracking cadence):
  ///   1) Always runs cheap BGRA/Vision tracking (`requestDetect: false`) first.
  ///   2) Waits for ~1000 ms continuous reticle stability (allowing small hand jitter,
  ///      rejecting slow pans via stability-anchor drift) before running ONE PP-OCRv6
  ///      poly960 detection pass for up to 10 center-ranked boxes.
  ///   3) Recognizes detected crops using either `progressive` (`3 -> 4 -> 3`, 0 ms before
  ///      first batch, 150 ms AFTER each batch completes) or `all_at_once` (`<=10` in 1 batch).
  ///   4) Suspends queued batches on meaningful motion, resumes if the same keyframe settles,
  ///      and invalidates/reacquires after a fresh dwell if tracking is lost or safety drift exceeded.
  ///   5) Never re-runs PP-OCRv6 on a stable drained target.
  Future<LiveSpotlightResult> runLiveSpotlightStep({
    required double roiX,
    required double roiY,
    required double roiW,
    required double roiH,
    required AppSettings settings,
    int maxCrops = spotlightMaxCrops,
  }) async {
    if (_bridge is! LiveSpotlightCapableIosCoreMLBridge) {
      throw UnsupportedError('Live Spotlight requires native iOS Core ML bridge');
    }
    final totalSw = Stopwatch()..start();
    await _ensureTextAssetsLoaded();
    final liveBridge = _bridge as LiveSpotlightCapableIosCoreMLBridge;

    final cfgKey = _spotlightConfigKey(settings);
    if (_spotlightSettingsKey != cfgKey) {
      _spotlightSessionEpoch++;
      _resetSpotlightKeyframe(resetDwell: true);
      _spotlightSettingsKey = cfgKey;
    }
    final startEpoch = _spotlightSessionEpoch;

    // Step 1: Cheap ~50 ms tracking call (zero full-res rasterization, zero PP-OCRv6).
    final tSw = Stopwatch()..start();
    final trackRaw = await liveBridge.runLiveSpotlightDetect(
      roiX: roiX,
      roiY: roiY,
      roiW: roiW,
      roiH: roiH,
      allowSkipDetect: true,
      requestDetect: false,
      stabilityDriftThreshold: settings.spotlightStillThreshold,
    );
    var detectMs = tSw.elapsedMicroseconds / 1000.0;
    if (startEpoch != _spotlightSessionEpoch) {
      return LiveSpotlightResult(
        items: const [],
        totalMs: totalSw.elapsedMicroseconds / 1000.0,
        detectMs: detectMs,
        recMs: 0,
        decodeLookupMs: 0,
        streamWidth: 0,
        streamHeight: 0,
        stale: true,
        phase: 'stale',
      );
    }

    final roiPxX = (trackRaw['roi_px_x'] as num).toDouble();
    final roiPxY = (trackRaw['roi_px_y'] as num).toDouble();
    final streamW = (trackRaw['stream_width'] as num).toInt();
    final streamH = (trackRaw['stream_height'] as num).toInt();
    final unchangedFrame = (trackRaw['unchanged_frame'] as bool?) ?? false;
    final keyframeValid = (trackRaw['motion_tracked'] as bool?) ?? false;
    final stabilityStable = (trackRaw['stability_stable'] as bool?) ?? false;
    final isBlurry = (trackRaw['blurry'] as bool?) ?? false;
    final dxPx = (trackRaw['motion_dx_px'] as num?)?.toDouble() ?? 0.0;
    final dyPx = (trackRaw['motion_dy_px'] as num?)?.toDouble() ?? 0.0;

    final now = _clock();
    if (stabilityStable && !isBlurry) {
      _spotlightStableSince ??= now;
    } else {
      _spotlightStableSince = null;
    }

    // Step 2: Active keyframe lifecycle (track, drain progressive queue, or invalidate).
    if (_spotlightHasActiveKeyframe) {
      if (!keyframeValid) {
        // Tracking lost or safety movement threshold (>18% ROI) exceeded: invalidate & reacquire.
        _resetSpotlightKeyframe(resetDwell: true);
        return LiveSpotlightResult(
          items: const [],
          totalMs: totalSw.elapsedMicroseconds / 1000.0,
          detectMs: detectMs,
          recMs: 0,
          decodeLookupMs: 0,
          streamWidth: streamW,
          streamHeight: streamH,
          trackedFullSkip: true,
          invalidated: true,
          phase: 'invalidated_reacquiring',
        );
      }

      // Active keyframe is valid: shift already-recognized polygons smoothly with motion.
      final shiftedSoFar = _buildShiftedSpotlightItems(
        roiPxX: roiPxX,
        roiPxY: roiPxY,
        dxPx: dxPx,
        dyPx: dyPx,
        streamW: streamW,
        streamH: streamH,
      );

      if (_spotlightTargetDrained || _spotlightPendingIndices.isEmpty) {
        // Stable drained target: ZERO repeated detector or recognizer calls!
        return LiveSpotlightResult(
          items: shiftedSoFar,
          totalMs: totalSw.elapsedMicroseconds / 1000.0,
          detectMs: detectMs,
          recMs: 0,
          decodeLookupMs: 0,
          streamWidth: streamW,
          streamHeight: streamH,
          trackedFullSkip: true,
          unchangedFrame: unchangedFrame,
          phase: 'locked',
          reusedCount: shiftedSoFar.length,
          freshCount: 0,
          remainingCrops: 0,
        );
      }

      // Queued progressive batches remain: suspend during meaningful motion.
      if (!stabilityStable) {
        return LiveSpotlightResult(
          items: shiftedSoFar,
          totalMs: totalSw.elapsedMicroseconds / 1000.0,
          detectMs: detectMs,
          recMs: 0,
          decodeLookupMs: 0,
          streamWidth: streamW,
          streamHeight: streamH,
          trackedFullSkip: true,
          unchangedFrame: unchangedFrame,
          phase: 'suspended_motion',
          reusedCount: shiftedSoFar.length,
          freshCount: 0,
          remainingCrops: _spotlightPendingIndices.length,
        );
      }

      // Same valid keyframe is stable: enforce 150 ms inter-batch gap AFTER previous batch completed.
      final sinceLastBatchMs = _spotlightLastBatchCompletedAt == null
          ? spotlightInterBatchGapMs
          : now.difference(_spotlightLastBatchCompletedAt!).inMilliseconds;
      if (sinceLastBatchMs < spotlightInterBatchGapMs) {
        return LiveSpotlightResult(
          items: shiftedSoFar,
          totalMs: totalSw.elapsedMicroseconds / 1000.0,
          detectMs: detectMs,
          recMs: 0,
          decodeLookupMs: 0,
          streamWidth: streamW,
          streamHeight: streamH,
          trackedFullSkip: true,
          unchangedFrame: unchangedFrame,
          phase: 'progressive_waiting',
          reusedCount: shiftedSoFar.length,
          freshCount: 0,
          remainingCrops: _spotlightPendingIndices.length,
        );
      }

      // Dispatch the next queued recognition batch (only one in flight).
      final nextSize = _spotlightBatchPlan.isNotEmpty
          ? _spotlightBatchPlan.first
          : _spotlightPendingIndices.length;
      final chunkIndices = _spotlightPendingIndices.take(nextSize).toList(growable: false);
      final chunkRes = await _runSpotlightRecognizeChunk(
        liveBridge: liveBridge,
        indices: chunkIndices,
        settings: settings,
        startEpoch: startEpoch,
        roiPxX: roiPxX,
        roiPxY: roiPxY,
        streamW: streamW,
        streamH: streamH,
      );
      if (chunkRes.stale) {
        return LiveSpotlightResult(
          items: const [],
          totalMs: totalSw.elapsedMicroseconds / 1000.0,
          detectMs: detectMs,
          recMs: chunkRes.recMs,
          decodeLookupMs: chunkRes.decodeLookupMs,
          streamWidth: streamW,
          streamHeight: streamH,
          stale: true,
          phase: 'stale',
        );
      }

      _spotlightPendingIndices =
          _spotlightPendingIndices.skip(chunkIndices.length).toList();
      if (_spotlightBatchPlan.isNotEmpty) {
        _spotlightBatchPlan = _spotlightBatchPlan.skip(1).toList();
      }
      _spotlightLastBatchCompletedAt = _clock();
      _spotlightTargetDrained = _spotlightPendingIndices.isEmpty;

      final updatedItems = _buildShiftedSpotlightItems(
        roiPxX: roiPxX,
        roiPxY: roiPxY,
        dxPx: dxPx,
        dyPx: dyPx,
        streamW: streamW,
        streamH: streamH,
      );
      return LiveSpotlightResult(
        items: updatedItems,
        totalMs: totalSw.elapsedMicroseconds / 1000.0,
        detectMs: detectMs,
        recMs: chunkRes.recMs,
        decodeLookupMs: chunkRes.decodeLookupMs,
        streamWidth: streamW,
        streamHeight: streamH,
        trackedFullSkip: false,
        phase: _spotlightTargetDrained ? 'locked' : 'progressive_batch',
        reusedCount: shiftedSoFar.length,
        freshCount: chunkRes.count,
        remainingCrops: _spotlightPendingIndices.length,
      );
    }

    // Step 3: No active keyframe — wait for ~1000 ms continuous stability dwell before detection.
    final dwellMs = _spotlightStableSince == null
        ? 0
        : now.difference(_spotlightStableSince!).inMilliseconds;
    if (dwellMs < spotlightStabilityDwellMs || isBlurry) {
      return LiveSpotlightResult(
        items: const [],
        totalMs: totalSw.elapsedMicroseconds / 1000.0,
        detectMs: detectMs,
        recMs: 0,
        decodeLookupMs: 0,
        streamWidth: streamW,
        streamHeight: streamH,
        trackedFullSkip: true,
        unchangedFrame: unchangedFrame,
        phase: isBlurry ? 'blurry_wait' : 'dwelling',
        dwellProgress: (dwellMs / spotlightStabilityDwellMs).clamp(0.0, 1.0),
      );
    }

    // Step 4: Stability dwell qualified! Run ONE PP-OCRv6 poly960 detection pass (up to 10 boxes).
    final dSw = Stopwatch()..start();
    final detRaw = await liveBridge.runLiveSpotlightDetect(
      roiX: roiX,
      roiY: roiY,
      roiW: roiW,
      roiH: roiH,
      allowSkipDetect: false,
      requestDetect: true,
      stabilityDriftThreshold: settings.spotlightStillThreshold,
    );
    detectMs += dSw.elapsedMicroseconds / 1000.0;
    if (startEpoch != _spotlightSessionEpoch) {
      return LiveSpotlightResult(
        items: const [],
        totalMs: totalSw.elapsedMicroseconds / 1000.0,
        detectMs: detectMs,
        recMs: 0,
        decodeLookupMs: 0,
        streamWidth: streamW,
        streamHeight: streamH,
        stale: true,
        phase: 'stale',
      );
    }

    final detRoiPxX = (detRaw['roi_px_x'] as num).toDouble();
    final detRoiPxY = (detRaw['roi_px_y'] as num).toDouble();
    final detRoiPxW = (detRaw['roi_px_w'] as num).toDouble();
    final detRoiPxH = (detRaw['roi_px_h'] as num).toDouble();
    final detStreamW = (detRaw['stream_width'] as num).toInt();
    final detStreamH = (detRaw['stream_height'] as num).toInt();

    final probBytes = detRaw['prob_map_f32'] as Uint8List;
    final probFloats = decodeNativeFloat32Bytes(probBytes);
    final canvasSz = (detRaw['canvas_size'] as num).toInt();
    final pm = detRaw['ppv6_meta'] as Map;

    final dets = decodePPv6ProbMap(
      probFloats,
      PPv6DetMeta(
        srcWidth: (pm['src_w'] as num).toDouble(),
        srcHeight: (pm['src_h'] as num).toDouble(),
        newWidth: (pm['new_w'] as num).round(),
        newHeight: (pm['new_h'] as num).round(),
        canvasSize: canvasSz,
      ),
      thresh: settings.detPixelThresh,
      boxThresh: settings.yoloConfidence,
      cutTouchingBridges: settings.enableDiagonalBridgeSplit,
    );

    if (dets.isEmpty || detStreamW <= 0 || detStreamH <= 0) {
      _spotlightHasActiveKeyframe = true;
      _spotlightTargetDrained = true;
      _spotlightKeyframeDets = const [];
      _spotlightKeyframeItems = const [];
      _spotlightPendingIndices = const [];
      _spotlightBatchPlan = const [];
      return LiveSpotlightResult(
        items: const [],
        totalMs: totalSw.elapsedMicroseconds / 1000.0,
        detectMs: detectMs,
        recMs: 0,
        decodeLookupMs: 0,
        streamWidth: detStreamW,
        streamHeight: detStreamH,
        phase: 'empty_locked',
      );
    }

    // Get ALL detected boxes (up to spotlightMaxCrops=300), rank by distance to ROI center,
    // then group into same-bucket batches of 8 ordered closest-to-center first so each batch
    // executes in a single N=8 ANE dispatch and delivers immediately upon completion.
    final centerX = detRoiPxW * 0.5;
    final centerY = detRoiPxH * 0.5;
    double dist2(ObbDetection d) {
      var sx = 0.0;
      var sy = 0.0;
      for (final p in d.points) {
        sx += p[0];
        sy += p[1];
      }
      final n = d.points.isEmpty ? 1 : d.points.length;
      final dx = (sx / n - centerX) / (detRoiPxW > 1 ? detRoiPxW : 1);
      final dy = (sy / n - centerY) / (detRoiPxH > 1 ? detRoiPxH : 1);
      return dx * dx + dy * dy;
    }

    final ranked = List<ObbDetection>.from(dets)
      ..sort((a, b) => dist2(a).compareTo(dist2(b)));
    final cappedMax = maxCrops.clamp(1, spotlightMaxCrops);
    final cappedList = ranked.take(cappedMax).toList(growable: false);

    // Group into same-bucket batches of 8, ordered by each batch's closest box to reticle center
    final byBucket = <int, List<ObbDetection>>{};
    for (final d in cappedList) {
      byBucket.putIfAbsent(_estimateDetBucketWidth(d), () => <ObbDetection>[]).add(d);
    }
    final bucketBatches = <({double minDist, List<ObbDetection> items})>[];
    const spotlightMiniBatch = 8;
    for (final grp in byBucket.values) {
      for (var off = 0; off < grp.length; off += spotlightMiniBatch) {
        final sub = grp.sublist(off, math.min(off + spotlightMiniBatch, grp.length));
        bucketBatches.add((minDist: dist2(sub.first), items: sub));
      }
    }
    bucketBatches.sort((a, b) => a.minDist.compareTo(b.minDist));

    final selected = <ObbDetection>[];
    final batchPlan = <int>[];
    if (settings.spotlightBatchMode == 'all_at_once') {
      for (final b in bucketBatches) {
        selected.addAll(b.items);
      }
      if (selected.isNotEmpty) batchPlan.add(selected.length);
    } else {
      for (final b in bucketBatches) {
        selected.addAll(b.items);
        batchPlan.add(b.items.length);
      }
    }

    _spotlightHasActiveKeyframe = true;
    _spotlightKeyframeDets = selected;
    _spotlightKeyframeItems = List<List<({LiveSpotlightItem item, List<List<double>> roiPoly})>?>.filled(selected.length, null);
    _spotlightPendingIndices = List<int>.generate(selected.length, (i) => i);
    _spotlightBatchPlan = batchPlan;
    _spotlightTargetDrained = false;

    // Immediately dispatch the FIRST recognition batch (0 ms extra delay).
    final firstSize = _spotlightBatchPlan.first;
    final firstIndices = _spotlightPendingIndices.take(firstSize).toList(growable: false);
    final firstRes = await _runSpotlightRecognizeChunk(
      liveBridge: liveBridge,
      indices: firstIndices,
      settings: settings,
      startEpoch: startEpoch,
      roiPxX: detRoiPxX,
      roiPxY: detRoiPxY,
      streamW: detStreamW,
      streamH: detStreamH,
    );
    if (firstRes.stale) {
      return LiveSpotlightResult(
        items: const [],
        totalMs: totalSw.elapsedMicroseconds / 1000.0,
        detectMs: detectMs,
        recMs: firstRes.recMs,
        decodeLookupMs: firstRes.decodeLookupMs,
        streamWidth: detStreamW,
        streamHeight: detStreamH,
        stale: true,
        phase: 'stale',
      );
    }

    _spotlightPendingIndices =
        _spotlightPendingIndices.skip(firstIndices.length).toList();
    _spotlightBatchPlan = _spotlightBatchPlan.skip(1).toList();
    _spotlightLastBatchCompletedAt = _clock();
    _spotlightTargetDrained = _spotlightPendingIndices.isEmpty;

    final firstItems = _buildShiftedSpotlightItems(
      roiPxX: detRoiPxX,
      roiPxY: detRoiPxY,
      dxPx: 0.0,
      dyPx: 0.0,
      streamW: detStreamW,
      streamH: detStreamH,
    );
    return LiveSpotlightResult(
      items: firstItems,
      totalMs: totalSw.elapsedMicroseconds / 1000.0,
      detectMs: detectMs,
      recMs: firstRes.recMs,
      decodeLookupMs: firstRes.decodeLookupMs,
      streamWidth: detStreamW,
      streamHeight: detStreamH,
      trackedFullSkip: false,
      phase: _spotlightTargetDrained ? 'locked' : 'progressive_batch',
      reusedCount: 0,
      freshCount: firstRes.count,
      remainingCrops: _spotlightPendingIndices.length,
    );
  }

  @override
  Future<PageRun> fetchRun(String runId) async {
    final run = _runs[runId];
    if (run == null) throw StateError('Run $runId not found');
    return run;
  }

  @override
  Stream<PageRun>? watchRun(String runId) {
    final existing = _runs[runId];
    if (existing != null && existing.isTerminal) {
      return Stream<PageRun>.value(existing);
    }
    final ctrl = _runControllers.putIfAbsent(
      runId,
      () => StreamController<PageRun>.broadcast(),
    );
    return ctrl.stream;
  }

  @override
  Future<void> cancelRun(String runId) async {
    _cancelledRunIds.add(runId);
  }

  @override
  Future<Uint8List> fetchCaptureImage(String captureId) async {
    final cap = _captures[captureId];
    if (cap == null) throw StateError('Capture $captureId not found');
    return cap.imageBytes;
  }
}
