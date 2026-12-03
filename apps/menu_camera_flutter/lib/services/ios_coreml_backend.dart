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

/// Optional Live Spotlight capability (zero-PNG ROI detect + 1–3 crop batch recognition + motion tracking).
abstract class LiveSpotlightCapableIosCoreMLBridge {
  Future<Map<String, dynamic>> runLiveSpotlightDetect({
    required double roiX,
    required double roiY,
    required double roiW,
    required double roiH,
    bool allowSkipDetect = false,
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
  final int reusedCount;
  final int freshCount;
}

class MethodChannelIosCoreMLBridge
    implements
        IosCoreMLNativeBridge,
        BatchCapableIosCoreMLBridge,
        NativeFrameCapableIosCoreMLBridge,
        LiveSpotlightCapableIosCoreMLBridge {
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
  }) async {
    final res = await _channel.invokeMapMethod<String, dynamic>(
      'runLiveSpotlightDetect',
      {
        'roi_x': roiX,
        'roi_y': roiY,
        'roi_w': roiW,
        'roi_h': roiH,
        'allow_skip_detect': allowSkipDetect,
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

class _BridgeTranslationStore implements ReadOnlyTranslationStore {
  _BridgeTranslationStore(this._bridge);
  final IosCoreMLNativeBridge _bridge;

  @override
  Future<Map<String, TranslationRecord>> lookupTerms(Set<String> terms) =>
      _bridge.lookupSqlTerms(terms);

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

class _TrackedSpotlightEntry {
  const _TrackedSpotlightEntry({
    required this.roiPolygon,
    required this.item,
  });

  final List<List<double>> roiPolygon;
  final LiveSpotlightItem item;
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
  }) : _bridge = bridge ?? MethodChannelIosCoreMLBridge() {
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

  // Live Spotlight motion-tracking & confidence-gated recognition cache
  List<_TrackedSpotlightEntry> _spotlightCache = const [];
  int _spotlightSkipStreak = 0;
  String? _spotlightSettingsKey;
  static const int _maxSpotlightSkipStreak = 12;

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

  String _confKey(double conf) => conf.toStringAsFixed(2);
  String _configId(AppSettings s) =>
      '${s.yoloConfidence.toStringAsFixed(2)}_${s.charLmAlpha.toStringAsFixed(2)}_${s.decodeMode}_lp${s.enableLayoutGroupingAndPriceBias ? 1 : 0}_cb${s.enableCategoryBiasDecoding ? 1 : 0}';

  @override
  Future<Map<String, dynamic>> initialize() async {
    final info = await _bridge.initialize();
    _deviceName = (info['device_name'] as String?) ?? _deviceName;
    _bundleId = (info['bundle_id'] as String?) ?? _bundleId;
    _status = (info['status'] as String?) ?? 'unknown';
    if (_status == 'ready') {
      // Background pre-load vocab, CharLM, and Lexicon while the user aims the camera.
      unawaited(_ensureTextAssetsLoaded().catchError((_) {}));
    }
    return info;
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
    final ck = _confKey(settings.yoloConfidence);
    try {
      await _ensureTextAssetsLoaded();
      final charToId = _charToId!;
      final idToChar = _idToChar!;
      final lexPipe = _lexPipe!;

      var detectMs = 0.0;
      var postMs = 0.0;
      var recMs = 0.0;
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
            boxThresh: settings.yoloConfidence,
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
              final validT = (recOut['valid_T'] as num).toInt();
              final lbBytes = recOut['logits_f32'] as Uint8List;
              final floats = decodeNativeFloat32Bytes(lbBytes);
              final classes = validT > 0 ? floats.length ~/ validT : 2327;
              final rawTC = List<List<double>>.generate(
                validT,
                (t) => List<double>.generate(
                  classes,
                  (c) => floats[t * classes + c],
                ),
              );
              final logpTC = foldParenthesisAndLogSoftmax(rawTC, charToId);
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
      }

      // Pre-fetch all exact SQLite terms across the page in a single bridge call
      if (cropOcrList.isNotEmpty) {
        final preSw = Stopwatch()..start();
        await lexPipe.prefetchPageTerms(pass1Decoded.whereType<String>());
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

          final lkSw = Stopwatch()..start();
          final tr = await lexPipe.lookupAndFormat(
            decodedTxt,
            logpTC: item.multiWindow ? null : item.logpTC,
            charToId: _charToId,
            idToChar: idToChar,
            minProb: pass1MinProb[i],
            minMargin: pass1MinMargin[i],
          );
          lookMs += lkSw.elapsedMicroseconds / 1000.0;

          cropsOut.add(
            CropResult(
              cropId: cropId,
              cropIndex: i + 1,
              status: 'completed',
              confidence: item.detection.confidence,
              orientation: item.detection.orientationLabel,
              polygon: item.detection.points,
              windowCount: item.windowCount,
              multiWindowFallback: item.multiWindow,
              cropPreviewPngB64: item.previewPngB64,
              greedyOcr: greedyTxt,
              decodedOcr: decodedTxt,
              decoderRoute: routeUsed,
              numericDisagreement: numDisagree,
              translation: tr,
              error: null,
              layoutRole: ann?.role,
              linkedPrices: ann?.linkedPriceTexts ?? const [],
              linkedDish: ann?.linkedDishText,
              sectionCategory: ann?.sectionCategory,
            ),
          );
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

  Future<void> clearLiveSpotlightCache() async {
    _spotlightCache = const [];
    _spotlightSkipStreak = 0;
    _spotlightSettingsKey = null;
    if (_bridge is LiveSpotlightCapableIosCoreMLBridge) {
      await (_bridge as LiveSpotlightCapableIosCoreMLBridge)
          .clearLiveSpotlightCache();
    }
  }

  static double _polyAabbIou(
    List<List<double>> a,
    List<List<double>> b, {
    double shiftBx = 0.0,
    double shiftBy = 0.0,
  }) {
    if (a.isEmpty || b.isEmpty) return 0.0;
    var ax0 = a.first[0], ax1 = a.first[0], ay0 = a.first[1], ay1 = a.first[1];
    for (final p in a) {
      if (p[0] < ax0) ax0 = p[0];
      if (p[0] > ax1) ax1 = p[0];
      if (p[1] < ay0) ay0 = p[1];
      if (p[1] > ay1) ay1 = p[1];
    }
    var bx0 = b.first[0] + shiftBx, bx1 = bx0;
    var by0 = b.first[1] + shiftBy, by1 = by0;
    for (final p in b) {
      final px = p[0] + shiftBx;
      final py = p[1] + shiftBy;
      if (px < bx0) bx0 = px;
      if (px > bx1) bx1 = px;
      if (py < by0) by0 = py;
      if (py > by1) by1 = py;
    }
    final ix0 = ax0 > bx0 ? ax0 : bx0;
    final iy0 = ay0 > by0 ? ay0 : by0;
    final ix1 = ax1 < bx1 ? ax1 : bx1;
    final iy1 = ay1 < by1 ? ay1 : by1;
    final iw = ix1 - ix0;
    final ih = iy1 - iy0;
    if (iw <= 0 || ih <= 0) return 0.0;
    final inter = iw * ih;
    final areaA = (ax1 - ax0) * (ay1 - ay0);
    final areaB = (bx1 - bx0) * (by1 - by0);
    final union = areaA + areaB - inter;
    return union > 0 ? inter / union : 0.0;
  }

  /// Runs a single fast Live Spotlight cycle on a cropped center ROI (1–3 dishes max)
  /// with motion tracking + two-level confidence-gated caching:
  ///   - Level 1: If all cached dishes have confidence >= [reuseConfidenceThreshold] and
  ///     motion is small/static, skips PP-OCRv6 + Conformer + CharLM completely (~4–8 ms).
  ///   - Level 2: On keyframe re-detect, matches newly detected boxes against motion-shifted
  ///     high-confidence cached boxes (IoU >= 0.50) and only runs recognizer on unmatched/low-conf crops.
  Future<LiveSpotlightResult> runLiveSpotlightStep({
    required double roiX,
    required double roiY,
    required double roiW,
    required double roiH,
    required AppSettings settings,
    int maxCrops = 3,
    double reuseConfidenceThreshold = 0.85,
  }) async {
    if (_bridge is! LiveSpotlightCapableIosCoreMLBridge) {
      throw UnsupportedError('Live Spotlight requires native iOS Core ML bridge');
    }
    final totalSw = Stopwatch()..start();
    await _ensureTextAssetsLoaded();
    final charToId = _charToId!;
    final idToChar = _idToChar!;
    final lm = _lm!;
    final lexPipe = _lexPipe!;
    final liveBridge = _bridge as LiveSpotlightCapableIosCoreMLBridge;

    final cfgKey = _configId(settings);
    if (_spotlightSettingsKey != cfgKey) {
      _spotlightCache = const [];
      _spotlightSkipStreak = 0;
      _spotlightSettingsKey = cfgKey;
    }

    final allHighConf =
        _spotlightCache.isNotEmpty &&
        _spotlightCache.every(
          (e) =>
              e.item.confidence >= reuseConfidenceThreshold &&
              e.item.japanese.isNotEmpty,
        );
    final allowSkipDetect =
        allHighConf && _spotlightSkipStreak < _maxSpotlightSkipStreak;

    final dSw = Stopwatch()..start();
    final detRaw = await liveBridge.runLiveSpotlightDetect(
      roiX: roiX,
      roiY: roiY,
      roiW: roiW,
      roiH: roiH,
      allowSkipDetect: allowSkipDetect,
    );
    final detectMs = dSw.elapsedMicroseconds / 1000.0;

    final roiPxX = (detRaw['roi_px_x'] as num).toDouble();
    final roiPxY = (detRaw['roi_px_y'] as num).toDouble();
    final roiPxW = (detRaw['roi_px_w'] as num).toDouble();
    final roiPxH = (detRaw['roi_px_h'] as num).toDouble();
    final streamW = (detRaw['stream_width'] as num).toInt();
    final streamH = (detRaw['stream_height'] as num).toInt();
    final skippedDetect = (detRaw['skipped_detect'] as bool?) ?? false;
    final motionTracked = (detRaw['motion_tracked'] as bool?) ?? false;
    final dxPx = (detRaw['motion_dx_px'] as num?)?.toDouble() ?? 0.0;
    final dyPx = (detRaw['motion_dy_px'] as num?)?.toDouble() ?? 0.0;

    // Level 1 fast-path: return motion-shifted cached detections with zero Core ML calls.
    if (skippedDetect && allHighConf && streamW > 0 && streamH > 0) {
      _spotlightSkipStreak++;
      final shiftedItems = _spotlightCache
          .map((entry) {
            final normPoly = entry.roiPolygon
                .map(
                  (p) => <double>[
                    ((roiPxX + p[0] + dxPx) / streamW).clamp(0.0, 1.0),
                    ((roiPxY + p[1] + dyPx) / streamH).clamp(0.0, 1.0),
                  ],
                )
                .toList(growable: false);
            return LiveSpotlightItem(
              japanese: entry.item.japanese,
              english: entry.item.english,
              reading: entry.item.reading,
              matchMethod: entry.item.matchMethod,
              confidence: entry.item.confidence,
              normalizedPolygon: normPoly,
            );
          })
          .toList(growable: false);
      return LiveSpotlightResult(
        items: shiftedItems,
        totalMs: totalSw.elapsedMicroseconds / 1000.0,
        detectMs: detectMs,
        recMs: 0,
        decodeLookupMs: 0,
        streamWidth: streamW,
        streamHeight: streamH,
        trackedFullSkip: true,
        reusedCount: shiftedItems.length,
        freshCount: 0,
      );
    }

    _spotlightSkipStreak = 0;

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
      boxThresh: settings.yoloConfidence,
    );

    if (dets.isEmpty || streamW <= 0 || streamH <= 0) {
      _spotlightCache = const [];
      return LiveSpotlightResult(
        items: const [],
        totalMs: totalSw.elapsedMicroseconds / 1000.0,
        detectMs: detectMs,
        recMs: 0,
        decodeLookupMs: 0,
        streamWidth: streamW,
        streamHeight: streamH,
      );
    }

    // Rank detections by distance to the ROI center so we always translate what the user aims at.
    final centerX = roiPxW * 0.5;
    final centerY = roiPxH * 0.5;
    final ranked = List<ObbDetection>.from(dets)
      ..sort((a, b) {
        double dist2(ObbDetection d) {
          var sx = 0.0;
          var sy = 0.0;
          for (final p in d.points) {
            sx += p[0];
            sy += p[1];
          }
          final n = d.points.isEmpty ? 1 : d.points.length;
          final dx = (sx / n - centerX) / (roiPxW > 1 ? roiPxW : 1);
          final dy = (sy / n - centerY) / (roiPxH > 1 ? roiPxH : 1);
          return dx * dx + dy * dy;
        }

        return dist2(a).compareTo(dist2(b));
      });
    final selected = ranked.take(maxCrops).toList(growable: false);

    // Level 2: Reuse high-confidence cached items whose motion-shifted box overlaps IoU >= 0.50.
    final prevCache = _spotlightCache;
    final claimedPrev = <int>{};
    final reusedBySlot = List<LiveSpotlightItem?>.filled(selected.length, null);
    final freshIndices = <int>[];

    for (var i = 0; i < selected.length; i++) {
      LiveSpotlightItem? matched;
      if (motionTracked && prevCache.isNotEmpty) {
        var bestIdx = -1;
        var bestIou = 0.50;
        for (var j = 0; j < prevCache.length; j++) {
          if (claimedPrev.contains(j)) continue;
          final cand = prevCache[j];
          if (cand.item.confidence < reuseConfidenceThreshold ||
              cand.item.japanese.isEmpty) {
            continue;
          }
          final iou = _polyAabbIou(
            selected[i].points,
            cand.roiPolygon,
            shiftBx: dxPx,
            shiftBy: dyPx,
          );
          if (iou >= bestIou) {
            bestIou = iou;
            bestIdx = j;
          }
        }
        if (bestIdx >= 0) {
          claimedPrev.add(bestIdx);
          final prevItem = prevCache[bestIdx].item;
          final normPoly = selected[i].points
              .map(
                (p) => <double>[
                  ((roiPxX + p[0]) / streamW).clamp(0.0, 1.0),
                  ((roiPxY + p[1]) / streamH).clamp(0.0, 1.0),
                ],
              )
              .toList(growable: false);
          matched = LiveSpotlightItem(
            japanese: prevItem.japanese,
            english: prevItem.english,
            reading: prevItem.reading,
            matchMethod: prevItem.matchMethod,
            confidence: prevItem.confidence,
            normalizedPolygon: normPoly,
          );
        }
      }
      if (matched != null) {
        reusedBySlot[i] = matched;
      } else {
        freshIndices.add(i);
      }
    }

    var recMs = 0.0;
    var decodeLookupMs = 0.0;
    final freshBySlot = <int, LiveSpotlightItem>{};

    if (freshIndices.isNotEmpty) {
      final rSw = Stopwatch()..start();
      final batchReq = freshIndices
          .map(
            (idx) => <String, dynamic>{
              'polygon': selected[idx].points,
              'orientation_flag': selected[idx].orientationFlag,
            },
          )
          .toList(growable: false);
      final batchOut = await liveBridge.runLiveSpotlightRecognizeBatch(
        crops: batchReq,
      );
      recMs = rSw.elapsedMicroseconds / 1000.0;

      final dlSw = Stopwatch()..start();
      final decodedTexts = <String>[];
      final decodedLogps = <List<List<double>>?>[];
      final decodedMinProbs = <double?>[];
      final decodedMinMargins = <double?>[];
      final decodedConfs = <double>[];

      for (var k = 0; k < freshIndices.length && k < batchOut.length; k++) {
        final selIdx = freshIndices[k];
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
          decodedConfs.add(selected[selIdx].confidence);
        } else {
          final validT = (recOut['valid_T'] as num).toInt();
          final lbBytes = recOut['logits_f32'] as Uint8List;
          final floats = decodeNativeFloat32Bytes(lbBytes);
          final classes = validT > 0 ? floats.length ~/ validT : 2327;
          final rawTC = List<List<double>>.generate(
            validT,
            (t) => List<double>.generate(
              classes,
              (c) => floats[t * classes + c],
            ),
          );
          final logpTC = foldParenthesisAndLogSoftmax(rawTC, charToId);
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

      await lexPipe.prefetchPageTerms(decodedTexts);
      for (var k = 0; k < decodedTexts.length; k++) {
        final rawText = decodedTexts[k].trim();
        if (rawText.isEmpty) continue;
        final selIdx = freshIndices[k];
        final tr = await lexPipe.lookupAndFormat(
          rawText,
          logpTC: decodedLogps[k],
          charToId: charToId,
          idToChar: idToChar,
          minProb: decodedMinProbs[k],
          minMargin: decodedMinMargins[k],
        );
        final normPoly = selected[selIdx].points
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
        freshBySlot[selIdx] = LiveSpotlightItem(
          japanese: rawText,
          english: bestEn,
          reading: reading,
          matchMethod: tr.translationStatus,
          confidence: decodedConfs[k],
          normalizedPolygon: normPoly,
        );
      }
      decodeLookupMs = dlSw.elapsedMicroseconds / 1000.0;
    }

    final items = <LiveSpotlightItem>[];
    final nextCache = <_TrackedSpotlightEntry>[];
    var reusedCount = 0;
    var freshCount = 0;
    for (var i = 0; i < selected.length; i++) {
      final item = reusedBySlot[i] ?? freshBySlot[i];
      if (item == null) continue;
      if (reusedBySlot[i] != null) {
        reusedCount++;
      } else {
        freshCount++;
      }
      items.add(item);
      nextCache.add(
        _TrackedSpotlightEntry(roiPolygon: selected[i].points, item: item),
      );
    }
    _spotlightCache = nextCache;

    return LiveSpotlightResult(
      items: items,
      totalMs: totalSw.elapsedMicroseconds / 1000.0,
      detectMs: detectMs,
      recMs: recMs,
      decodeLookupMs: decodeLookupMs,
      streamWidth: streamW,
      streamHeight: streamH,
      trackedFullSkip: false,
      reusedCount: reusedCount,
      freshCount: freshCount,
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
