/// Shared Stage 4 data contracts used by both DesktopReferenceBackend and future IosCoreMLBackend.
library;

const List<String> kSupportedTargetLanguages = [
  'en',
  'zh-Hans',
  'zh-Hant',
  'ko',
  'de',
];

String targetLanguageDisplayName(String code) {
  switch (code) {
    case 'zh-Hans':
      return '简体中文';
    case 'zh-Hant':
      return '繁體中文';
    case 'ko':
      return '한국어';
    case 'de':
      return 'Deutsch';
    case 'en':
    default:
      return 'English';
  }
}

bool defaultOverlayForLanguage(String code) =>
    code == 'zh-Hans' || code == 'zh-Hant' || code == 'ko';

class AppSettings {
  const AppSettings({
    this.yoloConfidence = 0.35,
    this.detPixelThresh = 0.20,
    this.charLmAlpha = 0.33,
    this.decodeMode = 'charlm_r1',
    this.enableLayoutGroupingAndPriceBias = false,
    this.enableCategoryBiasDecoding = false,
    this.spotlightBatchMode = 'progressive',
    this.spotlightStillThreshold = 0.06,
    this.targetLanguage = 'en',
    this.appleTranslationMode = 'off',
    this.enableDiagonalBridgeSplit = true,
    this.liveShutterEnabled = true,
    this.preferredCurrency = 'JPY',
    this.colorblindMode = false,
    this.alwaysShowMaskButton = false,
    this.autoPriceDishPair = false,
    this.coffeePurchased = false,
    this.developerMode = false,
    this.recognizerVariant = 'l5',
  });

  static const AppSettings defaults = AppSettings();

  final double yoloConfidence; // PP-OCRv6 box_thresh (0.10..0.95)
  final double detPixelThresh; // PP-OCRv6 DBNet pixel thresh (0.10..0.75)
  final double charLmAlpha;
  final String decodeMode; // 'charlm_r1' | 'greedy'
  final bool enableLayoutGroupingAndPriceBias;
  final bool enableCategoryBiasDecoding;
  final String spotlightBatchMode; // 'progressive' (3->4->...) | 'all_at_once'
  final double spotlightStillThreshold; // max ROI drift fraction (0.02..0.15) considered "still"
  final String targetLanguage; // 'en' | 'zh-Hans' | 'zh-Hant' | 'ko' | 'de'
  final String appleTranslationMode; // 'off' | 'fallback' | 'always'
  final bool enableDiagonalBridgeSplit; // Always-on diagonal gap-line splitter
  final bool liveShutterEnabled; // Default ON live shutter auto-detection
  final String preferredCurrency; // 'JPY' | 'USD' | 'HKD' | 'TWD' | 'CNY' | 'KRW' | 'EUR' | 'GBP'
  final bool colorblindMode; // Okabe-Ito palette + 1..5 corner/card badges + dash patterns
  final bool alwaysShowMaskButton; // Show Mask/Fix even on high-conf dict matches
  final bool autoPriceDishPair; // Pre-fill aligned >90% price into +Order sheet
  final bool coffeePurchased; // One-time Buy Me a Coffee IAP entitlement
  final bool developerMode; // Default OFF: hides timings, diagnostics & advanced OCR thresholds
  final String recognizerVariant; // 'l5' | 'l6' (dual warm-loaded Core ML model switch in HUD)

  AppSettings copyWith({
    double? yoloConfidence,
    double? detPixelThresh,
    double? charLmAlpha,
    String? decodeMode,
    bool? enableLayoutGroupingAndPriceBias,
    bool? enableCategoryBiasDecoding,
    String? spotlightBatchMode,
    double? spotlightStillThreshold,
    String? targetLanguage,
    String? appleTranslationMode,
    bool? enableDiagonalBridgeSplit,
    bool? liveShutterEnabled,
    String? preferredCurrency,
    bool? colorblindMode,
    bool? alwaysShowMaskButton,
    bool? autoPriceDishPair,
    bool? coffeePurchased,
    bool? developerMode,
    String? recognizerVariant,
  }) {
    return AppSettings(
      yoloConfidence: yoloConfidence ?? this.yoloConfidence,
      detPixelThresh: detPixelThresh ?? this.detPixelThresh,
      charLmAlpha: charLmAlpha ?? this.charLmAlpha,
      decodeMode: decodeMode ?? this.decodeMode,
      enableLayoutGroupingAndPriceBias:
          enableLayoutGroupingAndPriceBias ?? this.enableLayoutGroupingAndPriceBias,
      enableCategoryBiasDecoding:
          enableCategoryBiasDecoding ?? this.enableCategoryBiasDecoding,
      spotlightBatchMode: spotlightBatchMode ?? this.spotlightBatchMode,
      spotlightStillThreshold:
          spotlightStillThreshold ?? this.spotlightStillThreshold,
      targetLanguage: targetLanguage ?? this.targetLanguage,
      appleTranslationMode: appleTranslationMode ?? this.appleTranslationMode,
      enableDiagonalBridgeSplit:
          enableDiagonalBridgeSplit ?? this.enableDiagonalBridgeSplit,
      liveShutterEnabled: liveShutterEnabled ?? this.liveShutterEnabled,
      preferredCurrency: preferredCurrency ?? this.preferredCurrency,
      colorblindMode: colorblindMode ?? this.colorblindMode,
      alwaysShowMaskButton: alwaysShowMaskButton ?? this.alwaysShowMaskButton,
      autoPriceDishPair: autoPriceDishPair ?? this.autoPriceDishPair,
      coffeePurchased: coffeePurchased ?? this.coffeePurchased,
      developerMode: developerMode ?? this.developerMode,
      recognizerVariant: recognizerVariant ?? this.recognizerVariant,
    );
  }

  @override
  bool operator ==(Object other) =>
      other is AppSettings &&
      (other.yoloConfidence - yoloConfidence).abs() < 1e-6 &&
      (other.detPixelThresh - detPixelThresh).abs() < 1e-6 &&
      (other.charLmAlpha - charLmAlpha).abs() < 1e-6 &&
      other.decodeMode == decodeMode &&
      other.enableLayoutGroupingAndPriceBias == enableLayoutGroupingAndPriceBias &&
      other.enableCategoryBiasDecoding == enableCategoryBiasDecoding &&
      other.spotlightBatchMode == spotlightBatchMode &&
      (other.spotlightStillThreshold - spotlightStillThreshold).abs() < 1e-6 &&
      other.targetLanguage == targetLanguage &&
      other.appleTranslationMode == appleTranslationMode &&
      other.enableDiagonalBridgeSplit == enableDiagonalBridgeSplit &&
      other.liveShutterEnabled == liveShutterEnabled &&
      other.preferredCurrency == preferredCurrency &&
      other.colorblindMode == colorblindMode &&
      other.alwaysShowMaskButton == alwaysShowMaskButton &&
      other.autoPriceDishPair == autoPriceDishPair &&
      other.coffeePurchased == coffeePurchased &&
      other.developerMode == developerMode &&
      other.recognizerVariant == recognizerVariant;

  @override
  int get hashCode => Object.hash(
        (yoloConfidence * 100).round(),
        (detPixelThresh * 100).round(),
        (charLmAlpha * 100).round(),
        decodeMode,
        enableLayoutGroupingAndPriceBias,
        enableCategoryBiasDecoding,
        spotlightBatchMode,
        (spotlightStillThreshold * 1000).round(),
        targetLanguage,
        appleTranslationMode,
        enableDiagonalBridgeSplit,
        liveShutterEnabled,
        preferredCurrency,
        colorblindMode,
        alwaysShowMaskButton,
        autoPriceDishPair,
        coffeePurchased,
        developerMode,
        recognizerVariant,
      );
}

class CapturedPageMeta {
  const CapturedPageMeta({
    required this.captureId,
    required this.filename,
    required this.captureSource,
    required this.streamWidth,
    required this.streamHeight,
    required this.savedWidth,
    required this.savedHeight,
    required this.streamSavedParity,
    required this.imageSha256,
    this.streamRotation = 0,
    this.exifOrientation,
    this.streamSavedParityMode = 'exact',
  });

  final String captureId;
  final String filename;
  final String captureSource;
  final int streamWidth;
  final int streamHeight;
  final int savedWidth;
  final int savedHeight;
  final bool streamSavedParity;
  final String imageSha256;
  final int streamRotation;
  final int? exifOrientation;
  final String streamSavedParityMode;

  factory CapturedPageMeta.fromJson(Map<String, dynamic> j) => CapturedPageMeta(
        captureId: j['capture_id'] as String? ?? '',
        filename: j['filename'] as String? ?? '',
        captureSource: j['capture_source'] as String? ?? 'import',
        streamWidth: (j['stream_width'] as num?)?.toInt() ?? 0,
        streamHeight: (j['stream_height'] as num?)?.toInt() ?? 0,
        savedWidth: (j['saved_width'] as num?)?.toInt() ?? 0,
        savedHeight: (j['saved_height'] as num?)?.toInt() ?? 0,
        streamSavedParity: j['stream_saved_parity'] as bool? ?? false,
        imageSha256: j['image_sha256'] as String? ?? '',
        streamRotation: (j['stream_rotation'] as num?)?.toInt() ?? 0,
        exifOrientation: (j['exif_orientation'] as num?)?.toInt(),
        streamSavedParityMode:
            j['stream_saved_parity_mode'] as String? ?? 'exact',
      );
}

class StageTimings {
  const StageTimings({
    required this.coldLoadMs,
    required this.decodeNormalizeMs,
    required this.persistMs,
    required this.detectMs,
    required this.postprocessMs,
    required this.recognizeMs,
    required this.decodeMs,
    required this.lookupMs,
    required this.firstResultMs,
    required this.totalWallMs,
    required this.summedCropWorkMs,
    this.requestReadMs = 0,
    this.requestIngestMs = 0,
    this.queueWaitMs = 0,
    this.serverPipelineWallMs,
    this.serverRequestTotalMs,
    this.recognizeBreakdown,
  });

  final double coldLoadMs;
  final double decodeNormalizeMs;
  final double persistMs;
  final double detectMs;
  final double postprocessMs;
  final double recognizeMs;
  final double decodeMs;
  final double lookupMs;
  final double? firstResultMs;
  final double? totalWallMs;
  final double summedCropWorkMs;
  final double requestReadMs;
  final double requestIngestMs;
  final double queueWaitMs;
  final double? serverPipelineWallMs;
  final double? serverRequestTotalMs;
  final String? recognizeBreakdown;

  factory StageTimings.fromJson(Map<String, dynamic> j) => StageTimings(
        coldLoadMs: (j['cold_load_ms'] as num?)?.toDouble() ?? 0,
        decodeNormalizeMs: (j['decode_normalize_ms'] as num?)?.toDouble() ?? 0,
        persistMs: (j['persist_ms'] as num?)?.toDouble() ?? 0,
        detectMs: (j['detect_ms'] as num?)?.toDouble() ?? 0,
        postprocessMs: (j['postprocess_ms'] as num?)?.toDouble() ?? 0,
        recognizeMs: (j['recognize_ms'] as num?)?.toDouble() ?? 0,
        decodeMs: (j['decode_ms'] as num?)?.toDouble() ?? 0,
        lookupMs: (j['lookup_ms'] as num?)?.toDouble() ?? 0,
        firstResultMs: (j['first_result_ms'] as num?)?.toDouble(),
        totalWallMs: (j['total_wall_ms'] as num?)?.toDouble(),
        summedCropWorkMs: (j['summed_crop_work_ms'] as num?)?.toDouble() ?? 0,
        requestReadMs: (j['request_read_ms'] as num?)?.toDouble() ?? 0,
        requestIngestMs: (j['request_ingest_ms'] as num?)?.toDouble() ?? 0,
        queueWaitMs: (j['queue_wait_ms'] as num?)?.toDouble() ?? 0,
        serverPipelineWallMs:
            (j['server_pipeline_wall_ms'] as num?)?.toDouble(),
        serverRequestTotalMs:
            (j['server_request_total_ms'] as num?)?.toDouble() ??
                (j['total_wall_ms'] as num?)?.toDouble(),
        recognizeBreakdown: j['recognize_breakdown'] as String?,
      );
}

class CropCounts {
  const CropCounts({
    required this.rawDetections,
    required this.postprocessedLines,
    required this.completedCrops,
    required this.failedCrops,
    required this.totalWindows,
    required this.cropsTruncated,
  });

  final int rawDetections;
  final int postprocessedLines;
  final int completedCrops;
  final int failedCrops;
  final int totalWindows;
  final bool cropsTruncated;

  factory CropCounts.fromJson(Map<String, dynamic> j) => CropCounts(
        rawDetections: (j['raw_detections'] as num?)?.toInt() ?? 0,
        postprocessedLines: (j['postprocessed_lines'] as num?)?.toInt() ?? 0,
        completedCrops: (j['completed_crops'] as num?)?.toInt() ?? 0,
        failedCrops: (j['failed_crops'] as num?)?.toInt() ?? 0,
        totalWindows: (j['total_windows'] as num?)?.toInt() ?? 0,
        cropsTruncated: j['crops_truncated'] as bool? ?? false,
      );
}

class SakeCardInfo {
  const SakeCardInfo({
    required this.brandJp,
    this.breweryJp = '',
    this.areaJp = '',
    this.areaLabel = '',
    this.overallRank,
    this.f1Floral,
    this.f2Mellow,
    this.f3Heavy,
    this.f4Mild,
    this.f5Dry,
    this.f6Light,
    this.flavorTags = const [],
  });

  final String brandJp;
  final String breweryJp;
  final String areaJp;
  final String areaLabel;
  final int? overallRank;
  final double? f1Floral;
  final double? f2Mellow;
  final double? f3Heavy;
  final double? f4Mild;
  final double? f5Dry;
  final double? f6Light;
  final List<String> flavorTags;

  bool get hasFlavorChart =>
      f1Floral != null &&
      f2Mellow != null &&
      f3Heavy != null &&
      f4Mild != null &&
      f5Dry != null &&
      f6Light != null;

  factory SakeCardInfo.fromJson(Map<String, dynamic> j) => SakeCardInfo(
        brandJp: j['brand_jp'] as String? ?? '',
        breweryJp: j['brewery_jp'] as String? ?? '',
        areaJp: j['area_jp'] as String? ?? '',
        areaLabel: j['area_label'] as String? ?? (j['area_jp'] as String? ?? ''),
        overallRank: (j['overall_rank'] as num?)?.toInt(),
        f1Floral: (j['f1_floral'] as num?)?.toDouble(),
        f2Mellow: (j['f2_mellow'] as num?)?.toDouble(),
        f3Heavy: (j['f3_heavy'] as num?)?.toDouble(),
        f4Mild: (j['f4_mild'] as num?)?.toDouble(),
        f5Dry: (j['f5_dry'] as num?)?.toDouble(),
        f6Light: (j['f6_light'] as num?)?.toDouble(),
        flavorTags: ((j['flavor_tags'] as List?) ?? const [])
            .map((e) => e.toString())
            .where((e) => e.isNotEmpty)
            .toList(growable: false),
      );
}

class FishCardInfo {
  const FishCardInfo({
    required this.canonicalJp,
    this.nameEn = '',
    this.season = '',
    this.tasteTexture = '',
    this.originRegions = '',
    this.bestServed = '',
    this.enrichmentStatus = 'placeholder',
  });

  final String canonicalJp;
  final String nameEn;
  final String season;
  final String tasteTexture;
  final String originRegions;
  final String bestServed;
  final String enrichmentStatus;

  bool get hasDetails =>
      season.isNotEmpty ||
      tasteTexture.isNotEmpty ||
      originRegions.isNotEmpty ||
      bestServed.isNotEmpty;

  factory FishCardInfo.fromJson(Map<String, dynamic> j) => FishCardInfo(
        canonicalJp: j['canonical_jp'] as String? ?? '',
        nameEn: j['name_en'] as String? ?? '',
        season: j['season'] as String? ?? '',
        tasteTexture: j['taste_texture'] as String? ?? '',
        originRegions: j['origin_regions'] as String? ?? '',
        bestServed: j['best_served'] as String? ?? '',
        enrichmentStatus: j['enrichment_status'] as String? ?? 'placeholder',
      );
}

class TranslationComponent {
  const TranslationComponent({
    required this.text,
    required this.kind,
    required this.english,
    this.reading = '',
    this.semanticRole = '',
    this.isProperNoun = false,
    this.isNotableSpecialty = false,
    this.region = '',
    this.season = '',
    this.description = '',
    this.ingredientCues = const [],
  });

  final String text;
  final String kind;
  final String english;
  final String reading;
  final String semanticRole;
  final bool isProperNoun;
  final bool isNotableSpecialty;
  final String region;
  final String season;
  final String description;
  final List<String> ingredientCues;

  factory TranslationComponent.fromJson(Map<String, dynamic> j) =>
      TranslationComponent(
        text: j['text'] as String? ?? '',
        kind: j['kind'] as String? ?? 'unknown',
        english: j['english'] as String? ?? '',
        reading: j['reading'] as String? ?? '',
        semanticRole: j['semantic_role'] as String? ?? '',
        isProperNoun: j['is_proper_noun'] as bool? ?? false,
        isNotableSpecialty: j['is_notable_specialty'] as bool? ?? false,
        region: j['region'] as String? ?? '',
        season: j['season'] as String? ?? '',
        description: j['description'] as String? ?? '',
        ingredientCues: ((j['ingredient_cues'] as List?) ?? const [])
            .map((e) => e.toString())
            .toList(growable: false),
      );
}

class FuzzySuggestion {
  const FuzzySuggestion({
    required this.sourceSpan,
    required this.suggestedTerm,
    required this.suggestedEnglish,
    required this.matchType,
  });

  final String sourceSpan;
  final String suggestedTerm;
  final String suggestedEnglish;
  final String matchType;

  factory FuzzySuggestion.fromJson(Map<String, dynamic> j) => FuzzySuggestion(
        sourceSpan: j['source_span'] as String? ?? '',
        suggestedTerm: j['suggested_term'] as String? ?? '',
        suggestedEnglish: j['suggested_english'] as String? ?? '',
        matchType: j['match_type'] as String? ?? '',
      );
}

class CropTranslation {
  const CropTranslation({
    required this.primaryEnglish,
    required this.reviewedWholePhraseEn,
    required this.translationStatus,
    required this.components,
    required this.suggestions,
    this.targetLanguage = 'en',
    this.unknownJpSpans = const [],
    this.ingredientCues = const [],
    this.badges = const [],
    this.description,
    this.sakeCard,
    this.fishCard,
  });

  final String primaryEnglish;
  final String? reviewedWholePhraseEn;
  final String translationStatus;
  final List<TranslationComponent> components;
  final List<FuzzySuggestion> suggestions;
  final String targetLanguage;
  final List<String> unknownJpSpans;
  final List<String> ingredientCues;
  final List<String> badges;
  final String? description;
  final SakeCardInfo? sakeCard;
  final FishCardInfo? fishCard;

  factory CropTranslation.fromJson(Map<String, dynamic> j) => CropTranslation(
        primaryEnglish: j['primary_english'] as String? ?? '',
        reviewedWholePhraseEn: j['reviewed_whole_phrase_en'] as String?,
        translationStatus: j['translation_status'] as String? ?? 'no_lexicon_match',
        components: ((j['components'] as List?) ?? const [])
            .map((e) => TranslationComponent.fromJson(e as Map<String, dynamic>))
            .toList(),
        suggestions: ((j['suggestions'] as List?) ?? const [])
            .map((e) => FuzzySuggestion.fromJson(e as Map<String, dynamic>))
            .toList(),
        targetLanguage: j['target_language'] as String? ?? 'en',
        unknownJpSpans: ((j['unknown_jp_spans'] as List?) ?? const [])
            .map((e) => e.toString())
            .toList(growable: false),
        ingredientCues: ((j['ingredient_cues'] as List?) ?? const [])
            .map((e) => e.toString())
            .toList(growable: false),
        badges: ((j['badges'] as List?) ?? const [])
            .map((e) => e.toString())
            .toList(growable: false),
        description: j['description'] as String?,
        sakeCard: j['sake_card'] is Map<String, dynamic>
            ? SakeCardInfo.fromJson(j['sake_card'] as Map<String, dynamic>)
            : null,
        fishCard: j['fish_card'] is Map<String, dynamic>
            ? FishCardInfo.fromJson(j['fish_card'] as Map<String, dynamic>)
            : null,
      );
}

class CropResult {
  const CropResult({
    required this.cropId,
    required this.cropIndex,
    required this.status,
    required this.confidence,
    required this.orientation,
    required this.polygon,
    required this.windowCount,
    required this.multiWindowFallback,
    required this.cropPreviewPngB64,
    required this.greedyOcr,
    required this.decodedOcr,
    required this.decoderRoute,
    required this.numericDisagreement,
    required this.translation,
    required this.error,
    this.layoutRole,
    this.linkedPrices = const [],
    this.linkedDish,
    this.sectionCategory,
    this.ocrConfidence,
  });

  final String cropId;
  final int cropIndex;
  final String status;
  final double confidence;
  final String orientation;
  final List<List<double>> polygon;
  final int windowCount;
  final bool multiWindowFallback;
  final String? cropPreviewPngB64;
  final String greedyOcr;
  final String decodedOcr;
  final String decoderRoute;
  final bool numericDisagreement;
  final CropTranslation? translation;
  final String? error;
  final String? layoutRole;
  final List<String> linkedPrices;
  final String? linkedDish;
  final String? sectionCategory;
  final double? ocrConfidence;

  factory CropResult.fromJson(Map<String, dynamic> j) => CropResult(
        cropId: j['crop_id'] as String? ?? '',
        cropIndex: (j['crop_index'] as num?)?.toInt() ?? 0,
        status: j['status'] as String? ?? 'failed',
        confidence: (j['confidence'] as num?)?.toDouble() ?? 0,
        orientation: j['orientation'] as String? ?? 'horizontal',
        polygon: ((j['polygon'] as List?) ?? const [])
            .map((pt) => (pt as List).map((v) => (v as num).toDouble()).toList())
            .toList(),
        windowCount: (j['window_count'] as num?)?.toInt() ?? 1,
        multiWindowFallback: j['multi_window_fallback'] as bool? ?? false,
        cropPreviewPngB64: j['crop_preview_png_b64'] as String?,
        greedyOcr: j['greedy_ocr'] as String? ?? '',
        decodedOcr: j['decoded_ocr'] as String? ?? '',
        decoderRoute: j['decoder_route'] as String? ?? '',
        numericDisagreement: j['numeric_disagreement'] as bool? ?? false,
        translation: j['translation'] != null
            ? CropTranslation.fromJson(j['translation'] as Map<String, dynamic>)
            : null,
        error: j['error'] as String?,
      );
}

class PageRun {
  const PageRun({
    required this.runId,
    required this.captureId,
    required this.configId,
    required this.backendId,
    required this.deviceName,
    required this.precision,
    required this.bundleId,
    required this.status,
    required this.stage,
    required this.cacheStatus,
    required this.coldOrWarm,
    required this.isReprocess,
    required this.capture,
    required this.counts,
    required this.timingsMs,
    required this.crops,
    required this.error,
    this.reusedCachedLogits = false,
    this.reusedCachedDetections = false,
  });

  final String runId;
  final String captureId;
  final String configId;
  final String backendId;
  final String deviceName;
  final String precision;
  final String bundleId;
  final String status; // 'running' | 'completed' | 'failed' | 'cancelled'
  final String stage;
  final String cacheStatus;
  final String coldOrWarm;
  final bool isReprocess;
  final CapturedPageMeta capture;
  final CropCounts counts;
  final StageTimings timingsMs;
  final List<CropResult> crops;
  final String? error;
  final bool reusedCachedLogits;
  final bool reusedCachedDetections;

  bool get isTerminal =>
      status == 'completed' || status == 'failed' || status == 'cancelled';

  factory PageRun.fromJson(Map<String, dynamic> j) => PageRun(
        runId: j['run_id'] as String? ?? '',
        captureId: j['capture_id'] as String? ?? '',
        configId: j['config_id'] as String? ?? '',
        backendId: j['backend_id'] as String? ?? '',
        deviceName: j['device_name'] as String? ?? '',
        precision: j['precision'] as String? ?? 'fp32',
        bundleId: j['bundle_id'] as String? ?? '',
        status: j['status'] as String? ?? 'running',
        stage: j['stage'] as String? ?? '',
        cacheStatus: j['cache_status'] as String? ?? '',
        coldOrWarm: j['cold_or_warm'] as String? ?? '',
        isReprocess: j['is_reprocess'] as bool? ?? false,
        reusedCachedLogits: j['reused_cached_logits'] as bool? ??
            (j['cache_status'] == 'reused_cached_logits'),
        reusedCachedDetections: j['reused_cached_detections'] as bool? ??
            (j['cache_status'] == 'reused_cached_logits' ||
                j['cache_status'] == 'reused_raw_detections_fresh_ocr'),
        capture: CapturedPageMeta.fromJson(
            (j['capture'] as Map<String, dynamic>?) ?? const {}),
        counts: CropCounts.fromJson(
            (j['counts'] as Map<String, dynamic>?) ?? const {}),
        timingsMs: StageTimings.fromJson(
            (j['timings_ms'] as Map<String, dynamic>?) ?? const {}),
        crops: ((j['crops'] as List?) ?? const [])
            .map((e) => CropResult.fromJson(e as Map<String, dynamic>))
            .toList(),
        error: j['error'] as String?,
      );
}
