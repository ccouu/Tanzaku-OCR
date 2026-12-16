/// Local persistence for Stage 4 settings (SharedPreferences) with explicit defaults & reset.
library;

import 'package:shared_preferences/shared_preferences.dart';
import '../models/contracts.dart';

class SettingsStore {
  static const _kConf = 'stage4_yolo_confidence';
  static const _kDetPixelThresh = 'stage4_det_pixel_thresh';
  static const _kAlpha = 'stage4_charlm_alpha';
  static const _kMode = 'stage4_decode_mode';
  static const _kLayoutPrice = 'stage4_enable_layout_grouping_price_bias';
  static const _kCatBias = 'stage4_enable_category_bias_decoding';
  static const _kSpotlightBatchMode = 'stage4_spotlight_batch_mode';
  static const _kSpotlightStillThreshold = 'stage4_spotlight_still_threshold';
  static const _kTargetLanguage = 'stage4_target_language';
  static const _kAppleTranslationMode = 'stage4_apple_translation_mode';
  static const _kDiagBridgeSplit = 'stage4_enable_diagonal_bridge_split';
  static const _kLiveShutter = 'stage4_live_shutter_enabled';
  static const _kCurrency = 'stage4_preferred_currency';
  static const _kColorblind = 'stage4_colorblind_mode';
  static const _kAlwaysMask = 'stage4_always_show_mask_button';
  static const _kAutoPair = 'stage4_auto_price_dish_pair';
  static const _kCoffeePurchased = 'stage4_coffee_iap_purchased';
  static const _kDeveloperMode = 'stage4_developer_mode';
  static const _kRecognizerVariant = 'stage4_recognizer_variant';

  Future<AppSettings> load() async {
    final prefs = await SharedPreferences.getInstance();
    final conf = prefs.getDouble(_kConf) ?? AppSettings.defaults.yoloConfidence;
    final pixThresh = prefs.getDouble(_kDetPixelThresh) ??
        AppSettings.defaults.detPixelThresh;
    final alpha = prefs.getDouble(_kAlpha) ?? AppSettings.defaults.charLmAlpha;
    final mode = prefs.getString(_kMode) ?? AppSettings.defaults.decodeMode;
    final layoutPrice = prefs.getBool(_kLayoutPrice) ??
        AppSettings.defaults.enableLayoutGroupingAndPriceBias;
    final catBias = prefs.getBool(_kCatBias) ??
        AppSettings.defaults.enableCategoryBiasDecoding;
    final spotBatch = prefs.getString(_kSpotlightBatchMode) ??
        AppSettings.defaults.spotlightBatchMode;
    final spotStill = prefs.getDouble(_kSpotlightStillThreshold) ??
        AppSettings.defaults.spotlightStillThreshold;
    final targetLang = prefs.getString(_kTargetLanguage) ??
        AppSettings.defaults.targetLanguage;
    final appleMode = prefs.getString(_kAppleTranslationMode) ??
        AppSettings.defaults.appleTranslationMode;
    final diagBridgeSplit = prefs.getBool(_kDiagBridgeSplit) ??
        AppSettings.defaults.enableDiagonalBridgeSplit;
    final liveShutter = prefs.getBool(_kLiveShutter) ??
        AppSettings.defaults.liveShutterEnabled;
    final currency = prefs.getString(_kCurrency) ??
        AppSettings.defaults.preferredCurrency;
    final colorblind = prefs.getBool(_kColorblind) ??
        AppSettings.defaults.colorblindMode;
    final alwaysMask = prefs.getBool(_kAlwaysMask) ??
        AppSettings.defaults.alwaysShowMaskButton;
    final autoPair = prefs.getBool(_kAutoPair) ??
        AppSettings.defaults.autoPriceDishPair;
    final coffeePurchased = prefs.getBool(_kCoffeePurchased) ??
        AppSettings.defaults.coffeePurchased;
    final developerMode = prefs.getBool(_kDeveloperMode) ??
        AppSettings.defaults.developerMode;
    final recVar = prefs.getString(_kRecognizerVariant) ??
        AppSettings.defaults.recognizerVariant;
    return AppSettings(
      yoloConfidence: conf.clamp(0.10, 0.95),
      detPixelThresh: pixThresh.clamp(0.10, 0.75),
      charLmAlpha: alpha.clamp(0.00, 0.60),
      decodeMode: (mode == 'greedy' || mode == 'charlm_r1') ? mode : 'charlm_r1',
      enableLayoutGroupingAndPriceBias: layoutPrice,
      enableCategoryBiasDecoding: catBias,
      spotlightBatchMode:
          (spotBatch == 'all_at_once' || spotBatch == 'progressive')
              ? spotBatch
              : 'progressive',
      spotlightStillThreshold: spotStill.clamp(0.02, 0.15),
      targetLanguage: kSupportedTargetLanguages.contains(targetLang)
          ? targetLang
          : 'en',
      appleTranslationMode:
          (appleMode == 'off' || appleMode == 'fallback' || appleMode == 'always')
              ? appleMode
              : 'off',
      enableDiagonalBridgeSplit: diagBridgeSplit,
      liveShutterEnabled: liveShutter,
      preferredCurrency: currency,
      colorblindMode: colorblind,
      alwaysShowMaskButton: alwaysMask,
      autoPriceDishPair: autoPair,
      coffeePurchased: coffeePurchased,
      developerMode: developerMode,
      recognizerVariant: (recVar == 'l6' || recVar == 'l5') ? recVar : 'l5',
    );
  }

  Future<void> save(AppSettings settings) async {
    final prefs = await SharedPreferences.getInstance();
    await prefs.setDouble(_kConf, settings.yoloConfidence);
    await prefs.setDouble(_kDetPixelThresh, settings.detPixelThresh);
    await prefs.setDouble(_kAlpha, settings.charLmAlpha);
    await prefs.setString(_kMode, settings.decodeMode);
    await prefs.setBool(_kLayoutPrice, settings.enableLayoutGroupingAndPriceBias);
    await prefs.setBool(_kCatBias, settings.enableCategoryBiasDecoding);
    await prefs.setString(_kSpotlightBatchMode, settings.spotlightBatchMode);
    await prefs.setDouble(
        _kSpotlightStillThreshold, settings.spotlightStillThreshold);
    await prefs.setString(_kTargetLanguage, settings.targetLanguage);
    await prefs.setString(_kAppleTranslationMode, settings.appleTranslationMode);
    await prefs.setBool(_kDiagBridgeSplit, settings.enableDiagonalBridgeSplit);
    await prefs.setBool(_kLiveShutter, settings.liveShutterEnabled);
    await prefs.setString(_kCurrency, settings.preferredCurrency);
    await prefs.setBool(_kColorblind, settings.colorblindMode);
    await prefs.setBool(_kAlwaysMask, settings.alwaysShowMaskButton);
    await prefs.setBool(_kAutoPair, settings.autoPriceDishPair);
    await prefs.setBool(_kCoffeePurchased, settings.coffeePurchased);
    await prefs.setBool(_kDeveloperMode, settings.developerMode);
    await prefs.setString(_kRecognizerVariant, settings.recognizerVariant);
  }

  Future<AppSettings> reset() async {
    await save(AppSettings.defaults);
    return AppSettings.defaults;
  }
}
