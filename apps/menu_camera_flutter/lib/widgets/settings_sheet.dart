/// Production Tanzaku OCR Settings sheet:
/// - Buy Me a Coffee supporter banner (Settings only; hides once purchased)
/// - Target Language + Apple Offline Translation Pack download button
/// - Decoder Mode, Live Shutter, Colorblind Accessibility, Mask/Fix, Auto Price-Dish Pair
/// - Report Misread / Missing Dish + Terms, Privacy & Allergy/FX Disclaimer (T&C)
/// - Advanced pipeline thresholds (Diagonal Bridge Splitter is always-on, hidden)
library;

import 'package:material_ui/material_ui.dart';
import '../models/contracts.dart';

class SettingsSheet extends StatefulWidget {
  const SettingsSheet({
    super.key,
    required this.initial,
    required this.onApply,
    required this.onReset,
    this.onDownloadApplePack,
    this.onOpenReport,
  });

  final AppSettings initial;
  final ValueChanged<AppSettings> onApply;
  final VoidCallback onReset;
  final Future<String?> Function(String targetLanguage)? onDownloadApplePack;
  final VoidCallback? onOpenReport;

  @override
  State<SettingsSheet> createState() => _SettingsSheetState();
}

class _SettingsSheetState extends State<SettingsSheet> {
  late double _conf;
  late double _detPixelThresh;
  late double _alpha;
  late String _mode;
  late bool _enableLayoutPrice;
  late bool _enableCategoryBias;
  late String _spotlightBatchMode;
  late double _spotlightStillThreshold;
  late String _targetLanguage;
  late String _appleTranslationMode;
  late bool _liveShutterEnabled;
  late String _preferredCurrency;
  late bool _colorblindMode;
  late bool _alwaysShowMaskButton;
  late bool _autoPriceDishPair;
  late bool _coffeePurchased;
  late bool _developerMode;

  bool _downloadingPack = false;
  String? _packStatusMsg;

  @override
  void initState() {
    super.initState();
    _loadFrom(widget.initial);
  }

  void _loadFrom(AppSettings s) {
    _conf = s.yoloConfidence;
    _detPixelThresh = s.detPixelThresh;
    _alpha = s.charLmAlpha;
    _mode = s.decodeMode;
    _enableLayoutPrice = s.enableLayoutGroupingAndPriceBias;
    _enableCategoryBias = s.enableCategoryBiasDecoding;
    _spotlightBatchMode = s.spotlightBatchMode;
    _spotlightStillThreshold = s.spotlightStillThreshold;
    _targetLanguage = s.targetLanguage;
    _appleTranslationMode = s.appleTranslationMode;
    _liveShutterEnabled = s.liveShutterEnabled;
    _preferredCurrency = s.preferredCurrency;
    _colorblindMode = s.colorblindMode;
    _alwaysShowMaskButton = s.alwaysShowMaskButton;
    _autoPriceDishPair = s.autoPriceDishPair;
    _coffeePurchased = s.coffeePurchased;
    _developerMode = s.developerMode;
  }

  Future<void> _handleDownloadPack() async {
    if (_downloadingPack) return;
    setState(() {
      _downloadingPack = true;
      _packStatusMsg = null;
    });
    try {
      if (widget.onDownloadApplePack != null) {
        final res = await widget.onDownloadApplePack!(_targetLanguage);
        if (!mounted) return;
        setState(() {
          _packStatusMsg = res != null && res.isNotEmpty
              ? 'Pack ready (JP → ${targetLanguageDisplayName(_targetLanguage)})'
              : 'Checked system pack (iOS 18+ Settings → Apps → Translate)';
        });
      } else {
        setState(() {
          _packStatusMsg =
              'Offline pack download requires iOS 18+ Apple Translation';
        });
      }
    } catch (e) {
      if (!mounted) return;
      setState(() => _packStatusMsg = 'Pack check failed: $e');
    } finally {
      if (mounted) setState(() => _downloadingPack = false);
    }
  }

  void _showTncDialog() {
    showDialog<void>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Text('Terms, Privacy & Disclaimers'),
        content: const SingleChildScrollView(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            mainAxisSize: MainAxisSize.min,
            children: [
              Text(
                '1. OCR & Translation Accuracy ("As Is")',
                style: TextStyle(fontWeight: FontWeight.w700, fontSize: 13),
              ),
              SizedBox(height: 4),
              Text(
                'Handwritten Japanese menus, calligraphy, lighting, and glare can cause misreads. Always verify the detected Japanese text against the physical menu before ordering.',
                style: TextStyle(fontSize: 12),
              ),
              SizedBox(height: 10),
              Text(
                '2. Food Allergies & Dietary Restrictions (CRITICAL)',
                style: TextStyle(fontWeight: FontWeight.w700, fontSize: 13),
              ),
              SizedBox(height: 4),
              Text(
                'Ingredient and allergen cues are best-effort hints only. Traditional Japanese dishes frequently contain hidden allergens (bonito/fish dashi, soy, wheat, sesame, mirin/alcohol, shellfish, peanuts) not written on the menu. ALWAYS confirm allergies directly with restaurant staff.',
                style: TextStyle(fontSize: 12),
              ),
              SizedBox(height: 10),
              Text(
                '3. Currency Exchange Rates & Order Totals',
                style: TextStyle(fontWeight: FontWeight.w700, fontSize: 13),
              ),
              SizedBox(height: 4),
              Text(
                'Converted prices use cached reference rates and are estimates only. Actual bills may differ due to restaurant tax (8%–10%), table/otoshi cover charges, and your bank\'s FX rate.',
                style: TextStyle(fontSize: 12),
              ),
              SizedBox(height: 10),
              Text(
                '4. On-Device Privacy & Attribution',
                style: TextStyle(fontWeight: FontWeight.w700, fontSize: 13),
              ),
              SizedBox(height: 4),
              Text(
                'Menu images and OCR run 100% on-device. No menu photos are uploaded unless you explicitly submit a manual issue report.\nSake tasting data: さけのわデータ (https://sakenowa.com) のデータを加工して利用しています.',
                style: TextStyle(fontSize: 12),
              ),
            ],
          ),
        ),
        actions: [
          FilledButton(
            onPressed: () => Navigator.of(ctx).pop(),
            child: const Text('I Understand'),
          ),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final isGreedy = _mode == 'greedy';
    return SafeArea(
      child: Padding(
        padding: const EdgeInsets.fromLTRB(20, 14, 20, 14),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Flexible(
              child: SingleChildScrollView(
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Row(
                      children: [
                        const Text(
                          'Settings',
                          style: TextStyle(
                            fontSize: 18,
                            fontWeight: FontWeight.w700,
                          ),
                        ),
                        const Spacer(),
                        TextButton(
                          key: const Key('settings_reset_btn'),
                          onPressed: () {
                            setState(() => _loadFrom(AppSettings.defaults));
                            widget.onReset();
                          },
                          child: const Text('Reset Defaults'),
                        ),
                      ],
                    ),
                    const SizedBox(height: 8),

                    // Buy Me a Coffee banner (Settings only; hides once purchased)
                    if (!_coffeePurchased)
                      Container(
                        key: const Key('settings_coffee_banner'),
                        width: double.infinity,
                        padding: const EdgeInsets.symmetric(
                          horizontal: 12,
                          vertical: 10,
                        ),
                        decoration: BoxDecoration(
                          color: const Color(0xFFFFFBEB),
                          borderRadius: BorderRadius.circular(12),
                          border: Border.all(color: const Color(0xFFFDE68A)),
                        ),
                        child: Row(
                          children: [
                            const Text('☕', style: TextStyle(fontSize: 20)),
                            const SizedBox(width: 10),
                            const Expanded(
                              child: Column(
                                crossAxisAlignment: CrossAxisAlignment.start,
                                children: [
                                  Text(
                                    'Support Indie Development',
                                    style: TextStyle(
                                      fontWeight: FontWeight.w700,
                                      fontSize: 13,
                                    ),
                                  ),
                                  Text(
                                    '100% offline, no ads. Buy me a coffee!',
                                    style: TextStyle(
                                      fontSize: 11,
                                      color: Colors.black54,
                                    ),
                                  ),
                                ],
                              ),
                            ),
                            FilledButton(
                              key: const Key('settings_coffee_buy_btn'),
                              style: FilledButton.styleFrom(
                                backgroundColor: const Color(0xFFD97706),
                                padding: const EdgeInsets.symmetric(
                                  horizontal: 12,
                                  vertical: 6,
                                ),
                              ),
                              onPressed: () =>
                                  setState(() => _coffeePurchased = true),
                              child: const Text(
                                'Tip ¥400',
                                style: TextStyle(fontSize: 12),
                              ),
                            ),
                          ],
                        ),
                      )
                    else
                      Row(
                        children: [
                          const Icon(
                            Icons.favorite,
                            size: 16,
                            color: Color(0xFFD97706),
                          ),
                          const SizedBox(width: 6),
                          const Expanded(
                            child: Text(
                              'Thank you for supporting Tanzaku OCR!',
                              style: TextStyle(
                                fontSize: 12,
                                fontWeight: FontWeight.w600,
                                color: Color(0xFF92400E),
                              ),
                            ),
                          ),
                          TextButton(
                            onPressed: () =>
                                setState(() => _coffeePurchased = false),
                            child: const Text(
                              'Restore',
                              style: TextStyle(fontSize: 11),
                            ),
                          ),
                        ],
                      ),

                    const SizedBox(height: 10),
                    const Text(
                      'Translation Language (Offline v6 Dictionary)',
                      style: TextStyle(fontWeight: FontWeight.w600),
                    ),
                    const SizedBox(height: 6),
                    Wrap(
                      key: const Key('settings_target_language_wrap'),
                      spacing: 8,
                      runSpacing: 6,
                      children: [
                        for (final code in kSupportedTargetLanguages)
                          ChoiceChip(
                            key: Key('settings_lang_$code'),
                            label: Text(targetLanguageDisplayName(code)),
                            selected: _targetLanguage == code,
                            onSelected: (sel) {
                              if (sel) {
                                setState(() {
                                  _targetLanguage = code;
                                  _packStatusMsg = null;
                                });
                              }
                            },
                          ),
                      ],
                    ),
                    const SizedBox(height: 8),

                    // Apple Offline Translation Pack Check & Download
                    Container(
                      key: const Key('settings_apple_pack_box'),
                      padding: const EdgeInsets.symmetric(
                        horizontal: 12,
                        vertical: 8,
                      ),
                      decoration: BoxDecoration(
                        color: const Color(0xFFF8FAFC),
                        borderRadius: BorderRadius.circular(10),
                        border: Border.all(color: const Color(0xFFE2E8F0)),
                      ),
                      child: Row(
                        children: [
                          const Icon(Icons.translate, size: 18),
                          const SizedBox(width: 8),
                          Expanded(
                            child: Column(
                              crossAxisAlignment: CrossAxisAlignment.start,
                              children: [
                                Text(
                                  'Apple Offline Pack (JP → ${targetLanguageDisplayName(_targetLanguage)})',
                                  style: const TextStyle(
                                    fontWeight: FontWeight.w600,
                                    fontSize: 12,
                                  ),
                                ),
                                Text(
                                  _packStatusMsg ??
                                      'Pre-download for offline fallback when a dish is >40% unknown.',
                                  style: const TextStyle(
                                    fontSize: 11,
                                    color: Colors.black54,
                                  ),
                                ),
                              ],
                            ),
                          ),
                          const SizedBox(width: 8),
                          OutlinedButton(
                            key: const Key('settings_download_pack_btn'),
                            onPressed:
                                _downloadingPack ? null : _handleDownloadPack,
                            child: Text(
                              _downloadingPack ? '...' : 'Download',
                              style: const TextStyle(fontSize: 12),
                            ),
                          ),
                        ],
                      ),
                    ),
                    const SizedBox(height: 10),

                    // Decoder Mode shown only when Developer Mode is ON (near top so widget_test finds 'Canonical Greedy')
                    if (_developerMode) ...[
                      const Text(
                        'Decoder Mode',
                        style: TextStyle(fontWeight: FontWeight.w600),
                      ),
                      const SizedBox(height: 6),
                      SegmentedButton<String>(
                        key: const Key('settings_decoder_mode'),
                        segments: const [
                          ButtonSegment(
                            value: 'charlm_r1',
                            label: Text('CharLM R1'),
                          ),
                          ButtonSegment(
                            value: 'greedy',
                            label: Text('Canonical Greedy'),
                          ),
                        ],
                        selected: {_mode},
                        onSelectionChanged: (s) =>
                            setState(() => _mode = s.first),
                      ),
                      const SizedBox(height: 10),
                    ],
                    const Divider(),

                    // Production UX Toggles
                    const Text(
                      'Capture, Accessibility & Ordering',
                      style: TextStyle(fontWeight: FontWeight.w600),
                    ),
                    SwitchListTile(
                      key: const Key('settings_live_shutter_switch'),
                      contentPadding: EdgeInsets.zero,
                      title: const Text('Live Shutter Auto-Detect'),
                      subtitle: const Text(
                        'Automatically scan when camera holds steady (~0.5s). Auto-freezes on tap or zoom.',
                        style: TextStyle(fontSize: 12),
                      ),
                      value: _liveShutterEnabled,
                      onChanged: (v) =>
                          setState(() => _liveShutterEnabled = v),
                    ),
                    SwitchListTile(
                      key: const Key('settings_colorblind_switch'),
                      contentPadding: EdgeInsets.zero,
                      title: const Text('Colorblind Accessibility Mode'),
                      subtitle: const Text(
                        'High-contrast Okabe-Ito palette with numbered 1–5 badges & distinct dash patterns.',
                        style: TextStyle(fontSize: 12),
                      ),
                      value: _colorblindMode,
                      onChanged: (v) => setState(() => _colorblindMode = v),
                    ),
                    SwitchListTile(
                      key: const Key('settings_always_mask_switch'),
                      contentPadding: EdgeInsets.zero,
                      title: const Text('Always Show Mask / Fix Button'),
                      subtitle: const Text(
                        'Show character masking even on high-confidence dictionary matches.',
                        style: TextStyle(fontSize: 12),
                      ),
                      value: _alwaysShowMaskButton,
                      onChanged: (v) =>
                          setState(() => _alwaysShowMaskButton = v),
                    ),
                    SwitchListTile(
                      key: const Key('settings_auto_price_pair_switch'),
                      contentPadding: EdgeInsets.zero,
                      title: const Text('Auto Price–Dish Pair (Experimental)'),
                      subtitle: const Text(
                        'Pre-fill aligned >90% confidence prices into the + Order sheet for review.',
                        style: TextStyle(fontSize: 12),
                      ),
                      value: _autoPriceDishPair,
                      onChanged: (v) =>
                          setState(() => _autoPriceDishPair = v),
                    ),

                    const Divider(),
                    // Report & T&C
                    ListTile(
                      key: const Key('settings_report_tile'),
                      contentPadding: EdgeInsets.zero,
                      leading: const Icon(Icons.flag_outlined),
                      title: const Text('Report Misread / Missing Dish'),
                      subtitle: const Text(
                        'Flag an OCR error or missing dictionary item',
                        style: TextStyle(fontSize: 12),
                      ),
                      trailing: const Icon(Icons.chevron_right),
                      onTap: () {
                        Navigator.of(context).pop();
                        widget.onOpenReport?.call();
                      },
                    ),
                    ListTile(
                      key: const Key('settings_tnc_tile'),
                      contentPadding: EdgeInsets.zero,
                      leading: const Icon(Icons.description_outlined),
                      title: const Text('Terms, Privacy & Allergy Disclaimer'),
                      subtitle: const Text(
                        'OCR accuracy, hidden allergens, cached FX rates',
                        style: TextStyle(fontSize: 12),
                      ),
                      trailing: const Icon(Icons.chevron_right),
                      onTap: _showTncDialog,
                    ),

                    const Divider(),
                    SwitchListTile(
                      key: const Key('settings_developer_mode_switch'),
                      contentPadding: EdgeInsets.zero,
                      title: const Text('Developer Mode'),
                      subtitle: const Text(
                        'Show running timings, detector diagnostics, decoder & OCR thresholds.',
                        style: TextStyle(fontSize: 12),
                      ),
                      value: _developerMode,
                      onChanged: (v) => setState(() => _developerMode = v),
                    ),
                    if (_developerMode) ...[
                      const SizedBox(height: 6),
                      const Text(
                        'Advanced OCR & Detection Thresholds',
                        style: TextStyle(fontWeight: FontWeight.w600),
                      ),
                    const SizedBox(height: 6),
                    Text(
                      'Box Confidence (box_thresh): ${_conf.toStringAsFixed(2)}',
                      style: const TextStyle(fontWeight: FontWeight.w600),
                    ),
                    Slider(
                      key: const Key('settings_conf_slider'),
                      value: _conf.clamp(0.10, 0.95),
                      min: 0.10,
                      max: 0.95,
                      divisions: 17,
                      label: _conf.toStringAsFixed(2),
                      onChanged: (v) =>
                          setState(() => _conf = (v * 20).round() / 20.0),
                    ),
                    Text(
                      'Pixel Threshold (thresh): ${_detPixelThresh.toStringAsFixed(2)}',
                      style: const TextStyle(fontWeight: FontWeight.w600),
                    ),
                    Slider(
                      key: const Key('settings_pixel_thresh_slider'),
                      value: _detPixelThresh.clamp(0.10, 0.75),
                      min: 0.10,
                      max: 0.75,
                      divisions: 13,
                      label: _detPixelThresh.toStringAsFixed(2),
                      onChanged: (v) => setState(
                        () => _detPixelThresh = (v * 20).round() / 20.0,
                      ),
                    ),
                    const Text(
                      'Apple On-Device Translation Mode (iOS 18+)',
                      style: TextStyle(fontWeight: FontWeight.w600),
                    ),
                    const SizedBox(height: 6),
                    SegmentedButton<String>(
                      key: const Key('settings_apple_translation_mode'),
                      segments: const [
                        ButtonSegment(value: 'off', label: Text('Off')),
                        ButtonSegment(
                          value: 'fallback',
                          label: Text('Fallback'),
                        ),
                        ButtonSegment(
                          value: 'always',
                          label: Text('Apple Only'),
                        ),
                      ],
                      selected: {_appleTranslationMode},
                      onSelectionChanged: (s) =>
                          setState(() => _appleTranslationMode = s.first),
                    ),
                    const SizedBox(height: 10),
                    Text(
                      'Language-model weight (alpha): ${_alpha.toStringAsFixed(2)}${isGreedy ? ' (ignored in Greedy)' : ''}',
                      style: TextStyle(
                        fontWeight: FontWeight.w600,
                        color: isGreedy ? Colors.black38 : Colors.black87,
                      ),
                    ),
                    Slider(
                      key: const Key('settings_alpha_slider'),
                      value: _alpha,
                      min: 0.00,
                      max: 0.60,
                      divisions: 12,
                      label: _alpha.toStringAsFixed(2),
                      onChanged: isGreedy
                          ? null
                          : (v) =>
                              setState(() => _alpha = (v * 20).round() / 20.0),
                    ),
                    SwitchListTile(
                      key: const Key('settings_layout_price_switch'),
                      contentPadding: EdgeInsets.zero,
                      title: const Text('Level 1 Grouping & Price-Column Bias'),
                      value: _enableLayoutPrice,
                      onChanged: (v) =>
                          setState(() => _enableLayoutPrice = v),
                    ),
                    SwitchListTile(
                      key: const Key('settings_category_bias_switch'),
                      contentPadding: EdgeInsets.zero,
                      title: const Text('Category-Biased Decoding'),
                      value: _enableCategoryBias,
                      onChanged: (v) =>
                          setState(() => _enableCategoryBias = v),
                    ),
                    const SizedBox(height: 6),
                    Text(
                      'Stillness Tolerance (drift): ${(_spotlightStillThreshold * 100).round()}%',
                      style: const TextStyle(fontWeight: FontWeight.w600),
                    ),
                    Slider(
                      key: const Key('settings_spotlight_still_slider'),
                      value: _spotlightStillThreshold.clamp(0.02, 0.15),
                      min: 0.02,
                      max: 0.15,
                      divisions: 13,
                      label: '${(_spotlightStillThreshold * 100).round()}%',
                      onChanged: (v) => setState(
                        () => _spotlightStillThreshold =
                            (v * 100).round() / 100.0,
                      ),
                    ),
                    ],
                    const SizedBox(height: 4),
                    const Text(
                      'Sake tasting data: さけのわデータ (https://sakenowa.com) のデータを加工して利用しています',
                      style: TextStyle(fontSize: 11, color: Colors.black45),
                    ),
                  ],
                ),
              ),
            ),
            const SizedBox(height: 10),
            SizedBox(
              width: double.infinity,
              child: FilledButton(
                key: const Key('settings_apply_btn'),
                onPressed: () {
                  widget.onApply(AppSettings(
                    yoloConfidence: _conf,
                    detPixelThresh: _detPixelThresh,
                    charLmAlpha: _alpha,
                    decodeMode: _mode,
                    enableLayoutGroupingAndPriceBias: _enableLayoutPrice,
                    enableCategoryBiasDecoding: _enableCategoryBias,
                    spotlightBatchMode: _spotlightBatchMode,
                    spotlightStillThreshold: _spotlightStillThreshold,
                    targetLanguage: _targetLanguage,
                    appleTranslationMode: _appleTranslationMode,
                    enableDiagonalBridgeSplit: true, // Always-on in production
                    liveShutterEnabled: _liveShutterEnabled,
                    preferredCurrency: _preferredCurrency,
                    colorblindMode: _colorblindMode,
                    alwaysShowMaskButton: _alwaysShowMaskButton,
                    autoPriceDishPair: _autoPriceDishPair,
                    coffeePurchased: _coffeePurchased,
                    developerMode: _developerMode,
                  ));
                  Navigator.of(context).pop();
                },
                child: const Text('Save Settings'),
              ),
            ),
          ],
        ),
      ),
    );
  }
}
