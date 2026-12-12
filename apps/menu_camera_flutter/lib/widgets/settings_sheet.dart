/// Immediate Stage 4 Settings sheet: YOLO confidence, CharLM alpha ("Language-model weight"),
/// Decoder mode (CharLM R1 vs Canonical Greedy), and Reset defaults.
library;

import 'package:material_ui/material_ui.dart';
import '../models/contracts.dart';

class SettingsSheet extends StatefulWidget {
  const SettingsSheet({
    super.key,
    required this.initial,
    required this.onApply,
    required this.onReset,
  });

  final AppSettings initial;
  final ValueChanged<AppSettings> onApply;
  final VoidCallback onReset;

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
  late bool _enableDiagonalBridgeSplit;

  @override
  void initState() {
    super.initState();
    _conf = widget.initial.yoloConfidence;
    _detPixelThresh = widget.initial.detPixelThresh;
    _alpha = widget.initial.charLmAlpha;
    _mode = widget.initial.decodeMode;
    _enableLayoutPrice = widget.initial.enableLayoutGroupingAndPriceBias;
    _enableCategoryBias = widget.initial.enableCategoryBiasDecoding;
    _spotlightBatchMode = widget.initial.spotlightBatchMode;
    _spotlightStillThreshold = widget.initial.spotlightStillThreshold;
    _targetLanguage = widget.initial.targetLanguage;
    _appleTranslationMode = widget.initial.appleTranslationMode;
    _enableDiagonalBridgeSplit = widget.initial.enableDiagonalBridgeSplit;
  }

  @override
  Widget build(BuildContext context) {
    final isGreedy = _mode == 'greedy';
    return SafeArea(
      child: Padding(
        padding: const EdgeInsets.fromLTRB(20, 16, 20, 16),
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
                  'Pipeline Settings',
                  style: TextStyle(fontSize: 18, fontWeight: FontWeight.w700),
                ),
                const Spacer(),
                TextButton(
                  key: const Key('settings_reset_btn'),
                  onPressed: () {
                    setState(() {
                      _conf = AppSettings.defaults.yoloConfidence;
                      _detPixelThresh = AppSettings.defaults.detPixelThresh;
                      _alpha = AppSettings.defaults.charLmAlpha;
                      _mode = AppSettings.defaults.decodeMode;
                      _enableLayoutPrice =
                          AppSettings.defaults.enableLayoutGroupingAndPriceBias;
                      _enableCategoryBias =
                          AppSettings.defaults.enableCategoryBiasDecoding;
                      _spotlightBatchMode =
                          AppSettings.defaults.spotlightBatchMode;
                      _spotlightStillThreshold =
                          AppSettings.defaults.spotlightStillThreshold;
                      _targetLanguage = AppSettings.defaults.targetLanguage;
                      _appleTranslationMode =
                          AppSettings.defaults.appleTranslationMode;
                      _enableDiagonalBridgeSplit =
                          AppSettings.defaults.enableDiagonalBridgeSplit;
                    });
                    widget.onReset();
                  },
                  child: const Text('Reset Defaults'),
                ),
              ],
            ),
            const SizedBox(height: 12),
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
                      if (sel) setState(() => _targetLanguage = code);
                    },
                  ),
              ],
            ),
            const SizedBox(height: 12),
            const Text(
              'Decoder Mode',
              style: TextStyle(fontWeight: FontWeight.w600),
            ),
            const SizedBox(height: 6),
            SegmentedButton<String>(
              key: const Key('settings_decoder_mode'),
              segments: const [
                ButtonSegment(value: 'charlm_r1', label: Text('CharLM R1')),
                ButtonSegment(value: 'greedy', label: Text('Canonical Greedy')),
              ],
              selected: {_mode},
              onSelectionChanged: (s) => setState(() => _mode = s.first),
            ),
            const SizedBox(height: 12),
            const Divider(),
            const SizedBox(height: 8),
            Text(
              'PP-OCRv6 Box Confidence (box_thresh): ${_conf.toStringAsFixed(2)}',
              style: const TextStyle(fontWeight: FontWeight.w600),
            ),
            const Text(
              'Filters low-confidence text boxes (DBNet box scores typically sit around 0.70–0.95). Applies on next capture or Reprocess.',
              style: TextStyle(fontSize: 12, color: Colors.black54),
            ),
            Slider(
              key: const Key('settings_conf_slider'),
              value: _conf.clamp(0.10, 0.95),
              min: 0.10,
              max: 0.95,
              divisions: 17,
              label: _conf.toStringAsFixed(2),
              onChanged: (v) => setState(() => _conf = (v * 20).round() / 20.0),
            ),
            Text(
              'PP-OCRv6 Pixel Threshold (thresh): ${_detPixelThresh.toStringAsFixed(2)}',
              style: const TextStyle(fontWeight: FontWeight.w600),
            ),
            const Text(
              'Higher values tighten DBNet text contours and drop faint/background noise (default 0.20; 0.45–0.60 for strict filtering).',
              style: TextStyle(fontSize: 12, color: Colors.black54),
            ),
            Slider(
              key: const Key('settings_pixel_thresh_slider'),
              value: _detPixelThresh.clamp(0.10, 0.75),
              min: 0.10,
              max: 0.75,
              divisions: 13,
              label: _detPixelThresh.toStringAsFixed(2),
              onChanged: (v) =>
                  setState(() => _detPixelThresh = (v * 20).round() / 20.0),
            ),
            SwitchListTile(
              key: const Key('settings_diag_bridge_split_switch'),
              contentPadding: EdgeInsets.zero,
              title: const Text('Diagonal Bridge Splitter (Touching Lines)'),
              subtitle: const Text(
                'Splits touching parallel lines along diagonal gap seams (+0.87 pp gold F1). Toggle off to compare detection latency.',
                style: TextStyle(fontSize: 12),
              ),
              value: _enableDiagonalBridgeSplit,
              onChanged: (v) => setState(() => _enableDiagonalBridgeSplit = v),
            ),
            const SizedBox(height: 8),
            const Text(
              'Apple On-Device Translation (iOS 18+)',
              style: TextStyle(fontWeight: FontWeight.w600),
            ),
            const Text(
              'Test Apple\'s built-in offline Translation framework: Off (Dict v6 only), Fallback (rescue unknown/partial lines), or Apple Only (A/B compare).',
              style: TextStyle(fontSize: 12, color: Colors.black54),
            ),
            const SizedBox(height: 6),
            SegmentedButton<String>(
              key: const Key('settings_apple_translation_mode'),
              segments: const [
                ButtonSegment(value: 'off', label: Text('Off')),
                ButtonSegment(value: 'fallback', label: Text('Fallback')),
                ButtonSegment(value: 'always', label: Text('Apple Only')),
              ],
              selected: {_appleTranslationMode},
              onSelectionChanged: (s) =>
                  setState(() => _appleTranslationMode = s.first),
            ),
            const SizedBox(height: 12),
            Text(
              'Language-model weight (alpha): ${_alpha.toStringAsFixed(2)}${isGreedy ? ' (ignored in Greedy)' : ''}',
              style: TextStyle(
                fontWeight: FontWeight.w600,
                color: isGreedy ? Colors.black38 : Colors.black87,
              ),
            ),
            const Text(
              'Higher values favor likely Japanese words and can alter correct text or numbers. Beam width 5 / top-k 6 fixed. Alpha 0.00 runs plain beam (not greedy).',
              style: TextStyle(fontSize: 12, color: Colors.black54),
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
                  : (v) => setState(() => _alpha = (v * 20).round() / 20.0),
            ),
            const SizedBox(height: 12),
            const Divider(),
            const SizedBox(height: 4),
            const Text(
              'Optional Layout & Contextual Decoding',
              style: TextStyle(fontWeight: FontWeight.w600),
            ),
            SwitchListTile(
              key: const Key('settings_layout_price_switch'),
              contentPadding: EdgeInsets.zero,
              title: const Text('Level 1 Grouping & Price-Column Bias'),
              subtitle: const Text(
                'Links dishes ↔ prices and boosts ¥/円/digits in aligned price columns.',
                style: TextStyle(fontSize: 12),
              ),
              value: _enableLayoutPrice,
              onChanged: (v) => setState(() => _enableLayoutPrice = v),
            ),
            SwitchListTile(
              key: const Key('settings_category_bias_switch'),
              contentPadding: EdgeInsets.zero,
              title: const Text('Category-Biased Decoding & Section Voting'),
              subtitle: const Text(
                'Votes 12 menu categories per section and biases uncertain dish names (experimental).',
                style: TextStyle(fontSize: 12),
              ),
              value: _enableCategoryBias,
              onChanged: (v) => setState(() => _enableCategoryBias = v),
            ),
            const SizedBox(height: 8),
            const Divider(),
            const SizedBox(height: 4),
            const Text(
              'Live Spotlight Settings (Spotlight only)',
              style: TextStyle(fontWeight: FontWeight.w600),
            ),
            const Text(
              'Progressive translates all detected lines in batches (3 → 4 → 4…, 150 ms gap); All at once recognizes all lines in one batch. Shutter mode is unaffected.',
              style: TextStyle(fontSize: 12, color: Colors.black54),
            ),
            const SizedBox(height: 6),
            SegmentedButton<String>(
              key: const Key('settings_spotlight_batch_mode'),
              segments: const [
                ButtonSegment(
                  value: 'progressive',
                  label: Text('Progressive (3→4→…)'),
                ),
                ButtonSegment(
                  value: 'all_at_once',
                  label: Text('All at once'),
                ),
              ],
              selected: {_spotlightBatchMode},
              onSelectionChanged: (s) =>
                  setState(() => _spotlightBatchMode = s.first),
            ),
            const SizedBox(height: 10),
            Text(
              'Stillness Tolerance (drift): ${(_spotlightStillThreshold * 100).round()}%',
              style: const TextStyle(fontWeight: FontWeight.w600),
            ),
            const Text(
              'Higher values tolerate more hand shake before resetting the 500 ms hold-still timer.',
              style: TextStyle(fontSize: 12, color: Colors.black54),
            ),
            Slider(
              key: const Key('settings_spotlight_still_slider'),
              value: _spotlightStillThreshold.clamp(0.02, 0.15),
              min: 0.02,
              max: 0.15,
              divisions: 13,
              label: '${(_spotlightStillThreshold * 100).round()}%',
              onChanged: (v) => setState(
                () => _spotlightStillThreshold = (v * 100).round() / 100.0,
              ),
            ),
            const SizedBox(height: 8),
            const Divider(),
            const SizedBox(height: 4),
            const Text(
              'Sake tasting data: さけのわデータ (https://sakenowa.com) のデータを加工して利用しています',
              style: TextStyle(fontSize: 11, color: Colors.black45),
            ),
                  ],
                ),
              ),
            ),
            const SizedBox(height: 12),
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
                    enableDiagonalBridgeSplit: _enableDiagonalBridgeSplit,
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
