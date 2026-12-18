/// Production 40%-height slide-up Translation Panel:
/// - Dynamic 5-color linking (Standard high-contrast or Colorblind Okabe-Ito + 1..5 badges)
/// - Snap-to-top scrolling + >= 55% visible card rule (no peeking card steals badge #1)
/// - Compact 3+-items-at-once cards: Romaji, micro ingredient/allergen cues, single-line
///   Japanese | Translation (separate Text widgets for exact widget-test parity),
///   conditional (i) description expand, low-confidence / >40%-missing Mask/Fix tray,
///   Apple Translation fallback button, and + Order button.
library;

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../pipeline/price_split_postprocess.dart';
import '../pipeline/romaji_converter.dart';

const MethodChannel _kExternalUrlChannel =
    MethodChannel('com.menucamera.stage4/coreml_backend');

/// Builds a localized culinary question Google Search URL (with `hl` param)
/// so Google AI Overview (Gemini) & results return in the user's selected language.
String buildGoogleSearchUrl(
  String query, {
  String targetLanguage = 'en',
  bool isAlcohol = false,
}) {
  final cleaned = query.trim();
  if (cleaned.isEmpty) return '';
  final String q;
  final String hl;
  switch (targetLanguage) {
    case 'zh-Hant':
      q = isAlcohol ? '日本飲品「$cleaned」是什麼？' : '日本料理「$cleaned」是什麼？';
      hl = 'zh-TW';
      break;
    case 'zh-Hans':
      q = isAlcohol ? '日本饮品「$cleaned」是什么？' : '日本料理「$cleaned」是什么？';
      hl = 'zh-CN';
      break;
    case 'ko':
      q = isAlcohol
          ? '일본 술/음료 "$cleaned"은 무엇인가요?'
          : '일본 음식 "$cleaned"은 무엇인가요?';
      hl = 'ko';
      break;
    case 'de':
      q = isAlcohol
          ? 'Was ist das japanische Getränk "$cleaned"?'
          : 'Was ist das japanische Gericht "$cleaned"?';
      hl = 'de';
      break;
    default:
      q = isAlcohol
          ? 'What is Japanese drink "$cleaned"?'
          : 'What is Japanese food "$cleaned"?';
      hl = 'en';
      break;
  }
  return Uri.https('www.google.com', '/search', {'q': q, 'hl': hl}).toString();
}

Future<void> _openGoogleSearch(
  String query, {
  required String targetLanguage,
  required bool isAlcohol,
}) async {
  final url = buildGoogleSearchUrl(
    query,
    targetLanguage: targetLanguage,
    isAlcohol: isAlcohol,
  );
  if (url.isEmpty) return;
  try {
    await _kExternalUrlChannel.invokeMethod<bool>('openExternalUrl', {
      'url': url,
    });
  } catch (_) {
    // Non-iOS or test environment without native channel.
  }
}

/// 5 vivid highlight colors intentionally distinct from pearl-white default boxes.
const List<Color> kStandardHighlightPalette = [
  Color(0xFFFF6B6B), // Coral Red
  Color(0xFF38BDF8), // Sky Cyan
  Color(0xFFFBBF24), // Amber Gold
  Color(0xFFA78BFA), // Violet
  Color(0xFF4ADE80), // Mint Green
];

/// 5 Okabe-Ito colorblind-safe colors.
const List<Color> kOkabeItoPalette = [
  Color(0xFFE69F00), // Orange
  Color(0xFF56B4E9), // Sky Blue
  Color(0xFF009E73), // Bluish Green
  Color(0xFFF0E442), // Yellow
  Color(0xFFCC79A7), // Reddish Purple
];

Color highlightColorForSlot(int slotIndex, {required bool colorblindMode}) {
  final palette =
      colorblindMode ? kOkabeItoPalette : kStandardHighlightPalette;
  return palette[slotIndex % palette.length];
}

class TranslationBottomPanel extends StatefulWidget {
  const TranslationBottomPanel({
    super.key,
    required this.dishes,
    required this.selectedDishId,
    required this.colorblindMode,
    required this.alwaysShowMaskButton,
    required this.orderTotalJpy,
    required this.orderCount,
    required this.onVisibleSlotsChanged,
    required this.onSelectDish,
    required this.onDismiss,
    required this.onOpenOrderForDish,
    required this.onOpenOrderSheet,
    required this.onOpenReport,
    required this.onRequestAppleTranslate,
    required this.onSearchMaskPattern,
    required this.onApplyMaskResult,
    this.targetLanguage = 'en',
  });

  final List<SplitDishBox> dishes;
  final String? selectedDishId;
  final bool colorblindMode;
  final bool alwaysShowMaskButton;
  final int orderTotalJpy;
  final int orderCount;
  final String targetLanguage;
  final ValueChanged<Map<String, int>> onVisibleSlotsChanged;
  final ValueChanged<String> onSelectDish;
  final VoidCallback onDismiss;
  final ValueChanged<SplitDishBox> onOpenOrderForDish;
  final VoidCallback onOpenOrderSheet;
  final VoidCallback onOpenReport;
  final Future<String?> Function(SplitDishBox dish) onRequestAppleTranslate;
  final Future<List<Map<String, String>>> Function(String pattern)
      onSearchMaskPattern;
  final void Function(SplitDishBox dish, String newJp, String? newTranslation)
      onApplyMaskResult;

  @override
  State<TranslationBottomPanel> createState() => _TranslationBottomPanelState();
}

class _TranslationBottomPanelState extends State<TranslationBottomPanel> {
  final ScrollController _scrollCtrl = ScrollController();
  final Map<String, GlobalKey> _cardKeys = {};
  final GlobalKey _listViewportKey = GlobalKey();
  final Set<String> _expandedDescIds = {};
  final Map<String, String> _appleOverrides = {};
  final Set<String> _appleLoadingIds = {};

  // Active character mask tray state
  String? _maskingDishId;
  List<String> _maskChars = const [];
  // 0 = normal, 1 = '?' wildcard, 2 = deleted
  List<int> _maskStates = const [];
  List<Map<String, String>> _maskMatches = const [];
  bool _maskSearching = false;

  Map<String, int> _visibleSlots = const {};

  @override
  void initState() {
    super.initState();
    _scrollCtrl.addListener(_scheduleVisibilitySync);
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (widget.selectedDishId != null) {
        _scrollToDish(widget.selectedDishId!, animate: false);
      }
      _computeVisibleSlots();
    });
  }

  @override
  void didUpdateWidget(covariant TranslationBottomPanel oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.selectedDishId != null &&
        widget.selectedDishId != oldWidget.selectedDishId) {
      WidgetsBinding.instance.addPostFrameCallback((_) {
        _scrollToDish(widget.selectedDishId!, animate: true);
      });
    } else if (widget.dishes.length != oldWidget.dishes.length) {
      WidgetsBinding.instance.addPostFrameCallback((_) => _computeVisibleSlots());
    }
  }

  @override
  void dispose() {
    _scrollCtrl.removeListener(_scheduleVisibilitySync);
    _scrollCtrl.dispose();
    super.dispose();
  }

  void _scheduleVisibilitySync() {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (mounted) _computeVisibleSlots();
    });
  }

  void _scrollToDish(String dishId, {required bool animate}) {
    final key = _cardKeys[dishId];
    final ctx = key?.currentContext;
    if (ctx == null) {
      _computeVisibleSlots();
      return;
    }
    Scrollable.ensureVisible(
      ctx,
      alignment: 0.0, // Always align to very top of panel!
      duration: animate ? const Duration(milliseconds: 220) : Duration.zero,
      curve: Curves.easeOutCubic,
    ).whenComplete(() {
      if (mounted) _computeVisibleSlots();
    });
  }

  void _snapTopCardOnScrollEnd() {
    final vpBox =
        _listViewportKey.currentContext?.findRenderObject() as RenderBox?;
    if (vpBox == null || !_scrollCtrl.hasClients) return;
    final vpTop = vpBox.localToGlobal(Offset.zero).dy;
    String? bestId;
    double bestDelta = double.infinity;
    for (final d in widget.dishes) {
      final box =
          _cardKeys[d.id]?.currentContext?.findRenderObject() as RenderBox?;
      if (box == null || !box.hasSize) continue;
      final top = box.localToGlobal(Offset.zero).dy - vpTop;
      final visBottom = top + box.size.height;
      final visibleH =
          (visBottom.clamp(0.0, vpBox.size.height) - top.clamp(0.0, vpBox.size.height));
      final frac = box.size.height > 0 ? visibleH / box.size.height : 0.0;
      if (frac >= 0.55 && top.abs() < bestDelta) {
        bestDelta = top.abs();
        bestId = d.id;
      }
    }
    if (bestId != null && bestDelta > 4.0) {
      _scrollToDish(bestId, animate: true);
    } else {
      _computeVisibleSlots();
    }
  }

  void _computeVisibleSlots() {
    final vpBox =
        _listViewportKey.currentContext?.findRenderObject() as RenderBox?;
    final next = <String, int>{};
    if (vpBox != null && vpBox.hasSize) {
      final vpTop = vpBox.localToGlobal(Offset.zero).dy;
      final vpH = vpBox.size.height;
      var slot = 0;
      for (final d in widget.dishes) {
        if (slot >= 5) break;
        final box =
            _cardKeys[d.id]?.currentContext?.findRenderObject() as RenderBox?;
        if (box == null || !box.hasSize) continue;
        final top = box.localToGlobal(Offset.zero).dy - vpTop;
        final bottom = top + box.size.height;
        final overlap =
            (bottom.clamp(0.0, vpH) - top.clamp(0.0, vpH)).clamp(0.0, vpH);
        final frac = box.size.height > 0 ? overlap / box.size.height : 0.0;
        // >= 55% visibility guard so a 20-30% peeking card never steals badge #1
        if (frac >= 0.55) {
          next[d.id] = slot++;
        }
      }
    }
    if (next.isEmpty && widget.dishes.isNotEmpty) {
      final startIdx = widget.selectedDishId != null
          ? widget.dishes
              .indexWhere((d) => d.id == widget.selectedDishId)
              .clamp(0, widget.dishes.length - 1)
          : 0;
      for (var i = 0; i < 5 && startIdx + i < widget.dishes.length; i++) {
        next[widget.dishes[startIdx + i].id] = i;
      }
    }
    if (!_mapsEqual(_visibleSlots, next)) {
      setState(() => _visibleSlots = next);
      widget.onVisibleSlotsChanged(next);
    }
  }

  bool _mapsEqual(Map<String, int> a, Map<String, int> b) {
    if (a.length != b.length) return false;
    for (final e in a.entries) {
      if (b[e.key] != e.value) return false;
    }
    return true;
  }

  void _openMaskTray(SplitDishBox dish) {
    final chars =
        dish.japanese.runes.map(String.fromCharCode).toList(growable: false);
    setState(() {
      _maskingDishId = dish.id;
      _maskChars = chars;
      _maskStates = List<int>.filled(chars.length, 0);
      _maskMatches = const [];
      _maskSearching = false;
    });
  }

  String _currentMaskPattern() {
    final buf = StringBuffer();
    for (var i = 0; i < _maskChars.length; i++) {
      final st = _maskStates[i];
      if (st == 0) {
        buf.write(_maskChars[i]);
      } else if (st == 1) {
        buf.write('？');
      }
    }
    return buf.toString();
  }

  Future<void> _cycleMaskChar(int idx) async {
    setState(() {
      _maskStates[idx] = (_maskStates[idx] + 1) % 3;
      _maskSearching = true;
    });
    final pattern = _currentMaskPattern();
    final hits = await widget.onSearchMaskPattern(pattern);
    if (!mounted) return;
    setState(() {
      _maskMatches = hits;
      _maskSearching = false;
    });
  }

  Future<void> _triggerAppleTranslate(SplitDishBox dish) async {
    if (_appleLoadingIds.contains(dish.id)) return;
    setState(() => _appleLoadingIds.add(dish.id));
    try {
      final res = await widget.onRequestAppleTranslate(dish);
      if (!mounted) return;
      setState(() {
        _appleLoadingIds.remove(dish.id);
        if (res != null && res.isNotEmpty) {
          _appleOverrides[dish.id] = res;
        }
      });
    } catch (_) {
      if (mounted) setState(() => _appleLoadingIds.remove(dish.id));
    }
  }

  @override
  Widget build(BuildContext context) {
    return ClipRRect(
      borderRadius: const BorderRadius.vertical(top: Radius.circular(18)),
      child: Container(
        decoration: const BoxDecoration(
          color: Color(0xF50F172A),
          border: Border(top: BorderSide(color: Colors.white24, width: 1)),
        ),
        child: Column(
        children: [
          // Panel Header
          Padding(
            padding: const EdgeInsets.fromLTRB(12, 8, 8, 6),
            child: Row(
              children: [
                Text(
                  'Menu (${widget.dishes.length})',
                  style: const TextStyle(
                    color: Colors.white,
                    fontSize: 13,
                    fontWeight: FontWeight.w700,
                  ),
                ),
                const Spacer(),
                InkWell(
                  key: const Key('panel_report_btn'),
                  onTap: widget.onOpenReport,
                  borderRadius: BorderRadius.circular(14),
                  child: Container(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 8,
                      vertical: 4,
                    ),
                    decoration: BoxDecoration(
                      color: Colors.white10,
                      borderRadius: BorderRadius.circular(14),
                    ),
                    child: const Text(
                      '⚑ Report',
                      style: TextStyle(color: Colors.white70, fontSize: 11),
                    ),
                  ),
                ),
                const SizedBox(width: 6),
                InkWell(
                  key: const Key('panel_order_tracker_btn'),
                  onTap: widget.onOpenOrderSheet,
                  borderRadius: BorderRadius.circular(14),
                  child: Container(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 9,
                      vertical: 4,
                    ),
                    decoration: BoxDecoration(
                      color: widget.orderCount > 0
                          ? const Color(0xFF065F46)
                          : Colors.white10,
                      borderRadius: BorderRadius.circular(14),
                    ),
                    child: Text(
                      widget.orderCount > 0
                          ? '🧾 ¥${widget.orderTotalJpy} (${widget.orderCount})'
                          : '🧾 Order',
                      style: const TextStyle(
                        color: Colors.white,
                        fontSize: 11,
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                  ),
                ),
                const SizedBox(width: 4),
                IconButton(
                  key: const Key('popup_dismiss_btn'),
                  visualDensity: VisualDensity.compact,
                  onPressed: widget.onDismiss,
                  icon: const Icon(Icons.close, color: Colors.white70, size: 20),
                ),
              ],
            ),
          ),
          const Divider(height: 1, color: Colors.white12),
          // Scrollable Dish List
          Expanded(
            child: NotificationListener<ScrollEndNotification>(
              onNotification: (_) {
                _snapTopCardOnScrollEnd();
                return false;
              },
              child: Container(
                key: _listViewportKey,
                child: SingleChildScrollView(
                  controller: _scrollCtrl,
                  padding: const EdgeInsets.fromLTRB(10, 6, 10, 14),
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      for (final dish in widget.dishes)
                        _buildDishCard(
                          dish,
                          _cardKeys.putIfAbsent(dish.id, GlobalKey.new),
                        ),
                    ],
                  ),
                ),
              ),
            ),
          ),
        ],
      ),
      ),
    );
  }

  Widget _buildDishCard(SplitDishBox dish, GlobalKey cardKey) {
    final slot = _visibleSlots[dish.id];
    final accent = slot != null
        ? highlightColorForSlot(slot, colorblindMode: widget.colorblindMode)
        : Colors.white24;
    final isSelected = dish.id == widget.selectedDishId;
    final transObj = dish.sourceCrop.translation;
    final rawTranslation = _appleOverrides[dish.id] ?? dish.translation;
    final cleanedTranslation = rawTranslation
        .replaceAll('Await for translation', '')
        .replaceAll('No lexicon match', '')
        .replaceAll(RegExp(r'\s+'), ' ')
        .trim();
    final displayTranslation = cleanedTranslation;
    final missingFrac = computeMissingDictFraction(dish.sourceCrop);
    final isLowConf = dish.confidence < 0.75;
    final isMostlyMissing = missingFrac > 0.40 ||
        displayTranslation.isEmpty ||
        rawTranslation.contains('Await for translation');
    final showMaskBtn =
        isLowConf || isMostlyMissing || widget.alwaysShowMaskButton;
    final romaji = kanaToRomaji(
      transObj?.components
              .map((c) => c.reading)
              .where((r) => r.isNotEmpty)
              .join(' ') ??
          '',
    );
    final cues = transObj?.ingredientCues ?? const <String>[];
    final desc = transObj?.description?.trim() ?? '';
    final isDescOpen = _expandedDescIds.contains(dish.id);
    final isMasking = _maskingDishId == dish.id;

    return GestureDetector(
      key: cardKey,
      onTap: () => widget.onSelectDish(dish.id),
      child: Container(
        margin: const EdgeInsets.only(bottom: 6),
        decoration: BoxDecoration(
          color: isSelected
              ? const Color(0xFF1E293B)
              : const Color(0xFF162033),
          borderRadius: BorderRadius.circular(10),
          border: Border.all(
            color: isSelected ? accent.withValues(alpha: 0.85) : Colors.white12,
          ),
        ),
        child: ClipRRect(
          borderRadius: BorderRadius.circular(9),
          child: Container(
            padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 7),
            decoration: BoxDecoration(
              border: Border(left: BorderSide(color: accent, width: 4)),
            ),
            child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          mainAxisSize: MainAxisSize.min,
          children: [
            // Top micro row: badge + romaji + allergen cues + Mask/Fix + Order
            Row(
              children: [
                if (widget.colorblindMode && slot != null)
                  Container(
                    margin: const EdgeInsets.only(right: 6),
                    padding: const EdgeInsets.symmetric(
                      horizontal: 5,
                      vertical: 1,
                    ),
                    decoration: BoxDecoration(
                      color: accent,
                      borderRadius: BorderRadius.circular(5),
                    ),
                    child: Text(
                      '${slot + 1}',
                      style: const TextStyle(
                        color: Colors.black,
                        fontSize: 10,
                        fontWeight: FontWeight.w900,
                      ),
                    ),
                  ),
                if (romaji.isNotEmpty)
                  Flexible(
                    child: Text(
                      romaji,
                      style: const TextStyle(
                        color: Colors.white54,
                        fontSize: 10,
                        fontStyle: FontStyle.italic,
                      ),
                      overflow: TextOverflow.ellipsis,
                    ),
                  ),
                if (cues.isNotEmpty) ...[
                  const SizedBox(width: 6),
                  for (final cue in cues.take(2))
                    Container(
                      margin: const EdgeInsets.only(right: 4),
                      padding: const EdgeInsets.symmetric(
                        horizontal: 5,
                        vertical: 1,
                      ),
                      decoration: BoxDecoration(
                        color: Colors.white10,
                        borderRadius: BorderRadius.circular(4),
                      ),
                      child: Text(
                        cue,
                        style: const TextStyle(
                          color: Colors.white70,
                          fontSize: 9,
                        ),
                      ),
                    ),
                ],
                const Spacer(),
                if (showMaskBtn)
                  InkWell(
                    key: Key('mask_btn_${dish.id}'),
                    onTap: () => isMasking
                        ? setState(() => _maskingDishId = null)
                        : _openMaskTray(dish),
                    child: Container(
                      margin: const EdgeInsets.only(right: 6),
                      padding: const EdgeInsets.symmetric(
                        horizontal: 6,
                        vertical: 2,
                      ),
                      decoration: BoxDecoration(
                        color: isLowConf
                            ? const Color(0xFF78350F)
                            : Colors.white12,
                        borderRadius: BorderRadius.circular(6),
                      ),
                      child: Text(
                        isLowConf ? '⚠ Fix' : '✎ Fix',
                        style: TextStyle(
                          color: isLowConf
                              ? const Color(0xFFFDE68A)
                              : Colors.white70,
                          fontSize: 10,
                          fontWeight: FontWeight.w700,
                        ),
                      ),
                    ),
                  ),
                InkWell(
                  key: Key('google_search_btn_${dish.id}'),
                  onTap: () => _openGoogleSearch(
                    dish.japanese,
                    targetLanguage: widget.targetLanguage,
                    isAlcohol: cues.contains('alcohol'),
                  ),
                  child: Tooltip(
                    message: 'Search on Google',
                    child: Container(
                      margin: const EdgeInsets.only(right: 6),
                      padding: const EdgeInsets.symmetric(
                        horizontal: 6,
                        vertical: 2,
                      ),
                      decoration: BoxDecoration(
                        color: const Color(0xFF1E3A5F),
                        borderRadius: BorderRadius.circular(6),
                      ),
                      child: const Row(
                        mainAxisSize: MainAxisSize.min,
                        children: [
                          Icon(
                            Icons.search,
                            size: 11,
                            color: Color(0xFF93C5FD),
                          ),
                          SizedBox(width: 2),
                          Text(
                            'Google',
                            style: TextStyle(
                              color: Color(0xFF93C5FD),
                              fontSize: 10,
                              fontWeight: FontWeight.w700,
                            ),
                          ),
                        ],
                      ),
                    ),
                  ),
                ),
                InkWell(
                  key: Key('add_order_btn_${dish.id}'),
                  onTap: () => widget.onOpenOrderForDish(dish),
                  child: Container(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 7,
                      vertical: 2,
                    ),
                    decoration: BoxDecoration(
                      color: const Color(0xFF065F46),
                      borderRadius: BorderRadius.circular(6),
                    ),
                    child: const Text(
                      '+ Order',
                      style: TextStyle(
                        color: Colors.white,
                        fontSize: 10,
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                  ),
                ),
              ],
            ),
            const SizedBox(height: 3),
            // Main compact line: Japanese | Translation (+ optional (i) button)
            Row(
              crossAxisAlignment: CrossAxisAlignment.center,
              children: [
                Expanded(
                  child: Wrap(
                    crossAxisAlignment: WrapCrossAlignment.center,
                    spacing: 6,
                    runSpacing: 2,
                    children: [
                      SelectionArea(
                        child: Text(
                          dish.japanese,
                          style: const TextStyle(
                            color: Colors.white,
                            fontSize: 14,
                            fontWeight: FontWeight.w700,
                          ),
                        ),
                      ),
                      if (displayTranslation.isNotEmpty) ...[
                        const Text(
                          '|',
                          style: TextStyle(color: Colors.white30, fontSize: 13),
                        ),
                        Text(
                          displayTranslation,
                          style: const TextStyle(
                            color: Color(0xFF34D399),
                            fontSize: 13,
                            fontWeight: FontWeight.w600,
                          ),
                        ),
                      ],
                    ],
                  ),
                ),
                if (desc.isNotEmpty)
                  IconButton(
                    visualDensity: VisualDensity.compact,
                    padding: EdgeInsets.zero,
                    constraints: const BoxConstraints(
                      minWidth: 26,
                      minHeight: 26,
                    ),
                    onPressed: () => setState(() {
                      if (isDescOpen) {
                        _expandedDescIds.remove(dish.id);
                      } else {
                        _expandedDescIds.add(dish.id);
                      }
                    }),
                    icon: Icon(
                      isDescOpen ? Icons.info : Icons.info_outline,
                      size: 16,
                      color: Colors.white60,
                    ),
                  ),
              ],
            ),
            if (isDescOpen && desc.isNotEmpty)
              Padding(
                padding: const EdgeInsets.only(top: 4),
                child: Text(
                  desc,
                  style: const TextStyle(color: Colors.white70, fontSize: 11),
                ),
              ),
            if (isMostlyMissing && !_appleOverrides.containsKey(dish.id))
              Padding(
                padding: const EdgeInsets.only(top: 4),
                child: OutlinedButton.icon(
                  style: OutlinedButton.styleFrom(
                    foregroundColor: Colors.white70,
                    side: const BorderSide(color: Colors.white24),
                    padding: const EdgeInsets.symmetric(
                      horizontal: 8,
                      vertical: 2,
                    ),
                    minimumSize: const Size(0, 26),
                  ),
                  onPressed: _appleLoadingIds.contains(dish.id)
                      ? null
                      : () => _triggerAppleTranslate(dish),
                  icon: const Icon(Icons.translate, size: 13),
                  label: Text(
                    _appleLoadingIds.contains(dish.id)
                        ? 'Translating...'
                        : 'Not in dict — Use Apple Translation',
                    style: const TextStyle(fontSize: 10),
                  ),
                ),
              ),
            if (isMasking) _buildMaskTray(dish),
          ],
        ),
          ),
        ),
      ),
    );
  }

  Widget _buildMaskTray(SplitDishBox dish) {
    final pattern = _currentMaskPattern();
    return Container(
      margin: const EdgeInsets.only(top: 6),
      padding: const EdgeInsets.all(8),
      decoration: BoxDecoration(
        color: const Color(0xFF0B1220),
        borderRadius: BorderRadius.circular(8),
        border: Border.all(color: Colors.amberAccent.withValues(alpha: 0.45)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const Text(
            'Tap misread char: normal → ？ (wildcard) → deleted',
            style: TextStyle(color: Colors.white60, fontSize: 10),
          ),
          const SizedBox(height: 6),
          Wrap(
            spacing: 4,
            runSpacing: 4,
            children: [
              for (var i = 0; i < _maskChars.length; i++)
                InkWell(
                  onTap: () => _cycleMaskChar(i),
                  child: Container(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 7,
                      vertical: 4,
                    ),
                    decoration: BoxDecoration(
                      color: _maskStates[i] == 1
                          ? const Color(0xFFD97706)
                          : (_maskStates[i] == 2
                              ? const Color(0xFF7F1D1D)
                              : Colors.white12),
                      borderRadius: BorderRadius.circular(6),
                    ),
                    child: Text(
                      _maskStates[i] == 1 ? '？' : _maskChars[i],
                      style: TextStyle(
                        color: Colors.white,
                        fontSize: 13,
                        fontWeight: FontWeight.w700,
                        decoration: _maskStates[i] == 2
                            ? TextDecoration.lineThrough
                            : null,
                      ),
                    ),
                  ),
                ),
            ],
          ),
          if (_maskSearching)
            const Padding(
              padding: EdgeInsets.only(top: 6),
              child: Text(
                'Searching offline dictionary...',
                style: TextStyle(color: Colors.white54, fontSize: 10),
              ),
            )
          else if (_maskMatches.isNotEmpty)
            Padding(
              padding: const EdgeInsets.only(top: 6),
              child: Wrap(
                spacing: 6,
                runSpacing: 4,
                children: [
                  for (final m in _maskMatches)
                    ActionChip(
                      label: Text(
                        '${m['jp']} → ${m['translation']}',
                        style: const TextStyle(fontSize: 11),
                      ),
                      onPressed: () {
                        widget.onApplyMaskResult(
                          dish,
                          m['jp'] ?? pattern,
                          m['translation'],
                        );
                        setState(() => _maskingDishId = null);
                      },
                    ),
                ],
              ),
            ),
          const SizedBox(height: 6),
          Row(
            children: [
              Text(
                'Pattern: $pattern',
                style: const TextStyle(color: Colors.amberAccent, fontSize: 11),
              ),
              const Spacer(),
              TextButton(
                onPressed: () {
                  // Apply edited pattern and clear stale pre-mask translation!
                  widget.onApplyMaskResult(dish, pattern, '');
                  setState(() => _maskingDishId = null);
                },
                child: const Text('Done', style: TextStyle(fontSize: 11)),
              ),
            ],
          ),
        ],
      ),
    );
  }
}
