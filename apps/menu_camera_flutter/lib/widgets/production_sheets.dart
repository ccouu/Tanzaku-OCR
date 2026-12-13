/// Production Tanzaku OCR modal sheets & Show Waiter full-screen view:
/// - OrderEntry model (with +10%-padded source crop rect for Show Waiter photo)
/// - CurrencySelectorSheet (8 currencies + tiny cached-rate timestamp)
/// - DishOrderSheet (finalized JP + combined translation, Tap Price Tag, Merge Box, editable ¥)
/// - OrderTrackerSheet (editable qty/price, +10% tax, manual add, Show Waiter launch)
/// - ShowWaiterScreen (polite Japanese header + large JP + qty + +10% padded menu crop image)
/// - ReportIssueSheet (pre-filled item + reason chips + note)
library;

import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:material_ui/material_ui.dart';

import '../models/contracts.dart';
import '../pipeline/currency_service.dart';
import '../pipeline/price_split_postprocess.dart';

/// Compute a +10% padded bounding rectangle (clamped to [imageSize]) around [polygon].
Rect computePaddedCropRect(
  List<List<double>> polygon,
  Size imageSize, {
  double padFraction = 0.10,
}) {
  if (polygon.isEmpty || imageSize.width <= 0 || imageSize.height <= 0) {
    return Rect.zero;
  }
  var minX = polygon.first[0];
  var maxX = polygon.first[0];
  var minY = polygon.first[1];
  var maxY = polygon.first[1];
  for (final pt in polygon) {
    if (pt[0] < minX) minX = pt[0];
    if (pt[0] > maxX) maxX = pt[0];
    if (pt[1] < minY) minY = pt[1];
    if (pt[1] > maxY) maxY = pt[1];
  }
  final w = math.max(1.0, maxX - minX);
  final h = math.max(1.0, maxY - minY);
  final padX = w * padFraction;
  final padY = h * padFraction;
  final left = (minX - padX).clamp(0.0, imageSize.width);
  final top = (minY - padY).clamp(0.0, imageSize.height);
  final right = (maxX + padX).clamp(left + 1.0, imageSize.width);
  final bottom = (maxY + padY).clamp(top + 1.0, imageSize.height);
  return Rect.fromLTRB(left, top, right, bottom);
}

class SavedMenuRecord {
  SavedMenuRecord({
    required this.id,
    required this.capturedAt,
    required this.imageBytes,
    required this.imageSize,
    required this.run,
    required this.dishes,
    required this.prices,
  });

  final String id;
  final DateTime capturedAt;
  final Uint8List imageBytes;
  final Size imageSize;
  final PageRun run;
  List<SplitDishBox> dishes;
  List<SplitPriceBox> prices;
}

String formatRelativeTime(DateTime capturedAt, {DateTime? now}) {
  final diff = (now ?? DateTime.now()).difference(capturedAt);
  if (diff.inSeconds < 60) {
    final s = math.max(1, diff.inSeconds);
    return 'taken ${s}s ago';
  }
  if (diff.inMinutes < 60) {
    return 'taken ${diff.inMinutes}m ago';
  }
  if (diff.inHours < 24) {
    return 'taken ${diff.inHours}h ago';
  }
  return 'taken ${diff.inDays}d ago';
}

class SavedMenusSheet extends StatefulWidget {
  const SavedMenusSheet({
    super.key,
    required this.menus,
    required this.activeMenuId,
    required this.onSelectMenu,
    required this.onDeleteMenu,
  });

  final List<SavedMenuRecord> menus;
  final String? activeMenuId;
  final ValueChanged<SavedMenuRecord> onSelectMenu;
  final ValueChanged<String> onDeleteMenu;

  @override
  State<SavedMenusSheet> createState() => _SavedMenusSheetState();
}

class _SavedMenusSheetState extends State<SavedMenusSheet> {
  @override
  Widget build(BuildContext context) {
    return SafeArea(
      child: Padding(
        padding: const EdgeInsets.fromLTRB(16, 14, 16, 16),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                Text(
                  '🗂 Saved Menus (${widget.menus.length})',
                  style: const TextStyle(
                    fontSize: 17,
                    fontWeight: FontWeight.w700,
                  ),
                ),
                const Spacer(),
                IconButton(
                  onPressed: () => Navigator.of(context).pop(),
                  icon: const Icon(Icons.close, size: 20),
                ),
              ],
            ),
            if (widget.menus.isEmpty)
              const Padding(
                padding: EdgeInsets.symmetric(vertical: 28),
                child: Center(
                  child: Text(
                    'No saved menus yet. Capture or import a menu to cache it here.',
                    style: TextStyle(color: Colors.black54, fontSize: 13),
                  ),
                ),
              )
            else
              ConstrainedBox(
                constraints: const BoxConstraints(maxHeight: 340),
                child: ListView.separated(
                  shrinkWrap: true,
                  itemCount: widget.menus.length,
                  separatorBuilder: (_, _) => const Divider(height: 1),
                  itemBuilder: (_, idx) {
                    final m = widget.menus[idx];
                    final isCurrent = m.id == widget.activeMenuId;
                    return ListTile(
                      key: Key('saved_menu_tile_${m.id}'),
                      contentPadding: const EdgeInsets.symmetric(vertical: 4),
                      leading: ClipRRect(
                        borderRadius: BorderRadius.circular(6),
                        child: Image.memory(
                          m.imageBytes,
                          width: 48,
                          height: 48,
                          fit: BoxFit.cover,
                        ),
                      ),
                      title: Text(
                        '${m.dishes.length} dishes • ${m.prices.length} prices${isCurrent ? ' (Active)' : ''}',
                        style: const TextStyle(
                          fontWeight: FontWeight.w700,
                          fontSize: 13,
                        ),
                      ),
                      subtitle: Text(
                        formatRelativeTime(m.capturedAt),
                        style: const TextStyle(
                          fontSize: 12,
                          color: Colors.black54,
                        ),
                      ),
                      trailing: IconButton(
                        key: Key('delete_saved_menu_${m.id}'),
                        icon: const Icon(
                          Icons.delete_outline,
                          color: Colors.redAccent,
                        ),
                        tooltip: 'Delete saved menu',
                        onPressed: () {
                          widget.onDeleteMenu(m.id);
                          setState(() {});
                        },
                      ),
                      onTap: () {
                        Navigator.of(context).pop();
                        widget.onSelectMenu(m);
                      },
                    );
                  },
                ),
              ),
          ],
        ),
      ),
    );
  }
}

class OrderEntry {
  OrderEntry({
    required this.id,
    required this.japanese,
    required this.translation,
    required this.unitPriceJpy,
    this.quantity = 1,
    this.paddedCropRect,
    this.menuImageBytes,
    this.isVertical = false,
  });

  final String id;
  String japanese;
  String translation;
  int unitPriceJpy;
  int quantity;
  Rect? paddedCropRect;
  Uint8List? menuImageBytes;
  bool isVertical;
}

class CurrencySelectorSheet extends StatefulWidget {
  const CurrencySelectorSheet({
    super.key,
    required this.selectedCurrency,
    required this.currencyService,
    required this.onSelect,
    required this.onRefreshRates,
  });

  final String selectedCurrency;
  final CurrencyRateService currencyService;
  final ValueChanged<String> onSelect;
  final Future<void> Function() onRefreshRates;

  @override
  State<CurrencySelectorSheet> createState() => _CurrencySelectorSheetState();
}

class _CurrencySelectorSheetState extends State<CurrencySelectorSheet> {
  bool _refreshing = false;

  Future<void> _refresh() async {
    if (_refreshing) return;
    setState(() => _refreshing = true);
    try {
      await widget.onRefreshRates();
    } finally {
      if (mounted) setState(() => _refreshing = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    return SafeArea(
      child: Padding(
        padding: const EdgeInsets.fromLTRB(18, 14, 18, 16),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                const Text(
                  'Preferred Currency',
                  style: TextStyle(fontSize: 17, fontWeight: FontWeight.w700),
                ),
                const Spacer(),
                TextButton.icon(
                  onPressed: _refreshing ? null : _refresh,
                  icon: const Icon(Icons.refresh, size: 16),
                  label: Text(_refreshing ? 'Updating...' : 'Refresh'),
                ),
              ],
            ),
            Text(
              'Cached FX: ${widget.currencyService.updatedLabel} • Estimates only (see T&C)',
              style: const TextStyle(fontSize: 11, color: Colors.black54),
            ),
            const SizedBox(height: 10),
            Wrap(
              spacing: 8,
              runSpacing: 8,
              children: [
                for (final spec in kSupportedCurrencies)
                  ChoiceChip(
                    key: Key('currency_chip_${spec.code}'),
                    selected: spec.code == widget.selectedCurrency,
                    label: Text(spec.label),
                    onSelected: (_) {
                      widget.onSelect(spec.code);
                      Navigator.of(context).pop();
                    },
                  ),
              ],
            ),
          ],
        ),
      ),
    );
  }
}

class DishOrderSheet extends StatefulWidget {
  const DishOrderSheet({
    super.key,
    required this.dish,
    required this.currency,
    required this.currencyService,
    required this.initialPriceJpy,
    required this.detectedPriceTagText,
    required this.onRequestTapPriceTag,
    required this.onRequestMergeBox,
    required this.onConfirmAdd,
  });

  final SplitDishBox dish;
  final String currency;
  final CurrencyRateService currencyService;
  final int? initialPriceJpy;
  final String? detectedPriceTagText;
  final VoidCallback onRequestTapPriceTag;
  final VoidCallback onRequestMergeBox;
  final void Function(int priceJpy, int qty) onConfirmAdd;

  @override
  State<DishOrderSheet> createState() => _DishOrderSheetState();
}

class _DishOrderSheetState extends State<DishOrderSheet> {
  late final TextEditingController _priceCtrl;
  int _qty = 1;

  @override
  void initState() {
    super.initState();
    _priceCtrl = TextEditingController(
      text: widget.initialPriceJpy != null && widget.initialPriceJpy! > 0
          ? '${widget.initialPriceJpy}'
          : '',
    );
  }

  @override
  void dispose() {
    _priceCtrl.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final parsed = int.tryParse(_priceCtrl.text.trim()) ?? 0;
    final converted = parsed > 0 && widget.currency != 'JPY'
        ? widget.currencyService.formatJpy(parsed, widget.currency)
        : null;

    return SafeArea(
      child: Padding(
        padding: EdgeInsets.fromLTRB(
          18,
          14,
          18,
          MediaQuery.of(context).viewInsets.bottom + 16,
        ),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                const Text(
                  'Add to Order',
                  style: TextStyle(fontSize: 17, fontWeight: FontWeight.w700),
                ),
                const Spacer(),
                IconButton(
                  onPressed: () => Navigator.of(context).pop(),
                  icon: const Icon(Icons.close, size: 20),
                ),
              ],
            ),
            // Finalized Japanese + combined translation preview
            Container(
              width: double.infinity,
              padding: const EdgeInsets.all(10),
              decoration: BoxDecoration(
                color: const Color(0xFFF8FAFC),
                borderRadius: BorderRadius.circular(10),
                border: Border.all(color: const Color(0xFFE2E8F0)),
              ),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Row(
                    children: [
                      Expanded(
                        child: Text(
                          widget.dish.japanese,
                          style: const TextStyle(
                            fontSize: 16,
                            fontWeight: FontWeight.w700,
                          ),
                        ),
                      ),
                      if (widget.dish.mergedIds.length > 1)
                        Container(
                          padding: const EdgeInsets.symmetric(
                            horizontal: 6,
                            vertical: 2,
                          ),
                          decoration: BoxDecoration(
                            color: const Color(0xFFDBEAFE),
                            borderRadius: BorderRadius.circular(6),
                          ),
                          child: Text(
                            'Merged ×${widget.dish.mergedIds.length}',
                            style: const TextStyle(
                              fontSize: 10,
                              fontWeight: FontWeight.w700,
                              color: Color(0xFF1D4ED8),
                            ),
                          ),
                        ),
                    ],
                  ),
                  if (widget.dish.translation.isNotEmpty) ...[
                    const SizedBox(height: 3),
                    Text(
                      widget.dish.translation,
                      style: const TextStyle(
                        fontSize: 13,
                        color: Color(0xFF0F766E),
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                  ],
                ],
              ),
            ),
            const SizedBox(height: 10),
            Row(
              children: [
                Expanded(
                  child: OutlinedButton.icon(
                    key: const Key('order_tap_price_btn'),
                    onPressed: () {
                      Navigator.of(context).pop();
                      widget.onRequestTapPriceTag();
                    },
                    icon: const Icon(Icons.gps_fixed, size: 16),
                    label: const Text(
                      'Tap Price Tag',
                      style: TextStyle(fontSize: 12),
                    ),
                  ),
                ),
                const SizedBox(width: 8),
                Expanded(
                  child: OutlinedButton.icon(
                    key: const Key('order_merge_box_btn'),
                    onPressed: () {
                      Navigator.of(context).pop();
                      widget.onRequestMergeBox();
                    },
                    icon: const Icon(Icons.add_box_outlined, size: 16),
                    label: const Text(
                      'Merge Another Box',
                      style: TextStyle(fontSize: 12),
                    ),
                  ),
                ),
              ],
            ),
            const SizedBox(height: 10),
            if (widget.detectedPriceTagText != null &&
                widget.detectedPriceTagText!.isNotEmpty)
              Padding(
                padding: const EdgeInsets.only(bottom: 6),
                child: Text(
                  'Detected price tag: ${widget.detectedPriceTagText} (please double-check)',
                  style: const TextStyle(
                    fontSize: 12,
                    fontWeight: FontWeight.w600,
                    color: Color(0xFFB45309),
                  ),
                ),
              ),
            Row(
              children: [
                Expanded(
                  child: TextField(
                    key: const Key('order_price_input'),
                    controller: _priceCtrl,
                    keyboardType: TextInputType.number,
                    onChanged: (_) => setState(() {}),
                    decoration: InputDecoration(
                      labelText: 'Price (JPY ¥)',
                      prefixText: '¥ ',
                      helperText: converted != null ? '≈ $converted' : null,
                      border: const OutlineInputBorder(),
                      isDense: true,
                    ),
                  ),
                ),
                const SizedBox(width: 10),
                Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    IconButton(
                      onPressed: _qty > 1 ? () => setState(() => _qty--) : null,
                      icon: const Icon(Icons.remove_circle_outline),
                    ),
                    Text(
                      '$_qty',
                      style: const TextStyle(
                        fontSize: 16,
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                    IconButton(
                      onPressed: () => setState(() => _qty++),
                      icon: const Icon(Icons.add_circle_outline),
                    ),
                  ],
                ),
              ],
            ),
            const SizedBox(height: 12),
            SizedBox(
              width: double.infinity,
              child: FilledButton.icon(
                key: const Key('order_confirm_add_btn'),
                onPressed: () {
                  final val = int.tryParse(_priceCtrl.text.trim()) ?? 0;
                  widget.onConfirmAdd(val, _qty);
                  Navigator.of(context).pop();
                },
                icon: const Icon(Icons.add_shopping_cart),
                label: const Text('Add to Order'),
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class OrderTrackerSheet extends StatefulWidget {
  const OrderTrackerSheet({
    super.key,
    required this.entries,
    required this.currency,
    required this.currencyService,
    required this.onChanged,
    required this.onOpenShowWaiter,
  });

  final List<OrderEntry> entries;
  final String currency;
  final CurrencyRateService currencyService;
  final VoidCallback onChanged;
  final VoidCallback onOpenShowWaiter;

  @override
  State<OrderTrackerSheet> createState() => _OrderTrackerSheetState();
}

class _OrderTrackerSheetState extends State<OrderTrackerSheet> {
  bool _includeTax = false;

  void _addManualItem() {
    final nameCtrl = TextEditingController();
    final priceCtrl = TextEditingController();
    showDialog<void>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Text('Add Manual Item'),
        content: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            TextField(
              controller: nameCtrl,
              decoration: const InputDecoration(
                labelText: 'Dish name (JP or English)',
              ),
            ),
            const SizedBox(height: 8),
            TextField(
              controller: priceCtrl,
              keyboardType: TextInputType.number,
              decoration: const InputDecoration(
                labelText: 'Price (JPY ¥)',
                prefixText: '¥ ',
              ),
            ),
          ],
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.of(ctx).pop(),
            child: const Text('Cancel'),
          ),
          FilledButton(
            onPressed: () {
              final name = nameCtrl.text.trim();
              final price = int.tryParse(priceCtrl.text.trim()) ?? 0;
              if (name.isNotEmpty) {
                setState(() {
                  widget.entries.add(OrderEntry(
                    id: 'manual_${DateTime.now().millisecondsSinceEpoch}',
                    japanese: name,
                    translation: '',
                    unitPriceJpy: price,
                  ));
                });
                widget.onChanged();
              }
              Navigator.of(ctx).pop();
            },
            child: const Text('Add'),
          ),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final subtotal = widget.entries.fold<int>(
      0,
      (sum, e) => sum + e.unitPriceJpy * e.quantity,
    );
    final totalJpy = _includeTax ? (subtotal * 1.10).round() : subtotal;
    final converted = widget.currency != 'JPY'
        ? widget.currencyService.formatJpy(totalJpy, widget.currency)
        : null;

    return SafeArea(
      child: Padding(
        padding: const EdgeInsets.fromLTRB(16, 14, 16, 16),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Row(
              children: [
                const Text(
                  '🧾 Order & Spending',
                  style: TextStyle(fontSize: 17, fontWeight: FontWeight.w700),
                ),
                const Spacer(),
                TextButton.icon(
                  onPressed: _addManualItem,
                  icon: const Icon(Icons.add, size: 16),
                  label: const Text('Manual'),
                ),
                if (widget.entries.isNotEmpty)
                  TextButton(
                    onPressed: () {
                      setState(() => widget.entries.clear());
                      widget.onChanged();
                    },
                    child: const Text(
                      'Clear',
                      style: TextStyle(color: Colors.redAccent),
                    ),
                  ),
              ],
            ),
            if (widget.entries.isEmpty)
              const Padding(
                padding: EdgeInsets.symmetric(vertical: 28),
                child: Text(
                  'No items yet. Tap "+ Order" on any dish card to start tracking.',
                  style: TextStyle(color: Colors.black54, fontSize: 13),
                ),
              )
            else
              ConstrainedBox(
                constraints: const BoxConstraints(maxHeight: 280),
                child: ListView.separated(
                  shrinkWrap: true,
                  itemCount: widget.entries.length,
                  separatorBuilder: (_, _) => const Divider(height: 1),
                  itemBuilder: (_, idx) {
                    final e = widget.entries[idx];
                    return ListTile(
                      dense: true,
                      contentPadding: EdgeInsets.zero,
                      title: Text(
                        e.japanese,
                        style: const TextStyle(fontWeight: FontWeight.w700),
                      ),
                      subtitle: Text(
                        '${e.translation.isNotEmpty ? '${e.translation} • ' : ''}¥${e.unitPriceJpy}',
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                      ),
                      trailing: Row(
                        mainAxisSize: MainAxisSize.min,
                        children: [
                          IconButton(
                            visualDensity: VisualDensity.compact,
                            icon: const Icon(Icons.remove_circle_outline, size: 18),
                            onPressed: () {
                              setState(() {
                                if (e.quantity > 1) {
                                  e.quantity--;
                                } else {
                                  widget.entries.removeAt(idx);
                                }
                              });
                              widget.onChanged();
                            },
                          ),
                          Text(
                            '${e.quantity}',
                            style: const TextStyle(fontWeight: FontWeight.w700),
                          ),
                          IconButton(
                            visualDensity: VisualDensity.compact,
                            icon: const Icon(Icons.add_circle_outline, size: 18),
                            onPressed: () {
                              setState(() => e.quantity++);
                              widget.onChanged();
                            },
                          ),
                        ],
                      ),
                    );
                  },
                ),
              ),
            const Divider(),
            Row(
              children: [
                FilterChip(
                  label: const Text('+10% Tax'),
                  selected: _includeTax,
                  onSelected: (v) => setState(() => _includeTax = v),
                ),
                const Spacer(),
                Column(
                  crossAxisAlignment: CrossAxisAlignment.end,
                  children: [
                    Text(
                      'Total: ¥$totalJpy',
                      style: const TextStyle(
                        fontSize: 17,
                        fontWeight: FontWeight.w800,
                      ),
                    ),
                    if (converted != null)
                      Text(
                        '≈ $converted (${widget.currencyService.updatedLabel})',
                        style: const TextStyle(
                          fontSize: 11,
                          color: Colors.black54,
                        ),
                      ),
                  ],
                ),
              ],
            ),
            const SizedBox(height: 10),
            SizedBox(
              width: double.infinity,
              child: FilledButton.icon(
                key: const Key('show_waiter_btn'),
                onPressed: widget.entries.isEmpty
                    ? null
                    : () {
                        Navigator.of(context).pop();
                        widget.onOpenShowWaiter();
                      },
                icon: const Icon(Icons.record_voice_over),
                label: const Text('🙋 Show Waiter (店員さんに見せる)'),
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class ShowWaiterScreen extends StatefulWidget {
  const ShowWaiterScreen({
    super.key,
    required this.entries,
    this.fallbackSourceImage,
  });

  final List<OrderEntry> entries;
  final ui.Image? fallbackSourceImage;

  @override
  State<ShowWaiterScreen> createState() => _ShowWaiterScreenState();
}

class _ShowWaiterScreenState extends State<ShowWaiterScreen> {
  final Map<Uint8List, ui.Image> _decodedByBytes = {};

  @override
  void initState() {
    super.initState();
    _decodeAllUniqueMenuImages();
  }

  Future<void> _decodeAllUniqueMenuImages() async {
    final seen = <Uint8List>{};
    for (final e in widget.entries) {
      final bytes = e.menuImageBytes;
      if (bytes == null || !seen.add(bytes)) continue;
      try {
        final codec = await ui.instantiateImageCodec(bytes);
        final frame = await codec.getNextFrame();
        codec.dispose();
        if (!mounted) {
          frame.image.dispose();
          return;
        }
        setState(() {
          _decodedByBytes[bytes] = frame.image;
        });
      } catch (_) {}
    }
  }

  @override
  void dispose() {
    for (final img in _decodedByBytes.values) {
      img.dispose();
    }
    _decodedByBytes.clear();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: Colors.white,
      appBar: AppBar(
        title: const Text('Show Waiter'),
        backgroundColor: Colors.white,
        foregroundColor: Colors.black87,
        elevation: 0,
      ),
      body: ListView(
        padding: const EdgeInsets.fromLTRB(20, 8, 20, 28),
        children: [
          Container(
            padding: const EdgeInsets.all(14),
            decoration: BoxDecoration(
              color: const Color(0xFFF0FDF4),
              borderRadius: BorderRadius.circular(14),
              border: Border.all(color: const Color(0xFFBBF7D0)),
            ),
            child: const Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  'すみません、こちらをお願いします。',
                  style: TextStyle(
                    fontSize: 22,
                    fontWeight: FontWeight.w800,
                    color: Color(0xFF065F46),
                  ),
                ),
                SizedBox(height: 4),
                Text(
                  '※文字がメニューと異なる場合は、下の写真をご確認ください。',
                  style: TextStyle(
                    fontSize: 13,
                    color: Color(0xFF047857),
                  ),
                ),
              ],
            ),
          ),
          const SizedBox(height: 16),
          for (final e in widget.entries) ...[
            Builder(
              builder: (_) {
                final srcImg = (e.menuImageBytes != null
                        ? _decodedByBytes[e.menuImageBytes!]
                        : null) ??
                    widget.fallbackSourceImage;
                final rect = e.paddedCropRect;
                final rotateVertical = e.isVertical ||
                    (rect != null && rect.height > rect.width * 1.15);
                return Container(
                  margin: const EdgeInsets.only(bottom: 14),
                  padding: const EdgeInsets.all(14),
                  decoration: BoxDecoration(
                    color: const Color(0xFFF8FAFC),
                    borderRadius: BorderRadius.circular(14),
                    border: Border.all(color: const Color(0xFFE2E8F0)),
                  ),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Row(
                        crossAxisAlignment: CrossAxisAlignment.baseline,
                        textBaseline: TextBaseline.alphabetic,
                        children: [
                          Expanded(
                            child: Text(
                              e.japanese,
                              style: const TextStyle(
                                fontSize: 26,
                                fontWeight: FontWeight.w800,
                                color: Colors.black,
                              ),
                            ),
                          ),
                          const SizedBox(width: 12),
                          Container(
                            padding: const EdgeInsets.symmetric(
                              horizontal: 12,
                              vertical: 4,
                            ),
                            decoration: BoxDecoration(
                              color: const Color(0xFF0F172A),
                              borderRadius: BorderRadius.circular(10),
                            ),
                            child: Text(
                              '× ${e.quantity}',
                              style: const TextStyle(
                                fontSize: 22,
                                fontWeight: FontWeight.w800,
                                color: Colors.white,
                              ),
                            ),
                          ),
                        ],
                      ),
                      if (e.translation.isNotEmpty)
                        Padding(
                          padding: const EdgeInsets.only(top: 2),
                          child: Text(
                            e.translation,
                            style: const TextStyle(
                              fontSize: 12,
                              color: Colors.black54,
                            ),
                          ),
                        ),
                      if (srcImg != null && rect != null && !rect.isEmpty) ...[
                        const SizedBox(height: 10),
                        ClipRRect(
                          borderRadius: BorderRadius.circular(8),
                          child: Container(
                            color: Colors.black12,
                            height: 104,
                            width: double.infinity,
                            child: CustomPaint(
                              painter: _CroppedMenuImagePainter(
                                image: srcImg,
                                srcRect: rect,
                                rotateVertical90: rotateVertical,
                              ),
                            ),
                          ),
                        ),
                      ],
                    ],
                  ),
                );
              },
            ),
          ],
        ],
      ),
    );
  }
}

class _CroppedMenuImagePainter extends CustomPainter {
  const _CroppedMenuImagePainter({
    required this.image,
    required this.srcRect,
    this.rotateVertical90 = false,
  });

  final ui.Image image;
  final Rect srcRect;
  final bool rotateVertical90;

  @override
  void paint(Canvas canvas, Size size) {
    if (rotateVertical90) {
      // Rotate vertical menu strip -90 deg so top-to-bottom reads left-to-right
      // and fills the full horizontal card width.
      final rotatedSrcSize = Size(srcRect.height, srcRect.width);
      final fitted = applyBoxFit(BoxFit.contain, rotatedSrcSize, size);
      final drawW = fitted.destination.width;
      final drawH = fitted.destination.height;
      canvas.save();
      canvas.translate(size.width / 2, size.height / 2);
      canvas.rotate(-math.pi / 2);
      // In rotated local space, width is drawH and height is drawW
      final dst = Rect.fromCenter(
        center: Offset.zero,
        width: drawH,
        height: drawW,
      );
      canvas.drawImageRect(
        image,
        srcRect,
        dst,
        Paint()..filterQuality = FilterQuality.medium,
      );
      canvas.restore();
      return;
    }

    final fitted = applyBoxFit(BoxFit.contain, srcRect.size, size);
    final dst = Alignment.center.inscribe(
      fitted.destination,
      Offset.zero & size,
    );
    canvas.drawImageRect(
      image,
      srcRect,
      dst,
      Paint()..filterQuality = FilterQuality.medium,
    );
  }

  @override
  bool shouldRepaint(covariant _CroppedMenuImagePainter old) =>
      old.image != image ||
      old.srcRect != srcRect ||
      old.rotateVertical90 != rotateVertical90;
}

class ReportIssueSheet extends StatefulWidget {
  const ReportIssueSheet({
    super.key,
    this.initialDishJp,
    this.initialTranslation,
  });

  final String? initialDishJp;
  final String? initialTranslation;

  @override
  State<ReportIssueSheet> createState() => _ReportIssueSheetState();
}

class _ReportIssueSheetState extends State<ReportIssueSheet> {
  String _reason = 'Wrong Japanese OCR';
  final _noteCtrl = TextEditingController();

  static const _reasons = [
    'Wrong Japanese OCR',
    'Wrong Translation',
    'Missing Dish / Box',
    'Wrong Price Split',
  ];

  @override
  void dispose() {
    _noteCtrl.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return SafeArea(
      child: Padding(
        padding: EdgeInsets.fromLTRB(
          18,
          14,
          18,
          MediaQuery.of(context).viewInsets.bottom + 16,
        ),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            const Text(
              '⚑ Report Misread / Issue',
              style: TextStyle(fontSize: 17, fontWeight: FontWeight.w700),
            ),
            if (widget.initialDishJp != null &&
                widget.initialDishJp!.isNotEmpty)
              Padding(
                padding: const EdgeInsets.only(top: 6),
                child: Text(
                  'Item: ${widget.initialDishJp}${widget.initialTranslation != null && widget.initialTranslation!.isNotEmpty ? ' — ${widget.initialTranslation}' : ''}',
                  style: const TextStyle(fontSize: 12, color: Colors.black54),
                ),
              ),
            const SizedBox(height: 10),
            Wrap(
              spacing: 8,
              runSpacing: 6,
              children: [
                for (final r in _reasons)
                  ChoiceChip(
                    label: Text(r),
                    selected: _reason == r,
                    onSelected: (_) => setState(() => _reason = r),
                  ),
              ],
            ),
            const SizedBox(height: 10),
            TextField(
              controller: _noteCtrl,
              maxLines: 2,
              decoration: const InputDecoration(
                labelText: 'Optional correction or note',
                border: OutlineInputBorder(),
                isDense: true,
              ),
            ),
            const SizedBox(height: 12),
            SizedBox(
              width: double.infinity,
              child: FilledButton(
                onPressed: () {
                  Navigator.of(context).pop(true);
                },
                child: const Text('Submit Feedback'),
              ),
            ),
          ],
        ),
      ),
    );
  }
}
