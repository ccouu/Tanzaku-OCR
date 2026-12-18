/// Production Tanzaku OCR Capture & Interactive Menu Screen:
/// - Preview Mode: live camera + Live Spotlight (auto-freeze on tap/zoom) + Shutter + Import.
///   Zero continuous live inference on non-iOS / fake backends before Shutter.
/// - Result Mode: zero-drift InteractiveViewer (pinch-to-zoom) with high-contrast pearl-white
///   boxes, cyan scan line + first-detection cyan box shine wave, individual dashed gold price
///   boxes (>90% currency overwrite), translation overlay toggle, 40%-height slide-up panel with
///   5-color dynamic linking & Colorblind Okabe-Ito 1-5 badges, Character Masking, + Order
///   (Tap Price Tag, Merge Box, Auto-Pair, Show Waiter with +10%-padded menu crop).
library;

import 'dart:async';
import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:file_picker/file_picker.dart';
import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:material_ui/material_ui.dart';

import '../geometry/overlay_geometry.dart';
import '../models/contracts.dart';
import '../pipeline/currency_service.dart';
import '../pipeline/price_split_postprocess.dart';
import '../services/menu_backend.dart';
import '../services/settings_store.dart';
import '../services/webcam_capture.dart';
import '../widgets/production_sheets.dart';
import '../widgets/settings_sheet.dart';
import '../widgets/translation_panel.dart';
import 'detector_diagnostic_screen.dart';

class CaptureHomeScreen extends StatefulWidget {
  const CaptureHomeScreen({
    super.key,
    required this.backend,
    required this.settingsStore,
    this.webcamController,
  });

  final MenuBackend backend;
  final SettingsStore settingsStore;
  final WebcamController? webcamController;

  @override
  State<CaptureHomeScreen> createState() => _CaptureHomeScreenState();
}

class _CaptureHomeScreenState extends State<CaptureHomeScreen>
    with TickerProviderStateMixin {
  late final WebcamController _webcam;
  final CurrencyRateService _currencyService = CurrencyRateService();

  AppSettings _settings = AppSettings.defaults;
  AppSettings? _runSettings;
  String _backendBanner = 'Connecting to local Python reference backend...';
  String? _errorBanner;

  // Still-image / active job state
  Uint8List? _stillImageBytes;
  Size? _stillImageSize;
  ui.Image? _decodedUiImage;
  PageRun? _activeRun;
  String? _expectedRunId;
  bool _timingsExpanded = false;
  Timer? _pollTimer;
  StreamSubscription<PageRun>? _runSubscription;

  // Production UI state
  bool _overlayEnabled = defaultOverlayForLanguage('en');
  bool _panelOpen = false;
  String? _selectedDishId;
  Map<String, int> _visibleSlots = const {};
  List<SplitDishBox> _dishes = const [];
  List<SplitPriceBox> _prices = const [];
  String? _processedRunSignature;

  // Ordering & interactive pairing/merge state (persists across Retake & Saved Menus!)
  final List<OrderEntry> _orderEntries = [];
  final List<SavedMenuRecord> _savedMenus = [];
  final List<SavedOrderRecord> _savedOrders = [];
  final OrderHistoryStore _orderHistoryStore = OrderHistoryStore();
  String? _activeSavedMenuId;
  final TransformationController _viewerCtrl = TransformationController();
  SplitDishBox? _pendingPriceTapDish;
  SplitDishBox? _pendingMergeTargetDish;

  // Animations (scan line stops when terminal; shine wave is one-shot on first detection)
  late final AnimationController _scanAnimCtrl;
  late final AnimationController _shineAnimCtrl;
  bool _hasPlayedFirstShine = false;

  // Live Spotlight Mode state
  static const double _spotRoiX = 0.14;
  static const double _spotRoiY = 0.22;
  static const double _spotRoiW = 0.72;
  static const double _spotRoiH = 0.34;
  static const int _spotTargetCadenceMs = 50;
  bool _spotlightActive = false;
  bool _spotlightPaused = false;
  bool _spotlightLoopRunning = false;
  int _spotlightUiSession = 0;
  DateTime? _spotlightLastCardTimingAt;
  final ValueNotifier<_SpotlightOverlayState> _spotlightOverlayNotifier =
      ValueNotifier<_SpotlightOverlayState>(const _SpotlightOverlayState.empty());
  final ValueNotifier<_SpotlightCardState> _spotlightCardNotifier =
      ValueNotifier<_SpotlightCardState>(const _SpotlightCardState.scanning());

  // Frontend monotonic Stopwatch
  Stopwatch? _clientStopwatch;
  String _clientActionLabel = 'Shutter→Result';
  double? _clientCaptureEncodeMs;
  double? _clientUploadAckMs;
  double? _clientEndToEndMs;

  @override
  void initState() {
    super.initState();
    _scanAnimCtrl = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 1400),
    );
    _shineAnimCtrl = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 750),
    );
    _backendBanner = widget.backend is IosCoreMLBackend
        ? 'Initializing iOS On-Device Core ML backend...'
        : 'Connecting to local Python reference backend...';
    _webcam = widget.webcamController ?? createWebcamController();
    _bootstrap();
  }

  Future<void> _bootstrap() async {
    final loaded = await widget.settingsStore.load();
    await _currencyService.loadCached();
    if (!mounted) return;
    setState(() {
      _settings = loaded;
      _overlayEnabled = defaultOverlayForLanguage(loaded.targetLanguage);
    });
    unawaited(_orderHistoryStore.load().then((savedOrders) {
      if (!mounted) return;
      setState(() {
        _savedOrders
          ..clear()
          ..addAll(savedOrders);
      });
    }));
    // Background FX refresh only on real iOS/desktop (never block widget tests)
    if (widget.backend is IosCoreMLBackend) {
      unawaited(_currencyService.refreshOnlineIfStale().then((updated) {
        if (updated && mounted) setState(() {});
      }));
    }

    try {
      await widget.backend.initialize();
      if (!mounted) return;
      final isIosNative = widget.backend is IosCoreMLBackend;
      final platformLabel = isIosNative
          ? 'iOS On-Device Core ML'
          : (kIsWeb ? 'Flutter Web Desktop Demo' : 'Flutter Desktop Demo');
      setState(() {
        _backendBanner = '$platformLabel • ${widget.backend.backendLabel}';
      });
    } catch (e) {
      if (!mounted) return;
      setState(() => _errorBanner = 'Backend connection error: $e');
    }

    if (_webcam.isSupported) {
      await _webcam.start();
      if (mounted) setState(() {});
    }
  }

  @override
  void dispose() {
    _spotlightActive = false;
    _spotlightUiSession++;
    _pollTimer?.cancel();
    unawaited(_runSubscription?.cancel());
    _scanAnimCtrl.dispose();
    _shineAnimCtrl.dispose();
    _viewerCtrl.dispose();
    _decodedUiImage?.dispose();
    _spotlightOverlayNotifier.dispose();
    _spotlightCardNotifier.dispose();
    _webcam.dispose();
    super.dispose();
  }

  bool get _supportsLiveSpotlight {
    final b = widget.backend;
    return b is IosCoreMLBackend && b.supportsLiveSpotlight;
  }

  void _syncRunDerivedState(PageRun? run) {
    if (run == null) {
      _dishes = const [];
      _prices = const [];
      _processedRunSignature = null;
      return;
    }
    final sig = '${run.runId}:${run.status}:${run.crops.length}';
    if (sig != _processedRunSignature) {
      _processedRunSignature = sig;
      final imgW = _stillImageSize?.width ??
          (run.capture.savedWidth > 0
              ? run.capture.savedWidth.toDouble()
              : 1280.0);
      final imgH = _stillImageSize?.height ??
          (run.capture.savedHeight > 0
              ? run.capture.savedHeight.toDouble()
              : 720.0);
      final split = splitDishesAndPrices(
        run.crops,
        imageWidth: imgW,
        imageHeight: imgH,
        enableAutoMerge: true,
      );
      _dishes = split.dishes;
      _prices = split.prices;
    }
    if (run.isTerminal) {
      if (_scanAnimCtrl.isAnimating) {
        _scanAnimCtrl.stop();
      }
      if (run.status == 'completed' &&
          _dishes.isNotEmpty &&
          !_hasPlayedFirstShine) {
        _hasPlayedFirstShine = true;
        _shineAnimCtrl.forward(from: 0.0);
      }
      if (run.status == 'completed' &&
          _stillImageBytes != null &&
          _stillImageSize != null) {
        _cacheCompletedMenu(
          run: run,
          imageBytes: _stillImageBytes!,
          imageSize: _stillImageSize!,
          dishes: _dishes,
          prices: _prices,
        );
      }
    } else if (!_scanAnimCtrl.isAnimating) {
      _scanAnimCtrl.repeat();
    }
  }

  void _cacheCompletedMenu({
    required PageRun run,
    required Uint8List imageBytes,
    required Size imageSize,
    required List<SplitDishBox> dishes,
    required List<SplitPriceBox> prices,
  }) {
    final id = run.captureId.isNotEmpty ? run.captureId : run.runId;
    final idx = _savedMenus.indexWhere((m) => m.id == id);
    if (idx >= 0) {
      _savedMenus[idx]
        ..dishes = dishes
        ..prices = prices;
      _activeSavedMenuId = id;
      return;
    }
    _savedMenus.insert(
      0,
      SavedMenuRecord(
        id: id,
        capturedAt: DateTime.now(),
        imageBytes: imageBytes,
        imageSize: imageSize,
        run: run,
        dishes: dishes,
        prices: prices,
      ),
    );
    if (_savedMenus.length > 12) {
      _savedMenus.removeLast();
    }
    _activeSavedMenuId = id;
  }

  void _openSavedMenusSheet({int initialTab = 0}) {
    showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      builder: (_) => SavedMenusSheet(
        menus: _savedMenus,
        activeMenuId: _activeSavedMenuId,
        savedOrders: _savedOrders,
        currency: _settings.preferredCurrency,
        currencyService: _currencyService,
        initialTab: initialTab,
        onSelectMenu: _restoreSavedMenu,
        onDeleteMenu: (id) {
          setState(() {
            _savedMenus.removeWhere((m) => m.id == id);
            if (_activeSavedMenuId == id) {
              _activeSavedMenuId = null;
            }
          });
        },
        onDeleteOrder: (id) {
          setState(() {
            _savedOrders.removeWhere((o) => o.id == id);
          });
          _orderHistoryStore.save(_savedOrders);
        },
        onUpdateOrder: (id, newLabel, newTotalJpy) {
          setState(() {
            final idx = _savedOrders.indexWhere((o) => o.id == id);
            if (idx >= 0) {
              final old = _savedOrders[idx];
              _savedOrders[idx] = SavedOrderRecord(
                id: old.id,
                savedAt: old.savedAt,
                label: newLabel,
                includeTax: old.includeTax,
                subtotalJpy: old.subtotalJpy,
                totalJpy: newTotalJpy,
                items: old.items,
              );
            }
          });
          _orderHistoryStore.save(_savedOrders);
        },
      ),
    );
  }

  Future<void> _saveCurrentOrder(
    String label,
    bool includeTax,
    int finalTotalJpy,
  ) async {
    if (_orderEntries.isEmpty) return;
    final subtotal = _orderEntries.fold<int>(
      0,
      (s, e) => s + e.unitPriceJpy * e.quantity,
    );
    final total = finalTotalJpy >= 0
        ? finalTotalJpy
        : (includeTax ? (subtotal * 1.10).round() : subtotal);
    final now = DateTime.now();
    final rec = SavedOrderRecord(
      id: 'ord_${now.millisecondsSinceEpoch}',
      savedAt: now,
      label: label,
      includeTax: includeTax,
      subtotalJpy: subtotal,
      totalJpy: total,
      items: [
        for (final e in _orderEntries)
          SavedOrderItem(
            japanese: e.japanese,
            translation: e.translation,
            unitPriceJpy: e.unitPriceJpy,
            quantity: e.quantity,
          ),
      ],
    );
    setState(() {
      _savedOrders.insert(0, rec);
      if (_savedOrders.length > OrderHistoryStore.maxSavedOrders) {
        _savedOrders.removeLast();
      }
    });
    await _orderHistoryStore.save(_savedOrders);
    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text('Saved order (¥$total) to History'),
        action: SnackBarAction(
          label: 'View',
          onPressed: () => _openSavedMenusSheet(initialTab: 1),
        ),
      ),
    );
  }

  void _restoreSavedMenu(SavedMenuRecord m) {
    _stopSpotlight(updateUi: false);
    _pollTimer?.cancel();
    unawaited(_runSubscription?.cancel());
    _runSubscription = null;
    _scanAnimCtrl.stop();
    _viewerCtrl.value = Matrix4.identity();
    _decodedUiImage?.dispose();
    setState(() {
      _errorBanner = null;
      _stillImageBytes = m.imageBytes;
      _stillImageSize = m.imageSize;
      _decodedUiImage = null;
      _activeRun = m.run;
      _expectedRunId = m.run.runId;
      _activeSavedMenuId = m.id;
      _dishes = m.dishes;
      _prices = m.prices;
      _processedRunSignature = '${m.run.runId}:${m.run.status}:${m.run.crops.length}';
      _selectedDishId = null;
      _panelOpen = false;
      _visibleSlots = const {};
      _pendingPriceTapDish = null;
      _pendingMergeTargetDish = null;
      _runSettings = _settings;
    });
  }

  void _stopSpotlight({bool updateUi = true}) {
    final wasActive = _spotlightActive;
    _spotlightActive = false;
    _spotlightPaused = false;
    _spotlightUiSession++;
    if (wasActive && widget.backend is IosCoreMLBackend) {
      unawaited((widget.backend as IosCoreMLBackend).clearLiveSpotlightCache());
    }
    _spotlightOverlayNotifier.value = const _SpotlightOverlayState.empty();
    _spotlightCardNotifier.value = const _SpotlightCardState.scanning();
    if (updateUi && mounted) {
      setState(() {});
    }
  }

  void _toggleSpotlight() {
    if (_spotlightActive) {
      _stopSpotlight();
      return;
    }
    _spotlightUiSession++;
    _spotlightLastCardTimingAt = null;
    _spotlightOverlayNotifier.value = const _SpotlightOverlayState.empty();
    _spotlightCardNotifier.value = const _SpotlightCardState.scanning();
    setState(() {
      _spotlightActive = true;
      _spotlightPaused = false;
    });
    unawaited(_runSpotlightLoop());
  }

  void _toggleSpotlightPause({bool forcePause = false}) {
    final next = forcePause ? true : !_spotlightPaused;
    if (next == _spotlightPaused) return;
    _spotlightPaused = next;
    _spotlightUiSession++;
    final curOverlay = _spotlightOverlayNotifier.value;
    _spotlightOverlayNotifier.value = _SpotlightOverlayState(
      items: curOverlay.items,
      isPaused: _spotlightPaused,
    );
    final curCard = _spotlightCardNotifier.value;
    _spotlightCardNotifier.value = _SpotlightCardState(
      items: curCard.items,
      timingText: curCard.timingText,
      isPaused: _spotlightPaused,
      error: curCard.error,
    );
    if (mounted) setState(() {});
  }

  static String _formatSpotlightTiming(LiveSpotlightResult res) {
    switch (res.phase) {
      case 'dwelling':
        final pct = (res.dwellProgress * 100).round();
        return pct > 0 ? 'Hold steady... $pct%' : 'Aim & hold steady (~0.5s)...';
      case 'blurry_wait':
        return 'Focusing...';
      case 'invalidated_reacquiring':
        return 'Target moved — hold steady (~0.5s)...';
      case 'suspended_motion':
        return 'Moving • paused (${res.items.length} shown, ${res.remainingCrops} queued)';
      case 'progressive_batch':
      case 'progressive_waiting':
        final tot = res.items.length + res.remainingCrops;
        return 'Progressive ${res.items.length}/$tot (${res.totalMs.round()} ms)';
      case 'empty_locked':
        return 'No menu items in reticle';
      case 'locked':
        return res.trackedFullSkip
            ? 'Locked (${res.items.length} items • ${res.totalMs.round()} ms)'
            : 'Done (${res.items.length} items • ${res.totalMs.round()} ms)';
      default:
        return '${res.totalMs.round()} ms (det ${res.detectMs.round()} + rec ${res.recMs.round()} + lm ${res.decodeLookupMs.round()})';
    }
  }

  void _publishSpotlightResult(LiveSpotlightResult res, DateTime now) {
    // Immediately clear overlay boxes whenever camera pans out, moves, or loses target
    // so ghost bounding boxes never linger on screen.
    final clearBoxes = res.invalidated ||
        res.items.isEmpty ||
        res.phase == 'suspended_motion' ||
        res.phase == 'invalidated_reacquiring' ||
        res.phase == 'dwelling' ||
        res.phase == 'blurry_wait' ||
        res.phase == 'empty_locked';
    if (clearBoxes) {
      if (_spotlightOverlayNotifier.value.items.isNotEmpty) {
        _spotlightOverlayNotifier.value = _SpotlightOverlayState(
          items: const [],
          isPaused: _spotlightPaused,
        );
      }
    } else if (!res.unchangedFrame) {
      final nextOverlay = _SpotlightOverlayState(
        items: res.items,
        isPaused: _spotlightPaused,
      );
      if (!_spotlightOverlayNotifier.value.visuallyEquals(nextOverlay)) {
        _spotlightOverlayNotifier.value = nextOverlay;
      }
    }
    final cardItems = clearBoxes ? const <LiveSpotlightItem>[] : res.items;
    final curCard = _spotlightCardNotifier.value;
    final itemsChanged =
        !_SpotlightCardState.sameItemsText(curCard.items, cardItems);
    final timingDue = _spotlightLastCardTimingAt == null ||
        now.difference(_spotlightLastCardTimingAt!).inMilliseconds >= 300;
    final nextTiming = (itemsChanged || !res.trackedFullSkip || timingDue)
        ? _formatSpotlightTiming(res)
        : curCard.timingText;
    final nextCard = _SpotlightCardState(
      items: itemsChanged ? cardItems : curCard.items,
      timingText: nextTiming,
      isPaused: _spotlightPaused,
      error: null,
    );
    if (!curCard.visuallyEquals(nextCard)) {
      if (nextTiming != curCard.timingText) {
        _spotlightLastCardTimingAt = now;
      }
      _spotlightCardNotifier.value = nextCard;
    }
  }

  Future<void> _runSpotlightLoop() async {
    if (_spotlightLoopRunning) return;
    _spotlightLoopRunning = true;
    try {
      while (_spotlightActive && mounted && _stillImageBytes == null) {
        if (_spotlightPaused || !_webcam.isReady) {
          await Future<void>.delayed(const Duration(milliseconds: 80));
          continue;
        }
        final cycleSw = Stopwatch()..start();
        final mySession = _spotlightUiSession;
        final snapSettings = _settings;
        try {
          final backend = widget.backend as IosCoreMLBackend;
          final res = await backend.runLiveSpotlightStep(
            roiX: _spotRoiX,
            roiY: _spotRoiY,
            roiW: _spotRoiW,
            roiH: _spotRoiH,
            settings: snapSettings,
            maxCrops: IosCoreMLBackend.spotlightMaxCrops,
          );
          if (!mounted || !_spotlightActive) break;
          if (res.stale ||
              mySession != _spotlightUiSession ||
              _spotlightPaused ||
              snapSettings != _settings) {
            continue;
          }
          final now = DateTime.now();
          _publishSpotlightResult(res, now);
        } catch (e) {
          if (!mounted || !_spotlightActive) break;
          if (mySession == _spotlightUiSession && !_spotlightPaused) {
            final cur = _spotlightCardNotifier.value;
            _spotlightCardNotifier.value = _SpotlightCardState(
              items: cur.items,
              timingText: cur.timingText,
              isPaused: _spotlightPaused,
              error: '$e',
            );
          }
          await Future<void>.delayed(const Duration(milliseconds: 250));
          continue;
        }
        final remainingMs = _spotTargetCadenceMs - cycleSw.elapsedMilliseconds;
        if (remainingMs > 0) {
          await Future<void>.delayed(Duration(milliseconds: remainingMs));
        }
      }
    } finally {
      _spotlightLoopRunning = false;
    }
  }

  Future<Size> _decodeImageSize(Uint8List bytes, int hintW, int hintH) async {
    if (hintW > 0 && hintH > 0) {
      return Size(hintW.toDouble(), hintH.toDouble());
    }
    final codec = await ui.instantiateImageCodec(bytes);
    final frame = await codec.getNextFrame();
    final sz = Size(frame.image.width.toDouble(), frame.image.height.toDouble());
    frame.image.dispose();
    codec.dispose();
    return sz;
  }

  Future<ui.Image?> _ensureDecodedUiImage() async {
    if (_decodedUiImage != null) return _decodedUiImage;
    final bytes = _stillImageBytes;
    if (bytes == null) return null;
    try {
      final codec = await ui.instantiateImageCodec(bytes);
      final frame = await codec.getNextFrame();
      codec.dispose();
      if (!mounted || _stillImageBytes != bytes) {
        frame.image.dispose();
        return null;
      }
      _decodedUiImage = frame.image;
      return _decodedUiImage;
    } catch (_) {
      return null;
    }
  }

  double _elapsedMs(Stopwatch sw) => sw.elapsedMicroseconds / 1000.0;

  void _finishClientStopwatch(Stopwatch sw) {
    if (sw.isRunning) sw.stop();
    _clientEndToEndMs = _elapsedMs(sw);
  }

  Future<void> _submitImage({
    required Uint8List bytes,
    required String filename,
    required int streamWidth,
    required int streamHeight,
    required String source,
    required Stopwatch clientSw,
    required String actionLabel,
    required double captureEncodeMs,
    String? nativeFrameId,
  }) async {
    _stopSpotlight(updateUi: false);
    _pollTimer?.cancel();
    unawaited(_runSubscription?.cancel());
    _runSubscription = null;
    if (_activeRun != null && !_activeRun!.isTerminal) {
      unawaited(widget.backend.cancelRun(_activeRun!.runId));
    }
    final sz = await _decodeImageSize(bytes, streamWidth, streamHeight);
    _decodedUiImage?.dispose();
    final snapSettings = _settings;
    setState(() {
      _errorBanner = null;
      _stillImageBytes = bytes;
      _stillImageSize = sz;
      _decodedUiImage = null;
      _selectedDishId = null;
      _panelOpen = false;
      _visibleSlots = const {};
      _pendingPriceTapDish = null;
      _pendingMergeTargetDish = null;
      _runSettings = snapSettings;
      _activeRun = null;
      _expectedRunId = null;
      _syncRunDerivedState(null);
      _clientStopwatch = clientSw;
      _clientActionLabel = actionLabel;
      _clientCaptureEncodeMs = captureEncodeMs;
      _clientUploadAckMs = null;
      _clientEndToEndMs = null;
    });
    _scanAnimCtrl.repeat();

    try {
      final run = await widget.backend.startCapture(
        imageBytes: bytes,
        filename: filename,
        streamWidth: streamWidth > 0 ? streamWidth : sz.width.toInt(),
        streamHeight: streamHeight > 0 ? streamHeight : sz.height.toInt(),
        captureSource: source,
        settings: snapSettings,
        nativeFrameId: nativeFrameId,
      );
      if (!mounted) return;
      final ackMs = _elapsedMs(clientSw);
      setState(() {
        _activeRun = run;
        _expectedRunId = run.runId;
        _clientUploadAckMs = ackMs;
        if (run.isTerminal) {
          _finishClientStopwatch(clientSw);
        }
        _syncRunDerivedState(run);
      });
      if (!run.isTerminal) {
        _observeRun(run.runId);
      }
    } catch (e) {
      if (!mounted) return;
      _scanAnimCtrl.stop();
      setState(() {
        _finishClientStopwatch(clientSw);
        _errorBanner = 'Capture failed: $e';
      });
    }
  }

  Future<void> _onShutterPressed() async {
    _stopSpotlight(updateUi: false);
    final sw = Stopwatch()..start();
    try {
      final frame = await _webcam.captureExactStreamFrame();
      final encodeMs = _elapsedMs(sw);
      await _submitImage(
        bytes: frame.pngBytes,
        filename: 'shutter_${DateTime.now().millisecondsSinceEpoch}.jpg',
        streamWidth: frame.streamWidth,
        streamHeight: frame.streamHeight,
        source: 'webcam_stream_buffer',
        clientSw: sw,
        actionLabel: 'Shutter→Result',
        captureEncodeMs: encodeMs,
        nativeFrameId: frame.nativeFrameId,
      );
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _clientStopwatch = sw;
        _clientActionLabel = 'Shutter→Result';
        _finishClientStopwatch(sw);
        _errorBanner = 'Shutter capture failed: $e';
      });
    }
  }

  Future<void> _onImportImage() async {
    final backend = widget.backend;
    if (backend is IosCoreMLBackend) {
      try {
        final photo = await backend.pickPhotoFromLibrary();
        if (photo == null) return;
        final sw = Stopwatch()..start();
        await _submitImage(
          bytes: photo.bytes,
          filename: photo.filename,
          streamWidth: photo.width,
          streamHeight: photo.height,
          source: 'ios_photo_library',
          clientSw: sw,
          actionLabel: 'Album→Result',
          captureEncodeMs: photo.encodeMs,
          nativeFrameId: photo.nativeFrameId,
        );
      } catch (e) {
        if (mounted) {
          setState(() => _errorBanner = 'Photo Library import failed: $e');
        }
      }
      return;
    }
    final picked = await FilePicker.pickFiles(
      type: FileType.custom,
      allowedExtensions: const ['png', 'jpg', 'jpeg', 'webp'],
    );
    if (picked.isEmpty) return;
    final sw = Stopwatch()..start();
    final f = picked.first;
    final bytes = await f.xFile.readAsBytes();
    final readMs = _elapsedMs(sw);
    if (bytes.isEmpty) {
      sw.stop();
      setState(() => _errorBanner = 'Selected file could not be read.');
      return;
    }
    await _submitImage(
      bytes: bytes,
      filename: f.name,
      streamWidth: 0,
      streamHeight: 0,
      source: 'desktop_import',
      clientSw: sw,
      actionLabel: 'Import→Result',
      captureEncodeMs: readMs,
    );
  }

  Future<void> _onReprocess() async {
    final cur = _activeRun;
    if (cur == null) return;
    _pollTimer?.cancel();
    if (!cur.isTerminal) {
      unawaited(widget.backend.cancelRun(cur.runId));
    }
    final sw = Stopwatch()..start();
    final snapSettings = _settings;
    setState(() {
      _errorBanner = null;
      _selectedDishId = null;
      _panelOpen = false;
      _visibleSlots = const {};
      _runSettings = snapSettings;
      _clientStopwatch = sw;
      _clientActionLabel = 'Reprocess→Result';
      _clientCaptureEncodeMs = 0.0;
      _clientUploadAckMs = null;
      _clientEndToEndMs = null;
    });
    _scanAnimCtrl.repeat();
    try {
      final run = await widget.backend.startReprocess(
        captureId: cur.captureId,
        settings: snapSettings,
      );
      if (!mounted) return;
      final ackMs = _elapsedMs(sw);
      setState(() {
        _activeRun = run;
        _expectedRunId = run.runId;
        _clientUploadAckMs = ackMs;
        if (run.isTerminal) {
          _finishClientStopwatch(sw);
        }
        _syncRunDerivedState(run);
      });
      if (!run.isTerminal) {
        _observeRun(run.runId);
      }
    } catch (e) {
      if (!mounted) return;
      _scanAnimCtrl.stop();
      setState(() {
        _finishClientStopwatch(sw);
        _errorBanner = 'Reprocess failed: $e';
      });
    }
  }

  void _observeRun(String runId) {
    _pollTimer?.cancel();
    unawaited(_runSubscription?.cancel());
    _runSubscription = null;
    final stream = widget.backend.watchRun(runId);
    if (stream != null) {
      _runSubscription = stream.listen(
        (updated) {
          if (!mounted || _expectedRunId != runId) return;
          setState(() {
            _activeRun = updated;
            if (updated.isTerminal && _clientStopwatch != null) {
              _finishClientStopwatch(_clientStopwatch!);
            }
            _syncRunDerivedState(updated);
          });
          if (updated.isTerminal) {
            unawaited(_runSubscription?.cancel());
            _runSubscription = null;
          }
        },
        onError: (Object e) {
          if (!mounted || _expectedRunId != runId) return;
          _scanAnimCtrl.stop();
          setState(() {
            if (_clientStopwatch != null) {
              _finishClientStopwatch(_clientStopwatch!);
            }
            _errorBanner = 'Run stream error: $e';
          });
        },
      );
      return;
    }
    _startPolling(runId);
  }

  void _startPolling(String runId) {
    _pollTimer?.cancel();
    _pollTimer = Timer.periodic(const Duration(milliseconds: 250), (t) async {
      if (!mounted || _expectedRunId != runId) {
        t.cancel();
        return;
      }
      try {
        final updated = await widget.backend.fetchRun(runId);
        if (!mounted || _expectedRunId != runId) {
          t.cancel();
          return;
        }
        setState(() {
          _activeRun = updated;
          if (updated.isTerminal && _clientStopwatch != null) {
            _finishClientStopwatch(_clientStopwatch!);
          }
          _syncRunDerivedState(updated);
        });
        if (updated.isTerminal) t.cancel();
      } catch (e) {
        t.cancel();
        _scanAnimCtrl.stop();
        if (mounted && _expectedRunId == runId) {
          setState(() {
            if (_clientStopwatch != null) {
              _finishClientStopwatch(_clientStopwatch!);
            }
            _errorBanner = 'Polling error: $e';
          });
        }
      }
    });
  }

  Future<void> _onCancelRun() async {
    final cur = _activeRun;
    if (cur == null || cur.isTerminal) return;
    await widget.backend.cancelRun(cur.runId);
    if (!mounted) return;
    final refreshed = await widget.backend.fetchRun(cur.runId);
    if (mounted && _expectedRunId == cur.runId) {
      setState(() {
        _activeRun = refreshed;
        if (refreshed.isTerminal && _clientStopwatch != null) {
          _finishClientStopwatch(_clientStopwatch!);
        }
        _syncRunDerivedState(refreshed);
      });
    }
  }

  void _onRetake() {
    _pollTimer?.cancel();
    unawaited(_runSubscription?.cancel());
    _runSubscription = null;
    _scanAnimCtrl.stop();
    _clientStopwatch?.stop();
    final cur = _activeRun;
    if (cur != null && !cur.isTerminal) {
      unawaited(widget.backend.cancelRun(cur.runId));
    }
    _decodedUiImage?.dispose();
    _viewerCtrl.value = Matrix4.identity();
    setState(() {
      _stillImageBytes = null;
      _stillImageSize = null;
      _decodedUiImage = null;
      _activeRun = null;
      _expectedRunId = null;
      _activeSavedMenuId = null;
      _selectedDishId = null;
      _panelOpen = false;
      _visibleSlots = const {};
      _dishes = const [];
      _prices = const [];
      _processedRunSignature = null;
      _pendingPriceTapDish = null;
      _pendingMergeTargetDish = null;
      _runSettings = null;
      _errorBanner = null;
      _clientStopwatch = null;
      _clientCaptureEncodeMs = null;
      _clientUploadAckMs = null;
      _clientEndToEndMs = null;
    });
  }

  Future<void> _applySettings(AppSettings updated) async {
    final langChanged = updated.targetLanguage != _settings.targetLanguage;
    await widget.settingsStore.save(updated);
    if (!mounted) return;
    setState(() {
      _settings = updated;
      if (langChanged) {
        _overlayEnabled = defaultOverlayForLanguage(updated.targetLanguage);
      }
    });
  }

  void _openSettings() {
    final backend = widget.backend;
    showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      builder: (_) => SettingsSheet(
        initial: _settings,
        onApply: (updated) => unawaited(_applySettings(updated)),
        onReset: () async {
          final def = await widget.settingsStore.reset();
          if (mounted) {
            setState(() {
              _settings = def;
              _overlayEnabled = defaultOverlayForLanguage(def.targetLanguage);
            });
          }
        },
        onDownloadApplePack: backend is IosCoreMLBackend
            ? (lang) => backend.translateSingleWithApple(
                  '刺身',
                  targetLanguage: lang,
                )
            : null,
        onOpenReport: _openReportSheet,
      ),
    );
  }

  void _openCurrencySheet() {
    showModalBottomSheet<void>(
      context: context,
      builder: (_) => CurrencySelectorSheet(
        selectedCurrency: _settings.preferredCurrency,
        currencyService: _currencyService,
        onSelect: (code) => unawaited(
          _applySettings(_settings.copyWith(preferredCurrency: code)),
        ),
        onRefreshRates: () async {
          await _currencyService.refreshOnlineIfStale();
          if (mounted) setState(() {});
        },
      ),
    );
  }

  void _cycleLanguage() {
    final idx = kSupportedTargetLanguages.indexOf(_settings.targetLanguage);
    final next =
        kSupportedTargetLanguages[(idx + 1) % kSupportedTargetLanguages.length];
    unawaited(_applySettings(_settings.copyWith(targetLanguage: next)));
  }

  void _openReportSheet() {
    SplitDishBox? sel;
    if (_selectedDishId != null) {
      for (final d in _dishes) {
        if (d.id == _selectedDishId) {
          sel = d;
          break;
        }
      }
    }
    showModalBottomSheet<bool>(
      context: context,
      isScrollControlled: true,
      builder: (_) => ReportIssueSheet(
        initialDishJp: sel?.japanese,
        initialTranslation: sel?.translation,
      ),
    ).then((submitted) {
      if (submitted == true && mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(
            content: Text('Thanks! Issue logged locally for review.'),
            duration: Duration(seconds: 2),
          ),
        );
      }
    });
  }

  void _openOrderForDish(
    SplitDishBox dish, {
    int? prefilledPriceJpy,
    String? detectedTagText,
  }) {
    int? initPrice = prefilledPriceJpy;
    String? tagText = detectedTagText;
    if (initPrice == null && _settings.autoPriceDishPair) {
      final paired = findAutoPairedPrice(dish, _prices);
      if (paired != null) {
        initPrice = paired.priceJpy;
        tagText = '${paired.rawText} (auto-paired >90%)';
      }
    }
    showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      builder: (_) => DishOrderSheet(
        dish: dish,
        currency: _settings.preferredCurrency,
        currencyService: _currencyService,
        initialPriceJpy: initPrice,
        detectedPriceTagText: tagText,
        onRequestTapPriceTag: () {
          setState(() {
            _pendingPriceTapDish = dish;
            _pendingMergeTargetDish = null;
            _panelOpen = false;
          });
        },
        onRequestMergeBox: () {
          setState(() {
            _pendingMergeTargetDish = dish;
            _pendingPriceTapDish = null;
            _panelOpen = false;
          });
        },
        onConfirmAdd: (priceJpy, qty) {
          final imgSz = _stillImageSize ?? Size.zero;
          final cropRect = computePaddedCropRect(dish.polygon, imgSz);
          setState(() {
            _orderEntries.add(OrderEntry(
              id: '${dish.id}_${DateTime.now().millisecondsSinceEpoch}',
              japanese: dish.japanese,
              translation: dish.translation,
              unitPriceJpy: priceJpy,
              quantity: qty,
              paddedCropRect: cropRect,
              menuImageBytes: _stillImageBytes,
              isVertical: dish.isVertical,
            ));
          });
        },
      ),
    );
  }

  void _openOrderTracker() {
    showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      builder: (_) => OrderTrackerSheet(
        entries: _orderEntries,
        currency: _settings.preferredCurrency,
        currencyService: _currencyService,
        onChanged: () {
          if (mounted) setState(() {});
        },
        onSaveOrder: (label, includeTax, finalTotalJpy) {
          _saveCurrentOrder(label, includeTax, finalTotalJpy);
        },
        onOpenShowWaiter: () async {
          final img = await _ensureDecodedUiImage();
          if (!mounted) return;
          Navigator.of(context).push(
            MaterialPageRoute<void>(
              builder: (_) => ShowWaiterScreen(
                entries: List<OrderEntry>.from(_orderEntries),
                fallbackSourceImage: img,
              ),
            ),
          );
        },
      ),
    );
  }

  void _handleCanvasTap(Offset srcPt) {
    // 1. Tap Price Tag pairing mode (only mode where price boxes respond!)
    if (_pendingPriceTapDish != null) {
      for (final p in _prices) {
        if (pointInPolygon(srcPt, p.polygon)) {
          final dish = _pendingPriceTapDish!;
          setState(() => _pendingPriceTapDish = null);
          _openOrderForDish(
            dish,
            prefilledPriceJpy: p.priceJpy,
            detectedTagText: p.rawText,
          );
          return;
        }
      }
      return;
    }

    // 2. Merge Another Box mode
    if (_pendingMergeTargetDish != null) {
      for (final d in _dishes) {
        if (d.id != _pendingMergeTargetDish!.id &&
            pointInPolygon(srcPt, d.polygon)) {
          final target = _pendingMergeTargetDish!;
          final unionPoly = unionPolygonBbox(target.polygon, d.polygon);
          final cx = unionPoly.fold<double>(0, (s, p) => s + p[0]) /
              math.max(1, unionPoly.length);
          final cy = unionPoly.fold<double>(0, (s, p) => s + p[1]) /
              math.max(1, unionPoly.length);
          final merged = SplitDishBox(
            id: target.id,
            sourceCrop: target.sourceCrop,
            text: '${target.japanese} ${d.japanese}',
            isVertical: target.isVertical,
            polygon: unionPoly,
            cx: cx,
            cy: cy,
            mergedFromIds: [...target.mergedIds, ...d.mergedIds],
            translationOverride: [target.translation, d.translation]
                .where((s) => s.isNotEmpty)
                .join(' — '),
          );
          setState(() {
            _dishes = _dishes
                .where((x) => x.id != d.id)
                .map((x) => x.id == target.id ? merged : x)
                .toList(growable: false);
            _pendingMergeTargetDish = null;
          });
          _openOrderForDish(merged);
          return;
        }
      }
      return;
    }

    // 3. Normal mode: tap any dish box -> open 40% panel & scroll to top
    for (final d in _dishes) {
      if (pointInPolygon(srcPt, d.polygon)) {
        setState(() {
          _selectedDishId = d.id;
          _panelOpen = true;
        });
        return;
      }
    }
  }

  Future<String?> _handleAppleTranslateDish(SplitDishBox dish) async {
    final backend = widget.backend;
    if (backend is IosCoreMLBackend) {
      return backend.translateSingleWithApple(
        dish.japanese,
        targetLanguage: _settings.targetLanguage,
      );
    }
    return null;
  }

  Future<List<Map<String, String>>> _handleSearchMaskPattern(
    String pattern,
  ) async {
    final backend = widget.backend;
    if (backend is IosCoreMLBackend) {
      return backend.searchMaskedPattern(
        pattern,
        targetLanguage: _settings.targetLanguage,
      );
    }
    return const [];
  }

  void _handleApplyMaskResult(
    SplitDishBox dish,
    String newJp,
    String? newTranslation,
  ) {
    setState(() {
      _dishes = _dishes.map((d) {
        if (d.id != dish.id) return d;
        return SplitDishBox(
          id: d.id,
          sourceCrop: d.sourceCrop,
          text: newJp,
          isVertical: d.isVertical,
          polygon: d.polygon,
          cx: d.cx,
          cy: d.cy,
          mergedFromIds: d.mergedIds,
          translationOverride: newTranslation ?? '',
        );
      }).toList(growable: false);
    });
  }

  Future<void> _toggleRecognizerVariant() async {
    final next = _settings.recognizerVariant == 'l6' ? 'l5' : 'l6';
    final updated = _settings.copyWith(recognizerVariant: next);
    setState(() => _settings = updated);
    await widget.settingsStore.save(updated);
    await widget.backend.setRecognizerVariant(next);
  }

  void _openDiagnostics() {
    final backend = widget.backend;
    if (backend is! IosCoreMLBackend) return;
    Navigator.of(context).push(
      MaterialPageRoute<void>(
        builder: (_) => DetectorDiagnosticScreen(
          backend: backend,
          capturedImageBytes: _stillImageBytes,
        ),
      ),
    );
  }

  int get _orderTotalJpy => _orderEntries.fold<int>(
        0,
        (sum, e) => sum + e.unitPriceJpy * e.quantity,
      );

  @override
  Widget build(BuildContext context) {
    final inResultView = _stillImageBytes != null;
    final settingsChanged =
        inResultView && _runSettings != null && _runSettings != _settings;
    final isIosBackend = widget.backend is IosCoreMLBackend;
    final langShort = _settings.targetLanguage == 'zh-Hans'
        ? '简'
        : (_settings.targetLanguage == 'zh-Hant'
            ? '繁'
            : _settings.targetLanguage.toUpperCase());

    return Scaffold(
      appBar: AppBar(
        titleSpacing: 10,
        title: Row(
          children: [
            const Text(
              'Tanzaku OCR',
              style: TextStyle(fontSize: 16, fontWeight: FontWeight.w700),
            ),
            if (_spotlightActive) ...[
              const SizedBox(width: 8),
              Container(
                padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
                decoration: BoxDecoration(
                  color: _spotlightPaused
                      ? Colors.amberAccent
                      : const Color(0xFF10B981),
                  borderRadius: BorderRadius.circular(8),
                ),
                child: Text(
                  _spotlightPaused ? 'PAUSED' : 'LIVE',
                  style: const TextStyle(
                    color: Colors.black,
                    fontSize: 10,
                    fontWeight: FontWeight.w800,
                  ),
                ),
              ),
            ],
          ],
        ),
        backgroundColor: const Color(0xFF0F172A),
        foregroundColor: Colors.white,
        actions: [
          // Complex/secondary recognizer switch (Developer Mode only; normal production uses single Fast model)
          if (_settings.developerMode)
            TextButton(
              key: const Key('model_hud_switch'),
              style: TextButton.styleFrom(
                foregroundColor: _settings.recognizerVariant == 'l6'
                    ? const Color(0xFF34D399)
                    : const Color(0xFF93C5FD),
                backgroundColor: _settings.recognizerVariant == 'l6'
                    ? const Color(0xFF34D399).withValues(alpha: 0.16)
                    : const Color(0xFF93C5FD).withValues(alpha: 0.12),
                padding: const EdgeInsets.symmetric(horizontal: 7, vertical: 2),
                minimumSize: const Size(0, 28),
                shape: RoundedRectangleBorder(
                  borderRadius: BorderRadius.circular(12),
                  side: BorderSide(
                    color: _settings.recognizerVariant == 'l6'
                        ? const Color(0xFF34D399)
                        : const Color(0xFF60A5FA),
                    width: 1,
                  ),
                ),
              ),
              onPressed: _toggleRecognizerVariant,
              child: Text(
                _settings.recognizerVariant == 'l6' ? 'Pro' : 'Fast',
                style: const TextStyle(fontSize: 11, fontWeight: FontWeight.w800),
              ),
            ),
          // Currency selector pill
          TextButton(
            key: const Key('currency_hud_btn'),
            style: TextButton.styleFrom(
              foregroundColor: const Color(0xFFFDE68A),
              padding: const EdgeInsets.symmetric(horizontal: 6),
              minimumSize: const Size(0, 32),
            ),
            onPressed: _openCurrencySheet,
            child: Text(
              '${currencySpecFor(_settings.preferredCurrency).symbol}${_settings.preferredCurrency}',
              style: const TextStyle(fontSize: 12, fontWeight: FontWeight.w700),
            ),
          ),
          // Overlay toggle next to language (OFF & disabled on static shuttered/imported images)
          TextButton(
            key: const Key('overlay_toggle_btn'),
            style: TextButton.styleFrom(
              foregroundColor: (!inResultView && _overlayEnabled)
                  ? const Color(0xFF38BDF8)
                  : Colors.white38,
              disabledForegroundColor: Colors.white24,
              padding: const EdgeInsets.symmetric(horizontal: 6),
              minimumSize: const Size(0, 32),
            ),
            onPressed: inResultView
                ? null
                : () => setState(() => _overlayEnabled = !_overlayEnabled),
            child: Text(
              (!inResultView && _overlayEnabled) ? 'Ov ON' : 'Ov OFF',
              style: const TextStyle(fontSize: 11, fontWeight: FontWeight.w700),
            ),
          ),
          // Language quick pill
          TextButton(
            key: const Key('lang_hud_btn'),
            style: TextButton.styleFrom(
              foregroundColor: Colors.white,
              padding: const EdgeInsets.symmetric(horizontal: 6),
              minimumSize: const Size(0, 32),
            ),
            onPressed: _cycleLanguage,
            child: Text(
              '🌐$langShort',
              style: const TextStyle(fontSize: 12, fontWeight: FontWeight.w700),
            ),
          ),
          if (isIosBackend && _settings.developerMode)
            IconButton(
              key: const Key('diagnostics_btn'),
              icon: const Icon(Icons.bug_report_outlined, size: 20),
              tooltip: 'Detector Diagnostics',
              onPressed: _openDiagnostics,
            ),
          IconButton(
            key: const Key('settings_btn'),
            icon: const Icon(Icons.tune, size: 20),
            tooltip: 'Settings',
            onPressed: _openSettings,
          ),
        ],
      ),
      body: Column(
        children: [
          if (inResultView && settingsChanged)
            Container(
              width: double.infinity,
              color: const Color(0xFF172554),
              padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
              child: Row(
                children: [
                  Expanded(
                    child: Text(
                      _runSettings != null &&
                              _runSettings!.recognizerVariant !=
                                  _settings.recognizerVariant
                          ? 'Switched to ${_settings.recognizerVariant == 'l6' ? 'Pro' : 'Fast'} mode — tap Reprocess to re-run'
                          : 'Settings changed — tap Reprocess to apply',
                      style: const TextStyle(
                        color: Colors.white,
                        fontSize: 12,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                  ),
                  const SizedBox(width: 8),
                  FilledButton.icon(
                    key: const Key('reprocess_btn'),
                    style: FilledButton.styleFrom(
                      backgroundColor: _settings.recognizerVariant == 'l6'
                          ? const Color(0xFF10B981)
                          : const Color(0xFF3B82F6),
                      foregroundColor: Colors.white,
                      padding: const EdgeInsets.symmetric(
                        horizontal: 12,
                        vertical: 4,
                      ),
                      minimumSize: const Size(0, 30),
                    ),
                    onPressed: _onReprocess,
                    icon: const Icon(Icons.refresh, size: 15),
                    label: Text(
                      'Reprocess (${_settings.recognizerVariant == 'l6' ? 'Pro' : 'Fast'})',
                      style: const TextStyle(
                        fontSize: 12,
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                  ),
                ],
              ),
            ),
          if (_settings.developerMode)
            Container(
              width: double.infinity,
              color: const Color(0xFF1E293B),
              padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 5),
              child: Row(
                children: [
                  Expanded(
                    child: Text(
                      _backendBanner,
                      style:
                          const TextStyle(color: Colors.white70, fontSize: 11),
                      overflow: TextOverflow.ellipsis,
                    ),
                  ),
                  Text(
                    'conf=${_settings.yoloConfidence.toStringAsFixed(2)} | ${_settings.decodeMode == "greedy" ? "Greedy" : "CharLM α=${_settings.charLmAlpha.toStringAsFixed(2)}"}',
                    style: const TextStyle(
                      color: Colors.amberAccent,
                      fontSize: 11,
                    ),
                  ),
                ],
              ),
            ),
          if (_errorBanner != null)
            Container(
              width: double.infinity,
              color: Colors.red.shade900,
              padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
              child: Text(
                _errorBanner!,
                style: const TextStyle(color: Colors.white, fontSize: 13),
              ),
            ),
          Expanded(
            child: inResultView ? _buildResultView() : _buildPreviewView(),
          ),
        ],
      ),
    );
  }

  Widget _buildPreviewView() {
    return Container(
      color: Colors.black,
      child: Column(
        children: [
          Expanded(
            child: GestureDetector(
              // Auto-freeze Live Shutter on Tap or Zoom!
              onTap: () {
                if (_spotlightActive && !_spotlightPaused) {
                  _toggleSpotlightPause(forcePause: true);
                }
              },
              onScaleStart: (_) {
                if (_spotlightActive && !_spotlightPaused) {
                  _toggleSpotlightPause(forcePause: true);
                }
              },
              child: Stack(
                fit: StackFit.expand,
                children: [
                  _webcam.buildPreview(),
                  if (_spotlightActive)
                    IgnorePointer(
                      child: ValueListenableBuilder<_SpotlightOverlayState>(
                        valueListenable: _spotlightOverlayNotifier,
                        builder: (context, ov, _) => CustomPaint(
                          painter: _SpotlightOverlayPainter(
                            roi: const Rect.fromLTWH(
                              _spotRoiX,
                              _spotRoiY,
                              _spotRoiW,
                              _spotRoiH,
                            ),
                            items: ov.items,
                            isPaused: ov.isPaused,
                            overlayEnabled: _overlayEnabled,
                            colorblindMode: _settings.colorblindMode,
                            targetLanguage: _settings.targetLanguage,
                          ),
                        ),
                      ),
                    ),
                  if (_webcam.isReady && _settings.developerMode)
                    Positioned(
                      top: 12,
                      left: 12,
                      child: Container(
                        padding: const EdgeInsets.symmetric(
                          horizontal: 10,
                          vertical: 4,
                        ),
                        decoration: BoxDecoration(
                          color: Colors.black54,
                          borderRadius: BorderRadius.circular(6),
                        ),
                        child: Text(
                          _spotlightActive
                              ? 'Live Shutter • ${_webcam.streamWidth}×${_webcam.streamHeight}'
                              : 'Camera: ${_webcam.streamWidth}×${_webcam.streamHeight}',
                          style: const TextStyle(
                            color: Colors.white,
                            fontSize: 12,
                          ),
                        ),
                      ),
                    ),
                  if (_spotlightActive)
                    Positioned(
                      left: 14,
                      right: 14,
                      bottom: 14,
                      child: ValueListenableBuilder<_SpotlightCardState>(
                        valueListenable: _spotlightCardNotifier,
                        builder: (context, card, _) => _buildSpotlightCard(card),
                      ),
                    ),
                ],
              ),
            ),
          ),
          Container(
            width: double.infinity,
            color: const Color(0xFF0F172A),
            child: SafeArea(
              top: false,
              child: Padding(
                padding:
                    const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
                child: Wrap(
              alignment: WrapAlignment.center,
              spacing: 12,
              runSpacing: 10,
              children: [
                OutlinedButton.icon(
                  key: const Key('import_image_btn'),
                  style: OutlinedButton.styleFrom(
                    foregroundColor: Colors.white,
                    side: const BorderSide(color: Colors.white54),
                    padding: const EdgeInsets.symmetric(
                      horizontal: 14,
                      vertical: 12,
                    ),
                  ),
                  onPressed: _onImportImage,
                  icon: const Icon(Icons.photo_library_outlined),
                  label: const Text('Import'),
                ),
                if (_supportsLiveSpotlight && _settings.liveShutterEnabled)
                  FilledButton.icon(
                    key: const Key('live_spotlight_btn'),
                    style: FilledButton.styleFrom(
                      backgroundColor: _spotlightActive
                          ? const Color(0xFFF59E0B)
                          : const Color(0xFF1E293B),
                      foregroundColor:
                          _spotlightActive ? Colors.black : Colors.white,
                      side: BorderSide(
                        color: _spotlightActive
                            ? const Color(0xFFF59E0B)
                            : const Color(0xFF10B981),
                      ),
                      padding: const EdgeInsets.symmetric(
                        horizontal: 16,
                        vertical: 12,
                      ),
                    ),
                    onPressed: _webcam.isReady ? _toggleSpotlight : null,
                    icon: Icon(
                      _spotlightActive
                          ? Icons.center_focus_weak
                          : Icons.center_focus_strong,
                    ),
                    label: Text(
                      _spotlightActive ? 'Stop Live' : 'Live Shutter',
                      style: const TextStyle(fontWeight: FontWeight.w700),
                    ),
                  ),
                FilledButton.icon(
                  key: const Key('shutter_btn'),
                  style: FilledButton.styleFrom(
                    backgroundColor: const Color(0xFF10B981),
                    foregroundColor: Colors.black,
                    padding: const EdgeInsets.symmetric(
                      horizontal: 18,
                      vertical: 12,
                    ),
                  ),
                  onPressed: _webcam.isReady ? _onShutterPressed : null,
                  icon: const Icon(Icons.camera_alt),
                  label: const Text(
                    'Shutter',
                    style: TextStyle(fontWeight: FontWeight.w700),
                  ),
                ),
                if (_savedMenus.isNotEmpty || _savedOrders.isNotEmpty)
                  OutlinedButton.icon(
                    key: const Key('preview_saved_menus_btn'),
                    style: OutlinedButton.styleFrom(
                      foregroundColor: Colors.white,
                      side: const BorderSide(color: Colors.white38),
                      padding: const EdgeInsets.symmetric(
                        horizontal: 12,
                        vertical: 12,
                      ),
                    ),
                    onPressed: () => _openSavedMenusSheet(
                      initialTab: _savedMenus.isEmpty ? 1 : 0,
                    ),
                    icon: const Icon(Icons.history, size: 18),
                    label: Text('History (${_savedMenus.length + _savedOrders.length})'),
                  ),
                if (_orderEntries.isNotEmpty)
                  FilledButton(
                    key: const Key('preview_order_btn'),
                    style: FilledButton.styleFrom(
                      backgroundColor: const Color(0xFF065F46),
                      padding: const EdgeInsets.symmetric(
                        horizontal: 12,
                        vertical: 12,
                      ),
                    ),
                    onPressed: _openOrderTracker,
                    child: Text('🧾 ¥$_orderTotalJpy'),
                  ),
              ],
            ),
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildSpotlightCard(_SpotlightCardState card) {
    final items = card.items;
    final timingText = card.timingText;
    final isPaused = card.isPaused;
    final error = card.error;

    return Container(
      key: const Key('live_spotlight_card'),
      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 10),
      decoration: BoxDecoration(
        color: const Color(0xE60F172A),
        borderRadius: BorderRadius.circular(14),
        border: Border.all(
          color: isPaused ? Colors.amberAccent : const Color(0xFF10B981),
          width: 1.4,
        ),
      ),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Icon(
                isPaused ? Icons.pause_circle : Icons.bolt,
                size: 16,
                color: isPaused ? Colors.amberAccent : const Color(0xFF10B981),
              ),
              const SizedBox(width: 6),
              Expanded(
                child: Text(
                  isPaused ? 'Frozen (tap Resume) • $timingText' : timingText,
                  style: const TextStyle(
                    color: Colors.white70,
                    fontSize: 11,
                    fontWeight: FontWeight.w600,
                  ),
                  overflow: TextOverflow.ellipsis,
                ),
              ),
              InkWell(
                key: const Key('spotlight_pause_btn'),
                onTap: () => _toggleSpotlightPause(),
                child: Padding(
                  padding:
                      const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
                  child: Text(
                    isPaused ? 'Resume' : 'Freeze',
                    style: const TextStyle(
                      color: Colors.amberAccent,
                      fontSize: 12,
                      fontWeight: FontWeight.w700,
                    ),
                  ),
                ),
              ),
            ],
          ),
          const SizedBox(height: 6),
          if (error != null)
            Text(
              'Live Shutter error: $error',
              style: const TextStyle(color: Colors.redAccent, fontSize: 12),
              maxLines: 2,
              overflow: TextOverflow.ellipsis,
            )
          else if (items.isEmpty)
            const Text(
              'Aim at menu items and hold steady (~0.5s)... Tap screen to freeze.',
              style: TextStyle(color: Colors.white60, fontSize: 13),
            )
          else
            ConstrainedBox(
              constraints: const BoxConstraints(maxHeight: 220),
              child: SingleChildScrollView(
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    for (var i = 0; i < items.length; i++) ...[
                      if (i > 0)
                        const SizedBox(height: 6),
                      Builder(
                        builder: (_) {
                          final slotCol = highlightColorForSlot(
                            i,
                            colorblindMode: _settings.colorblindMode,
                          );
                          return Container(
                            padding: const EdgeInsets.only(left: 8),
                            decoration: BoxDecoration(
                              border: Border(
                                left: BorderSide(color: slotCol, width: 4),
                              ),
                            ),
                            child: Column(
                              crossAxisAlignment: CrossAxisAlignment.start,
                              children: [
                                Row(
                                  children: [
                                    if (_settings.colorblindMode)
                                      Container(
                                        margin: const EdgeInsets.only(right: 6),
                                        padding: const EdgeInsets.symmetric(
                                          horizontal: 5,
                                          vertical: 1,
                                        ),
                                        decoration: BoxDecoration(
                                          color: slotCol,
                                          borderRadius:
                                              BorderRadius.circular(5),
                                        ),
                                        child: Text(
                                          '${(i % 5) + 1}',
                                          style: const TextStyle(
                                            color: Colors.black,
                                            fontSize: 10,
                                            fontWeight: FontWeight.w900,
                                          ),
                                        ),
                                      ),
                                    Expanded(
                                      child: Text(
                                        items[i].japanese,
                                        style: const TextStyle(
                                          color: Colors.white,
                                          fontSize: 15,
                                          fontWeight: FontWeight.w700,
                                        ),
                                      ),
                                    ),
                                  ],
                                ),
                                if (items[i].english.isNotEmpty)
                                  Padding(
                                    padding: const EdgeInsets.only(top: 2),
                                    child: Text(
                                      items[i].english,
                                      style: const TextStyle(
                                        color: Color(0xFF34D399),
                                        fontSize: 14,
                                        fontWeight: FontWeight.w600,
                                      ),
                                    ),
                                  ),
                              ],
                            ),
                          );
                        },
                      ),
                    ],
                  ],
                ),
              ),
            ),
        ],
      ),
    );
  }

  Widget _buildResultView() {
    final run = _activeRun;
    final imgBytes = _stillImageBytes!;
    final srcSize = _stillImageSize ?? const Size(1, 1);
    final isScanning = run == null || !run.isTerminal;

    return Column(
      children: [
        if (_settings.developerMode)
          _buildTimingHeader(run)
        else if (isScanning)
          const LinearProgressIndicator(minHeight: 3),
        if (_pendingPriceTapDish != null)
          _buildModeBanner(
            '🎯 Tap a gold price tag on the menu for "${_pendingPriceTapDish!.japanese}"',
            onCancel: () => setState(() => _pendingPriceTapDish = null),
          )
        else if (_pendingMergeTargetDish != null)
          _buildModeBanner(
            '＋ Tap another dish box to merge with "${_pendingMergeTargetDish!.japanese}"',
            onCancel: () => setState(() => _pendingMergeTargetDish = null),
          ),
        if (run != null && run.status == 'failed')
          Container(
            key: const Key('run_failed_error_banner'),
            width: double.infinity,
            color: const Color(0xFF991B1B),
            padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 8),
            child: SelectableText(
              'Run failed (stage: ${run.stage}): ${run.error ?? "Unknown error"}',
              style: const TextStyle(
                color: Colors.white,
                fontWeight: FontWeight.w600,
                fontSize: 13,
              ),
            ),
          ),
        Expanded(
          child: LayoutBuilder(
            builder: (context, constraints) {
              final vp = Size(constraints.maxWidth, constraints.maxHeight);
              final xform = ImageViewportTransform.contain(
                sourceSize: srcSize,
                viewportSize: vp,
              );
              final panelH = math.min(
                vp.height * 0.65,
                math.max(180.0, vp.height * 0.44),
              );
              return Stack(
                children: [
                  // Fixed full-height InteractiveViewer -> ZERO box drift when 40% panel opens,
                  // with bottom boundaryMargin equal to panel height so users can pan the bottom
                  // part of the menu up into view above the 40% panel!
                  Positioned.fill(
                    child: Container(
                      color: Colors.black,
                      child: InteractiveViewer(
                        transformationController: _viewerCtrl,
                        minScale: 1.0,
                        maxScale: 5.0,
                        boundaryMargin: EdgeInsets.only(
                          bottom: _panelOpen ? panelH : 0.0,
                        ),
                        child: GestureDetector(
                          key: const Key('still_image_canvas'),
                          onTapUp: (details) {
                            if (_dishes.isEmpty && _prices.isEmpty) return;
                            final srcPt =
                                xform.viewportToSource(details.localPosition);
                            _handleCanvasTap(srcPt);
                          },
                          child: Stack(
                            fit: StackFit.expand,
                            children: [
                              Image.memory(imgBytes, fit: BoxFit.contain),
                              AnimatedBuilder(
                                animation: Listenable.merge([
                                  _scanAnimCtrl,
                                  _shineAnimCtrl,
                                ]),
                                builder: (_, _) => CustomPaint(
                                  painter: _ProductionBoxesPainter(
                                    dishes: _dishes,
                                    prices: _prices,
                                    transform: xform,
                                    selectedDishId: _selectedDishId,
                                    activeTargetDishId:
                                        _pendingPriceTapDish?.id ??
                                            _pendingMergeTargetDish?.id,
                                    visibleSlots: _panelOpen
                                        ? _visibleSlots
                                        : const {},
                                    colorblindMode: _settings.colorblindMode,
                                    overlayEnabled: false,
                                    targetLanguage: _settings.targetLanguage,
                                    currency: _settings.preferredCurrency,
                                    currencyService: _currencyService,
                                    priceTapMode: _pendingPriceTapDish != null,
                                    isScanning: isScanning,
                                    scanProgress: _scanAnimCtrl.value,
                                    shineProgress: _shineAnimCtrl.isAnimating
                                        ? _shineAnimCtrl.value
                                        : -1.0,
                                  ),
                                ),
                              ),
                            ],
                          ),
                        ),
                      ),
                    ),
                  ),
                  // 40%-height slide-up Translation Panel (overlays bottom without resizing canvas)
                  if (_panelOpen && _dishes.isNotEmpty)
                    Positioned(
                      left: 0,
                      right: 0,
                      bottom: 0,
                      height: panelH,
                      child: TranslationBottomPanel(
                        dishes: _dishes,
                        selectedDishId: _selectedDishId,
                        colorblindMode: _settings.colorblindMode,
                        alwaysShowMaskButton: _settings.alwaysShowMaskButton,
                        orderTotalJpy: _orderTotalJpy,
                        orderCount: _orderEntries.length,
                        targetLanguage: _settings.targetLanguage,
                        onVisibleSlotsChanged: (slots) {
                          if (mounted) setState(() => _visibleSlots = slots);
                        },
                        onSelectDish: (id) =>
                            setState(() => _selectedDishId = id),
                        onDismiss: () => setState(() {
                          _panelOpen = false;
                          _visibleSlots = const {};
                        }),
                        onOpenOrderForDish: _openOrderForDish,
                        onOpenOrderSheet: _openOrderTracker,
                        onOpenReport: _openReportSheet,
                        onRequestAppleTranslate: _handleAppleTranslateDish,
                        onSearchMaskPattern: _handleSearchMaskPattern,
                        onApplyMaskResult: _handleApplyMaskResult,
                      ),
                    ),
                ],
              );
            },
          ),
        ),
        Container(
          color: const Color(0xFF0F172A),
          child: SafeArea(
            top: false,
            child: Padding(
              padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 8),
              child: Row(
                children: [
                  OutlinedButton(
                    key: const Key('retake_btn'),
                    style: OutlinedButton.styleFrom(
                      foregroundColor: Colors.white,
                      side: const BorderSide(color: Colors.white54),
                      padding: const EdgeInsets.symmetric(
                        horizontal: 12,
                        vertical: 8,
                      ),
                      minimumSize: const Size(44, 38),
                    ),
                    onPressed: _onRetake,
                    child: const Icon(Icons.arrow_back, size: 20),
                  ),
                  if (_savedMenus.isNotEmpty || _savedOrders.isNotEmpty) ...[
                    const SizedBox(width: 6),
                    IconButton(
                      key: const Key('result_saved_menus_btn'),
                      tooltip: 'History (${_savedMenus.length} menus, ${_savedOrders.length} orders)',
                      onPressed: () => _openSavedMenusSheet(
                        initialTab: _savedMenus.isEmpty ? 1 : 0,
                      ),
                      icon: const Icon(Icons.history, color: Colors.white70),
                    ),
                  ],
                  const SizedBox(width: 6),
                  if (run != null && !run.isTerminal)
                    FilledButton.tonalIcon(
                      key: const Key('cancel_run_btn'),
                      onPressed: _onCancelRun,
                      icon: const Icon(Icons.stop_circle_outlined, size: 18),
                      label: const Text('Cancel'),
                    ),
                  const Spacer(),
                  if (_dishes.isNotEmpty && !_panelOpen)
                    FilledButton.tonal(
                      key: const Key('open_panel_btn'),
                      style: FilledButton.styleFrom(
                        padding: const EdgeInsets.symmetric(
                          horizontal: 12,
                          vertical: 8,
                        ),
                        minimumSize: const Size(0, 38),
                      ),
                      onPressed: () => setState(() {
                        _panelOpen = true;
                        _selectedDishId ??= _dishes.first.id;
                      }),
                      child: Row(
                        mainAxisSize: MainAxisSize.min,
                        children: [
                          const Icon(Icons.list_alt, size: 17),
                          const SizedBox(width: 4),
                          Text('(${_dishes.length})'),
                        ],
                      ),
                    ),
                  if (_orderEntries.isNotEmpty) ...[
                    const SizedBox(width: 6),
                    FilledButton(
                      key: const Key('footer_order_btn'),
                      style: FilledButton.styleFrom(
                        backgroundColor: const Color(0xFF065F46),
                        padding: const EdgeInsets.symmetric(
                          horizontal: 10,
                          vertical: 8,
                        ),
                        minimumSize: const Size(0, 38),
                      ),
                      onPressed: _openOrderTracker,
                      child: Text('🧾 ¥$_orderTotalJpy'),
                    ),
                  ],
                ],
              ),
            ),
          ),
        ),
      ],
    );
  }

  Widget _buildModeBanner(String text, {required VoidCallback onCancel}) {
    return Container(
      width: double.infinity,
      color: const Color(0xFF0369A1),
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
      child: Row(
        children: [
          Expanded(
            child: Text(
              text,
              style: const TextStyle(
                color: Colors.white,
                fontSize: 12,
                fontWeight: FontWeight.w700,
              ),
            ),
          ),
          TextButton(
            onPressed: onCancel,
            child: const Text('Cancel', style: TextStyle(color: Colors.white)),
          ),
        ],
      ),
    );
  }

  String _formatCacheBadge(PageRun run) {
    if (run.cacheStatus == 'reused_cached_logits' || run.reusedCachedLogits) {
      return 'Cache: Reused Cached Logits';
    }
    if (run.cacheStatus == 'reused_raw_detections_fresh_ocr' ||
        run.reusedCachedDetections) {
      return 'Cache: Reused Detections + Fresh OCR';
    }
    if (run.cacheStatus == 'fresh_full_inference') {
      return 'Cache: Fresh Full Inference';
    }
    return 'Cache: ${run.cacheStatus}';
  }

  Widget _buildTimingHeader(PageRun? run) {
    final liveClientMs = _clientEndToEndMs ??
        (_clientStopwatch != null ? _elapsedMs(_clientStopwatch!) : null);
    final clientText = liveClientMs != null
        ? '${(liveClientMs / 1000.0).toStringAsFixed(2)}s'
        : '...';

    if (run == null) {
      return Container(
        width: double.infinity,
        color: const Color(0xFFF1F5F9),
        padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 6),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              'Client $_clientActionLabel: $clientText (uploading...)',
              key: const Key('client_end_to_end_text'),
              style: const TextStyle(fontWeight: FontWeight.w700, fontSize: 13),
            ),
            const SizedBox(height: 4),
            const LinearProgressIndicator(minHeight: 3),
          ],
        ),
      );
    }
    final t = run.timingsMs;
    final c = run.counts;
    final doneN = c.completedCrops + c.failedCrops;
    final totalN = c.postprocessedLines;
    final srvReqMs = t.serverRequestTotalMs ?? t.totalWallMs;
    final srvPipeMs = t.serverPipelineWallMs;
    final srvReqText = srvReqMs != null
        ? '${(srvReqMs / 1000.0).toStringAsFixed(2)}s'
        : 'running (${run.stage})...';
    final srvPipeText =
        srvPipeMs != null ? '${(srvPipeMs / 1000.0).toStringAsFixed(2)}s' : '...';
    final cacheBadge = _formatCacheBadge(run);

    return Container(
      width: double.infinity,
      color: const Color(0xFFF1F5F9),
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 5),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Wrap(
            spacing: 10,
            runSpacing: 3,
            crossAxisAlignment: WrapCrossAlignment.center,
            children: [
              Text(
                'Client $_clientActionLabel: $clientText',
                key: const Key('client_end_to_end_text'),
                style:
                    const TextStyle(fontWeight: FontWeight.w700, fontSize: 13),
              ),
              Text(
                'Server Req: $srvReqText (Pipeline: $srvPipeText)',
                key: const Key('page_total_time_text'),
                style:
                    const TextStyle(fontWeight: FontWeight.w600, fontSize: 12),
              ),
              Container(
                key: const Key('cache_status_badge'),
                padding: const EdgeInsets.symmetric(horizontal: 7, vertical: 2),
                decoration: BoxDecoration(
                  color: run.reusedCachedLogits
                      ? const Color(0xFFDCFCE7)
                      : const Color(0xFFE2E8F0),
                  borderRadius: BorderRadius.circular(10),
                ),
                child: Text(
                  cacheBadge,
                  style: const TextStyle(
                    fontSize: 11,
                    fontWeight: FontWeight.w600,
                  ),
                ),
              ),
              Text(
                'Lines: $doneN/$totalN',
                style: const TextStyle(fontSize: 12),
              ),
              TextButton.icon(
                key: const Key('toggle_timings_btn'),
                style: TextButton.styleFrom(
                  padding: const EdgeInsets.symmetric(horizontal: 6),
                  minimumSize: const Size(0, 26),
                ),
                onPressed: () =>
                    setState(() => _timingsExpanded = !_timingsExpanded),
                icon: Icon(
                  _timingsExpanded ? Icons.expand_less : Icons.expand_more,
                  size: 16,
                ),
                label: const Text('Details', style: TextStyle(fontSize: 12)),
              ),
            ],
          ),
          if (!run.isTerminal)
            LinearProgressIndicator(
              value: totalN > 0 ? doneN / totalN : null,
              minHeight: 3,
            ),
          if (_timingsExpanded) ...[
            const Divider(height: 10),
            Wrap(
              spacing: 14,
              runSpacing: 4,
              children: [
                Text(
                  'Client Monotonic (ms): action=$_clientActionLabel | capture/encode=${_clientCaptureEncodeMs?.toStringAsFixed(1) ?? "-"} | uploadAck=${_clientUploadAckMs?.toStringAsFixed(1) ?? "-"} | endToEnd=${liveClientMs?.toStringAsFixed(1) ?? "-"}',
                  key: const Key('client_timing_details_text'),
                  style: const TextStyle(fontSize: 11),
                ),
                Text(
                  'Status: ${run.status} (${run.coldOrWarm}, ${run.cacheStatus})',
                  style: const TextStyle(fontSize: 11),
                ),
                Text(
                  'Server Monotonic (ms): reqTotal=${srvReqMs ?? "-"} | pipelineWall=${srvPipeMs ?? "-"} | detect=${t.detectMs} | post=${t.postprocessMs} | rec=${t.recognizeMs} | lm=${t.decodeMs} | lookup=${t.lookupMs}',
                  style: const TextStyle(fontSize: 11),
                ),
              ],
            ),
          ],
        ],
      ),
    );
  }
}

/// Shared axis-aligned translation overlay pill:
/// - Allows text to overflow beyond its own box boundary as long as it does NOT
///   touch any other box or any already-placed overlay pill in [obstacles].
/// - Vertical CJK/Korean: stacked vertical column; vertical Latin: 90° rotated strip;
///   horizontal: horizontal pill.
Rect? _drawAxisAlignedOverlay(
  Canvas canvas,
  List<Offset> pts,
  String text, {
  required bool isVertical,
  required String targetLanguage,
  Rect? boundsRect,
  List<Rect> obstacles = const [],
}) {
  final trimmed = text.trim();
  if (trimmed.isEmpty || pts.isEmpty) return null;
  final minX = pts.map((p) => p.dx).reduce(math.min);
  final maxX = pts.map((p) => p.dx).reduce(math.max);
  final minY = pts.map((p) => p.dy).reduce(math.min);
  final maxY = pts.map((p) => p.dy).reduce(math.max);
  final boxW = math.max(12.0, maxX - minX);
  final boxH = math.max(12.0, maxY - minY);
  final verticalLayout = isVertical || boxH > boxW * 1.25;
  final isCjkOrKo = targetLanguage == 'zh-Hans' ||
      targetLanguage == 'zh-Hant' ||
      targetLanguage == 'ko' ||
      RegExp(r'[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]').hasMatch(trimmed);

  // Helper: compute max downward extent from (left..right, top) before hitting any obstacle or bounds
  double maxDownExtent(double left, double right, double top, double defaultH) {
    var limit = boundsRect != null ? (boundsRect.bottom - top - 2.0) : defaultH * 2.5;
    for (final ob in obstacles) {
      if (ob.right <= left + 1.0 || ob.left >= right - 1.0) continue;
      if (ob.top >= top + 4.0) {
        limit = math.min(limit, ob.top - top - 2.0);
      }
    }
    return math.max(defaultH, limit);
  }

  // Helper: compute max rightward extent from (left, top..bottom) before hitting any obstacle or bounds
  double maxRightExtent(double left, double top, double bottom, double defaultW) {
    var limit = boundsRect != null ? (boundsRect.right - left - 2.0) : defaultW * 2.5;
    for (final ob in obstacles) {
      if (ob.bottom <= top + 1.0 || ob.top >= bottom - 1.0) continue;
      if (ob.left >= left + 4.0) {
        limit = math.min(limit, ob.left - left - 2.0);
      }
    }
    return math.max(defaultW, limit);
  }

  if (verticalLayout && isCjkOrKo) {
    final fontSize = (boxW * 0.72).clamp(9.5, 14.0);
    final lineStep = fontSize * 1.08;
    final pillW = math.max(boxW, fontSize + 6);
    final cx = (minX + maxX) / 2;
    final left = cx - pillW / 2;
    final availH = maxDownExtent(left, left + pillW, minY, boxH);
    final maxChars = math.max(2, ((availH - 6) / lineStep).floor());
    final runes = trimmed.runes.toList(growable: false);
    final displayChars = runes.length > maxChars
        ? [...runes.take(math.max(1, maxChars - 1)).map(String.fromCharCode), '…']
        : runes.map(String.fromCharCode).toList(growable: false);
    final tp = TextPainter(
      text: TextSpan(
        text: displayChars.join('\n'),
        style: TextStyle(
          color: Colors.white,
          fontSize: fontSize,
          height: 1.08,
          fontWeight: FontWeight.w700,
        ),
      ),
      textAlign: TextAlign.center,
      textDirection: TextDirection.ltr,
    )..layout(maxWidth: pillW);
    final finalW = math.min(pillW, tp.width + 6);
    final finalH = math.min(availH, tp.height + 6);
    final rect = Rect.fromLTWH(cx - finalW / 2, minY, finalW, finalH);
    final rrect = RRect.fromRectAndRadius(rect, const Radius.circular(4));
    canvas.drawRRect(rrect, Paint()..color = const Color(0xD90F172A));
    canvas.save();
    canvas.clipRRect(rrect);
    tp.paint(canvas, Offset(cx - tp.width / 2, minY + 3));
    canvas.restore();
    return rect;
  }

  if (verticalLayout) {
    final fontSize = (boxW * 0.56).clamp(9.0, 12.0);
    final pillThickness = fontSize + 6;
    final cx = (minX + maxX) / 2;
    final availH = maxDownExtent(
      cx - pillThickness / 2,
      cx + pillThickness / 2,
      minY,
      math.max(boxH, 40.0),
    );
    final tp = TextPainter(
      text: TextSpan(
        text: trimmed,
        style: TextStyle(
          color: Colors.white,
          fontSize: fontSize,
          fontWeight: FontWeight.w700,
        ),
      ),
      maxLines: 1,
      ellipsis: '…',
      textDirection: TextDirection.ltr,
    )..layout(maxWidth: math.max(availH - 8, 36.0));
    final pillLen = math.min(availH, tp.width + 8);
    final pillH = tp.height + 4;
    final cy = minY + pillLen / 2;
    final placed = Rect.fromCenter(
      center: Offset(cx, cy),
      width: pillH,
      height: pillLen,
    );
    canvas.save();
    canvas.translate(cx, cy);
    canvas.rotate(math.pi / 2);
    final rrect = RRect.fromRectAndRadius(
      Rect.fromCenter(center: Offset.zero, width: pillLen, height: pillH),
      const Radius.circular(4),
    );
    canvas.drawRRect(rrect, Paint()..color = const Color(0xD90F172A));
    tp.paint(canvas, Offset(-tp.width / 2, -tp.height / 2));
    canvas.restore();
    return placed;
  }

  // Horizontal box: allow rightward overflow until hitting another box or placed overlay
  final fontSize = (boxH * 0.58).clamp(9.5, 13.0);
  final estH = fontSize + 6;
  final availW = maxRightExtent(minX, minY, minY + estH, math.max(boxW, 48.0));
  final tp = TextPainter(
    text: TextSpan(
      text: trimmed,
      style: TextStyle(
        color: Colors.white,
        fontSize: fontSize,
        fontWeight: FontWeight.w700,
      ),
    ),
    maxLines: 1,
    ellipsis: '…',
    textDirection: TextDirection.ltr,
  )..layout(maxWidth: math.max(availW - 8, 40.0));
  final rect = Rect.fromLTWH(minX, minY, tp.width + 8, tp.height + 4);
  canvas.drawRRect(
    RRect.fromRectAndRadius(rect, const Radius.circular(4)),
    Paint()..color = const Color(0xD90F172A),
  );
  tp.paint(canvas, Offset(minX + 4, minY + 2));
  return rect;
}

void _drawSharedCornerBadge(
  Canvas canvas,
  Offset anchor,
  String text,
  Color bg,
) {
  const r = 9.0;
  canvas.drawCircle(anchor, r, Paint()..color = bg);
  canvas.drawCircle(
    anchor,
    r,
    Paint()
      ..color = Colors.black
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1.2,
  );
  final tp = TextPainter(
    text: TextSpan(
      text: text,
      style: const TextStyle(
        color: Colors.black,
        fontSize: 10,
        fontWeight: FontWeight.w900,
      ),
    ),
    textDirection: TextDirection.ltr,
  )..layout();
  tp.paint(canvas, anchor - Offset(tp.width / 2, tp.height / 2));
}

class _ProductionBoxesPainter extends CustomPainter {
  const _ProductionBoxesPainter({
    required this.dishes,
    required this.prices,
    required this.transform,
    required this.selectedDishId,
    required this.activeTargetDishId,
    required this.visibleSlots,
    required this.colorblindMode,
    required this.overlayEnabled,
    required this.targetLanguage,
    required this.currency,
    required this.currencyService,
    required this.priceTapMode,
    required this.isScanning,
    required this.scanProgress,
    required this.shineProgress,
  });

  final List<SplitDishBox> dishes;
  final List<SplitPriceBox> prices;
  final ImageViewportTransform transform;
  final String? selectedDishId;
  final String? activeTargetDishId;
  final Map<String, int> visibleSlots;
  final bool colorblindMode;
  final bool overlayEnabled;
  final String targetLanguage;
  final String currency;
  final CurrencyRateService currencyService;
  final bool priceTapMode;
  final bool isScanning;
  final double scanProgress;
  final double shineProgress;

  @override
  void paint(Canvas canvas, Size size) {
    // 1. Draw dish boxes
    for (final d in dishes) {
      if (d.polygon.length < 3) continue;
      final pts = transform.polygonToViewport(d.polygon);
      final path = _polygonPath(pts);
      final slot = visibleSlots[d.id];
      final isSelected = d.id == selectedDishId;
      final isActiveTarget = d.id == activeTargetDishId;

      // Compute first-detection cyan shine wave intensity based on box vertical center
      double shineAlpha = 0.0;
      if (shineProgress >= 0.0 && size.height > 0) {
        final cy =
            pts.fold<double>(0.0, (s, p) => s + p.dy) / pts.length / size.height;
        final dist = (shineProgress - cy).abs();
        if (dist < 0.22) {
          shineAlpha = (1.0 - dist / 0.22).clamp(0.0, 1.0);
        }
      }

      if (isActiveTarget) {
        // Vivid highlight during Tap Price Tag / Merge Another Box mode!
        const targetCol = Color(0xFF22D3EE);
        canvas.drawPath(
          path,
          Paint()
            ..color = targetCol.withValues(alpha: 0.34)
            ..style = PaintingStyle.fill,
        );
        canvas.drawPath(
          path,
          Paint()
            ..color = Colors.black.withValues(alpha: 0.75)
            ..strokeWidth = 6.0
            ..style = PaintingStyle.stroke,
        );
        canvas.drawPath(
          path,
          Paint()
            ..color = targetCol
            ..strokeWidth = 3.6
            ..style = PaintingStyle.stroke,
        );
      } else if (slot != null) {
        final col =
            highlightColorForSlot(slot, colorblindMode: colorblindMode);
        canvas.drawPath(
          path,
          Paint()
            ..color = col.withValues(alpha: isSelected ? 0.30 : 0.18)
            ..style = PaintingStyle.fill,
        );
        // Dark contrast halo + vivid colored border
        canvas.drawPath(
          path,
          Paint()
            ..color = Colors.black.withValues(alpha: 0.65)
            ..strokeWidth = (isSelected ? 5.2 : 4.0)
            ..style = PaintingStyle.stroke,
        );
        canvas.drawPath(
          path,
          Paint()
            ..color = col
            ..strokeWidth = (isSelected ? 3.2 : 2.4)
            ..style = PaintingStyle.stroke,
        );
        if (colorblindMode) {
          _drawSharedCornerBadge(canvas, pts.first, '${slot + 1}', col);
        }
      } else {
        // High-contrast pearl-white default box with dark halo (distinct from all 5 highlight colors)
        canvas.drawPath(
          path,
          Paint()
            ..color = Colors.black.withValues(alpha: 0.60)
            ..strokeWidth = 3.2
            ..style = PaintingStyle.stroke,
        );
        canvas.drawPath(
          path,
          Paint()
            ..color = const Color(0xFFF8FAFC)
            ..strokeWidth = 1.6
            ..style = PaintingStyle.stroke,
        );
      }

      if (shineAlpha > 0.02) {
        canvas.drawPath(
          path,
          Paint()
            ..color = const Color(0xFF22D3EE).withValues(alpha: shineAlpha * 0.45)
            ..style = PaintingStyle.fill,
        );
        canvas.drawPath(
          path,
          Paint()
            ..color = const Color(0xFF22D3EE).withValues(alpha: shineAlpha)
            ..strokeWidth = 3.0
            ..style = PaintingStyle.stroke,
        );
      }

      if (overlayEnabled && d.translation.isNotEmpty) {
        _drawAxisAlignedOverlay(
          canvas,
          pts,
          d.translation,
          isVertical: d.isVertical,
          targetLanguage: targetLanguage,
        );
      }
    }

    // 2. Draw individual price boxes (dashed gold; highlighted when in Tap Price Tag mode)
    for (final p in prices) {
      if (p.polygon.length < 3) continue;
      final pts = transform.polygonToViewport(p.polygon);
      final path = _polygonPath(pts);
      final gold =
          priceTapMode ? const Color(0xFFFDE047) : const Color(0xFFF59E0B);
      canvas.drawPath(
        path,
        Paint()
          ..color = gold.withValues(alpha: priceTapMode ? 0.28 : 0.14)
          ..style = PaintingStyle.fill,
      );
      canvas.drawPath(
        path,
        Paint()
          ..color = gold
          ..strokeWidth = priceTapMode ? 2.6 : 1.5
          ..style = PaintingStyle.stroke,
      );

      // Currency overwrite on price box using compact symbol (no CN/HK/NT) and
      // matching original price box orientation (vertical stacking e.g. ¥\n3\n.\n0\n8).
      if (currency != 'JPY' && !p.numericDisagreement && p.confidence >= 0.85) {
        final label = currencyService.formatJpyCompact(p.priceJpy, currency);
        _drawPriceBadge(canvas, pts, label, isVertical: p.isVertical);
      }
    }

    // 3. Cyan top-to-bottom scanning beam while processing
    if (isScanning && size.height > 0) {
      final y = scanProgress * size.height;
      final gradRect = Rect.fromLTWH(0, y - 28, size.width, 32);
      canvas.drawRect(
        gradRect,
        Paint()
          ..shader = const LinearGradient(
            begin: Alignment.topCenter,
            end: Alignment.bottomCenter,
            colors: [Color(0x0022D3EE), Color(0x8822D3EE)],
          ).createShader(gradRect),
      );
      canvas.drawLine(
        Offset(0, y),
        Offset(size.width, y),
        Paint()
          ..color = const Color(0xFF22D3EE)
          ..strokeWidth = 2.6,
      );
    }
  }

  Path _polygonPath(List<Offset> pts) {
    final path = Path()..moveTo(pts.first.dx, pts.first.dy);
    for (var i = 1; i < pts.length; i++) {
      path.lineTo(pts[i].dx, pts[i].dy);
    }
    path.close();
    return path;
  }

  void _drawPriceBadge(
    Canvas canvas,
    List<Offset> pts,
    String text, {
    required bool isVertical,
  }) {
    final minX = pts.map((p) => p.dx).reduce(math.min);
    final maxX = pts.map((p) => p.dx).reduce(math.max);
    final minY = pts.map((p) => p.dy).reduce(math.min);
    final maxY = pts.map((p) => p.dy).reduce(math.max);
    final boxW = math.max(10.0, maxX - minX);
    final boxH = math.max(10.0, maxY - minY);
    final verticalBadge = isVertical || boxH > boxW * 1.25;

    if (verticalBadge) {
      // Stack digits/symbol vertically (e.g. ¥\n3\n.\n0\n8) to match original vertical price box
      final chars = text.runes.map(String.fromCharCode).join('\n');
      final fontSize = (boxW * 0.72).clamp(8.5, 12.0);
      final tp = TextPainter(
        text: TextSpan(
          text: chars,
          style: TextStyle(
            color: Colors.black,
            fontSize: fontSize,
            height: 0.96,
            fontWeight: FontWeight.w800,
          ),
        ),
        textAlign: TextAlign.center,
        textDirection: TextDirection.ltr,
      )..layout(maxWidth: math.max(boxW, fontSize + 4));
      final pillW = math.max(tp.width + 6, fontSize + 4);
      final pillH = tp.height + 4;
      final cx = (minX + maxX) / 2;
      final rect = RRect.fromRectAndRadius(
        Rect.fromLTWH(cx - pillW / 2, minY, pillW, pillH),
        const Radius.circular(4),
      );
      canvas.drawRRect(rect, Paint()..color = const Color(0xFFFDE047));
      tp.paint(canvas, Offset(cx - tp.width / 2, minY + 2));
      return;
    }

    final fontSize = (boxH * 0.62).clamp(9.0, 12.0);
    final tp = TextPainter(
      text: TextSpan(
        text: text,
        style: TextStyle(
          color: Colors.black,
          fontSize: fontSize,
          fontWeight: FontWeight.w800,
        ),
      ),
      maxLines: 1,
      textDirection: TextDirection.ltr,
    )..layout();
    final rect = RRect.fromRectAndRadius(
      Rect.fromLTWH(minX, minY, tp.width + 8, tp.height + 4),
      const Radius.circular(4),
    );
    canvas.drawRRect(rect, Paint()..color = const Color(0xFFFDE047));
    tp.paint(canvas, Offset(minX + 4, minY + 2));
  }

  @override
  bool shouldRepaint(covariant _ProductionBoxesPainter old) => true;
}

class _SpotlightOverlayPainter extends CustomPainter {
  const _SpotlightOverlayPainter({
    required this.roi,
    required this.items,
    required this.isPaused,
    required this.overlayEnabled,
    required this.colorblindMode,
    required this.targetLanguage,
  });

  final Rect roi;
  final List<LiveSpotlightItem> items;
  final bool isPaused;
  final bool overlayEnabled;
  final bool colorblindMode;
  final String targetLanguage;

  @override
  void paint(Canvas canvas, Size size) {
    final box = Rect.fromLTWH(
      roi.left * size.width,
      roi.top * size.height,
      roi.width * size.width,
      roi.height * size.height,
    );
    final roiRRect = RRect.fromRectAndRadius(box, const Radius.circular(14));
    final overlayPath = Path()
      ..addRect(Offset.zero & size)
      ..addRRect(roiRRect)
      ..fillType = PathFillType.evenOdd;
    canvas.drawPath(
      overlayPath,
      Paint()..color = Colors.black.withValues(alpha: 0.48),
    );

    // Clip all live bounding boxes strictly inside the reticle so panned/shifted
    // boxes never float as ghost boxes outside the viewfinder frame!
    canvas.save();
    canvas.clipRRect(roiRRect);
    final allPolyPts = <List<Offset>>[];
    final allBoxRects = <Rect>[];
    for (final item in items) {
      if (item.normalizedPolygon.length < 3) {
        allPolyPts.add(const []);
        allBoxRects.add(Rect.zero);
        continue;
      }
      final pts = item.normalizedPolygon
          .map((p) => Offset(p[0] * size.width, p[1] * size.height))
          .toList(growable: false);
      allPolyPts.add(pts);
      final minX = pts.map((p) => p.dx).reduce(math.min);
      final maxX = pts.map((p) => p.dx).reduce(math.max);
      final minY = pts.map((p) => p.dy).reduce(math.min);
      final maxY = pts.map((p) => p.dy).reduce(math.max);
      allBoxRects.add(Rect.fromLTRB(minX, minY, maxX, maxY));
    }

    // Pass 1: Draw all live polygons & colorblind badges
    for (var idx = 0; idx < items.length; idx++) {
      final pts = allPolyPts[idx];
      if (pts.length < 3) continue;
      final path = Path()..moveTo(pts.first.dx, pts.first.dy);
      for (var i = 1; i < pts.length; i++) {
        path.lineTo(pts[i].dx, pts[i].dy);
      }
      path.close();

      final col = highlightColorForSlot(idx, colorblindMode: colorblindMode);
      canvas.drawPath(
        path,
        Paint()
          ..color = col.withValues(alpha: 0.22)
          ..style = PaintingStyle.fill,
      );
      canvas.drawPath(
        path,
        Paint()
          ..color = Colors.black.withValues(alpha: 0.60)
          ..strokeWidth = 4.0
          ..style = PaintingStyle.stroke,
      );
      canvas.drawPath(
        path,
        Paint()
          ..color = col
          ..strokeWidth = 2.4
          ..style = PaintingStyle.stroke,
      );
      if (colorblindMode) {
        _drawSharedCornerBadge(canvas, pts.first, '${(idx % 5) + 1}', col);
      }
    }

    // Pass 2: Draw collision-aware overlay pills (allowed to overflow into free space
    // without touching other boxes or already-placed overlays)
    if (overlayEnabled) {
      final placedOverlays = <Rect>[];
      for (var idx = 0; idx < items.length; idx++) {
        final pts = allPolyPts[idx];
        final item = items[idx];
        if (pts.length < 3 || item.english.isEmpty) continue;
        final br = allBoxRects[idx];
        final isVert = br.height > br.width * 1.25;
        final obstacles = <Rect>[
          for (var j = 0; j < allBoxRects.length; j++)
            if (j != idx && !allBoxRects[j].isEmpty) allBoxRects[j],
          ...placedOverlays,
        ];
        final placed = _drawAxisAlignedOverlay(
          canvas,
          pts,
          item.english,
          isVertical: isVert,
          targetLanguage: targetLanguage,
          boundsRect: box,
          obstacles: obstacles,
        );
        if (placed != null) {
          placedOverlays.add(placed);
        }
      }
    }
    canvas.restore();

    final borderColor = isPaused ? Colors.amberAccent : const Color(0xFF10B981);
    final bracketPaint = Paint()
      ..color = borderColor
      ..strokeWidth = 3.2
      ..style = PaintingStyle.stroke
      ..strokeCap = StrokeCap.round;
    const corner = 22.0;
    canvas.drawLine(box.topLeft, box.topLeft + const Offset(corner, 0), bracketPaint);
    canvas.drawLine(box.topLeft, box.topLeft + const Offset(0, corner), bracketPaint);
    canvas.drawLine(box.topRight, box.topRight + const Offset(-corner, 0), bracketPaint);
    canvas.drawLine(box.topRight, box.topRight + const Offset(0, corner), bracketPaint);
    canvas.drawLine(box.bottomLeft, box.bottomLeft + const Offset(corner, 0), bracketPaint);
    canvas.drawLine(box.bottomLeft, box.bottomLeft + const Offset(0, -corner), bracketPaint);
    canvas.drawLine(box.bottomRight, box.bottomRight + const Offset(-corner, 0), bracketPaint);
    canvas.drawLine(box.bottomRight, box.bottomRight + const Offset(0, -corner), bracketPaint);
  }

  @override
  bool shouldRepaint(covariant _SpotlightOverlayPainter old) =>
      old.roi != roi ||
      old.items != items ||
      old.isPaused != isPaused ||
      old.overlayEnabled != overlayEnabled ||
      old.colorblindMode != colorblindMode ||
      old.targetLanguage != targetLanguage;
}

class _SpotlightOverlayState {
  const _SpotlightOverlayState({
    required this.items,
    required this.isPaused,
  });

  const _SpotlightOverlayState.empty()
      : items = const [],
        isPaused = false;

  final List<LiveSpotlightItem> items;
  final bool isPaused;

  bool visuallyEquals(_SpotlightOverlayState other) {
    if (isPaused != other.isPaused || items.length != other.items.length) {
      return false;
    }
    for (var i = 0; i < items.length; i++) {
      final a = items[i].normalizedPolygon;
      final b = other.items[i].normalizedPolygon;
      if (a.length != b.length) return false;
      for (var j = 0; j < a.length; j++) {
        if ((a[j][0] - b[j][0]).abs() > 0.001 ||
            (a[j][1] - b[j][1]).abs() > 0.001) {
          return false;
        }
      }
    }
    return true;
  }
}

class _SpotlightCardState {
  const _SpotlightCardState({
    required this.items,
    required this.timingText,
    required this.isPaused,
    required this.error,
  });

  const _SpotlightCardState.scanning()
      : items = const [],
        timingText = 'scanning...',
        isPaused = false,
        error = null;

  final List<LiveSpotlightItem> items;
  final String timingText;
  final bool isPaused;
  final String? error;

  static bool sameItemsText(
    List<LiveSpotlightItem> a,
    List<LiveSpotlightItem> b,
  ) {
    if (a.length != b.length) return false;
    for (var i = 0; i < a.length; i++) {
      if (a[i].japanese != b[i].japanese ||
          a[i].english != b[i].english ||
          a[i].reading != b[i].reading) {
        return false;
      }
    }
    return true;
  }

  bool visuallyEquals(_SpotlightCardState other) =>
      isPaused == other.isPaused &&
      timingText == other.timingText &&
      error == other.error &&
      sameItemsText(items, other.items);
}
