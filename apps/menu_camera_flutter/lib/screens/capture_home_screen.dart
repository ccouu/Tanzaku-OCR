/// Main Capture-First Stage 4 Screen:
/// - Preview Mode: live webcam preview (exact videoWidth x videoHeight shutter snapshot)
///   + Import Menu Image button + Settings button. Zero continuous live YOLO/OCR.
/// - Result Mode: frozen still image with interactive tappable polygons, real-time
///   progress & Cancel, prominent whole-page wall time + expandable stage/cache timings,
///   cached JP+English popup on tap, explicit Reprocess on settings change, and Retake.
library;

import 'dart:async';
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:file_picker/file_picker.dart';
import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:material_ui/material_ui.dart';

import '../geometry/overlay_geometry.dart';
import '../models/contracts.dart';
import '../services/menu_backend.dart';
import '../services/settings_store.dart';
import '../services/webcam_capture.dart';
import '../widgets/crop_popup.dart';
import '../widgets/settings_sheet.dart';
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

class _CaptureHomeScreenState extends State<CaptureHomeScreen> {
  late final WebcamController _webcam;
  AppSettings _settings = AppSettings.defaults;
  AppSettings? _runSettings;
  String _backendBanner = 'Connecting to local Python reference backend...';
  String? _errorBanner;

  // Still-image / active job state
  Uint8List? _stillImageBytes;
  Size? _stillImageSize;
  PageRun? _activeRun;
  String? _expectedRunId;
  String? _selectedCropId;
  bool _timingsExpanded = false;
  Timer? _pollTimer;
  StreamSubscription<PageRun>? _runSubscription;

  // Live Spotlight Mode state (1–3 dishes inside centered reticle, zero-PNG native ROI)
  static const double _spotRoiX = 0.14;
  static const double _spotRoiY = 0.22;
  static const double _spotRoiW = 0.72;
  static const double _spotRoiH = 0.34;
  static const int _spotTargetCadenceMs = 50;
  bool _spotlightActive = false;
  bool _spotlightPaused = false;
  bool _spotlightLoopRunning = false;
  int _spotlightUiSession = 0;
  DateTime? _spotlightLastNonEmptyAt;
  DateTime? _spotlightLastCardTimingAt;
  final ValueNotifier<_SpotlightOverlayState> _spotlightOverlayNotifier =
      ValueNotifier<_SpotlightOverlayState>(const _SpotlightOverlayState.empty());
  final ValueNotifier<_SpotlightCardState> _spotlightCardNotifier =
      ValueNotifier<_SpotlightCardState>(const _SpotlightCardState.scanning());

  // Frontend monotonic Stopwatch (independent of server clocks — zero cross-process subtraction)
  Stopwatch? _clientStopwatch;
  String _clientActionLabel = 'Shutter→Result';
  double? _clientCaptureEncodeMs;
  double? _clientUploadAckMs;
  double? _clientEndToEndMs;

  @override
  void initState() {
    super.initState();
    _backendBanner = widget.backend is IosCoreMLBackend
        ? 'Initializing iOS On-Device Core ML backend...'
        : 'Connecting to local Python reference backend...';
    _webcam = widget.webcamController ?? createWebcamController();
    _bootstrap();
  }

  Future<void> _bootstrap() async {
    final loaded = await widget.settingsStore.load();
    if (!mounted) return;
    setState(() => _settings = loaded);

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
    _spotlightOverlayNotifier.dispose();
    _spotlightCardNotifier.dispose();
    _webcam.dispose();
    super.dispose();
  }

  bool get _supportsLiveSpotlight {
    final b = widget.backend;
    return b is IosCoreMLBackend && b.supportsLiveSpotlight;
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
    _spotlightLastNonEmptyAt = null;
    _spotlightLastCardTimingAt = null;
    _spotlightOverlayNotifier.value = const _SpotlightOverlayState.empty();
    _spotlightCardNotifier.value = const _SpotlightCardState.scanning();
    setState(() {
      _spotlightActive = true;
      _spotlightPaused = false;
    });
    unawaited(_runSpotlightLoop());
  }

  void _toggleSpotlightPause() {
    _spotlightPaused = !_spotlightPaused;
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
    // 1. Update overlay CustomPaint independently (skip identical/sub-pixel jitter frames).
    if (!res.unchangedFrame) {
      final nextOverlay = _SpotlightOverlayState(
        items: res.items,
        isPaused: _spotlightPaused,
      );
      if (!_spotlightOverlayNotifier.value.visuallyEquals(nextOverlay)) {
        _spotlightOverlayNotifier.value = nextOverlay;
      }
    }

    // 2. Update translation card independently (avoid rebuilding on identical locked frames).
    final curCard = _spotlightCardNotifier.value;
    final itemsChanged = !_SpotlightCardState.sameItemsText(curCard.items, res.items);
    final timingDue = _spotlightLastCardTimingAt == null ||
        now.difference(_spotlightLastCardTimingAt!).inMilliseconds >= 300;
    final nextTiming = (itemsChanged || !res.trackedFullSkip || timingDue)
        ? _formatSpotlightTiming(res)
        : curCard.timingText;
    final nextCard = _SpotlightCardState(
      items: itemsChanged ? res.items : curCard.items,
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
          // Reject stale results if paused, stopped, or settings changed mid-flight.
          if (res.stale ||
              mySession != _spotlightUiSession ||
              _spotlightPaused ||
              snapSettings != _settings) {
            continue;
          }
          final now = DateTime.now();
          if (res.invalidated) {
            // Immediately fade/clear stale translations on tracking loss or safety threshold exceeded.
            _spotlightLastNonEmptyAt = null;
            _publishSpotlightResult(res, now);
          } else if (res.items.isNotEmpty) {
            _spotlightLastNonEmptyAt = now;
            _publishSpotlightResult(res, now);
          } else {
            // Brief 650ms hold only when not explicitly invalidated.
            final holdElapsed = _spotlightLastNonEmptyAt == null
                ? 9999
                : now.difference(_spotlightLastNonEmptyAt!).inMilliseconds;
            if (holdElapsed > 650) {
              _publishSpotlightResult(res, now);
            }
          }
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
        // Target ~50 ms tracking cadence (sleep only the remaining budget, never fixed post-sleep).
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

  double _elapsedMs(Stopwatch sw) => sw.elapsedMicroseconds / 1000.0;

  void _finishClientStopwatch(Stopwatch sw) {
    if (sw.isRunning) {
      sw.stop();
    }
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
    final snapSettings = _settings;
    setState(() {
      _errorBanner = null;
      _stillImageBytes = bytes;
      _stillImageSize = sz;
      _selectedCropId = null;
      _runSettings = snapSettings;
      _activeRun = null;
      _expectedRunId = null;
      _clientStopwatch = clientSw;
      _clientActionLabel = actionLabel;
      _clientCaptureEncodeMs = captureEncodeMs;
      _clientUploadAckMs = null;
      _clientEndToEndMs = null;
    });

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
      });
      if (!run.isTerminal) {
        _observeRun(run.runId);
      }
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _finishClientStopwatch(clientSw);
        _errorBanner = 'Capture failed: $e';
      });
    }
  }

  Future<void> _onShutterPressed() async {
    _stopSpotlight(updateUi: false);
    // Start frontend monotonic stopwatch BEFORE frame capture / inference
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
        // Start stopwatch strictly AFTER the user selects a photo (never count picker browsing time)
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
    // Start frontend monotonic stopwatch BEFORE reading file bytes / upload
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
      _selectedCropId = null;
      _runSettings = snapSettings;
      _clientStopwatch = sw;
      _clientActionLabel = 'Reprocess→Result';
      _clientCaptureEncodeMs = 0.0;
      _clientUploadAckMs = null;
      _clientEndToEndMs = null;
    });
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
      });
      if (!run.isTerminal) {
        _observeRun(run.runId);
      }
    } catch (e) {
      if (!mounted) return;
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
          });
          if (updated.isTerminal) {
            unawaited(_runSubscription?.cancel());
            _runSubscription = null;
          }
        },
        onError: (Object e) {
          if (!mounted || _expectedRunId != runId) return;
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
        });
        if (updated.isTerminal) {
          t.cancel();
        }
      } catch (e) {
        t.cancel();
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
      });
    }
  }

  void _onRetake() {
    _pollTimer?.cancel();
    unawaited(_runSubscription?.cancel());
    _runSubscription = null;
    _clientStopwatch?.stop();
    final cur = _activeRun;
    if (cur != null && !cur.isTerminal) {
      unawaited(widget.backend.cancelRun(cur.runId));
    }
    setState(() {
      _stillImageBytes = null;
      _stillImageSize = null;
      _activeRun = null;
      _expectedRunId = null;
      _selectedCropId = null;
      _runSettings = null;
      _errorBanner = null;
      _clientStopwatch = null;
      _clientCaptureEncodeMs = null;
      _clientUploadAckMs = null;
      _clientEndToEndMs = null;
    });
  }

  void _openSettings() {
    showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      builder: (_) => SettingsSheet(
        initial: _settings,
        onApply: (updated) async {
          await widget.settingsStore.save(updated);
          if (mounted) setState(() => _settings = updated);
        },
        onReset: () async {
          final def = await widget.settingsStore.reset();
          if (mounted) setState(() => _settings = def);
        },
      ),
    );
  }

  void _openCropPopup(CropResult crop) {
    setState(() => _selectedCropId = crop.cropId);
    showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      builder: (_) => CropDetailPopup(crop: crop),
    );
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

  @override
  Widget build(BuildContext context) {
    final inResultView = _stillImageBytes != null;
    final settingsChanged =
        inResultView && _runSettings != null && _runSettings != _settings;
    final isIosBackend = widget.backend is IosCoreMLBackend;

    return Scaffold(
      appBar: AppBar(
        title: const Text('Menu Camera MVP (Stage 4)'),
        backgroundColor: const Color(0xFF0F172A),
        foregroundColor: Colors.white,
        actions: [
          if (inResultView && settingsChanged)
            Padding(
              padding: const EdgeInsets.only(right: 8),
              child: FilledButton.tonalIcon(
                key: const Key('reprocess_btn'),
                onPressed: _onReprocess,
                icon: const Icon(Icons.refresh, size: 18),
                label: const Text('Reprocess'),
              ),
            ),
          if (isIosBackend)
            IconButton(
              key: const Key('diagnostics_btn'),
              icon: const Icon(Icons.bug_report_outlined),
              tooltip: 'Detector Diagnostics',
              onPressed: _openDiagnostics,
            ),
          IconButton(
            key: const Key('settings_btn'),
            icon: const Icon(Icons.tune),
            tooltip: 'Settings',
            onPressed: _openSettings,
          ),
        ],
      ),
      body: Column(
        children: [
          Container(
            width: double.infinity,
            color: const Color(0xFF1E293B),
            padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
            child: Row(
              children: [
                Expanded(
                  child: Text(
                    _backendBanner,
                    style: const TextStyle(color: Colors.white70, fontSize: 12),
                    overflow: TextOverflow.ellipsis,
                  ),
                ),
                Text(
                  'conf=${_settings.yoloConfidence.toStringAsFixed(2)} | ${_settings.decodeMode == "greedy" ? "Greedy" : "CharLM α=${_settings.charLmAlpha.toStringAsFixed(2)}"}',
                  style: const TextStyle(color: Colors.amberAccent, fontSize: 12),
                ),
              ],
            ),
          ),
          if (_errorBanner != null)
            Container(
              width: double.infinity,
              color: Colors.red.shade900,
              padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
              child: Text(_errorBanner!,
                  style: const TextStyle(color: Colors.white, fontSize: 13)),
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
                        ),
                      ),
                    ),
                  ),
                if (_webcam.isReady)
                  Positioned(
                    top: 12,
                    left: 12,
                    child: Container(
                      padding: const EdgeInsets.symmetric(
                          horizontal: 10, vertical: 4),
                      decoration: BoxDecoration(
                        color: Colors.black54,
                        borderRadius: BorderRadius.circular(6),
                      ),
                      child: Text(
                        _spotlightActive
                            ? 'Live Spotlight • ${_webcam.streamWidth}×${_webcam.streamHeight}'
                            : 'Live stream: ${_webcam.streamWidth}×${_webcam.streamHeight} (no live inference)',
                        style:
                            const TextStyle(color: Colors.white, fontSize: 12),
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
          Container(
            width: double.infinity,
            color: const Color(0xFF0F172A),
            padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 14),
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
                        horizontal: 14, vertical: 12),
                  ),
                  onPressed: _onImportImage,
                  icon: const Icon(Icons.photo_library_outlined),
                  label: const Text('Import'),
                ),
                if (_supportsLiveSpotlight)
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
                          horizontal: 16, vertical: 12),
                    ),
                    onPressed: _webcam.isReady ? _toggleSpotlight : null,
                    icon: Icon(_spotlightActive
                        ? Icons.center_focus_weak
                        : Icons.center_focus_strong),
                    label: Text(
                      _spotlightActive ? 'Stop Spotlight' : 'Live Spotlight',
                      style: const TextStyle(fontWeight: FontWeight.w700),
                    ),
                  ),
                FilledButton.icon(
                  key: const Key('shutter_btn'),
                  style: FilledButton.styleFrom(
                    backgroundColor: const Color(0xFF10B981),
                    foregroundColor: Colors.black,
                    padding: const EdgeInsets.symmetric(
                        horizontal: 18, vertical: 12),
                  ),
                  onPressed: _webcam.isReady ? _onShutterPressed : null,
                  icon: const Icon(Icons.camera_alt),
                  label: const Text('Shutter',
                      style: TextStyle(fontWeight: FontWeight.w700)),
                ),
              ],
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
                  isPaused ? 'Paused • $timingText' : timingText,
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
                onTap: _toggleSpotlightPause,
                child: Padding(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 6,
                    vertical: 2,
                  ),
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
              'Spotlight error: $error',
              style: const TextStyle(color: Colors.redAccent, fontSize: 12),
              maxLines: 2,
              overflow: TextOverflow.ellipsis,
            )
          else if (items.isEmpty)
            const Text(
              'Aim the green box at menu items and hold steady (~0.5s)...',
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
                        const Divider(height: 10, color: Colors.white12),
                      Row(
                        crossAxisAlignment: CrossAxisAlignment.baseline,
                        textBaseline: TextBaseline.alphabetic,
                        children: [
                          Flexible(
                            child: Text(
                              items[i].japanese,
                              style: const TextStyle(
                                color: Colors.white,
                                fontSize: 15,
                                fontWeight: FontWeight.w700,
                              ),
                            ),
                          ),
                          if (items[i].reading.isNotEmpty) ...[
                            const SizedBox(width: 6),
                            Text(
                              '(${items[i].reading})',
                              style: const TextStyle(
                                color: Colors.white54,
                                fontSize: 11,
                              ),
                            ),
                          ],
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

    return Column(
      children: [
        _buildTimingHeader(run),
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
              return InteractiveViewer(
                minScale: 1.0,
                maxScale: 5.0,
                child: GestureDetector(
                  key: const Key('still_image_canvas'),
                  onTapUp: (details) {
                    if (run == null || run.crops.isEmpty) return;
                    final srcPt = xform.viewportToSource(details.localPosition);
                    for (final c in run.crops) {
                      if (pointInPolygon(srcPt, c.polygon)) {
                        _openCropPopup(c);
                        return;
                      }
                    }
                  },
                  child: Stack(
                    fit: StackFit.expand,
                    children: [
                      Image.memory(imgBytes, fit: BoxFit.contain),
                      if (run != null)
                        CustomPaint(
                          painter: _BoxesPainter(
                            crops: run.crops,
                            transform: xform,
                            selectedCropId: _selectedCropId,
                          ),
                        ),
                    ],
                  ),
                ),
              );
            },
          ),
        ),
        Container(
          color: const Color(0xFF0F172A),
          padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 10),
          child: Row(
            children: [
              OutlinedButton.icon(
                key: const Key('retake_btn'),
                style: OutlinedButton.styleFrom(
                  foregroundColor: Colors.white,
                  side: const BorderSide(color: Colors.white54),
                ),
                onPressed: _onRetake,
                icon: const Icon(Icons.camera_alt_outlined),
                label: const Text('Retake'),
              ),
              const SizedBox(width: 10),
              if (run != null && !run.isTerminal)
                FilledButton.tonalIcon(
                  key: const Key('cancel_run_btn'),
                  onPressed: _onCancelRun,
                  icon: const Icon(Icons.stop_circle_outlined),
                  label: const Text('Cancel'),
                ),
              const Spacer(),
              if (run != null && run.status == 'completed')
                Text(
                  run.crops.isEmpty
                      ? 'No menu text lines detected'
                      : 'Tap any highlighted box for cached JP + English',
                  style: const TextStyle(color: Colors.white70, fontSize: 12),
                ),
            ],
          ),
        ),
      ],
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
        padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 8),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              'Client $_clientActionLabel: $clientText (uploading...)',
              key: const Key('client_end_to_end_text'),
              style: const TextStyle(fontWeight: FontWeight.w700, fontSize: 14),
            ),
            const SizedBox(height: 4),
            const LinearProgressIndicator(minHeight: 4),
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
    final srvPipeText = srvPipeMs != null
        ? '${(srvPipeMs / 1000.0).toStringAsFixed(2)}s'
        : '...';
    final cacheBadge = _formatCacheBadge(run);

    return Container(
      width: double.infinity,
      color: const Color(0xFFF1F5F9),
      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 8),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Wrap(
            spacing: 12,
            runSpacing: 4,
            crossAxisAlignment: WrapCrossAlignment.center,
            children: [
              Text(
                'Client $_clientActionLabel: $clientText',
                key: const Key('client_end_to_end_text'),
                style:
                    const TextStyle(fontWeight: FontWeight.w700, fontSize: 14),
              ),
              Text(
                'Server Req: $srvReqText (Pipeline: $srvPipeText)',
                key: const Key('page_total_time_text'),
                style:
                    const TextStyle(fontWeight: FontWeight.w600, fontSize: 13),
              ),
              Container(
                key: const Key('cache_status_badge'),
                padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 2),
                decoration: BoxDecoration(
                  color: run.reusedCachedLogits
                      ? const Color(0xFFDCFCE7)
                      : const Color(0xFFE2E8F0),
                  borderRadius: BorderRadius.circular(12),
                ),
                child: Text(
                  cacheBadge,
                  style: const TextStyle(
                      fontSize: 11, fontWeight: FontWeight.w600),
                ),
              ),
              Text(
                'Lines: $doneN/$totalN (${c.totalWindows} win${c.failedCrops > 0 ? ", ${c.failedCrops} failed" : ""})',
                style: const TextStyle(fontSize: 13),
              ),
              TextButton.icon(
                key: const Key('toggle_timings_btn'),
                onPressed: () =>
                    setState(() => _timingsExpanded = !_timingsExpanded),
                icon: Icon(
                    _timingsExpanded ? Icons.expand_less : Icons.expand_more,
                    size: 18),
                label: const Text('Details'),
              ),
            ],
          ),
          if (!run.isTerminal)
            LinearProgressIndicator(
              value: totalN > 0 ? doneN / totalN : null,
              minHeight: 4,
            ),
          if (_timingsExpanded) ...[
            const Divider(height: 12),
            Wrap(
              spacing: 16,
              runSpacing: 4,
              children: [
                Text(
                  'Client Monotonic (ms): action=$_clientActionLabel | capture/encode=${_clientCaptureEncodeMs?.toStringAsFixed(1) ?? "-"} | uploadAck=${_clientUploadAckMs?.toStringAsFixed(1) ?? "-"} | endToEnd=${liveClientMs?.toStringAsFixed(1) ?? "-"}',
                  key: const Key('client_timing_details_text'),
                  style: const TextStyle(fontSize: 12),
                ),
                Text(
                    'Status: ${run.status} (${run.coldOrWarm}, ${run.cacheStatus})',
                    style: const TextStyle(fontSize: 12)),
                Text(
                    'Capture: stream ${run.capture.streamWidth}×${run.capture.streamHeight} (rot=${run.capture.streamRotation}°) / saved ${run.capture.savedWidth}×${run.capture.savedHeight} (parity=${run.capture.streamSavedParity}, ${run.capture.streamSavedParityMode})',
                    style: const TextStyle(fontSize: 12)),
                Text(
                    'Hardware: ${run.deviceName} (${run.precision.toUpperCase()}) • ${run.backendId}',
                    style: const TextStyle(fontSize: 12)),
                Text(
                    'Server Monotonic (ms): reqTotal=${srvReqMs ?? "-"} | pipelineWall=${srvPipeMs ?? "-"} | ingest=${t.requestIngestMs} (read=${t.requestReadMs}, dec=${t.decodeNormalizeMs}, persist=${t.persistMs}) | queue=${t.queueWaitMs} | cold=${t.coldLoadMs} | detect=${t.detectMs} | post=${t.postprocessMs} | rec=${t.recognizeMs}${t.recognizeBreakdown != null ? ' [${t.recognizeBreakdown}]' : ''} | lm=${t.decodeMs} | lookup=${t.lookupMs} | first=${t.firstResultMs ?? "-"} | sumCrop=${t.summedCropWorkMs}',
                    style: const TextStyle(fontSize: 12)),
                Text(
                    'Detections: raw=${c.rawDetections} → post=${c.postprocessedLines} | runId=${run.runId} | configId=${run.configId}',
                    style: const TextStyle(fontSize: 12)),
              ],
            ),
          ],
        ],
      ),
    );
  }
}

class _BoxesPainter extends CustomPainter {
  const _BoxesPainter({
    required this.crops,
    required this.transform,
    required this.selectedCropId,
  });

  final List<CropResult> crops;
  final ImageViewportTransform transform;
  final String? selectedCropId;

  @override
  void paint(Canvas canvas, Size size) {
    for (final c in crops) {
      if (c.polygon.length < 3) continue;
      final pts = transform.polygonToViewport(c.polygon);
      final path = Path()..moveTo(pts.first.dx, pts.first.dy);
      for (var i = 1; i < pts.length; i++) {
        path.lineTo(pts[i].dx, pts[i].dy);
      }
      path.close();

      final isSelected = c.cropId == selectedCropId;
      final isFailed = c.status == 'failed';
      final strokeColor = isFailed
          ? Colors.redAccent
          : (isSelected ? Colors.amberAccent : const Color(0xFF10B981));

      canvas.drawPath(
        path,
        Paint()
          ..color = strokeColor.withValues(alpha: isSelected ? 0.30 : 0.14)
          ..style = PaintingStyle.fill,
      );
      canvas.drawPath(
        path,
        Paint()
          ..color = strokeColor
          ..strokeWidth = isSelected ? 3.0 : 1.8
          ..style = PaintingStyle.stroke,
      );
    }
  }

  @override
  bool shouldRepaint(covariant _BoxesPainter old) =>
      old.crops != crops ||
      old.selectedCropId != selectedCropId ||
      old.transform.scale != transform.scale ||
      old.transform.offset != transform.offset;
}

class _SpotlightOverlayPainter extends CustomPainter {
  const _SpotlightOverlayPainter({
    required this.roi,
    required this.items,
    required this.isPaused,
  });

  final Rect roi;
  final List<LiveSpotlightItem> items;
  final bool isPaused;

  @override
  void paint(Canvas canvas, Size size) {
    final box = Rect.fromLTWH(
      roi.left * size.width,
      roi.top * size.height,
      roi.width * size.width,
      roi.height * size.height,
    );

    // Dim surround outside the spotlight reticle.
    final overlayPath = Path()
      ..addRect(Offset.zero & size)
      ..addRRect(RRect.fromRectAndRadius(box, const Radius.circular(14)))
      ..fillType = PathFillType.evenOdd;
    canvas.drawPath(
      overlayPath,
      Paint()..color = Colors.black.withValues(alpha: 0.48),
    );

    // Draw live detected polygons inside the preview.
    for (final item in items) {
      if (item.normalizedPolygon.length < 3) continue;
      final path = Path()
        ..moveTo(
          item.normalizedPolygon.first[0] * size.width,
          item.normalizedPolygon.first[1] * size.height,
        );
      for (var i = 1; i < item.normalizedPolygon.length; i++) {
        path.lineTo(
          item.normalizedPolygon[i][0] * size.width,
          item.normalizedPolygon[i][1] * size.height,
        );
      }
      path.close();
      canvas.drawPath(
        path,
        Paint()
          ..color = const Color(0xFF10B981).withValues(alpha: 0.20)
          ..style = PaintingStyle.fill,
      );
      canvas.drawPath(
        path,
        Paint()
          ..color = const Color(0xFF34D399)
          ..strokeWidth = 2.0
          ..style = PaintingStyle.stroke,
      );
    }

    // Crisp corner brackets on the spotlight reticle.
    final borderColor = isPaused ? Colors.amberAccent : const Color(0xFF10B981);
    final bracketPaint = Paint()
      ..color = borderColor
      ..strokeWidth = 3.2
      ..style = PaintingStyle.stroke
      ..strokeCap = StrokeCap.round;
    const corner = 22.0;

    // Top-left
    canvas.drawLine(box.topLeft, box.topLeft + const Offset(corner, 0), bracketPaint);
    canvas.drawLine(box.topLeft, box.topLeft + const Offset(0, corner), bracketPaint);
    // Top-right
    canvas.drawLine(box.topRight, box.topRight + const Offset(-corner, 0), bracketPaint);
    canvas.drawLine(box.topRight, box.topRight + const Offset(0, corner), bracketPaint);
    // Bottom-left
    canvas.drawLine(box.bottomLeft, box.bottomLeft + const Offset(corner, 0), bracketPaint);
    canvas.drawLine(box.bottomLeft, box.bottomLeft + const Offset(0, -corner), bracketPaint);
    // Bottom-right
    canvas.drawLine(box.bottomRight, box.bottomRight + const Offset(-corner, 0), bracketPaint);
    canvas.drawLine(box.bottomRight, box.bottomRight + const Offset(0, -corner), bracketPaint);
  }

  @override
  bool shouldRepaint(covariant _SpotlightOverlayPainter old) =>
      old.roi != roi || old.items != items || old.isPaused != isPaused;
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
