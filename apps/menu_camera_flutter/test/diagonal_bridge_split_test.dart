import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:menu_camera_flutter/models/contracts.dart';
import 'package:menu_camera_flutter/pipeline/ppv6_postprocess.dart';

int _countComponents(Uint8List mask, int w, int h) {
  final vis = Uint8List(w * h);
  final q = Int32List(w * h);
  const dx = [-1, 0, 1, -1, 1, -1, 0, 1];
  const dy = [-1, -1, -1, 0, 0, 1, 1, 1];
  var count = 0;
  for (var y = 0; y < h; y++) {
    for (var x = 0; x < w; x++) {
      final s = y * w + x;
      if (mask[s] == 0 || vis[s] != 0) continue;
      vis[s] = 1;
      var head = 0, tail = 0;
      q[tail++] = s;
      var area = 0;
      while (head < tail) {
        final cur = q[head++];
        area++;
        final cy = cur ~/ w;
        final cx = cur - cy * w;
        for (var d = 0; d < 8; d++) {
          final nx = cx + dx[d];
          final ny = cy + dy[d];
          if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
          final n = ny * w + nx;
          if (mask[n] != 0 && vis[n] == 0) {
            vis[n] = 1;
            q[tail++] = n;
          }
        }
      }
      if (area >= 20) count++;
    }
  }
  return count;
}

void main() {
  test('cutDiagonalGapMask splits vertical H-shape touching lines', () {
    const w = 80, h = 160;
    final mask = Uint8List(w * h);
    for (var y = 10; y < 140; y++) {
      for (var x = 10; x < 22; x++) {
        mask[y * w + x] = 1;
      }
    }
    for (var y = 20; y < 130; y++) {
      for (var x = 34; x < 46; x++) {
        mask[y * w + x] = 1;
      }
    }
    for (var y = 50; y < 65; y++) {
      for (var x = 20; x < 36; x++) {
        mask[y * w + x] = 1;
      }
    }
    expect(_countComponents(mask, w, h), 1);
    cutDiagonalGapMask(mask, w, h, isVertical: true);
    expect(_countComponents(mask, w, h), 2);
  });

  test('cutDiagonalGapMask splits vertical slanted arch (Houbou+Junshiromi)', () {
    const w = 80, h = 160;
    final mask = Uint8List(w * h);
    for (var y = 10; y < 140; y++) {
      final lx = (26 - 0.12 * y).round();
      for (var x = lx; x < lx + 12; x++) {
        mask[y * w + x] = 1;
      }
    }
    for (var y = 20; y < 130; y++) {
      for (var x = 44; x < 56; x++) {
        mask[y * w + x] = 1;
      }
    }
    for (var y = 20; y < 48; y++) {
      for (var x = 28; x < 46; x++) {
        mask[y * w + x] = 1;
      }
    }
    expect(_countComponents(mask, w, h), 1);
    cutDiagonalGapMask(mask, w, h, isVertical: true);
    expect(_countComponents(mask, w, h), 2);
  });

  test('cutDiagonalGapMask splits horizontal touching lines', () {
    const w = 160, h = 80;
    final mask = Uint8List(w * h);
    for (var y = 10; y < 22; y++) {
      for (var x = 10; x < 140; x++) {
        mask[y * w + x] = 1;
      }
    }
    for (var y = 34; y < 46; y++) {
      for (var x = 20; x < 130; x++) {
        mask[y * w + x] = 1;
      }
    }
    for (var y = 20; y < 36; y++) {
      for (var x = 55; x < 70; x++) {
        mask[y * w + x] = 1;
      }
    }
    expect(_countComponents(mask, w, h), 1);
    cutDiagonalGapMask(mask, w, h, isVertical: false);
    expect(_countComponents(mask, w, h), 2);
  });

  test('cutDiagonalGapMask does NOT split single slanted vertical line', () {
    const w = 80, h = 160;
    final mask = Uint8List(w * h);
    for (var y = 10; y < 140; y++) {
      final cx = (18 + 0.25 * y).round();
      for (var x = cx; x < cx + 14; x++) {
        mask[y * w + x] = 1;
      }
    }
    expect(_countComponents(mask, w, h), 1);
    cutDiagonalGapMask(mask, w, h, isVertical: true);
    expect(_countComponents(mask, w, h), 1);
  });

  test('decodePPv6ProbMap respects cutTouchingBridges toggle on 2-ch map', () {
    const sz = 256;
    final prob = Float32List(2 * sz * sz);
    final vOff = sz * sz;
    // Two touching vertical lines in channel 1 (V)
    for (var y = 30; y < 180; y++) {
      for (var x = 40; x < 52; x++) {
        prob[vOff + y * sz + x] = 0.9;
      }
    }
    for (var y = 40; y < 170; y++) {
      for (var x = 66; x < 78; x++) {
        prob[vOff + y * sz + x] = 0.9;
      }
    }
    for (var y = 80; y < 96; y++) {
      for (var x = 50; x < 68; x++) {
        prob[vOff + y * sz + x] = 0.9;
      }
    }
    const meta = PPv6DetMeta(
      srcWidth: 256,
      srcHeight: 256,
      newWidth: 256,
      newHeight: 256,
      canvasSize: sz,
    );
    final offDets = decodePPv6ProbMap(prob, meta, cutTouchingBridges: false);
    final onDets = decodePPv6ProbMap(prob, meta, cutTouchingBridges: true);
    expect(offDets.length, 1);
    expect(onDets.length, 2);
  });

  test('AppSettings.enableDiagonalBridgeSplit defaults true and toggles cleanly', () {
    expect(AppSettings.defaults.enableDiagonalBridgeSplit, isTrue);
    final off = AppSettings.defaults.copyWith(enableDiagonalBridgeSplit: false);
    expect(off.enableDiagonalBridgeSplit, isFalse);
    expect(off == AppSettings.defaults, isFalse);
  });
}
