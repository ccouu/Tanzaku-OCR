/// Shared Stage 4 Canonical CTC + Unicode-Scalar 4-Gram CharLM V2 R1 Decoder.
///
/// Exact Dart port of `src/recognition/canonical_ctc.py`, `src/recognition/char_lm_beam.py`,
/// and `src/recognition/long_line_inference.py` (`owned_tokens` + `window_ranges`).
/// Zero Python/cloud dependency; runs in-process on iOS and is unit-tested on Windows
/// against frozen Python golden fixtures.
library;

import 'dart:collection';
import 'dart:convert';
import 'dart:math' as math;

const double _negInf = double.negativeInfinity;

/// Compact per-frame Top-K non-blank + blank log-probability view.
/// Implements `List<double>` for seamless compatibility with all CTC/LM/Trie APIs
/// while enabling O(1) greedy/margin and O(K) beam extraction (zero 2,331-class scans).
class SparseLogpFrame extends ListBase<double> {
  SparseLogpFrame({
    required this.numClasses,
    required this.blankLogp,
    required this.topIds,
    required this.topVals,
  });

  final int numClasses;
  final double blankLogp;
  final List<int> topIds; // length K, sorted descending by topVals, IDs in 1..numClasses-1
  final List<double> topVals; // length K

  double get _tailFloor => topVals.isNotEmpty ? (topVals.last - 1.0) : -20.0;

  @override
  int get length => numClasses;

  @override
  set length(int newLength) => throw UnsupportedError('SparseLogpFrame is immutable');

  @override
  double operator [](int index) {
    if (index == 0) return blankLogp;
    for (var i = 0; i < topIds.length; i++) {
      if (topIds[i] == index) return topVals[i];
    }
    return _tailFloor;
  }

  @override
  void operator []=(int index, double value) =>
      throw UnsupportedError('SparseLogpFrame is immutable');
}

double _logSumExp2(double a, double b) {
  if (a == _negInf) return b;
  if (b == _negInf) return a;
  if (a > b) {
    return a + math.log(1.0 + math.exp(b - a));
  }
  return b + math.log(1.0 + math.exp(a - b));
}

/// Narrow digit + parenthesis canonicalization (no global NFKC/confusable rewrite).
String canonicalizeOcrText(String input) {
  final sb = StringBuffer();
  for (final cp in input.runes) {
    if (cp >= 0xFF10 && cp <= 0xFF19) {
      // Fullwidth digits ０-９ -> ASCII 0-9
      sb.writeCharCode(cp - 0xFF10 + 0x30);
    } else if (cp == 0xFF08) {
      // Fullwidth （ -> (
      sb.writeCharCode(0x28);
    } else if (cp == 0xFF09) {
      // Fullwidth ） -> )
      sb.writeCharCode(0x29);
    } else {
      sb.writeCharCode(cp);
    }
  }
  return sb.toString().trim();
}

bool _isAsciiDigit(String ch) {
  if (ch.length != 1) return false;
  final cu = ch.codeUnitAt(0);
  return cu >= 0x30 && cu <= 0x39;
}

/// Pool fullwidth/ASCII parenthesis probability mass BEFORE CTC collapse/log-softmax.
/// Preserves exact 2,106-class IDs and blank=0 without dropping or remapping classes.
List<List<double>> foldParenthesisAndLogSoftmax(
  List<List<double>> rawLogitsTC,
  Map<String, int> charToId,
) {
  final wideOpen = charToId['（'];
  final asciiOpen = charToId['('];
  final wideClose = charToId['）'];
  final asciiClose = charToId[')'];

  return rawLogitsTC.map((frame) {
    final x = List<double>.from(frame);
    if (wideOpen != null && asciiOpen != null) {
      x[asciiOpen] = _logSumExp2(x[wideOpen], x[asciiOpen]);
      x[wideOpen] = _negInf;
    }
    if (wideClose != null && asciiClose != null) {
      x[asciiClose] = _logSumExp2(x[wideClose], x[asciiClose]);
      x[wideClose] = _negInf;
    }
    // Stable log_softmax over all classes
    var maxV = _negInf;
    for (final v in x) {
      if (v > maxV) maxV = v;
    }
    var sumExp = 0.0;
    for (final v in x) {
      if (v > _negInf) {
        sumExp += math.exp(v - maxV);
      }
    }
    final lse = maxV + math.log(sumExp);
    for (var i = 0; i < x.length; i++) {
      x[i] = x[i] == _negInf ? _negInf : (x[i] - lse);
    }
    return x;
  }).toList();
}

/// Canonical CTC greedy collapse from log-probabilities `[T, C]`.
String ctcGreedyDecode(
  List<List<double>> logpTC,
  Map<int, String> idToChar,
) {
  final sb = StringBuffer();
  var prev = 0;
  for (final frame in logpTC) {
    int bestIdx;
    if (frame is SparseLogpFrame) {
      bestIdx = (frame.topVals.isEmpty || frame.blankLogp >= frame.topVals[0])
          ? 0
          : frame.topIds[0];
    } else {
      bestIdx = 0;
      var bestVal = frame[0];
      for (var i = 1; i < frame.length; i++) {
        if (frame[i] > bestVal) {
          bestVal = frame[i];
          bestIdx = i;
        }
      }
    }
    if (bestIdx != 0 && bestIdx != prev) {
      final ch = idToChar[bestIdx];
      if (ch != null && ch.isNotEmpty) {
        sb.write(ch);
      }
    }
    prev = bestIdx;
  }
  return sb.toString();
}

/// Immutable 4-gram Character LM (Schema V2, `dig_unk_v2`, 326 expanded-char Unicode fallback).
class CharNGramLMV2 {
  CharNGramLMV2({
    required this.schemaVersion,
    required this.contextTransform,
    required this.vocabChars,
    required this.uni,
    required this.bi,
    required this.tri,
    required this.quad,
  }) : assert(schemaVersion == 2, 'Only schema_version=2 CharLM is supported') {
    if (contextTransform != 'dig_unk_v2') {
      throw FormatException(
        'Incompatible CharLM context_transform=$contextTransform; expected dig_unk_v2',
      );
    }
    vocabSize = math.max(1, vocabChars.length);
    var totalUni = 0;
    for (final v in uni.values) {
      totalUni += v;
    }
    defaultUni = 1.0 / (totalUni + vocabSize);
    pUni = {
      for (final ch in vocabChars)
        ch: ((uni[ch] ?? 0) + 1.0) / (totalUni + vocabSize),
    };
    biTot = {
      for (final e in bi.entries)
        e.key: e.value.values.fold<int>(0, (a, b) => a + b),
    };
    triTot = {
      for (final e in tri.entries)
        e.key: e.value.values.fold<int>(0, (a, b) => a + b),
    };
    quadTot = {
      for (final e in quad.entries)
        e.key: e.value.values.fold<int>(0, (a, b) => a + b),
    };
  }

  factory CharNGramLMV2.fromJsonString(String jsonText) {
    final obj = jsonDecode(jsonText) as Map<String, dynamic>;
    final sv = (obj['schema_version'] as num?)?.toInt() ?? 0;
    final ctx = (obj['context_transform'] as String?) ?? '';
    final vc = ((obj['vocab_chars'] as List?) ?? const [])
        .map((e) => e.toString())
        .toList();
    Map<String, int> parseFlat(dynamic raw) {
      final m = (raw as Map?) ?? const {};
      return {for (final e in m.entries) e.key.toString(): (e.value as num).toInt()};
    }

    Map<String, Map<String, int>> parseNested(dynamic raw) {
      final m = (raw as Map?) ?? const {};
      return {
        for (final e in m.entries) e.key.toString(): parseFlat(e.value),
      };
    }

    return CharNGramLMV2(
      schemaVersion: sv,
      contextTransform: ctx,
      vocabChars: vc,
      uni: parseFlat(obj['uni']),
      bi: parseNested(obj['bi']),
      tri: parseNested(obj['tri']),
      quad: parseNested(obj['quad']),
    );
  }

  final int schemaVersion;
  final String contextTransform;
  final List<String> vocabChars;
  final Map<String, int> uni;
  final Map<String, Map<String, int>> bi;
  final Map<String, Map<String, int>> tri;
  final Map<String, Map<String, int>> quad;

  late final int vocabSize;
  late final double defaultUni;
  late final Map<String, double> pUni;
  late final Map<String, int> biTot;
  late final Map<String, int> triTot;
  late final Map<String, int> quadTot;
  final double uniformDigitLp = math.log(0.1);
  final Map<String, double> _stepCache = <String, double>{};
  static const int _kMaxStepCacheEntries = 50000;

  static const List<String> _kAsciiDigits = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'];

  /// Cached cross-crop `stepLogp` (bounded to avoid unbounded memory growth).
  double stepLogpCached(
    String p3,
    String p2,
    String p1,
    String ch, {
    bool digitNeutral = true,
  }) {
    final key = digitNeutral ? '$p3\u0000$p2\u0000$p1\u0000$ch' : '$p3\u0001$p2\u0001$p1\u0001$ch';
    final hit = _stepCache[key];
    if (hit != null) return hit;
    if (_stepCache.length >= _kMaxStepCacheEntries) {
      _stepCache.clear();
    }
    final val = stepLogp(p3, p2, p1, ch, digitNeutral: digitNeutral);
    _stepCache[key] = val;
    return val;
  }

  double stepLogp(
    String p3,
    String p2,
    String p1,
    String ch, {
    bool digitNeutral = true,
  }) {
    final isDig = digitNeutral && _isAsciiDigit(ch);
    if (digitNeutral) {
      if (_isAsciiDigit(p1)) p1 = '<DIG>';
      if (_isAsciiDigit(p2)) p2 = '<DIG>';
      if (_isAsciiDigit(p3)) p3 = '<DIG>';
    }
    final v = vocabSize.toDouble();
    if (isDig) {
      var sumU = 0.0;
      for (final d in _kAsciiDigits) {
        sumU += pUni[d] ?? defaultUni;
      }
      final pu = sumU / 10.0;
      final bt = biTot[p1] ?? 0;
      var pb = pu;
      if (bt > 0) {
        final row = bi[p1];
        var bc = 0.0;
        if (row != null) {
          for (final d in _kAsciiDigits) {
            bc += (row[d] ?? 0);
          }
        }
        pb = (bc / 10.0 + 0.5 * pu * v) / (bt + 0.5 * v);
      }
      final k2 = '$p2\t$p1';
      final tt = triTot[k2] ?? 0;
      var pt = pb;
      if (tt > 0) {
        final row = tri[k2];
        var tc = 0.0;
        if (row != null) {
          for (final d in _kAsciiDigits) {
            tc += (row[d] ?? 0);
          }
        }
        pt = (tc / 10.0 + 0.5 * pb * v) / (tt + 0.5 * v);
      }
      final k3 = '$p3\t$p2\t$p1';
      final qt = quadTot[k3] ?? 0;
      var pq = pt;
      if (qt > 0) {
        final row = quad[k3];
        var qc = 0.0;
        if (row != null) {
          for (final d in _kAsciiDigits) {
            qc += (row[d] ?? 0);
          }
        }
        pq = (qc / 10.0 + 0.5 * pt * v) / (qt + 0.5 * v);
      }
      final mix = 0.45 * pq + 0.30 * pt + 0.15 * pb + 0.10 * pu;
      return math.log(mix < 1e-12 ? 1e-12 : mix);
    }
    final pu = pUni[ch] ?? defaultUni;
    final bt = biTot[p1] ?? 0;
    final pb = bt > 0 ? ((bi[p1]?[ch] ?? 0) + 0.5 * pu * v) / (bt + 0.5 * v) : pu;
    final k2 = '$p2\t$p1';
    final tt = triTot[k2] ?? 0;
    final pt = tt > 0 ? ((tri[k2]?[ch] ?? 0) + 0.5 * pb * v) / (tt + 0.5 * v) : pb;
    final k3 = '$p3\t$p2\t$p1';
    final qt = quadTot[k3] ?? 0;
    final pq = qt > 0 ? ((quad[k3]?[ch] ?? 0) + 0.5 * pt * v) / (qt + 0.5 * v) : pt;
    final mix = 0.45 * pq + 0.30 * pt + 0.15 * pb + 0.10 * pu;
    return math.log(mix < 1e-12 ? 1e-12 : mix);
  }
}

class _BeamState {
  _BeamState(this.pb, this.pnb, this.lms, this.p3, this.p2, this.p1);
  double pb;
  double pnb;
  double lms;
  final String p3;
  final String p2;
  final String p1;
}

class GreedyConfidenceResult {
  const GreedyConfidenceResult({
    required this.text,
    required this.charProbs,
    required this.charMargins,
    required this.minProb,
    required this.minMargin,
  });

  final String text;
  final List<double> charProbs;
  final List<double> charMargins;
  final double minProb;
  final double minMargin;
}

/// Greedy CTC collapse returning per-character peak probability & top1-top2 margin.
GreedyConfidenceResult ctcGreedyDecodeWithConfidence(
  List<List<double>> logpTC,
  Map<int, String> idToChar,
) {
  if (logpTC.isEmpty) {
    return const GreedyConfidenceResult(
      text: '',
      charProbs: [],
      charMargins: [],
      minProb: 0.0,
      minMargin: 0.0,
    );
  }
  final bestIds = List<int>.filled(logpTC.length, 0);
  final bestLps = List<double>.filled(logpTC.length, _negInf);
  final secondLps = List<double>.filled(logpTC.length, _negInf);

  for (var t = 0; t < logpTC.length; t++) {
    final row = logpTC[t];
    if (row is SparseLogpFrame) {
      final blk = row.blankLogp;
      final n1 = row.topVals.isNotEmpty ? row.topVals[0] : _negInf;
      final n2 = row.topVals.length > 1 ? row.topVals[1] : _negInf;
      if (blk >= n1) {
        bestIds[t] = 0;
        bestLps[t] = blk;
        secondLps[t] = n1;
      } else {
        bestIds[t] = row.topIds[0];
        bestLps[t] = n1;
        secondLps[t] = blk > n2 ? blk : n2;
      }
      continue;
    }
    var b1 = _negInf;
    var i1 = 0;
    var b2 = _negInf;
    for (var c = 0; c < row.length; c++) {
      final v = row[c];
      if (v > b1) {
        b2 = b1;
        b1 = v;
        i1 = c;
      } else if (v > b2) {
        b2 = v;
      }
    }
    bestIds[t] = i1;
    bestLps[t] = b1;
    secondLps[t] = b2;
  }

  final spanIds = <int>[];
  final spanPeakT = <int>[];
  var prev = 0;
  for (var t = 0; t < bestIds.length; t++) {
    final cid = bestIds[t];
    if (cid != 0) {
      if (cid == prev && spanIds.isNotEmpty) {
        final curPeak = spanPeakT.last;
        if (bestLps[t] > bestLps[curPeak]) {
          spanPeakT[spanPeakT.length - 1] = t;
        }
      } else {
        spanIds.add(cid);
        spanPeakT.add(t);
      }
    }
    prev = cid;
  }

  final buf = StringBuffer();
  final charProbs = <double>[];
  final charMargins = <double>[];
  for (var i = 0; i < spanIds.length; i++) {
    final ch = idToChar[spanIds[i]];
    if (ch == null || ch.isEmpty) continue;
    final pt = spanPeakT[i];
    final prob = math.exp(bestLps[pt]);
    final margin = bestLps[pt] - secondLps[pt];
    buf.write(ch);
    for (var k = 0; k < ch.runes.length; k++) {
      charProbs.add(prob);
      charMargins.add(margin);
    }
  }

  var minP = charProbs.isEmpty ? 0.0 : charProbs[0];
  var minM = charMargins.isEmpty ? 0.0 : charMargins[0];
  for (var i = 1; i < charProbs.length; i++) {
    if (charProbs[i] < minP) minP = charProbs[i];
    if (charMargins[i] < minM) minM = charMargins[i];
  }
  return GreedyConfidenceResult(
    text: buf.toString(),
    charProbs: charProbs,
    charMargins: charMargins,
    minProb: minP,
    minMargin: minM,
  );
}

/// Zero-allocation fixed top-K non-blank linear scan (O(V*K) instead of O(V log V) sort).
int _extractTopKNonBlank(
  List<double> frame,
  int k,
  List<int> outIds,
  List<double> outVals,
) {
  if (frame is SparseLogpFrame) {
    final n = math.min(k, frame.topIds.length);
    for (var i = 0; i < n; i++) {
      outIds[i] = frame.topIds[i];
      outVals[i] = frame.topVals[i];
    }
    return n;
  }
  var count = 0;
  for (var c = 1; c < frame.length; c++) {
    final v = frame[c];
    if (v <= _negInf) continue;
    if (count < k) {
      var pos = count;
      while (pos > 0 && v > outVals[pos - 1]) {
        outVals[pos] = outVals[pos - 1];
        outIds[pos] = outIds[pos - 1];
        pos--;
      }
      outVals[pos] = v;
      outIds[pos] = c;
      count++;
    } else if (v > outVals[k - 1]) {
      var pos = k - 1;
      while (pos > 0 && v > outVals[pos - 1]) {
        outVals[pos] = outVals[pos - 1];
        outIds[pos] = outIds[pos - 1];
        pos--;
      }
      outVals[pos] = v;
      outIds[pos] = c;
    }
  }
  return count;
}

/// True CTC prefix beam search matching `ctc_beam_decode_stateless` in `char_lm_beam.py`.
/// Uses fixed top-K linear scan (zero per-frame sort), persistent LM cache, and
/// optional frame-adaptive blank skipping / deletion rescue.
String ctcPrefixBeamDecode(
  List<List<double>> logpTC,
  Map<int, String> idToChar, {
  CharNGramLMV2? lm,
  double alphaLm = 0.33,
  int beamWidth = 5,
  int topkT = 6,
  bool digitNeutral = true,
  double Function(String prefix)? prefixBonusFn,
  bool adaptiveFrames = false,
  double blankSkipLogp = -0.005,
  double blankRescueMargin = 1.0,
  double confidentFrameMargin = 4.73,
}) {
  final useLm = lm != null && alphaLm > 0.0;
  var beams = <String, _BeamState>{
    '': _BeamState(0.0, _negInf, 0.0, '<BOS>', '<BOS>', '<BOS>'),
  };
  final topIds = List<int>.filled(topkT, 0);
  final topVals = List<double>.filled(topkT, _negInf);

  for (final frame in logpTC) {
    final pBlk = frame[0];
    final kEff = _extractTopKNonBlank(frame, topkT, topIds, topVals);
    if (kEff == 0) continue;

    var candLimit = kEff;
    if (adaptiveFrames) {
      final top1Nb = topVals[0];
      if (pBlk >= blankSkipLogp && (pBlk - top1Nb) >= blankRescueMargin) {
        // High-confidence blank frame: advance blank probabilities in place
        for (final st in beams.values) {
          st.pb = _logSumExp2(st.pb, st.pnb) + pBlk;
          st.pnb = _negInf;
        }
        continue;
      }
      final top2Nb = kEff > 1 ? topVals[1] : _negInf;
      final runnerUp = pBlk > top2Nb ? pBlk : top2Nb;
      if (top1Nb > pBlk && (top1Nb - runnerUp) >= confidentFrameMargin) {
        candLimit = 1;
      } else if (pBlk > top1Nb && (pBlk - top1Nb) < blankRescueMargin) {
        candLimit = math.min(2, kEff);
      }
    }

    final nextBeams = <String, _BeamState>{};
    void acc(
      String pref,
      double pb,
      double pnb,
      double lms,
      String p3,
      String p2,
      String p1,
    ) {
      final cur = nextBeams[pref];
      if (cur == null) {
        nextBeams[pref] = _BeamState(pb, pnb, lms, p3, p2, p1);
      } else {
        cur.pb = _logSumExp2(cur.pb, pb);
        cur.pnb = _logSumExp2(cur.pnb, pnb);
      }
    }

    for (final entry in beams.entries) {
      final pref = entry.key;
      final st = entry.value;
      final ptot = _logSumExp2(st.pb, st.pnb);
      acc(pref, ptot + pBlk, _negInf, st.lms, st.p3, st.p2, st.p1);

      final lastCh = pref.isNotEmpty ? st.p1 : null;
      final p3 = st.p3;
      final p2 = st.p2;
      final p1 = st.p1;

      for (var ci = 0; ci < candLimit; ci++) {
        final ch = idToChar[topIds[ci]];
        if (ch == null || ch.isEmpty) continue;
        final lpC = topVals[ci];
        if (ch == lastCh) {
          acc(pref, _negInf, st.pnb + lpC, st.lms, p3, p2, p1);
          if (st.pb > _negInf) {
            final sl = useLm
                ? lm.stepLogpCached(p3, p2, p1, ch, digitNeutral: digitNeutral)
                : 0.0;
            acc('$pref$ch', _negInf, st.pb + lpC, st.lms + sl, p2, p1, ch);
          }
        } else {
          final sl = useLm
              ? lm.stepLogpCached(p3, p2, p1, ch, digitNeutral: digitNeutral)
              : 0.0;
          acc('$pref$ch', _negInf, ptot + lpC, st.lms + sl, p2, p1, ch);
        }
      }
    }

    final ranked = nextBeams.entries.toList()
      ..sort((a, b) {
        final sa = _logSumExp2(a.value.pb, a.value.pnb) +
            (useLm ? alphaLm * a.value.lms : 0.0) +
            (prefixBonusFn != null ? prefixBonusFn(a.key) : 0.0);
        final sb = _logSumExp2(b.value.pb, b.value.pnb) +
            (useLm ? alphaLm * b.value.lms : 0.0) +
            (prefixBonusFn != null ? prefixBonusFn(b.key) : 0.0);
        return sb.compareTo(sa);
      });
    beams = {
      for (final e in ranked.take(beamWidth)) e.key: e.value,
    };
  }

  var bestPref = '';
  var bestScore = _negInf;
  for (final e in beams.entries) {
    final s = _logSumExp2(e.value.pb, e.value.pnb) +
        (useLm ? alphaLm * e.value.lms : 0.0) +
        (prefixBonusFn != null ? prefixBonusFn(e.key) : 0.0);
    if (s > bestScore) {
      bestScore = s;
      bestPref = e.key;
    }
  }
  return bestPref;
}

class DecodedLineResult {
  const DecodedLineResult({
    required this.greedy,
    required this.text,
    required this.routeUsed,
    required this.numericDisagreement,
    this.minProb = 0.0,
    this.minMargin = 0.0,
    this.confidenceTier = 1,
  });

  final String greedy;
  final String text;
  final String routeUsed;
  final bool numericDisagreement;
  final double minProb;
  final double minMargin;
  final int confidenceTier;
}

final RegExp _numSpanRe = RegExp(r'[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?');

/// Decode logits with R1 short-greedy routing (`<= 2` Unicode code points -> greedy)
/// and optional Confidence-Gated Adaptive CharLM Beam Search (Tier 0/1/2).
DecodedLineResult decodeWithR1Routing({
  required List<List<double>> logpTC,
  required Map<int, String> idToChar,
  required String mode, // 'charlm_r1' | 'greedy'
  required double alphaLm,
  CharNGramLMV2? lm,
  int beamWidth = 5,
  int topkT = 6,
  int shortGreedyMaxChars = 1,
  bool adaptiveConfidence = false,
  double tier0MinProb = 0.75,
  double tier0MinMargin = 1.68,
  double tier2MinProb = 0.36,
  double tier2MinMargin = 1.43,
  int tier2BeamWidth = 8,
  int tier2TopkT = 10,
}) {
  final conf = ctcGreedyDecodeWithConfidence(logpTC, idToChar);
  final greedyCanon = canonicalizeOcrText(conf.text);
  if (mode == 'greedy' || lm == null) {
    return DecodedLineResult(
      greedy: greedyCanon,
      text: greedyCanon,
      routeUsed: 'greedy',
      numericDisagreement: false,
      minProb: conf.minProb,
      minMargin: conf.minMargin,
      confidenceTier: 0,
    );
  }
  if (greedyCanon.runes.length <= shortGreedyMaxChars) {
    return DecodedLineResult(
      greedy: greedyCanon,
      text: greedyCanon,
      routeUsed: 'r1_short_greedy',
      numericDisagreement: false,
      minProb: conf.minProb,
      minMargin: conf.minMargin,
      confidenceTier: 0,
    );
  }

  var effBeam = beamWidth;
  var effTopk = topkT;
  var effRoute = 'beam4g_dn';
  var tier = 1;
  var useAdaptiveFrames = false;

  if (adaptiveConfidence) {
    if (conf.charProbs.isNotEmpty &&
        conf.minProb >= tier0MinProb &&
        conf.minMargin >= tier0MinMargin) {
      return DecodedLineResult(
        greedy: greedyCanon,
        text: greedyCanon,
        routeUsed: 'adaptive_tier0_greedy_skip',
        numericDisagreement: false,
        minProb: conf.minProb,
        minMargin: conf.minMargin,
        confidenceTier: 0,
      );
    }
    useAdaptiveFrames = true;
    if (conf.charProbs.isEmpty ||
        conf.minProb < tier2MinProb ||
        conf.minMargin < tier2MinMargin) {
      effBeam = tier2BeamWidth;
      effTopk = tier2TopkT;
      tier = 2;
      effRoute = 'adaptive_tier2_deep_charlm_beam';
    } else {
      tier = 1;
      effRoute = 'adaptive_tier1_std_charlm_beam';
    }
  }

  final beamRaw = ctcPrefixBeamDecode(
    logpTC,
    idToChar,
    lm: lm,
    alphaLm: alphaLm,
    beamWidth: effBeam,
    topkT: effTopk,
    digitNeutral: true,
    adaptiveFrames: useAdaptiveFrames,
  );
  final beamCanon = canonicalizeOcrText(beamRaw);
  final gNums = _numSpanRe.allMatches(greedyCanon).map((m) => m.group(0)).toList();
  final bNums = _numSpanRe.allMatches(beamCanon).map((m) => m.group(0)).toList();
  var disagree = gNums.length != bNums.length;
  if (!disagree) {
    for (var i = 0; i < gNums.length; i++) {
      if (gNums[i] != bNums[i]) {
        disagree = true;
        break;
      }
    }
  }
  return DecodedLineResult(
    greedy: greedyCanon,
    text: beamCanon,
    routeUsed: effRoute,
    numericDisagreement: disagree,
    minProb: conf.minProb,
    minMargin: conf.minMargin,
    confidenceTier: tier,
  );
}

/// Exact `window_ranges` from `src/recognition/long_line_inference.py` for >512px lines.
List<List<int>> computeWindowRanges(
  int width, {
  int maxWidth = 512,
  int overlap = 100,
}) {
  if (width <= maxWidth) return [[0, width]];
  final step = maxWidth - overlap;
  final out = <List<int>>[];
  var left = 0;
  while (true) {
    final right = math.min(left + maxWidth, width);
    out.add([left, right]);
    if (right >= width) break;
    left += step;
    if (width - left < maxWidth) {
      left = width - maxWidth;
    }
  }
  return out;
}

/// Exact `owned_tokens` coordinate-based merger from `src/recognition/long_line_inference.py`.
List<int> mergeOwnedWindowTokens(
  List<List<int>> windowPaths,
  List<List<int>> ranges,
) {
  final merged = <int>[];
  var prevTok = 0;
  for (var wIdx = 0; wIdx < windowPaths.length; wIdx++) {
    final path = windowPaths[wIdx];
    final left = ranges[wIdx][0];
    final ownStart = wIdx == 0 ? left : (ranges[wIdx - 1][1] + left) ~/ 2;
    final ownEnd = wIdx + 1 == ranges.length
        ? ranges[wIdx][1]
        : (ranges[wIdx][1] + ranges[wIdx + 1][0]) ~/ 2;
    for (var t = 0; t < path.length; t++) {
      final centerX = left + t * 4 + 2;
      if (centerX < ownStart || centerX >= ownEnd) continue;
      final tok = path[t];
      if (tok != 0 && tok != prevTok) {
        merged.add(tok);
      }
      prevTok = tok;
    }
  }
  return merged;
}

/// Exact CTC Forward Log-Probability `log P(targetIds | logpTC)` (blank = 0).
double ctcForwardLogProb(
  List<List<double>> logpTC,
  List<int> targetIds,
) {
  final tLen = logpTC.length;
  if (tLen == 0) return _negInf;
  if (targetIds.isEmpty) {
    var acc = 0.0;
    for (var t = 0; t < tLen; t++) {
      acc += logpTC[t][0];
    }
    return acc;
  }
  final sLen = 2 * targetIds.length + 1;
  final ext = List<int>.filled(sLen, 0);
  for (var i = 0; i < targetIds.length; i++) {
    ext[2 * i + 1] = targetIds[i];
  }
  var prev = List<double>.filled(sLen, _negInf);
  prev[0] = logpTC[0][0];
  if (sLen > 1) {
    final cid = ext[1];
    prev[1] = (cid >= 0 && cid < logpTC[0].length) ? logpTC[0][cid] : _negInf;
  }
  for (var t = 1; t < tLen; t++) {
    final frame = logpTC[t];
    final cur = List<double>.filled(sLen, _negInf);
    for (var s = 0; s < sLen; s++) {
      var val = prev[s];
      if (s >= 1) {
        val = _logSumExp2(val, prev[s - 1]);
      }
      if (s >= 2 && ext[s] != 0 && ext[s] != ext[s - 2]) {
        val = _logSumExp2(val, prev[s - 2]);
      }
      final cid = ext[s];
      final emit = (cid >= 0 && cid < frame.length) ? frame[cid] : _negInf;
      cur[s] = val + emit;
    }
    prev = cur;
  }
  if (sLen == 1) return prev[0];
  return _logSumExp2(prev[sLen - 1], prev[sLen - 2]);
}

/// Helper to encode a Unicode string into vocab IDs; returns `null` if any char is OOV.
List<int>? encodeTextToVocabIds(String text, Map<String, int> charToId) {
  final ids = <int>[];
  for (final cp in text.runes) {
    final id = charToId[String.fromCharCode(cp)];
    if (id == null || id <= 0) return null;
    ids.add(id);
  }
  return ids;
}

class VisualConfidence {
  const VisualConfidence({
    required this.meanPeakProb,
    required this.minMargin,
    required this.nonBlankPeaks,
  });

  final double meanPeakProb;
  final double minMargin;
  final int nonBlankPeaks;
}

/// Compute visual confidence across non-blank peak frames of `[T, C]` log-probs.
VisualConfidence computeVisualConfidence(List<List<double>> logpTC) {
  var sumProb = 0.0;
  var minMargin = double.infinity;
  var count = 0;
  var prevBest = 0;
  for (final frame in logpTC) {
    if (frame.length < 2) continue;
    int bestIdx;
    double bestVal;
    double secondVal;
    if (frame is SparseLogpFrame) {
      final blk = frame.blankLogp;
      final n1 = frame.topVals.isNotEmpty ? frame.topVals[0] : _negInf;
      final n2 = frame.topVals.length > 1 ? frame.topVals[1] : _negInf;
      if (blk >= n1) {
        bestIdx = 0;
        bestVal = blk;
        secondVal = n1;
      } else {
        bestIdx = frame.topIds[0];
        bestVal = n1;
        secondVal = blk > n2 ? blk : n2;
      }
    } else {
      bestIdx = 0;
      bestVal = frame[0];
      secondVal = _negInf;
      for (var i = 1; i < frame.length; i++) {
        final v = frame[i];
        if (v > bestVal) {
          secondVal = bestVal;
          bestVal = v;
          bestIdx = i;
        } else if (v > secondVal) {
          secondVal = v;
        }
      }
    }
    if (bestIdx != 0 && bestIdx != prevBest) {
      sumProb += math.exp(bestVal);
      final margin = bestVal - secondVal;
      if (margin < minMargin) minMargin = margin;
      count++;
    }
    prevBest = bestIdx;
  }
  if (count == 0) {
    return const VisualConfidence(
      meanPeakProb: 0.0,
      minMargin: 0.0,
      nonBlankPeaks: 0,
    );
  }
  return VisualConfidence(
    meanPeakProb: sumProb / count,
    minMargin: minMargin.isFinite ? minMargin : 0.0,
    nonBlankPeaks: count,
  );
}
