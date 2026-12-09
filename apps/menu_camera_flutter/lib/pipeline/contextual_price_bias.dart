/// Optional Stage 4 Decoding Biases:
///   1. Layout-Inferred Price-Column Bias (`decodeWithPriceBias`, 22:0 offline gate, 0/500 adversarial)
///   2. Uncertainty-Gated Category Decoding Bias (`decodeWithCategoryBias`, 11.67:1 offline gate)
///
/// Exact Dart ports of `src/layout/price_bias_decoder.py` and `src/layout/contextual_bias_decoder.py`.
library;

import 'dart:math' as math;

import 'canonical_ctc_decoder.dart';
import 'layout_grouping.dart';

const double _negInf = double.negativeInfinity;

// ---------------------------------------------------------------------------
// 1. Layout-Inferred Price-Column Bias (`price_bias_decoder.py` port)
// ---------------------------------------------------------------------------

const Set<String> kPriceColumnAllowlist = {
  '時価', '無料', '売切', '売り切れ', '品切', '品切れ', '各', '別', '込み', '込',
  'おすすめ', 'オススメ', '名物', '限定', '数量限定', '本日', '定番',
};

const Set<String> _kCurrencyChars = {'¥', '￥', r'$', '円'};
const Set<String> _kDigitChars = {'0', '1', '2', '3', '4', '5', '6', '7', '8', '9'};
const Set<String> _kKanjiDigitChars = {
  '〇', '一', '二', '三', '四', '五', '六', '七', '八', '九', '十', '百', '千', '万',
};
const Set<String> _kPricePunctChars = {',', '.', '(', ')', '-', '/', '~', '〜', '税', '込', '抜', '別'};

final RegExp _validBiasedPriceRe = RegExp(
  r'^(?:[¥￥$]\s*)?(?:[0-9]{1,2},[0-9]{3}|[0-9]{2,5}|[〇一二三四五六七八九十百千万]{2,6})(?:\s*(?:円|税込|税抜|税別|〜|~|\+|＋))?$',
);

bool _isValidPriceHypothesis(String text) {
  final t = text.trim();
  if (t.isEmpty || t.runes.length > 16) return false;
  if (_validBiasedPriceRe.hasMatch(t)) return true;
  // Also allow parenthesized price like (税込¥660) or (128)
  if (t.startsWith('(') && t.endsWith(')') && t.length >= 4) {
    final inner = t.substring(1, t.length - 1).replaceFirst(RegExp(r'^(?:税込|税抜|税別)\s*'), '');
    return _validBiasedPriceRe.hasMatch(inner.trim());
  }
  return false;
}

class BiasedDecodeOutcome {
  const BiasedDecodeOutcome({
    required this.text,
    required this.applied,
    required this.reason,
  });

  final String text;
  final bool applied;
  final String reason;
}

/// Apply bounded, layout-inferred price-column bias with 5 hard safety guardrails.
BiasedDecodeOutcome decodeWithPriceBias({
  required List<List<double>> logpTC,
  required Map<int, String> idToChar,
  required Map<String, int> charToId,
  required String unbiasedText,
  required double pPrice,
  required double alphaLm,
  CharNGramLMV2? lm,
  double minLayoutConfidence = 0.65,
  double maxLogitCap = 2.0,
  double maxNllDrop = 2.2,
}) {
  final cleanUnbiased = unbiasedText.trim();
  if (pPrice < minLayoutConfidence || logpTC.isEmpty) {
    return BiasedDecodeOutcome(text: cleanUnbiased, applied: false, reason: 'low_layout_conf');
  }
  if (isPriceText(cleanUnbiased)) {
    return BiasedDecodeOutcome(text: cleanUnbiased, applied: false, reason: 'already_valid_price');
  }
  if (kPriceColumnAllowlist.contains(cleanUnbiased)) {
    return BiasedDecodeOutcome(text: cleanUnbiased, applied: false, reason: 'price_column_allowlist');
  }
  final visConf = computeVisualConfidence(logpTC);
  if (visConf.meanPeakProb >= 0.90 && visConf.minMargin >= 1.8) {
    return BiasedDecodeOutcome(text: cleanUnbiased, applied: false, reason: 'visual_confident_skip');
  }

  // Build bounded per-class bias vector (scaled by pPrice, hard-capped at +2.0)
  final scale = ((pPrice - 0.5) / 0.5).clamp(0.2, 1.0);
  final numClasses = logpTC.first.length;
  final bias = List<double>.filled(numClasses, 0.0);
  for (final e in charToId.entries) {
    final idx = e.value;
    if (idx <= 0 || idx >= numClasses) continue;
    final ch = e.key;
    if (_kCurrencyChars.contains(ch)) {
      bias[idx] = math.min(maxLogitCap, 1.9 * scale);
    } else if (_kDigitChars.contains(ch)) {
      bias[idx] = math.min(maxLogitCap, 1.7 * scale);
    } else if (_kKanjiDigitChars.contains(ch)) {
      bias[idx] = math.min(maxLogitCap, 1.5 * scale);
    } else if (_kPricePunctChars.contains(ch)) {
      bias[idx] = math.min(maxLogitCap, 0.8 * scale);
    }
  }

  // Re-normalize logp + bias with log_softmax per frame
  final List<List<double>> biasedLogp = logpTC.map<List<double>>((frame) {
    if (frame is SparseLogpFrame) {
      final k = frame.topIds.length;
      final rawBlk = frame.blankLogp + bias[0];
      var maxV = rawBlk;
      final rawVals = List<double>.filled(k, _negInf);
      for (var i = 0; i < k; i++) {
        final cid = frame.topIds[i];
        final v = frame.topVals[i] + (cid < bias.length ? bias[cid] : 0.0);
        rawVals[i] = v;
        if (v > maxV) maxV = v;
      }
      var sumExp = rawBlk > _negInf ? math.exp(rawBlk - maxV) : 0.0;
      for (var i = 0; i < k; i++) {
        if (rawVals[i] > _negInf) sumExp += math.exp(rawVals[i] - maxV);
      }
      final lse = maxV + math.log(sumExp > 0.0 ? sumExp : 1e-12);
      final order = List<int>.generate(k, (i) => i)
        ..sort((a, b) => rawVals[b].compareTo(rawVals[a]));
      return SparseLogpFrame(
        numClasses: frame.numClasses,
        blankLogp: rawBlk - lse,
        topIds: [for (final i in order) frame.topIds[i]],
        topVals: [for (final i in order) rawVals[i] - lse],
      );
    }
    final out = List<double>.filled(frame.length, _negInf);
    var maxV = _negInf;
    for (var i = 0; i < frame.length; i++) {
      final v = frame[i] == _negInf ? _negInf : frame[i] + bias[i];
      out[i] = v;
      if (v > maxV) maxV = v;
    }
    var sumExp = 0.0;
    for (var i = 0; i < out.length; i++) {
      if (out[i] > _negInf) sumExp += math.exp(out[i] - maxV);
    }
    final lse = maxV + math.log(sumExp);
    for (var i = 0; i < out.length; i++) {
      if (out[i] > _negInf) out[i] -= lse;
    }
    return out;
  }).toList(growable: false);

  final rawBiased = ctcPrefixBeamDecode(
    biasedLogp,
    idToChar,
    lm: lm,
    alphaLm: alphaLm,
    beamWidth: 5,
    topkT: 6,
    digitNeutral: true,
  );
  final candText = canonicalizeOcrText(rawBiased);
  if (candText.isEmpty || candText == cleanUnbiased) {
    return BiasedDecodeOutcome(text: cleanUnbiased, applied: false, reason: 'unchanged');
  }
  if (!_isValidPriceHypothesis(candText)) {
    return BiasedDecodeOutcome(text: cleanUnbiased, applied: false, reason: 'invalid_price_grammar_reject');
  }

  // Exact CTC-forward visual NLL drop guard against UNBIASED logpTC
  final baseIds = encodeTextToVocabIds(cleanUnbiased, charToId);
  final candIds = encodeTextToVocabIds(candText, charToId);
  if (baseIds != null && candIds != null) {
    final baseLp = ctcForwardLogProb(logpTC, baseIds);
    final candLp = ctcForwardLogProb(logpTC, candIds);
    if (!candLp.isFinite || (baseLp - candLp) > maxNllDrop) {
      return BiasedDecodeOutcome(text: cleanUnbiased, applied: false, reason: 'visual_nll_guard_reject');
    }
  }

  return BiasedDecodeOutcome(text: candText, applied: true, reason: 'price_bias_applied');
}

// ---------------------------------------------------------------------------
// 2. Uncertainty-Gated Category Decoding Bias (`contextual_bias_decoder.py` port)
// ---------------------------------------------------------------------------

class _CatTrieNode {
  final Map<int, _CatTrieNode> children = {};
  bool isTerminal = false;
}

class CategoryPrefixTrie {
  CategoryPrefixTrie(Iterable<String> terms, {this.bonusPerChar = 0.22, this.maxBonus = 0.90}) {
    for (final raw in terms) {
      final t = raw.trim();
      if (t.runes.length < 2) continue;
      var cur = _root;
      for (final cp in t.runes) {
        cur = cur.children.putIfAbsent(cp, _CatTrieNode.new);
      }
      cur.isTerminal = true;
    }
  }

  final _CatTrieNode _root = _CatTrieNode();
  final double bonusPerChar;
  final double maxBonus;

  double prefixBonus(String prefix) {
    if (prefix.isEmpty) return 0.0;
    var cur = _root;
    var matchedLen = 0;
    for (final cp in prefix.runes) {
      final nxt = cur.children[cp];
      if (nxt == null) return 0.0;
      cur = nxt;
      matchedLen++;
    }
    if (matchedLen < 2) return 0.0;
    final raw = (matchedLen - 1) * bonusPerChar + (cur.isTerminal ? 0.15 : 0.0);
    return raw > maxBonus ? maxBonus : raw;
  }
}

/// Apply uncertainty-gated category prefix-trie bias with all 4 hard guards.
BiasedDecodeOutcome decodeWithCategoryBias({
  required List<List<double>> logpTC,
  required Map<int, String> idToChar,
  required Map<String, int> charToId,
  required String unbiasedText,
  required CategoryPrefixTrie trie,
  required double alphaLm,
  CharNGramLMV2? lm,
  double maxNllDrop = 1.60,
}) {
  final cleanUnbiased = unbiasedText.trim();
  if (cleanUnbiased.runes.length <= 2) {
    return BiasedDecodeOutcome(text: cleanUnbiased, applied: false, reason: 'short_string_guard');
  }
  if (isPriceText(cleanUnbiased) || RegExp(r'[0-9]').hasMatch(cleanUnbiased)) {
    return BiasedDecodeOutcome(text: cleanUnbiased, applied: false, reason: 'numeric_price_guard');
  }
  final visConf = computeVisualConfidence(logpTC);
  if (visConf.meanPeakProb >= 0.92 && visConf.minMargin >= 2.0) {
    return BiasedDecodeOutcome(text: cleanUnbiased, applied: false, reason: 'visual_confident_skip');
  }

  final rawBiased = ctcPrefixBeamDecode(
    logpTC,
    idToChar,
    lm: lm,
    alphaLm: alphaLm,
    beamWidth: 5,
    topkT: 6,
    digitNeutral: true,
    prefixBonusFn: trie.prefixBonus,
  );
  final candText = canonicalizeOcrText(rawBiased);
  if (candText.isEmpty || candText == cleanUnbiased) {
    return BiasedDecodeOutcome(text: cleanUnbiased, applied: false, reason: 'unchanged');
  }

  final baseIds = encodeTextToVocabIds(cleanUnbiased, charToId);
  final candIds = encodeTextToVocabIds(candText, charToId);
  if (baseIds != null && candIds != null) {
    final baseLp = ctcForwardLogProb(logpTC, baseIds);
    final candLp = ctcForwardLogProb(logpTC, candIds);
    if (!candLp.isFinite || (baseLp - candLp) > maxNllDrop) {
      return BiasedDecodeOutcome(text: cleanUnbiased, applied: false, reason: 'visual_nll_guard_reject');
    }
  }

  return BiasedDecodeOutcome(text: candText, applied: true, reason: 'category_bias_applied');
}
