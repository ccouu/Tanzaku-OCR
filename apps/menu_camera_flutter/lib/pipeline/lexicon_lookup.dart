/// Shared Stage 4 Lexicon V3 Trie + Protected Spans + Particle Guard + Read-Only Translation Lookup.
///
/// Exact Dart port of the core segmentation & translation formatting semantics in
/// `src/recognition/lexicon_lookup/` and `src/deployment/desktop_backend.py`:
///   - O(L) exact-match pre-pass on the 12,471-entry Lexicon V3 index (never starved by fuzzy DFS)
///   - Protected number/price spans (`1800円`, `¥1,280`)
///   - Particle protection (`でのをにとはがもや` — preserves `季節/の/先付/と/前菜` while protecting compounds
///     like `胡麻豆腐`, `親子丼`, `幕の内`)
///   - Auto-correct OFF; read-only SQLite overrides & reviewed phrase plans via `TranslationStore`.
library;

import 'dart:convert';
import 'dart:math' as math;

import '../models/contracts.dart';
import 'canonical_ctc_decoder.dart';

const Set<String> kParticleChars = {'で', 'の', 'を', 'に', 'と', 'は', 'が', 'も', 'や'};
final RegExp _protectedPriceRe = RegExp(r'[¥￥]?[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?(?:円|税込|税抜)?');
final RegExp _symbolOnlyRe = RegExp(r'^[\s0-9.,¥￥円()（）/\-~〜・&＆+%!！?？:：]+$');

class TranslationRecord {
  const TranslationRecord({
    required this.canonicalJp,
    required this.nameEn,
    this.readingHiragana = '',
    this.dbId,
  });

  final String canonicalJp;
  final String nameEn;
  final String readingHiragana;
  final int? dbId;
}

class PhrasePlanRecord {
  const PhrasePlanRecord({
    required this.canonicalPhrase,
    required this.phraseEn,
    this.provenanceSource,
  });

  final String canonicalPhrase;
  final String phraseEn;
  final String? provenanceSource;
}

/// Abstract read-only translation store (implemented by native iOS SQLite or in-memory test store).
abstract class ReadOnlyTranslationStore {
  Future<Map<String, TranslationRecord>> lookupTerms(Set<String> terms);
  Future<PhrasePlanRecord?> lookupPhrasePlan(String canonicalPhrase);
}

class InMemoryTranslationStore implements ReadOnlyTranslationStore {
  InMemoryTranslationStore({
    Map<String, TranslationRecord>? terms,
    Map<String, PhrasePlanRecord>? phrasePlans,
  })  : _terms = terms ?? const {},
        _phrasePlans = phrasePlans ?? const {};

  final Map<String, TranslationRecord> _terms;
  final Map<String, PhrasePlanRecord> _phrasePlans;

  @override
  Future<Map<String, TranslationRecord>> lookupTerms(Set<String> terms) async {
    return {
      for (final t in terms)
        if (_terms.containsKey(t)) t: _terms[t]!,
    };
  }

  @override
  Future<PhrasePlanRecord?> lookupPhrasePlan(String canonicalPhrase) async =>
      _phrasePlans[canonicalPhrase];
}

class _TrieNode {
  final Map<int, _TrieNode> children = {};
  String? terminalTerm;
  int? dbId;
}

class LexiconFuzzyHit {
  const LexiconFuzzyHit({
    required this.term,
    required this.editDistance,
    this.dbId,
  });

  final String term;
  final int editDistance;
  final int? dbId;
}

class LexiconV3Index {
  LexiconV3Index._(
    this._root,
    this.entryCount,
    this.termCategories,
    this.termsByCategory,
  );

  factory LexiconV3Index.fromJsonString(String jsonText) {
    final obj = jsonDecode(jsonText) as Map<String, dynamic>;
    final entries = (obj['entries'] as List?) ?? const [];
    final root = _TrieNode();
    final termCats = <String, List<String>>{};
    final byCat = <String, List<String>>{};
    var count = 0;
    for (final raw in entries) {
      if (raw is! Map) continue;
      final term = (raw['canonical_term'] ?? raw['display_term'] ?? '').toString().trim();
      if (term.isEmpty) continue;
      var cur = root;
      for (final cp in term.runes) {
        cur = cur.children.putIfAbsent(cp, _TrieNode.new);
      }
      cur.terminalTerm = term;
      cur.dbId = (raw['db_id'] as num?)?.toInt();
      final rawCats = raw['categories'];
      if (rawCats is List && rawCats.isNotEmpty) {
        final cats = rawCats
            .map((e) => e.toString().trim())
            .where((c) => c.isNotEmpty && c != 'other')
            .toList(growable: false);
        if (cats.isNotEmpty) {
          termCats[term] = cats;
          for (final c in cats) {
            (byCat[c] ??= <String>[]).add(term);
          }
        }
      }
      count++;
    }
    return LexiconV3Index._(root, count, termCats, byCat);
  }

  factory LexiconV3Index.fromTerms(
    Iterable<String> terms, {
    Map<String, List<String>>? termCategories,
  }) {
    final root = _TrieNode();
    final termCats = <String, List<String>>{};
    final byCat = <String, List<String>>{};
    var count = 0;
    for (final raw in terms) {
      final term = raw.trim();
      if (term.isEmpty) continue;
      var cur = root;
      for (final cp in term.runes) {
        cur = cur.children.putIfAbsent(cp, _TrieNode.new);
      }
      cur.terminalTerm = term;
      count++;
    }
    if (termCategories != null) {
      for (final e in termCategories.entries) {
        final cats = e.value.where((c) => c.isNotEmpty && c != 'other').toList();
        if (cats.isNotEmpty) {
          termCats[e.key] = cats;
          for (final c in cats) {
            (byCat[c] ??= <String>[]).add(e.key);
          }
        }
      }
    }
    return LexiconV3Index._(root, count, termCats, byCat);
  }

  final _TrieNode _root;
  final int entryCount;
  final Map<String, List<String>> termCategories;
  final Map<String, List<String>> termsByCategory;

  /// Find all exact lexicon matches starting at Unicode code-point index `start` in `cps`.
  List<ExactSpan> exactMatchesAt(List<int> cps, int start) {
    final out = <ExactSpan>[];
    var cur = _root;
    for (var i = start; i < cps.length; i++) {
      final nxt = cur.children[cps[i]];
      if (nxt == null) break;
      cur = nxt;
      if (cur.terminalTerm != null) {
        out.add(ExactSpan(start, i + 1, cur.terminalTerm!, cur.dbId));
      }
    }
    return out;
  }

  /// Bounded Levenshtein Trie DFS returning up to [maxCandidates] fuzzy neighbors
  /// within [maxEditDistance] of [query] (excluding exact matches).
  /// Uses reusable depth row buffers and a strict node-visit cap.
  List<LexiconFuzzyHit> fuzzyMatches(
    String query, {
    int maxEditDistance = 1,
    int maxCandidates = 15,
    int maxNodeVisits = 4000,
  }) {
    final q = query.runes.toList(growable: false);
    final m = q.length;
    if (m < 2 || maxEditDistance <= 0) return const [];
    final hits = <LexiconFuzzyHit>[];
    final maxDepth = m + maxEditDistance;
    final rowBufs = List<List<int>>.generate(
      maxDepth + 2,
      (_) => List<int>.filled(m + 1, 0),
    );
    for (var i = 0; i <= m; i++) {
      rowBufs[0][i] = i;
    }
    var visitedNodes = 0;

    void dfs(_TrieNode node, int depth) {
      if (visitedNodes >= maxNodeVisits || hits.length >= maxCandidates * 3) {
        return;
      }
      visitedNodes++;
      if (depth > maxDepth) return;
      final prevRow = rowBufs[depth];
      final curRow = rowBufs[depth + 1];

      for (final entry in node.children.entries) {
        final cp = entry.key;
        final child = entry.value;
        curRow[0] = prevRow[0] + 1;
        var rowMin = curRow[0];
        for (var j = 1; j <= m; j++) {
          final insertCost = curRow[j - 1] + 1;
          final deleteCost = prevRow[j] + 1;
          final replaceCost = prevRow[j - 1] + (q[j - 1] == cp ? 0 : 1);
          var best = insertCost < deleteCost ? insertCost : deleteCost;
          if (replaceCost < best) best = replaceCost;
          curRow[j] = best;
          if (best < rowMin) rowMin = best;
        }
        final term = child.terminalTerm;
        if (term != null && curRow[m] > 0 && curRow[m] <= maxEditDistance) {
          hits.add(LexiconFuzzyHit(
            term: term,
            editDistance: curRow[m],
            dbId: child.dbId,
          ));
        }
        if (rowMin <= maxEditDistance && depth < maxDepth) {
          dfs(child, depth + 1);
        }
      }
    }

    dfs(_root, 0);
    hits.sort((a, b) {
      final c = a.editDistance.compareTo(b.editDistance);
      if (c != 0) return c;
      final da = (a.term.runes.length - m).abs();
      final db = (b.term.runes.length - m).abs();
      return da.compareTo(db);
    });
    if (hits.length > maxCandidates) {
      return hits.sublist(0, maxCandidates);
    }
    return hits;
  }

  static const Set<int> _kNarrowPitchCps = {
    0x31, 0x6C, 0x49, 0x7C, 0x30FB, 0x3001, 0x3002, 0x2E, 0x2C,
    0x28, 0x29, 0xFF08, 0xFF09, 0x300C, 0x300D, 0x300E, 0x300F,
    0x30FC, 0x2D, 0x2010, 0x2F, 0xFF0F, 0x20,
  };

  /// Stage-2 Top-10 Logit-Constrained Trie Search with CTC Pitch-Guided Deletion Rescue.
  /// Walks only Trie edges supported by top-K CTC logits at uncertain positions,
  /// allows skipping low-confidence insertions, and rescues deleted characters inside
  /// double-wide inter-peak gaps exhibiting a blank-logit dip.
  List<LexiconFuzzyHit> searchLogitConstrainedTrie(
    List<List<double>> logpTC,
    Map<int, String> idToChar, {
    double thresholdProb = 0.90,
    double confidentMargin = 3.0,
    int topkUncertain = 10,
    double skipProbThreshold = 0.70,
    int maxSkips = 1,
    bool enablePitchDeletionRescue = true,
    double pitchGapRatio = 1.5,
    double deletionRescueMargin = 3.5,
    int deletionTopk = 3,
    int maxInserts = 1,
    int maxNodeVisits = 4000,
    int maxCandidates = 10,
  }) {
    final tLen = logpTC.length;
    if (tLen == 0) return const [];
    final kFetch = math.max(topkUncertain, math.max(deletionTopk, 2));

    // Extract top-K non-blank per frame via zero-sort linear scan
    final pBlk = List<double>.filled(tLen, -1e9);
    final nbIds = List<List<int>>.generate(tLen, (_) => List<int>.filled(kFetch, 0));
    final nbVals = List<List<double>>.generate(tLen, (_) => List<double>.filled(kFetch, -1e9));
    final nbCounts = List<int>.filled(tLen, 0);

    for (var t = 0; t < tLen; t++) {
      final row = logpTC[t];
      pBlk[t] = row[0];
      final outI = nbIds[t];
      final outV = nbVals[t];
      var cnt = 0;
      for (var c = 1; c < row.length; c++) {
        final v = row[c];
        if (v <= -1e8) continue;
        if (cnt < kFetch) {
          var pos = cnt;
          while (pos > 0 && v > outV[pos - 1]) {
            outV[pos] = outV[pos - 1];
            outI[pos] = outI[pos - 1];
            pos--;
          }
          outV[pos] = v;
          outI[pos] = c;
          cnt++;
        } else if (v > outV[kFetch - 1]) {
          var pos = kFetch - 1;
          while (pos > 0 && v > outV[pos - 1]) {
            outV[pos] = outV[pos - 1];
            outI[pos] = outI[pos - 1];
            pos--;
          }
          outV[pos] = v;
          outI[pos] = c;
        }
      }
      nbCounts[t] = cnt;
    }

    // 1. Greedy emitted spans
    final spanCids = <int>[];
    final spanStarts = <int>[];
    final spanEnds = <int>[];
    final spanPeaks = <int>[];
    var prev = 0;
    for (var t = 0; t < tLen; t++) {
      final cid = (nbCounts[t] > 0 && nbVals[t][0] > pBlk[t]) ? nbIds[t][0] : 0;
      if (cid != 0) {
        if (cid == prev && spanCids.isNotEmpty) {
          final last = spanCids.length - 1;
          spanEnds[last] = t;
          if (nbVals[t][0] > nbVals[spanPeaks[last]][0]) {
            spanPeaks[last] = t;
          }
        } else {
          spanCids.add(cid);
          spanStarts.add(t);
          spanEnds.add(t);
          spanPeaks.add(t);
        }
      }
      prev = cid;
    }

    int? normSingleCp(int cid) {
      final raw = idToChar[cid];
      if (raw == null || raw.isEmpty) return null;
      final canon = canonicalizeOcrText(raw);
      if (canon.isEmpty || canon.trim().isEmpty) return null;
      final r = canon.runes;
      return r.length == 1 ? r.first : null;
    }

    List<({int cp, double lp})> frameCands(int t, int k) {
      final best = <int, double>{};
      final lim = math.min(k, nbCounts[t]);
      for (var i = 0; i < lim; i++) {
        final cp = normSingleCp(nbIds[t][i]);
        if (cp == null) continue;
        final lp = nbVals[t][i];
        final prevLp = best[cp];
        if (prevLp == null || lp > prevLp) best[cp] = lp;
      }
      final list = best.entries.map((e) => (cp: e.key, lp: e.value)).toList()
        ..sort((a, b) => b.lp.compareTo(a.lp));
      return list;
    }

    final positions = <({
      int cp,
      int peakT,
      int startT,
      int endT,
      double prob,
      List<({int cp, double lp})> cands,
      bool allowSkip,
    })>[];

    for (var i = 0; i < spanCids.length; i++) {
      final cp = normSingleCp(spanCids[i]);
      if (cp == null) continue;
      final pt = spanPeaks[i];
      final top1Lp = nbVals[pt][0];
      final top2Nb = nbCounts[pt] > 1 ? nbVals[pt][1] : -1e9;
      final runnerUp = pBlk[pt] > top2Nb ? pBlk[pt] : top2Nb;
      final prob = math.exp(top1Lp);
      final margin = top1Lp - runnerUp;
      final isConf = prob >= thresholdProb && margin >= confidentMargin;
      final cands = isConf ? [(cp: cp, lp: top1Lp)] : frameCands(pt, topkUncertain);
      positions.add((
        cp: cp,
        peakT: pt,
        startT: spanStarts[i],
        endT: spanEnds[i],
        prob: prob,
        cands: cands.isNotEmpty ? cands : [(cp: cp, lp: top1Lp)],
        allowSkip: prob < skipProbThreshold,
      ));
    }

    final pLen = positions.length;
    if (pLen == 0) return const [];

    // 2. Estimate character pitch P & detect wide gaps with blank-logit dips
    final gapCands = <int, List<({int cp, double lp})>>{};
    if (enablePitchDeletionRescue) {
      final deltas = <int>[];
      for (var i = 0; i < pLen - 1; i++) {
        final a = positions[i];
        final b = positions[i + 1];
        if (a.prob >= 0.90 &&
            b.prob >= 0.90 &&
            !_kNarrowPitchCps.contains(a.cp) &&
            !_kNarrowPitchCps.contains(b.cp)) {
          deltas.add(b.peakT - a.peakT);
        }
      }
      double? pitch;
      if (deltas.length >= 3) {
        deltas.sort();
        pitch = deltas[deltas.length ~/ 2].toDouble();
      }

      final gapBounds = <(int, int, int)>[
        (0, 0, math.max(0, positions[0].startT - 1)),
        for (var i = 0; i < pLen - 1; i++)
          (i + 1, positions[i].endT + 2, positions[i + 1].startT - 1),
        (pLen, positions[pLen - 1].endT + 2, tLen),
      ];
      for (final (gapIdx, tLo, tHi) in gapBounds) {
        if (tHi <= tLo) continue;
        if (gapIdx > 0 && gapIdx < pLen) {
          final spanDt = positions[gapIdx].peakT - positions[gapIdx - 1].peakT;
          final minReq = pitch != null ? pitchGapRatio * pitch : 4.0;
          if (spanDt < minReq) continue;
        } else {
          final minEdge = pitch != null ? 0.8 * pitch : 3.0;
          if ((tHi - tLo) < minEdge) continue;
        }
        int? bestT;
        var bestDiff = deletionRescueMargin;
        for (var t = tLo; t < tHi; t++) {
          if (nbCounts[t] == 0) continue;
          final diff = pBlk[t] - nbVals[t][0];
          if (diff < bestDiff) {
            bestDiff = diff;
            bestT = t;
          }
        }
        if (bestT != null) {
          final gc = frameCands(bestT, deletionTopk);
          if (gc.isNotEmpty) gapCands[gapIdx] = gc;
        }
      }
    }

    // 3. Walk Trie constrained strictly by logit candidates
    var visits = 0;
    final bestScoreByTerm = <String, ({LexiconFuzzyHit hit, double score})>{};

    void walk(
      _TrieNode node,
      int pos,
      int skips,
      int inserts,
      int edits,
      double score,
      bool triedGap,
    ) {
      if (visits >= maxNodeVisits) return;
      if (!triedGap && inserts < maxInserts) {
        final gc = gapCands[pos];
        if (gc != null) {
          for (final c in gc) {
            final child = node.children[c.cp];
            if (child == null) continue;
            visits++;
            if (visits >= maxNodeVisits) return;
            walk(child, pos, skips, inserts + 1, edits + 1, score + c.lp, true);
          }
        }
      }
      if (pos == pLen) {
        final term = node.terminalTerm;
        if (term != null) {
          final prevHit = bestScoreByTerm[term];
          if (prevHit == null || score > prevHit.score) {
            bestScoreByTerm[term] = (
              hit: LexiconFuzzyHit(
                term: term,
                editDistance: math.max(1, edits),
                dbId: node.dbId,
              ),
              score: score,
            );
          }
        }
        return;
      }
      final p = positions[pos];
      for (final c in p.cands) {
        final child = node.children[c.cp];
        if (child == null) continue;
        visits++;
        if (visits >= maxNodeVisits) return;
        final isSub = c.cp != p.cp ? 1 : 0;
        walk(child, pos + 1, skips, inserts, edits + isSub, score + c.lp, false);
      }
      if (p.allowSkip && skips < maxSkips) {
        walk(node, pos + 1, skips + 1, inserts, edits + 1, score - 1.5, false);
      }
    }

    walk(_root, 0, 0, 0, 0, 0.0, false);
    final ranked = bestScoreByTerm.values.toList()
      ..sort((a, b) => b.score.compareTo(a.score));
    return ranked.take(maxCandidates).map((e) => e.hit).toList(growable: false);
  }
}

class ExactSpan {
  const ExactSpan(this.start, this.end, this.term, this.dbId);
  final int start;
  final int end;
  final String term;
  final int? dbId;
}

class LexiconSegment {
  const LexiconSegment(this.start, this.end, this.text, this.kind, {this.dbId});
  final int start;
  final int end;
  final String text;
  final String kind; // 'exact' | 'protected' | 'particle' | 'symbol' | 'unmatched' | 'whitespace'
  final int? dbId;
}

class LexiconV3Pipeline {
  LexiconV3Pipeline(this.index, this.store);

  final LexiconV3Index index;
  final ReadOnlyTranslationStore store;
  final Map<String, TranslationRecord?> _termCache = <String, TranslationRecord?>{};
  static const int _kMaxTermCache = 10000;

  /// Pre-fetch SQLite translations for all exact terms on a page in a single bridge call.
  Future<void> prefetchPageTerms(Iterable<String> decodedLines) async {
    final missing = <String>{};
    for (final line in decodedLines) {
      if (line.trim().isEmpty) continue;
      for (final seg in segment(line)) {
        if (seg.kind == 'exact' && !_termCache.containsKey(seg.text)) {
          missing.add(seg.text);
        }
      }
    }
    if (missing.isEmpty) return;
    if (_termCache.length + missing.length > _kMaxTermCache) {
      _termCache.clear();
    }
    final fetched = await store.lookupTerms(missing);
    for (final t in missing) {
      _termCache[t] = fetched[t];
    }
  }

  Future<Map<String, TranslationRecord>> _lookupTermsCached(Set<String> terms) async {
    if (terms.isEmpty) return const {};
    final missing = <String>{};
    for (final t in terms) {
      if (!_termCache.containsKey(t)) missing.add(t);
    }
    if (missing.isNotEmpty) {
      if (_termCache.length + missing.length > _kMaxTermCache) {
        _termCache.clear();
      }
      final fetched = await store.lookupTerms(missing);
      for (final t in missing) {
        _termCache[t] = fetched[t];
      }
    }
    final out = <String, TranslationRecord>{};
    for (final t in terms) {
      final hit = _termCache[t];
      if (hit != null) out[t] = hit;
    }
    return out;
  }

  /// Segment `decodedOcr` using bounded DP prioritizing longest exact lexicon matches,
  /// protected price/number spans, and particles between exact terms (preserving compounds).
  List<LexiconSegment> segment(String decodedOcr) {
    final cps = decodedOcr.runes.toList();
    final n = cps.length;
    if (n == 0) return const [];

    String slice(int a, int b) => String.fromCharCodes(cps.sublist(a, b));

    // Precompute protected price/numeric spans by code-point index
    final protectedAt = <int, int>{};
    // Map UTF-16 offset -> code-point offset
    final cuToCp = <int, int>{};
    var cuIdx = 0;
    for (var cpIdx = 0; cpIdx < n; cpIdx++) {
      cuToCp[cuIdx] = cpIdx;
      cuIdx += cps[cpIdx] > 0xFFFF ? 2 : 1;
    }
    cuToCp[cuIdx] = n;
    for (final m in _protectedPriceRe.allMatches(decodedOcr)) {
      final s = cuToCp[m.start];
      final e = cuToCp[m.end];
      if (s != null && e != null && e > s) {
        protectedAt[s] = e;
      }
    }

    // DP: maximize coverage score (prefer longer exact lexicon matches over split pieces)
    final dpScore = List<double>.filled(n + 1, -1e9);
    final dpChoice = List<LexiconSegment?>.filled(n + 1, null);
    dpScore[n] = 0.0;

    for (var i = n - 1; i >= 0; i--) {
      final ch = String.fromCharCode(cps[i]);
      // 1. Whitespace (always classify as whitespace, never symbol)
      if (ch.trim().isEmpty) {
        dpScore[i] = dpScore[i + 1];
        dpChoice[i] = LexiconSegment(i, i + 1, ch, 'whitespace');
        continue;
      }
      // 2. Exact lexicon matches (prefer longest whole compound: length^2 bonus!)
      for (final m in index.exactMatchesAt(cps, i)) {
        final len = m.end - m.start;
        final sc = (len * 10.0 + len * len * 1.5) + dpScore[m.end];
        if (sc > dpScore[i]) {
          dpScore[i] = sc;
          dpChoice[i] = LexiconSegment(m.start, m.end, m.term, 'exact', dbId: m.dbId);
        }
      }
      // 3. Protected number/price span
      final pEnd = protectedAt[i];
      if (pEnd != null) {
        final len = pEnd - i;
        final sc = (len * 9.0 + len * len * 1.2) + dpScore[pEnd];
        if (sc > dpScore[i]) {
          dpScore[i] = sc;
          dpChoice[i] = LexiconSegment(i, pEnd, slice(i, pEnd), 'protected');
        }
      }
      // 4. Particle (single char between terms)
      if (kParticleChars.contains(ch)) {
        final sc = 2.0 + dpScore[i + 1];
        if (sc > dpScore[i]) {
          dpScore[i] = sc;
          dpChoice[i] = LexiconSegment(i, i + 1, ch, 'particle');
        }
      }
      // 5. Symbol or unmatched single char (merged afterwards)
      final fallbackKind = _symbolOnlyRe.hasMatch(ch) ? 'symbol' : 'unmatched';
      final sc = (fallbackKind == 'symbol' ? 1.0 : -5.0) + dpScore[i + 1];
      if (sc > dpScore[i]) {
        dpScore[i] = sc;
        dpChoice[i] = LexiconSegment(i, i + 1, ch, fallbackKind);
      }
    }

    // Reconstruct & merge adjacent unmatched spans
    final raw = <LexiconSegment>[];
    var pos = 0;
    while (pos < n) {
      final seg = dpChoice[pos]!;
      raw.add(seg);
      pos = seg.end;
    }
    final merged = <LexiconSegment>[];
    for (final s in raw) {
      if (merged.isNotEmpty &&
          merged.last.kind == 'unmatched' &&
          s.kind == 'unmatched') {
        final prev = merged.removeLast();
        merged.add(LexiconSegment(prev.start, s.end, '${prev.text}${s.text}', 'unmatched'));
      } else {
        merged.add(s);
      }
    }
    return merged;
  }

  Future<CropTranslation> lookupAndFormat(
    String decodedOcr, {
    List<List<double>>? logpTC,
    Map<String, int>? charToId,
    Map<int, String>? idToChar,
    double? minProb,
    double? minMargin,
  }) async {
    if (decodedOcr.trim().isEmpty) {
      return const CropTranslation(
        primaryEnglish: 'No readable text',
        reviewedWholePhraseEn: null,
        translationStatus: 'no_readable_text',
        components: [],
        suggestions: [],
      );
    }

    final segs = segment(decodedOcr);
    final exactTerms = {
      for (final s in segs)
        if (s.kind == 'exact') s.text,
    };
    final trMap = await _lookupTermsCached(exactTerms);
    final phrasePlan = await store.lookupPhrasePlan(decodedOcr);

    final components = <TranslationComponent>[];
    final compEnParts = <String>[];
    var hasExactEn = false;
    var hasExactAwait = false;
    var hasUnmatched = false;
    var hasProtected = false;
    final unmatchedSpans = <String>[];

    for (final seg in segs) {
      if (seg.kind == 'whitespace') continue;
      if (seg.kind == 'protected') {
        hasProtected = true;
        components.add(TranslationComponent(
            text: seg.text, kind: 'number_or_price', english: seg.text));
        compEnParts.add(seg.text);
        continue;
      }
      if (seg.kind == 'exact') {
        final tr = trMap[seg.text];
        final en = (tr?.nameEn ?? '').trim();
        if (en.isNotEmpty) {
          hasExactEn = true;
          components.add(TranslationComponent(
            text: seg.text,
            kind: 'exact',
            english: en,
            reading: tr?.readingHiragana ?? '',
          ));
          compEnParts.add(en);
        } else {
          hasExactAwait = true;
          components.add(TranslationComponent(
            text: seg.text,
            kind: 'await_for_translation',
            english: 'Await for translation',
            reading: tr?.readingHiragana ?? '',
          ));
          compEnParts.add('Await for translation');
        }
        continue;
      }
      if (seg.kind == 'particle') {
        components.add(TranslationComponent(text: seg.text, kind: 'particle', english: ''));
        continue;
      }
      if (seg.kind == 'symbol') {
        components.add(TranslationComponent(text: seg.text, kind: 'symbol', english: seg.text));
        compEnParts.add(seg.text);
        continue;
      }
      hasUnmatched = true;
      unmatchedSpans.add(seg.text);
      components.add(TranslationComponent(
          text: seg.text, kind: 'unmatched', english: 'No lexicon match'));
      compEnParts.add('[${seg.text}]');
    }

    // 3-Stage Fuzzy Cascade (never overwrites decodedOcr; suggestion-only):
    // Skip fuzzy completely on Tier-0 high-confidence OCR (minProb >= 0.92 & minMargin >= 4.0).
    final suggestions = <FuzzySuggestion>[];
    final trimmed = decodedOcr.trim();
    final isHighConfOcr = (minProb != null && minProb >= 0.92) &&
        (minMargin != null && minMargin >= 4.0);
    final needsFuzzy = hasUnmatched && !isHighConfOcr && !_symbolOnlyRe.hasMatch(trimmed);
    if (needsFuzzy) {
      final candidateSpecs = <({String sourceSpan, String fullLine, LexiconFuzzyHit hit})>[];
      final seenTerms = <String>{};

      // Stage 2: Top-10 Logit-Constrained Trie + CTC Pitch-Guided Deletion Rescue (~0.25 ms)
      if (logpTC != null && logpTC.isNotEmpty && idToChar != null) {
        final logitHits = index.searchLogitConstrainedTrie(
          logpTC,
          idToChar,
          maxCandidates: 10,
        );
        for (final hit in logitHits) {
          if (hit.term != trimmed && seenTerms.add(hit.term)) {
            candidateSpecs.add((sourceSpan: trimmed, fullLine: hit.term, hit: hit));
          }
        }
      }

      // Stage 3: Bounded ed=1 Levenshtein fallback ONLY when Stage 2 returned 0 hits
      if (candidateSpecs.isEmpty) {
        final wholeLen = trimmed.runes.length;
        if (wholeLen >= 3 && wholeLen <= 14 && !exactTerms.contains(trimmed)) {
          for (final hit in index.fuzzyMatches(
            trimmed,
            maxEditDistance: 1,
            maxCandidates: 15,
            maxNodeVisits: 4000,
          )) {
            if (seenTerms.add(hit.term)) {
              candidateSpecs.add((sourceSpan: trimmed, fullLine: hit.term, hit: hit));
            }
          }
        }
        if (candidateSpecs.isEmpty) {
          for (final span in unmatchedSpans) {
            final sLen = span.runes.length;
            if (sLen < 2 || sLen > 12) continue;
            for (final hit in index.fuzzyMatches(
              span,
              maxEditDistance: 1,
              maxCandidates: 10,
              maxNodeVisits: 4000,
            )) {
              if (seenTerms.add(hit.term)) {
                final replaced = trimmed.replaceFirst(span, hit.term);
                candidateSpecs.add((sourceSpan: span, fullLine: replaced, hit: hit));
              }
            }
          }
        }
      }

      if (candidateSpecs.isNotEmpty) {
        final scored = <({String sourceSpan, LexiconFuzzyHit hit, double score, String tag})>[];
        double? baseLogp;
        if (logpTC != null && charToId != null && logpTC.isNotEmpty) {
          final baseIds = encodeTextToVocabIds(trimmed, charToId);
          if (baseIds != null && baseIds.isNotEmpty) {
            baseLogp = ctcForwardLogProb(logpTC, baseIds);
          }
        }
        for (final spec in candidateSpecs) {
          if (baseLogp != null && logpTC != null && charToId != null) {
            final candIds = encodeTextToVocabIds(spec.fullLine, charToId);
            if (candIds == null || candIds.isEmpty) continue;
            final candLogp = ctcForwardLogProb(logpTC, candIds);
            final nllDrop = baseLogp - candLogp;
            if (!candLogp.isFinite || nllDrop > 4.5) continue;
            scored.add((
              sourceSpan: spec.sourceSpan,
              hit: spec.hit,
              score: candLogp,
              tag: 'ctc_fuzzy_ed${spec.hit.editDistance} (ΔNLL ${math.max(0.0, nllDrop).toStringAsFixed(2)})',
            ));
          } else if (spec.hit.editDistance <= 1) {
            scored.add((
              sourceSpan: spec.sourceSpan,
              hit: spec.hit,
              score: -spec.hit.editDistance.toDouble(),
              tag: 'lexicon_fuzzy_ed${spec.hit.editDistance}',
            ));
          }
        }
        scored.sort((a, b) => b.score.compareTo(a.score));
        final topScored = scored.take(3).toList();
        if (topScored.isNotEmpty) {
          final fuzzTerms = topScored.map((e) => e.hit.term).toSet();
          final fuzzTrMap = await _lookupTermsCached(fuzzTerms);
          for (final item in topScored) {
            final en = (fuzzTrMap[item.hit.term]?.nameEn ?? '').trim();
            suggestions.add(FuzzySuggestion(
              sourceSpan: item.sourceSpan,
              suggestedTerm: item.hit.term,
              suggestedEnglish: en.isNotEmpty ? en : 'Await for translation',
              matchType: item.tag,
            ));
          }
        }
      }
    }

    String status;
    String fallbackEn;
    if (hasExactEn && !hasExactAwait && !hasUnmatched) {
      status = 'exact_db_english';
      fallbackEn = compEnParts.join(' / ');
    } else if (hasExactAwait && !hasExactEn && !hasUnmatched) {
      status = 'await_for_translation';
      fallbackEn = 'Await for translation';
    } else if (hasExactEn || hasExactAwait) {
      status = 'partial_segment_english';
      fallbackEn = compEnParts.join(' · ');
    } else if (hasUnmatched &&
        suggestions.isNotEmpty &&
        suggestions.first.suggestedEnglish != 'Await for translation') {
      status = 'fuzzy_suggestion_english';
      fallbackEn =
          '≈ ${suggestions.first.suggestedEnglish} (${suggestions.first.suggestedTerm})';
    } else if (hasUnmatched) {
      status = 'no_lexicon_match';
      fallbackEn = 'No lexicon match';
    } else if (hasProtected) {
      status = 'numeric_or_symbol_only';
      fallbackEn = compEnParts.join(' ');
    } else {
      status = 'no_lexicon_match';
      fallbackEn = 'No lexicon match';
    }

    final reviewedEn = phrasePlan?.phraseEn;
    return CropTranslation(
      primaryEnglish: (reviewedEn != null && reviewedEn.isNotEmpty) ? reviewedEn : fallbackEn,
      reviewedWholePhraseEn: reviewedEn,
      translationStatus: status,
      components: components,
      suggestions: suggestions,
    );
  }
}
