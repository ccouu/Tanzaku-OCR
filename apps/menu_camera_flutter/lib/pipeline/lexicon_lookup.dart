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
import 'price_split_postprocess.dart';
import 'canonical_ctc_decoder.dart';

const Set<String> kParticleChars = {'で', 'の', 'を', 'に', 'と', 'は', 'が', 'も', 'や', '・', '、'};
final RegExp _protectedPriceRe = RegExp(
  // 1. Weekday lists (e.g. 土・日・祝, 月〜金)
  r'(?:[月火水木金土日祝](?:[・、,\/〜~～\-][月火水木金土日祝])+)'
  // 2. Time ranges / clock times (e.g. 13:00, 17:00〜22:00, 18時30分, 十八時)
  r'|(?:(?<!\d)\d{1,2}:\d{2}(?:\s*[〜~～\-]\s*\d{1,2}:\d{2})?(?!\d))'
  r'|(?:[一二三四五六七八九十〇零]+時(?:[一二三四五六七八九十〇零]+分|半)?)'
  r'|(?:(?<!\d)\d{1,2}時(?:\d{1,2}分|半)?(?:\s*[〜~～\-]\s*\d{1,2}時(?:\d{1,2}分|半)?)?(?!\d))'
  // 3. Month/date ranges (e.g. 五月〜九月, 10月, 3/15)
  r'|(?:[一二三四五六七八九十]+月(?:\s*[〜~～\-]\s*[一二三四五六七八九十]+月)?)'
  r'|(?:(?<!\d)\d{1,2}月(?:\d{1,2}日)?(?:\s*[〜~～\-]\s*\d{1,2}月(?:\d{1,2}日)?)?(?!\d))'
  // 4. Arabic prices, deltas, per-person, and range counters (e.g. ¥1,280, 1000円/人, 100円増し, 4〜6才, 3粒, 180ml)
  r'|(?:[¥￥+＋\-]?(?<!\d)\d+(?:,\d{3})*(?:\.\d+)?(?:\s*[〜~～\-]\s*\d+(?:,\d{3})*(?:\.\d+)?)?(?:円(?:\s*[/／]\s*[人名杯本個])?(?:増し|引き|割引)?|税込|税抜|%|％|g|kg|ml|mL|L|cc|cm|個|本|枚|切|切れ|粒|貫|尾|杯|合|合瓶|名様?|人前|人|才|歳|分|時間|日間|年間))'
  // 5. Kanji prices & year counters (e.g. 税込三五二〇, 五八〇, 百円, 百年)
  r'|(?:(?:税込|税抜)?[一二三四五六七八九十百千万〇零]{2,}(?:円|年)?)'
  // 6. Plain prices / numbers
  r'|(?:[¥￥]?(?<!\d)\d+(?:,\d{3})*(?:\.\d+)?(?:円|税込|税抜)?)',
);
final RegExp _symbolOnlyRe = RegExp(
  r'^[\s0-9.,¥￥円()（）\[\]［］【】「」『』〔〕《》〈〉{}｛｝/\-~〜～・、。&＆+%％!！?？:：★☆◎○●◇◆※]+$',
);

const Set<String> _kOpenBrackets = {
  '(', '（', '[', '［', '【', '「', '『', '〔', '《', '〈', '{', '｛',
};
const Set<String> _kCloseBrackets = {
  ')', '）', ']', '］', '】', '」', '』', '〕', '》', '〉', '}', '｝',
};

class TranslationRecord {
  const TranslationRecord({
    required this.canonicalJp,
    required this.nameEn,
    this.readingHiragana = '',
    this.dbId,
    this.description = '',
    this.semanticRole = '',
    this.isProperNoun = false,
    this.isExactDish = false,
    this.isNotableSpecialty = false,
    this.region = '',
    this.season = '',
    this.ingredientCues = const [],
  });

  final String canonicalJp;
  final String nameEn;
  final String readingHiragana;
  final int? dbId;
  final String description;
  final String semanticRole;
  final bool isProperNoun;
  final bool isExactDish;
  final bool isNotableSpecialty;
  final String region;
  final String season;
  final List<String> ingredientCues;
}

class AmbiguousSenseRule {
  const AmbiguousSenseRule({
    required this.whenKeywords,
    required this.whenCategories,
    required this.en,
  });

  final List<String> whenKeywords;
  final List<String> whenCategories;
  final String en;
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

/// Optional v6 multi-language & Sakenowa capability for ReadOnlyTranslationStore.
abstract class ReadOnlyTranslationStoreV6 implements ReadOnlyTranslationStore {
  Future<Map<String, TranslationRecord>> lookupTermsV6(
    Set<String> terms, {
    required String lang,
  });
  Future<Map<String, SakeCardInfo>> lookupSakeBrands(
    Set<String> names, {
    required String lang,
  });
  Future<Map<String, FishCardInfo>> lookupFishProfiles(Set<String> names) =>
      Future<Map<String, FishCardInfo>>.value(const {});
  Future<Map<String, List<AmbiguousSenseRule>>> loadAmbiguousSenses();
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

  /// Wildcard trie search where `?` or `？` matches any single Unicode code point.
  /// Used by the interactive Character Mask / Fix tray.
  List<String> wildcardMatch(String pattern, {int maxResults = 16}) {
    final cps = pattern.trim().runes.toList(growable: false);
    if (cps.isEmpty) return const [];
    final results = <String>[];
    const qAscii = 0x3F; // '?'
    const qFull = 0xFF1F; // '？'

    void dfs(_TrieNode node, int idx) {
      if (results.length >= maxResults) return;
      if (idx == cps.length) {
        if (node.terminalTerm != null) {
          results.add(node.terminalTerm!);
        }
        return;
      }
      final cp = cps[idx];
      if (cp == qAscii || cp == qFull) {
        for (final child in node.children.values) {
          dfs(child, idx + 1);
          if (results.length >= maxResults) return;
        }
      } else {
        final nxt = node.children[cp];
        if (nxt != null) {
          dfs(nxt, idx + 1);
        }
      }
    }

    dfs(_root, 0);
    return results;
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
      final outI = nbIds[t];
      final outV = nbVals[t];
      if (row is SparseLogpFrame) {
        pBlk[t] = row.blankLogp;
        final n = math.min(kFetch, row.topIds.length);
        for (var i = 0; i < n; i++) {
          outI[i] = row.topIds[i];
          outV[i] = row.topVals[i];
        }
        nbCounts[t] = n;
        continue;
      }
      pBlk[t] = row[0];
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
  final Map<String, Map<String, TranslationRecord?>> _termCacheByLang =
      <String, Map<String, TranslationRecord?>>{};
  final Map<String, Map<String, SakeCardInfo?>> _sakeCacheByLang =
      <String, Map<String, SakeCardInfo?>>{};
  final Map<String, FishCardInfo?> _fishCache = <String, FishCardInfo?>{};
  Map<String, List<AmbiguousSenseRule>>? _ambiguousSenses;
  static const int _kMaxTermCache = 10000;

  Map<String, TranslationRecord?> _cacheFor(String lang) =>
      _termCacheByLang.putIfAbsent(lang, () => <String, TranslationRecord?>{});

  Map<String, SakeCardInfo?> _sakeCacheFor(String lang) =>
      _sakeCacheByLang.putIfAbsent(lang, () => <String, SakeCardInfo?>{});

  Future<Map<String, List<AmbiguousSenseRule>>> _getAmbiguousSenses() async {
    if (_ambiguousSenses != null) return _ambiguousSenses!;
    if (store is ReadOnlyTranslationStoreV6) {
      _ambiguousSenses =
          await (store as ReadOnlyTranslationStoreV6).loadAmbiguousSenses();
    } else {
      _ambiguousSenses = const {};
    }
    return _ambiguousSenses!;
  }

  /// Pre-fetch SQLite translations for all exact terms on a page in a single bridge call.
  Future<void> prefetchPageTerms(
    Iterable<String> decodedLines, {
    String targetLanguage = 'en',
  }) async {
    final cache = _cacheFor(targetLanguage);
    final missing = <String>{};
    for (final line in decodedLines) {
      if (line.trim().isEmpty) continue;
      for (final seg in segment(line)) {
        if (seg.kind == 'exact' && !cache.containsKey(seg.text)) {
          missing.add(seg.text);
        }
      }
    }
    if (missing.isEmpty) return;
    if (cache.length + missing.length > _kMaxTermCache) {
      cache.clear();
    }
    final fetched = store is ReadOnlyTranslationStoreV6
        ? await (store as ReadOnlyTranslationStoreV6)
            .lookupTermsV6(missing, lang: targetLanguage)
        : await store.lookupTerms(missing);
    for (final t in missing) {
      cache[t] = fetched[t];
    }
  }

  Future<Map<String, TranslationRecord>> _lookupTermsCached(
    Set<String> terms, {
    String targetLanguage = 'en',
  }) async {
    if (terms.isEmpty) return const {};
    final cache = _cacheFor(targetLanguage);
    final missing = <String>{};
    for (final t in terms) {
      if (!cache.containsKey(t)) missing.add(t);
    }
    if (missing.isNotEmpty) {
      if (cache.length + missing.length > _kMaxTermCache) {
        cache.clear();
      }
      final fetched = store is ReadOnlyTranslationStoreV6
          ? await (store as ReadOnlyTranslationStoreV6)
              .lookupTermsV6(missing, lang: targetLanguage)
          : await store.lookupTerms(missing);
      for (final t in missing) {
        cache[t] = fetched[t];
      }
    }
    final out = <String, TranslationRecord>{};
    for (final t in terms) {
      final hit = cache[t];
      if (hit != null) out[t] = hit;
    }
    return out;
  }

  Future<SakeCardInfo?> _lookupSakeCard(
    Set<String> candidateNames, {
    required String targetLanguage,
  }) async {
    if (candidateNames.isEmpty || store is! ReadOnlyTranslationStoreV6) {
      return null;
    }
    final cache = _sakeCacheFor(targetLanguage);
    final missing = <String>{};
    for (final name in candidateNames) {
      if (!cache.containsKey(name)) missing.add(name);
    }
    if (missing.isNotEmpty) {
      if (cache.length + missing.length > 2000) cache.clear();
      final fetched = await (store as ReadOnlyTranslationStoreV6)
          .lookupSakeBrands(missing, lang: targetLanguage);
      for (final name in missing) {
        cache[name] = fetched[name];
      }
    }
    for (final name in candidateNames) {
      final card = cache[name];
      if (card != null) return card;
    }
    return null;
  }

  Future<FishCardInfo?> _lookupFishCard(Set<String> candidateNames) async {
    if (candidateNames.isEmpty || store is! ReadOnlyTranslationStoreV6) {
      return null;
    }
    final missing = <String>{};
    for (final name in candidateNames) {
      if (!_fishCache.containsKey(name)) missing.add(name);
    }
    if (missing.isNotEmpty) {
      final fetched = await (store as ReadOnlyTranslationStoreV6)
          .lookupFishProfiles(missing);
      for (final name in missing) {
        _fishCache[name] = fetched[name];
      }
    }
    for (final name in candidateNames) {
      final hit = _fishCache[name];
      if (hit != null) return hit;
    }
    return null;
  }

  /// Common kanji+kana menu spelling variants that otherwise split into wrong sub-terms.
  static const Map<String, String> _kSpellingAliases = {
    '蟹カマ': 'カニカマ',
    '蟹かま': 'カニカマ',
  };

  /// Strip spurious OCR whitespace between Japanese/CJK/kana characters (caused by dynamic
  /// menu kerning) while preserving spaces between two ASCII alphanumerics (e.g. `500 600`, `Hi Ball`),
  /// and normalize known kanji+kana compound spelling variants.
  static String stripMenuSpaces(String input) {
    var trimmed = input.trim();
    if (trimmed.isEmpty) return trimmed;
    for (final e in _kSpellingAliases.entries) {
      if (trimmed.contains(e.key)) {
        trimmed = trimmed.replaceAll(e.key, e.value);
      }
    }
    final cps = trimmed.runes.toList();
    final out = <int>[];
    bool isAsciiAlnum(int cp) =>
        (cp >= 0x30 && cp <= 0x39) ||
        (cp >= 0x41 && cp <= 0x5A) ||
        (cp >= 0x61 && cp <= 0x7A);
    bool isSpace(int cp) =>
        cp == 0x20 || cp == 0x3000 || cp == 0x09 || cp == 0x0A || cp == 0x0D || cp == 0x00A0;

    var i = 0;
    while (i < cps.length) {
      if (isSpace(cps[i])) {
        var j = i + 1;
        while (j < cps.length && isSpace(cps[j])) {
          j++;
        }
        if (out.isNotEmpty && j < cps.length && isAsciiAlnum(out.last) && isAsciiAlnum(cps[j])) {
          out.add(0x20);
        }
        i = j;
      } else {
        out.add(cps[i]);
        i++;
      }
    }
    return String.fromCharCodes(out);
  }

  /// Segment `decodedOcr` using bounded DP prioritizing longest exact lexicon matches,
  /// protected price/number spans, and particles between exact terms (preserving compounds).
  List<LexiconSegment> segment(String decodedOcr) {
    final cleaned = stripMenuSpaces(decodedOcr);
    final cps = cleaned.runes.toList();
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
    for (final m in _protectedPriceRe.allMatches(cleaned)) {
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

  static const Map<String, int> _kKanjiDigit = {
    '〇': 0, '零': 0, '一': 1, '二': 2, '三': 3, '四': 4,
    '五': 5, '六': 6, '七': 7, '八': 8, '九': 9,
  };

  static const Map<String, Map<String, String>> _kWeekdayLoc = {
    '月': {'en': 'Mon', 'zh-Hans': '周一', 'zh-Hant': '週一', 'ko': '월', 'de': 'Mo'},
    '火': {'en': 'Tue', 'zh-Hans': '周二', 'zh-Hant': '週二', 'ko': '화', 'de': 'Di'},
    '水': {'en': 'Wed', 'zh-Hans': '周三', 'zh-Hant': '週三', 'ko': '수', 'de': 'Mi'},
    '木': {'en': 'Thu', 'zh-Hans': '周四', 'zh-Hant': '週四', 'ko': '목', 'de': 'Do'},
    '金': {'en': 'Fri', 'zh-Hans': '周五', 'zh-Hant': '週五', 'ko': '금', 'de': 'Fr'},
    '土': {'en': 'Sat', 'zh-Hans': '周六', 'zh-Hant': '週六', 'ko': '토', 'de': 'Sa'},
    '日': {'en': 'Sun', 'zh-Hans': '周日', 'zh-Hant': '週日', 'ko': '일', 'de': 'So'},
    '祝': {'en': 'Holidays', 'zh-Hans': '节假日', 'zh-Hant': '國定假日', 'ko': '공휴일', 'de': 'Feiertage'},
  };

  static const List<String> _kMonthsEn = [
    '', 'Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
    'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec',
  ];
  static const List<String> _kMonthsDe = [
    '', 'Jan', 'Feb', 'Mär', 'Apr', 'Mai', 'Jun',
    'Jul', 'Aug', 'Sep', 'Okt', 'Nov', 'Dez',
  ];

  static const Map<String, Map<String, String>> _kSenseLoc = {
    'Round Cut': {
      'en': 'Round Cut', 'zh-Hans': '牛腿肉', 'zh-Hant': '牛腿肉', 'ko': '우둔살', 'de': 'Rinderkeule',
    },
    'Thigh': {
      'en': 'Thigh', 'zh-Hans': '鸡腿肉', 'zh-Hant': '雞腿肉', 'ko': '닭다리살', 'de': 'Hähnchenschenkel',
    },
    'Leg Cut': {
      'en': 'Leg Cut', 'zh-Hans': '猪腿肉', 'zh-Hant': '豬腿肉', 'ko': '돼지 뒷다리살', 'de': 'Schweinekeule',
    },
    'Thigh / Round Cut': {
      'en': 'Thigh / Round Cut', 'zh-Hans': '腿肉', 'zh-Hant': '腿肉', 'ko': '다리살', 'de': 'Keule / Schenkel',
    },
    'Peach': {
      'en': 'Peach', 'zh-Hans': '桃子', 'zh-Hant': '水蜜桃', 'ko': '복숭아', 'de': 'Pfirsich',
    },
    'Belly Cut': {
      'en': 'Belly Cut', 'zh-Hans': '五花肉', 'zh-Hant': '五花肉', 'ko': '삼겹살/갈비살', 'de': 'Bauchfleisch',
    },
    'Rose': {
      'en': 'Rose', 'zh-Hans': '玫瑰', 'zh-Hant': '玫瑰', 'ko': '장미', 'de': 'Rose',
    },
    'Draft': {
      'en': 'Draft', 'zh-Hans': '生啤', 'zh-Hant': '生啤', 'ko': '생맥주', 'de': 'Vom Fass',
    },
    'Unpasteurized': {
      'en': 'Unpasteurized', 'zh-Hans': '生酒', 'zh-Hant': '生酒', 'ko': '나마자케(생주)', 'de': 'Unpasteurisiert',
    },
    'Fresh / Raw': {
      'en': 'Fresh / Raw', 'zh-Hans': '生鲜', 'zh-Hant': '生鮮', 'ko': '신선/생', 'de': 'Frisch / Roh',
    },
    'Deep-fried (Karaage)': {
      'en': 'Deep-fried (Karaage)', 'zh-Hans': '唐扬炸', 'zh-Hant': '唐揚炸', 'ko': '가라아게(튀김)', 'de': 'Frittiert (Karaage)',
    },
  };

  static int? _parseKanjiNumber(String s) {
    if (s.isEmpty) return null;
    // Positional digit form (e.g. 五八〇 -> 580, 三五二〇 -> 3520)
    var allPositional = true;
    for (final r in s.runes) {
      if (!_kKanjiDigit.containsKey(String.fromCharCode(r))) {
        allPositional = false;
        break;
      }
    }
    if (allPositional) {
      var val = 0;
      for (final r in s.runes) {
        val = val * 10 + _kKanjiDigit[String.fromCharCode(r)]!;
      }
      return val;
    }
    // Place-value form (e.g. 十八 -> 18, 百 -> 100, 三千五百 -> 3500)
    var total = 0;
    var cur = 0;
    for (final r in s.runes) {
      final ch = String.fromCharCode(r);
      if (_kKanjiDigit.containsKey(ch)) {
        cur = _kKanjiDigit[ch]!;
      } else if (ch == '十') {
        total += (cur == 0 ? 1 : cur) * 10;
        cur = 0;
      } else if (ch == '百') {
        total += (cur == 0 ? 1 : cur) * 100;
        cur = 0;
      } else if (ch == '千') {
        total += (cur == 0 ? 1 : cur) * 1000;
        cur = 0;
      } else if (ch == '万') {
        total = (total + (cur == 0 ? 1 : cur)) * 10000;
        cur = 0;
      } else {
        return null;
      }
    }
    return total + cur;
  }

  static String _formatProtectedSpan(String raw, String lang) {
    final s = raw.trim();
    if (s.isEmpty) return s;

    // 1. Weekday list: 土・日・祝 / 月〜金
    final wkListRe = RegExp(r'^([月火水木金土日祝])((?:[・、,\/〜~～\-][月火水木金土日祝])+)$');
    if (wkListRe.hasMatch(s)) {
      final buf = StringBuffer();
      for (final r in s.runes) {
        final ch = String.fromCharCode(r);
        if (_kWeekdayLoc.containsKey(ch)) {
          buf.write(_kWeekdayLoc[ch]![lang] ?? _kWeekdayLoc[ch]!['en']!);
        } else if (ch == '〜' || ch == '~' || ch == '～' || ch == '-') {
          buf.write('–');
        } else {
          buf.write('/');
        }
      }
      return buf.toString();
    }

    // 2. Kanji month range: 五月〜九月
    final kMonthRange = RegExp(r'^([一二三四五六七八九十]+)月(?:\s*[〜~～\-]\s*([一二三四五六七八九十]+)月)?$').firstMatch(s);
    if (kMonthRange != null) {
      final m1 = _parseKanjiNumber(kMonthRange.group(1)!);
      final m2 = kMonthRange.group(2) != null ? _parseKanjiNumber(kMonthRange.group(2)!) : null;
      if (m1 != null && m1 >= 1 && m1 <= 12) {
        String fmtM(int m) {
          if (lang == 'en') return _kMonthsEn[m];
          if (lang == 'de') return _kMonthsDe[m];
          if (lang == 'ko') return '$m월';
          return '$m月';
        }
        return m2 != null && m2 >= 1 && m2 <= 12
            ? '${fmtM(m1)}–${fmtM(m2)}'
            : fmtM(m1);
      }
    }

    // 3. Kanji clock time: 十八時, 十八時半
    final kTime = RegExp(r'^([一二三四五六七八九十〇零]+)時(?:([一二三四五六七八九十〇零]+)分|(半))?$').firstMatch(s);
    if (kTime != null) {
      final h = _parseKanjiNumber(kTime.group(1)!);
      if (h != null && h >= 0 && h <= 29) {
        final min = kTime.group(3) != null
            ? 30
            : (kTime.group(2) != null ? (_parseKanjiNumber(kTime.group(2)!) ?? 0) : 0);
        return '${h.toString().padLeft(2, '0')}:${min.toString().padLeft(2, '0')}';
      }
    }

    // 4. Kanji price / year: 税込三五二〇, 五八〇, 百円, 百年
    final kPrice = RegExp(r'^(税込|税抜)?([一二三四五六七八九十百千万〇零]{2,})(円|年)?$').firstMatch(s);
    if (kPrice != null) {
      final prefix = kPrice.group(1) ?? '';
      final numVal = _parseKanjiNumber(kPrice.group(2)!);
      final suffix = kPrice.group(3) ?? '';
      if (numVal != null) {
        if (suffix == '年') {
          if (lang == 'en') return '$numVal Years';
          if (lang == 'de') return '$numVal Jahre';
          if (lang == 'ko') return '$numVal년';
          return '$numVal年';
        }
        final taxNote = prefix == '税込'
            ? (lang == 'en' ? ' (tax incl.)' : lang == 'de' ? ' (inkl. MwSt.)' : lang == 'ko' ? ' (세금 포함)' : lang == 'zh-Hant' ? '（含稅）' : '（含税）')
            : prefix == '税抜'
                ? (lang == 'en' ? ' (tax excl.)' : lang == 'de' ? ' (zzgl. MwSt.)' : lang == 'ko' ? ' (세금 별도)' : lang == 'zh-Hant' ? '（未稅）' : '（不含税）')
                : '';
        return '¥$numVal$taxNote';
      }
    }

    // 5. Arabic per-person / price delta: 1000円/人, 100円増し
    final perPerson = RegExp(r'^([¥￥]?\d+(?:,\d{3})*)円\s*[/／]\s*[人名]$').firstMatch(s);
    if (perPerson != null) {
      final amt = perPerson.group(1)!.replaceAll('￥', '¥');
      final p = amt.startsWith('¥') ? amt : '¥$amt';
      final unit = lang == 'en'
          ? '/person'
          : lang == 'de'
              ? '/Person'
              : lang == 'ko'
                  ? '/인'
                  : '/人';
      return '$p$unit';
    }
    final priceDelta = RegExp(r'^[+＋]?(\d+(?:,\d{3})*)円(増し|引き|割引)$').firstMatch(s);
    if (priceDelta != null) {
      final amt = priceDelta.group(1)!;
      final dir = priceDelta.group(2)!;
      final sign = dir == '増し' ? '+' : '-';
      return '$sign¥$amt';
    }

    return s;
  }

  static String? _resolveAmbiguousSense({
    required String term,
    required String fullLine,
    required String targetLanguage,
    required String? sectionCategory,
    required Map<String, List<AmbiguousSenseRule>> rulesMap,
  }) {
    final rules = rulesMap[term];
    if (rules == null || rules.isEmpty) return null;
    for (final rule in rules) {
      for (final kw in rule.whenKeywords) {
        if (kw.isNotEmpty && fullLine.contains(kw)) {
          return _kSenseLoc[rule.en]?[targetLanguage] ?? rule.en;
        }
      }
    }
    if (sectionCategory != null && sectionCategory.isNotEmpty) {
      for (final rule in rules) {
        if (rule.whenCategories.contains(sectionCategory)) {
          return _kSenseLoc[rule.en]?[targetLanguage] ?? rule.en;
        }
      }
    }
    return null;
  }

  Future<CropTranslation> lookupAndFormat(
    String decodedOcr, {
    List<List<double>>? logpTC,
    Map<String, int>? charToId,
    Map<int, String>? idToChar,
    double? minProb,
    double? minMargin,
    String targetLanguage = 'en',
    String? sectionCategory,
  }) async {
    if (decodedOcr.trim().isEmpty) {
      return CropTranslation(
        primaryEnglish: 'No readable text',
        reviewedWholePhraseEn: null,
        translationStatus: 'no_readable_text',
        components: const [],
        suggestions: const [],
        targetLanguage: targetLanguage,
      );
    }

    final lookupText = closeUnmatchedBrackets(stripMenuSpaces(decodedOcr));
    final segs = segment(lookupText);
    final exactTerms = {
      for (final s in segs)
        if (s.kind == 'exact') s.text,
    };
    final trMap = await _lookupTermsCached(
      exactTerms,
      targetLanguage: targetLanguage,
    );
    final phrasePlan = targetLanguage == 'en'
        ? await store.lookupPhrasePlan(lookupText)
        : null;
    final ambigRules = await _getAmbiguousSenses();

    final components = <TranslationComponent>[];
    final compDisplayParts = <String>[];
    var hasExactEn = false;
    var hasExactAwait = false;
    var hasUnmatched = false;
    var hasProtected = false;
    final unmatchedSpans = <String>[];
    final sakeCandidates = <String>{};
    final badges = <String>{};
    final ingredientCues = <String>{};
    String? firstDescription;

    for (final seg in segs) {
      if (seg.kind == 'whitespace') continue;
      if (seg.kind == 'protected') {
        hasProtected = true;
        final fmt = _formatProtectedSpan(seg.text, targetLanguage);
        components.add(TranslationComponent(
            text: seg.text, kind: 'number_or_price', english: fmt));
        compDisplayParts.add(fmt);
        continue;
      }
      if (seg.kind == 'exact') {
        final tr = trMap[seg.text];
        var translated = (tr?.nameEn ?? '').trim();
        final disambig = _resolveAmbiguousSense(
          term: seg.text,
          fullLine: lookupText,
          targetLanguage: targetLanguage,
          sectionCategory: sectionCategory,
          rulesMap: ambigRules,
        );
        if (disambig != null && disambig.isNotEmpty) {
          translated = disambig;
        }
        if (tr != null) {
          if (tr.semanticRole == 'proper_brand') {
            sakeCandidates.add(tr.canonicalJp);
            sakeCandidates.add(seg.text);
          }
          if (tr.isProperNoun) badges.add('Proper Noun');
          if (tr.isNotableSpecialty) {
            if (tr.region.isNotEmpty) {
              badges.add('${tr.region} Specialty');
            } else if (tr.season.isNotEmpty) {
              badges.add('${tr.season} Specialty');
            } else {
              badges.add('Specialty');
            }
          } else {
            if (tr.region.isNotEmpty) badges.add(tr.region);
            if (tr.season.isNotEmpty) badges.add(tr.season);
          }
          final suppressSeafoodRaw = isNonSeafoodToroContext(
            term: seg.text,
            fullLine: lookupText,
            sectionCategory: sectionCategory,
          );
          for (final cue in tr.ingredientCues) {
            if (cue.isEmpty) continue;
            if (suppressSeafoodRaw && (cue == 'seafood' || cue == 'raw')) {
              continue;
            }
            ingredientCues.add(cue);
          }
          if (firstDescription == null && tr.description.isNotEmpty) {
            firstDescription = tr.description;
          }
        }

        if (translated.isNotEmpty) {
          hasExactEn = true;
          components.add(TranslationComponent(
            text: seg.text,
            kind: 'exact',
            english: translated,
            reading: tr?.readingHiragana ?? '',
            semanticRole: tr?.semanticRole ?? '',
            isProperNoun: tr?.isProperNoun ?? false,
            isNotableSpecialty: tr?.isNotableSpecialty ?? false,
            region: tr?.region ?? '',
            season: tr?.season ?? '',
            description: tr?.description ?? '',
            ingredientCues: tr == null
                ? const []
                : (isNonSeafoodToroContext(
                    term: seg.text,
                    fullLine: lookupText,
                    sectionCategory: sectionCategory,
                  )
                    ? tr.ingredientCues
                        .where((c) => c != 'seafood' && c != 'raw')
                        .toList()
                    : tr.ingredientCues),
          ));
          compDisplayParts.add(translated);
        } else {
          hasExactAwait = true;
          components.add(TranslationComponent(
            text: seg.text,
            kind: 'await_for_translation',
            english: 'Await for translation',
            reading: tr?.readingHiragana ?? '',
          ));
          compDisplayParts.add('Await for translation');
        }
        continue;
      }
      if (seg.kind == 'particle') {
        components.add(TranslationComponent(text: seg.text, kind: 'particle', english: ''));
        if (seg.text == '・' || seg.text == '、') {
          if (compDisplayParts.isNotEmpty && compDisplayParts.last != '·') {
            compDisplayParts.add('·');
          }
        }
        continue;
      }
      if (seg.kind == 'symbol') {
        components.add(TranslationComponent(text: seg.text, kind: 'symbol', english: seg.text));
        if (_kOpenBrackets.contains(seg.text) || _kCloseBrackets.contains(seg.text)) {
          compDisplayParts.add(seg.text);
        } else if (seg.text == '/' || seg.text == '／') {
          compDisplayParts.add('/');
        } else if (seg.text == '〜' || seg.text == '~' || seg.text == '～') {
          compDisplayParts.add('–');
        }
        continue;
      }
      hasUnmatched = true;
      unmatchedSpans.add(seg.text);
      components.add(TranslationComponent(
          text: seg.text, kind: 'unmatched', english: 'No lexicon match'));
    }

    // Attach Sakenowa sake tasting card if any proper brand matched
    final sakeCard = await _lookupSakeCard(
      sakeCandidates,
      targetLanguage: targetLanguage,
    );
    final fishCandidates = <String>{
      for (final c in components)
        if (c.kind == 'exact' &&
            (c.semanticRole == 'ingredient' || c.semanticRole == 'dish'))
          c.text,
    };
    final fishCard = await _lookupFishCard(fishCandidates);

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
          final fuzzTrMap = await _lookupTermsCached(
            fuzzTerms,
            targetLanguage: targetLanguage,
          );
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

    // Semantic-role English phrase assembly (head-final JP -> natural EN dish order)
    final isCjkCompact = targetLanguage == 'zh-Hans' || targetLanguage == 'zh-Hant';
    String assembleClean(List<String> parts) {
      final cleaned = <String>[];
      for (final p in parts) {
        if (p.isEmpty) continue;
        if (p == '·' &&
            (cleaned.isEmpty ||
                cleaned.last == '·' ||
                _kOpenBrackets.contains(cleaned.last))) {
          continue;
        }
        cleaned.add(p);
      }
      while (cleaned.isNotEmpty && cleaned.last == '·') {
        cleaned.removeLast();
      }
      if (cleaned.isEmpty) return '';
      final buf = StringBuffer();
      for (var i = 0; i < cleaned.length; i++) {
        final cur = cleaned[i];
        final prev = i > 0 ? cleaned[i - 1] : '';
        if (i == 0) {
          buf.write(cur);
          continue;
        }
        if (_kCloseBrackets.contains(cur) || _kOpenBrackets.contains(prev)) {
          buf.write(cur);
        } else if (cur == '·' || cur == '/' || cur == '–') {
          buf.write(' $cur ');
        } else if (prev == '·' || prev == '/' || prev == '–') {
          buf.write(cur);
        } else if (isCjkCompact) {
          buf.write(cur);
        } else {
          buf.write(' $cur');
        }
      }
      return buf.toString().replaceAll(RegExp(r'\s{2,}'), ' ').trim();
    }

    String assembleDisplay() {
      if (targetLanguage == 'en' && !hasExactAwait) {
        final semParts = _reorderEnglishBySemanticRoles(components);
        if (semParts.isNotEmpty) {
          return assembleClean(semParts);
        }
      }
      return assembleClean(compDisplayParts);
    }

    String status;
    String fallbackEn;
    if (hasExactEn && !hasExactAwait && !hasUnmatched) {
      status = 'exact_db_english';
      fallbackEn = assembleDisplay();
    } else if (hasExactAwait && !hasExactEn && !hasUnmatched) {
      status = 'await_for_translation';
      fallbackEn = 'Await for translation';
    } else if (hasExactEn || hasExactAwait) {
      status = 'partial_segment_english';
      fallbackEn = assembleDisplay();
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
      fallbackEn = assembleClean(compDisplayParts);
    } else {
      status = 'no_lexicon_match';
      fallbackEn = 'No lexicon match';
    }

    final reviewedEn = phrasePlan?.phraseEn;
    final rawPrimary = (reviewedEn != null && reviewedEn.isNotEmpty) ? reviewedEn : fallbackEn;
    return CropTranslation(
      primaryEnglish: closeUnmatchedBrackets(rawPrimary),
      reviewedWholePhraseEn: reviewedEn,
      translationStatus: status,
      components: components,
      suggestions: suggestions,
      targetLanguage: targetLanguage,
      unknownJpSpans: unmatchedSpans,
      ingredientCues: ingredientCues.toList(growable: false),
      badges: badges.toList(growable: false),
      description: firstDescription,
      sakeCard: sakeCard,
      fishCard: fishCard,
    );
  }

  static final RegExp _kPostHeadPrepNounRe = RegExp(
    r'\b(sashimi|carpaccio|tartare|tempura|tataki|sushi|donburi|bowl|soup|hot\s*pot|salad|steak|stew|curry|noodles|ramen|udon|soba|rice|skewer|skewers|assortment|platter|set|combo|highball|soda|sour|cutlet|katsu|gratin|pasta|pizza|risotto|omelette|dumpling|gyoza|tempura)\b',
    caseSensitive: false,
  );
  static final RegExp _kCountSuffixRe = RegExp(
    r'^(?:\d+[種点品個本切貫]盛り?|[一二三四五六七八九十]+[種点品]盛り?|ハーフ|大盛り?|小盛り?|メガ)$',
  );
  static final RegExp _kCountOnlyRe = RegExp(
    r'^(?:\d+[種点品個本切貫]|[一二三四五六七八九十]+[種点品])$',
  );
  static const Set<String> _kAssortmentJp = {'盛り合せ', '盛り合わせ', '盛合', '盛り', '盛合せ', '盛合わせ'};
  static final RegExp _kLiquidPrepIngRe = RegExp(
    r'\b(wine|sake|broth|dashi|soup|oil|stock|shochu|beer|vinegar|milk|cream|tea|water)\b',
    caseSensitive: false,
  );
  static final RegExp _kAsciiWordRe = RegExp(r'^[A-Za-z]{2,}$');
  static const Set<String> _kWithSuffixJp = {'添え', '掛け', 'がけ', 'のせ', '載せ', 'かけ'};
  static const Set<String> _kContainingJp = {'入り', '入'};

  static bool _isHeadLikeRole(String role) =>
      role == 'dish' || role == 'ingredient' || role == 'proper_brand';

  static String _cleanGlossEn(String jp, String en) {
    final t = en.trim();
    if (jp == '冷製' && t.toLowerCase() == 'chilled preparation') {
      return 'Chilled';
    }
    return t;
  }

  static bool _isPreModPrep(String en) {
    final lower = en.trim().toLowerCase();
    if (lower.isEmpty) return false;
    if (lower.startsWith('with ') ||
        lower.startsWith('in ') ||
        lower.startsWith('served ') ||
        lower.startsWith('topped ')) {
      return false;
    }
    if (_kPostHeadPrepNounRe.hasMatch(lower)) return false;
    return true;
  }

  /// Semantic-role English phrase rewriter for Japanese head-final culinary phrases.
  /// Preserves prices, brackets, slashes, ASCII English words, and separators while reordering
  /// `[A] + の + [B] + [PREP]`, `[HEAD] + [PREP]`, `[TOPPING] + 入り + [HEAD]`,
  /// `[HEAD] + [TOPPING] + 添え/掛け`, `[HEAD] + [sauce_flavor]`, `[COUNT] + [ASSORTMENT]`,
  /// `〆 + ingredient`, `X + 風`, `A + と/× + B`, and trailing `[COUNT]`.
  static List<String> _reorderEnglishBySemanticRoles(
    List<TranslationComponent> components,
  ) {
    final out = <String>[];
    final clause = <TranslationComponent>[];

    void flushClause() {
      if (clause.isEmpty) return;
      out.addAll(_reorderEnglishClause(clause));
      clause.clear();
    }

    for (final c in components) {
      if (c.kind == 'exact') {
        if (c.english.isNotEmpty && c.english != 'Await for translation') {
          clause.add(c);
        }
      } else if (c.kind == 'particle') {
        if (c.text == '・' || c.text == '、') {
          flushClause();
          out.add('·');
        } else if (c.text == 'と' || c.text == 'の' || c.text == 'を') {
          clause.add(c);
        }
      } else if (c.kind == 'number_or_price') {
        flushClause();
        if (c.english.isNotEmpty) out.add(c.english);
      } else if (c.kind == 'symbol') {
        if (c.text == '×') {
          clause.add(const TranslationComponent(text: 'と', kind: 'particle', english: ''));
        } else {
          flushClause();
          if (_kOpenBrackets.contains(c.text) ||
              _kCloseBrackets.contains(c.text) ||
              c.text == '/' ||
              c.text == '／' ||
              c.text == '〜' ||
              c.text == '~' ||
              c.text == '～') {
            final sym = c.text == '／'
                ? '/'
                : (c.text == '〜' || c.text == '~' || c.text == '～' ? '–' : c.text);
            out.add(sym);
          }
        }
      } else {
        // unmatched: preserve `×` as conjunction and pass through pure ASCII words (e.g. RED, BBQ)
        if (c.text == '×') {
          clause.add(const TranslationComponent(text: 'と', kind: 'particle', english: ''));
        } else if (_kAsciiWordRe.hasMatch(c.text.trim())) {
          flushClause();
          out.add(c.text.trim());
        } else {
          flushClause();
        }
      }
    }
    flushClause();
    return out;
  }

  static List<String> _reorderEnglishClause(List<TranslationComponent> raw) {
    // Working list of (jp, en, role, isParticle)
    final toks = <({String jp, String en, String role, bool isPart})>[];
    for (var idx = 0; idx < raw.length; idx++) {
      final c = raw[idx];
      if (c.kind == 'particle') {
        toks.add((jp: c.text, en: '', role: 'particle', isPart: true));
      } else {
        var en = _cleanGlossEn(c.text, c.english);
        var role = c.semanticRole;
        // Context disambiguation for `〆`: before an ingredient -> `Cured`, standalone -> `Final Course (Shime)`
        if (c.text == '〆') {
          final hasNextHead = idx + 1 < raw.length &&
              raw[idx + 1].kind == 'exact' &&
              _isHeadLikeRole(raw[idx + 1].semanticRole);
          if (hasNextHead) {
            en = 'Cured';
            role = 'qualifier';
          } else if (raw.length == 1) {
            en = 'Final Course (Shime)';
          }
        }
        toks.add((jp: c.text, en: en, role: role, isPart: false));
      }
    }

    // Pass 1: Keep `の` (`isNo`) and `を` (`isWo`) as structural markers, collapse `X + 風`, `X + 添え/掛け`, `[TOPPING] + 入り`
    final items = <({String jp, String en, String role, bool isAmp, bool isNo, bool isWo})>[];
    final trailingWith = <String>[];
    var i = 0;
    while (i < toks.length) {
      final t = toks[i];
      if (t.isPart) {
        if (t.jp == 'と' && items.isNotEmpty && !items.last.isNo && !items.last.isWo && i + 1 < toks.length && !toks[i + 1].isPart) {
          items.add((jp: 'と', en: '&', role: 'conj', isAmp: true, isNo: false, isWo: false));
        } else if (t.jp == 'の' && items.isNotEmpty && !items.last.isNo && !items.last.isWo && i + 1 < toks.length && !toks[i + 1].isPart) {
          items.add((jp: 'の', en: '', role: 'no', isAmp: false, isNo: true, isWo: false));
        } else if (t.jp == 'を' && items.isNotEmpty && !items.last.isWo && i + 1 < toks.length && !toks[i + 1].isPart) {
          items.add((jp: 'を', en: '', role: 'wo', isAmp: false, isNo: false, isWo: true));
        }
        i++;
        continue;
      }
      if (t.jp == '風' && items.isNotEmpty && !items.last.isNo && !items.last.isWo && !items.last.isAmp) {
        final prev = items.removeLast();
        final base = prev.en.endsWith('-Style') || prev.en.toLowerCase().endsWith(' style')
            ? prev.en
            : '${prev.en}-Style';
        items.add((jp: '${prev.jp}風', en: base, role: 'qualifier', isAmp: false, isNo: false, isWo: false));
        i++;
        continue;
      }
      if (_kWithSuffixJp.contains(t.jp) && items.isNotEmpty && !items.last.isAmp && !items.last.isNo && !items.last.isWo) {
        final prev = items.removeLast();
        final cleaned = prev.en.toLowerCase().startsWith('with ') ? prev.en : 'with ${prev.en}';
        trailingWith.add(cleaned);
        i++;
        continue;
      }
      if (_kContainingJp.contains(t.jp) && items.isNotEmpty && !items.last.isAmp && !items.last.isNo && !items.last.isWo) {
        final prev = items.removeLast();
        final cleaned = prev.en.toLowerCase().startsWith('with ') ? prev.en : 'with ${prev.en}';
        trailingWith.add(cleaned);
        i++;
        continue;
      }
      items.add((jp: t.jp, en: t.en, role: t.role, isAmp: false, isNo: false, isWo: false));
      i++;
    }

    if (items.isEmpty) return trailingWith;

    // Pass 2: Pull trailing `[COUNT] + [ASSORTMENT]` (e.g. `2種` + `盛り合せ` -> `assorted platter (2 varieties)`)
    // or standalone trailing `[COUNT]` (`3点盛り`, `ハーフ`)
    final trailingCount = <String>[];
    if (items.length >= 3 &&
        _kAssortmentJp.contains(items.last.jp) &&
        _kCountOnlyRe.hasMatch(items[items.length - 2].jp)) {
      final assort = items.removeLast();
      final cnt = items.removeLast();
      trailingCount.add(assort.en);
      trailingCount.add('(${cnt.en})');
    } else {
      while (items.length >= 2 && _kCountSuffixRe.hasMatch(items.last.jp)) {
        trailingCount.insert(0, '(${items.removeLast().en})');
      }
    }

    // Pass 3: Convert trailing `[sauce_flavor]` after a dish/ingredient -> `with [sauce]`
    while (items.length >= 2 &&
        items.last.role == 'sauce_flavor' &&
        (_isHeadLikeRole(items[items.length - 2].role) ||
            (items.length >= 3 &&
                (items[items.length - 2].isNo || items[items.length - 2].isAmp) &&
                _isHeadLikeRole(items[items.length - 3].role)))) {
      final sauce = items.removeLast();
      if (items.isNotEmpty && (items.last.isNo || items.last.isAmp)) {
        items.removeLast();
      }
      final sEn = sauce.en.toLowerCase().startsWith('with ') ? sauce.en : 'with ${sauce.en}';
      trailingWith.insert(0, sEn);
    }

    // Pass 4a: `[LEFT_BEFORE_NO] + の + [RIGHT_ING] + [PREP]` -> `[PREP] [LEFT_BEFORE_NO] in/with [RIGHT_ING]`
    // (only when no `を` verb-clause marker is present)
    final hasWo = items.any((e) => e.isWo);
    final lastNoIdx = items.lastIndexWhere((e) => e.isNo);
    if (!hasWo &&
        lastNoIdx >= 1 &&
        items.length == lastNoIdx + 3 &&
        items.last.role == 'preparation' &&
        _isPreModPrep(items.last.en) &&
        (_isHeadLikeRole(items[lastNoIdx + 1].role) ||
            items[lastNoIdx + 1].role == 'sauce_flavor')) {
      final prep = items.removeLast();
      final rightIng = items.removeLast();
      items.removeAt(lastNoIdx); // remove `の`
      var insertAt = 0;
      while (insertAt < items.length &&
          (items[insertAt].role == 'qualifier' || items[insertAt].role == 'proper_origin')) {
        insertAt++;
      }
      items.insert(insertAt, prep);
      final prepWord = _kLiquidPrepIngRe.hasMatch(rightIng.en) ? 'in' : 'with';
      trailingWith.insert(0, '$prepWord ${rightIng.en}');
    } else {
      // Pass 4b: `[HEAD/INGREDIENT...] + (の) + [PREP]` -> `[PREP] [HEAD/INGREDIENT...]`
      // Never crosses `を` (`isWo`): `[OBJECTS] + を + [PREP]` stays `[OBJECTS], [PREP]`!
      for (var k = 1; k < items.length; k++) {
        final cur = items[k];
        if (cur.role != 'preparation' || !_isPreModPrep(cur.en)) continue;
        if (items[k - 1].isWo) continue;
        final prevIdx = items[k - 1].isNo ? k - 2 : k - 1;
        if (prevIdx < 0 || !_isHeadLikeRole(items[prevIdx].role)) continue;
        var insertAt = prevIdx;
        while (insertAt > 0) {
          if (items[insertAt - 1].isWo) break;
          if (items[insertAt - 1].isAmp && insertAt >= 2 && _isHeadLikeRole(items[insertAt - 2].role)) {
            insertAt -= 2;
          } else if (_isHeadLikeRole(items[insertAt - 1].role)) {
            insertAt -= 1;
          } else {
            break;
          }
        }
        final prep = items.removeAt(k);
        items.insert(insertAt, prep);
      }
    }

    final result = <String>[];
    for (var idx = 0; idx < items.length; idx++) {
      final it = items[idx];
      if (it.isNo) continue;
      if (it.isWo) {
        // Render `を` before a trailing preparation as `, ` (e.g. `..., foil-grilled`)
        if (result.isNotEmpty && idx + 1 < items.length && items[idx + 1].role == 'preparation') {
          result[result.length - 1] = '${result.last},';
        }
        continue;
      }
      result.add(it.en);
    }
    result.addAll(trailingWith);
    result.addAll(trailingCount);
    return result;
  }
}

/// Returns true when `とろ` / `トロ` appears in a texture/drink/fruit/cheese/egg
/// context (e.g. `濃いとろラフランス`, `とろとろ卵`, `とろけるチーズ`) rather than
/// fatty tuna (`大とろ`, `中とろ`, `ねぎとろ`), so `seafood`/`raw` cues are suppressed.
bool isNonSeafoodToroContext({
  required String term,
  required String fullLine,
  String? sectionCategory,
}) {
  if (term != 'とろ' && term != 'トロ') return false;
  // Explicitly preserve true tuna/seafood compounds
  const seafoodSignals = <String>[
    'まぐろ', 'マグロ', '鮪', '大とろ', '大トロ', '中とろ', '中トロ',
    'ねぎとろ', 'ネギトロ', 'ネギとろ', 'サーモン', 'さば', 'サバ', '鯖',
    'ぶり', 'ブリ', '鰤', '刺身', 'さしみ', '寿司', 'すし', '鮨', '海鮮', '丼',
  ];
  for (final sig in seafoodSignals) {
    if (fullLine.contains(sig)) return false;
  }
  final cat = (sectionCategory ?? '').toLowerCase();
  if (cat.contains('drink') ||
      cat.contains('alcohol') ||
      cat.contains('sake') ||
      cat.contains('dessert') ||
      cat.contains('sweet')) {
    return true;
  }
  const nonSeafoodSignals = <String>[
    '濃いとろ', 'とろとろ', 'トロトロ', 'とろり', 'トロリ', 'とろっ', 'とろみ', 'とろける',
    'ラフランス', 'いちご', 'イチゴ', '苺', 'もも', 'モモ', '桃', 'りんご', 'リンゴ',
    'ゆず', 'ユズ', '柚子', 'みかん', 'ミカン', 'ぶどう', 'ブドウ', 'マンゴー', 'キウイ',
    '梅酒', '果実酒', '果実', 'リキュール', 'サワー', 'チューハイ', 'ハイボール', 'ジュース',
    'チーズ', '卵', '玉子', 'たまご', 'プリン', 'あんかけ', 'スープ', 'カレー', 'ヨーグルト',
  ];
  for (final sig in nonSeafoodSignals) {
    if (fullLine.contains(sig)) return true;
  }
  return false;
}
