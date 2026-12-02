/// Shared Stage 4 Lexicon V3 Trie + Protected Spans + Particle Guard + Read-Only Translation Lookup.
///
/// Exact Dart port of the core segmentation & translation formatting semantics in
/// `src/recognition/lexicon_lookup/` and `src/stage4/desktop_backend.py`:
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
  List<LexiconFuzzyHit> fuzzyMatches(
    String query, {
    int maxEditDistance = 1,
    int maxCandidates = 15,
  }) {
    final q = query.runes.toList(growable: false);
    final m = q.length;
    if (m < 2 || maxEditDistance <= 0) return const [];
    final hits = <LexiconFuzzyHit>[];
    final initialRow = List<int>.generate(m + 1, (i) => i);
    var visitedNodes = 0;
    const maxNodeVisits = 6000;

    void dfs(_TrieNode node, int depth, List<int> prevRow) {
      if (visitedNodes >= maxNodeVisits || hits.length >= maxCandidates * 3) {
        return;
      }
      visitedNodes++;
      if (depth > m + maxEditDistance) return;

      for (final entry in node.children.entries) {
        final cp = entry.key;
        final child = entry.value;
        final curRow = List<int>.filled(m + 1, 0);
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
        if (rowMin <= maxEditDistance && depth < m + maxEditDistance) {
          dfs(child, depth + 1, curRow);
        }
      }
    }

    dfs(_root, 0, initialRow);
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
    final trMap = await store.lookupTerms(exactTerms);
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

    // CTC-rescored Fuzzy Dictionary Lookup (never overwrites decodedOcr; suggestion-only)
    final suggestions = <FuzzySuggestion>[];
    final trimmed = decodedOcr.trim();
    final needsFuzzy = hasUnmatched && !_symbolOnlyRe.hasMatch(trimmed);
    if (needsFuzzy) {
      final candidateSpecs = <({String sourceSpan, String fullLine, LexiconFuzzyHit hit})>[];
      final seenTerms = <String>{};

      // 1. Whole-line fuzzy lookup (best for 1-char OCR typo on a dish name)
      final wholeLen = trimmed.runes.length;
      if (wholeLen >= 3 && wholeLen <= 14 && !exactTerms.contains(trimmed)) {
        final maxEd = wholeLen >= 6 ? 2 : 1;
        for (final hit in index.fuzzyMatches(trimmed, maxEditDistance: maxEd, maxCandidates: 15)) {
          if (seenTerms.add(hit.term)) {
            candidateSpecs.add((sourceSpan: trimmed, fullLine: hit.term, hit: hit));
          }
        }
      }

      // 2. Unmatched span fuzzy lookup (if whole line didn't match)
      if (candidateSpecs.isEmpty) {
        for (final span in unmatchedSpans) {
          final sLen = span.runes.length;
          if (sLen < 2 || sLen > 12) continue;
          final maxEd = sLen >= 6 ? 2 : 1;
          for (final hit in index.fuzzyMatches(span, maxEditDistance: maxEd, maxCandidates: 10)) {
            if (seenTerms.add(hit.term)) {
              final replaced = trimmed.replaceFirst(span, hit.term);
              candidateSpecs.add((sourceSpan: span, fullLine: replaced, hit: hit));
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
          final fuzzTrMap = await store.lookupTerms(fuzzTerms);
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
