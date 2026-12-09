/// Cached crop detail popup: crop preview, decoded Japanese OCR, reviewed whole-phrase
/// or component English, distinct Await / No lexicon match states, numeric disagreement flag,
/// and optional compact Suggestions drawer. Never triggers OCR on tap.
library;

import 'dart:convert';
import 'package:material_ui/material_ui.dart';
import '../models/contracts.dart';

class CropDetailPopup extends StatelessWidget {
  const CropDetailPopup({super.key, required this.crop});

  final CropResult crop;

  @override
  Widget build(BuildContext context) {
    final tr = crop.translation;
    final hasPreview =
        crop.cropPreviewPngB64 != null && crop.cropPreviewPngB64!.isNotEmpty;

    return SafeArea(
      child: SingleChildScrollView(
        padding: const EdgeInsets.fromLTRB(20, 16, 20, 24),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                Text(
                  'Line #${crop.cropIndex} (${crop.orientation}, det ${(crop.confidence * 100).toStringAsFixed(0)}%)',
                  style: const TextStyle(
                      fontSize: 15, fontWeight: FontWeight.w700),
                ),
                const Spacer(),
                IconButton(
                  key: const Key('popup_dismiss_btn'),
                  icon: const Icon(Icons.close),
                  tooltip: 'Dismiss back to still image',
                  onPressed: () => Navigator.of(context).pop(),
                ),
              ],
            ),
            if (hasPreview) ...[
              const SizedBox(height: 8),
              Container(
                width: double.infinity,
                padding: const EdgeInsets.all(8),
                decoration: BoxDecoration(
                  color: Colors.grey.shade100,
                  borderRadius: BorderRadius.circular(8),
                  border: Border.all(color: Colors.grey.shade300),
                ),
                child: Image.memory(
                  base64Decode(crop.cropPreviewPngB64!),
                  height: 76,
                  fit: BoxFit.contain,
                ),
              ),
            ],
            const SizedBox(height: 12),
            if (crop.status == 'failed') ...[
              Container(
                padding: const EdgeInsets.all(10),
                decoration: BoxDecoration(
                  color: Colors.red.shade50,
                  borderRadius: BorderRadius.circular(8),
                ),
                child: Text(
                  'Crop processing failed (isolated): ${crop.error ?? "unknown error"}',
                  style: TextStyle(color: Colors.red.shade900),
                ),
              ),
            ] else ...[
              const Text('Decoded Japanese (selected decoder)',
                  style: TextStyle(fontSize: 12, color: Colors.black54)),
              const SizedBox(height: 2),
              SelectableText(
                crop.decodedOcr.isEmpty ? '(No readable text)' : crop.decodedOcr,
                key: const Key('popup_jp_text'),
                style:
                    const TextStyle(fontSize: 22, fontWeight: FontWeight.w700),
              ),
              if (crop.linkedPrices.isNotEmpty ||
                  crop.linkedDish != null ||
                  crop.sectionCategory != null) ...[
                const SizedBox(height: 8),
                Wrap(
                  spacing: 6,
                  runSpacing: 6,
                  children: [
                    if (crop.linkedPrices.isNotEmpty)
                      Chip(
                        visualDensity: VisualDensity.compact,
                        backgroundColor: Colors.green.shade50,
                        label: Text(
                          'Price: ${crop.linkedPrices.join(" / ")}',
                          style: TextStyle(
                            fontSize: 12,
                            fontWeight: FontWeight.w600,
                            color: Colors.green.shade900,
                          ),
                        ),
                      ),
                    if (crop.linkedDish != null && crop.linkedDish!.isNotEmpty)
                      Chip(
                        visualDensity: VisualDensity.compact,
                        backgroundColor: Colors.indigo.shade50,
                        label: Text(
                          'Dish: ${crop.linkedDish}',
                          style: TextStyle(
                            fontSize: 12,
                            fontWeight: FontWeight.w600,
                            color: Colors.indigo.shade900,
                          ),
                        ),
                      ),
                    if (crop.sectionCategory != null &&
                        crop.sectionCategory!.isNotEmpty)
                      Chip(
                        visualDensity: VisualDensity.compact,
                        backgroundColor: Colors.orange.shade50,
                        label: Text(
                          'Section: ${crop.sectionCategory}',
                          style: TextStyle(
                            fontSize: 12,
                            color: Colors.orange.shade900,
                          ),
                        ),
                      ),
                  ],
                ),
              ],
              if (crop.numericDisagreement) ...[
                const SizedBox(height: 6),
                Container(
                  padding:
                      const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
                  decoration: BoxDecoration(
                    color: Colors.amber.shade50,
                    border: Border.all(color: Colors.amber.shade700),
                    borderRadius: BorderRadius.circular(6),
                  ),
                  child: Text(
                    'Numeric disagreement with greedy OCR: greedy="${crop.greedyOcr}" vs decoded="${crop.decodedOcr}". Verify price visually.',
                    style:
                        TextStyle(fontSize: 12, color: Colors.amber.shade900),
                  ),
                ),
              ],
              if (crop.multiWindowFallback) ...[
                const SizedBox(height: 4),
                Text(
                  'Long line (${crop.windowCount} overlap512 windows): merged canonical greedy (joint LM unavailable across windows).',
                  style: const TextStyle(fontSize: 11, color: Colors.black54),
                ),
              ],
              const SizedBox(height: 12),
              Text(
                (tr == null || tr.targetLanguage == 'en')
                    ? 'English Translation'
                    : 'Translation (${targetLanguageDisplayName(tr.targetLanguage)})',
                style: const TextStyle(fontSize: 12, color: Colors.black54),
              ),
              const SizedBox(height: 2),
              SelectableText(
                tr?.primaryEnglish ?? 'No readable text',
                key: const Key('popup_en_text'),
                style: const TextStyle(
                    fontSize: 18,
                    fontWeight: FontWeight.w600,
                    color: Color(0xFF0F4C81)),
              ),
              if (tr != null &&
                  tr.unknownJpSpans.isNotEmpty &&
                  tr.translationStatus == 'partial_segment_english') ...[
                const SizedBox(height: 6),
                Wrap(
                  spacing: 6,
                  runSpacing: 4,
                  crossAxisAlignment: WrapCrossAlignment.center,
                  children: [
                    const Text(
                      'Unmatched:',
                      style: TextStyle(fontSize: 11, color: Colors.black45),
                    ),
                    for (final span in tr.unknownJpSpans)
                      Container(
                        padding: const EdgeInsets.symmetric(
                            horizontal: 8, vertical: 2),
                        decoration: BoxDecoration(
                          color: Colors.grey.shade100,
                          borderRadius: BorderRadius.circular(12),
                          border: Border.all(color: Colors.grey.shade300),
                        ),
                        child: Text(
                          span,
                          style: TextStyle(
                            fontSize: 12,
                            color: Colors.grey.shade700,
                          ),
                        ),
                      ),
                  ],
                ),
              ],
              if (tr != null &&
                  (tr.badges.isNotEmpty || tr.ingredientCues.isNotEmpty)) ...[
                const SizedBox(height: 8),
                Wrap(
                  spacing: 6,
                  runSpacing: 4,
                  children: [
                    for (final b in tr.badges)
                      Container(
                        padding: const EdgeInsets.symmetric(
                            horizontal: 8, vertical: 3),
                        decoration: BoxDecoration(
                          color: Colors.indigo.shade50,
                          borderRadius: BorderRadius.circular(12),
                        ),
                        child: Text(
                          b,
                          style: TextStyle(
                            fontSize: 11,
                            fontWeight: FontWeight.w600,
                            color: Colors.indigo.shade800,
                          ),
                        ),
                      ),
                    for (final cue in tr.ingredientCues)
                      Container(
                        padding: const EdgeInsets.symmetric(
                            horizontal: 8, vertical: 3),
                        decoration: BoxDecoration(
                          color: Colors.amber.shade50,
                          borderRadius: BorderRadius.circular(12),
                          border: Border.all(color: Colors.amber.shade200),
                        ),
                        child: Text(
                          cue,
                          style: TextStyle(
                            fontSize: 11,
                            color: Colors.amber.shade900,
                          ),
                        ),
                      ),
                  ],
                ),
              ],
              if (tr != null &&
                  tr.description != null &&
                  tr.description!.isNotEmpty) ...[
                const SizedBox(height: 6),
                Text(
                  tr.description!,
                  style: const TextStyle(
                      fontSize: 13, color: Colors.black87, height: 1.35),
                ),
              ],
              if (tr != null && tr.sakeCard != null) ...[
                const SizedBox(height: 12),
                _SakeTastingCard(card: tr.sakeCard!),
              ],
              if (tr != null && tr.fishCard != null && tr.fishCard!.hasDetails) ...[
                const SizedBox(height: 12),
                _FishTastingCard(card: tr.fishCard!),
              ],
              if (tr != null && tr.components.isNotEmpty) ...[
                const SizedBox(height: 12),
                const Text('Components & Grammar Breakdown',
                    style: TextStyle(fontSize: 12, color: Colors.black54)),
                const SizedBox(height: 6),
                Wrap(
                  spacing: 6,
                  runSpacing: 6,
                  children: tr.components.map((c) {
                    final isPart = c.kind == 'particle';
                    final isAwait = c.kind == 'await_for_translation';
                    final isUnm = c.kind == 'unmatched' ||
                        c.kind == 'unmatched_with_suggestion';
                    final bg = isPart
                        ? Colors.blueGrey.shade50
                        : (isAwait
                            ? Colors.amber.shade50
                            : (isUnm
                                ? Colors.grey.shade200
                                : Colors.teal.shade50));
                    return Container(
                      padding: const EdgeInsets.symmetric(
                          horizontal: 8, vertical: 4),
                      decoration: BoxDecoration(
                        color: bg,
                        borderRadius: BorderRadius.circular(6),
                        border: Border.all(color: Colors.black12),
                      ),
                      child: Column(
                        mainAxisSize: MainAxisSize.min,
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            '${c.text}${isPart ? " (particle)" : ""}',
                            style: const TextStyle(
                                fontWeight: FontWeight.w600, fontSize: 13),
                          ),
                          if (c.english.isNotEmpty)
                            Text(
                              c.english,
                              style: const TextStyle(
                                  fontSize: 11, color: Colors.black87),
                            ),
                        ],
                      ),
                    );
                  }).toList(),
                ),
              ],
              if (tr != null && tr.suggestions.isNotEmpty) ...[
                const SizedBox(height: 12),
                ExpansionTile(
                  tilePadding: EdgeInsets.zero,
                  title: Text(
                    'Dictionary Suggestions (${tr.suggestions.length}) — not auto-applied',
                    style: const TextStyle(fontSize: 13, color: Colors.black54),
                  ),
                  children: tr.suggestions
                      .map((s) => ListTile(
                            dense: true,
                            contentPadding: EdgeInsets.zero,
                            title: Text(
                                '${s.sourceSpan} → ${s.suggestedTerm} (${s.suggestedEnglish})'),
                            subtitle: Text(s.matchType),
                          ))
                      .toList(),
                ),
              ],
            ],
            const SizedBox(height: 8),
            Text(
              'Route: ${crop.decoderRoute} • Cached result (tap does not rerun OCR)',
              style: const TextStyle(fontSize: 11, color: Colors.black45),
            ),
          ],
        ),
      ),
    );
  }
}

class _SakeTastingCard extends StatelessWidget {
  const _SakeTastingCard({required this.card});

  final SakeCardInfo card;

  @override
  Widget build(BuildContext context) {
    final subtitleParts = <String>[
      if (card.breweryJp.isNotEmpty) card.breweryJp,
      if (card.areaLabel.isNotEmpty) card.areaLabel,
      if (card.overallRank != null) 'Rank #${card.overallRank}',
    ];

    final axes = card.hasFlavorChart
        ? <(String, double)>[
            ('Floral', card.f1Floral!),
            ('Mellow', card.f2Mellow!),
            ('Heavy', card.f3Heavy!),
            ('Mild', card.f4Mild!),
            ('Dry', card.f5Dry!),
            ('Light', card.f6Light!),
          ]
        : const <(String, double)>[];

    return Container(
      key: const Key('popup_sake_card'),
      width: double.infinity,
      padding: const EdgeInsets.all(12),
      decoration: BoxDecoration(
        color: const Color(0xFFF6F8FC),
        borderRadius: BorderRadius.circular(10),
        border: Border.all(color: Colors.indigo.shade100),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              const Text(
                'Sake Tasting Profile',
                style: TextStyle(
                  fontSize: 13,
                  fontWeight: FontWeight.w700,
                  color: Color(0xFF1A365D),
                ),
              ),
              const Spacer(),
              Text(
                card.brandJp,
                style: const TextStyle(
                  fontSize: 13,
                  fontWeight: FontWeight.w600,
                  color: Colors.black87,
                ),
              ),
            ],
          ),
          if (subtitleParts.isNotEmpty) ...[
            const SizedBox(height: 2),
            Text(
              subtitleParts.join(' · '),
              style: const TextStyle(fontSize: 12, color: Colors.black54),
            ),
          ],
          if (axes.isNotEmpty) ...[
            const SizedBox(height: 8),
            for (final axis in axes)
              Padding(
                padding: const EdgeInsets.symmetric(vertical: 2),
                child: Row(
                  children: [
                    SizedBox(
                      width: 54,
                      child: Text(
                        axis.$1,
                        style: const TextStyle(
                            fontSize: 11, color: Colors.black54),
                      ),
                    ),
                    Expanded(
                      child: ClipRRect(
                        borderRadius: BorderRadius.circular(4),
                        child: LinearProgressIndicator(
                          value: axis.$2.clamp(0.0, 1.0),
                          minHeight: 6,
                          backgroundColor: Colors.indigo.shade50,
                          valueColor: AlwaysStoppedAnimation<Color>(
                              Colors.indigo.shade400),
                        ),
                      ),
                    ),
                    const SizedBox(width: 6),
                    SizedBox(
                      width: 28,
                      child: Text(
                        '${(axis.$2 * 100).round()}%',
                        textAlign: TextAlign.right,
                        style: const TextStyle(
                            fontSize: 10, color: Colors.black45),
                      ),
                    ),
                  ],
                ),
              ),
          ],
          if (card.flavorTags.isNotEmpty) ...[
            const SizedBox(height: 8),
            Wrap(
              spacing: 6,
              runSpacing: 4,
              children: [
                for (final tag in card.flavorTags)
                  Container(
                    padding:
                        const EdgeInsets.symmetric(horizontal: 7, vertical: 2),
                    decoration: BoxDecoration(
                      color: Colors.white,
                      borderRadius: BorderRadius.circular(10),
                      border: Border.all(color: Colors.indigo.shade100),
                    ),
                    child: Text(
                      tag,
                      style: const TextStyle(
                          fontSize: 11, color: Color(0xFF1A365D)),
                    ),
                  ),
              ],
            ),
          ],
          const SizedBox(height: 6),
          const Text(
            'さけのわデータ (https://sakenowa.com) のデータを加工して利用しています',
            style: TextStyle(fontSize: 10, color: Colors.black45),
          ),
        ],
      ),
    );
  }
}

class _FishTastingCard extends StatelessWidget {
  const _FishTastingCard({required this.card});

  final FishCardInfo card;

  @override
  Widget build(BuildContext context) {
    final rows = <(String, String)>[
      if (card.season.isNotEmpty) ('Season', card.season),
      if (card.tasteTexture.isNotEmpty) ('Taste', card.tasteTexture),
      if (card.originRegions.isNotEmpty) ('Origin', card.originRegions),
      if (card.bestServed.isNotEmpty) ('Best', card.bestServed),
    ];
    return Container(
      key: const Key('popup_fish_card'),
      width: double.infinity,
      padding: const EdgeInsets.all(12),
      decoration: BoxDecoration(
        color: const Color(0xFFF2F9F9),
        borderRadius: BorderRadius.circular(10),
        border: Border.all(color: Colors.teal.shade100),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              const Text(
                'Fish Profile',
                style: TextStyle(
                  fontSize: 13,
                  fontWeight: FontWeight.w700,
                  color: Color(0xFF0F4C5C),
                ),
              ),
              const Spacer(),
              Text(
                card.nameEn.isNotEmpty ? '${card.canonicalJp} · ${card.nameEn}' : card.canonicalJp,
                style: const TextStyle(
                  fontSize: 12,
                  fontWeight: FontWeight.w600,
                  color: Colors.black87,
                ),
              ),
            ],
          ),
          if (rows.isNotEmpty) ...[
            const SizedBox(height: 6),
            for (final r in rows)
              Padding(
                padding: const EdgeInsets.symmetric(vertical: 2),
                child: Row(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    SizedBox(
                      width: 54,
                      child: Text(
                        r.$1,
                        style: const TextStyle(
                            fontSize: 11, fontWeight: FontWeight.w600, color: Colors.black54),
                      ),
                    ),
                    Expanded(
                      child: Text(
                        r.$2,
                        style: const TextStyle(fontSize: 12, color: Colors.black87),
                      ),
                    ),
                  ],
                ),
              ),
          ],
        ],
      ),
    );
  }
}
