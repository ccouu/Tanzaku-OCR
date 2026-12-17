import 'package:flutter_test/flutter_test.dart';
import 'package:menu_camera_flutter/models/contracts.dart';
import 'package:menu_camera_flutter/pipeline/currency_service.dart';
import 'package:menu_camera_flutter/pipeline/price_split_postprocess.dart';
import 'package:menu_camera_flutter/pipeline/romaji_converter.dart';
import 'package:menu_camera_flutter/widgets/production_sheets.dart';

CropResult _fakeCrop({
  required String id,
  required String ocr,
  required List<List<double>> poly,
  String orientation = 'horizontal',
  double conf = 0.95,
  String semanticRole = 'dish',
  String en = 'Dish',
}) {
  return CropResult(
    cropId: id,
    cropIndex: 0,
    status: 'completed',
    confidence: conf,
    orientation: orientation,
    polygon: poly,
    windowCount: 1,
    multiWindowFallback: false,
    cropPreviewPngB64: null,
    greedyOcr: ocr,
    decodedOcr: ocr,
    decoderRoute: 'greedy',
    numericDisagreement: false,
    translation: CropTranslation(
      primaryEnglish: en,
      reviewedWholePhraseEn: en,
      translationStatus: 'exact_db_english',
      components: [
        TranslationComponent(
          text: ocr,
          kind: 'exact',
          english: en,
          semanticRole: semanticRole,
        ),
      ],
      suggestions: const [],
    ),
    error: null,
  );
}

void main() {
  test('parseJpyPrice handles Arabic, Kanji, and comma/ideographic-comma/dot separators', () {
    expect(parseJpyPrice('980'), 980);
    expect(parseJpyPrice('¥1,200'), 1200);
    expect(parseJpyPrice('1.200円'), 1200);
    expect(parseJpyPrice('680YEN'), 680);
    expect(parseJpyPrice('二、〇〇〇円'), 2000);
    expect(parseJpyPrice('三、五〇〇円'), 3500);
    expect(parseJpyPrice('一、五〇〇円'), 1500);
    expect(parseJpyPrice('五百八十円'), 580);
    expect(parseJpyPrice('千二百円'), 1200);
    expect(parseJpyPrice('〇〇円'), isNull);
  });

  test('splitDishesAndPrices splits middle price, strips broken 〇〇円, and separates standalone prices', () {
    final crops = [
      _fakeCrop(
        id: 'c1',
        ocr: 'ふぐの唐揚 980 メジマグロ',
        poly: const [[10, 10], [410, 10], [410, 50], [10, 50]],
      ),
      _fakeCrop(
        id: 'c2',
        ocr: '味噌汁〇〇円',
        poly: const [[10, 70], [200, 70], [200, 110], [10, 110]],
      ),
      _fakeCrop(
        id: 'c3',
        ocr: '三、五〇〇円',
        poly: const [[300, 70], [400, 70], [400, 110], [300, 110]],
      ),
    ];

    final res = splitDishesAndPrices(crops, imageWidth: 500, imageHeight: 500, enableAutoMerge: false);
    expect(res.dishes.map((d) => d.text).toList(), ['ふぐの唐揚', 'メジマグロ', '味噌汁']);
    expect(res.prices.map((p) => p.priceJpy).toList(), [980, 3500]);
  });

  test('autoMergeModifierDishes merges unpriced modifier into adjacent priced dish, skips priced modifier', () {
    final crops = [
      // Unpriced modifier directly above priced dish (gap=4px <= 5px hard cap) -> MUST merge
      _fakeCrop(
        id: 'mod1',
        ocr: 'おまかせ',
        poly: const [[20, 20], [140, 20], [140, 50], [20, 50]],
        semanticRole: 'course_modifier',
        en: "Chef's choice",
      ),
      _fakeCrop(
        id: 'dish1',
        ocr: '5種握り',
        poly: const [[20, 54], [160, 54], [160, 86], [20, 86]],
        semanticRole: 'dish',
        en: '5-Piece Nigiri',
      ),
      _fakeCrop(
        id: 'price1',
        ocr: '1,800円',
        poly: const [[200, 54], [280, 54], [280, 86], [200, 86]],
      ),
      // Modifier WITH its own aligned price -> MUST NOT merge
      _fakeCrop(
        id: 'mod2',
        ocr: '特選',
        poly: const [[20, 150], [120, 150], [120, 180], [20, 180]],
        semanticRole: 'qualifier',
        en: 'Premium',
      ),
      _fakeCrop(
        id: 'price2',
        ocr: '3,500円',
        poly: const [[200, 150], [280, 150], [280, 180], [200, 180]],
      ),
      _fakeCrop(
        id: 'dish2',
        ocr: 'ちらし',
        poly: const [[20, 188], [120, 188], [120, 218], [20, 218]],
        semanticRole: 'dish',
        en: 'Chirashi Bowl',
      ),
      _fakeCrop(
        id: 'price3',
        ocr: '2,000円',
        poly: const [[200, 188], [280, 188], [280, 218], [200, 218]],
      ),
    ];

    final res = splitDishesAndPrices(crops, imageWidth: 500, imageHeight: 500, enableAutoMerge: true);
    expect(res.dishes.map((d) => d.text).toList(), ['おまかせ 5種握り', '特選', 'ちらし']);
  });

  test('sortDishesByGeometry orders 2-shelf vertical Japanese menu by Y-shelf top->bottom, Right->Left within each shelf', () {
    final crops = [
      // Bottom shelf (y: 360..600)
      _fakeCrop(id: 'b2', ocr: '七福神濃いとろラフランス', orientation: 'vertical', poly: const [[520, 360], [570, 360], [570, 620], [520, 620]]),
      _fakeCrop(id: 'b1', ocr: '果実酒', orientation: 'vertical', poly: const [[780, 355], [840, 355], [840, 500], [780, 500]]),
      // Top shelf (y: 20..280) with short header (麦酒) + tall items (ノンアルコールビール)
      _fakeCrop(id: 't5', ocr: 'ノンアルコールビール', orientation: 'vertical', poly: const [[420, 30], [470, 30], [470, 290], [420, 290]]),
      _fakeCrop(id: 't4', ocr: '生ビール小', orientation: 'vertical', poly: const [[510, 35], [560, 35], [560, 220], [510, 220]]),
      _fakeCrop(id: 't3', ocr: '男の夢ビール', orientation: 'vertical', poly: const [[590, 32], [640, 32], [640, 260], [590, 260]]),
      _fakeCrop(id: 't2', ocr: '瓶ビール', orientation: 'vertical', poly: const [[660, 34], [710, 34], [710, 200], [660, 200]]),
      _fakeCrop(id: 't1', ocr: '麦酒', orientation: 'vertical', poly: const [[750, 22], [810, 22], [810, 110], [750, 110]]),
      _fakeCrop(id: 't0', ocr: 'お飲み物', orientation: 'vertical', poly: const [[860, 18], [930, 18], [930, 240], [860, 240]]),
    ];
    final res = splitDishesAndPrices(crops, imageWidth: 1000, imageHeight: 800, enableAutoMerge: false);
    expect(
      res.dishes.map((d) => d.text).toList(),
      ['お飲み物', '麦酒', '瓶ビール', '男の夢ビール', '生ビール小', 'ノンアルコールビール', '果実酒', '七福神濃いとろラフランス'],
    );
  });

  test('kanaToRomaji converts hiragana and katakana cleanly', () {
    expect(kanaToRomaji('ひらまさ'), 'hiramasa');
    expect(kanaToRomaji('メジマグロ'), 'mejimaguro');
    expect(kanaToRomaji('ちゃわんむし'), 'chawanmushi');
  });

  test('CurrencyRateService formats JPY and foreign currencies cleanly', () {
    final svc = CurrencyRateService();
    expect(svc.formatJpy(1800, 'JPY'), '¥1,800');
    expect(svc.formatJpy(1000, 'USD'), '\$6.60');
    expect(svc.formatJpy(1000, 'HKD'), 'HK\$51.5');
    // Compact overlay format omits CN/HK/NT country shortcodes
    expect(svc.formatJpyCompact(1000, 'CNY'), '¥48.0');
    expect(svc.formatJpyCompact(1000, 'HKD'), '\$51.5');
    expect(svc.formatJpyCompact(1000, 'TWD'), '\$212');
    expect(AppSettings.defaults.developerMode, isFalse);
  });

  test('SplitPriceBox prefers ocrConfidence over detector box score & formatRelativeTime', () {
    final crop = CropResult(
      cropId: 'p_ocr',
      cropIndex: 1,
      status: 'completed',
      confidence: 0.72, // typical DBNet box score < 0.90
      ocrConfidence: 0.97, // high CTC digit confidence
      orientation: 'horizontal',
      polygon: const [[0, 0], [80, 0], [80, 30], [0, 30]],
      windowCount: 1,
      multiWindowFallback: false,
      cropPreviewPngB64: null,
      greedyOcr: '980円',
      decodedOcr: '980円',
      decoderRoute: 'greedy',
      numericDisagreement: false,
      translation: null,
      error: null,
    );
    final res = splitDishesAndPrices([crop], imageWidth: 400, imageHeight: 400);
    expect(res.prices.length, 1);
    expect(res.prices.first.confidence, closeTo(0.97, 1e-6));

    final now = DateTime.utc(2026, 12, 13, 4, 0, 10);
    expect(
      formatRelativeTime(DateTime.utc(2026, 12, 13, 4, 0, 7), now: now),
      'taken 3s ago',
    );
    expect(
      formatRelativeTime(DateTime.utc(2026, 12, 13, 3, 55, 10), now: now),
      'taken 5m ago',
    );
  });
}
