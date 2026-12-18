import 'package:flutter_test/flutter_test.dart';
import 'package:menu_camera_flutter/models/contracts.dart';
import 'package:menu_camera_flutter/pipeline/currency_service.dart';
import 'package:menu_camera_flutter/pipeline/lexicon_lookup.dart';
import 'package:menu_camera_flutter/pipeline/price_split_postprocess.dart';
import 'package:menu_camera_flutter/pipeline/romaji_converter.dart';
import 'package:menu_camera_flutter/widgets/production_sheets.dart';
import 'package:menu_camera_flutter/widgets/translation_panel.dart';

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

  test('sortDishesByGeometry does not transitively bridge two Y-shelves via one tall box', () {
    final crops = [
      // Top shelf (seed y: 20..120) + one extra-tall box reaching y=430
      _fakeCrop(id: 'top_r', ocr: '湯葉', orientation: 'vertical', poly: const [[700, 20], [760, 20], [760, 120], [700, 120]]),
      _fakeCrop(id: 'tall_mid', ocr: '水茄子の刺身', orientation: 'vertical', poly: const [[500, 40], [560, 40], [560, 430], [500, 430]]),
      // Bottom shelf (y: 350..600) overlaps tall_mid in Y, but NOT top_r!
      _fakeCrop(id: 'bot_r', ocr: 'ブランドトマト', orientation: 'vertical', poly: const [[800, 350], [860, 350], [860, 600], [800, 600]]),
      _fakeCrop(id: 'bot_l', ocr: '真ダコ', orientation: 'vertical', poly: const [[300, 360], [360, 360], [360, 600], [300, 600]]),
    ];
    final res = splitDishesAndPrices(crops, imageWidth: 1000, imageHeight: 800, enableAutoMerge: false);
    // Top shelf drains Right->Left first (湯葉 -> 水茄子の刺身), then bottom shelf Right->Left (ブランドトマト -> 真ダコ)
    expect(res.dishes.map((d) => d.text).toList(), ['湯葉', '水茄子の刺身', 'ブランドトマト', '真ダコ']);
  });

  test('autoMergeModifierDishes union-enclosure guard blocks merging across a slanted intervening dish', () {
    final crops = [
      // Dish on left with aligned price
      _fakeCrop(
        id: 'dish_l',
        ocr: '水茄子の刺身',
        orientation: 'vertical',
        semanticRole: 'dish',
        poly: const [[200, 100], [260, 100], [260, 400], [200, 400]],
      ),
      _fakeCrop(
        id: 'price_l',
        ocr: '380円',
        orientation: 'horizontal',
        poly: const [[200, 410], [260, 410], [260, 445], [200, 445]],
      ),
      // Intervening dish sitting between dish_l and slanted modifier
      _fakeCrop(
        id: 'mid_dish',
        ocr: 'ブランドトマト',
        orientation: 'vertical',
        semanticRole: 'dish',
        poly: const [[280, 110], [330, 110], [360, 390], [310, 390]],
      ),
      // Slanted pure modifier whose AABB x0 barely touches dish_l.x1 (<=5px) while sitting to the right of mid_dish
      _fakeCrop(
        id: 'mod_r',
        ocr: '本日の冷やし',
        orientation: 'vertical',
        semanticRole: 'qualifier',
        poly: const [[263, 105], [300, 105], [400, 395], [365, 395]],
      ),
    ];
    final res = splitDishesAndPrices(crops, imageWidth: 600, imageHeight: 600, enableAutoMerge: true);
    // Must NOT merge mod_r into dish_l because their union box encloses mid_dish!
    expect(res.dishes.any((d) => d.text.contains('本日の冷やし 水茄子の刺身')), isFalse);
    expect(res.dishes.length, 3);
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

  test('isNonSeafoodToroContext suppresses seafood/raw on fruit/drink/texture toro', () {
    expect(
      isNonSeafoodToroContext(term: 'とろ', fullLine: '七福神濃いとろラフランス'),
      isTrue,
    );
    expect(
      isNonSeafoodToroContext(term: 'とろ', fullLine: 'とろとろチーズオムレツ'),
      isTrue,
    );
    expect(
      isNonSeafoodToroContext(
        term: 'とろ',
        fullLine: '濃いとろいちご',
        sectionCategory: 'alcohol_drinks',
      ),
      isTrue,
    );
    expect(
      isNonSeafoodToroContext(term: 'とろ', fullLine: '本まぐろ大とろ刺身'),
      isFalse,
    );
    expect(
      isNonSeafoodToroContext(term: 'トロ', fullLine: 'ネギトロ丼'),
      isFalse,
    );
  });

  test('SavedOrderRecord round-trips JSON and preserves tax/totals', () {
    final rec = SavedOrderRecord(
      id: 'ord_1',
      savedAt: DateTime.utc(2026, 12, 18, 14, 5),
      label: 'Shinjuku Izakaya',
      includeTax: true,
      subtotalJpy: 2000,
      totalJpy: 2200,
      items: const [
        SavedOrderItem(
          japanese: '生ビール',
          translation: 'Draft beer',
          unitPriceJpy: 600,
          quantity: 2,
        ),
        SavedOrderItem(
          japanese: '縞鰺',
          translation: 'Striped jack',
          unitPriceJpy: 800,
          quantity: 1,
        ),
      ],
    );
    final decoded = SavedOrderRecord.fromJson(rec.toJson());
    expect(decoded.id, 'ord_1');
    expect(decoded.label, 'Shinjuku Izakaya');
    expect(decoded.includeTax, isTrue);
    expect(decoded.subtotalJpy, 2000);
    expect(decoded.totalJpy, 2200);
    expect(decoded.totalItemCount, 3);
    expect(decoded.items.length, 2);
    expect(decoded.items.first.japanese, '生ビール');
  });

  test('closeUnmatchedBrackets closes missing JP and ASCII brackets cleanly', () {
    expect(closeUnmatchedBrackets('生ビール(中'), '生ビール(中)');
    expect(closeUnmatchedBrackets('男の塩ビール（大份濃郁'), '男の塩ビール（大份濃郁）');
    expect(closeUnmatchedBrackets('【名物（限定'), '【名物（限定）】');
    expect(closeUnmatchedBrackets('「おすすめ'), '「おすすめ」');
    expect(closeUnmatchedBrackets('Draft beer (large'), 'Draft beer (large)');
    expect(closeUnmatchedBrackets('生ビール（中）'), '生ビール（中）');
    expect(closeUnmatchedBrackets('生ビール（中)'), '生ビール（中)');
    expect(closeUnmatchedBrackets('大）'), '大）');
  });

  test('buildGoogleSearchUrl builds localized Gemini-friendly culinary queries', () {
    final enUri = Uri.parse(buildGoogleSearchUrl('縞鰺', targetLanguage: 'en'));
    expect(enUri.host, 'www.google.com');
    expect(enUri.queryParameters['hl'], 'en');
    expect(enUri.queryParameters['q'], 'What is Japanese food "縞鰺"?');

    final zhHantUri = Uri.parse(
      buildGoogleSearchUrl('縞鰺', targetLanguage: 'zh-Hant'),
    );
    expect(zhHantUri.queryParameters['hl'], 'zh-TW');
    expect(zhHantUri.queryParameters['q'], '日本料理「縞鰺」是什麼？');

    final drinkUri = Uri.parse(
      buildGoogleSearchUrl('麦酒', targetLanguage: 'en', isAlcohol: true),
    );
    expect(drinkUri.queryParameters['q'], 'What is Japanese drink "麦酒"?');

    expect(buildGoogleSearchUrl('   '), '');
  });
}
