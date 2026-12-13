/// Offline-cached + auto-refreshing currency exchange rate service for JPY menu prices.
library;

import 'dart:convert';

import 'package:http/http.dart' as http;
import 'package:shared_preferences/shared_preferences.dart';

class CurrencySpec {
  const CurrencySpec({
    required this.code,
    required this.symbol,
    required this.compactSymbol,
    required this.defaultRatePerJpy,
    required this.decimals,
    required this.label,
  });

  final String code;
  final String symbol;
  final String compactSymbol;
  final double defaultRatePerJpy;
  final int decimals;
  final String label;
}

const List<CurrencySpec> kSupportedCurrencies = [
  CurrencySpec(code: 'JPY', symbol: '¥', compactSymbol: '¥', defaultRatePerJpy: 1.0, decimals: 0, label: '¥ JPY (Original)'),
  CurrencySpec(code: 'USD', symbol: '\$', compactSymbol: '\$', defaultRatePerJpy: 0.0066, decimals: 2, label: '\$ USD'),
  CurrencySpec(code: 'HKD', symbol: 'HK\$', compactSymbol: '\$', defaultRatePerJpy: 0.0515, decimals: 1, label: 'HK\$ HKD'),
  CurrencySpec(code: 'TWD', symbol: 'NT\$', compactSymbol: '\$', defaultRatePerJpy: 0.212, decimals: 0, label: 'NT\$ TWD'),
  CurrencySpec(code: 'CNY', symbol: 'CN¥', compactSymbol: '¥', defaultRatePerJpy: 0.048, decimals: 1, label: 'CN¥ CNY'),
  CurrencySpec(code: 'KRW', symbol: '₩', compactSymbol: '₩', defaultRatePerJpy: 9.2, decimals: 0, label: '₩ KRW'),
  CurrencySpec(code: 'EUR', symbol: '€', compactSymbol: '€', defaultRatePerJpy: 0.0061, decimals: 2, label: '€ EUR'),
  CurrencySpec(code: 'GBP', symbol: '£', compactSymbol: '£', defaultRatePerJpy: 0.0052, decimals: 2, label: '£ GBP'),
];

CurrencySpec currencySpecFor(String code) {
  for (final c in kSupportedCurrencies) {
    if (c.code == code) return c;
  }
  return kSupportedCurrencies.first;
}

class CurrencyRateService {
  CurrencyRateService({http.Client? client}) : _client = client ?? http.Client();

  static const _kRatesJson = 'stage4_fx_rates_jpy_json';
  static const _kUpdatedAt = 'stage4_fx_rates_updated_iso';

  final http.Client _client;
  Map<String, double> _rates = {
    for (final c in kSupportedCurrencies) c.code: c.defaultRatePerJpy,
  };
  String _updatedLabel = 'Bundled offline rates';

  String get updatedLabel => _updatedLabel;

  Future<void> loadCached() async {
    final prefs = await SharedPreferences.getInstance();
    final raw = prefs.getString(_kRatesJson);
    if (raw != null && raw.isNotEmpty) {
      try {
        final decoded = jsonDecode(raw) as Map<String, dynamic>;
        for (final entry in decoded.entries) {
          final v = (entry.value as num?)?.toDouble();
          if (v != null && v > 0) {
            _rates[entry.key] = v;
          }
        }
      } catch (_) {}
    }
    final ts = prefs.getString(_kUpdatedAt);
    if (ts != null && ts.isNotEmpty) {
      _updatedLabel = 'Updated $ts';
    }
  }

  /// Best-effort online FX refresh (silently keeps cached rates when offline).
  Future<bool> refreshOnlineIfStale() async {
    try {
      final resp = await _client
          .get(Uri.parse('https://open.er-api.com/v6/latest/JPY'))
          .timeout(const Duration(seconds: 4));
      if (resp.statusCode != 200) return false;
      final body = jsonDecode(resp.body) as Map<String, dynamic>;
      final ratesMap = body['rates'];
      if (ratesMap is! Map) return false;
      final next = <String, double>{'JPY': 1.0};
      for (final c in kSupportedCurrencies) {
        if (c.code == 'JPY') continue;
        final v = (ratesMap[c.code] as num?)?.toDouble();
        if (v != null && v > 0) {
          next[c.code] = v;
        }
      }
      if (next.length < 4) return false;
      _rates = {..._rates, ...next};
      final now = DateTime.now().toUtc();
      final ts =
          '${now.year}-${now.month.toString().padLeft(2, '0')}-${now.day.toString().padLeft(2, '0')} '
          '${now.hour.toString().padLeft(2, '0')}:${now.minute.toString().padLeft(2, '0')} UTC';
      _updatedLabel = 'Updated $ts';
      final prefs = await SharedPreferences.getInstance();
      await prefs.setString(_kRatesJson, jsonEncode(_rates));
      await prefs.setString(_kUpdatedAt, ts);
      return true;
    } catch (_) {
      return false;
    }
  }

  String formatJpy(int jpy, String currencyCode) {
    final spec = currencySpecFor(currencyCode);
    if (spec.code == 'JPY') {
      return '¥${_formatIntWithCommas(jpy)}';
    }
    final rate = _rates[spec.code] ?? spec.defaultRatePerJpy;
    final val = jpy * rate;
    if (spec.decimals == 0) {
      return '${spec.symbol}${_formatIntWithCommas(val.round())}';
    }
    return '${spec.symbol}${val.toStringAsFixed(spec.decimals)}';
  }

  /// Compact menu-overlay formatting without country shortcodes (e.g. `¥3.1`, `$6.60`, `₩920`).
  String formatJpyCompact(int jpy, String currencyCode) {
    final spec = currencySpecFor(currencyCode);
    if (spec.code == 'JPY') {
      return '¥$jpy';
    }
    final rate = _rates[spec.code] ?? spec.defaultRatePerJpy;
    final val = jpy * rate;
    if (spec.decimals == 0) {
      return '${spec.compactSymbol}${val.round()}';
    }
    return '${spec.compactSymbol}${val.toStringAsFixed(spec.decimals)}';
  }

  static String _formatIntWithCommas(int n) {
    final s = n.abs().toString();
    final buf = StringBuffer();
    for (var i = 0; i < s.length; i++) {
      if (i > 0 && (s.length - i) % 3 == 0) buf.write(',');
      buf.write(s[i]);
    }
    return n < 0 ? '-$buf' : buf.toString();
  }
}
