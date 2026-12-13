/// Hepburn Kana -> Romaji pronunciation helper for displaying readings above Japanese menu items.
library;

const Map<String, String> _kDigraphs = {
  'きゃ': 'kya', 'きゅ': 'kyu', 'きょ': 'kyo',
  'しゃ': 'sha', 'しゅ': 'shu', 'しょ': 'sho',
  'ちゃ': 'cha', 'ちゅ': 'chu', 'ちょ': 'cho',
  'にゃ': 'nya', 'にゅ': 'nyu', 'にょ': 'nyo',
  'ひゃ': 'hya', 'ひゅ': 'hyu', 'ひょ': 'hyo',
  'みゃ': 'mya', 'みゅ': 'myu', 'みょ': 'myo',
  'りゃ': 'rya', 'りゅ': 'ryu', 'りょ': 'ryo',
  'ぎゃ': 'gya', 'ぎゅ': 'gyu', 'ぎょ': 'gyo',
  'じゃ': 'ja', 'じゅ': 'ju', 'じょ': 'jo',
  'びゃ': 'bya', 'びゅ': 'byu', 'びょ': 'byo',
  'ぴゃ': 'pya', 'ぴゅ': 'pyu', 'ぴょ': 'pyo',
  'ふぁ': 'fa', 'ふぃ': 'fi', 'ふぇ': 'fe', 'ふぉ': 'fo',
  'てぃ': 'ti', 'でぃ': 'di', 'うぃ': 'wi', 'うぇ': 'we', 'うぉ': 'wo',
  'ちぇ': 'che', 'じぇ': 'je',
};

const Map<String, String> _kMono = {
  'あ': 'a', 'い': 'i', 'う': 'u', 'え': 'e', 'お': 'o',
  'か': 'ka', 'き': 'ki', 'く': 'ku', 'け': 'ke', 'こ': 'ko',
  'さ': 'sa', 'し': 'shi', 'す': 'su', 'せ': 'se', 'そ': 'so',
  'た': 'ta', 'ち': 'chi', 'つ': 'tsu', 'て': 'te', 'と': 'to',
  'な': 'na', 'に': 'ni', 'ぬ': 'nu', 'ね': 'ne', 'の': 'no',
  'は': 'ha', 'ひ': 'hi', 'ふ': 'fu', 'へ': 'he', 'ほ': 'ho',
  'ま': 'ma', 'み': 'mi', 'む': 'mu', 'め': 'me', 'も': 'mo',
  'や': 'ya', 'ゆ': 'yu', 'よ': 'yo',
  'ら': 'ra', 'り': 'ri', 'る': 'ru', 'れ': 're', 'ろ': 'ro',
  'わ': 'wa', 'を': 'o', 'ん': 'n',
  'が': 'ga', 'ぎ': 'gi', 'ぐ': 'gu', 'げ': 'ge', 'ご': 'go',
  'ざ': 'za', 'じ': 'ji', 'ず': 'zu', 'ぜ': 'ze', 'ぞ': 'zo',
  'だ': 'da', 'ぢ': 'ji', 'づ': 'zu', 'で': 'de', 'ど': 'do',
  'ば': 'ba', 'び': 'bi', 'ぶ': 'bu', 'べ': 'be', 'ぼ': 'bo',
  'ぱ': 'pa', 'ぴ': 'pi', 'ぷ': 'pu', 'ぺ': 'pe', 'ぽ': 'po',
  'ぁ': 'a', 'ぃ': 'i', 'ぅ': 'u', 'ぇ': 'e', 'ぉ': 'o',
};

String katakanaToHiragana(String input) {
  final sb = StringBuffer();
  for (final code in input.runes) {
    if (code >= 0x30A1 && code <= 0x30F6) {
      sb.writeCharCode(code - 0x60);
    } else {
      sb.writeCharCode(code);
    }
  }
  return sb.toString();
}

String kanaToRomaji(String input) {
  final h = katakanaToHiragana(input);
  final out = <String>[];
  var i = 0;
  final n = h.length;
  while (i < n) {
    final ch = h[i];
    if (ch == 'っ' && i + 1 < n) {
      final nxt = (i + 2 <= n ? _kDigraphs[h.substring(i + 1, i + 3 > n ? n : i + 3)] : null) ??
          _kMono[h[i + 1]] ??
          '';
      if (nxt.isNotEmpty) {
        out.add(nxt[0]);
      }
      i++;
      continue;
    }
    if (ch == 'ー') {
      if (out.isNotEmpty && out.last.isNotEmpty) {
        final lastCh = out.last[out.last.length - 1];
        if ('aeiou'.contains(lastCh)) {
          out.add(lastCh);
        }
      }
      i++;
      continue;
    }
    if (i + 2 <= n) {
      final dg = _kDigraphs[h.substring(i, i + 2)];
      if (dg != null) {
        out.add(dg);
        i += 2;
        continue;
      }
    }
    final mo = _kMono[ch];
    if (mo != null) {
      out.add(mo);
      i++;
      continue;
    }
    if (ch.codeUnitAt(0) < 128) {
      out.add(ch);
    } else if ('・、。 　'.contains(ch)) {
      out.add(' ');
    }
    i++;
  }
  return out.join().replaceAll(RegExp(r'\s+'), ' ').trim();
}
