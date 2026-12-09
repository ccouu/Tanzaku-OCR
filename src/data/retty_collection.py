"""Reusable Retty public menu-photo collection provider (research inspection / raw review).

Key safety & correctness invariants:
- No JS evaluation: safe bounded devalue-style `__NUXT_DATA__` resolver with cycle & node limits.
- Strictly targets the restaurant MENU photo list (`restaurant-photos-list-{rid}-menu`, `kind=="MENU"`),
  confirming restaurant ID matches the gallery route. Never uses raw `<img>` scraping or preference photos.
- Enforces `robots.txt` (`urllib.robotparser`), allowlisted public hosts (`retty.me`, `www.retty.me`,
  `img.retty.me`), redirect revalidation on every hop, `>=5.0s` minimum HTTP spacing, 20 MB size cap,
  >=256px native minimum side, and immediate stop on HTTP 401/403/429 or challenge without retries.
- Reuses `archive/yolo_legacy/src/data/tabelog_quality.py` (`YoloMenuQualityEvaluator`, `load_exif_transposed_rgb`,
  `evaluate_photo_quality`) without altering Tabelog collector behavior.
- Namespaces IDs as `retty/<restaurant_id>/<photo_id>`, records `license="not_established"`,
  `reviewed=False`, `text=None`, `annotations=[]`, `transcription_verified=False`.
"""
from __future__ import annotations

import hashlib
import html
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from PIL import Image, ImageDraw

from archive.yolo_legacy.src.data.tabelog_quality import (
    DEFAULT_YOLO_WEIGHTS,
    YoloMenuQualityEvaluator,
    append_jsonl,
    evaluate_detections_for_photo as evaluate_photo_quality,
    load_exif_transposed_rgb,
    write_json_atomic,
)

USER_AGENT = "JapaneseMenuOCRResearchBot/0.1 (+noncommercial local research pilot)"
ALLOWED_PAGE_HOSTS = frozenset({"retty.me", "www.retty.me"})
ALLOWED_IMAGE_HOSTS = frozenset({"img.retty.me", "retty.me", "www.retty.me"})
FORBIDDEN_PATH_PREFIXES = ("/api/", "/search/", "/restaurant-search/", "/login", "/mypage", "/user/")
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MIN_NATIVE_SIDE_PX = 256
MAX_DEVALUE_DEPTH = 24
MAX_DEVALUE_NODES = 60000

DEFAULT_MIN_PHOTOS_PER_RESTAURANT = 7
DEFAULT_MAX_CANDIDATES_PER_RESTAURANT = 16
DEFAULT_SEED_GALLERY_URL = "https://retty.me/area/PRE40/ARE127/SUB12702/100000043420/photos/?kind=4"
DEFAULT_AREA_SEEDS = (
    "https://retty.me/area/PRE40/ARE127/SUB12702/",  # Fukuoka Hakata/Tenjin
    "https://retty.me/area/PRE13/ARE15/SUB1501/",    # Tokyo Shinjuku
    "https://retty.me/area/PRE27/ARE89/SUB8901/",    # Osaka Umeda
    "https://retty.me/area/PRE26/ARE113/SUB11301/",  # Kyoto Kawaramachi
    "https://retty.me/area/PRE14/ARE38/SUB3801/",    # Kanagawa Yokohama
    "https://retty.me/area/PRE13/ARE8/SUB801/",      # Tokyo Shibuya
    "https://retty.me/area/PRE13/ARE2/SUB201/",      # Tokyo Ginza/Shinbashi
    "https://retty.me/area/PRE13/ARE5/SUB501/",      # Tokyo Ikebukuro
    "https://retty.me/area/PRE23/ARE61/SUB6101/",    # Aichi Nagoya
    "https://retty.me/area/PRE01/ARE164/SUB16401/",  # Hokkaido Sapporo
    "https://retty.me/area/PRE28/ARE99/SUB9901/",    # Hyogo Kobe
    "https://retty.me/area/PRE27/ARE91/SUB9101/",    # Osaka Namba/Shinsaibashi
    "https://retty.me/area/PRE04/ARE156/SUB15601/",  # Miyagi Sendai
    "https://retty.me/area/PRE34/ARE119/SUB11901/",  # Hiroshima
    "https://retty.me/area/PRE40/ARE127/SUB12701/",  # Fukuoka Tenjin
)

JP_TOP5_AREA_SEEDS = (
    # Tokyo (PRE13)
    "https://retty.me/area/PRE13/ARE15/SUB1501/",    # Shinjuku
    "https://retty.me/area/PRE27/ARE89/SUB8901/",    # Osaka Umeda
    "https://retty.me/area/PRE26/ARE113/SUB11301/",  # Kyoto Kawaramachi
    "https://retty.me/area/PRE01/ARE164/SUB16401/",  # Hokkaido Sapporo
    "https://retty.me/area/PRE40/ARE127/SUB12702/",  # Fukuoka Hakata
    "https://retty.me/area/PRE13/ARE8/SUB801/",      # Tokyo Shibuya
    "https://retty.me/area/PRE27/ARE91/SUB9101/",    # Osaka Namba/Shinsaibashi
    "https://retty.me/area/PRE26/ARE113/SUB11302/",  # Kyoto Gion/Kiyamachi
    "https://retty.me/area/PRE01/ARE164/SUB16402/",  # Hokkaido Susukino
    "https://retty.me/area/PRE40/ARE127/SUB12701/",  # Fukuoka Tenjin
    "https://retty.me/area/PRE13/ARE2/SUB201/",      # Tokyo Ginza/Shinbashi
    "https://retty.me/area/PRE27/ARE92/SUB9201/",    # Osaka Tennoji
    "https://retty.me/area/PRE26/ARE114/SUB11401/",  # Kyoto Station
    "https://retty.me/area/PRE01/ARE164/SUB16403/",  # Hokkaido Odori
    "https://retty.me/area/PRE40/ARE127/SUB12703/",  # Fukuoka Nakasu
    "https://retty.me/area/PRE13/ARE5/SUB501/",      # Tokyo Ikebukuro
    "https://retty.me/area/PRE13/ARE9/SUB901/",      # Tokyo Ueno/Asakusa
    "https://retty.me/area/PRE13/ARE14/SUB1401/",    # Tokyo Roppongi/Azabu
    "https://retty.me/area/PRE27/ARE90/SUB9001/",    # Osaka Kitahama/Honmachi
    "https://retty.me/area/PRE40/ARE128/SUB12801/",  # Fukuoka Kitakyushu
)

FOREIGN_CUISINE_KEYWORDS = (
    # Chinese / non-JP Asian
    "中華", "中国料理", "広東", "四川", "北京", "上海", "飲茶", "点心", "香港", "台湾料理", "台湾",
    "韓国料理", "韓国", "サムギョプサル", "チゲ", "タイ料理", "ベトナム料理", "ベトナム",
    "インド料理", "インド", "ネパール", "ナン", "エスニック", "アジアン", "アジア料理",
    "シンガポール", "インドネシア", "トルコ", "ケバブ", "中東", "フォー",
    # Western / European / American / Cafe / Bakery
    "イタリアン", "イタリア料理", "フレンチ", "フランス料理", "スペイン料理", "スペイン",
    "ビストロ", "トラットリア", "オステリア", "ピッツァ", "ピザ", "パスタ", "バル",
    "洋食", "西洋料理", "欧風", "アメリカン", "ハンバーガー", "バーガー", "ステーキ",
    "メキシカン", "タコス", "ブラジル", "シュラスコ", "ドイツ料理", "ロシア料理",
    "ギリシャ", "アイリッシュ", "パブ", "ダイナー", "ワインバー", "オイスターバー",
    "カフェ", "喫茶", "ベーカリー", "パン屋", "ケーキ", "スイーツ", "パティスリー",
    "ジェラート", "クレープ", "パンケーキ", "ドーナツ", "タピオカ", "紅茶", "コーヒー",
    "pizza", "pasta", "bistro", "trattoria", "osteria", "cafe", "bakery", "burger",
    "indian", "thai", "vietnamese", "italian", "french", "spanish", "mexican", "chinese",
)

GALLERY_ROUTE_RE = re.compile(r"^/area/(PRE\d+)/(ARE\d+)/(SUB\d+)/(\d+)/photos/?$")
RESTAURANT_PATH_RE = re.compile(r"/area/(PRE\d+)/(ARE\d+)/(SUB\d+)/(\d+)/?")
NUXT_SCRIPT_RE = re.compile(r"<script[^>]*\bid=['\"]__NUXT_DATA__['\"][^>]*>(.*?)</script>", re.S | re.I)


class RettyParseError(ValueError):
    """Raised when Retty public HTML / __NUXT_DATA__ payload is malformed or layout changed."""


class RettyBlockedError(RuntimeError):
    """Raised on HTTP 401/403/429, robots disallow, or anti-bot challenge."""


@dataclass(frozen=True)
class RettyMenuPhotoCandidate:
    restaurant_id: str
    photo_id: str
    url: str
    kind: str
    source: str | None = None


@dataclass(frozen=True)
class RettyGalleryParseResult:
    restaurant_id: str
    restaurant_name: str
    area_code: str
    gallery_url: str
    public_url: str
    total_menu_count: int
    candidates: tuple[RettyMenuPhotoCandidate, ...]
    discovered_restaurant_paths: tuple[str, ...]
    discovered_area_paths: tuple[str, ...]
    cuisine_tags: tuple[str, ...] = ()
    page_title: str = ""


def detect_foreign_cuisine(
    restaurant_name: str,
    cuisine_tags: Sequence[str],
    page_title: str = "",
) -> str | None:
    """Return matched foreign-cuisine keyword if restaurant appears to be Chinese/Indian/Western/foreign."""
    haystack = " ".join([restaurant_name, page_title, *cuisine_tags]).lower()
    for kw in FOREIGN_CUISINE_KEYWORDS:
        if kw.lower() in haystack:
            return kw
    return None


def is_allowed_host(url: str, allowed_hosts: frozenset[str]) -> bool:
    try:
        parsed = urllib.parse.urlparse(url)
    except Exception:
        return False
    if parsed.scheme != "https":
        return False
    host = (parsed.hostname or "").lower()
    return host in allowed_hosts


def is_forbidden_route(url: str) -> bool:
    parsed = urllib.parse.urlparse(url)
    path = parsed.path or "/"
    return any(path.startswith(pref) for pref in FORBIDDEN_PATH_PREFIXES)


def extract_restaurant_id_from_gallery_url(gallery_url: str) -> tuple[str, str]:
    parsed = urllib.parse.urlparse(gallery_url)
    m = GALLERY_ROUTE_RE.match(parsed.path or "")
    if not m:
        raise RettyParseError(f"Not a canonical Retty restaurant photo gallery URL: {gallery_url}")
    pre, are, sub, rid = m.groups()
    return rid, f"{pre}/{are}/{sub}"


def resolve_devalue_index(
    arr: Sequence[Any],
    idx: int,
    *,
    max_depth: int = MAX_DEVALUE_DEPTH,
    max_nodes: int = MAX_DEVALUE_NODES,
) -> Any:
    """Safely resolve a Nuxt 3 / devalue flattened reference array with strict depth, node, and cycle bounds."""
    if not isinstance(arr, list):
        raise RettyParseError("__NUXT_DATA__ root must be a JSON array")
    n = len(arr)
    node_count = 0

    def _walk(val: Any, depth: int, visiting: set[int]) -> Any:
        nonlocal node_count
        if depth > max_depth:
            raise RettyParseError(f"devalue max_depth ({max_depth}) exceeded")
        node_count += 1
        if node_count > max_nodes:
            raise RettyParseError(f"devalue max_nodes ({max_nodes}) exceeded")

        if isinstance(val, int) and not isinstance(val, bool):
            if val < 0 or val >= n:
                return val
            if val in visiting:
                raise RettyParseError(f"devalue reference cycle detected at index {val}")
            visiting.add(val)
            try:
                target = arr[val]
                if isinstance(target, list):
                    if (
                        len(target) == 2
                        and isinstance(target[0], str)
                        and target[0] in ("Reactive", "ShallowReactive", "Ref", "ShallowRef", "Set", "Map")
                    ):
                        return _walk(target[1], depth + 1, visiting)
                    return [_walk(item, depth + 1, visiting) for item in target]
                if isinstance(target, dict):
                    return {str(k): _walk(v, depth + 1, visiting) for k, v in target.items()}
                return target
            finally:
                visiting.discard(val)
        return val

    if not isinstance(idx, int) or idx < 0 or idx >= n:
        raise RettyParseError(f"Invalid devalue root index: {idx}")
    return _walk(idx, 0, set())


def _extract_menu_candidates_from_list(items: Any, restaurant_id: str) -> list[RettyMenuPhotoCandidate]:
    out: list[RettyMenuPhotoCandidate] = []
    seen_ids: set[str] = set()
    seen_urls: set[str] = set()
    if not isinstance(items, list):
        return out
    for entry in items:
        if not isinstance(entry, dict):
            continue
        kind = str(entry.get("kind", "")).upper()
        if kind != "MENU":
            continue
        img = entry.get("image")
        if not isinstance(img, dict):
            continue
        url = str(img.get("url") or "").strip()
        pid = str(img.get("id") or "").strip()
        if not url or not pid:
            continue
        if not is_allowed_host(url, ALLOWED_IMAGE_HOSTS):
            continue
        if pid in seen_ids or url in seen_urls:
            continue
        seen_ids.add(pid)
        seen_urls.add(url)
        out.append(
            RettyMenuPhotoCandidate(
                restaurant_id=restaurant_id,
                photo_id=pid,
                url=url,
                kind="MENU",
                source=str(entry.get("source")) if entry.get("source") is not None else None,
            )
        )
    return out


def parse_retty_gallery_html(html_text: str, gallery_url: str) -> RettyGalleryParseResult:
    """Parse public Retty restaurant gallery HTML (`?kind=4`) and extract ONLY verified MENU photo URLs."""
    rid, area_code = extract_restaurant_id_from_gallery_url(gallery_url)
    m = NUXT_SCRIPT_RE.search(html_text or "")
    if not m:
        raise RettyParseError(f"Missing __NUXT_DATA__ script block for {gallery_url}")
    try:
        arr = json.loads(m.group(1))
    except Exception as exc:
        raise RettyParseError(f"Malformed __NUXT_DATA__ JSON for {gallery_url}: {exc}") from exc
    if not isinstance(arr, list) or not arr:
        raise RettyParseError(f"Empty or non-list __NUXT_DATA__ for {gallery_url}")

    target_menu_key = f"restaurant-photos-list-{rid}-menu"
    page_prefix = f"pc-restaurant-photos-{rid}-"

    menu_idx: int | None = None
    page_idx: int | None = None
    for elem in arr:
        if isinstance(elem, dict):
            if menu_idx is None and target_menu_key in elem and isinstance(elem[target_menu_key], int) and elem[target_menu_key] >= 0:
                menu_idx = elem[target_menu_key]
            for k, v in elem.items():
                if page_idx is None and isinstance(k, str) and k.startswith(page_prefix) and isinstance(v, int) and v >= 0:
                    page_idx = v

    candidates: list[RettyMenuPhotoCandidate] = []
    total_menu_count = 0
    if menu_idx is not None:
        menu_obj = resolve_devalue_index(arr, menu_idx)
        if isinstance(menu_obj, dict):
            candidates = _extract_menu_candidates_from_list(menu_obj.get("images"), rid)
            total_menu_count = int(menu_obj.get("totalCount") or len(candidates))

    rest_name = ""
    cuisine_tags: list[str] = []
    if page_idx is not None:
        try:
            pg = resolve_devalue_index(arr, page_idx, max_depth=16, max_nodes=35000)
            if isinstance(pg, dict):
                ent = pg.get("entity")
                if isinstance(ent, dict):
                    r_obj = ent.get("restaurant")
                    if isinstance(r_obj, dict):
                        found_id = str(r_obj.get("id") or "")
                        if found_id and found_id != rid:
                            raise RettyParseError(f"Restaurant ID mismatch: route={rid} vs payload={found_id}")
                        rest_name = str(r_obj.get("name") or "").strip()
                        for cat_key in ("categories", "subCategories", "genres", "category"):
                            cval = r_obj.get(cat_key)
                            if isinstance(cval, list):
                                for item in cval:
                                    if isinstance(item, dict) and item.get("name"):
                                        cuisine_tags.append(str(item["name"]).strip())
                                    elif isinstance(item, str) and item.strip():
                                        cuisine_tags.append(item.strip())
                            elif isinstance(cval, dict) and cval.get("name"):
                                cuisine_tags.append(str(cval["name"]).strip())
                            elif isinstance(cval, str) and cval.strip():
                                cuisine_tags.append(cval.strip())
                        for mkey in ("mainCategory", "primaryCategory"):
                            mval = r_obj.get(mkey)
                            if isinstance(mval, dict) and mval.get("name"):
                                cuisine_tags.append(str(mval["name"]).strip())
                            elif isinstance(mval, str) and mval.strip():
                                cuisine_tags.append(mval.strip())
                        if not candidates and isinstance(r_obj.get("photos"), list):
                            candidates = _extract_menu_candidates_from_list(r_obj.get("photos"), rid)
                            total_menu_count = len(candidates)
        except RettyParseError:
            raise
        except Exception:
            pass

    if menu_idx is None and not candidates:
        raise RettyParseError(f"Target menu key '{target_menu_key}' not found in __NUXT_DATA__")

    page_title = ""
    tm = re.search(r"<title>(.*?)</title>", html_text, re.S | re.I)
    if tm:
        page_title = html.unescape(tm.group(1)).strip()
        if not rest_name:
            rest_name = page_title.split("|")[0].split("-")[0].strip()

    # Discover other public restaurant paths & area paths from HTML
    rpaths = sorted({f"/area/{a}/{b}/{c}/{d}/" for a, b, c, d in RESTAURANT_PATH_RE.findall(html_text)})
    apaths = sorted({f"/area/{a}/{b}/{c}/" for a, b, c, _ in RESTAURANT_PATH_RE.findall(html_text)})
    public_url = f"https://retty.me/area/{area_code}/{rid}/"
    return RettyGalleryParseResult(
        restaurant_id=rid,
        restaurant_name=rest_name or f"retty_{rid}",
        area_code=area_code,
        gallery_url=gallery_url,
        public_url=public_url,
        total_menu_count=total_menu_count,
        candidates=tuple(candidates),
        discovered_restaurant_paths=tuple(rpaths),
        discovered_area_paths=tuple(apaths),
        cuisine_tags=tuple(dict.fromkeys(cuisine_tags)),
        page_title=page_title,
    )


def parse_retty_listing_links(html_text: str) -> tuple[list[str], list[str]]:
    """Extract public restaurant base URLs and pagination/sub-area URLs from an allowed Retty area page."""
    rest_urls = sorted({f"https://retty.me/area/{a}/{b}/{c}/{d}/" for a, b, c, d in RESTAURANT_PATH_RE.findall(html_text or "")})
    page_links = sorted(
        {
            f"https://retty.me{m.group(0)}"
            for m in re.finditer(r"/area/PRE\d+/ARE\d+/SUB\d+/(?:page-\d+/)?", html_text or "")
        }
        | {
            f"https://retty.me{m.group(0)}"
            for m in re.finditer(r"/area/PRE\d+/ARE\d+/(?:page-\d+/)?", html_text or "")
        }
    )
    return rest_urls, page_links


class _SafeNoAutoRedirect(urllib.request.HTTPRedirectHandler):
    """Disable automatic redirects so every hop can be host-allowlist and robots.txt revalidated."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class RettyHttpClient:
    """Polite public HTTP client with >=5s spacing, host allowlist, robots.txt guard, and 429/403 hard stop."""

    def __init__(
        self,
        *,
        delay_seconds: float = 5.0,
        timeout: float = 20.0,
        user_agent: str = USER_AGENT,
        fetch_fn: Callable[[str, bool], tuple[int, dict[str, str], bytes]] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        robots_txt_override: str | None = None,
    ) -> None:
        if delay_seconds < 5.0:
            raise ValueError(f"Retty pilot requires delay_seconds >= 5.0, got {delay_seconds}")
        self.delay_seconds = float(delay_seconds)
        self.timeout = float(timeout)
        self.user_agent = user_agent
        self._fetch_fn = fetch_fn
        self._sleep = sleep_fn
        self._last_req_ts = 0.0
        self._opener = urllib.request.build_opener(_SafeNoAutoRedirect())
        self.robots = urllib.robotparser.RobotFileParser()
        self.robots_loaded = False
        self.robots_status: int | None = None
        if robots_txt_override is not None:
            self.robots.parse(robots_txt_override.splitlines())
            self.robots_loaded = True
            self.robots_status = 200

    def _pace(self) -> None:
        now = time.monotonic()
        wait = self.delay_seconds - (now - self._last_req_ts)
        if self._last_req_ts > 0.0 and wait > 0:
            self._sleep(wait)
        self._last_req_ts = time.monotonic()

    def _raw_get(self, url: str, is_image: bool) -> tuple[int, dict[str, str], bytes]:
        if self._fetch_fn is not None:
            return self._fetch_fn(url, is_image)
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": self.user_agent,
                "Accept": "image/*,*/*;q=0.8" if is_image else "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "ja,en;q=0.8",
            },
        )
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                status = int(resp.status)
                headers = {k.lower(): v for k, v in resp.headers.items()}
                cl = headers.get("content-length")
                if cl and cl.isdigit() and int(cl) > MAX_IMAGE_BYTES:
                    raise ValueError(f"Content-Length {cl} exceeds {MAX_IMAGE_BYTES} byte limit")
                data = resp.read(MAX_IMAGE_BYTES + 1)
                if len(data) > MAX_IMAGE_BYTES:
                    raise ValueError(f"Response exceeded {MAX_IMAGE_BYTES} byte limit")
                return status, headers, data
        except urllib.error.HTTPError as exc:
            headers = {k.lower(): v for k, v in (exc.headers.items() if exc.headers else [])}
            return int(exc.code), headers, b""

    def ensure_robots(self) -> None:
        if self.robots_loaded:
            return
        self._pace()
        status, _, body = self._raw_get("https://retty.me/robots.txt", False)
        self.robots_status = status
        if status in (401, 403, 429):
            raise RettyBlockedError(f"robots.txt access blocked (HTTP {status})")
        if status != 200:
            raise RettyBlockedError(f"Unexpected robots.txt HTTP status {status}")
        self.robots.parse(body.decode("utf-8", errors="replace").splitlines())
        self.robots_loaded = True

    def can_fetch_page(self, url: str) -> bool:
        self.ensure_robots()
        if not is_allowed_host(url, ALLOWED_PAGE_HOSTS):
            return False
        if is_forbidden_route(url):
            return False
        return bool(self.robots.can_fetch(self.user_agent, url))

    def get(self, url: str, *, is_image: bool = False, max_redirects: int = 3) -> tuple[str, dict[str, str], bytes]:
        cur = url
        allowed = ALLOWED_IMAGE_HOSTS if is_image else ALLOWED_PAGE_HOSTS
        for _ in range(max_redirects + 1):
            if not is_allowed_host(cur, allowed):
                raise RettyBlockedError(f"Disallowed host or scheme: {cur}")
            if not is_image and not self.can_fetch_page(cur):
                raise RettyBlockedError(f"Blocked by robots.txt or restricted route policy: {cur}")

            last_exc: Exception | None = None
            status = 0
            headers: dict[str, str] = {}
            body = b""
            for attempt in range(3):
                self._pace()
                try:
                    status, headers, body = self._raw_get(cur, is_image)
                    last_exc = None
                    break
                except (TimeoutError, urllib.error.URLError, ConnectionError, OSError) as exc:
                    last_exc = exc
                    if attempt == 2:
                        raise
            if last_exc is not None:
                raise last_exc

            if status in (401, 403, 429):
                ra = headers.get("retry-after", "unknown")
                raise RettyBlockedError(f"Access blocked or rate limited (HTTP {status}, Retry-After={ra}) on {cur}")
            if status in (301, 302, 303, 307, 308):
                loc = headers.get("location")
                if not loc:
                    raise RettyBlockedError(f"Redirect HTTP {status} missing Location on {cur}")
                cur = urllib.parse.urljoin(cur, loc)
                continue
            if status != 200:
                raise RuntimeError(f"HTTP {status} fetching {cur}")
            if not is_image:
                low = body[:8192].decode("utf-8", errors="ignore").lower()
                if "captcha" in low or "verify you are human" in low or "cf-turnstile" in low:
                    raise RettyBlockedError(f"Anti-bot challenge detected on {cur}")
            return cur, headers, body
        raise RettyBlockedError(f"Too many redirects starting from {url}")


def load_prior_image_hashes(raw_root: Path) -> set[str]:
    """Load exact image SHA-256 hashes from prior Tabelog collections for cross-source SHA dedup."""
    hashes: set[str] = set()
    if not raw_root.is_dir():
        return hashes
    for mf in raw_root.glob("tabelog_*/manifest.json"):
        try:
            obj = json.loads(mf.read_text(encoding="utf-8"))
            for item in obj.get("items", obj.get("photos", [])):
                h = item.get("sha256") or item.get("image_sha256")
                if isinstance(h, str) and len(h) == 64:
                    hashes.add(h.lower())
        except Exception:
            continue
    return hashes


def build_retty_review_html(dataset_root: Path, manifest: dict[str, Any]) -> dict[str, int]:
    """Generate XSS-safe static review HTML + contact sheet under `dataset_root/review/index.html`."""
    rev_dir = dataset_root / "review"
    rev_dir.mkdir(parents=True, exist_ok=True)
    checked = broken = 0

    def _rel(p: Path) -> str:
        nonlocal checked, broken
        checked += 1
        if not p.is_file():
            broken += 1
        return os.path.relpath(str(p), str(rev_dir)).replace("\\", "/")

    # Contact sheet of accepted restaurant photos (capped at 100 tiles to stay within JPEG pixel limits)
    accepted_items = manifest.get("accepted_items", [])
    nonq_items = manifest.get("non_qualifying_items", [])
    accepted_restaurants_count = manifest.get(
        "accepted_restaurants",
        len({str(it.get("restaurant_id")) for it in accepted_items if it.get("restaurant_id") is not None}),
    )
    cs_path = rev_dir / "contact_sheet_accepted.jpg"
    if accepted_items:
        sheet_items = accepted_items[:100]
        cols = 5
        rows_n = max(1, (len(sheet_items) + cols - 1) // cols)
        cw, ch = 260, 320
        sheet = Image.new("RGB", (cols * cw + 20, rows_n * ch + 20), (245, 247, 250))
        dr = ImageDraw.Draw(sheet)
        for i, it in enumerate(sheet_items):
            r_i, c_i = divmod(i, cols)
            x0, y0 = 10 + c_i * cw, 10 + r_i * ch
            dr.rectangle([x0, y0, x0 + cw - 8, y0 + ch - 8], fill=(255, 255, 255), outline=(200, 206, 214))
            dr.text((x0 + 6, y0 + 4), f"[{i+1:02d}] {it['restaurant_id']} ({it['width']}x{it['height']})", fill=(20, 20, 20))
            img_p = dataset_root / it["image_rel"]
            if img_p.is_file():
                with Image.open(img_p) as im:
                    im = im.convert("RGB")
                    im.thumbnail((cw - 20, ch - 36), Image.Resampling.BICUBIC)
                    sheet.paste(im, (x0 + 6, y0 + 24))
        sheet.save(cs_path, quality=88)

    def _render_cards(items: list[dict[str, Any]], tag: str) -> str:
        cards = []
        for it in items:
            img_rel = _rel(dataset_root / it["image_rel"])
            crop_imgs = []
            for cr in (it.get("saved_crops") or [])[:8]:
                cp = dataset_root / cr["relpath"]
                c_url = _rel(cp)
                crop_imgs.append(
                    f"<img loading='lazy' src='{html.escape(c_url)}' title='{html.escape(cr['category'])} {cr['core_short_px']}px' class='cropthumb'/>"
                )
            cards.append(
                f"<div class='card {html.escape(tag)}'>"
                f"<div class='meta'><b>{html.escape(it['namespaced_id'])}</b> | {html.escape(it['restaurant_name'])} | "
                f"<span class='badge {html.escape(tag)}'>{html.escape(tag.upper())}</span></div>"
                f"<div class='sub'>Native: {it['width']}x{it['height']} (raw {it['raw_width']}x{it['raw_height']}, EXIF={it['exif_orientation']}) | "
                f"YOLO: acc={it['crop_counts'].get('accepted', 0)}, cu32={it['crop_counts'].get('closeup_32px', 0)}, bl={it['crop_counts'].get('borderline', 0)} | "
                f"Reason: {html.escape(it['decision_reason'])}</div>"
                f"<div class='sub'>Alts inspected: {it['candidates_inspected']} | "
                f"<a href='{html.escape(img_rel)}' target='_blank' rel='noopener'>Original photo</a> | "
                f"<a href='{html.escape(it['gallery_url'])}' target='_blank' rel='noopener'>Retty gallery</a> | "
                f"<a href='{html.escape(it['photo_url'])}' target='_blank' rel='noopener'>Source URL</a></div>"
                f"<div class='mainimg'><a href='{html.escape(img_rel)}' target='_blank' rel='noopener'><img loading='lazy' src='{html.escape(img_rel)}'/></a></div>"
                f"<div class='crops'>{''.join(crop_imgs) if crop_imgs else '<i>No accepted/borderline crops</i>'}</div>"
                f"</div>"
            )
        return "".join(cards)

    cs_html = ""
    if cs_path.is_file():
        cs_rel = _rel(cs_path)
        cs_html = f"<h2>Accepted Contact Sheet</h2><p><a href='{html.escape(cs_rel)}' target='_blank' rel='noopener'><img src='{html.escape(cs_rel)}' style='max-width:100%;border:1px solid #cbd5e1'/></a></p>"

    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/>
<title>Retty 20 Pilot — Raw Menu Photo Review (COLLECTION REVIEW ONLY)</title>
<style>
body{{font-family:system-ui,sans-serif;margin:18px;background:#f8fafc;color:#0f172a}}
.banner{{background:#fef3c7;border:2px solid #d97706;border-radius:8px;padding:12px 16px;margin-bottom:14px}}
.box{{background:#fff;border:1px solid #cbd5e1;border-radius:8px;padding:12px;margin-bottom:14px;font-size:13px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:12px}}
.card{{background:#fff;border:1px solid #cbd5e1;border-radius:8px;padding:10px;font-size:12px}}
.meta{{margin-bottom:4px}}
.sub{{color:#475569;margin-bottom:4px;word-break:break-all}}
.mainimg{{text-align:center;background:#f1f5f9;padding:6px;border-radius:4px;margin:6px 0}}
.mainimg img{{max-height:240px;max-width:100%}}
.crops{{display:flex;flex-wrap:wrap;gap:4px;margin-top:6px}}
.cropthumb{{max-height:46px;max-width:160px;border:1px solid #cbd5e1;background:#fff}}
.badge{{padding:2px 6px;border-radius:4px;font-size:11px;font-weight:600}}
.badge.accepted{{background:#dcfce7;color:#166534}}
.badge.non_qualifying{{background:#fee2e2;color:#991b1b}}
</style></head><body>
<div class="banner">
  <b>COLLECTION REVIEW ONLY — NO VLM LABELS, NO TRAINING, NO LICENSE ESTABLISHED</b><br/>
  Retty public MENU-tab photos (`kind=MENU`, `license=not_established`, `reviewed=False`, `text=None`). Inspect raw quality before any further action.
</div>
<div class="box">
  <b>Status:</b> {html.escape(str(manifest.get('status')))} |
  <b>Accepted Restaurants:</b> {accepted_restaurants_count} / {manifest.get('target_restaurants')} |
  <b>Accepted Photos:</b> {len(accepted_items)} |
  <b>Min Photos/Restaurant:</b> {manifest.get('min_photos_per_restaurant', 1)} |
  <b>Non-Qualifying Visited:</b> {len(nonq_items)} |
  <b>Attempted Restaurants:</b> {manifest.get('attempted_restaurants')} |
  <b>Blocked Error:</b> {html.escape(str(manifest.get('blocked_error')))} |
  <b>YOLO V5 SHA:</b> <code>{html.escape(str(manifest.get('detector_sha256', ''))[:16])}...</code> |
  <b>Relative Links Verified:</b> {checked - broken}/{checked} (broken={broken})
</div>
{cs_html}
<h2>1. YOLO-Quality Accepted Photos ({len(accepted_items)} across {accepted_restaurants_count} restaurants)</h2>
<div class="grid">{_render_cards(accepted_items, 'accepted')}</div>
<h2>2. Non-Qualifying Visited Restaurants ({len(nonq_items)})</h2>
<div class="grid">{_render_cards(nonq_items, 'non_qualifying')}</div>
</body></html>"""
    (rev_dir / "index.html").write_text(doc, encoding="utf-8")
    return {"checked_links": checked, "broken_links": broken}


def _count_accepted_restaurants(items: Sequence[dict[str, Any]]) -> int:
    return len({str(it["restaurant_id"]) for it in items if it.get("restaurant_id") is not None})


def run_retty_pilot(
    *,
    dataset_root: Path,
    exp_root: Path,
    target: int = 20,
    seed_gallery_url: str = DEFAULT_SEED_GALLERY_URL,
    area_seeds: Sequence[str] = DEFAULT_AREA_SEEDS,
    delay_seconds: float = 5.0,
    max_restaurants: int = 100,
    max_discovery_pages: int = 40,
    max_candidates_per_restaurant: int = DEFAULT_MAX_CANDIDATES_PER_RESTAURANT,
    min_photos_per_restaurant: int = DEFAULT_MIN_PHOTOS_PER_RESTAURANT,
    max_photos_per_restaurant: int | None = None,
    http_client: RettyHttpClient | None = None,
    evaluator: YoloMenuQualityEvaluator | None = None,
    prior_raw_root: Path | None = None,
    import_pilot_manifest: Path | None = None,
    exclude_manifests: Sequence[Path] = (),
    allowed_prefectures: Sequence[str] | None = None,
    exclude_foreign_cuisine: bool = False,
    skip_yolo_quality: bool = False,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    import shutil
    if min_photos_per_restaurant < 1:
        raise ValueError(f"min_photos_per_restaurant must be >= 1, got {min_photos_per_restaurant}")
    photo_cap = min_photos_per_restaurant if max_photos_per_restaurant is None else int(max_photos_per_restaurant)
    if photo_cap < min_photos_per_restaurant:
        raise ValueError(
            f"max_photos_per_restaurant ({photo_cap}) must be >= min_photos_per_restaurant ({min_photos_per_restaurant})"
        )
    effective_max_candidates = max(int(max_candidates_per_restaurant), photo_cap)
    allowed_pref_set = {p.strip().upper() for p in (allowed_prefectures or ()) if p.strip()}

    def _pref_allowed(url_or_path: str) -> bool:
        if not allowed_pref_set:
            return True
        m_p = re.search(r"/area/(PRE\d+)/", url_or_path)
        return bool(m_p and m_p.group(1).upper() in allowed_pref_set)

    dataset_root = dataset_root.resolve()
    exp_root = exp_root.resolve()
    (dataset_root / "accepted").mkdir(parents=True, exist_ok=True)
    if not skip_yolo_quality:
        (dataset_root / "non_qualifying").mkdir(parents=True, exist_ok=True)
        (dataset_root / "crops/accepted").mkdir(parents=True, exist_ok=True)
        (dataset_root / "crops/borderline").mkdir(parents=True, exist_ok=True)
    exp_root.mkdir(parents=True, exist_ok=True)

    client = http_client or RettyHttpClient(delay_seconds=delay_seconds)
    yolo = None if skip_yolo_quality else (evaluator or YoloMenuQualityEvaluator(weights_path=DEFAULT_YOLO_WEIGHTS, confidence=0.35, imgsz=1024))
    prior_hashes = load_prior_image_hashes(prior_raw_root) if prior_raw_root else set()
    excluded_rids: set[str] = set()
    for em in exclude_manifests:
        emp = Path(em)
        if not emp.is_file():
            continue
        edata = json.loads(emp.read_text(encoding="utf-8"))
        for it in edata.get("accepted_items", []):
            if it.get("restaurant_id") is not None:
                excluded_rids.add(str(it["restaurant_id"]))
            if it.get("sha256"):
                prior_hashes.add(str(it["sha256"]))
        for it in edata.get("non_qualifying_items", []):
            if it.get("restaurant_id") is not None:
                excluded_rids.add(str(it["restaurant_id"]))
            if it.get("sha256"):
                prior_hashes.add(str(it["sha256"]))
        for rid in edata.get("visited_restaurant_ids", []):
            excluded_rids.add(str(rid))
        # Also check sibling crawler_state.json for any visited restaurant IDs
        sib_state = emp.parent / "crawler_state.json"
        if sib_state.is_file():
            try:
                sdata = json.loads(sib_state.read_text(encoding="utf-8"))
                for rid in sdata.get("visited_restaurant_ids", []):
                    excluded_rids.add(str(rid))
            except Exception:
                pass

    state_path = dataset_root / "crawler_state.json"
    status_path = exp_root / "progress_status.json"
    reject_log = dataset_root / "rejected_candidates.jsonl"

    # Resume cleanly if prior state exists
    if state_path.is_file():
        st = json.loads(state_path.read_text(encoding="utf-8"))
    else:
        imported_items: list[dict[str, Any]] = []
        imported_rids: list[str] = []
        imported_shas: list[str] = []
        if import_pilot_manifest is not None and import_pilot_manifest.is_file():
            pmf = json.loads(import_pilot_manifest.read_text(encoding="utf-8"))
            p_root = import_pilot_manifest.resolve().parent
            for pit in pmf.get("accepted_items", []):
                src_img = p_root / pit["image_rel"]
                dst_img = dataset_root / pit["image_rel"]
                dst_img.parent.mkdir(parents=True, exist_ok=True)
                if not dst_img.is_file():
                    shutil.copy2(src_img, dst_img)
                assert hashlib.sha256(dst_img.read_bytes()).hexdigest() == pit["sha256"], f"Pilot SHA mismatch: {pit['image_rel']}"
                for cr in pit.get("saved_crops", []):
                    sc = p_root / cr["relpath"]
                    dc = dataset_root / cr["relpath"]
                    dc.parent.mkdir(parents=True, exist_ok=True)
                    if sc.is_file() and not dc.is_file():
                        shutil.copy2(sc, dc)
                rec = {**pit, "origin_batch": p_root.name, "imported_from_pilot": True}
                write_json_atomic(dataset_root / f"accepted/retty_{pit['restaurant_id']}_{pit['photo_id']}.json", rec)
                imported_items.append(rec)
                imported_rids.append(str(pit["restaurant_id"]))
                imported_shas.append(str(pit["sha256"]))
            # Exclude non-qualifying pilot restaurant IDs from re-visiting, without counting them in accepted
            for npit in pmf.get("non_qualifying_items", []):
                imported_rids.append(str(npit["restaurant_id"]))

        st = {
            "accepted_items": imported_items,
            "non_qualifying_items": [],
            "visited_restaurant_ids": sorted(set(imported_rids)),
            "visited_discovery_urls": [],
            "restaurant_queue": [] if imported_items else [seed_gallery_url],
            "discovery_queue": list(area_seeds),
            "seen_image_sha256": sorted(set(imported_shas)),
            "imported_pilot_count": len(imported_items),
            "attempted_restaurants": 0,
            "discovery_pages_fetched": 0,
            "skip_reasons": {},
            "blocked_error": None,
            "status": "running",
        }

    seen_rids = set(st["visited_restaurant_ids"]) | excluded_rids
    seen_disc = set(st["visited_discovery_urls"])
    seen_shas = set(st["seen_image_sha256"]) | prior_hashes
    rest_queue: list[str] = [u for u in st["restaurant_queue"] if not (RESTAURANT_PATH_RE.search(u) and RESTAURANT_PATH_RE.search(u).group(4) in seen_rids)]
    disc_queue: list[str] = list(st["discovery_queue"])

    def _save_state(status_val: str, blocked_err: str | None = None) -> dict[str, Any]:
        st["visited_restaurant_ids"] = sorted(seen_rids)
        st["visited_discovery_urls"] = sorted(seen_disc)
        st["seen_image_sha256"] = sorted(seen_shas - prior_hashes)
        st["restaurant_queue"] = rest_queue
        st["discovery_queue"] = disc_queue
        st["status"] = status_val
        st["blocked_error"] = blocked_err
        st["updated_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        write_json_atomic(state_path, st)
        prog = {
            "updated_at_utc": st["updated_at_utc"],
            "status": status_val,
            "target_restaurants": target,
            "accepted_restaurants": _count_accepted_restaurants(st["accepted_items"]),
            "accepted_photos": len(st["accepted_items"]),
            "min_photos_per_restaurant": min_photos_per_restaurant,
            "max_photos_per_restaurant": photo_cap,
            "non_qualifying_restaurants": len(st["non_qualifying_items"]),
            "attempted_restaurants": st["attempted_restaurants"],
            "discovery_pages_fetched": st["discovery_pages_fetched"],
            "skip_reasons": st["skip_reasons"],
            "blocked_error": blocked_err,
            "robots_status": client.robots_status,
        }
        write_json_atomic(status_path, prog)
        if on_progress is not None:
            on_progress(prog)
        return prog

    try:
        client.ensure_robots()
        while _count_accepted_restaurants(st["accepted_items"]) < target and st["attempted_restaurants"] < max_restaurants:
            # Refill restaurant queue from allowed area discovery pages if needed
            while not rest_queue and disc_queue and st["discovery_pages_fetched"] < max_discovery_pages:
                d_url = disc_queue.pop(0)
                if d_url in seen_disc:
                    continue
                seen_disc.add(d_url)
                if not client.can_fetch_page(d_url):
                    st["skip_reasons"]["robots_disallowed_discovery"] = st["skip_reasons"].get("robots_disallowed_discovery", 0) + 1
                    continue
                try:
                    _, _, body = client.get(d_url, is_image=False)
                except RettyBlockedError:
                    raise
                except Exception as exc:
                    rk = f"discovery_fetch_error:{type(exc).__name__}"
                    st["skip_reasons"][rk] = st["skip_reasons"].get(rk, 0) + 1
                    append_jsonl(reject_log, [{"discovery_url": d_url, "reason": rk, "detail": str(exc)}])
                    _save_state("running")
                    continue
                st["discovery_pages_fetched"] += 1
                r_urls, p_urls = parse_retty_listing_links(body.decode("utf-8", errors="replace"))
                for ru in r_urls:
                    if not _pref_allowed(ru):
                        continue
                    m_r = RESTAURANT_PATH_RE.search(ru)
                    if m_r and m_r.group(4) not in seen_rids:
                        g_url = ru.rstrip("/") + "/photos/?kind=4"
                        if g_url not in rest_queue:
                            rest_queue.append(g_url)
                for pu in p_urls:
                    if not _pref_allowed(pu):
                        continue
                    if pu not in seen_disc and pu not in disc_queue:
                        disc_queue.append(pu)
                _save_state("running")

            if not rest_queue:
                break

            gallery_url = rest_queue.pop(0)
            try:
                rid, _ = extract_restaurant_id_from_gallery_url(gallery_url)
            except RettyParseError:
                continue
            if rid in seen_rids:
                continue
            seen_rids.add(rid)
            st["attempted_restaurants"] += 1

            try:
                final_url, _, html_bytes = client.get(gallery_url, is_image=False)
                parsed = parse_retty_gallery_html(html_bytes.decode("utf-8", errors="replace"), final_url)
            except RettyBlockedError:
                raise
            except Exception as exc:
                reason = f"gallery_fetch_or_parse_error:{type(exc).__name__}"
                st["skip_reasons"][reason] = st["skip_reasons"].get(reason, 0) + 1
                append_jsonl(reject_log, [{"restaurant_id": rid, "gallery_url": gallery_url, "reason": reason, "detail": str(exc)}])
                _save_state("running")
                continue

            # Enqueue any newly discovered related restaurants/areas (respecting allowed_prefectures)
            for rp in parsed.discovered_restaurant_paths:
                if not _pref_allowed(rp):
                    continue
                m_r = RESTAURANT_PATH_RE.search(rp)
                if m_r and m_r.group(4) not in seen_rids:
                    gu = f"https://retty.me{rp.rstrip('/')}/photos/?kind=4"
                    if gu not in rest_queue:
                        rest_queue.append(gu)
            for ap in parsed.discovered_area_paths:
                if not _pref_allowed(ap):
                    continue
                au = f"https://retty.me{ap}"
                if au not in seen_disc and au not in disc_queue:
                    disc_queue.append(au)

            if exclude_foreign_cuisine:
                matched_kw = detect_foreign_cuisine(
                    parsed.restaurant_name,
                    parsed.cuisine_tags,
                    parsed.page_title,
                )
                if matched_kw is not None:
                    st["skip_reasons"]["foreign_cuisine_excluded"] = st["skip_reasons"].get("foreign_cuisine_excluded", 0) + 1
                    append_jsonl(
                        reject_log,
                        [
                            {
                                "restaurant_id": rid,
                                "restaurant_name": parsed.restaurant_name,
                                "cuisine_tags": list(parsed.cuisine_tags),
                                "matched_keyword": matched_kw,
                                "gallery_url": gallery_url,
                                "reason": "foreign_cuisine_excluded",
                            }
                        ],
                    )
                    _save_state("running")
                    continue

            if not parsed.candidates:
                st["skip_reasons"]["no_menu_photos"] = st["skip_reasons"].get("no_menu_photos", 0) + 1
                append_jsonl(reject_log, [{"restaurant_id": rid, "gallery_url": gallery_url, "reason": "no_menu_photos"}])
                _save_state("running")
                continue

            if len(parsed.candidates) < min_photos_per_restaurant:
                st["skip_reasons"]["fewer_than_min_menu_photos"] = st["skip_reasons"].get("fewer_than_min_menu_photos", 0) + 1
                append_jsonl(
                    reject_log,
                    [
                        {
                            "restaurant_id": rid,
                            "gallery_url": gallery_url,
                            "reason": "fewer_than_min_menu_photos",
                            "total_menu_candidates": len(parsed.candidates),
                            "min_photos_per_restaurant": min_photos_per_restaurant,
                            "qualified_count": 0,
                            "stage": "gallery_prefilter",
                        }
                    ],
                )
                _save_state("running")
                continue

            best_nonq: tuple[int, dict[str, Any], bytes, list[tuple[str, str, Image.Image]]] | None = None
            restaurant_accepted: list[tuple[dict[str, Any], bytes, list[tuple[str, str, Image.Image]], dict[str, Any]]] = []
            restaurant_seen_shas: set[str] = set()
            inspected = 0
            candidate_slice = parsed.candidates[:effective_max_candidates]

            for idx_c, cand in enumerate(candidate_slice):
                remaining_candidates = len(candidate_slice) - idx_c
                if len(restaurant_accepted) + remaining_candidates < min_photos_per_restaurant:
                    break
                inspected += 1
                try:
                    _, img_headers, blob = client.get(cand.url, is_image=True)
                except RettyBlockedError:
                    raise
                except Exception as exc:
                    append_jsonl(reject_log, [{"restaurant_id": rid, "photo_id": cand.photo_id, "url": cand.url, "reason": f"img_fetch:{type(exc).__name__}"}])
                    continue

                ctype = img_headers.get("content-type", "").lower()
                if ctype and not ctype.startswith("image/"):
                    append_jsonl(reject_log, [{"restaurant_id": rid, "photo_id": cand.photo_id, "reason": f"bad_mime:{ctype}"}])
                    continue
                sha = hashlib.sha256(blob).hexdigest()
                if sha in seen_shas or sha in restaurant_seen_shas:
                    st["skip_reasons"]["duplicate_image_sha"] = st["skip_reasons"].get("duplicate_image_sha", 0) + 1
                    append_jsonl(reject_log, [{"restaurant_id": rid, "photo_id": cand.photo_id, "sha256": sha, "reason": "duplicate_image_sha"}])
                    continue
                try:
                    rgb, im_meta = load_exif_transposed_rgb(blob)
                except Exception as exc:
                    append_jsonl(reject_log, [{"restaurant_id": rid, "photo_id": cand.photo_id, "reason": f"decode_error:{type(exc).__name__}"}])
                    continue
                if min(im_meta["width"], im_meta["height"]) < MIN_NATIVE_SIDE_PX:
                    append_jsonl(reject_log, [{"restaurant_id": rid, "photo_id": cand.photo_id, "width": im_meta["width"], "height": im_meta["height"], "reason": "below_min_native_256px"}])
                    continue

                if skip_yolo_quality or yolo is None:
                    q = {
                        "photo_accepted": True,
                        "decision_reason": "skip_yolo_ppv6_downstream",
                        "counts": {"accepted": 0, "borderline": 0},
                        "crop_records": [],
                        "crop_images": {},
                    }
                    det_sha = None
                    det_pol = {"mode": "skip_yolo_ppv6_downstream"}
                else:
                    dets = yolo.detect_rgb(rgb)
                    q = evaluate_photo_quality(rgb, dets, rectify_crops=True)
                    det_sha = yolo.weights_sha256
                    det_pol = yolo.policy_dict()
                ns_id = f"retty/{rid}/{cand.photo_id}"

                crop_payload: list[tuple[str, str, Image.Image]] = []
                for cr in q["crop_records"]:
                    cid = cr["crop_id"]
                    if cid in q["crop_images"] and cr["category"] in ("accepted", "borderline"):
                        crop_payload.append((cid, cr["category"], q["crop_images"][cid]))

                rec = {
                    "provider": "retty",
                    "namespaced_id": ns_id,
                    "restaurant_id": rid,
                    "restaurant_name": parsed.restaurant_name,
                    "cuisine_tags": list(parsed.cuisine_tags),
                    "area_code": parsed.area_code,
                    "public_url": parsed.public_url,
                    "gallery_url": parsed.gallery_url,
                    "photo_id": cand.photo_id,
                    "photo_url": cand.url,
                    "photo_kind": "MENU",
                    "collected_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "sha256": sha,
                    "bytes": len(blob),
                    **im_meta,
                    "detector_sha256": det_sha,
                    "detector_policy": det_pol,
                    "photo_accepted": bool(q["photo_accepted"]),
                    "decision_reason": q["decision_reason"],
                    "crop_counts": q["counts"],
                    "candidates_inspected": inspected,
                    "total_menu_candidates": len(parsed.candidates),
                    "cross_provider_venue_dedup": "unknown_id_namespace_only_sha_checked",
                    "reviewed": False,
                    "text": None,
                    "annotations": [],
                    "transcription_verified": False,
                    "license": "not_established",
                }

                if q["photo_accepted"]:
                    restaurant_seen_shas.add(sha)
                    restaurant_accepted.append((rec, blob, crop_payload, q))
                    if len(restaurant_accepted) >= photo_cap:
                        break
                else:
                    score = q["counts"]["accepted"] * 10 + q["counts"]["borderline"]
                    if best_nonq is None or score > best_nonq[0]:
                        best_nonq = (score, rec, blob, crop_payload)

            if len(restaurant_accepted) >= min_photos_per_restaurant:
                for rec, blob, crop_payload, q in restaurant_accepted:
                    sha = rec["sha256"]
                    seen_shas.add(sha)
                    ext = ".png" if (rec["format"] or "").upper() == "PNG" else ".jpg"
                    img_rel = f"accepted/retty_{rid}_{rec['photo_id']}{ext}"
                    (dataset_root / img_rel).write_bytes(blob)
                    saved_crops = []
                    for cid, cat, cim in crop_payload:
                        crel = f"crops/{cat}/retty_{rid}_{rec['photo_id']}__{cid}.png"
                        cim.save(dataset_root / crel)
                        cmeta = next(x for x in q["crop_records"] if x["crop_id"] == cid)
                        saved_crops.append({"crop_id": cid, "category": cat, "core_short_px": cmeta["core_short_px"], "relpath": crel})
                    rec["image_rel"] = img_rel
                    rec["saved_crops"] = saved_crops
                    rec["candidates_inspected"] = inspected
                    rec["restaurant_accepted_photo_count"] = len(restaurant_accepted)
                    write_json_atomic(dataset_root / f"accepted/retty_{rid}_{rec['photo_id']}.json", rec)
                    st["accepted_items"].append(rec)
            elif len(restaurant_accepted) > 0:
                st["skip_reasons"]["fewer_than_min_menu_photos"] = st["skip_reasons"].get("fewer_than_min_menu_photos", 0) + 1
                append_jsonl(
                    reject_log,
                    [
                        {
                            "restaurant_id": rid,
                            "gallery_url": gallery_url,
                            "reason": "fewer_than_min_menu_photos",
                            "qualified_count": len(restaurant_accepted),
                            "min_photos_per_restaurant": min_photos_per_restaurant,
                            "total_menu_candidates": len(parsed.candidates),
                            "candidates_inspected": inspected,
                            "stage": "post_quality_filter",
                        }
                    ],
                )
            else:
                if best_nonq is not None:
                    _, nrec, nblob, ncrops = best_nonq
                    seen_shas.add(nrec["sha256"])
                    ext = ".png" if (nrec["format"] or "").upper() == "PNG" else ".jpg"
                    img_rel = f"non_qualifying/retty_{rid}_{nrec['photo_id']}{ext}"
                    (dataset_root / img_rel).write_bytes(nblob)
                    saved_crops = []
                    for cid, cat, cim in ncrops:
                        crel = f"crops/{cat}/retty_{rid}_{nrec['photo_id']}__{cid}.png"
                        cim.save(dataset_root / crel)
                        saved_crops.append({"crop_id": cid, "category": cat, "core_short_px": 0.0, "relpath": crel})
                    nrec["image_rel"] = img_rel
                    nrec["saved_crops"] = saved_crops
                    nrec["candidates_inspected"] = inspected
                    write_json_atomic(dataset_root / f"non_qualifying/retty_{rid}_{nrec['photo_id']}.json", nrec)
                    st["non_qualifying_items"].append(nrec)
                    r_key = nrec["decision_reason"]
                    st["skip_reasons"][r_key] = st["skip_reasons"].get(r_key, 0) + 1
                else:
                    st["skip_reasons"]["all_candidates_failed_download_or_size"] = st["skip_reasons"].get("all_candidates_failed_download_or_size", 0) + 1
            _save_state("running")

        final_status = "completed" if _count_accepted_restaurants(st["accepted_items"]) >= target else "partial"
        _save_state(final_status, None)
    except RettyBlockedError as exc:
        _save_state("blocked", str(exc))

    accepted_restaurants_count = _count_accepted_restaurants(st["accepted_items"])
    manifest = {
        "provider": "retty",
        "status": st["status"],
        "blocked_error": st["blocked_error"],
        "target_restaurants": target,
        "accepted_restaurants": accepted_restaurants_count,
        "accepted_photos": len(st["accepted_items"]),
        "min_photos_per_restaurant": min_photos_per_restaurant,
        "max_photos_per_restaurant": photo_cap,
        "max_candidates_per_restaurant": effective_max_candidates,
        "non_qualifying_restaurants": len(st["non_qualifying_items"]),
        "attempted_restaurants": st["attempted_restaurants"],
        "discovery_pages_fetched": st["discovery_pages_fetched"],
        "robots_status": client.robots_status,
        "detector_sha256": yolo.weights_sha256 if yolo is not None else None,
        "skip_reasons": st["skip_reasons"],
        "license": "not_established",
        "accepted_items": st["accepted_items"],
        "non_qualifying_items": st["non_qualifying_items"],
    }
    link_audit = build_retty_review_html(dataset_root, manifest)
    manifest["review_link_audit"] = link_audit
    write_json_atomic(dataset_root / "manifest.json", manifest)
    return manifest
