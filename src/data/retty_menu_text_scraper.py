"""Polite Retty restaurant menu text scraper (Course title, sector title, menu item only; zero images).

Reuses `RettyHttpClient` and bounded `__NUXT_DATA__` devalue resolution from `src/data/retty_collection.py`:
- Enforces `robots.txt`, allowlisted public hosts (`retty.me`, `www.retty.me`), `>=5.0s` polite spacing,
  redirect revalidation, and immediate stop on HTTP 401/403/429 without retries.
- Extracts ONLY:
  1. `course_title` (from `rettyCourses.normalCourses`, `allianceCourses`, `page.restaurant.courses`)
  2. `sector_title` (from `menu.*Groups[].title` and inline header-prefixed items)
  3. `menu_item` (from `menu.*Groups[].items` / `menu.{dinner,lunch,drink}` / `takeoutMenus.menus`)
- Evaluates novelty against the existing lexicon (lexicon JSON.gz + SQLite menu_dictionary) plus
  prior scraped batches, counting any unseen term or unseen substring as new.
- Processes in steps of `batch_size=20` restaurants with menu terms, stopping when
  `total_restaurants_with_menus >= max_restaurants` (default 1000) or `batch_new_ratio < min_new_ratio` (default 0.10).
"""
from __future__ import annotations

import gzip
import json
import random
import re
import sqlite3
import time
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from src.data.retty_collection import (
    DEFAULT_AREA_SEEDS,
    NUXT_SCRIPT_RE,
    RESTAURANT_PATH_RE,
    RettyBlockedError,
    RettyHttpClient,
    RettyParseError,
    parse_retty_listing_links,
    resolve_devalue_index,
)

MENU_ROUTE_RE = re.compile(r"^/area/(PRE\d+)/(ARE\d+)/(SUB\d+)/(\d+)/menu/?$")
HEADER_PREFIX_RE = re.compile(r"^[◆◇■□●○★☆▼▲◎【≪《〈『「]+")
LEADING_DECOR_RE = re.compile(r"^[\s・･•◆◇■□●○★☆▼▲◎※\-－ー〜~]+")
TRAILING_DECOR_RE = re.compile(r"[\s・･•◆◇■□●○★☆▼▲◎※]+$")
SUBSTRING_SPLIT_RE = re.compile(r"(?:\s*/\s*|\s*／\s*|\s*、\s*|\s*,\s*|\s+・\s+|\s*＋\s*|\s*\+\s*|\s*＆\s*|\s*&\s*|\s{2,})")
PRICE_ONLY_RE = re.compile(r"^[¥￥]?\s*[\d,.\-~〜～円税込抜]+$")
JP_OR_ALPHA_RE = re.compile(r"[ぁ-んァ-ヶ一-龥々ヶa-zA-Z]")

DEFAULT_LEXICON_JSON_GZ = Path("data/processed/lexicon/lexicon_index_v5_20261203.json.gz")
DEFAULT_LEXICON_DB = Path("data/processed/lexicon/culinary_menu_v5_20261203.db")


@dataclass(frozen=True)
class ExtractedTerm:
    kind: str  # "course_title" | "sector_title" | "menu_item"
    raw: str
    clean: str
    tab: str = ""


@dataclass(frozen=True)
class RettyMenuParseResult:
    restaurant_id: str
    restaurant_name: str
    area_code: str
    menu_url: str
    categories: tuple[str, ...]
    terms: tuple[ExtractedTerm, ...]
    discovered_restaurant_paths: tuple[str, ...]
    discovered_area_paths: tuple[str, ...]


def clean_menu_term(text: str) -> str:
    """Normalize a Japanese menu term for deduplication and lexicon comparison."""
    s = unicodedata.normalize("NFKC", str(text or ""))
    s = re.sub(r"[\r\n\t]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = LEADING_DECOR_RE.sub("", s).strip()
    s = TRAILING_DECOR_RE.sub("", s).strip()
    # Strip balanced outer brackets only if they wrap the entire title (e.g. 【コース】)
    for lo, hi in (("【", "】"), ("《", "》"), ("≪", "≫"), ("『", "』"), ("「", "」")):
        if s.startswith(lo) and s.endswith(hi) and s.count(lo) == 1 and s.count(hi) == 1:
            inner = s[1:-1].strip()
            if inner:
                s = inner
    return s


def extract_substrings(clean_term: str) -> list[str]:
    """Split a compound menu string into meaningful candidate substrings."""
    parts = [clean_menu_term(p) for p in SUBSTRING_SPLIT_RE.split(clean_term)]
    out: list[str] = []
    seen: set[str] = set()
    for p in parts:
        if len(p) < 2 or PRICE_ONLY_RE.match(p) or not JP_OR_ALPHA_RE.search(p):
            continue
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def is_term_new(clean_term: str, known_terms: set[str]) -> tuple[bool, list[str]]:
    """Return (is_new, unseen_substrings). Any unseen full term OR unseen substring counts as new."""
    if not clean_term or PRICE_ONLY_RE.match(clean_term) or not JP_OR_ALPHA_RE.search(clean_term):
        return False, []
    subs = extract_substrings(clean_term)
    unseen_subs = [s for s in subs if s not in known_terms]
    if clean_term not in known_terms:
        return True, unseen_subs if unseen_subs else [clean_term]
    if unseen_subs:
        return True, unseen_subs
    return False, []


def load_existing_lexicon_terms(
    lexicon_json_gz: Path = DEFAULT_LEXICON_JSON_GZ,
    lexicon_db: Path = DEFAULT_LEXICON_DB,
) -> set[str]:
    """Load all known canonical terms & aliases from existing lexicon JSON.gz and SQLite DB."""
    known: set[str] = set()
    if lexicon_json_gz.exists():
        with gzip.open(lexicon_json_gz, "rt", encoding="utf-8") as f:
            payload = json.load(f)
        entries = payload.get("entries") or []
        for e in entries:
            if not isinstance(e, dict):
                continue
            for key in ("canonical_term", "display_term"):
                c = clean_menu_term(str(e.get(key) or ""))
                if c:
                    known.add(c)
            for alias in e.get("aliases") or []:
                c = clean_menu_term(str(alias or ""))
                if c:
                    known.add(c)
    if lexicon_db.exists():
        con = sqlite3.connect(lexicon_db)
        try:
            for (jp,) in con.execute("SELECT canonical_jp FROM menu_dictionary"):
                c = clean_menu_term(str(jp or ""))
                if c:
                    known.add(c)
        finally:
            con.close()
    return known


def _normalize_restaurant_path(path: str) -> str | None:
    m = RESTAURANT_PATH_RE.search(path or "")
    if not m:
        return None
    return f"/area/{m.group(1)}/{m.group(2)}/{m.group(3)}/{m.group(4)}/"


def collect_seed_restaurant_paths(raw_root: Path, extra_paths: Sequence[str] = ()) -> list[str]:
    """Harvest unique Retty restaurant paths already discovered in data/raw/ plus any extra seed URLs."""
    found: set[str] = set()
    for p in extra_paths:
        norm = _normalize_restaurant_path(p)
        if norm:
            found.add(norm)
    if raw_root.exists():
        for fp in raw_root.rglob("*.json"):
            if "retty" not in str(fp).lower():
                continue
            try:
                txt = fp.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for m in RESTAURANT_PATH_RE.finditer(txt):
                found.add(f"/area/{m.group(1)}/{m.group(2)}/{m.group(3)}/{m.group(4)}/")
    return sorted(found)


def parse_retty_menu_html(html_text: str, menu_url: str) -> RettyMenuParseResult:
    """Parse a public Retty `/menu/` HTML page and extract Course title, sector title, and menu item."""
    parsed_url = re.sub(r"#.*$", "", menu_url)
    path_only = re.sub(r"^https?://[^/]+", "", parsed_url)
    m_route = MENU_ROUTE_RE.match(path_only)
    if not m_route:
        raise RettyParseError(f"Invalid Retty menu URL route: {menu_url}")
    area_code = f"{m_route.group(1)}/{m_route.group(2)}/{m_route.group(3)}"
    rid = m_route.group(4)

    m_nuxt = NUXT_SCRIPT_RE.search(html_text or "")
    if not m_nuxt:
        raise RettyParseError(f"Missing __NUXT_DATA__ block for {menu_url}")
    try:
        arr = json.loads(m_nuxt.group(1))
    except Exception as exc:
        raise RettyParseError(f"Malformed __NUXT_DATA__ JSON for {menu_url}: {exc}") from exc
    if not isinstance(arr, list) or not arr:
        raise RettyParseError(f"Empty __NUXT_DATA__ list for {menu_url}")

    page_prefix = f"pc-restaurant-menu-{rid}-"
    page_idx: int | None = None
    for elem in arr:
        if isinstance(elem, dict):
            for k, v in elem.items():
                if isinstance(k, str) and k.startswith(page_prefix) and isinstance(v, int) and v >= 0:
                    page_idx = v
                    break
            if page_idx is not None:
                break

    if page_idx is None:
        # Fallback: resolve root index 0 and locate any matching key under data
        root = resolve_devalue_index(arr, 0, max_depth=18, max_nodes=50000)
        page_obj: Any = None
        if isinstance(root, dict) and isinstance(root.get("data"), dict):
            for k, v in root["data"].items():
                if isinstance(k, str) and f"-{rid}-" in k:
                    page_obj = v
                    break
        if not isinstance(page_obj, dict):
            raise RettyParseError(f"Could not find menu payload for restaurant {rid} in {menu_url}")
    else:
        page_obj = resolve_devalue_index(arr, page_idx, max_depth=20, max_nodes=55000)
        if not isinstance(page_obj, dict):
            raise RettyParseError(f"Resolved menu payload is not a dict for {menu_url}")

    ent = page_obj.get("entity")
    rest = ent.get("restaurant") if isinstance(ent, dict) else None
    if not isinstance(rest, dict):
        raise RettyParseError(f"Missing entity.restaurant in {menu_url}")

    found_id = str(rest.get("id") or "")
    if found_id and found_id != rid:
        raise RettyParseError(f"Restaurant ID mismatch: route={rid} vs payload={found_id}")
    rest_name = str(rest.get("name") or "").strip()

    cats: list[str] = []
    acp = rest.get("acpParams")
    if isinstance(acp, dict):
        for c in acp.get("categories") or []:
            if isinstance(c, dict) and c.get("name"):
                name = str(c["name"]).strip()
                if name and name not in cats:
                    cats.append(name)

    terms: list[ExtractedTerm] = []
    seen_pairs: set[tuple[str, str]] = set()

    def _add(kind: str, raw_val: Any, tab: str = "") -> None:
        raw_s = str(raw_val or "").strip()
        if not raw_s:
            return
        clean_s = clean_menu_term(raw_s)
        if not clean_s or PRICE_ONLY_RE.match(clean_s) or not JP_OR_ALPHA_RE.search(clean_s):
            return
        key = (kind, clean_s)
        if key not in seen_pairs:
            seen_pairs.add(key)
            terms.append(ExtractedTerm(kind=kind, raw=raw_s, clean=clean_s, tab=tab))

    # 1. Course titles (rettyCourses.normalCourses + allianceCourses + page.restaurant.courses)
    rc = rest.get("rettyCourses")
    if isinstance(rc, dict):
        for c in rc.get("normalCourses") or []:
            if isinstance(c, dict):
                _add("course_title", c.get("title"), tab="course")
    ac = rest.get("allianceCourses")
    if isinstance(ac, dict):
        for v in ac.values():
            if isinstance(v, list):
                for c in v:
                    if isinstance(c, dict):
                        _add("course_title", c.get("title"), tab="course")
    elif isinstance(ac, list):
        for c in ac:
            if isinstance(c, dict):
                _add("course_title", c.get("title"), tab="course")

    pr = page_obj.get("page", {}).get("restaurant") if isinstance(page_obj.get("page"), dict) else None
    if isinstance(pr, dict):
        for cg in pr.get("courses") or []:
            if isinstance(cg, dict):
                for c in cg.get("courses") or []:
                    if isinstance(c, dict):
                        _add("course_title", c.get("title"), tab="course")

    # 2. Sector titles & menu items (dinnerGroups, lunchGroups, drinkGroups -> fallback flat lists)
    menu = rest.get("menu")
    if isinstance(menu, dict):
        for tab, group_key, flat_key in (
            ("dinner", "dinnerGroups", "dinner"),
            ("lunch", "lunchGroups", "lunch"),
            ("drink", "drinkGroups", "drink"),
        ):
            groups = menu.get(group_key)
            used_groups = False
            if isinstance(groups, list) and groups:
                for g in groups:
                    if not isinstance(g, dict):
                        continue
                    g_title = str(g.get("title") or "").strip()
                    if g_title:
                        _add("sector_title", g_title, tab=tab)
                    items = g.get("items") or []
                    if isinstance(items, list) and items:
                        used_groups = True
                        for it in items:
                            if not isinstance(it, dict):
                                continue
                            name = str(it.get("name") or "").strip()
                            price = str(it.get("price") or "").strip()
                            if not name:
                                continue
                            if not price and HEADER_PREFIX_RE.match(name):
                                _add("sector_title", name, tab=tab)
                            else:
                                _add("menu_item", name, tab=tab)
            if not used_groups:
                flat_items = menu.get(flat_key) or []
                if isinstance(flat_items, list):
                    for it in flat_items:
                        if not isinstance(it, dict):
                            continue
                        name = str(it.get("name") or "").strip()
                        price = str(it.get("price") or "").strip()
                        if not name:
                            continue
                        if not price and HEADER_PREFIX_RE.match(name):
                            _add("sector_title", name, tab=tab)
                        else:
                            _add("menu_item", name, tab=tab)

    # 3. Takeout menu items (if present)
    takeout = rest.get("takeoutMenus")
    if isinstance(takeout, dict):
        for it in takeout.get("menus") or []:
            if isinstance(it, dict):
                _add("menu_item", it.get("name") or it.get("title"), tab="takeout")

    disc_rest, disc_areas = parse_retty_listing_links(html_text)
    return RettyMenuParseResult(
        restaurant_id=rid,
        restaurant_name=rest_name,
        area_code=area_code,
        menu_url=parsed_url,
        categories=tuple(cats),
        terms=tuple(terms),
        discovered_restaurant_paths=tuple(disc_rest),
        discovered_area_paths=tuple(disc_areas),
    )


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_retty_menu_term_scrape(
    *,
    out_dir: Path,
    batch_size: int = 20,
    max_restaurants: int = 1000,
    min_new_ratio: float = 0.10,
    delay_seconds: float = 5.0,
    seed: int = 42,
    lexicon_json_gz: Path = DEFAULT_LEXICON_JSON_GZ,
    lexicon_db: Path = DEFAULT_LEXICON_DB,
    raw_root: Path = Path("data/raw"),
    extra_seed_paths: Sequence[str] = (),
    area_seeds: Sequence[str] = DEFAULT_AREA_SEEDS,
    client: RettyHttpClient | None = None,
    log_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Scrape Retty restaurant `/menu/` text terms in batches of 20 until 1000 restaurants or <10% new terms."""
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "state.json"
    restaurants_jsonl = out_dir / "restaurants.jsonl"
    terms_jsonl = out_dir / "terms.jsonl"
    batches_jsonl = out_dir / "batches.jsonl"

    known_terms = load_existing_lexicon_terms(lexicon_json_gz, lexicon_db)
    initial_lexicon_size = len(known_terms)

    # Resume state if present
    visited_rids: set[str] = set()
    visited_areas: set[str] = set()
    queue_paths: list[str] = []
    area_queue: list[str] = list(area_seeds)
    batch_index = 0
    total_with_menus = 0
    total_fetched = 0
    total_empty = 0
    total_errors = 0
    cumulative_new_terms = 0
    batch_history: list[dict[str, Any]] = []

    if state_path.exists():
        st = json.loads(state_path.read_text(encoding="utf-8"))
        visited_rids = set(st.get("visited_rids") or [])
        visited_areas = set(st.get("visited_areas") or [])
        queue_paths = list(st.get("queue_paths") or [])
        area_queue = list(st.get("area_queue") or area_seeds)
        batch_index = int(st.get("batch_index") or 0)
        total_with_menus = int(st.get("total_with_menus") or 0)
        total_fetched = int(st.get("total_fetched") or 0)
        total_empty = int(st.get("total_empty") or 0)
        total_errors = int(st.get("total_errors") or 0)
        cumulative_new_terms = int(st.get("cumulative_new_terms") or 0)
        batch_history = list(st.get("batch_history") or [])
        # Reload previously scraped terms into known_terms so resume preserves exact novelty baseline
        if terms_jsonl.exists():
            with terms_jsonl.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    c = rec.get("clean")
                    if c:
                        known_terms.add(c)
                        for sub in extract_substrings(c):
                            known_terms.add(sub)
        log_fn(
            f"RESUMED state: total_with_menus={total_with_menus} visited={len(visited_rids)} "
            f"batch_index={batch_index} known_terms={len(known_terms)}"
        )
    else:
        seed_paths = collect_seed_restaurant_paths(raw_root, extra_paths=extra_seed_paths)
        rng = random.Random(seed)
        rng.shuffle(seed_paths)
        queue_paths = seed_paths
        log_fn(
            f"INIT lexicon={initial_lexicon_size} seed_restaurants={len(queue_paths)} "
            f"batch_size={batch_size} max_restaurants={max_restaurants} min_new_ratio={min_new_ratio:.2%}"
        )

    http = client or RettyHttpClient(delay_seconds=delay_seconds)
    queued_set = set(queue_paths)
    stop_reason = "running"
    blocked_error: str | None = None

    def _save_state(status: str) -> dict[str, Any]:
        st = {
            "status": status,
            "stop_reason": stop_reason,
            "blocked_error": blocked_error,
            "initial_lexicon_size": initial_lexicon_size,
            "known_terms_size": len(known_terms),
            "batch_index": batch_index,
            "total_with_menus": total_with_menus,
            "total_fetched": total_fetched,
            "total_empty": total_empty,
            "total_errors": total_errors,
            "cumulative_new_terms": cumulative_new_terms,
            "visited_rids": sorted(visited_rids),
            "visited_areas": sorted(visited_areas),
            "queue_paths": queue_paths[:5000],
            "area_queue": area_queue[:500],
            "batch_history": batch_history,
            "updated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        _write_json_atomic(state_path, st)
        return st

    def _refill_queue_from_areas() -> bool:
        while area_queue:
            area_url = area_queue.pop(0)
            if area_url in visited_areas:
                continue
            visited_areas.add(area_url)
            try:
                _, _, body = http.get(area_url)
                html_txt = body.decode("utf-8", errors="replace")
                r_paths, a_paths = parse_retty_listing_links(html_txt)
                added = 0
                for rp in r_paths:
                    norm = _normalize_restaurant_path(rp)
                    if norm and norm not in queued_set:
                        m = RESTAURANT_PATH_RE.search(norm)
                        if m and m.group(4) not in visited_rids:
                            queue_paths.append(norm)
                            queued_set.add(norm)
                            added += 1
                for ap in a_paths:
                    full_a = f"https://retty.me{ap}" if ap.startswith("/") else ap
                    if full_a not in visited_areas and full_a not in area_queue:
                        area_queue.append(full_a)
                log_fn(f"DISCOVERY area={area_url} added_restaurants={added} queue={len(queue_paths)}")
                if added > 0:
                    return True
            except RettyBlockedError:
                raise
            except Exception as exc:
                log_fn(f"DISCOVERY_WARN area={area_url} err={exc}")
        return False

    batch_restaurants = 0
    batch_unique_terms: set[str] = set()
    batch_new_terms: set[str] = set()
    batch_term_records: list[dict[str, Any]] = []

    def _flush_batch(final: bool = False) -> bool:
        """Flush current batch stats and return True if stopping criterion triggered."""
        nonlocal batch_index, batch_restaurants, cumulative_new_terms, stop_reason
        if batch_restaurants == 0:
            return False
        batch_index += 1
        n_total = len(batch_unique_terms)
        n_new = len(batch_new_terms)
        ratio = (n_new / n_total) if n_total > 0 else 0.0
        cumulative_new_terms += n_new

        # Update running known_terms AFTER evaluating the entire batch
        for t in batch_unique_terms:
            known_terms.add(t)
            for sub in extract_substrings(t):
                known_terms.add(sub)

        for rec in batch_term_records:
            rec["batch_index"] = batch_index
            _append_jsonl(terms_jsonl, rec)

        b_rec = {
            "batch_index": batch_index,
            "restaurants_in_batch": batch_restaurants,
            "total_with_menus": total_with_menus,
            "total_fetched": total_fetched,
            "total_empty": total_empty,
            "batch_unique_terms": n_total,
            "batch_new_terms": n_new,
            "new_ratio": round(ratio, 4),
            "cumulative_new_terms": cumulative_new_terms,
            "known_terms_after": len(known_terms),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        batch_history.append(b_rec)
        _append_jsonl(batches_jsonl, b_rec)
        log_fn(
            f"BATCH #{batch_index:02d} rest={batch_restaurants} (cum={total_with_menus}/{max_restaurants}) "
            f"terms={n_total} new={n_new} ({ratio * 100:.1f}%) cum_new={cumulative_new_terms}"
        )

        batch_restaurants = 0
        batch_unique_terms.clear()
        batch_new_terms.clear()
        batch_term_records.clear()

        should_stop = False
        if total_with_menus >= max_restaurants:
            stop_reason = f"reached_max_restaurants_{max_restaurants}"
            should_stop = True
        elif not final and n_total > 0 and ratio < min_new_ratio:
            stop_reason = f"new_ratio_below_{min_new_ratio:.2f} ({ratio:.4f})"
            should_stop = True
        _save_state("completed" if should_stop else "running")
        return should_stop

    try:
        while total_with_menus < max_restaurants:
            if not queue_paths:
                if not _refill_queue_from_areas():
                    stop_reason = "queue_exhausted"
                    break

            r_path = queue_paths.pop(0)
            m = RESTAURANT_PATH_RE.search(r_path)
            if not m:
                continue
            rid = m.group(4)
            if rid in visited_rids:
                continue
            visited_rids.add(rid)
            total_fetched += 1
            menu_url = f"https://retty.me{r_path}menu/"

            try:
                final_url, _, body = http.get(menu_url)
                html_txt = body.decode("utf-8", errors="replace")
                parsed = parse_retty_menu_html(html_txt, final_url)
            except RettyBlockedError as exc:
                blocked_error = str(exc)
                stop_reason = "blocked"
                log_fn(f"BLOCKED url={menu_url} err={exc}")
                break
            except Exception as exc:
                total_errors += 1
                log_fn(f"PARSE_WARN rid={rid} url={menu_url} err={exc}")
                if total_fetched % 10 == 0:
                    _save_state("running")
                continue

            # Enqueue any newly discovered restaurant links from this page
            for dp in parsed.discovered_restaurant_paths:
                norm = _normalize_restaurant_path(dp)
                if norm and norm not in queued_set:
                    dm = RESTAURANT_PATH_RE.search(norm)
                    if dm and dm.group(4) not in visited_rids:
                        queue_paths.append(norm)
                        queued_set.add(norm)

            if not parsed.terms:
                total_empty += 1
                if total_fetched % 10 == 0:
                    _save_state("running")
                continue

            rest_new_count = 0
            course_titles: list[str] = []
            sector_titles: list[str] = []
            menu_items: list[str] = []
            for t in parsed.terms:
                if t.kind == "course_title":
                    course_titles.append(t.clean)
                elif t.kind == "sector_title":
                    sector_titles.append(t.clean)
                else:
                    menu_items.append(t.clean)

                is_new, unseen_subs = is_term_new(t.clean, known_terms)
                batch_unique_terms.add(t.clean)
                if is_new:
                    batch_new_terms.add(t.clean)
                    rest_new_count += 1
                batch_term_records.append(
                    {
                        "restaurant_id": parsed.restaurant_id,
                        "kind": t.kind,
                        "tab": t.tab,
                        "raw": t.raw,
                        "clean": t.clean,
                        "is_new": is_new,
                        "new_substrings": unseen_subs,
                    }
                )

            _append_jsonl(
                restaurants_jsonl,
                {
                    "restaurant_id": parsed.restaurant_id,
                    "restaurant_name": parsed.restaurant_name,
                    "area_code": parsed.area_code,
                    "menu_url": parsed.menu_url,
                    "categories": list(parsed.categories),
                    "course_titles": course_titles,
                    "sector_titles": sector_titles,
                    "menu_items": menu_items,
                    "extracted_term_count": len(parsed.terms),
                    "new_term_count": rest_new_count,
                },
            )
            total_with_menus += 1
            batch_restaurants += 1

            if batch_restaurants >= batch_size or total_with_menus >= max_restaurants:
                if _flush_batch(final=False):
                    break
            elif total_with_menus % 5 == 0:
                log_fn(
                    f"  progress fetched={total_fetched} with_menus={total_with_menus} "
                    f"batch_pos={batch_restaurants}/{batch_size} last={parsed.restaurant_name} ({len(parsed.terms)} terms)"
                )

        if batch_restaurants > 0:
            _flush_batch(final=True)
    except RettyBlockedError as exc:
        blocked_error = str(exc)
        stop_reason = "blocked"
        log_fn(f"BLOCKED err={exc}")

    final_status = "blocked" if stop_reason == "blocked" else "completed"
    return _save_state(final_status)
