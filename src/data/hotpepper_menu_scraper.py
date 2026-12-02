"""Polite public HotPepper Gourmet menu text collector (food, drink, course, lunch) with persistent ID ledger."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from html.parser import HTMLParser
import json
from pathlib import Path
import random
import re
import time
from urllib.robotparser import RobotFileParser

import requests

USER_AGENT = "JapaneseMenuDatasetCollector/1.0 (small user-directed research sample)"
BASE_HOST = "https://www.hotpepper.jp"
GENRE_MAP: dict[str, str] = {
    "G001": "居酒屋",
    "G002": "ダイニングバー・バル",
    "G003": "創作料理",
    "G004": "和食",
    "G005": "洋食",
    "G006": "イタリアン・フレンチ",
    "G007": "中華",
    "G008": "焼肉・ホルモン",
    "G009": "アジア・エスニック料理",
    "G010": "各国料理",
    "G012": "バー・カクテル",
    "G013": "ラーメン",
    "G014": "カフェ・スイーツ",
    "G015": "その他グルメ",
    "G016": "お好み焼き・もんじゃ",
    "G017": "韓国料理",
}
MENU_TABS = ("food", "drink", "course", "lunch")
SHOP_ID_RE = re.compile(r"/str(J\d{9})/")
VOID_TAGS = {"img", "br", "hr", "input", "meta", "link", "source", "area", "base", "col", "embed", "param", "track", "wbr"}


@dataclass
class MenuItem:
    restaurant_id: str
    restaurant_name: str
    genre_code: str
    genre_name: str
    tab: str
    category: str
    title: str
    price: str
    description: str
    url: str
    area_code: str = "SA11"


def _clean_text(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


class _HotPepperMenuParser(HTMLParser):
    """Extract restaurant name, category headers, menu items, and course titles."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.restaurant_name = ""
        self.items: list[dict[str, str]] = []
        self._stack: list[tuple[str, dict[str, str]]] = []
        self._current_category = ""
        self._in_title_tag = False
        self._title_buf: list[str] = []

        self._capture_kind: str | None = None
        self._capture_buf: list[str] = []
        self._in_body = False
        self._body_depth = 0
        self._cur_item: dict[str, str] = {}

    def _has_class(self, attrs: dict[str, str], cls: str) -> bool:
        return cls in attrs.get("class", "").split()

    def handle_starttag(self, tag: str, attrs_list) -> None:
        attrs = dict(attrs_list)
        if tag == "title":
            self._in_title_tag = True
            self._title_buf = []

        if tag == "div" and self._has_class(attrs, "body") and not self._in_body:
            self._in_body = True
            self._body_depth = 1
            self._cur_item = {"category": self._current_category, "title": "", "price": "", "description": ""}
        elif self._in_body and tag not in VOID_TAGS:
            self._body_depth += 1

        if self._in_body:
            if tag in ("h3", "h4") and self._has_class(attrs, "title"):
                self._capture_kind = "title"
                self._capture_buf = []
            elif tag == "p" and self._has_class(attrs, "text"):
                self._capture_kind = "description"
                self._capture_buf = []
            elif tag == "p" and self._has_class(attrs, "price"):
                self._capture_kind = "price"
                self._capture_buf = []
        elif tag in ("h3", "h4") and (self._has_class(attrs, "subHeading") or "category" in attrs.get("id", "")):
            self._capture_kind = "category"
            self._capture_buf = []
        elif tag == "p" and self._has_class(attrs, "courseCassetteTitle"):
            self._capture_kind = "course_title"
            self._capture_buf = []

        if tag not in VOID_TAGS:
            self._stack.append((tag, attrs))

    def handle_data(self, data: str) -> None:
        if self._in_title_tag:
            self._title_buf.append(data)
        if self._capture_kind is not None:
            self._capture_buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "title" and self._in_title_tag:
            self._in_title_tag = False
            raw_title = _clean_text("".join(self._title_buf))
            if raw_title and not self.restaurant_name:
                self.restaurant_name = raw_title.split("|")[0].split("：")[0].strip()

        if self._capture_kind == "title" and tag in ("h3", "h4"):
            self._cur_item["title"] = _clean_text("".join(self._capture_buf))
            self._capture_kind = None
        elif self._capture_kind in ("description", "price") and tag == "p":
            self._cur_item[self._capture_kind] = _clean_text("".join(self._capture_buf))
            self._capture_kind = None
        elif self._capture_kind == "category" and tag in ("h3", "h4"):
            self._current_category = _clean_text("".join(self._capture_buf))
            self._capture_kind = None
        elif self._capture_kind == "course_title" and tag == "p":
            ct = _clean_text("".join(self._capture_buf))
            if ct:
                self.items.append({"category": "コース", "title": ct, "price": "", "description": ""})
            self._capture_kind = None

        if self._in_body and tag not in VOID_TAGS:
            self._body_depth -= 1
            if self._body_depth <= 0:
                self._in_body = False
                if self._cur_item.get("title"):
                    self.items.append(self._cur_item)
                self._cur_item = {}

        for i in range(len(self._stack) - 1, -1, -1):
            if self._stack[i][0] == tag:
                del self._stack[i:]
                break


def parse_menu_html(
    html: str, restaurant_id: str, genre_code: str, genre_name: str, tab: str, url: str, area_code: str = "SA11"
) -> tuple[str, list[MenuItem]]:
    parser = _HotPepperMenuParser()
    parser.feed(html)
    parser.close()
    items = [
        MenuItem(
            restaurant_id=restaurant_id,
            restaurant_name=parser.restaurant_name,
            genre_code=genre_code,
            genre_name=genre_name,
            tab=tab,
            category=row["category"],
            title=row["title"],
            price=row["price"],
            description=row["description"],
            url=url,
            area_code=area_code,
        )
        for row in parser.items
    ]
    return parser.restaurant_name, items


def _load_or_seed_ledger(out_dir: Path) -> dict[str, dict]:
    ledger_path = out_dir / "scraped_restaurants.json"
    if ledger_path.exists():
        return json.loads(ledger_path.read_text(encoding="utf-8"))
    ledger: dict[str, dict] = {}
    sample_summary = out_dir / "sample_10_summary.json"
    if sample_summary.exists():
        data = json.loads(sample_summary.read_text(encoding="utf-8"))
        for r in data.get("restaurants", []):
            rid = r["restaurant_id"]
            ledger[rid] = {
                "restaurant_id": rid,
                "restaurant_name": r.get("restaurant_name", ""),
                "genre_code": "seed10",
                "genre_name": "seed10",
                "tab_counts": r.get("tab_counts", {}),
                "total_items": r.get("total_items", 0),
                "scraped_at_utc": "seed_sample_10",
            }
    return ledger


def _save_ledger(out_dir: Path, ledger: dict[str, dict]) -> None:
    ledger_path = out_dir / "scraped_restaurants.json"
    tmp_path = out_dir / "scraped_restaurants.json.tmp"
    tmp_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(ledger_path)


def _get_with_retry(session: requests.Session, url: str, timeout: int = 15) -> requests.Response | None:
    for attempt in range(2):
        try:
            resp = session.get(url, timeout=timeout)
            if resp.status_code in (200, 404):
                return resp
            if resp.status_code >= 500 and attempt == 0:
                time.sleep(2.0)
                continue
            return resp
        except requests.RequestException:
            if attempt == 0:
                time.sleep(2.0)
                continue
            return None
    return None


def scrape_diverse_restaurants(
    n_restaurants: int = 300,
    seed: int = 101,
    area_code: str = "SA11",
    area_codes: tuple[str, ...] | None = None,
    delay_range: tuple[float, float] = (0.35, 0.70),
    out_dir: Path | None = None,
) -> dict:
    if out_dir is None:
        raise ValueError("out_dir is required")
    out_dir.mkdir(parents=True, exist_ok=True)
    areas = tuple(area_codes) if area_codes else (area_code,)

    rng = random.Random(seed)
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    rp = RobotFileParser()
    rob = session.get(f"{BASE_HOST}/robots.txt", timeout=15)
    rob.raise_for_status()
    rp.parse(rob.text.splitlines())

    ledger = _load_or_seed_ledger(out_dir)
    _save_ledger(out_dir, ledger)
    already_seen = set(ledger.keys())

    # Discover unseen restaurants evenly across all (area, genre) pairs
    genres = list(GENRE_MAP.items())
    slots = [(ac, gcode, gname) for ac in areas for gcode, gname in genres]
    per_slot_target = max(1, (n_restaurants + len(slots) - 1) // len(slots))
    pools: dict[tuple[str, str], list[str]] = {}
    assigned_ids = set(already_seen)

    for ac, gcode, gname in slots:
        found: list[str] = []
        for page_num in range(1, 4):
            suffix = "" if page_num == 1 else f"bgn{page_num}/"
            url = f"{BASE_HOST}/{ac}/{gcode}/{suffix}"
            if not rp.can_fetch(USER_AGENT, url):
                break
            resp = _get_with_retry(session, url)
            if resp is None or resp.status_code != 200:
                break
            page_ids = []
            for rid in SHOP_ID_RE.findall(resp.text):
                if rid not in assigned_ids:
                    assigned_ids.add(rid)
                    page_ids.append(rid)
            found.extend(page_ids)
            time.sleep(rng.uniform(0.25, 0.45))
            if len(found) >= per_slot_target + 3:
                break
        rng.shuffle(found)
        pools[(ac, gcode)] = found
        print(f"DISCOVER {ac}/{gcode} ({gname}): {len(found)} unseen", flush=True)

    # Round-robin across (area, genre) until n_restaurants selected
    selected: list[tuple[str, str, str, str]] = []
    idx_map = {(ac, gcode): 0 for ac, gcode, _ in slots}
    while len(selected) < n_restaurants:
        progressed = False
        for ac, gcode, gname in slots:
            if len(selected) >= n_restaurants:
                break
            idx = idx_map[(ac, gcode)]
            if idx < len(pools[(ac, gcode)]):
                selected.append((pools[(ac, gcode)][idx], ac, gcode, gname))
                idx_map[(ac, gcode)] = idx + 1
                progressed = True
        if not progressed:
            break

    jsonl_path = out_dir / "hotpepper_menus.jsonl"
    if not jsonl_path.exists() and (out_dir / "sample_10_menus.jsonl").exists():
        seeded_lines = []
        for l in (out_dir / "sample_10_menus.jsonl").read_text(encoding="utf-8").splitlines():
            if l.strip():
                o = json.loads(l)
                o.setdefault("genre_code", "seed10")
                o.setdefault("genre_name", "seed10")
                o.setdefault("area_code", "SA11")
                seeded_lines.append(json.dumps(o, ensure_ascii=False))
        jsonl_path.write_text("\n".join(seeded_lines) + "\n", encoding="utf-8")

    new_items_total = 0
    genre_counts: dict[str, int] = {}
    area_counts: dict[str, int] = {}
    errors = 0

    with jsonl_path.open("a", encoding="utf-8") as jf:
        for i, (rid, ac, gcode, gname) in enumerate(selected, start=1):
            r_name = ""
            tab_counts: dict[str, int] = {}
            r_items: list[MenuItem] = []
            failed_tabs = 0

            for tab in MENU_TABS:
                url = f"{BASE_HOST}/str{rid}/{tab}/"
                if not rp.can_fetch(USER_AGENT, url):
                    tab_counts[tab] = -1
                    continue
                resp = _get_with_retry(session, url)
                if resp is None:
                    tab_counts[tab] = -2
                    failed_tabs += 1
                    continue
                if resp.status_code == 404:
                    tab_counts[tab] = 0
                    time.sleep(rng.uniform(0.15, 0.30))
                    continue
                if resp.status_code != 200:
                    tab_counts[tab] = -resp.status_code
                    failed_tabs += 1
                    continue

                name_parsed, parsed_items = parse_menu_html(resp.text, rid, gcode, gname, tab, url, area_code=ac)
                if name_parsed and not r_name:
                    r_name = name_parsed
                tab_counts[tab] = len(parsed_items)
                r_items.extend(parsed_items)
                time.sleep(rng.uniform(*delay_range))

            for it in r_items:
                jf.write(json.dumps(asdict(it), ensure_ascii=False) + "\n")
            jf.flush()

            ledger[rid] = {
                "restaurant_id": rid,
                "restaurant_name": r_name,
                "area_code": ac,
                "genre_code": gcode,
                "genre_name": gname,
                "tab_counts": tab_counts,
                "total_items": len(r_items),
                "failed_tabs": failed_tabs,
                "scraped_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            _save_ledger(out_dir, ledger)

            new_items_total += len(r_items)
            genre_counts[gname] = genre_counts.get(gname, 0) + 1
            area_counts[ac] = area_counts.get(ac, 0) + 1
            if failed_tabs == len(MENU_TABS):
                errors += 1
            if i % 20 == 0 or i == len(selected):
                print(
                    f"[{i}/{len(selected)}] {rid} ({ac}/{gname} | {r_name[:18]}): +{len(r_items)} items | cum_new={new_items_total}",
                    flush=True,
                )

    summary = {
        "newly_scraped_restaurants": len(selected),
        "new_items": new_items_total,
        "total_tracked_restaurants": len(ledger),
        "area_counts": area_counts,
        "genre_counts": genre_counts,
        "full_error_restaurants": errors,
    }
    (out_dir / "latest_batch_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
