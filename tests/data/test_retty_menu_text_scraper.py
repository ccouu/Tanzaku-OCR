"""Unit tests for Retty menu text scraper (parser, substring novelty, batching & stopping rules)."""
from __future__ import annotations

import json
from pathlib import Path

from src.data.retty_collection import RettyHttpClient
from src.data.retty_menu_text_scraper import (
    clean_menu_term,
    is_term_new,
    parse_retty_menu_html,
    run_retty_menu_term_scrape,
)


def _make_nuxt_menu_html(rid: str, name: str, courses: list[str], groups: list[dict]) -> bytes:
    """Build a minimal valid devalue-encoded __NUXT_DATA__ HTML page."""
    # Devalue index 0 -> dict with 'data' -> index 1 -> {page_key: 2}
    # For simplicity, use resolve_devalue_index-compatible flat structure where
    # index 2 is a dict containing raw literals (no nested int refs inside strings).
    # Build via a tiny encoder so resolve_devalue_index resolves cleanly.
    pool: list = []

    def encode(obj):
        idx = len(pool)
        pool.append(None)
        if isinstance(obj, dict):
            pool[idx] = {k: encode(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            pool[idx] = [encode(v) for v in obj]
        else:
            pool[idx] = obj
        return idx

    page_key = f"pc-restaurant-menu-{rid}-/area/PRE13/ARE1/SUB102/{rid}/menu/"
    root = {
        "data": {
            page_key: {
                "entity": {
                    "restaurant": {
                        "id": int(rid),
                        "name": name,
                        "acpParams": {"categories": [{"name": "焼肉"}]},
                        "rettyCourses": {
                            "normalCourses": [{"title": c} for c in courses],
                        },
                        "menu": {
                            "dinnerGroups": groups,
                            "lunchGroups": [],
                            "drinkGroups": [],
                        },
                    }
                },
                "page": {"restaurant": {"courses": []}},
            }
        }
    }
    encode(root)
    html = f'<html><head></head><body><script id="__NUXT_DATA__" type="application/json">{json.dumps(pool, ensure_ascii=False)}</script></body></html>'
    return html.encode("utf-8")


def test_parse_retty_menu_html_extracts_only_course_sector_and_items() -> None:
    html_bytes = _make_nuxt_menu_html(
        rid="100000001097",
        name="黒牛",
        courses=["黒松コース", "料理長おまかせコース"],
        groups=[
            {
                "title": "焼肉メニュー",
                "items": [
                    {"name": "◆セットメニュー", "price": ""},
                    {"name": "・ミスジ・クリサンカク盛り", "price": "2300"},
                    {"name": "1200円", "price": "1200"},
                ],
            }
        ],
    )
    res = parse_retty_menu_html(
        html_bytes.decode("utf-8"),
        "https://retty.me/area/PRE13/ARE1/SUB102/100000001097/menu/#dishes",
    )
    assert res.restaurant_id == "100000001097"
    assert res.restaurant_name == "黒牛"
    by_kind = {}
    for t in res.terms:
        by_kind.setdefault(t.kind, []).append(t.clean)
    assert by_kind["course_title"] == ["黒松コース", "料理長おまかせコース"]
    assert by_kind["sector_title"] == ["焼肉メニュー", "セットメニュー"]
    assert by_kind["menu_item"] == ["ミスジ・クリサンカク盛り"]


def test_is_term_new_counts_new_substrings_as_new() -> None:
    known = {"上タン", "上ハラミ", "生ビール"}
    assert is_term_new("生ビール", known) == (False, [])
    # Compound with one known + one new substring counts as new
    is_new, subs = is_term_new("上タン / 特上カルビ", known)
    assert is_new is True
    assert "特上カルビ" in subs
    # Unseen modified term counts as new even if substring is known
    is_new2, _ = is_term_new("黒牛上タン", known)
    assert is_new2 is True
    assert clean_menu_term("◆セットメニュー") == "セットメニュー"


def test_batch_stopping_when_new_ratio_below_10_percent(tmp_path: Path) -> None:
    # 4 restaurants across 2 batches of size 2:
    # Batch 1 introduces 2 new items (100% new -> continue).
    # Batch 2 has the exact same 2 items (0% new < 10% -> stop!).
    pages = {}
    seed_paths = []
    for i in range(1, 5):
        rid = f"10000000000{i}"
        path = f"/area/PRE13/ARE1/SUB102/{rid}/"
        seed_paths.append(path)
        pages[f"https://retty.me{path}menu/"] = _make_nuxt_menu_html(
            rid=rid,
            name=f"店{i}",
            courses=["定番コース"],
            groups=[{"title": "焼き物", "items": [{"name": "和牛カルビ", "price": "1200"}]}],
        )

    def fake_fetch(url: str, is_image: bool):
        assert not is_image
        if url in pages:
            return 200, {"content-type": "text/html"}, pages[url]
        return 404, {}, b""

    client = RettyHttpClient(
        delay_seconds=5.0,
        fetch_fn=fake_fetch,
        sleep_fn=lambda _: None,
        robots_txt_override="User-agent: *\nAllow: /\n",
    )
    res = run_retty_menu_term_scrape(
        out_dir=tmp_path / "out",
        batch_size=2,
        max_restaurants=1000,
        min_new_ratio=0.10,
        lexicon_json_gz=tmp_path / "missing.json.gz",
        lexicon_db=tmp_path / "missing.db",
        raw_root=tmp_path / "empty_raw",
        extra_seed_paths=seed_paths,
        area_seeds=(),
        client=client,
        log_fn=lambda _: None,
    )
    assert res["status"] == "completed"
    assert res["batch_index"] == 2
    assert res["total_with_menus"] == 4
    assert res["stop_reason"].startswith("new_ratio_below_0.10")
    assert res["batch_history"][0]["new_ratio"] == 1.0
    assert res["batch_history"][1]["new_ratio"] == 0.0
