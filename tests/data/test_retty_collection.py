"""Unit tests for reusable Retty public menu-photo collector (`src/data/retty_collection.py`).

Uses strictly mocked/sanitized fixtures (NO real user reviews or profile payloads).
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from PIL import Image

from src.data.retty_collection import (
    RettyBlockedError,
    RettyHttpClient,
    RettyParseError,
    build_retty_review_html,
    parse_retty_gallery_html,
    resolve_devalue_index,
    run_retty_pilot,
)
from archive.yolo_legacy.src.data.tabelog_quality import YoloMenuQualityEvaluator


def _make_jpeg_bytes(w: int = 400, h: int = 500, color: tuple[int, int, int] = (230, 220, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="JPEG")
    return buf.getvalue()


def _make_sanitized_gallery_html(rid: str, name: str, items: list[dict], extra_rpaths: list[str] | None = None) -> str:
    # Build minimal valid Nuxt 3 flattened devalue payload
    arr: list = [
        {"state": 1},
        {f"restaurant-photos-list-{rid}-menu": 2, f"pc-restaurant-photos-{rid}-/area/PRE40/ARE127/SUB12702/{rid}/photos/": 3},
        {"images": 4, "totalCount": 5},
        {"entity": 6},
        [],  # idx 4: list of item indices
        len(items),  # idx 5
        {"restaurant": 7},  # idx 6
        {"id": 8, "name": 9},  # idx 7
        rid,  # idx 8
        name,  # idx 9
    ]
    item_indices = []
    for it in items:
        img_idx = len(arr)
        url_idx = img_idx + 1
        pid_idx = img_idx + 2
        kind_idx = img_idx + 3
        entry_idx = img_idx + 4
        arr.append({"id": pid_idx, "url": url_idx})
        arr.append(it["url"])
        arr.append(it["id"])
        arr.append(it["kind"])
        arr.append({"image": img_idx, "kind": kind_idx})
        item_indices.append(entry_idx)
    arr[4] = item_indices
    links = "".join(f'<a href="{p}">r</a>' for p in (extra_rpaths or []))
    return f'<html><head><title>{name}</title></head><body>{links}<script id="__NUXT_DATA__" type="application/json">{json.dumps(arr).replace("</", "<\\/")}</script></body></html>'


def test_menu_vs_food_filtering_and_allowlist():
    url = "https://retty.me/area/PRE40/ARE127/SUB12702/100000043420/photos/?kind=4"
    html_text = _make_sanitized_gallery_html(
        "100000043420",
        "TestShop <script>alert(1)</script>",
        [
            {"id": "101", "url": "https://img.retty.me/img_repo/2l/01/101.jpg", "kind": "MENU"},
            {"id": "102", "url": "https://img.retty.me/img_repo/2l/01/102.jpg", "kind": "FOOD"},
            {"id": "103", "url": "https://img.retty.me/img_repo/2l/01/103.jpg", "kind": "PREFERENCE"},
            {"id": "104", "url": "https://evil.example.com/104.jpg", "kind": "MENU"},
            {"id": "105", "url": "https://img.retty.me/img_repo/2l/01/105.jpg", "kind": "MENU"},
        ],
    )
    res = parse_retty_gallery_html(html_text, url)
    assert res.restaurant_id == "100000043420"
    assert [c.photo_id for c in res.candidates] == ["101", "105"]
    assert all(c.kind == "MENU" for c in res.candidates)


def test_devalue_cycle_bounds_and_malformed_json():
    # Cycle: 0 -> [1] -> [0]
    with pytest.raises(RettyParseError, match="cycle"):
        resolve_devalue_index([[1], [0]], 0)
    # Depth exceeded
    deep = [[i + 1] for i in range(30)] + ["leaf"]
    with pytest.raises(RettyParseError, match="max_depth"):
        resolve_devalue_index(deep, 0, max_depth=10)
    # Malformed JSON
    with pytest.raises(RettyParseError, match="Malformed"):
        parse_retty_gallery_html(
            '<script id="__NUXT_DATA__">{not json</script>',
            "https://retty.me/area/PRE40/ARE127/SUB12702/100000043420/photos/?kind=4",
        )


def test_robots_and_429_hard_stop():
    calls = []

    def fake_fetch(url: str, is_image: bool):
        calls.append(url)
        if "429" in url:
            return 429, {"retry-after": "3600"}, b""
        return 200, {"content-type": "text/html"}, b"<html></html>"

    client = RettyHttpClient(
        delay_seconds=5.0,
        fetch_fn=fake_fetch,
        sleep_fn=lambda _: None,
        robots_txt_override="User-agent: *\nDisallow: /api/\nDisallow: /search/\n",
    )
    assert not client.can_fetch_page("https://retty.me/api/v1/photos")
    assert not client.can_fetch_page("https://retty.me/search/?q=ramen")
    assert client.can_fetch_page("https://retty.me/area/PRE40/ARE127/SUB12702/100000043420/photos/?kind=4")

    with pytest.raises(RettyBlockedError, match="HTTP 429"):
        client.get("https://retty.me/area/PRE40/ARE127/SUB12702/429/photos/?kind=4", is_image=False)
    # Must stop immediately without repeated retries on 429
    assert len(calls) == 1


def test_pilot_crawler_accept_dedup_resume_and_review_html(tmp_path: Path):
    img1 = _make_jpeg_bytes(420, 560, (240, 230, 220))
    img2 = _make_jpeg_bytes(420, 560, (200, 210, 230))
    g1 = _make_sanitized_gallery_html(
        "100000000001",
        "Shop One <img src=x onerror=alert(1)>",
        [{"id": "p1", "url": "https://img.retty.me/img_repo/2l/01/p1.jpg", "kind": "MENU"}],
        extra_rpaths=["/area/PRE40/ARE127/SUB12702/100000000002/"],
    )
    g2 = _make_sanitized_gallery_html(
        "100000000002",
        "Shop Two",
        [
            {"id": "p1dup", "url": "https://img.retty.me/img_repo/2l/01/p1dup.jpg", "kind": "MENU"},
            {"id": "p2", "url": "https://img.retty.me/img_repo/2l/01/p2.jpg", "kind": "MENU"},
        ],
    )

    def fake_fetch(url: str, is_image: bool):
        if "100000000001" in url:
            return 200, {"content-type": "text/html"}, g1.encode("utf-8")
        if "100000000002" in url:
            return 200, {"content-type": "text/html"}, g2.encode("utf-8")
        if url.endswith("p1.jpg") or url.endswith("p1dup.jpg"):
            return 200, {"content-type": "image/jpeg"}, img1
        if url.endswith("p2.jpg"):
            return 200, {"content-type": "image/jpeg"}, img2
        return 404, {}, b""

    def mock_detector(im: Image.Image):
        # One 36px-tall closeup box -> passes >=1 crop >=32px rule
        return [{"label": "dish_horizontal", "confidence": 0.9, "points": [[20, 40], [220, 40], [220, 76], [20, 76]]}]

    client = RettyHttpClient(delay_seconds=5.0, fetch_fn=fake_fetch, sleep_fn=lambda _: None, robots_txt_override="User-agent: *\nAllow: /\n")
    yolo = YoloMenuQualityEvaluator(detector_fn=mock_detector)

    ds = tmp_path / "ds"
    exp = tmp_path / "exp"
    mf = run_retty_pilot(
        dataset_root=ds,
        exp_root=exp,
        target=2,
        min_photos_per_restaurant=1,
        seed_gallery_url="https://retty.me/area/PRE40/ARE127/SUB12702/100000000001/photos/?kind=4",
        area_seeds=(),
        http_client=client,
        evaluator=yolo,
    )
    assert mf["status"] == "completed"
    assert mf["accepted_restaurants"] == 2
    assert mf["accepted_photos"] == 2
    assert mf["review_link_audit"]["broken_links"] == 0
    html_out = (ds / "review/index.html").read_text(encoding="utf-8")
    assert "COLLECTION REVIEW ONLY" in html_out
    assert "<img src=x onerror=alert(1)>" not in html_out
    assert "&lt;img src=x onerror=alert(1)&gt;" in html_out


def test_default_min_7_photos_per_restaurant_and_multi_photo_dedup(tmp_path: Path):
    """Verify default >=7 photos/restaurant policy, skipping <7 venues, and intra/inter-restaurant SHA dedup."""
    # Create distinct JPEG bytes by varying RGB colors
    imgs = {f"img_{i}": _make_jpeg_bytes(420, 560, (100 + i * 7, 120 + i * 5, 140 + i * 3)) for i in range(25)}

    # Restaurant 1: only 5 MENU candidates -> skipped at gallery_prefilter without image downloads
    g1 = _make_sanitized_gallery_html(
        "200000000001",
        "TooFewCands",
        [{"id": f"r1p{i}", "url": f"https://img.retty.me/img_repo/2l/01/r1p{i}.jpg", "kind": "MENU"} for i in range(5)],
        extra_rpaths=["/area/PRE40/ARE127/SUB12702/200000000002/"],
    )

    # Restaurant 2: 8 candidates, 1 intra-restaurant SHA duplicate + 1 fails YOLO -> only 6 qualifying (<7) -> skipped cleanly
    g2 = _make_sanitized_gallery_html(
        "200000000002",
        "OnlySixQualify",
        [
            {"id": "r2p0", "url": "https://img.retty.me/img_repo/2l/01/r2_ok_0.jpg", "kind": "MENU"},
            {"id": "r2p1", "url": "https://img.retty.me/img_repo/2l/01/r2_ok_1.jpg", "kind": "MENU"},
            {"id": "r2p2", "url": "https://img.retty.me/img_repo/2l/01/r2_ok_2.jpg", "kind": "MENU"},
            {"id": "r2p3", "url": "https://img.retty.me/img_repo/2l/01/r2_ok_3.jpg", "kind": "MENU"},
            {"id": "r2p4", "url": "https://img.retty.me/img_repo/2l/01/r2_ok_4.jpg", "kind": "MENU"},
            {"id": "r2p5", "url": "https://img.retty.me/img_repo/2l/01/r2_ok_5.jpg", "kind": "MENU"},
            {"id": "r2p6dup", "url": "https://img.retty.me/img_repo/2l/01/r2_dup_of_0.jpg", "kind": "MENU"},
            {"id": "r2p7bad", "url": "https://img.retty.me/img_repo/2l/01/r2_fail_yolo.jpg", "kind": "MENU"},
        ],
        extra_rpaths=["/area/PRE40/ARE127/SUB12702/200000000003/"],
    )

    # Restaurant 3: 9 candidates (1 intra-dup + 1 bad YOLO + 7 distinct qualifying) -> ACCEPTED with 7 photos!
    g3 = _make_sanitized_gallery_html(
        "200000000003",
        "QualifyingVenueA",
        [
            {"id": "r3p0", "url": "https://img.retty.me/img_repo/2l/01/r3_ok_0.jpg", "kind": "MENU"},
            {"id": "r3p1", "url": "https://img.retty.me/img_repo/2l/01/r3_ok_1.jpg", "kind": "MENU"},
            {"id": "r3p2dup", "url": "https://img.retty.me/img_repo/2l/01/r3_dup_of_0.jpg", "kind": "MENU"},
            {"id": "r3p3", "url": "https://img.retty.me/img_repo/2l/01/r3_ok_2.jpg", "kind": "MENU"},
            {"id": "r3p4bad", "url": "https://img.retty.me/img_repo/2l/01/r3_fail_yolo.jpg", "kind": "MENU"},
            {"id": "r3p5", "url": "https://img.retty.me/img_repo/2l/01/r3_ok_3.jpg", "kind": "MENU"},
            {"id": "r3p6", "url": "https://img.retty.me/img_repo/2l/01/r3_ok_4.jpg", "kind": "MENU"},
            {"id": "r3p7", "url": "https://img.retty.me/img_repo/2l/01/r3_ok_5.jpg", "kind": "MENU"},
            {"id": "r3p8", "url": "https://img.retty.me/img_repo/2l/01/r3_ok_6.jpg", "kind": "MENU"},
        ],
        extra_rpaths=["/area/PRE40/ARE127/SUB12702/200000000004/"],
    )

    # Restaurant 4: 8 candidates, 1 cross-restaurant SHA duplicate of r3_ok_0 + 7 fresh distinct qualifying -> ACCEPTED with 7 photos!
    g4 = _make_sanitized_gallery_html(
        "200000000004",
        "QualifyingVenueB",
        [
            {"id": "r4p0xdup", "url": "https://img.retty.me/img_repo/2l/01/r4_xdup_r3_0.jpg", "kind": "MENU"},
            {"id": "r4p1", "url": "https://img.retty.me/img_repo/2l/01/r4_ok_0.jpg", "kind": "MENU"},
            {"id": "r4p2", "url": "https://img.retty.me/img_repo/2l/01/r4_ok_1.jpg", "kind": "MENU"},
            {"id": "r4p3", "url": "https://img.retty.me/img_repo/2l/01/r4_ok_2.jpg", "kind": "MENU"},
            {"id": "r4p4", "url": "https://img.retty.me/img_repo/2l/01/r4_ok_3.jpg", "kind": "MENU"},
            {"id": "r4p5", "url": "https://img.retty.me/img_repo/2l/01/r4_ok_4.jpg", "kind": "MENU"},
            {"id": "r4p6", "url": "https://img.retty.me/img_repo/2l/01/r4_ok_5.jpg", "kind": "MENU"},
            {"id": "r4p7", "url": "https://img.retty.me/img_repo/2l/01/r4_ok_6.jpg", "kind": "MENU"},
        ],
    )

    fail_img = _make_jpeg_bytes(420, 560, (10, 10, 10))
    fetched_urls: list[str] = []

    def fake_fetch(url: str, is_image: bool):
        fetched_urls.append(url)
        if "200000000001" in url:
            return 200, {"content-type": "text/html"}, g1.encode("utf-8")
        if "200000000002" in url:
            return 200, {"content-type": "text/html"}, g2.encode("utf-8")
        if "200000000003" in url:
            return 200, {"content-type": "text/html"}, g3.encode("utf-8")
        if "200000000004" in url:
            return 200, {"content-type": "text/html"}, g4.encode("utf-8")
        if "fail_yolo" in url:
            return 200, {"content-type": "image/jpeg"}, fail_img
        if "r2_dup_of_0" in url or "r2_ok_0" in url:
            return 200, {"content-type": "image/jpeg"}, imgs["img_0"]
        if "r2_ok_" in url:
            idx = int(url.split("r2_ok_")[1].split(".")[0])
            return 200, {"content-type": "image/jpeg"}, imgs[f"img_{idx}"]
        if "r3_dup_of_0" in url or "r3_ok_0" in url or "r4_xdup_r3_0" in url:
            return 200, {"content-type": "image/jpeg"}, imgs["img_10"]
        if "r3_ok_" in url:
            idx = int(url.split("r3_ok_")[1].split(".")[0])
            return 200, {"content-type": "image/jpeg"}, imgs[f"img_{10 + idx}"]
        if "r4_ok_" in url:
            idx = int(url.split("r4_ok_")[1].split(".")[0])
            return 200, {"content-type": "image/jpeg"}, imgs[f"img_{17 + idx}"]
        return 404, {}, b""

    def mock_detector(im: Image.Image):
        # Fail dark images (fail_img), accept all others
        if im.getpixel((0, 0))[0] < 30:
            return []
        return [{"label": "dish_horizontal", "confidence": 0.9, "points": [[20, 40], [220, 40], [220, 76], [20, 76]]}]

    client = RettyHttpClient(delay_seconds=5.0, fetch_fn=fake_fetch, sleep_fn=lambda _: None, robots_txt_override="User-agent: *\nAllow: /\n")
    yolo = YoloMenuQualityEvaluator(detector_fn=mock_detector)

    ds = tmp_path / "ds_multi"
    exp = tmp_path / "exp_multi"
    mf = run_retty_pilot(
        dataset_root=ds,
        exp_root=exp,
        target=2,
        seed_gallery_url="https://retty.me/area/PRE40/ARE127/SUB12702/200000000001/photos/?kind=4",
        area_seeds=(),
        http_client=client,
        evaluator=yolo,
    )
    assert mf["status"] == "completed"
    assert mf["min_photos_per_restaurant"] == 7
    assert mf["accepted_restaurants"] == 2
    assert mf["accepted_photos"] == 14
    assert len(mf["accepted_items"]) == 14
    # Restaurant 1 had <7 candidates -> no r1p* image downloads wasted
    assert not any("r1p" in u for u in fetched_urls)
    # Restaurant 1 and Restaurant 2 both skipped with fewer_than_min_menu_photos
    assert mf["skip_reasons"]["fewer_than_min_menu_photos"] == 2
    assert mf["skip_reasons"]["duplicate_image_sha"] == 3
    # Every accepted restaurant has >= 7 accepted photos, and zero photos from skipped restaurants leaked into accepted_items
    by_rid: dict[str, list[dict]] = {}
    for it in mf["accepted_items"]:
        by_rid.setdefault(it["restaurant_id"], []).append(it)
    assert set(by_rid.keys()) == {"200000000003", "200000000004"}
    assert all(len(v) == 7 for v in by_rid.values())
    # All 14 accepted photos have distinct SHA-256 hashes
    shas = [it["sha256"] for it in mf["accepted_items"]]
    assert len(set(shas)) == 14
    assert mf["review_link_audit"]["broken_links"] == 0
