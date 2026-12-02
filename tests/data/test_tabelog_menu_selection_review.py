"""Focused offline unit tests for the generalized Tabelog all-menus Keep/Exclude
review catalog, conservative held-out split conflict resolution, cross-provider isolation,
restart persistence, and throwaway HTTP server verification.
"""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from src.data.menu_selection_review import (
    DecisionStore,
    build_tabelog_all_menus_catalog,
    create_review_server,
    filter_records_by_selection_manifest,
    find_free_localhost_port,
)


def _write_img(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (120, 90)) -> str:
    import hashlib

    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", size, color)
    im.save(path, format="JPEG", quality=92)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_synthetic_tabelog_workspace(tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    repo = tmp_path / "repo"
    raw = repo / "data/raw"
    proc = repo / "data/processed/recognition"

    # 1. quality200: 2 images (r1 train, r2 val); r1 also appears in test100 -> split conflict!
    q200 = raw / "tabelog_menu_quality_200_20261120"
    sha_r1 = _write_img(q200 / "menu_13000111.jpg", (220, 40, 40))
    sha_r2 = _write_img(q200 / "menu_13000222.jpg", (40, 200, 40))
    (q200 / "manifest.json").write_text(
        json.dumps(
            {
                "requested_restaurants": 200,
                "images": [
                    {"restaurant_id": "13000111", "restaurant_name": "R1", "photo_id": "p1", "image": "menu_13000111.jpg", "sha256": sha_r1},
                    {"restaurant_id": "13000222", "restaurant_name": "R2", "photo_id": "p2", "image": "menu_13000222.jpg", "sha256": sha_r2},
                    {"restaurant_id": "13000999", "restaurant_name": "Missing", "photo_id": "p9", "image": "menu_missing.jpg", "sha256": "0" * 64},
                ],
            }
        ),
        encoding="utf-8",
    )
    # Metadata-only rejected candidates JSONL
    (q200 / "rejected_candidates.jsonl").write_text('{"id":"x1"}\n{"id":"x2"}\n', encoding="utf-8")

    # Splits + VLM screening for q200
    sp200 = proc / "tabelog_quality200_vlm_20261121/splits/restaurant_splits_20261121.json"
    sp200.parent.mkdir(parents=True, exist_ok=True)
    sp200.write_text(
        json.dumps({"restaurant_to_split": {"13000111": "train", "13000222": "val"}}),
        encoding="utf-8",
    )
    sq200 = proc / "tabelog_quality200_vlm_20261121/page_screening/source_quality.jsonl"
    sq200.parent.mkdir(parents=True, exist_ok=True)
    sq200.write_text(
        json.dumps({"restaurant_id": "13000111", "sha256": sha_r1, "status": "MENU", "split": "train", "reason": "ok"}) + "\n"
        + json.dumps({"restaurant_id": "13000222", "sha256": sha_r2, "status": "NON_MENU", "split": "val", "reason": "sign"}) + "\n",
        encoding="utf-8",
    )

    # 2. test100: duplicate of r1 (creates train vs test split conflict!) + unique r3 (test)
    t100 = raw / "tabelog_test_100"
    t100.mkdir(parents=True, exist_ok=True)
    (t100 / "menu_13000111_dup.jpg").write_bytes((q200 / "menu_13000111.jpg").read_bytes())
    sha_r3 = _write_img(t100 / "menu_27000333.jpg", (40, 40, 220))
    (t100 / "manifest.json").write_text(
        json.dumps(
            {
                "requested_restaurants": 100,
                "images": [
                    {"restaurant_id": "13000111", "photo_id": "p1_dup", "image": "menu_13000111_dup.jpg", "sha256": sha_r1},
                    {"restaurant_id": "27000333", "photo_id": "p3", "image": "menu_27000333.jpg", "sha256": sha_r3},
                ],
            }
        ),
        encoding="utf-8",
    )

    # 3. quality500: clean train photo r4
    q500 = raw / "tabelog_menu_quality_500_20261121"
    sha_r4 = _write_img(q500 / "menu_14000444.jpg", (200, 180, 30))
    (q500 / "manifest.json").write_text(
        json.dumps(
            {
                "requested_restaurants": 500,
                "images": [
                    {"restaurant_id": "14000444", "restaurant_name": "R4", "photo_id": "p4", "image": "menu_14000444.jpg", "sha256": sha_r4},
                ],
            }
        ),
        encoding="utf-8",
    )
    sp500 = proc / "tabelog_quality500_vlm_20261121/splits/restaurant_splits_20261121.json"
    sp500.parent.mkdir(parents=True, exist_ok=True)
    sp500.write_text(json.dumps({"restaurant_to_split": {"14000444": "train"}}), encoding="utf-8")

    # 4. quality1000: target 1000, 0 actual local images (must NOT count 1000!)
    q1000 = raw / "tabelog_menu_quality_1000_20261121"
    q1000.mkdir(parents=True, exist_ok=True)
    (q1000 / "manifest.json").write_text(json.dumps({"requested_restaurants": 1000, "images": []}), encoding="utf-8")
    (q1000 / "rejected_candidates.jsonl").write_text('{"id":"q1000_rej"}\n', encoding="utf-8")

    # 5. tabelog_menus: 1 unassigned legacy menu + 1 saved rejected/ photo + contact_sheet (must be ignored)
    tm = raw / "tabelog_menus"
    sha_leg = _write_img(tm / "menu_13000555.jpg", (180, 40, 200))
    sha_rej = _write_img(tm / "rejected/menu_13000666.jpg", (100, 100, 100))
    _write_img(tm / "contact_sheet_001.jpg", (255, 255, 255))
    (tm / "manifest.json").write_text(
        json.dumps(
            {
                "requested_restaurants": 400,
                "images": [
                    {"restaurant_id": "13000555", "photo_id": "p5", "image": "menu_13000555.jpg", "sha256": sha_leg, "menu_visual_review": "passed"},
                ],
            }
        ),
        encoding="utf-8",
    )
    (tm / "review_rejections.json").write_text(json.dumps({"13000666": {"reason": "blurry_exterior"}}), encoding="utf-8")

    # 6. tabelog_selected_menu_manual/16112026 + yolo_crops (crops must be ignored!)
    man = raw / "tabelog_selected_menu_manual/16112026"
    sha_man = _write_img(man / "manual_a.jpg", (30, 180, 180))
    _write_img(man / "yolo_crops/crops_display/manual_a__line01.png", (10, 10, 10))

    # 7. tabelog_interiors: separated into non_menu_interiors + non_menu_interiors_rejected
    ti = raw / "tabelog_interiors"
    sha_int = _write_img(ti / "interior_13000777.jpg", (150, 120, 80))
    sha_int_rej = _write_img(ti / "rejected/interior_13000888.jpg", (90, 70, 50))
    (ti / "manifest.json").write_text(
        json.dumps(
            {
                "requested_restaurants": 200,
                "images": [
                    {"restaurant_id": "13000777", "photo_id": "pi7", "image": "interior_13000777.jpg", "sha256": sha_int},
                ],
            }
        ),
        encoding="utf-8",
    )

    return repo, {
        "sha_r1_conflict": sha_r1,
        "sha_r2_val": sha_r2,
        "sha_r3_test": sha_r3,
        "sha_r4_train": sha_r4,
        "sha_leg_unassigned": sha_leg,
        "sha_rej": sha_rej,
        "sha_man": sha_man,
        "sha_int": sha_int,
        "sha_int_rej": sha_int_rej,
    }


def test_tabelog_catalog_dedup_split_conflict_missing_and_pools(tmp_path: Path) -> None:
    repo, shas = _build_synthetic_tabelog_workspace(tmp_path)
    review_root = tmp_path / "tabelog_review"
    catalog, audit = build_tabelog_all_menus_catalog(
        repo_root=repo,
        review_root=review_root,
        generate_thumbnails=True,
    )

    # 9 unique original photos (10 raw records minus 1 exact SHA dup); crops & contact_sheet excluded; quality1000=0!
    assert catalog["provider"] == "tabelog"
    assert catalog["scope_providers"] == ["tabelog"]
    assert catalog["total_unique_photos"] == 9
    assert audit["dedup_aliases_merged"] == 1
    assert audit["missing_files_count"] == 1
    assert "menu_missing.jpg" in audit["missing_files"][0]
    assert audit["metadata_only_rejected_candidates_total"] == 3
    assert audit["per_collection_stats"]["tabelog_menu_quality_1000_20261121"]["actual_local_files_loaded"] == 0
    assert audit["per_collection_stats"]["tabelog_menu_quality_1000_20261121"]["requested_target"] == 1000

    # Split conflict: r1 appeared in quality200 (train) AND test100 (test) -> conservatively resolved to test!
    assert audit["split_conflicts_count"] == 1
    items_by_sha = {x["photo_sha256"]: x for x in catalog["items"]}
    r1 = items_by_sha[shas["sha_r1_conflict"]]
    assert r1["split"] == "test"
    assert r1["split_conflict"] is True
    assert len(r1["aliases"]) == 2

    # Interiors strictly separated into non_menu_interiors* pools
    assert items_by_sha[shas["sha_int"]]["pool"] == "non_menu_interiors"
    assert items_by_sha[shas["sha_int_rej"]]["pool"] == "non_menu_interiors_rejected"
    assert items_by_sha[shas["sha_man"]]["pool"] == "manual_selected"
    assert items_by_sha[shas["sha_rej"]]["pool"] == "rejected"

    # Manual decisions start fresh Unreviewed in only_marked_keep mode
    store = DecisionStore(review_root, catalog)
    st = store.get_state_payload()
    assert st["selection_mode"] == "only_marked_keep"
    assert st["summary"]["unreviewed"] == 9
    assert st["summary"]["keep"] == 0

    # Mark Keep on: r4 (clean train), r1 (conflict->test), leg (unassigned)
    store.set_decision(shas["sha_r4_train"], "keep", "clean_menu")
    store.set_decision(shas["sha_r1_conflict"], "keep", "heldout_conflict")
    store.set_decision(shas["sha_leg_unassigned"], "keep", "needs_split")
    store.set_decision(shas["sha_r2_val"], "exclude", "non_menu")

    mf = json.loads(store.manifest_path.read_text(encoding="utf-8"))
    # ONLY r4 (clean train) becomes effective_for_next_train!
    assert mf["summary"]["effective_next_train_photos"] == 1
    assert mf["photos"][shas["sha_r4_train"]]["effective_for_next_train"] is True
    assert mf["photos"][shas["sha_r1_conflict"]]["effective_for_next_train"] is False
    assert mf["photos"][shas["sha_r1_conflict"]]["is_heldout"] is True
    assert mf["photos"][shas["sha_leg_unassigned"]]["effective_for_next_train"] is False
    assert mf["photos"][shas["sha_leg_unassigned"]]["needs_split_assignment"] is True

    # Restart persistence: reload DecisionStore from disk and verify exact state
    store2 = DecisionStore(review_root, catalog)
    assert store2.get_state_payload()["revision"] == st["revision"] + 4
    assert store2.get_state_payload()["decisions"][shas["sha_r4_train"]]["decision"] == "keep"


def test_tabelog_provider_isolation_and_cross_provider_same_restaurant_id(tmp_path: Path) -> None:
    repo, shas = _build_synthetic_tabelog_workspace(tmp_path)
    review_root = tmp_path / "tabelog_review"
    catalog, _ = build_tabelog_all_menus_catalog(repo_root=repo, review_root=review_root, generate_thumbnails=False)
    store = DecisionStore(review_root, catalog)
    store.set_decision(shas["sha_r4_train"], "keep", "")
    # r2 is excluded/unreviewed

    # Mix Tabelog in-scope crops, Retty crop with SAME restaurant_id as r4/r1, and future out-of-catalog Tabelog batch
    records = [
        # Tabelog kept train -> KEEP
        {"crop_id": "tb_keep", "provider": "tabelog", "source": "tabelog500", "source_sha256": shas["sha_r4_train"], "restaurant_id": "14000444", "split": "train"},
        # Tabelog unreviewed/excluded train -> EXCLUDE
        {"crop_id": "tb_excl", "provider": "tabelog", "source": "tabelog_menus", "source_sha256": shas["sha_leg_unassigned"], "restaurant_id": "13000555", "split": "train"},
        # Tabelog heldout conflict -> BLOCKED from train
        {"crop_id": "tb_held", "provider": "tabelog", "source": "tabelog200", "source_sha256": shas["sha_r1_conflict"], "restaurant_id": "13000111", "split": "train"},
        # Retty crop with SAME restaurant_id "13000111" -> MUST pass through untouched!
        {"crop_id": "retty_same_rid", "provider": "retty", "source": "retty_next300", "restaurant_id": "13000111", "photo_id": "rp1", "split": "train"},
        # Future out-of-catalog Tabelog batch -> MUST pass through untouched!
        {"crop_id": "tb_future", "provider": "tabelog", "source": "tabelog_future_batch_2027", "restaurant_id": "99999999", "photo_id": "fp1", "split": "train"},
    ]
    kept, audit = filter_records_by_selection_manifest(records, store.manifest_path, target_split="train")
    kept_ids = [r["crop_id"] for r in kept]
    assert kept_ids == ["tb_keep", "retty_same_rid", "tb_future"]
    assert audit["heldout_blocked_from_train"] == 1
    assert audit["out_of_scope_preserved"] == 2
    assert audit["unresolved_in_scope_count"] == 0


def test_tabelog_throwaway_http_server_health_photo_thumb_and_security(tmp_path: Path) -> None:
    repo, shas = _build_synthetic_tabelog_workspace(tmp_path)
    review_root = tmp_path / "tabelog_http_fixture"
    catalog, _ = build_tabelog_all_menus_catalog(repo_root=repo, review_root=review_root, generate_thumbnails=True)
    store = DecisionStore(review_root, catalog)

    port = find_free_localhost_port(preferred=18881)
    srv = create_review_server(store, host="127.0.0.1", port=port)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # 1. Root HTML
        with urllib.request.urlopen(base + "/") as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "populateDynamicFilters" in html

        # 2. /api/health
        with urllib.request.urlopen(base + "/api/health") as resp:
            health = json.loads(resp.read().decode("utf-8"))
            assert health["ok"] is True
            assert health["provider"] == "tabelog"
            assert health["catalog_count"] == 9

        # 3. /api/photo & /api/thumb
        sha = shas["sha_r4_train"]
        with urllib.request.urlopen(f"{base}/api/photo/{sha}") as resp:
            assert resp.status == 200
            assert len(resp.read()) > 100
        with urllib.request.urlopen(f"{base}/api/thumb/{sha}") as resp:
            assert resp.status == 200
            assert len(resp.read()) > 100

        # 4. Export filename uses tabelog prefix
        with urllib.request.urlopen(base + "/api/export.json?scope=all") as resp:
            assert resp.status == 200
            cd = resp.headers.get("Content-Disposition", "")
            assert "tabelog_selection_all.json" in cd

        # 5. Cross-origin POST rejected with 403
        req = urllib.request.Request(
            base + "/api/decision",
            data=json.dumps({"photo_sha256": sha, "decision": "keep"}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Origin": "https://evil.example"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as ei:
            urllib.request.urlopen(req)
        assert ei.value.code == 403

        # 6. Non-JSON POST rejected with 415
        req2 = urllib.request.Request(
            base + "/api/decision",
            data=b"decision=keep",
            headers={"Content-Type": "text/plain"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as ei2:
            urllib.request.urlopen(req2)
        assert ei2.value.code == 415
    finally:
        srv.shutdown()
        srv.server_close()
