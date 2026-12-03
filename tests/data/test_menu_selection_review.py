"""Tests for reusable Retty menu Keep/Exclude review server, atomic persistence,
import/export validation, XSS/path-allowlist safety, and source->crop selection filter.
All tests run against isolated tmp_path fixtures and never touch production decisions.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess
import threading
import urllib.error
import urllib.request

from PIL import Image
import pytest

from src.data.menu_selection_review import (
    REVIEW_HTML_PAGE,
    DecisionStore,
    build_retty_all_menus_catalog,
    create_review_server,
    filter_records_by_selection_manifest,
    find_free_localhost_port,
)


def _write_img(path: Path, color: tuple[int, int, int]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (400, 300), color).save(path, format="JPEG")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_fixture_collections(tmp_path: Path) -> tuple[Path, list[dict]]:
    # 1. Pilot20: 1 accepted photo (will be duplicated into first300!) + 1 non_qualifying
    p_dir = tmp_path / "data/raw/retty_menu_pilot_20"
    sha_pilot = _write_img(p_dir / "accepted/retty_101_1.jpg", (240, 230, 220))
    sha_p_nonq = _write_img(p_dir / "non_qualifying/retty_102_2.jpg", (100, 110, 120))
    (p_dir / "manifest.json").write_text(json.dumps({
        "accepted_items": [{
            "restaurant_id": "101", "photo_id": "1", "namespaced_id": "retty/101/1",
            "image_rel": "accepted/retty_101_1.jpg", "sha256": sha_pilot, "width": 400, "height": 300, "provider": "retty",
        }],
        "non_qualifying_items": [{
            "restaurant_id": "102", "photo_id": "2", "namespaced_id": "retty/102/2",
            "image_rel": "non_qualifying/retty_102_2.jpg", "sha256": sha_p_nonq, "width": 400, "height": 300,
            "provider": "retty", "decision_reason": "no_yolo_detections",
        }],
    }), encoding="utf-8")

    # 2. First300: imported pilot copy + 1 VLM-NON_MENU train + 1 VLM-MENU heldout VAL + 1 derived crop (must be excluded!)
    f_dir = tmp_path / "data/raw/retty_menu_first300"
    (f_dir / "accepted").mkdir(parents=True, exist_ok=True)
    (f_dir / "accepted/retty_101_1.jpg").write_bytes((p_dir / "accepted/retty_101_1.jpg").read_bytes())
    sha_nonmenu = _write_img(f_dir / "accepted/retty_201_3.jpg", (200, 180, 160))
    sha_val = _write_img(f_dir / "accepted/retty_202_4.jpg", (180, 200, 220))
    sha_crop = _write_img(f_dir / "crops/accepted/crop_bad.jpg", (50, 50, 50))
    (f_dir / "manifest.json").write_text(json.dumps({
        "accepted_items": [
            {"restaurant_id": "101", "photo_id": "1", "namespaced_id": "retty/101/1", "image_rel": "accepted/retty_101_1.jpg", "sha256": sha_pilot, "width": 400, "height": 300, "provider": "retty", "imported_from_pilot": True},
            {"restaurant_id": "201", "photo_id": "3", "namespaced_id": "retty/201/3", "image_rel": "accepted/retty_201_3.jpg", "sha256": sha_nonmenu, "width": 400, "height": 300, "provider": "retty"},
            {"restaurant_id": "202", "photo_id": "4", "namespaced_id": "retty/202/4", "image_rel": "accepted/retty_202_4.jpg", "sha256": sha_val, "width": 400, "height": 300, "provider": "retty"},
            {"restaurant_id": "999", "photo_id": "9", "namespaced_id": "retty/999/9", "image_rel": "crops/accepted/crop_bad.jpg", "sha256": sha_crop, "width": 400, "height": 300, "provider": "retty"},
        ],
        "non_qualifying_items": [],
    }), encoding="utf-8")

    sq_p = tmp_path / "sq.jsonl"
    sq_p.write_text("\n".join([
        json.dumps({"restaurant_id": "101", "sha256": sha_pilot, "split": "train", "status": "MENU", "initial_status": "MENU", "reason": "good menu"}),
        json.dumps({"restaurant_id": "201", "sha256": sha_nonmenu, "split": "train", "status": "NON_MENU", "initial_status": "NON_MENU", "reason": "food dish"}),
        json.dumps({"restaurant_id": "202", "sha256": sha_val, "split": "val", "status": "MENU", "initial_status": "MENU", "reason": "val menu"}),
    ]) + "\n", encoding="utf-8")

    sp_p = tmp_path / "splits.json"
    sp_p.write_text(json.dumps({"restaurant_to_split": {"101": "train", "201": "train", "202": "val"}}), encoding="utf-8")

    cols = [
        {"batch_id": "pilot20", "collection_name": "retty_menu_pilot_20", "raw_dir": p_dir, "screening_jsonl": None, "splits_json": None},
        {"batch_id": "first300", "collection_name": "retty_menu_first300", "raw_dir": f_dir, "screening_jsonl": sq_p, "splits_json": sp_p},
    ]
    return tmp_path / "review", cols


def _http_req(url: str, *, method: str = "GET", body: dict | None = None, token: str = "") -> tuple[int, bytes]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    headers["X-Review-Token"] = token
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def test_catalog_dedup_nonmenu_nonqualifying_and_excludes_crops(tmp_path: Path):
    review_root, cols = _make_fixture_collections(tmp_path)
    cat, audit = build_retty_all_menus_catalog(repo_root=tmp_path, review_root=review_root, collections=cols)

    # 3 unique accepted (pilot deduped, crop excluded) + 1 non_qualifying = 4 total
    assert audit["unique_accepted"] == 3
    assert audit["unique_non_qualifying"] == 1
    assert audit["unique_total"] == 4
    assert audit["dedup_aliases_merged"] == 1
    assert audit["missing_files_count"] == 0

    pilot_item = next(x for x in cat["items"] if x["restaurant_id"] == "101")
    assert len(pilot_item["aliases"]) == 2
    assert set(pilot_item["batches"]) == {"pilot20", "first300"}
    assert pilot_item["primary_batch"] == "first300"
    assert pilot_item["split"] == "train"

    nonmenu_item = next(x for x in cat["items"] if x["restaurant_id"] == "201")
    assert nonmenu_item["vlm_status"] == "NON_MENU"

    nonq_item = next(x for x in cat["items"] if x["restaurant_id"] == "102")
    assert nonq_item["pool"] == "non_qualifying"


def test_http_server_persistence_concurrency_import_and_security(tmp_path: Path):
    review_root, cols = _make_fixture_collections(tmp_path)
    cat, _ = build_retty_all_menus_catalog(repo_root=tmp_path, review_root=review_root, collections=cols)
    store = DecisionStore(review_root, cat)
    port = find_free_localhost_port(preferred=0)
    srv = create_review_server(store, host="127.0.0.1", port=port)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # 1. XSS safety check on served HTML (zero innerHTML usage)
        st, html_bytes = _http_req(f"{base}/")
        assert st == 200
        assert "innerHTML" not in REVIEW_HTML_PAGE
        assert "innerHTML" not in html_bytes.decode("utf-8")

        # 2. Path allowlisting: traversal & unknown SHA -> 404
        st_bad, _ = _http_req(f"{base}/api/photo/..%2F..%2Fdecisions.json")
        assert st_bad == 404
        st_unk, _ = _http_req(f"{base}/api/photo/deadbeef")
        assert st_unk == 404

        # 3. Valid original & thumbnail GETs
        sha_train = next(x["photo_sha256"] for x in cat["items"] if x["restaurant_id"] == "101")
        sha_val = next(x["photo_sha256"] for x in cat["items"] if x["restaurant_id"] == "202")
        sha_nonmenu = next(x["photo_sha256"] for x in cat["items"] if x["restaurant_id"] == "201")
        assert _http_req(f"{base}/api/photo/{sha_train}")[0] == 200
        assert _http_req(f"{base}/api/thumb/{sha_train}")[0] == 200

        assert _http_req(f"{base}/api/decision", method="POST", body={})[0] == 403

        # 4. Concurrent updates do not lose choices
        def _post_dec(args):
            sha, dec, note = args
            return _http_req(f"{base}/api/decision", method="POST", token=srv.write_token, body={"photo_sha256": sha, "decision": dec, "note": note})

        with ThreadPoolExecutor(max_workers=3) as ex:
            res = list(ex.map(_post_dec, [
                (sha_train, "keep", "great menu"),
                (sha_val, "keep", "heldout val keep"),
                (sha_nonmenu, "exclude", "<script>alert(1)</script>"),
            ]))
        assert all(code == 200 for code, _ in res)

        # 5. Clear save error on invalid decision (400, not fake success)
        bad_code, bad_body = _http_req(f"{base}/api/decision", method="POST", token=srv.write_token, body={"photo_sha256": sha_train, "decision": "invalid_choice"})
        assert bad_code == 400 and json.loads(bad_body)["ok"] is False

        # 6. Heldout val kept NEVER becomes effective_next_train_photos!
        st_code, st_body = _http_req(f"{base}/api/state")
        assert st_code == 200
        st_data = json.loads(st_body)
        assert st_data["summary"]["keep"] == 2
        assert st_data["summary"]["exclude"] == 1
        assert st_data["summary"]["effective_next_train_photos"] == 1  # ONLY sha_train, NOT sha_val!
        assert st_data["summary"]["heldout_retained_photos"] == 1

        # 7. Export JSON & CSV + strict invalid import rejection (unknown ID / mismatched SHA)
        exp_code, exp_bytes = _http_req(f"{base}/api/export.json?scope=reviewed")
        assert exp_code == 200
        exp_obj = json.loads(exp_bytes)
        assert len(exp_obj["decisions"]) == 3

        csv_code, csv_bytes = _http_req(f"{base}/api/export.csv?scope=all")
        assert csv_code == 200 and "photo_sha256" in csv_bytes.decode("utf-8")

        bad_imp = dict(exp_obj)
        bad_imp["decisions"] = {"nonexistent_sha": {"decision": "keep"}}
        imp_code, _ = _http_req(f"{base}/api/import", method="POST", token=srv.write_token, body=bad_imp)
        assert imp_code == 400
    finally:
        srv.shutdown()
        srv.server_close()

    # 8. Restart persistence: reload DecisionStore from disk
    store2 = DecisionStore(review_root, cat)
    st2 = store2.get_state_payload()
    assert st2["decisions"][sha_train]["decision"] == "keep"
    assert st2["decisions"][sha_nonmenu]["decision"] == "exclude"
    assert st2["summary"]["effective_next_train_photos"] == 1


def test_source_to_crop_selection_filter_modes_and_isolation(tmp_path: Path):
    review_root, cols = _make_fixture_collections(tmp_path)
    cat, _ = build_retty_all_menus_catalog(repo_root=tmp_path, review_root=review_root, collections=cols)
    store = DecisionStore(review_root, cat)

    sha_train_keep = next(x["photo_sha256"] for x in cat["items"] if x["restaurant_id"] == "101")
    sha_train_excl = next(x["photo_sha256"] for x in cat["items"] if x["restaurant_id"] == "201")
    sha_val_keep = next(x["photo_sha256"] for x in cat["items"] if x["restaurant_id"] == "202")

    store.set_decision(sha_train_keep, "keep")
    store.set_decision(sha_train_excl, "exclude")
    store.set_decision(sha_val_keep, "keep")  # heldout VAL!

    records = [
        # Derived crop + augmented view of kept train photo (via pilot alias!) -> KEPT
        {"record_id": "retty_101_c1", "provider": "retty", "source": "retty300", "source_sha256": sha_train_keep},
        {"record_id": "retty_101_c1_aug2", "provider": "retty", "source": "retty300", "namespaced_id": "retty/101/1"},
        # Derived crop + augmented view of excluded train photo -> EXCLUDED (no leak!)
        {"record_id": "retty_201_c1", "provider": "retty", "source": "retty300", "source_sha256": sha_train_excl},
        {"record_id": "retty_201_c1_aug1", "provider": "retty", "source": "retty300", "restaurant_id": "201", "photo_id": "3"},
        # Heldout val photo marked Keep -> BLOCKED from TRAIN!
        {"record_id": "retty_202_c1", "provider": "retty", "source": "retty300", "source_sha256": sha_val_keep},
        # Out-of-scope Tabelog record with SAME restaurant_id="201" -> PRESERVED UNTOUCHED (no cross-provider merge!)
        {"record_id": "tabelog_201_c1", "provider": "tabelog", "source": "tabelog500", "restaurant_id": "201"},
    ]

    kept, audit = filter_records_by_selection_manifest(records, store.manifest_path, target_split="train")
    kept_ids = [r["record_id"] for r in kept]
    assert kept_ids == ["retty_101_c1", "retty_101_c1_aug2", "tabelog_201_c1"]
    assert audit["heldout_blocked_from_train"] == 1
    assert audit["out_of_scope_preserved"] == 1
    assert audit["excluded_records"] == 3

    # Unresolved in-scope Retty crop must raise when raise_on_unresolved=True
    with pytest.raises(ValueError, match="missing exact source photo association"):
        filter_records_by_selection_manifest(
            [{"record_id": "retty_orphan_c1", "provider": "retty", "source": "retty300"}],
            store.manifest_path,
            target_split="train",
            raise_on_unresolved=True,
        )


def test_new_retty_batch_outside_catalog_and_wrong_photo_id_same_restaurant(tmp_path: Path):
    review_root, cols = _make_fixture_collections(tmp_path)
    cat, _ = build_retty_all_menus_catalog(repo_root=tmp_path, review_root=review_root, collections=cols)
    store = DecisionStore(review_root, cat)
    sha_train_keep = next(x["photo_sha256"] for x in cat["items"] if x["restaurant_id"] == "101")
    store.set_decision(sha_train_keep, "keep")

    # 1. Future Retty batch outside catalog (different photo & source batch) MUST be preserved untouched!
    future_rec = {
        "record_id": "retty_future400_99999_c1",
        "provider": "retty",
        "source": "retty_future_batch_400",
        "restaurant_id": "99999",
        "photo_id": "88888",
        "source_sha256": "f" * 64,
        "split": "train",
    }
    kept, audit = filter_records_by_selection_manifest([future_rec], store.manifest_path, target_split="train")
    assert len(kept) == 1 and kept[0]["record_id"] == future_rec["record_id"]
    assert audit["out_of_scope_preserved"] == 1
    assert audit["unresolved_in_scope_count"] == 0

    # 2. Wrong photo_id for the SAME restaurant_id="101" claiming known scoped batch MUST NOT
    #    silently fall back to restaurant_id="101"'s keep decision!
    wrong_pid_scoped = {
        "record_id": "retty_101_wrong_photo",
        "provider": "retty",
        "source": "retty300",
        "restaurant_id": "101",
        "photo_id": "999999",  # catalog only has photo_id="1" for restaurant 101!
        "split": "train",
    }
    with pytest.raises(ValueError, match="missing exact source photo association"):
        filter_records_by_selection_manifest([wrong_pid_scoped], store.manifest_path, target_split="train", raise_on_unresolved=True)


def test_unknown_split_kept_not_effective_train_and_record_val_blocked(tmp_path: Path):
    review_root, cols = _make_fixture_collections(tmp_path)
    cat, _ = build_retty_all_menus_catalog(repo_root=tmp_path, review_root=review_root, collections=cols)
    store = DecisionStore(review_root, cat)

    # Mark non_qualifying (split="unassigned") as keep -> MUST NOT count as effective_next_train_photos!
    sha_nonq = next(x["photo_sha256"] for x in cat["items"] if x["restaurant_id"] == "102")
    res = store.set_decision(sha_nonq, "keep")
    assert res["summary"]["keep"] == 1
    assert res["summary"]["effective_next_train_photos"] == 0
    mf = json.loads(store.manifest_path.read_text(encoding="utf-8"))
    assert mf["photos"][sha_nonq]["effective_for_next_train"] is False
    assert mf["photos"][sha_nonq]["needs_split_assignment"] is True

    # Mark train photo as keep, but pass a record whose own split="val" -> MUST STILL BE BLOCKED from train!
    sha_train = next(x["photo_sha256"] for x in cat["items"] if x["restaurant_id"] == "101")
    store.set_decision(sha_train, "keep")
    rec_val = {"record_id": "retty_101_val_override", "provider": "retty", "source": "retty300", "source_sha256": sha_train, "split": "val"}
    kept, audit = filter_records_by_selection_manifest([rec_val], store.manifest_path, target_split="train")
    assert kept == []
    assert audit["heldout_blocked_from_train"] == 1


def test_stale_or_corrupt_ledger_refuses_silent_reset_on_restart(tmp_path: Path):
    review_root, cols = _make_fixture_collections(tmp_path)
    cat, _ = build_retty_all_menus_catalog(repo_root=tmp_path, review_root=review_root, collections=cols)
    store = DecisionStore(review_root, cat)
    sha_train = next(x["photo_sha256"] for x in cat["items"] if x["restaurant_id"] == "101")
    store.set_decision(sha_train, "keep", "important user choice")

    # 1. Corrupt catalog_sha256 on disk -> restart must FAIL clearly and NOT overwrite decisions.json!
    raw = json.loads(store.decisions_path.read_text(encoding="utf-8"))
    raw["catalog_sha256"] = "0" * 64
    stale_text = json.dumps(raw, indent=2) + "\n"
    store.decisions_path.write_text(stale_text, encoding="utf-8")
    with pytest.raises(ValueError, match="Stale decisions ledger"):
        DecisionStore(review_root, cat)
    # File on disk must remain untouched (no silent reset!)
    assert store.decisions_path.read_text(encoding="utf-8") == stale_text

    # 2. Unknown photo_sha256 in ledger -> must FAIL clearly!
    raw["catalog_sha256"] = cat["catalog_sha256"]
    raw["decisions"]["deadbeef" * 8] = {"decision": "keep", "note": ""}
    store.decisions_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown/stale photo_sha256"):
        DecisionStore(review_root, cat)


def test_cross_origin_and_non_json_post_rejected(tmp_path: Path):
    review_root, cols = _make_fixture_collections(tmp_path)
    cat, _ = build_retty_all_menus_catalog(repo_root=tmp_path, review_root=review_root, collections=cols)
    store = DecisionStore(review_root, cat)
    port = find_free_localhost_port(preferred=0)
    srv = create_review_server(store, host="127.0.0.1", port=port)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    sha_train = next(x["photo_sha256"] for x in cat["items"] if x["restaurant_id"] == "101")
    try:
        # Cross-origin POST -> 403 Forbidden
        req_x = urllib.request.Request(
            f"{base}/api/decision",
            data=json.dumps({"photo_sha256": sha_train, "decision": "keep"}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Origin": "https://evil.example"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_x:
            urllib.request.urlopen(req_x, timeout=5)
        assert exc_x.value.code == 403

        # Non-JSON Content-Type POST -> 415 Unsupported Media Type
        req_ct = urllib.request.Request(
            f"{base}/api/decision",
            data=b"photo_sha256=abc&decision=keep",
            headers={"Content-Type": "text/plain"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_ct:
            urllib.request.urlopen(req_ct, timeout=5)
        assert exc_ct.value.code == 415
    finally:
        srv.shutdown()
        srv.server_close()


def test_frontend_js_deferred_fetch_a_to_b_and_rapid_same_photo_ordering():
    """Execute the actual REVIEW_HTML_PAGE <script> in Node with a mock DOM and deferred fetch:
    1) A Keep -> Next B (with unsaved note on B) -> A resolves:
       A gets 'keep', B stays unreviewed, B's unsaved note is NOT clobbered!
    2) Rapid same-photo Keep -> Exclude on B:
       serialized FIFO writeQueue sends Keep then Exclude and finishes on 'exclude'!
    """
    m = re.search(r"<script>(.*?)</script>", REVIEW_HTML_PAGE, re.S)
    assert m is not None
    script_src = m.group(1)

    harness = r"""
const elements = {};
function makeEl(id, tag) {
  const el = {
    id, tagName: tag || "DIV", value: "", textContent: "", className: "",
    style: {}, dataset: {}, disabled: false, href: "", src: "", alt: "",
    children: [], listeners: {},
    addEventListener(ev, fn) { (this.listeners[ev] ||= []).push(fn); },
    click() { for (const fn of (this.listeners.click || [])) fn({ preventDefault() {} }); },
    appendChild(ch) { this.children.push(ch); },
    replaceChildren() { this.children = []; },
    removeAttribute(k) { delete this[k]; },
  };
  if (id) elements[id] = el;
  return el;
}
for (const id of [
  "countsText","savePill","qSearch","fPool","fBatch","fSplit","fVlm","fDec",
  "btnNextUnrev","selMode","trainCountInfo","btnExpAllJson","btnExpRevJson",
  "btnExpCsv","btnImport","fileImport","grid","btnPrevPage","pageInfo","btnNextPage",
  "viewer","vTitle","btnPrevItem","btnNextItem","btnZoom","linkFull","vImg",
  "btnKeep","btnExclude","btnUnrev","vNote","btnSave","vWarn","vMeta"
]) makeEl(id);
elements.fPool.value = "accepted";
elements.fBatch.value = "all";
elements.fSplit.value = "all";
elements.fVlm.value = "all";
elements.fDec.value = "all";
elements.selMode.value = "only_marked_keep";

global.document = {
  activeElement: null,
  getElementById: (id) => elements[id],
  createElement: (tag) => makeEl(null, tag.toUpperCase()),
  addEventListener: () => {},
};
global.location = { hash: "", href: "http://127.0.0.1:8780/" };
global.history = { replaceState: (_a, _b, h) => { global.location.hash = h; } };

const SHA_A = "a".repeat(64);
const SHA_B = "b".repeat(64);
const initPayload = {
  schema_version: "menu_selection_decisions_v1",
  catalog_sha256: "c".repeat(64),
  revision: 0,
  selection_mode: "only_marked_keep",
  summary: { total_unique_photos: 2, keep: 0, exclude: 0, unreviewed: 2, effective_next_train_photos: 0, heldout_retained_photos: 0 },
  decisions: {},
  items: [
    { photo_sha256: SHA_A, primary_batch: "first300", batches: ["first300"], pool: "accepted", split: "train", vlm_status: "MENU", vlm_initial_status: "MENU", vlm_reason: "", restaurant_id: "101", photo_id: "1", namespaced_id: "retty/101/1", restaurant_name: "A", width: 100, height: 100, aliases: [] },
    { photo_sha256: SHA_B, primary_batch: "first300", batches: ["first300"], pool: "accepted", split: "train", vlm_status: "MENU", vlm_initial_status: "MENU", vlm_reason: "", restaurant_id: "102", photo_id: "2", namespaced_id: "retty/102/2", restaurant_name: "B", width: 100, height: 100, aliases: [] },
  ],
};

let serverRev = 0;
const serverLog = [];
const deferredPosts = [];

global.fetch = (url, opts) => {
  if (url === "/api/state") {
    return Promise.resolve({ ok: true, status: 200, json: async () => JSON.parse(JSON.stringify(initPayload)) });
  }
  if (url === "/api/decision") {
    const body = JSON.parse(opts.body);
    serverLog.push(body);
    return new Promise((resolve) => {
      deferredPosts.push({
        body,
        finish: () => {
          serverRev += 1;
          resolve({
            ok: true, status: 200,
            json: async () => ({
              ok: true, photo_sha256: body.photo_sha256, decision: body.decision, note: body.note,
              revision: serverRev, updated_at_utc: "2026-11-22T00:00:00Z",
              summary: { total_unique_photos: 2, keep: 1, exclude: 0, unreviewed: 1, effective_next_train_photos: 1, heldout_retained_photos: 0 },
            }),
          });
        },
      });
    });
  }
  throw new Error("Unexpected fetch: " + url);
};

// Run actual page script
__SCRIPT_SRC__

async function tick() { for (let i = 0; i < 6; i++) await Promise.resolve(); }

(async () => {
  await tick();
  // Currently viewing A. Type note on A and click Keep (deferred fetch!)
  elements.vNote.value = "note for A";
  elements.btnKeep.click();
  await tick();
  if (deferredPosts.length !== 1 || deferredPosts[0].body.photo_sha256 !== SHA_A) {
    throw new Error("Expected first POST for SHA_A");
  }

  // BEFORE A's fetch resolves, navigate Next to B and type an unsaved note on B!
  elements.btnNextItem.click();
  elements.vNote.value = "unsaved draft for B";

  // Now resolve A's fetch!
  deferredPosts.shift().finish();
  await tick();

  // Assert B's unsaved note was NOT clobbered and B is NOT marked keep!
  if (elements.vNote.value !== "unsaved draft for B") {
    throw new Error("B unsaved note was clobbered: " + elements.vNote.value);
  }
  if (elements.btnKeep.className.includes(" on")) {
    throw new Error("B was wrongly marked Keep when A's deferred fetch resolved!");
  }

  // Test 2: Rapid same-photo Keep -> Exclude on B!
  elements.btnKeep.click();
  elements.btnExclude.click();
  await tick();
  // Because writes are serialized in writeQueue, only Keep should be in-flight first!
  if (deferredPosts.length !== 1 || deferredPosts[0].body.decision !== "keep" || deferredPosts[0].body.photo_sha256 !== SHA_B) {
    throw new Error("Expected serialized Keep first for SHA_B, got: " + JSON.stringify(deferredPosts.map(d => d.body)));
  }
  deferredPosts.shift().finish();
  await tick();
  // Now Exclude must be dispatched second!
  if (deferredPosts.length !== 1 || deferredPosts[0].body.decision !== "exclude" || deferredPosts[0].body.photo_sha256 !== SHA_B) {
    throw new Error("Expected serialized Exclude second for SHA_B, got: " + JSON.stringify(deferredPosts.map(d => d.body)));
  }
  deferredPosts.shift().finish();
  await tick();

  // Verify final UI state on B is Exclude and serverLog order is [A:keep, B:keep, B:exclude]
  if (!elements.btnExclude.className.includes(" on") || elements.btnKeep.className.includes(" on")) {
    throw new Error("Final B button state wrong: excl=" + elements.btnExclude.className + " keep=" + elements.btnKeep.className);
  }
  const order = serverLog.map(x => `${x.photo_sha256[0]}:${x.decision}`);
  if (JSON.stringify(order) !== JSON.stringify(["a:keep", "b:keep", "b:exclude"])) {
    throw new Error("Wrong server order: " + JSON.stringify(order));
  }
  console.log("JS_REGRESSION_PASS", JSON.stringify(order));
})().catch((e) => { console.error(e); process.exit(1); });
""".replace("__SCRIPT_SRC__", script_src)

    res = subprocess.run(["node", "-e", harness], capture_output=True, text=True, check=False, timeout=15)
    assert res.returncode == 0, f"Node JS test failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "JS_REGRESSION_PASS" in res.stdout
