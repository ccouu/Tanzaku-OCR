"""Offline pipeline tests: no credentials, network, GPU or paid VLM calls."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image, ImageDraw
import pytest

from src.data.crop_canvas import pack_canvases
from src.data.ppocrv6_vlm_labeler import (
    crop_contract, parse_slots, run_vlm_labeling, _enrich_texts,
)
from src.data.source_page_screening import SCREENING_SCHEMA_VERSION, build_page_screening_prompt
from src.data.vlm_efficiency import ResultCache, VLMGateway, digest, image_identity, near_duplicate_pairs
from src.data.vlm_page_screening import screen_page


class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.models = self

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        assert self.responses, "Unexpected paid-call equivalent in offline test"
        result = self.responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return SimpleNamespace(text=result, usage_metadata=None)


def make_batch(root: Path, count=2, split="train"):
    root.mkdir(parents=True, exist_ok=True)
    crops = []
    for i in range(count):
        image = Image.new("RGB", (120, 40), "white")
        ImageDraw.Draw(image).rectangle((10 + i * 15, 5, 20 + i * 15, 30), fill="black")
        name = f"crop_{i}.png"
        image.save(root / name)
        crops.append({"crop_id": f"c{i}", "source_menu": "menu", "source_image": "source.png",
                      "detector_class": "dish_horizontal", "confidence": .9,
                      "is_vertical": False, "orientation_flag": 0, "display_crop": name,
                      "ctc_crop": name, "obb_polygon": [[0, 0], [120, 0], [120, 40], [0, 40]],
                      "split": split, "provider": "ppocrv6_small_poly960_v1"})
    pack_canvases(crops, root, include_hints=False)
    return crops


def labels(root):
    return [json.loads(s) for s in (root / "labeled_crops.jsonl").read_text(encoding="utf-8").splitlines()]


def test_cache_invalidation_and_corruption(tmp_path):
    cache = ResultCache(tmp_path)
    contract = {"model": "m", "prompt": "p", "pixels": "hash", "split": "train"}
    cache.put("test", contract, {"text": "料理"})
    assert cache.get("test", contract) == {"text": "料理"}
    for field in contract:
        assert cache.get("test", {**contract, field: "changed"}) is None
    path = tmp_path / "test" / (digest(contract) + ".json")
    obj = json.loads(path.read_text(encoding="utf-8"))
    obj["payload"]["text"] = "corrupted"
    path.write_text(json.dumps(obj), encoding="utf-8")
    assert cache.get("test", contract) is None


def test_slot_parser_keeps_good_slots_and_rejects_duplicates():
    parsed, errors = parse_slots("[01] | 魚 | OK\n[02] | 肉 | OK\n[02] | 米 | OK\n[99] | | NOISE", 2)
    assert parsed == {1: {"text": "魚", "status": "OK"}}
    assert "duplicate_slot:2" in errors and "orphan_slot" in errors
    parsed, _ = parse_slots("[01] | | OK\n[02] | 読めない | NOISE", 2)
    assert not parsed


def test_partial_canvas_only_repairs_missing_and_reuses_repacked_crops(tmp_path):
    crops = make_batch(tmp_path)
    client = FakeClient(["[01] | 魚 | OK", "[01] | 肉 | OK"])
    result = run_vlm_labeling(out_root=tmp_path, client=client, workers=1)
    assert result["api_calls"] == 2
    assert [r["text"] for r in labels(tmp_path)] == ["魚", "肉"]
    assert "exactly 1 lines" in client.calls[1]["contents"][0]
    assert "exactly 2 lines" in client.calls[0]["contents"][0]
    # IDs/layout/order change; cached crop labels must still follow the right pixels.
    for crop in crops:
        crop["crop_id"] += "_new"
    pack_canvases(list(reversed(crops)), tmp_path, items_per_canvas=1, include_hints=False)
    again = run_vlm_labeling(out_root=tmp_path, client=client, workers=1)
    assert again["api_calls"] == 0
    assert [r["text"] for r in labels(tmp_path)] == ["肉", "魚"]


def test_duplicate_crops_share_one_label_but_keep_provenance(tmp_path):
    crops = make_batch(tmp_path)
    (tmp_path / crops[1]["display_crop"]).write_bytes((tmp_path / crops[0]["display_crop"]).read_bytes())
    pack_canvases(crops, tmp_path, include_hints=False)
    client = FakeClient(["[01] | 魚 | OK"])
    result = run_vlm_labeling(out_root=tmp_path, client=client, workers=1)
    assert result["unique_crops"] == 1 and result["total_crops"] == 2
    assert [r["crop_id"] for r in labels(tmp_path)] == ["c0", "c1"]
    assert len((tmp_path / "ctc_labels.txt").read_text(encoding="utf-8").splitlines()) == 2
    crops[1]["split"] = "test"
    pack_canvases(crops, tmp_path, include_hints=False)
    with pytest.raises(ValueError, match="spans frozen splits"):
        run_vlm_labeling(out_root=tmp_path, client=client)


def test_crop_keys_bind_pixels_orientation_geometry_prompt_and_model(tmp_path):
    crop = make_batch(tmp_path, 1)[0]
    base = crop_contract(tmp_path, crop, "model", "menu")
    assert base != crop_contract(tmp_path, crop, "different", "menu")
    assert base != crop_contract(tmp_path, crop, "model", "magazine")
    for key, value in (("orientation_flag", 1), ("obb_polygon", [[1, 2]]), ("split", "test")):
        assert base != crop_contract(tmp_path, {**crop, key: value}, "model", "menu")
    Image.new("RGB", (120, 40), "red").save(tmp_path / crop["display_crop"])
    assert base != crop_contract(tmp_path, crop, "model", "menu")


def test_missing_slots_fail_after_bounded_repair_preserving_valid_cache(tmp_path):
    make_batch(tmp_path)
    client = FakeClient(["[01] | 魚 | OK", "bad response"])
    with pytest.raises(RuntimeError, match="1 unresolved"):
        run_vlm_labeling(out_root=tmp_path, client=client, workers=1)
    assert list((tmp_path / "vlm_cache" / "crops").glob("*.json"))
    assert not (tmp_path / "ctc_labels.txt").exists()


def test_uncertain_repair_is_bounded_and_not_repeated_on_resume(tmp_path):
    make_batch(tmp_path, 1)
    client = FakeClient(["[01] | | UNCERTAIN", "[01] | | UNCERTAIN"])
    run_vlm_labeling(out_root=tmp_path, client=client, workers=1)
    assert labels(tmp_path)[0]["status"] == "UNCERTAIN"
    assert not (tmp_path / "ctc_labels.txt").read_text()
    again = run_vlm_labeling(out_root=tmp_path, client=client, workers=1)
    assert again["api_calls"] == 0


def test_text_enrichment_is_train_only_deduped_cached_and_image_free(tmp_path):
    cache = ResultCache(tmp_path)
    response = json.dumps({"items": [{"id": "0", "terms": [
        {"text": "焼魚", "start": 0, "end": 2, "components": ["焼", "魚"],
         "translation": "grilled fish", "status": "OK"}]}]}, ensure_ascii=False)
    client = FakeClient([response])
    gateway = VLMGateway(cache, "model", client)
    rows = [{"crop_id": str(i), "canvas_id": "canvas_001", "status": "OK",
             "text": text, "split": split}
            for i, (text, split) in enumerate([("焼魚", "train"), ("焼魚", "train"), ("秘密", "test")])]
    result = _enrich_texts(rows, gateway, cache, "en")
    assert len(result) == 1 and len(result[0]["sources"]) == 2
    assert len(client.calls[0]["contents"]) == 1 and isinstance(client.calls[0]["contents"][0], str)
    assert "秘密" not in client.calls[0]["contents"][0]
    assert _enrich_texts(rows, gateway, cache, "en") == result
    assert len(client.calls) == 1
    assert rows[0]["text"] == "焼魚"


def test_invalid_semantic_offsets_repaired_without_accepting_hallucinated_term(tmp_path):
    cache = ResultCache(tmp_path)
    client = FakeClient([json.dumps({"items": [{"id": "0", "terms": [
        {"text": "wrong", "start": 0, "end": 1, "components": ["wrong"],
         "translation": "wrong", "status": "OK"}]}]}),
        json.dumps({"items": [{"id": "0", "terms": []}]})])
    rows = [{"text": "魚", "status": "OK", "split": "train", "crop_id": "a", "canvas_id": "c"}]
    assert _enrich_texts(rows, VLMGateway(cache, "model", client), cache, "en")[0]["terms"] == []
    assert len(client.calls) == 2


def test_enrichment_realigns_off_by_one_offsets_and_lemmatized_component(tmp_path):
    cache = ResultCache(tmp_path)
    client = FakeClient([json.dumps({"items": [
        {"id": "0", "terms": [
            {"text": "グリル", "start": 2, "end": 6, "components": ["グリル"], "translation": "grill", "status": "OK"},
            {"text": "炒めた", "start": 6, "end": 10, "components": ["炒める"], "translation": "stir-fried", "status": "OK"},
        ]}
    ]})])
    rows = [{"text": "米沢牛グリル炒めた", "status": "OK", "split": "train", "crop_id": "a", "canvas_id": "c"}]
    out = _enrich_texts(rows, VLMGateway(cache, "model", client), cache, "en", workers=1)
    terms = out[0]["terms"]
    assert len(terms) == 2
    assert (terms[0]["start"], terms[0]["end"]) == (3, 6)
    assert (terms[1]["start"], terms[1]["end"]) == (6, 9)
    assert terms[1]["components"] == ["炒めた"]
    assert len(client.calls) == 1


def test_enrichment_accepts_atomic_terms_with_empty_components_list(tmp_path):
    cache = ResultCache(tmp_path)
    client = FakeClient([json.dumps({"items": [
        {"id": "0", "terms": [
            {"text": "丸干しこまい", "start": 0, "end": 6, "components": ["丸干し", "こまい"],
             "translation": "semi-dried komai (saffron cod)", "status": "OK"},
            {"text": "丸干し", "start": 0, "end": 3, "components": [],
             "translation": "whole-dried fish", "status": "OK"},
            {"text": "こまい", "start": 3, "end": 6, "components": [],
             "translation": "saffron cod", "status": "OK"},
        ]}
    ]}, ensure_ascii=False)])
    rows = [{"text": "丸干しこまい 680", "status": "OK", "split": "train", "crop_id": "a", "canvas_id": "c"}]
    out = _enrich_texts(rows, VLMGateway(cache, "model", client), cache, "en", workers=1)
    terms = out[0]["terms"]
    assert [t["text"] for t in terms] == ["丸干しこまい", "丸干し", "こまい"]
    assert terms[0]["components"] == ["丸干し", "こまい"]
    assert terms[1]["components"] == ["丸干し"]
    assert terms[2]["components"] == ["こまい"]
    assert len(client.calls) == 1


def page_record(root):
    path = root / "page.png"
    Image.new("RGB", (2400, 1600), "white").save(path)
    return {"source_id": "page1", "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "source_abs_path": str(path), "split": "train"}


def page_response(decision="MENU", rotation_state="assessed"):
    return json.dumps({"schema_version": SCREENING_SCHEMA_VERSION, "source_id": "source",
        "source_sha256": "0" * 64, "page_decision": decision, "decision_reason": "visible menu",
        "rotation_state": rotation_state, "rotation_correction_cw_degrees": 0 if rotation_state == "assessed" else None,
        "rotation_confidence": .99 if rotation_state == "assessed" else None,
        "rotation_reason": "upright" if rotation_state == "assessed" else "ambiguous",
        "residual_distortion_after_rotation": False})


def test_screening_coarse_then_zoom_only_for_ambiguous_and_content_cache(tmp_path):
    rec = page_record(tmp_path)
    client = FakeClient([page_response("REVIEW", "unknown"), page_response()])
    cache = ResultCache(tmp_path / "cache")
    args = (client, "model", build_page_screening_prompt(), rec, tmp_path / "raw", .9)
    _, parsed, status = screen_page(*args, cache=cache)
    assert status == "ok" and parsed["eligible_for_redetection"]
    assert [r["size"] for r in parsed["resolution_history"]] == [[768, 512], [1536, 1024]]
    assert len(client.calls) == 2
    # An old ID-only file must not override the validated content cache.
    (tmp_path / "raw" / "page1.json").write_text('{"page_decision":"NON_MENU"}')
    assert screen_page(*args, cache=cache)[2] == "cached"
    alias = {**rec, "source_id": "page2"}
    _, parsed, status = screen_page(client, "model", build_page_screening_prompt(), alias,
                                    tmp_path / "raw", .9, cache=cache)
    assert status == "cached" and parsed["source_id"] == "page2" and len(client.calls) == 2


def test_confident_screening_does_not_zoom_and_checks_source_hash(tmp_path):
    rec = page_record(tmp_path)
    client = FakeClient([page_response("NON_MENU")])
    result = screen_page(client, "model", build_page_screening_prompt(), rec, tmp_path / "raw", .9)
    assert result[1]["effective_decision"] == "NON_MENU" and len(client.calls) == 1
    Image.new("RGB", (2400, 1600), "red").save(rec["source_abs_path"])
    with pytest.raises(ValueError, match="SHA"):
        screen_page(client, "model", build_page_screening_prompt(), rec, tmp_path / "raw", .9)


def test_near_duplicates_are_review_only():
    a = {"id": "a", "visual": {"size": [100, 40], "pixels": "a", "dhash": "0000000000000000"}}
    b = {"id": "b", "visual": {"size": [100, 40], "pixels": "b", "dhash": "0000000000000001"}}
    assert near_duplicate_pairs([a, b])[0]["action"] == "review_only_no_label_reuse"


def test_menu_entrypoint_enriches_only_after_visual_transcription(tmp_path):
    make_batch(tmp_path, 1)
    client = FakeClient(["[01] | 焼魚 | OK", json.dumps({"items": [{"id": "0", "terms": []}]})])
    result = run_vlm_labeling(out_root=tmp_path, domain="menu", client=client, workers=1)
    assert result["text_enrichment"] and len(client.calls) == 2
    assert len(client.calls[0]["contents"]) == 2
    assert len(client.calls[1]["contents"]) == 1
    assert json.loads((tmp_path / "term_candidates.jsonl").read_text(encoding="utf-8"))["sources"][0]["crop_id"] == "c0"


def test_cached_only_run_needs_no_credentials(tmp_path, monkeypatch):
    make_batch(tmp_path, 1)
    run_vlm_labeling(out_root=tmp_path, client=FakeClient(["[01] | 魚 | OK"]), workers=1)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert run_vlm_labeling(out_root=tmp_path, workers=1)["api_calls"] == 0


def test_persistence_failure_never_repeats_a_paid_request(tmp_path, monkeypatch):
    cache = ResultCache(tmp_path)
    client = FakeClient(["response"])
    def fail(*args):
        raise OSError("disk full")
    monkeypatch.setattr(cache, "put", fail)
    with pytest.raises(OSError, match="disk full"):
        VLMGateway(cache, "model", client).request("p", scope="train")
    assert len(client.calls) == 1


def test_identical_requests_across_cache_instances_are_serialized(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    client = FakeClient(["response"])
    gateways = [VLMGateway(ResultCache(tmp_path), "model", client) for _ in range(2)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(pool.map(lambda g: g.request("same", scope="train"), gateways))
    assert responses == ["response", "response"] and len(client.calls) == 1


def test_page_prep_cli_uses_shared_screening_and_preserves_source_identity(tmp_path, monkeypatch):
    from scripts.data import run_retty_batch_ppv6_prep as cli
    from src.data import vlm_page_screening
    rec = page_record(tmp_path)
    selection = {"photos": {rec["source_sha256"]: {
        "photo_selected": True, "restaurant_id": "r1", "photo_id": "p1", "split": "train",
        "aliases": [{"repo_rel": "page.png"}], "namespaced_ids": ["retty:r1:p1"]}}}
    (tmp_path / "selection.json").write_text(json.dumps(selection), encoding="utf-8")
    (tmp_path / "splits.json").write_text(
        json.dumps({"splits": {"r1": {"split": "train", "group_id": "g1"}}}), encoding="utf-8")
    client = FakeClient([page_response()])
    original_gateway = VLMGateway
    monkeypatch.setattr(vlm_page_screening, "VLMGateway",
                        lambda cache, model, unused, retries: original_gateway(cache, model, client, retries))
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr("sys.argv", ["prep", "--selection-manifest", str(tmp_path / "selection.json"),
        "--splits-json", str(tmp_path / "splits.json"), "--out-dir", str(tmp_path / "out"),
        "--workers", "1"])
    assert cli.main() == 0
    pages = [json.loads(s) for s in (tmp_path / "out/pages_manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(pages) == 1 and pages[0]["original_sha256"] == rec["source_sha256"]
    assert pages[0]["split"] == "train" and pages[0]["group_id"] == "g1"
    assert len(client.calls) == 1


def test_persistent_screening_review_is_not_forced_into_training(tmp_path):
    rec = page_record(tmp_path)
    client = FakeClient([page_response("REVIEW", "unknown"), page_response("REVIEW", "unknown")])
    _, parsed, _ = screen_page(client, "model", build_page_screening_prompt(), rec, tmp_path / "raw", .9)
    assert parsed["effective_decision"] == "REVIEW" and not parsed["eligible_for_redetection"]
    assert len(client.calls) == 2


def test_multiline_status_and_escaped_newline_excluded_from_ctc(tmp_path):
    from src.data.ppocrv6_vlm_labeler import parse_slots

    raw = (
        "[01] | 生ビール | OK\n"
        "[02] | 豚の角煮\\n800 | MULTILINE\n"
        "[03] | 純米\\n英勲 | OK\n"
    )
    parsed, errors = parse_slots(raw, 3)
    assert errors == []
    assert parsed[1] == {"text": "生ビール", "status": "OK"}
    assert parsed[2] == {"text": "豚の角煮\\n800", "status": "MULTILINE"}
    # Escaped \n inside an OK line is auto-demoted to MULTILINE
    assert parsed[3] == {"text": "純米\\n英勲", "status": "MULTILINE"}

    # Full labeler run: MULTILINE is persisted in labeled_crops.jsonl, excluded from ctc_labels.txt, and not repaired
    make_batch(tmp_path, count=3, split="train")
    client = FakeClient([raw])
    summary = run_vlm_labeling(out_root=tmp_path, domain="menu", enrich_terms=False,
                               repair_rounds=1, client=client, workers=1)
    assert summary["api_calls"] == 1  # MULTILINE is terminal, not sent for repair
    ctc = (tmp_path / "ctc_labels.txt").read_text(encoding="utf-8").splitlines()
    assert len(ctc) == 1 and "生ビール" in ctc[0]
    labeled = [json.loads(s) for s in (tmp_path / "labeled_crops.jsonl").read_text(encoding="utf-8").splitlines()]
    by_id = {r["crop_id"]: r for r in labeled}
    assert by_id["c1"]["status"] == "MULTILINE" and by_id["c1"]["text"] == "豚の角煮\\n800"
    assert by_id["c2"]["status"] == "MULTILINE" and by_id["c2"]["text"] == "純米\\n英勲"

    # MULTILINE without an explicit \n separator is rejected for targeted repair
    bad_parsed, bad_errors = parse_slots("[01] | ・冷やし 胡麻油 焙煎胡麻油使用 | MULTILINE\n", 1)
    assert bad_parsed == {}
    assert bad_errors == ["invalid_multiline_no_newline:1"]

    # On the final repair round, persistent MULTILINE without \n is accepted as non-OK quarantine
    final_parsed, final_errors = parse_slots(
        "[01] | 石鎚 | MULTILINE\n", 1, allow_multiline_without_newline=True
    )
    assert final_parsed == {1: {"text": "石鎚", "status": "MULTILINE"}}
    assert final_errors == []
