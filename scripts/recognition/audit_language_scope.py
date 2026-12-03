#!/usr/bin/env python3
"""Read-only Japanese-menu language-scope audit across CTC vocabs (1779..2051),
CharLMs, Lexicon/Trie/DB, and source TRAIN/VLM menu manifests.

Zero destructive mutations: preserves all checkpoints, active vocabs, CharLMs,
tries, culinary_menu.db, raw photos, and manual Keep/Exclude decisions untouched.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import html
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(r"D:\profolio\japanese_translation")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.recognition.language_scope_audit import (  # noqa: E402
    PRIMARY_REFERENCES,
    assess_text_language_scope,
    audit_char_lm_file,
    audit_sqlite_culinary_db,
    audit_trie_file,
    classify_token,
    sha256_file,
)

OUT_DIR = ROOT / "outputs/recognition/curation/japanese_language_scope_audit_20261122"

VOCAB_SPECS = [
    ("v1779_promoted", "active_promoted_ctc", ROOT / "checkpoints/l2_v06/vocab.json"),
    ("v1901_research", "research_parent_1901", ROOT / "checkpoints/l2_menu1901_digit_recovery/vocab.json"),
    ("v1954_retty300", "candidate_branch_retty300", ROOT / "data/processed/recognition/vocab_l2_retty300_v1.json"),
    ("v1971_tabelog500", "candidate_branch_tabelog500", ROOT / "data/processed/recognition/vocab_l2_tabelog500_v1.json"),
    ("v2012_union", "candidate_union_2012", ROOT / "outputs/recognition/training_runs/l2_retty300_allreal3x_replay120k_full5/payload/target_vocab_2012.json"),
    ("v2051_latest", "candidate_latest_2051", ROOT / "outputs/recognition/training_runs/l2_retty_next300_newchar_gated_a4_b2/payload/target_vocab_active.json"),
]

LM_SPECS = [
    ("hp1010_fwd", "active_inspector_default", ROOT / "checkpoints/l2_v06/char_lm_4g_hp1010.json.gz"),
    ("hp1010_bwd", "active_inspector_bwd", ROOT / "checkpoints/l2_v06/char_lm_4g_hp1010_bwd.json.gz"),
    ("hp710_fwd", "historical_hp710_fwd", ROOT / "checkpoints/l2_v06/char_lm_4g_hp710.json.gz"),
    ("hp710_bwd", "historical_hp710_bwd", ROOT / "checkpoints/l2_v06/char_lm_4g_hp710_bwd.json.gz"),
    ("hp310_fwd", "historical_hp310_fwd", ROOT / "checkpoints/l2_v06/char_lm_4g_hp310.json.gz"),
    ("hp1010_v2_cand", "candidate_schema_v2", ROOT / "outputs/recognition/validation/char_lm_followup_20261119/candidates/char_lm_4g_hp1010_v2.json.gz"),
    ("hp1010_16112026_fwd", "offline_extension_16112026_fwd", ROOT / "data/processed/recognition/char_lm_4g_hp1010_16112026.json.gz"),
    ("hp1010_16112026_bwd", "offline_extension_16112026_bwd", ROOT / "data/processed/recognition/char_lm_4g_hp1010_16112026_bwd.json.gz"),
]

SOURCE_MANIFESTS = [
    ("manual16112026", "train", ROOT / "outputs/recognition/training_runs/l2_vocab1901_minoroverlap_two_stage/manifests/new_tabelog_train_full_ok.jsonl"),
    ("tabelog200", "train", ROOT / "outputs/recognition/training_runs/l2_1901_tabelog200_auto1000/manifests/new_train_all_ok.jsonl"),
    ("tabelog500", "train", ROOT / "outputs/recognition/training_runs/l2_menu1901_tabelog500_classifier4_full2/manifests/new_train_all_ok.jsonl"),
    ("retty300", "train", ROOT / "outputs/recognition/training_runs/l2_menu1901_retty300_auto_classifier4_full2/manifests/new_train_all_ok.jsonl"),
    ("retty_next300", "train", ROOT / "outputs/recognition/training_runs/l2_retty_next300_newchar_gated_a4_b2/manifests/retty_next300_train_eligible.jsonl"),
    ("retty_next300_all_vlm", "mixed", ROOT / "data/processed/recognition/retty_quality_next300_vlm_20261122/labeled_crops.jsonl"),
    ("retty300_all_vlm", "mixed", ROOT / "data/processed/recognition/retty_quality300_vlm_20261121/labeled_crops.jsonl"),
    ("real_union_14698", "train", ROOT / "outputs/recognition/training_runs/l2_vocab2012_extra58_a4_b2/manifests/real_train_clean_14698.jsonl"),
]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Asset Inventory & Protected Hashes
    # ------------------------------------------------------------------
    vocabs: dict[str, dict[str, Any]] = {}
    asset_inv: dict[str, Any] = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "primary_references": PRIMARY_REFERENCES,
        "ctc_vocabularies": {},
        "char_lms": {},
        "lexicons_and_db": {},
        "protected_manual_decisions": {},
    }
    for key, role, p in VOCAB_SPECS:
        v = json.loads(p.read_text(encoding="utf-8"))
        vocabs[key] = v
        asset_inv["ctc_vocabularies"][key] = {
            "role": role,
            "path": p.relative_to(ROOT).as_posix(),
            "sha256": sha256_file(p),
            "num_chars": len(v["char_to_id"]),
            "num_outputs_with_blank": len(v["char_to_id"]) + 1,
        }

    # Check manual Retty Keep/Exclude decisions (read-only!)
    dec_p = ROOT / "outputs/recognition/review/retty_all_menus_selection/decisions.json"
    manual_decs: dict[str, Any] = {}
    if dec_p.is_file():
        manual_decs = json.loads(dec_p.read_text(encoding="utf-8"))
        asset_inv["protected_manual_decisions"] = {
            "path": dec_p.relative_to(ROOT).as_posix(),
            "sha256": sha256_file(dec_p),
            "revision": manual_decs.get("revision"),
            "decisions_count": len(manual_decs.get("decisions", {})),
        }

    # ------------------------------------------------------------------
    # 2. Trace TRAIN/VLM labels to characters & source pages
    # ------------------------------------------------------------------
    char_examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    char_train_freq: Counter = Counter()
    flagged_lines: list[dict[str, Any]] = []
    page_stats: dict[str, dict[str, Any]] = {}
    source_manifest_counts: dict[str, int] = {}

    for mtag, default_split, mp in SOURCE_MANIFESTS:
        rows = _load_jsonl(mp)
        source_manifest_counts[mtag] = len(rows)
        for r in rows:
            sp = str(r.get("split") or default_split).lower()
            txt = str(r.get("canonical_text") or r.get("text") or r.get("raw_vlm_text") or r.get("original_text") or "")
            if not txt.strip():
                continue
            rid = str(r.get("restaurant_id") or r.get("parent_id") or r.get("source_menu") or "")
            cid = str(r.get("crop_id") or r.get("record_id") or "")
            src_img = str(r.get("source_image") or "")
            src_sha = str(r.get("source_sha256") or "")

            if sp == "train" and mtag not in ("retty_next300_all_vlm", "retty300_all_vlm"):
                for ch in txt:
                    char_train_freq[ch] += 1
                    if len(char_examples[ch]) < 4:
                        char_examples[ch].append({"manifest": mtag, "crop_id": cid, "restaurant_id": rid, "text": txt[:60]})

            a = assess_text_language_scope(txt)
            # Aggregate page stats for all batch manifests (including all_vlm so even TRUNCATED/val/test SC lines are traced)
            if mtag in ("manual16112026", "tabelog200", "tabelog500", "retty300", "retty_next300", "retty300_all_vlm", "retty_next300_all_vlm"):
                norm_batch = mtag.replace("_all_vlm", "")
                pkey = f"{norm_batch}:{rid}"
                ps = page_stats.setdefault(pkey, {
                    "batch": norm_batch, "restaurant_id": rid, "split": sp,
                    "source_image": src_img, "source_sha256": src_sha,
                    "total_lines": 0, "jp_ok_lines": 0, "sc_lines": 0,
                    "mixed_sc_lines": 0, "other_script_lines": 0, "viet_lines": 0, "eu_latin_lines": 0,
                    "flagged_examples": [],
                })
                if not ps["source_sha256"] and src_sha:
                    ps["source_sha256"] = src_sha
                if not ps["source_image"] and src_img:
                    ps["source_image"] = src_img
                ps["total_lines"] += 1
                v = a["verdict"]
                if v == "japanese_english_menu_ok":
                    ps["jp_ok_lines"] += 1
                elif v == "suspected_simplified_chinese":
                    ps["sc_lines"] += 1
                elif v == "mixed_japanese_and_sc_review":
                    ps["mixed_sc_lines"] += 1
                elif v == "other_language_script":
                    ps["other_script_lines"] += 1
                elif v == "other_language_vietnamese_review":
                    ps["viet_lines"] += 1
                elif v == "extended_latin_review":
                    ps["eu_latin_lines"] += 1

                if v != "japanese_english_menu_ok":
                    entry = {
                        "batch": mtag, "split": sp, "restaurant_id": rid, "crop_id": cid,
                        "source_image": src_img, "source_sha256": src_sha,
                        "text": txt, **a,
                    }
                    flagged_lines.append(entry)
                    if len(ps["flagged_examples"]) < 8:
                        ps["flagged_examples"].append({"crop_id": cid, "text": txt, "verdict": v, "reason": a["reason"]})

    # ------------------------------------------------------------------
    # 3. Complete 2,051-character audit + comparative branch provenance
    # ------------------------------------------------------------------
    s1779 = set(vocabs["v1779_promoted"]["char_to_id"])
    s1901 = set(vocabs["v1901_research"]["char_to_id"])
    s1954 = set(vocabs["v1954_retty300"]["char_to_id"])
    s1971 = set(vocabs["v1971_tabelog500"]["char_to_id"])
    s2012 = set(vocabs["v2012_union"]["char_to_id"])
    s2051 = set(vocabs["v2051_latest"]["char_to_id"])

    def _intro_branch(ch: str) -> str:
        if ch in s1779:
            return "v1779_promoted"
        if ch in s1901:
            return "v1901_old122"
        if ch in s1954 and ch in s1971:
            return "shared_t500_retty300_12"
        if ch in s1954:
            return "v1954_retty300_only"
        if ch in s1971:
            return "v1971_tabelog500_only"
        if ch in s2012:
            return "v2012_union"
        return "v2051_retty_next300_new39"

    c2i_2051 = vocabs["v2051_latest"]["char_to_id"]
    char_rows: list[dict[str, Any]] = []
    class_counts_by_vocab: dict[str, Counter] = {k: Counter() for k, _, _ in VOCAB_SPECS}
    flagged_chars_2051: list[dict[str, Any]] = []

    for ch, cid in sorted(c2i_2051.items(), key=lambda x: x[1]):
        info = classify_token(ch)
        branch = _intro_branch(ch)
        row = {
            "id_in_2051": int(cid),
            "first_branch": branch,
            "in_vocabs": [k for k, _, _ in VOCAB_SPECS if ch in vocabs[k]["char_to_id"]],
            "train_freq_observed": int(char_train_freq.get(ch, 0)),
            "train_examples": char_examples.get(ch, []),
            **info,
        }
        char_rows.append(row)
        for k in row["in_vocabs"]:
            class_counts_by_vocab[k][info["classification"]] += 1
        if info["classification"] not in ("valid_japanese", "english_ascii", "approved_menu_symbol"):
            flagged_chars_2051.append(row)

    # Also record quarantined unsupported chars from retty_next300 ledger
    n300_ledger = json.loads((ROOT / "outputs/recognition/training_runs/l2_retty_next300_newchar_gated_a4_b2/payload/new_char_ledger.json").read_text(encoding="utf-8"))
    quarantined_n300_rows = [
        {"char": ch, **classify_token(ch), "status": "already_quarantined_in_next300_ledger"}
        for ch in n300_ledger.get("quarantined_chars", [])
    ]

    branch_comparison = {
        "v1779_count": len(s1779),
        "v1901_added_over_1779": len(s1901 - s1779),
        "t500_added_over_1901": len(s1971 - s1901),
        "retty300_added_over_1901": len(s1954 - s1901),
        "shared_t500_and_retty300_over_1901": sorted(list((s1971 - s1901) & (s1954 - s1901)), key=ord),
        "v2012_equals_union_1954_1971": (s2012 == (s1954 | s1971)),
        "v2051_added_over_2012": sorted(list(s2051 - s2012), key=ord),
    }
    char_audit = {
        "schema_version": "japanese_language_scope_char_audit_v1",
        "primary_references": PRIMARY_REFERENCES,
        "branch_comparison": branch_comparison,
        "class_counts_by_vocab": {k: dict(v) for k, v in class_counts_by_vocab.items()},
        "flagged_chars_in_2051_count": len(flagged_chars_2051),
        "flagged_chars_in_2051": flagged_chars_2051,
        "already_quarantined_in_next300_ledger": quarantined_n300_rows,
        "all_2051_characters": char_rows,
    }
    _write_json(OUT_DIR / "character_audit.json", char_audit)

    # ------------------------------------------------------------------
    # 4. CharLM Audit (all 8 CharLMs)
    # ------------------------------------------------------------------
    lm_results = {}
    for key, role, p in LM_SPECS:
        if p.is_file():
            rep = audit_char_lm_file(p, role=role)
            lm_results[key] = rep
            asset_inv["char_lms"][key] = {
                "role": role,
                "path": p.relative_to(ROOT).as_posix(),
                "sha256": rep["sha256"],
                "schema_version": rep["schema_version"],
                "vocab_chars_count": rep["vocab_chars_count"],
                "flagged_tokens_count": rep["flagged_tokens_count"],
            }
    _write_json(OUT_DIR / "lm_audit.json", {
        "schema_version": "japanese_language_scope_lm_audit_v1",
        "primary_references": PRIMARY_REFERENCES,
        "models": lm_results,
    })

    # ------------------------------------------------------------------
    # 5. Lexicon / Trie / Read-Only SQLite DB Audit
    # ------------------------------------------------------------------
    trie_v1_p = ROOT / "outputs/recognition/implementation/lexicon_trie_python_20261119/artifacts/lexicon_index_v1.json.gz"
    trie_v2_p = ROOT / "data/processed/lexicon/lexicon_index_v2_16112026.json.gz"
    menu_lex_p = ROOT / "data/processed/lexicon/menu_lexicon_16112026.json"
    db_p = ROOT / "data/processed/lexicon/culinary_menu.db"

    trie_v1_rep = audit_trie_file(trie_v1_p, role="active_inspector_trie_v1")
    trie_v2_rep = audit_trie_file(trie_v2_p, role="offline_candidate_trie_v2_16112026")
    db_rep = audit_sqlite_culinary_db(db_p)

    # Audit menu_lexicon_16112026.json
    ml_data = json.loads(menu_lex_p.read_text(encoding="utf-8"))
    ml_verdicts: Counter = Counter()
    ml_flagged: list[dict[str, Any]] = []
    for sec in ("terms_521", "approved_terms", "context_phrases", "db_terms"):
        for item in ml_data.get(sec, []):
            term = item if isinstance(item, str) else str(item.get("term") or item.get("text") or "")
            if not term:
                continue
            a = assess_text_language_scope(term)
            ml_verdicts[f"{sec}:{a['verdict']}"] += 1
            if a["verdict"] != "japanese_english_menu_ok" and len(ml_flagged) < 200:
                ml_flagged.append({"section": sec, "term": term, **a})
    ml_rep = {
        "path": menu_lex_p.relative_to(ROOT).as_posix(),
        "role": "offline_menu_lexicon_16112026",
        "sha256": sha256_file(menu_lex_p),
        "verdict_counts_by_section": dict(ml_verdicts),
        "flagged_sample": ml_flagged,
    }

    for k, rep in (("trie_v1_active", trie_v1_rep), ("trie_v2_16112026", trie_v2_rep), ("menu_lexicon_16112026", ml_rep), ("culinary_menu_db", db_rep)):
        asset_inv["lexicons_and_db"][k] = {
            "role": rep["role"],
            "path": rep["path"],
            "sha256": rep["sha256"],
            "flagged_count": rep.get("flagged_count", len(rep.get("flagged_sample", []))),
        }

    _write_json(OUT_DIR / "lexicon_audit.json", {
        "schema_version": "japanese_language_scope_lexicon_audit_v1",
        "primary_references": PRIMARY_REFERENCES,
        "trie_v1_active": trie_v1_rep,
        "trie_v2_16112026": trie_v2_rep,
        "menu_lexicon_16112026": ml_rep,
        "culinary_menu_db": db_rep,
    })
    _write_json(OUT_DIR / "asset_inventory.json", asset_inv)

    # ------------------------------------------------------------------
    # 6. Source Page Classification, Contact Sheet & Proposed Quarantine Ledger
    # ------------------------------------------------------------------
    retty_cat_p = ROOT / "outputs/recognition/review/retty_all_menus_selection/catalog.json"
    retty_cat_by_sha: dict[str, dict[str, Any]] = {}
    retty_cat_by_rid: dict[str, dict[str, Any]] = {}
    if retty_cat_p.is_file():
        rc = json.loads(retty_cat_p.read_text(encoding="utf-8"))
        retty_cat_by_sha = {x["photo_sha256"]: x for x in rc["items"]}
        retty_cat_by_rid = {x["restaurant_id"]: x for x in rc["items"]}

    flagged_pages: list[dict[str, Any]] = []
    for pkey, ps in sorted(page_stats.items()):
        non_jp_strict = ps["sc_lines"] + ps["mixed_sc_lines"] + ps["other_script_lines"] + ps["viet_lines"]
        if non_jp_strict == 0 and ps["eu_latin_lines"] == 0:
            continue
        if ps["sc_lines"] > 0 and ps["jp_ok_lines"] == 0:
            page_verdict = "proposed_exclude_sc_dominant"
        elif ps["sc_lines"] > 0 or ps["mixed_sc_lines"] > 0:
            page_verdict = "mixed_japanese_and_sc_review"
        elif ps["other_script_lines"] > 0 or ps["viet_lines"] > 0:
            page_verdict = "mixed_or_other_language_review"
        else:
            page_verdict = "confirmed_japanese_with_eu_loanword"

        # Resolve original image path & SHA first so manual_dec always matches Retty photos
        orig_abs = None
        if ps["source_sha256"] in retty_cat_by_sha:
            orig_abs = retty_cat_by_sha[ps["source_sha256"]]["primary_abs_path"]
        elif ps["restaurant_id"] in retty_cat_by_rid and ps["batch"].startswith("retty"):
            orig_abs = retty_cat_by_rid[ps["restaurant_id"]]["primary_abs_path"]
            if not ps["source_sha256"]:
                ps["source_sha256"] = retty_cat_by_rid[ps["restaurant_id"]]["photo_sha256"]
        elif ps["batch"] == "tabelog500" and ps["source_image"]:
            cand = ROOT / "data/raw/tabelog_menu_quality_500_20261121" / ps["source_image"]
            if cand.is_file():
                orig_abs = str(cand)
        elif ps["batch"] == "tabelog200" and ps["source_image"]:
            cand = ROOT / "data/raw/tabelog_menu_quality_200_20261120" / ps["source_image"]
            if cand.is_file():
                orig_abs = str(cand)

        # Check manual Keep/Exclude conflict if photo is in Retty review catalog (read-only!)
        manual_dec = None
        manual_note = ""
        if ps["source_sha256"] and ps["source_sha256"] in manual_decs.get("decisions", {}):
            manual_dec = manual_decs["decisions"][ps["source_sha256"]].get("decision")
            manual_note = str(manual_decs["decisions"][ps["source_sha256"]].get("note") or "")

        flagged_pages.append({
            **ps,
            "page_verdict": page_verdict,
            "manual_selection_decision": manual_dec,
            "manual_selection_note": manual_note,
            "manual_selection_conflict": bool(manual_dec == "keep" and page_verdict != "confirmed_japanese_with_eu_loanword"),
            "orig_image_abs": orig_abs,
        })

    # Render batched contact sheet for strongly flagged pages (non-EU-loanword) for VLM visual confirmation
    strongly_flagged = [p for p in flagged_pages if p["page_verdict"] != "confirmed_japanese_with_eu_loanword"]
    cs_path = OUT_DIR / "flagged_sources_contact_sheet.jpg"
    cs_slots: list[dict[str, Any]] = []
    visual_items = [p for p in strongly_flagged if p.get("orig_image_abs") and Path(p["orig_image_abs"]).is_file()]
    if visual_items:
        cols = min(4, len(visual_items))
        rows_n = (len(visual_items) + cols - 1) // cols
        cw, ch = 420, 480
        canvas = Image.new("RGB", (cols * cw + 20, rows_n * ch + 20), (242, 244, 248))
        dr = ImageDraw.Draw(canvas)
        for idx, p in enumerate(visual_items):
            r_i, c_i = divmod(idx, cols)
            x0, y0 = 10 + c_i * cw, 10 + r_i * ch
            dr.rectangle([x0, y0, x0 + cw - 8, y0 + ch - 8], fill=(255, 255, 255), outline=(180, 185, 195))
            dr.text((x0 + 6, y0 + 4), f"[{idx+1:02d}] {p['batch']} r={p['restaurant_id']} ({p['split']})", fill=(15, 23, 42))
            dr.text((x0 + 6, y0 + 18), f"{p['page_verdict']} (sc={p['sc_lines']}, oth={p['other_script_lines']}, vi={p['viet_lines']})", fill=(180, 30, 30))
            with Image.open(p["orig_image_abs"]) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                rgb.thumbnail((cw - 16, ch - 44), Image.Resampling.BICUBIC)
                canvas.paste(rgb, (x0 + 6, y0 + 36))
            cs_slots.append({"slot": f"[{idx+1:02d}]", "batch": p["batch"], "restaurant_id": p["restaurant_id"], "page_verdict": p["page_verdict"], "orig_image_abs": p["orig_image_abs"]})
        canvas.save(cs_path, quality=88)

    source_review = {
        "schema_version": "japanese_language_scope_source_review_v1",
        "source_manifest_counts": source_manifest_counts,
        "total_flagged_lines": len(flagged_lines),
        "flagged_lines_by_verdict": dict(Counter(x["verdict"] for x in flagged_lines)),
        "flagged_pages_by_verdict": dict(Counter(x["page_verdict"] for x in flagged_pages)),
        "strongly_flagged_pages_count": len(strongly_flagged),
        "visual_contact_sheet_path": str(cs_path) if visual_items else None,
        "visual_contact_sheet_slots": cs_slots,
        "flagged_pages": flagged_pages,
        "flagged_lines": flagged_lines,
    }
    _write_json(OUT_DIR / "source_language_review.json", source_review)

    # Proposed offline exclusion / quarantine ledger (does NOT edit any active assets!)
    proposed_ledger = {
        "schema_version": "proposed_language_exclusion_quarantine_ledger_v1",
        "status": "offline_proposal_pending_root_review",
        "modifies_active_assets": False,
        "proposed_page_exclusions_or_review": [
            {
                "batch": p["batch"],
                "restaurant_id": p["restaurant_id"],
                "split": p["split"],
                "source_sha256": p["source_sha256"],
                "page_verdict": p["page_verdict"],
                "manual_selection_decision": p["manual_selection_decision"],
                "manual_selection_conflict": p["manual_selection_conflict"],
                "flagged_examples": p["flagged_examples"],
            }
            for p in strongly_flagged
        ],
        "proposed_line_quarantines": [
            {
                "batch": l["batch"],
                "split": l["split"],
                "restaurant_id": l["restaurant_id"],
                "crop_id": l["crop_id"],
                "text": l["text"],
                "verdict": l["verdict"],
                "reason": l["reason"],
            }
            for l in flagged_lines
            if l["verdict"] != "extended_latin_review"
        ],
        "confirmed_safe_eu_loanword_pages": [
            {"batch": p["batch"], "restaurant_id": p["restaurant_id"], "examples": p["flagged_examples"]}
            for p in flagged_pages
            if p["page_verdict"] == "confirmed_japanese_with_eu_loanword"
        ],
    }
    _write_json(OUT_DIR / "proposed_exclusion_quarantine_ledger.json", proposed_ledger)

    # ------------------------------------------------------------------
    # 7. Linked XSS-safe HTML Review Page (`review/index.html`)
    # ------------------------------------------------------------------
    rev_dir = OUT_DIR / "review"
    rev_dir.mkdir(parents=True, exist_ok=True)
    char_trs = []
    for r in flagged_chars_2051 + [{"id_in_2051": "QUAR", "first_branch": "next300_quarantined", "train_freq_observed": 0, "train_examples": [], **q} for q in quarantined_n300_rows]:
        ex_str = "; ".join(f"{e['manifest']}:{e['text']}" for e in r.get("train_examples", [])[:2])
        char_trs.append(
            f"<tr><td><code>{html.escape(str(r.get('token', r.get('char', ''))))}</code></td>"
            f"<td>{html.escape(str(r.get('codepoint', '')))}</td>"
            f"<td>{html.escape(str(r.get('id_in_2051')))}</td>"
            f"<td>{html.escape(str(r.get('first_branch')))}</td>"
            f"<td><b>{html.escape(str(r.get('classification')))}</b> ({html.escape(str(r.get('subcategory')))})</td>"
            f"<td>{html.escape(str(r.get('evidence')))}</td>"
            f"<td><code>{html.escape(ex_str)}</code></td></tr>"
        )
    page_trs = []
    for p in strongly_flagged:
        img_cell = "<i>No local photo</i>"
        if p.get("orig_image_abs") and Path(p["orig_image_abs"]).is_file():
            rel = os.path.relpath(p["orig_image_abs"], rev_dir).replace("\\", "/")
            img_cell = f'<a href="{html.escape(rel)}" target="_blank"><img src="{html.escape(rel)}" style="max-height:140px;max-width:220px"/></a>'
        exs = "<br/>".join(f"<code>{html.escape(e['text'])}</code> ({html.escape(e['verdict'])})" for e in p["flagged_examples"][:4])
        page_trs.append(
            f"<tr><td>{html.escape(p['batch'])}<br/>r={html.escape(p['restaurant_id'])} ({html.escape(p['split'])})</td>"
            f"<td>{img_cell}</td>"
            f"<td><b>{html.escape(p['page_verdict'])}</b><br/>lines={p['total_lines']} (jp={p['jp_ok_lines']}, sc={p['sc_lines']}, mix={p['mixed_sc_lines']}, oth={p['other_script_lines']}, vi={p['viet_lines']})</td>"
            f"<td>{exs}</td></tr>"
        )

    cs_html = ""
    if cs_path.is_file():
        cs_rel = os.path.relpath(cs_path, rev_dir).replace("\\", "/")
        cs_html = f"<h2>Strongly Flagged Source Photos Contact Sheet ({len(visual_items)})</h2><p><a href='{html.escape(cs_rel)}' target='_blank'><img src='{html.escape(cs_rel)}' style='max-width:100%;border:1px solid #cbd5e1'/></a></p>"

    (rev_dir / "index.html").write_text(
        "<!doctype html><html><head><meta charset='utf-8'><title>Japanese Language-Scope Audit Review</title>"
        "<style>body{font-family:system-ui,sans-serif;margin:18px;max-width:1280px}table{border-collapse:collapse;width:100%;margin-bottom:18px;font-size:12.5px}"
        "th,td{border:1px solid #cbd5e1;padding:6px;vertical-align:top}th{background:#f1f5f9}</style></head><body>"
        "<h1>Japanese-Menu Language-Scope Audit (Read-Only Offline Proposal)</h1>"
        f"<p><b>CTC 2051 Flagged Chars:</b> {len(flagged_chars_2051)} | <b>Next300 Already-Quarantined Chars:</b> {len(quarantined_n300_rows)} | "
        f"<b>Strongly Flagged Source Pages:</b> {len(strongly_flagged)} | <b>Manual Keep Conflicts:</b> {sum(1 for p in strongly_flagged if p['manual_selection_conflict'])}</p>"
        f"{cs_html}"
        "<h2>1. Flagged CTC &amp; Quarantined Characters</h2>"
        "<table><tr><th>Char</th><th>Codepoint</th><th>ID (2051)</th><th>First Branch</th><th>Classification</th><th>Evidence</th><th>TRAIN Examples</th></tr>"
        + "\n".join(char_trs) + "</table>"
        "<h2>2. Strongly Flagged Source Menu Pages</h2>"
        "<table><tr><th>Batch / Restaurant</th><th>Photo</th><th>Verdict &amp; Counts</th><th>Flagged Line Examples</th></tr>"
        + "\n".join(page_trs) + "</table></body></html>",
        encoding="utf-8",
    )

    print(json.dumps({
        "class_counts_2051": dict(class_counts_by_vocab["v2051_latest"]),
        "class_counts_1779": dict(class_counts_by_vocab["v1779_promoted"]),
        "flagged_chars_in_2051": [(r["token"], r["classification"], r["subcategory"], r["first_branch"]) for r in flagged_chars_2051],
        "already_quarantined_next300": [(q["char"], q["classification"]) for q in quarantined_n300_rows],
        "lm_flagged_counts": {k: v["flagged_tokens_count"] for k, v in lm_results.items()},
        "trie_v1_verdicts": trie_v1_rep["verdict_counts"],
        "trie_v2_verdicts": trie_v2_rep["verdict_counts"],
        "db_verdicts": db_rep["verdict_counts"],
        "strongly_flagged_pages": len(strongly_flagged),
        "visual_contact_sheet_slots": len(cs_slots),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
