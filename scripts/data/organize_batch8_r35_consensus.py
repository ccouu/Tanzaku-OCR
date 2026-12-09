#!/usr/bin/env python3
"""Organize Retty Batch 8 crops by manual 1-5 menu ratings + 3-model consensus + user overrides.

Rules:
  - Keep ONLY menus rated 5, 4, or 3 (priority order: 5 -> 4 -> 3); discard menus rated 1-2 or unrated.
  - Label resolution priority per crop:
      1. User manual choice from `selected_training_crops.jsonl` (if present)
      2. All 3 agree (`L4 == Qwen == Paddle`) -> consensus label (`consensus_3of3`)
      3. `L4 + Qwen` -> L4 label (`consensus_2of3_l4_qwen`)
      4. `L4 + Paddle` -> L4 label (`consensus_2of3_l4_paddle`)
      5. `Qwen == Paddle` (!L4) -> Qwen label (`consensus_2of3_qwen_paddle`)
      6. All 3 disagree -> `pending_vlm` (ordered by menu rating 5 -> 4 -> 3)
  - Zero cloud VLM calls; writes organized JSONLs and prints a comprehensive report.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
LABELS_JSON = ROOT / "reviews/menu_batch8_hi10_manual_labels.json"
CONSENSUS_JSONL = ROOT / "data/processed/recognition/retty_batch8_500jp_20261205/local_consensus_3model/consensus_predictions.jsonl"
MANUAL_CROPS_JSONL = ROOT / "outputs/recognition/inspection/retty_batch8_500jp_consensus_20261205/selected_training_crops.jsonl"
OUT_DIR = ROOT / "data/processed/recognition/retty_batch8_500jp_20261205/organized_r35"
MULTILINE_AUDIT_JSONL = OUT_DIR / "paddle_multiline_audit_qwen_paddle.jsonl"


def main() -> int:
    if not LABELS_JSON.is_file():
        raise FileNotFoundError(f"Missing menu ratings file: {LABELS_JSON}")
    if not CONSENSUS_JSONL.is_file():
        raise FileNotFoundError(f"Missing consensus predictions: {CONSENSUS_JSONL}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load 1-5 menu ratings
    raw_labels = json.loads(LABELS_JSON.read_text(encoding="utf-8")).get("labels", {})
    menu_rating_by_page: dict[str, dict[str, Any]] = {}
    menu_rating_counts: Counter[str] = Counter()
    menu_flags_r35: Counter[str] = Counter()

    for uid, rec in raw_labels.items():
        pid = str(rec.get("page_id") or uid.split("__", 1)[-1])
        lbl = str(rec.get("label") or "").strip()
        menu_rating_counts[lbl if lbl else "unrated"] += 1
        menu_rating_by_page[pid] = {
            "rating": lbl,
            "rotated": bool(rec.get("rotated", False)),
            "heavily_handwritten": bool(rec.get("heavily_handwritten", False)),
        }
        if lbl in ("3", "4", "5"):
            if rec.get("rotated"):
                menu_flags_r35[f"r{lbl}_rotated"] += 1
                menu_flags_r35["total_r35_rotated"] += 1
            if rec.get("heavily_handwritten"):
                menu_flags_r35[f"r{lbl}_heavily_handwritten"] += 1
                menu_flags_r35["total_r35_heavily_handwritten"] += 1

    # 2. Load optional user manual crop selections from inspector
    manual_by_cid: dict[str, dict[str, Any]] = {}
    if MANUAL_CROPS_JSONL.is_file():
        for ln in MANUAL_CROPS_JSONL.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            manual_by_cid[str(r["crop_id"])] = r

    # 2b. Load optional PaddleOCR-VL multiline quarantine flags
    multiline_by_cid: dict[str, dict[str, Any]] = {}
    if MULTILINE_AUDIT_JSONL.is_file():
        for ln in MULTILINE_AUDIT_JSONL.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("is_multiline"):
                multiline_by_cid[str(r["crop_id"])] = r

    # 3. Walk all consensus crops and apply rules
    gt_ready: list[dict[str, Any]] = []
    pending_vlm: list[dict[str, Any]] = []
    multiline_quarantine: list[dict[str, Any]] = []
    discarded_crops = 0
    discarded_by_rating: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    source_by_rating: dict[str, Counter[str]] = defaultdict(Counter)
    pref_r35_crops: Counter[str] = Counter()
    pref_r35_menus: dict[str, set[str]] = defaultdict(set)
    rest_r35: set[str] = set()
    manual_override_used = 0
    manual_override_on_qwen_paddle = 0
    blank_gt_count = 0

    for ln in CONSENSUS_JSONL.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        pid = str(r["page_id"])
        m = menu_rating_by_page.get(pid, {"rating": "unrated", "rotated": False, "heavily_handwritten": False})
        rat = m["rating"]
        if rat not in ("3", "4", "5"):
            discarded_crops += 1
            discarded_by_rating[rat if rat else "unrated"] += 1
            continue

        cid = str(r["crop_id"])
        bucket = str(r.get("agreement_bucket") or "")
        p_l4 = str(r.get("pred_l4_v15") or "")
        p_qw = str(r.get("pred_qwen3vl") or "")
        p_pd = str(r.get("pred_paddleocr_vl") or "")
        pref = str(r.get("prefecture") or "Other")
        pref_r35_crops[pref] += 1
        pref_r35_menus[pref].add(pid)
        if r.get("restaurant_id"):
            rest_r35.add(str(r["restaurant_id"]))

        man = manual_by_cid.get(cid)
        # Menu-level rotations are fixed directly on the source images; drop any legacy crop-level rotation marks.
        rot_cw = 0

        # Resolve label & provenance according to exact priority rules
        if man is not None:
            manual_override_used += 1
            sel_mode = str(man.get("selection_mode") or "ground_truth")
            sel_src = str(man.get("selected_source") or "l4_v15")
            if bucket == "agree_2of3_qwen_paddle" and sel_src == "l4_v15":
                manual_override_on_qwen_paddle += 1
            if sel_mode == "send_to_vlm":
                label_source = "manual_send_to_vlm"
                final_text = ""
                is_vlm = True
            else:
                label_source = f"manual_{sel_src}"
                final_text = str(man.get("selected_text") or "")
                is_vlm = False
        elif bucket == "agree_3of3":
            label_source = "consensus_3of3"
            final_text = p_l4
            is_vlm = False
        elif bucket == "agree_2of3_l4_qwen":
            label_source = "consensus_2of3_l4_qwen"
            final_text = p_l4
            is_vlm = False
        elif bucket == "agree_2of3_l4_paddle":
            label_source = "consensus_2of3_l4_paddle"
            final_text = p_l4
            is_vlm = False
        elif bucket == "agree_2of3_qwen_paddle":
            label_source = "consensus_2of3_qwen_paddle"
            final_text = p_qw
            is_vlm = False
        else:
            ns_l4 = re.sub(r"[\s\u3000]+", "", p_l4)
            ns_qw = re.sub(r"[\s\u3000]+", "", p_qw)
            ns_pd = re.sub(r"[\s\u3000]+", "", p_pd)
            min_p = float(r.get("l4_min_char_prob", 0.0))
            if ns_l4 == ns_qw == ns_pd:
                label_source = "consensus_nospace_3of3"
                final_text = p_l4
                is_vlm = False
            elif ns_l4 == ns_qw:
                label_source = "consensus_nospace_2of3_l4_qwen"
                final_text = p_l4
                is_vlm = False
            elif ns_l4 == ns_pd:
                label_source = "consensus_nospace_2of3_l4_paddle"
                final_text = p_l4
                is_vlm = False
            elif ns_qw == ns_pd:
                label_source = "consensus_nospace_2of3_qwen_paddle"
                final_text = p_qw
                is_vlm = False
            elif p_l4.strip() and min_p > 0.92:
                label_source = "l4_conf_gt92"
                final_text = p_l4
                is_vlm = False
            else:
                label_source = "pending_vlm"
                final_text = ""
                is_vlm = True

        ml_hit = multiline_by_cid.get(cid)
        if ml_hit is not None and not is_vlm:
            out_rec = {
                **r,
                "menu_rating": int(rat),
                "menu_rotated": m["rotated"],
                "menu_heavily_handwritten": m["heavily_handwritten"],
                "original_label_source": label_source,
                "label_source": "quarantine_paddle_multiline",
                "final_text": final_text,
                "raw_paddle_multiline": str(ml_hit.get("raw_paddle") or ""),
                "paddle_num_lines": int(ml_hit.get("num_lines") or 2),
                "rotation_correction_cw": rot_cw,
            }
            source_counts["quarantine_paddle_multiline"] += 1
            source_by_rating[rat]["quarantine_paddle_multiline"] += 1
            multiline_quarantine.append(out_rec)
            continue

        out_rec = {
            **r,
            "menu_rating": int(rat),
            "menu_rotated": m["rotated"],
            "menu_heavily_handwritten": m["heavily_handwritten"],
            "label_source": label_source,
            "final_text": final_text,
            "rotation_correction_cw": rot_cw,
        }
        source_counts[label_source] += 1
        source_by_rating[rat][label_source] += 1

        if is_vlm:
            pending_vlm.append(out_rec)
        else:
            if not final_text.strip():
                blank_gt_count += 1
            gt_ready.append(out_rec)

    # Sort pending_vlm strictly by priority 5 -> 4 -> 3 (then page_id, crop_id)
    pending_vlm.sort(key=lambda x: (-x["menu_rating"], x["page_id"], x["crop_id"]))
    gt_ready.sort(key=lambda x: (-x["menu_rating"], x["page_id"], x["crop_id"]))
    multiline_quarantine.sort(key=lambda x: (-x["menu_rating"], x["page_id"], x["crop_id"]))

    gt_path = OUT_DIR / "r35_ground_truth_ready.jsonl"
    vlm_path = OUT_DIR / "r35_pending_vlm_priority543.jsonl"
    quar_path = OUT_DIR / "r35_multiline_quarantine.jsonl"
    with gt_path.open("w", encoding="utf-8") as f:
        for r in gt_ready:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with vlm_path.open("w", encoding="utf-8") as f:
        for r in pending_vlm:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with quar_path.open("w", encoding="utf-8") as f:
        for r in multiline_quarantine:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Per-rating crop totals
    r35_crops_by_rating = {
        r: sum(source_by_rating[r].values()) for r in ("5", "4", "3")
    }
    vlm_by_rating = {
        r: sum(v for k, v in source_by_rating[r].items() if "vlm" in k) for r in ("5", "4", "3")
    }
    quar_by_rating = {
        r: source_by_rating[r].get("quarantine_paddle_multiline", 0) for r in ("5", "4", "3")
    }
    gt_by_rating = {
        r: r35_crops_by_rating[r] - vlm_by_rating[r] - quar_by_rating[r] for r in ("5", "4", "3")
    }

    report = {
        "menu_rating_counts": dict(menu_rating_counts),
        "kept_r35_menus_total": sum(menu_rating_counts[r] for r in ("5", "4", "3")),
        "kept_r35_menus_with_crops": sum(len(s) for s in pref_r35_menus.values()),
        "kept_r35_unique_restaurants": len(rest_r35),
        "discarded_menus_r12_unrated": sum(v for k, v in menu_rating_counts.items() if k not in ("5", "4", "3")),
        "menu_flags_r35": dict(menu_flags_r35),
        "kept_r35_menus_by_prefecture": {k: len(v) for k, v in sorted(pref_r35_menus.items(), key=lambda x: -len(x[1]))},
        "kept_r35_crops_by_prefecture": dict(pref_r35_crops.most_common()),
        "total_r35_crops": len(gt_ready) + len(pending_vlm) + len(multiline_quarantine),
        "discarded_crops_r12_unrated": discarded_crops,
        "discarded_crops_by_rating": dict(discarded_by_rating),
        "gt_ready_total": len(gt_ready),
        "gt_ready_blank_empty": blank_gt_count,
        "pending_vlm_total": len(pending_vlm),
        "multiline_quarantine_total": len(multiline_quarantine),
        "manual_crops_file_exists": MANUAL_CROPS_JSONL.is_file(),
        "manual_crops_loaded": len(manual_by_cid),
        "manual_overrides_applied_in_r35": manual_override_used,
        "manual_overrides_l4_on_qwen_paddle": manual_override_on_qwen_paddle,
        "label_source_counts": dict(source_counts.most_common()),
        "by_rating": {
            r: {
                "menus": menu_rating_counts[r],
                "total_crops": r35_crops_by_rating[r],
                "gt_ready": gt_by_rating[r],
                "pending_vlm": vlm_by_rating[r],
                "sources": dict(source_by_rating[r]),
            }
            for r in ("5", "4", "3")
        },
        "outputs": {
            "gt_ready_jsonl": str(gt_path),
            "pending_vlm_jsonl": str(vlm_path),
        },
    }
    (OUT_DIR / "r35_organization_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
