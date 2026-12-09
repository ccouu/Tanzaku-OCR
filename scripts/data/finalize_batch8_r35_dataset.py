#!/usr/bin/env python3
"""Finalize Retty Batch 8 Rating 3-5 dataset after gemini-3.8-flash transcription (--no-enrich-terms).

Produces:
  - organized_r35/r35_final_ctc_training_pool.jsonl  (Consensus GT + VLM OK + VLM NOISE blanks)
  - organized_r35/r35_all_multiline_quarantine.jsonl (PaddleOCR-VL + Gemini MULTILINE, excluded from CTC)
  - organized_r35/r35_vlm_excluded_trunc_uncertain.jsonl (TRUNCATED + UNCERTAIN, excluded from CTC)
  - organized_r35/r35_final_dataset_report.json      (Exact counts + exact SDK-billed token cost)
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
PROC_DIR = ROOT / "data/processed/recognition/retty_batch8_500jp_20261205"
ORG_DIR = PROC_DIR / "organized_r35"
VLM_DIR = PROC_DIR / "vlm_r35_pending"

LEADING_BULLETS = set("・●○◎◆◇■□★☆※△▲")


def maybe_restore_leading_bullet(final_text: str, pred_l4: str) -> tuple[str, bool]:
    """If L4_v15 starts with a true bullet marker and L4[1:] aligns with final_text[0], restore the bullet."""
    g = final_text.strip()
    l4 = pred_l4.strip()
    if len(l4) < 2 or not g:
        return final_text, False
    sym = l4[0]
    if sym not in LEADING_BULLETS or g[0] in LEADING_BULLETS:
        return final_text, False
    rest = l4[1:].lstrip()
    if rest and rest[0] == g[0]:
        return sym + g, True
    return final_text, False


def measure_sdk_cost(req_dir: Path) -> dict[str, Any]:
    in_tok = out_tok = th_tok = img_tok = txt_tok = calls = 0
    for f in req_dir.glob("*.json"):
        d = json.loads(f.read_text(encoding="utf-8"))
        u = (d.get("payload") or {}).get("usage") or {}
        in_tok += int(u.get("prompt_token_count") or 0)
        out_tok += int(u.get("candidates_token_count") or 0)
        th_tok += int(u.get("thoughts_token_count") or 0)
        for det in (u.get("prompt_tokens_details") or []):
            mod = str(det.get("modality") or "").upper()
            tc = int(det.get("token_count") or 0)
            if mod == "IMAGE":
                img_tok += tc
            elif mod == "TEXT":
                txt_tok += tc
        calls += 1
    cost_in = in_tok * 0.75 / 1e6
    cost_out = (out_tok + th_tok) * 3.75 / 1e6
    return {
        "api_calls_cached": calls,
        "input_tokens": in_tok,
        "input_image_tokens": img_tok,
        "input_text_tokens": txt_tok,
        "output_tokens": out_tok,
        "thoughts_tokens": th_tok,
        "total_tokens": in_tok + out_tok + th_tok,
        "cost_input_usd": round(cost_in, 4),
        "cost_output_usd": round(cost_out, 4),
        "cost_total_usd": round(cost_in + cost_out, 4),
    }


def main() -> int:
    gt_cons = [json.loads(l) for l in (ORG_DIR / "r35_ground_truth_ready.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    pend_meta = {
        str(r["crop_id"]): r
        for r in [json.loads(l) for l in (ORG_DIR / "r35_pending_vlm_priority543.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    }
    paddle_ml = [json.loads(l) for l in (ORG_DIR / "r35_multiline_quarantine.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    vlm_rows = [json.loads(l) for l in (VLM_DIR / "labeled_crops.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    final_pool: list[dict[str, Any]] = []
    all_ml: list[dict[str, Any]] = list(paddle_ml)
    excluded: list[dict[str, Any]] = []

    vlm_status_by_rating: dict[str, Counter[str]] = {"5": Counter(), "4": Counter(), "3": Counter()}
    source_counts: Counter[str] = Counter()
    bullet_restored_counts: Counter[str] = Counter()

    for r in gt_cons:
        src = str(r.get("label_source") or "")
        txt = str(r.get("final_text") or "")
        if src in ("consensus_2of3_qwen_paddle", "consensus_nospace_2of3_qwen_paddle"):
            new_txt, restored = maybe_restore_leading_bullet(txt, str(r.get("pred_l4_v15") or ""))
            if restored:
                r = {**r, "pre_bullet_text": txt, "final_text": new_txt, "label_source": f"{src}_bullet_restored"}
                bullet_restored_counts[src] += 1
        final_pool.append(r)
        source_counts[str(r["label_source"])] += 1

    for vr in vlm_rows:
        cid = str(vr["crop_id"])
        pm = pend_meta.get(cid, {})
        rat = str(pm.get("menu_rating", vr.get("menu_rating", "5")))
        st = str(vr.get("status") or "UNLABELED").upper()
        txt = str(vr.get("text") or "").strip()
        vlm_status_by_rating[rat][st] += 1

        base = {
            **pm,
            "vlm_model": "gemini-3.8-flash",
            "vlm_status": st,
            "vlm_text": txt,
        }
        if st == "OK" and txt:
            new_txt, restored = maybe_restore_leading_bullet(txt, str(pm.get("pred_l4_v15") or ""))
            if restored:
                rec = {**base, "pre_bullet_text": txt, "label_source": "vlm_gemini38_ok_bullet_restored", "final_text": new_txt}
                bullet_restored_counts["vlm_gemini38_ok"] += 1
            else:
                rec = {**base, "label_source": "vlm_gemini38_ok", "final_text": txt}
            final_pool.append(rec)
            source_counts[rec["label_source"]] += 1
        elif st == "NOISE":
            rec = {**base, "label_source": "vlm_gemini38_noise_blank", "final_text": ""}
            final_pool.append(rec)
            source_counts["vlm_gemini38_noise_blank"] += 1
        elif st == "MULTILINE":
            rec = {
                **base,
                "label_source": "quarantine_vlm_gemini38_multiline",
                "final_text": txt,
            }
            all_ml.append(rec)
            source_counts["quarantine_vlm_gemini38_multiline"] += 1
        else:
            rec = {**base, "label_source": f"excluded_vlm_{st.lower()}", "final_text": txt}
            excluded.append(rec)
            source_counts[f"excluded_vlm_{st.lower()}"] += 1

    for r in paddle_ml:
        source_counts["quarantine_paddle_multiline"] += 1

    final_pool.sort(key=lambda x: (-int(x.get("menu_rating", 0)), str(x.get("page_id", "")), str(x.get("crop_id", ""))))
    all_ml.sort(key=lambda x: (-int(x.get("menu_rating", 0)), str(x.get("page_id", "")), str(x.get("crop_id", ""))))
    excluded.sort(key=lambda x: (-int(x.get("menu_rating", 0)), str(x.get("page_id", "")), str(x.get("crop_id", ""))))

    p_pool = ORG_DIR / "r35_final_ctc_training_pool.jsonl"
    p_ml = ORG_DIR / "r35_all_multiline_quarantine.jsonl"
    p_ex = ORG_DIR / "r35_vlm_excluded_trunc_uncertain.jsonl"

    for path, data in ((p_pool, final_pool), (p_ml, all_ml), (p_ex, excluded)):
        with path.open("w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    cost = measure_sdk_cost(VLM_DIR / "vlm_cache/requests")
    blanks_total = sum(1 for r in final_pool if not str(r.get("final_text") or "").strip())
    nonblank_total = len(final_pool) - blanks_total

    report = {
        "total_r35_crops_accounted": len(final_pool) + len(all_ml) + len(excluded),
        "final_ctc_training_pool_total": len(final_pool),
        "final_ctc_nonblank": nonblank_total,
        "final_ctc_verified_blanks": blanks_total,
        "final_ctc_by_rating": dict(Counter(str(r.get("menu_rating")) for r in final_pool)),
        "all_multiline_quarantine_total": len(all_ml),
        "all_multiline_by_source": dict(Counter(str(r.get("label_source")) for r in all_ml)),
        "excluded_trunc_uncertain_total": len(excluded),
        "vlm_status_by_rating": {k: dict(v) for k, v in vlm_status_by_rating.items()},
        "bullet_restored_counts": dict(bullet_restored_counts),
        "label_source_counts": dict(source_counts.most_common()),
        "sdk_billed_usage_and_cost": cost,
        "outputs": {
            "final_ctc_pool": str(p_pool),
            "all_multiline_quarantine": str(p_ml),
            "excluded_trunc_uncertain": str(p_ex),
        },
    }
    rep_path = ORG_DIR / "r35_final_dataset_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
