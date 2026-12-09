#!/usr/bin/env python3
"""Analyze 10-crop vs 25-crop Qwen4-35B-A3B VLM and Golden-100 confidence calibration."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "outputs/recognition/evaluation/ad_hoc/vlm_qwen4_vs_gemini38_200crops_20261206"
GEM_G100 = ROOT / "outputs/recognition/evaluation/ad_hoc/dict_refine_golden100_20261204/golden100_refined.json"


def ns(s: Any) -> str:
    return re.sub(r"[\s\u3000]+", "", str(s or ""))


def lev(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def analyze_vlm() -> None:
    gem = {
        r["crop_id"]: r
        for r in [
            json.loads(l)
            for l in (EXP_DIR / "ppv6_crops/labeled_crops.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
    }
    q25_all = json.loads((EXP_DIR / "qwen4_results.json").read_text(encoding="utf-8"))
    q10_all = json.loads((EXP_DIR / "qwen4_10per_results.json").read_text(encoding="utf-8"))
    q25 = {r["crop_id"]: r for r in q25_all["labeled_crops"]}
    q10 = {r["crop_id"]: r for r in q10_all["labeled_crops"]}
    meta = {
        r["crop_id"]: r
        for r in json.loads((EXP_DIR / "sample_200_meta.json").read_text(encoding="utf-8"))["crops"]
    }

    print("=== PART A: 10-CROP vs 25-CROP QWEN4-35B-A3B (vs GEMINI-3.8-FLASH) ===")
    print(
        f"10-crop speed: total={q10_all['total_latency_sec']}s | "
        f"{q10_all['sec_per_canvas']}s/canvas | {q10_all['crops_per_sec']} crops/s"
    )
    print("25-crop statuses:", dict(Counter(r["status"] for r in q25.values())))
    print("10-crop statuses:", dict(Counter(r["status"] for r in q10.values())))
    print("Gemini  statuses:", dict(Counter(r["status"] for r in gem.values())))

    for label, src in [("Qwen4 25-crop", q25), ("Qwen4 10-crop", q10)]:
        both_ok = [cid for cid in gem if gem[cid]["status"] == "OK" and src[cid]["status"] == "OK"]
        nospace_ok = sum(1 for cid in both_ok if ns(gem[cid]["text"]) == ns(src[cid]["text"]))
        tot_ed = sum(lev(ns(gem[cid]["text"]), ns(src[cid]["text"])) for cid in both_ok)
        tot_ch = sum(len(ns(gem[cid]["text"])) for cid in both_ok)
        m_any = sum(
            1
            for cid, r in src.items()
            if r["status"] == "OK"
            and ns(r["text"]) in {ns(meta[cid].get(k)) for k in ("pred_l4_v15", "pred_qwen3vl", "pred_paddleocr_vl")}
        )
        print(
            f"\n[{label}] Both OK={len(both_ok)}/200 | NoSpace match={nospace_ok}/{len(both_ok)} "
            f"({nospace_ok/max(len(both_ok),1)*100:.1f}%) | CER={tot_ed/max(tot_ch,1)*100:.2f}% | "
            f"Matched prior local={m_any}"
        )
        for hw_flag, name in [(False, "Printed"), (True, "Handwritten")]:
            sub = [cid for cid in both_ok if bool(meta[cid].get("menu_heavily_handwritten")) == hw_flag]
            ex = sum(1 for cid in sub if ns(gem[cid]["text"]) == ns(src[cid]["text"]))
            ed = sum(lev(ns(gem[cid]["text"]), ns(src[cid]["text"])) for cid in sub)
            ch = sum(len(ns(gem[cid]["text"])) for cid in sub)
            print(f"  {name:11s}: both_ok={len(sub)}, nospace={ex}/{len(sub)} ({ex/max(len(sub),1)*100:.1f}%), CER={ed/max(ch,1)*100:.2f}%")

    # Check how many of the earlier spotlight errors were fixed by 10-crop!
    fixed = 0
    regressed = 0
    for cid in gem:
        if gem[cid]["status"] != "OK":
            continue
        ok25 = q25[cid]["status"] == "OK" and ns(q25[cid]["text"]) == ns(gem[cid]["text"])
        ok10 = q10[cid]["status"] == "OK" and ns(q10[cid]["text"]) == ns(gem[cid]["text"])
        if not ok25 and ok10:
            fixed += 1
        elif ok25 and not ok10:
            regressed += 1
    print(f"\n10-crop vs 25-crop net exact matches against Gemini OK: +{fixed} fixed, -{regressed} regressed (net {fixed - regressed:+d})")


def analyze_conf() -> None:
    gem_list = json.loads(GEM_G100.read_text(encoding="utf-8"))
    qw_obj = json.loads((EXP_DIR / "qwen4_golden100_conf_results.json").read_text(encoding="utf-8"))
    qw_list = qw_obj.get("items", [])
    gem_by_jp = {r["input_text"]: r for r in gem_list}
    qw_by_jp = {r.get("input_text", ""): r for r in qw_list}

    print("\n=== PART B: GOLDEN-100 CONFIDENCE CALIBRATION ===")
    print(
        f"Speed: {qw_obj['total_outputs']}/{qw_obj['total_inputs']} in {qw_obj['total_latency_sec']}s "
        f"({qw_obj['terms_per_sec']} terms/s) | errors={qw_obj.get('errors')}"
    )
    conf_counts = Counter(str(r.get("confidence", "missing")).lower() for r in qw_list)
    print("Confidence distribution:", dict(conf_counts))

    # Print all medium/low items!
    not_high = [r for r in qw_list if str(r.get("confidence", "")).lower() != "high"]
    print(f"\nFlagged NOT-HIGH ({len(not_high)}/100 -> would route to gemini-3.8-flash):")
    for r in not_high:
        jp = r.get("input_text", "")
        g = gem_by_jp.get(jp, {})
        print(
            f"  [{r.get('confidence')}] {jp} | Qw4 en={r.get('en')!r} (Gem={g.get('en')!r}) | "
            f"reason={r.get('not_sure_reason')!r}"
        )

    # Check spotlight traps specifically!
    traps = [
        "新政", "而今", "飛露喜", "八海山", "久保田", "黒霧島", "山崎", "グレイス甲州",
        "新政酒造", "石川亭", "丸干しこまい", "こまい", "めひかり丸干し", "ふーチャンプル",
        "売り切れゴメン", "クリミ", "もも", "バラ", "生", "梅", "かわ", "木の芽田楽",
    ]
    print("\nTrap / Hard-Term Calibration Check:")
    for jp in traps:
        r = qw_by_jp.get(jp, {})
        g = gem_by_jp.get(jp, {})
        print(
            f"  {jp:10s} | conf={str(r.get('confidence')):6s} | "
            f"Qw4={r.get('en')!r} vs Gem={g.get('en')!r} | reason={r.get('not_sure_reason')!r}"
        )


if __name__ == "__main__":
    analyze_vlm()
    analyze_conf()
