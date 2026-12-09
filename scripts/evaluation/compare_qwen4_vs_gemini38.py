#!/usr/bin/env python3
"""Compare Qwen4-35B-A3B (Colab A100) vs gemini-3.8-flash on:
  1. 200-crop Rating-5 pending_vlm canvas transcription
  2. Golden-100 5-language menu dictionary translation
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "outputs/recognition/evaluation/ad_hoc/vlm_qwen4_vs_gemini38_200crops_20261206"
GEM_G100 = ROOT / "outputs/recognition/evaluation/ad_hoc/dict_refine_golden100_20261204/golden100_refined.json"
QW_G100 = EXP_DIR / "qwen4_golden100_results.json"

HANGUL_RE = re.compile(r"[\uac00-\ud7af\u1100-\u11ff\u3130-\u318f]")
CJK_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff]")
LATIN_BINOMIAL_RE = re.compile(r"\([A-Z][a-z]+\s+[a-z]+[^)]*\)")
ALLOWED_ROLES = {
    "dish", "ingredient", "preparation", "sauce_flavor", "qualifier",
    "course_modifier", "proper_origin", "proper_brand", "proper_shop",
    "meta_notice", "meta_phrase",
}
PROPER_ROLES = {"proper_origin", "proper_brand", "proper_shop"}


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


def compare_vlm() -> None:
    gem = {
        r["crop_id"]: r
        for r in [
            json.loads(l)
            for l in (EXP_DIR / "ppv6_crops/labeled_crops.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
    }
    qw_all = json.loads((EXP_DIR / "qwen4_results.json").read_text(encoding="utf-8"))
    qw = {r["crop_id"]: r for r in qw_all["labeled_crops"]}
    meta = {
        r["crop_id"]: r
        for r in json.loads((EXP_DIR / "sample_200_meta.json").read_text(encoding="utf-8"))["crops"]
    }

    print("=== 1. VLM CANVAS LABELING (200 HARD RATING-5 PENDING_VLM CROPS) ===")
    print(
        f"Qwen4-35B-A3B speed: total={qw_all['total_latency_sec']}s | "
        f"{qw_all['sec_per_canvas']}s/canvas | {qw_all['crops_per_sec']} crops/s"
    )
    print(
        "Per-canvas (id, parsed, errors, sec):",
        [(c["canvas_id"], c["parsed_count"], len(c["errors"]), c["latency_sec"]) for c in qw_all["canvases"]],
    )
    print("Gemini-3.8-flash statuses:", dict(Counter(r["status"] for r in gem.values())))
    print("Qwen4-35B-A3B    statuses:", dict(Counter(r["status"] for r in qw.values())))

    both_ok = [cid for cid in gem if gem[cid]["status"] == "OK" and qw[cid]["status"] == "OK"]
    exact_ok = sum(1 for cid in both_ok if gem[cid]["text"] == qw[cid]["text"])
    nospace_ok = sum(1 for cid in both_ok if ns(gem[cid]["text"]) == ns(qw[cid]["text"]))
    tot_ed = sum(lev(ns(gem[cid]["text"]), ns(qw[cid]["text"])) for cid in both_ok)
    tot_ch = sum(len(ns(gem[cid]["text"])) for cid in both_ok)
    print(
        f"Both OK: {len(both_ok)}/200 | Exact: {exact_ok}/{len(both_ok)} ({exact_ok/max(len(both_ok),1)*100:.1f}%) | "
        f"NoSpace: {nospace_ok}/{len(both_ok)} ({nospace_ok/max(len(both_ok),1)*100:.1f}%) | "
        f"CER(vs Gem): {tot_ed/max(tot_ch,1)*100:.2f}%"
    )

    for hw_flag, name in [(False, "Printed"), (True, "Handwritten")]:
        sub = [cid for cid in both_ok if bool(meta[cid].get("menu_heavily_handwritten")) == hw_flag]
        ex = sum(1 for cid in sub if ns(gem[cid]["text"]) == ns(qw[cid]["text"]))
        ed = sum(lev(ns(gem[cid]["text"]), ns(qw[cid]["text"])) for cid in sub)
        ch = sum(len(ns(gem[cid]["text"])) for cid in sub)
        print(f"  {name:11s}: both_ok={len(sub)}, nospace_match={ex}/{len(sub)} ({ex/max(len(sub),1)*100:.1f}%), CER={ed/max(ch,1)*100:.2f}%")

    for tag, src in [("Gemini3.8", gem), ("Qwen4-35B", qw)]:
        m_l4 = sum(1 for cid, r in src.items() if r["status"] == "OK" and ns(r["text"]) == ns(meta[cid].get("pred_l4_v15")))
        m_q3 = sum(1 for cid, r in src.items() if r["status"] == "OK" and ns(r["text"]) == ns(meta[cid].get("pred_qwen3vl")))
        m_pd = sum(1 for cid, r in src.items() if r["status"] == "OK" and ns(r["text"]) == ns(meta[cid].get("pred_paddleocr_vl")))
        m_any = sum(
            1
            for cid, r in src.items()
            if r["status"] == "OK"
            and ns(r["text"]) in {ns(meta[cid].get(k)) for k in ("pred_l4_v15", "pred_qwen3vl", "pred_paddleocr_vl")}
        )
        print(f"  {tag} OK matches prior local: L4={m_l4}, Qwen3-4B={m_q3}, Paddle={m_pd}, Any={m_any}")

    diffs = [cid for cid in both_ok if ns(gem[cid]["text"]) != ns(qw[cid]["text"])]
    print(f"\nSample VLM disagreements ({len(diffs)} total where both OK):")
    for cid in diffs[:15]:
        m = meta[cid]
        print(
            f"  {cid} (hw={m['menu_heavily_handwritten']}, v={m['orientation_flag']}) | "
            f"Gem={gem[cid]['text']!r} | Qw4={qw[cid]['text']!r} | "
            f"L4={m['pred_l4_v15']!r} Q3={m['pred_qwen3vl']!r} Pd={m['pred_paddleocr_vl']!r}"
        )


def audit_trans(items: list[dict[str, Any]]) -> dict[str, int]:
    issues = Counter()
    for it in items:
        role = str(it.get("semantic_role") or "")
        if role not in ALLOWED_ROLES:
            issues["bad_role"] += 1
        if bool(it.get("is_proper_noun")) != (role in PROPER_ROLES):
            issues["proper_noun_mismatch"] += 1
        for k in ("en", "zh_hans", "zh_hant", "ko", "de"):
            v = str(it.get(k) or "").strip()
            if not v:
                issues[f"empty_{k}"] += 1
        en, de = str(it.get("en") or ""), str(it.get("de") or "")
        zh_s, zh_t = str(it.get("zh_hans") or ""), str(it.get("zh_hant") or "")
        if CJK_RE.search(en) or CJK_RE.search(de):
            issues["cjk_in_en_de"] += 1
        if HANGUL_RE.search(en + de + zh_s + zh_t):
            issues["hangul_leak"] += 1
        if LATIN_BINOMIAL_RE.search(en + de):
            issues["latin_binomial"] += 1
    return dict(issues)


def compare_translation() -> None:
    if not QW_G100.is_file():
        print("\n[Translation comparison skipped: qwen4_golden100_results.json not yet downloaded]")
        return
    gem_list = json.loads(GEM_G100.read_text(encoding="utf-8"))
    qw_obj = json.loads(QW_G100.read_text(encoding="utf-8"))
    qw_list = qw_obj.get("items", [])
    gem_by_id = {str(r["id"]): r for r in gem_list}
    qw_by_id = {str(r["id"]): r for r in qw_list}

    print("\n=== 2. GOLDEN-100 5-LANGUAGE MENU TRANSLATION ===")
    print(
        f"Qwen4-35B-A3B speed: {qw_obj['total_outputs']}/{qw_obj['total_inputs']} terms in "
        f"{qw_obj['total_latency_sec']}s ({qw_obj['terms_per_sec']} terms/s) | errors={qw_obj.get('errors')}"
    )
    print("Gemini-3.8-flash QA issues:", audit_trans(gem_list))
    print("Qwen4-35B-A3B    QA issues:", audit_trans(qw_list))

    matched_ids = [i for i in gem_by_id if i in qw_by_id]
    role_eq = sum(1 for i in matched_ids if gem_by_id[i].get("semantic_role") == qw_by_id[i].get("semantic_role"))
    prop_eq = sum(1 for i in matched_ids if bool(gem_by_id[i].get("is_proper_noun")) == bool(qw_by_id[i].get("is_proper_noun")))
    rel_eq = sum(1 for i in matched_ids if bool(gem_by_id[i].get("is_menu_relevant")) == bool(qw_by_id[i].get("is_menu_relevant")))
    print(
        f"Agreement on {len(matched_ids)}/100: role={role_eq}%, is_proper_noun={prop_eq}%, is_menu_relevant={rel_eq}%"
    )

    # Check Taiwan zh-Hant culinary localization test terms!
    tw_tests = ["サーモン", "チーズ", "ポテト", "アボカド", "ホタテ", "刺し", "唐揚げ", "田楽", "丸干しこまい", "新政", "売り切れゴメン", "もも"]
    gem_by_jp = {r["input_text"]: r for r in gem_list}
    qw_by_jp = {r.get("input_text", ""): r for r in qw_list}
    print("\nSide-by-side spotlight (Gemini-3.8-flash vs Qwen4-35B-A3B):")
    for jp in tw_tests:
        g = gem_by_jp.get(jp, {})
        q = qw_by_jp.get(jp, {})
        print(f"  [{jp}]")
        print(f"    Gem: en={g.get('en')!r} | zhS={g.get('zh_hans')!r} | zhT={g.get('zh_hant')!r} | ko={g.get('ko')!r} | de={g.get('de')!r} | role={g.get('semantic_role')}")
        print(f"    Qw4: en={q.get('en')!r} | zhS={q.get('zh_hans')!r} | zhT={q.get('zh_hant')!r} | ko={q.get('ko')!r} | de={q.get('de')!r} | role={q.get('semantic_role')}")


if __name__ == "__main__":
    compare_vlm()
    compare_translation()
