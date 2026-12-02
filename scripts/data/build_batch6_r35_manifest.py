"""Build priority-ordered (Rating 5 -> Rating 4 -> Rating 3) pages_manifest for Batch 6
using the 962 manually approved menus and their rotated upright oriented_sources/*.png.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(r"D:\profolio\japanese_translation")
LABELS_JSON = ROOT / "reviews/menu_batch6_manual_labels.json"
IN_MANIFEST = ROOT / "data/processed/recognition/retty_quality_batch6_ppv6_20261130/pages_manifest.jsonl"
OUT_MANIFEST = ROOT / "data/processed/recognition/retty_quality_batch6_ppv6_20261130/pages_manifest_r35_priority5.jsonl"


def main() -> int:
    labels_by_pid = {
        v["page_id"]: v
        for v in json.loads(LABELS_JSON.read_text(encoding="utf-8")).get("labels", {}).values()
    }
    rows = [json.loads(l) for l in IN_MANIFEST.read_text(encoding="utf-8").splitlines() if l.strip()]

    kept = []
    counts = {"5": 0, "4": 0, "3": 0}
    for r in rows:
        lrec = labels_by_pid.get(r["page_id"], {})
        rat = str(lrec.get("label") or "")
        if rat not in ("5", "4", "3"):
            continue
        rec = dict(r)
        rec["manual_rating"] = rat
        rec["heavily_handwritten"] = bool(lrec.get("heavily_handwritten", False))
        kept.append(rec)
        counts[rat] += 1

    # Priority order: Rating 5 first, then Rating 4, then Rating 3 (stable by page_id within rating)
    priority = {"5": 0, "4": 1, "3": 2}
    kept.sort(key=lambda x: (priority[x["manual_rating"]], x["page_id"]))

    with OUT_MANIFEST.open("w", encoding="utf-8") as f:
        for rec in kept:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[DONE] Wrote {len(kept)} priority-ordered R3-5 pages to {OUT_MANIFEST} | counts={counts}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
