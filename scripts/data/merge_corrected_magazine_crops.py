from __future__ import annotations

import hashlib
import json
import pathlib
import shutil
from collections import Counter
from datetime import datetime, timezone
from typing import Any

from PIL import Image

WORKSPACE = pathlib.Path(r"D:\profolio\japanese_translation").resolve()
OLD_CROPS_ROOT = WORKSPACE / "data/processed/recognition/magazine_ppv6_20261124/ppv6_crops"
NEW_DS_DIR = WORKSPACE / "data/processed/recognition/magazine_ppv6_corrected_20261124"
REPL_CROPS_ROOT = NEW_DS_DIR / "ppv6_replacements_only"
OUT_CROPS_ROOT = NEW_DS_DIR / "ppv6_crops"


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    (OUT_CROPS_ROOT / "crops_display").mkdir(parents=True, exist_ok=True)
    (OUT_CROPS_ROOT / "crops_ctc").mkdir(parents=True, exist_ok=True)

    pages = [
        json.loads(l)
        for l in (NEW_DS_DIR / "magazine_pages_manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    page_by_id = {p["page_id"]: p for p in pages}
    repl_pids = {p["page_id"] for p in pages if p.get("is_replacement")}
    unchanged_pids = {p["page_id"] for p in pages if not p.get("is_replacement")}

    # 1. Load & verify unaffected crops + labels from OLD_CROPS_ROOT
    old_crops = [
        json.loads(l)
        for l in (OLD_CROPS_ROOT / "crops_manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    old_labels = [
        json.loads(l)
        for l in (OLD_CROPS_ROOT / "labeled_crops.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    old_crop_by_id = {c["crop_id"]: c for c in old_crops}

    merged_crops: list[dict[str, Any]] = []
    merged_labels: list[dict[str, Any]] = []

    reused_verified = 0
    for lbl in old_labels:
        cid = lbl["crop_id"]
        pid = lbl["source_menu"]
        assert pid in unchanged_pids, f"Stale replacement page leaked into old labels: {pid}"
        cm = old_crop_by_id[cid]
        src_disp = OLD_CROPS_ROOT / cm["display_crop"]
        src_ctc = OLD_CROPS_ROOT / cm["ctc_crop"]
        assert src_disp.exists() and src_ctc.exists(), f"Missing unchanged crop PNG for {cid}"
        # Exact pixel/SHA verification before reusing label
        assert sha256_file(src_ctc) == cm["ctc_sha256"] == lbl["ctc_sha256"], f"CTC SHA mismatch for {cid}"
        assert cm["source_sha256"] == page_by_id[pid]["upright_sha256"], f"Page SHA mismatch for {cid}"

        shutil.copy2(src_disp, OUT_CROPS_ROOT / "crops_display" / f"{cid}.png")
        shutil.copy2(src_ctc, OUT_CROPS_ROOT / "crops_ctc" / f"{cid}.png")

        cm_out = dict(cm)
        cm_out["dataset_version"] = "magazine_ppv6_corrected_20261124"
        cm_out["label_origin"] = "reused_verified_unchanged"
        lbl_out = dict(lbl)
        lbl_out["dataset_version"] = "magazine_ppv6_corrected_20261124"
        lbl_out["label_origin"] = "reused_verified_unchanged"
        lbl_out["ctc_wh"] = cm["ctc_wh"]
        lbl_out["display_wh"] = cm["display_wh"]
        merged_crops.append(cm_out)
        merged_labels.append(lbl_out)
        reused_verified += 1

    # 2. Load & add newly cropped/labeled replacement crops from REPL_CROPS_ROOT
    repl_crops = [
        json.loads(l)
        for l in (REPL_CROPS_ROOT / "crops_manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    repl_labels = [
        json.loads(l)
        for l in (REPL_CROPS_ROOT / "labeled_crops.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    repl_crop_by_id = {c["crop_id"]: c for c in repl_crops}

    added_repl = 0
    for lbl in repl_labels:
        cid = lbl["crop_id"]
        pid = lbl["source_menu"]
        assert pid in repl_pids, f"Non-replacement page in repl labels: {pid}"
        cm = repl_crop_by_id[cid]
        src_disp = REPL_CROPS_ROOT / cm["display_crop"]
        src_ctc = REPL_CROPS_ROOT / cm["ctc_crop"]
        assert src_disp.exists() and src_ctc.exists()
        shutil.copy2(src_disp, OUT_CROPS_ROOT / "crops_display" / f"{cid}.png")
        shutil.copy2(src_ctc, OUT_CROPS_ROOT / "crops_ctc" / f"{cid}.png")

        cm_out = dict(cm)
        cm_out["dataset_version"] = "magazine_ppv6_corrected_20261124"
        cm_out["label_origin"] = "new_vlm_replacement_v2"
        lbl_out = dict(lbl)
        lbl_out["dataset_version"] = "magazine_ppv6_corrected_20261124"
        lbl_out["label_origin"] = "new_vlm_replacement_v2"
        lbl_out["ctc_wh"] = cm["ctc_wh"]
        lbl_out["display_wh"] = cm["display_wh"]
        merged_crops.append(cm_out)
        merged_labels.append(lbl_out)
        added_repl += 1

    # Write unified manifests
    (OUT_CROPS_ROOT / "crops_manifest.jsonl").write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in merged_crops) + "\n", encoding="utf-8"
    )
    (OUT_CROPS_ROOT / "labeled_crops.jsonl").write_text(
        "\n".join(json.dumps(l, ensure_ascii=False) for l in merged_labels) + "\n", encoding="utf-8"
    )
    ctc_lines = [
        f"{l['ctc_crop']}\t{l['text']}"
        for l in merged_labels
        if str(l.get("status", "")).upper() == "OK" and str(l.get("text", "")).strip()
    ]
    (OUT_CROPS_ROOT / "ctc_labels.txt").write_text("\n".join(ctc_lines) + "\n", encoding="utf-8")

    # Detailed audit
    by_split_status: dict[str, Counter] = {"train": Counter(), "val": Counter(), "test": Counter()}
    ok_width_stats: dict[str, dict[str, int]] = {
        s: {"ok_total": 0, "ok_le512": 0, "ok_gt512": 0, "ok_horiz": 0, "ok_vert": 0}
        for s in ("train", "val", "test")
    }
    repl_page_status: dict[str, Counter] = {}
    for l in merged_labels:
        sp = l["split"]
        st = str(l.get("status", "")).upper()
        by_split_status[sp][st] += 1
        if l["source_menu"] in repl_pids:
            repl_page_status.setdefault(l["source_menu"], Counter())[st] += 1
        if st == "OK" and str(l.get("text", "")).strip():
            w = int(l["ctc_wh"][0])
            ok_width_stats[sp]["ok_total"] += 1
            if w <= 512:
                ok_width_stats[sp]["ok_le512"] += 1
            else:
                ok_width_stats[sp]["ok_gt512"] += 1
            if int(l.get("orientation_flag", 0)) == 1:
                ok_width_stats[sp]["ok_vert"] += 1
            else:
                ok_width_stats[sp]["ok_horiz"] += 1

    audit = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_version": "magazine_ppv6_corrected_20261124",
        "reused_verified_unchanged_crops": reused_verified,
        "added_replacement_crops": added_repl,
        "total_crops": len(merged_labels),
        "by_split_status": {k: dict(v) for k, v in by_split_status.items()},
        "ok_width_and_hv_stats": ok_width_stats,
        "replacement_per_page_status": {k: dict(v) for k, v in sorted(repl_page_status.items())},
    }
    (OUT_CROPS_ROOT / "merge_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[merge] AUDIT:", json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
