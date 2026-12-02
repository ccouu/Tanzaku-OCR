"""Apply the 22 manually marked CW rotation angles to Batch 6 oriented_sources/*.png
and update pages_manifest.jsonl (leaving data/raw/ untouched; idempotent via rotation_fix_audit.json).
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from PIL import Image

ROOT = Path(r"D:\profolio\japanese_translation")
ROT_JSON = ROOT / "reviews/menu_batch6_rotation_angles.json"
OUT_DIR = ROOT / "data/processed/recognition/retty_quality_batch6_ppv6_20261130"
PAGES_MANIFEST = OUT_DIR / "pages_manifest.jsonl"
AUDIT_JSON = OUT_DIR / "rotation_fix_audit.json"

PIL_CW_MAP = {
    90: Image.Transpose.ROTATE_270,
    180: Image.Transpose.ROTATE_180,
    270: Image.Transpose.ROTATE_90,
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    if AUDIT_JSON.is_file():
        print(f"[SKIP] Already applied (found {AUDIT_JSON})")
        return 0

    rot_doc = json.loads(ROT_JSON.read_text(encoding="utf-8"))
    rot_by_pid = {
        rec["page_id"]: int(rec["fix_rotate_cw_deg"])
        for rec in rot_doc.get("rotations", {}).values()
        if int(rec.get("fix_rotate_cw_deg", 0)) in PIL_CW_MAP
    }

    rows = [json.loads(l) for l in PAGES_MANIFEST.read_text(encoding="utf-8").splitlines() if l.strip()]
    applied = []
    for r in rows:
        pid = r["page_id"]
        deg = rot_by_pid.get(pid, 0)
        if deg == 0:
            continue
        img_p = (ROOT / r["upright_png_rel"]).resolve()
        if not img_p.is_file():
            raise FileNotFoundError(f"Missing oriented page PNG: {img_p}")
        with Image.open(img_p) as im:
            old_wh = list(im.size)
            rot_im = im.transpose(PIL_CW_MAP[deg])
            new_wh = list(rot_im.size)
            rot_im.save(img_p, format="PNG", compress_level=1)
        r["rotation_cw_applied"] = (int(r.get("rotation_cw_applied", 0)) + deg) % 360
        r["upright_sha256"] = sha256_file(img_p)
        applied.append({
            "page_id": pid,
            "fix_rotate_cw_deg": deg,
            "old_wh": old_wh,
            "new_wh": new_wh,
            "upright_png_rel": r["upright_png_rel"],
            "new_upright_sha256": r["upright_sha256"],
        })

    tmp = PAGES_MANIFEST.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(PAGES_MANIFEST)

    audit = {
        "applied_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_rotations_json": str(ROT_JSON.relative_to(ROOT).as_posix()),
        "pages_rotated": len(applied),
        "raw_files_untouched": True,
        "entries": applied,
    }
    AUDIT_JSON.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[DONE] Rotated {len(applied)} Batch 6 oriented_sources PNGs and updated {PAGES_MANIFEST} (audit: {AUDIT_JSON})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
