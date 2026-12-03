"""Source image decoding, provenance digests, and manifest writes."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any, Sequence

from PIL import Image, ImageOps


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def append_jsonl(path: Path, records: Sequence[dict[str, Any]]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_exif_transposed_rgb(blob: bytes) -> tuple[Image.Image, dict[str, Any]]:
    """Decode image bytes, preserve EXIF provenance, and apply EXIF transpose before inference/cropping."""
    with Image.open(io.BytesIO(blob)) as raw_im:
        raw_im.verify()
    with Image.open(io.BytesIO(blob)) as raw_im:
        fmt = raw_im.format
        raw_w, raw_h = raw_im.size
        exif_orientation = 1
        try:
            exif = raw_im.getexif()
            if exif and 274 in exif:
                exif_orientation = int(exif[274])
        except Exception:
            exif_orientation = 1
        transposed = ImageOps.exif_transpose(raw_im)
        rgb = transposed.convert("RGB")
        w, h = rgb.size
    return rgb, {
        "format": fmt,
        "raw_width": raw_w,
        "raw_height": raw_h,
        "exif_orientation": exif_orientation,
        "exif_transposed": exif_orientation not in (1, 0),
        "width": w,
        "height": h,
    }
