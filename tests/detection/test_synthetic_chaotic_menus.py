"""Unit & integration smoke test for `src.detection.synthetic_chaotic_menus`."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.detection.db_mobilenetv3 import anisotropic_offset_polygon
from src.detection.synthetic_chaotic_menus import generate_dbnet_chaotic_dataset


def test_concave_tight_polygon_shrink_no_fragmentation() -> None:
    """Regression test: shrinking a pinched concave vertical polygon must not sever it into fragments."""
    # Vertical polygon: wide at top/bottom (80px), narrow pinched waist in middle (18px)
    poly = np.array(
        [
            [10, 0], [90, 0],
            [90, 80], [59, 130], [59, 170], [90, 220], [90, 300],
            [10, 300], [10, 220], [41, 170], [41, 130], [10, 80],
        ],
        dtype=np.float32,
    )
    shrunk = anisotropic_offset_polygon(poly, ori_flag=1, cross_scale=0.42, along_scale=0.90, min_cross_px=3.0)
    assert len(shrunk) >= 4
    span_y = float(shrunk[:, 1].max() - shrunk[:, 1].min())
    assert span_y >= 240.0, f"Pinched concave polygon was severed (span_y={span_y:.1f} < 240)"


def test_generate_dbnet_chaotic_dataset_smoke(tmp_path: Path) -> None:
    jsonl_p = generate_dbnet_chaotic_dataset(tmp_path, num_pages=2, chaotic_ratio=0.5, seed=99)
    assert jsonl_p.is_file()
    rows = [json.loads(ln) for ln in jsonl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 2
    layouts = {r["layout"] for r in rows}
    assert layouts == {"chaotic_izakaya", "grid_sushi"}

    for r in rows:
        img_p = Path(r["image_abs"])
        assert img_p.is_file()
        with Image.open(img_p) as im:
            assert im.mode == "RGB"
            assert im.width >= 1000 and im.height >= 1000
        assert r["split"] == "train"
        assert r["hw"] is True
        assert len(r["polygons"]) >= 20
        for p in r["polygons"]:
            assert len(p["points"]) >= 4
            assert p["orientation_flag"] in (0, 1)
            assert p["ignore"] is False
            assert isinstance(p["text"], str) and len(p["text"]) > 0
