"""Save and replay an inspector's DBNet map with the installed PaddleX postprocessor."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def save_dbnet_snapshot(directory: Path, adapter, runtime_config, source_sha256: str) -> None:
    prob_map, source_size = adapter.probability_snapshot()
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "probability.npy", prob_map, allow_pickle=False)

    # Use a fixed 0–1 scale so colors are comparable across uploads.
    intensity = np.clip(prob_map * 255, 0, 255).astype(np.uint8)
    rgb = cv2.applyColorMap(intensity, cv2.COLORMAP_TURBO)[..., ::-1]
    alpha = np.clip(prob_map * 190, 0, 190).astype(np.uint8)
    Image.fromarray(np.dstack((rgb, alpha))).save(directory / "heatmap.png")
    (directory / "config.json").write_text(json.dumps({
        "source_size": source_size,
        "source_sha256": source_sha256,
        "runtime_config": runtime_config,
    }), encoding="utf-8")


def replay_dbnet_snapshot(directory: Path, adapter, source_sha256: str, threshold: float, expansion: float):
    from paddlex.inference.models.text_detection.processors import DBPostProcess

    snapshot = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if snapshot["source_sha256"] != source_sha256:
        raise ValueError("The saved probability map belongs to a different source image.")
    probability = np.load(directory / "probability.npy", allow_pickle=False)
    source_width, source_height = snapshot["source_size"]
    config = snapshot["runtime_config"]
    post = {**config["post_op"], "thresh": threshold, "unclip_ratio": expansion}
    processor = DBPostProcess(**post)
    processor.min_size = post["min_size"]
    height, width = probability.shape
    polygons, scores = processor.process(
        probability[None, :, :],
        (source_height, source_width, height / source_height, width / source_width),
        threshold, post["box_thresh"], expansion,
    )
    prediction = adapter.finalize_polygons(polygons, scores, probability, (source_width, source_height))
    return prediction, {**config, "post_op": post}
