"""Generate Stage 4 v2 golden parity fixtures for L2_v09 EMA 2250 (per_crop_std + 5 buckets 64..512)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.recognition.canonical_ctc import fold_parenthesis_logits
from src.recognition.label_normalization import normalize_digits, normalize_parentheses
from src.recognition.long_line_inference import bucket_image, owned_tokens, window_ranges
from src.recognition.render.unified_renderer import RendererConfig, render_specs
from src.deployment.bundle_manifest import sha256_file
from src.deployment.coreml_export import _canonical_greedy_from_logits
from src.deployment.stage4_v2_export import (
    STAGE4_V2_BUNDLE_ID,
    load_pinned_v2_recognizer,
    preprocess_crop_per_crop_std,
)

OUT_DIR = ROOT / "outputs/deployment/coreml_export_l2v09_ppv6_20261128/golden_fixtures"
FONTS_DIR = ROOT / "outputs/recognition/training_runs/l2_1901_digits4_real40_1000/payload/fonts/train"


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model, bundle, _ = load_pinned_v2_recognizer(root=ROOT, device="cpu")
    vocab = json.loads(Path(bundle["assets"]["vocab_2250"]["path"]).read_text(encoding="utf-8"))
    chars = vocab["characters"]
    c2i = {c: i + 1 for i, c in enumerate(chars)}
    i2c = {v: k for k, v in c2i.items()}
    expanded_char = chars[2200]

    specs = [
        {"record_id": "v2_g01_len1_64px", "original_text": "鯛", "orientation_flag": 0, "stream": "golden", "kl_mask": False, "is_negative": False, "negative_verified": False, "appearance": "clean", "target_gh_bin": "medium"},
        {"record_id": "v2_g02_len2_dish", "original_text": "刺身", "orientation_flag": 0, "stream": "golden", "kl_mask": False, "is_negative": False, "negative_verified": False, "appearance": "clean", "target_gh_bin": "medium"},
        {"record_id": "v2_g03_horiz_phrase", "original_text": "季節の先付と前菜", "orientation_flag": 0, "stream": "golden", "kl_mask": False, "is_negative": False, "negative_verified": False, "appearance": "clean", "target_gh_bin": "medium"},
        {"record_id": "v2_g04_vert_dish", "original_text": "まぐろ丼", "orientation_flag": 1, "stream": "golden", "kl_mask": False, "is_negative": False, "negative_verified": False, "appearance": "clean", "target_gh_bin": "medium"},
        {"record_id": "v2_g05_price_brackets", "original_text": "和牛ロース ¥1,280(税込)", "orientation_flag": 0, "stream": "golden", "kl_mask": False, "is_negative": False, "negative_verified": False, "appearance": "clean", "target_gh_bin": "medium"},
        {"record_id": "v2_g06_repeated_digits", "original_text": "880円", "orientation_flag": 0, "stream": "golden", "kl_mask": False, "is_negative": False, "negative_verified": False, "appearance": "clean", "target_gh_bin": "medium"},
        {"record_id": "v2_g07_blank_negative", "original_text": "", "orientation_flag": 0, "stream": "golden_blank", "kl_mask": False, "is_negative": True, "negative_verified": True, "negative_verification_source": "procedural_text_free_renderer_v1", "appearance": "clean", "target_gh_bin": "medium"},
        {"record_id": "v2_g08_expanded_2250", "original_text": f"特{expanded_char}焼", "orientation_flag": 0, "stream": "golden", "kl_mask": False, "is_negative": False, "negative_verified": False, "appearance": "clean", "target_gh_bin": "medium"},
        {"record_id": "v2_g09_fish_kanji", "original_text": "鯖味噌煮", "orientation_flag": 0, "stream": "golden", "kl_mask": False, "is_negative": False, "negative_verified": False, "appearance": "clean", "target_gh_bin": "medium"},
        {"record_id": "v2_g10_long_gt512", "original_text": "黒毛和牛サーロインステーキと季節野菜のグリル特選ソース添え 3,980円(税込)", "orientation_flag": 0, "stream": "golden", "kl_mask": False, "is_negative": False, "negative_verified": False, "appearance": "clean", "target_gh_bin": "medium"},
    ]

    # Render first 9 standard lines with 5-bucket renderer
    rendered, _ = render_specs(
        specs[:9],
        fonts_dir=FONTS_DIR,
        out_images_dir=OUT_DIR / "images",
        rel_prefix="images",
        vocab_chars=chars,
        config=RendererConfig(base_seed=2026112800, recipe_version="stage4_v2_golden"),
        workers=1,
        manifest_out_path=OUT_DIR / "golden_rendered.jsonl",
    )

    golden_rows: list[dict[str, Any]] = []
    with torch.inference_mode():
        for rec in rendered:
            img_p = OUT_DIR / rec["image_rel"]
            ori = int(rec["orientation_flag"])
            vw = int(rec["valid_width"])
            bucket = int(rec["bucket"])
            vt = (vw + 3) // 4
            with Image.open(img_p) as im:
                t_in, _ = preprocess_crop_per_crop_std(im, bucket_width=bucket, valid_width=vw)
            logits = model(t_in, torch.tensor([ori], dtype=torch.int64), torch.tensor([vt], dtype=torch.int64))[:vt].numpy()
            greedy = _canonical_greedy_from_logits(logits, c2i, i2c)
            golden_rows.append(
                {
                    "record_id": rec["record_id"],
                    "truth": rec["canonical_text"],
                    "image_rel": rec["image_rel"],
                    "image_sha256": sha256_file(img_p),
                    "orientation_flag": ori,
                    "valid_width": vw,
                    "bucket": bucket,
                    "valid_T": vt,
                    "greedy_ocr": greedy,
                }
            )

    # Reuse the existing >512px strip image or synthesize one by concatenating 2 golden strips cleanly
    long_img_path = OUT_DIR / "images/v2_long_gt512_overlap100.png"
    src_long = ROOT / "outputs/deployment/coreml_export_iphone_20261123/golden_fixtures/images/cm11_long_gt512_overlap100.png"
    with Image.open(src_long) as lim:
        lim.convert("RGB").save(long_img_path)
        ranges = window_ranges(lim.width, max_width=512, overlap=100)
        canon_paths = []
        with torch.inference_mode():
            for left, right in ranges:
                fitted, meta = bucket_image(lim.crop((left, 0, right, 64)), max_width=512)
                t_in, _ = preprocess_crop_per_crop_std(fitted, bucket_width=int(meta["canvas"]), valid_width=int(meta["valid_width"]))
                vl = int(meta["input_length"])
                logits = model(t_in, torch.tensor([0], dtype=torch.int64), torch.tensor([vl], dtype=torch.int64))[:vl]
                folded = fold_parenthesis_logits(logits, c2i, drop_aliases=False)
                canon_paths.append(folded[:vl, 0].argmax(-1).tolist())
        merged_txt = normalize_digits(
            normalize_parentheses("".join(i2c.get(t, "") for t in owned_tokens(canon_paths, ranges)))
        ).strip()

    out_doc = {
        "bundle_id": STAGE4_V2_BUNDLE_ID,
        "precision": "fp32",
        "ocr_golden_fixtures": golden_rows,
        "long_line_multi_window_fixture": {
            "image_rel": "images/v2_long_gt512_overlap100.png",
            "image_sha256": sha256_file(long_img_path),
            "width": lim.width,
            "window_ranges": [list(r) for r in ranges],
            "merged_canonical_greedy_ocr": merged_txt,
        },
    }
    out_json = OUT_DIR / "coreml_v2_golden_parity_fixtures.json"
    out_json.write_text(json.dumps(out_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[PASS] Generated {len(golden_rows)} V2 OCR golden fixtures + long-line fixture -> {out_json}", flush=True)
    for r in golden_rows:
        print(f"  {r['record_id']}: bucket={r['bucket']} vw={r['valid_width']} truth={r['truth']!r} -> greedy={r['greedy_ocr']!r}")
    print(f"  long_gt512 (w={lim.width}, windows={len(ranges)}): {merged_txt!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
