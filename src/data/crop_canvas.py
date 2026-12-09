"""Detector-independent numbered crop canvases and transcription export."""
from collections import Counter
import json
from pathlib import Path
import re
from typing import Dict, List, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont

from src.data.source_image_io import sha256_file, write_json_atomic


def load_font(size: int = 20) -> ImageFont.ImageFont:
    for candidate in (
        "C:/Windows/Fonts/consolab.ttf",
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/msgothic.ttc",
    ):
        p = Path(candidate)
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def render_horizontal_canvas(
    items: Sequence[Dict],
    output_root: Path,
    canvas_path: Path,
    target_row_height: int = 56,
    max_crop_width: int = 860,
) -> Tuple[int, int]:
    """Stack horizontal crops top-to-bottom with a left `[ID]` index gutter."""
    font_id = load_font(22)
    font_meta = load_font(13)
    gutter_w = 78
    pad_y = 14
    header_h = 44

    scaled_crops: List[Tuple[str, Dict, Image.Image]] = []
    max_w = 480
    total_h = header_h + pad_y

    for slot_idx, item in enumerate(items, start=1):
        slot_tag = f"[{slot_idx:02d}]"
        crop_path = output_root / item["display_crop"]
        with Image.open(crop_path) as im:
            im_rgb = im.convert("RGB")
            cw, ch = im_rgb.size
            if item["is_vertical"] and ch > cw * 1.35:
                scale = min(2.2, max(1.0, 180.0 / max(1, ch)))
                nw, nh = int(round(cw * scale)), int(round(ch * scale))
            else:
                scale = target_row_height / max(1.0, float(ch))
                nw = int(round(cw * scale))
                nh = target_row_height
                if nw > max_crop_width:
                    shrink = max_crop_width / float(nw)
                    nw = max_crop_width
                    nh = max(32, int(round(nh * shrink)))
            resized = im_rgb.resize((max(12, nw), max(12, nh)), Image.Resampling.BICUBIC)
        scaled_crops.append((slot_tag, item, resized))
        max_w = max(max_w, resized.size[0])
        total_h += max(resized.size[1], 42) + pad_y

    canvas_w = gutter_w + max_w + 32
    canvas = Image.new("RGB", (canvas_w, total_h), (250, 250, 250))
    draw = ImageDraw.Draw(canvas)

    draw.rectangle([0, 0, canvas_w, header_h], fill=(30, 41, 59))
    draw.text(
        (12, 12),
        f"{canvas_path.stem}  |  Read [01]..[{len(items):02d}] verbatim in Japanese",
        fill=(255, 255, 255),
        font=font_meta,
    )

    y = header_h + pad_y // 2
    for slot_tag, item, crop_im in scaled_crops:
        row_h = max(crop_im.size[1], 42)
        row_bg = (255, 255, 255) if int(slot_tag[1:-1]) % 2 == 1 else (244, 246, 250)
        draw.rectangle([0, y, canvas_w, y + row_h + pad_y - 2], fill=row_bg)
        draw.rectangle([0, y, gutter_w - 6, y + row_h + pad_y - 2], fill=(238, 242, 255))
        draw.line([(gutter_w - 6, y), (gutter_w - 6, y + row_h + pad_y - 2)], fill=(79, 70, 229), width=2)
        draw.text((10, y + (row_h - 22) // 2 + 2), slot_tag, fill=(185, 28, 28), font=font_id)

        paste_y = y + (row_h + pad_y - 2 - crop_im.size[1]) // 2
        canvas.paste(crop_im, (gutter_w + 8, paste_y))
        draw.rectangle(
            [gutter_w + 7, paste_y - 1, gutter_w + 8 + crop_im.size[0], paste_y + crop_im.size[1]],
            outline=(203, 213, 225),
            width=1,
        )
        draw.line([(0, y + row_h + pad_y - 2), (canvas_w, y + row_h + pad_y - 2)], fill=(203, 213, 225), width=1)
        y += row_h + pad_y

    canvas_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(canvas_path, compress_level=3)
    return canvas.size


def render_vertical_columns_canvas(
    items: Sequence[Dict],
    output_root: Path,
    canvas_path: Path,
    target_col_width: int = 58,
    max_crop_height: int = 760,
) -> Tuple[int, int]:
    """Pack upright vertical Japanese text lines (`縦書き`) side-by-side in numbered columns `[01]..[N]`."""
    font_id = load_font(18)
    font_meta = load_font(13)
    header_h = 44
    top_badge_h = 38
    pad_x = 14
    pad_y = 16

    scaled_cols: List[Tuple[str, Dict, Image.Image, int]] = []
    max_h = 260
    total_w = pad_x

    for slot_idx, item in enumerate(items, start=1):
        slot_tag = f"[{slot_idx:02d}]"
        crop_path = output_root / item["display_crop"]
        with Image.open(crop_path) as im:
            im_rgb = im.convert("RGB")
            cw, ch = im_rgb.size
            scale = target_col_width / max(1.0, float(cw))
            nw = target_col_width
            nh = int(round(ch * scale))
            if nh > max_crop_height:
                shrink = max_crop_height / float(nh)
                nh = max_crop_height
                nw = max(32, int(round(nw * shrink)))
            resized = im_rgb.resize((max(16, nw), max(16, nh)), Image.Resampling.BICUBIC)
        col_w = max(resized.size[0], 56)
        scaled_cols.append((slot_tag, item, resized, col_w))
        max_h = max(max_h, resized.size[1])
        total_w += col_w + pad_x

    canvas_w = max(480, total_w)
    canvas_h = header_h + top_badge_h + max_h + 2 * pad_y
    canvas = Image.new("RGB", (canvas_w, canvas_h), (250, 250, 250))
    draw = ImageDraw.Draw(canvas)

    draw.rectangle([0, 0, canvas_w, header_h], fill=(30, 41, 59))
    draw.text(
        (12, 12),
        f"{canvas_path.stem} (Vertical Columns)  |  Read [01]..[{len(items):02d}] top-to-bottom",
        fill=(255, 255, 255),
        font=font_meta,
    )

    x = pad_x // 2
    for slot_tag, item, crop_im, col_w in scaled_cols:
        col_bg = (255, 255, 255) if int(slot_tag[1:-1]) % 2 == 1 else (244, 246, 250)
        draw.rectangle([x, header_h, x + col_w + pad_x - 2, canvas_h], fill=col_bg)
        draw.rectangle([x, header_h, x + col_w + pad_x - 2, header_h + top_badge_h], fill=(238, 242, 255))
        draw.line([(x, header_h + top_badge_h), (x + col_w + pad_x - 2, header_h + top_badge_h)], fill=(79, 70, 229), width=2)
        draw.text((x + 6, header_h + 9), slot_tag, fill=(185, 28, 28), font=font_id)

        paste_x = x + (col_w + pad_x - 2 - crop_im.size[0]) // 2
        paste_y = header_h + top_badge_h + pad_y
        canvas.paste(crop_im, (paste_x, paste_y))
        draw.rectangle(
            [paste_x - 1, paste_y - 1, paste_x + crop_im.size[0], paste_y + crop_im.size[1]],
            outline=(203, 213, 225),
            width=1,
        )
        draw.line([(x + col_w + pad_x - 2, header_h), (x + col_w + pad_x - 2, canvas_h)], fill=(203, 213, 225), width=1)
        x += col_w + pad_x

    canvas_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(canvas_path, compress_level=3)
    return canvas.size


def build_vlm_prompt(canvas_name: str, items: Sequence[Dict], include_hints: bool = True) -> str:
    n = len(items)
    hint_lines: List[str] = []
    if include_hints:
        seen_sources = []
        for it in items:
            src = it.get("source_image", "")
            hints = it.get("source_hints") or []
            if hints and src not in seen_sources:
                seen_sources.append(src)
                hint_lines.append(f"- Candidate strings from {src}: " + " / ".join(hints))

    prompt = [
        f"Inspect every numbered proposed text region [01] through [{n:02d}] in `{canvas_name}` and transcribe only text actually visible inside it.",
        "",
        "Rules:",
        f"1. Output exactly {n} lines, one for each ID from [01] to [{n:02d}] in numerical order.",
        "2. Use this exact pipe-delimited format per line:",
        "   [ID] | <exact Japanese transcription> | <OK | TRUNCATED | NOISE | UNCERTAIN | MULTILINE>",
        "3. Preserve exact orthographic surface forms (kanji vs. kana, full/half-width numerals, ¥ vs. 円). Do not translate or explain.",
        "4. If a crop has a cut-off character at the edge, transcribe the visible characters and mark status `TRUNCATED`.",
        "5. A detected box is NOT guaranteed to contain text. Background, wood grain, shadows, tableware, bottles, decorations and other objects may be false positives. If no text is visible, write `[ID] | | NOISE`; never invent a label to fill a slot.",
        "6. Read only image pixels inside each numbered crop, not the ID/header. Never complete cut-off words from menu knowledge or reference hints.",
        "7. Vertical-column crops read top-to-bottom. Report the ID printed beside the crop, not its spatial position on the sheet.",
        "8. If text is visibly present but unreadable/ambiguous, or overlapping lines cannot be separated confidently, use status `UNCERTAIN`; transcribe only confidently readable characters or leave text empty. Do not guess, and do not call unreadable text a blank background.",
        "9. Mark `OK` only when the full visible line is confidently readable without cut-off glyphs. Class labels and detection confidence are not evidence that text exists; never transcribe contact-sheet badges or headers.",
        "10. Source-page quality/context eligibility is tracked separately in stable-ID sidecars (`non_menu_content`, `severe_distortion`, `excessive_roll`, `source_quality_review`). Keep the five transcription statuses strictly as `OK`, `TRUNCATED`, `NOISE`, `UNCERTAIN`, or `MULTILINE`: do NOT label readable non-menu or banner text as `NOISE` (`NOISE` means no visible text). Do not infer original page tilt from a rectified crop, and do not reject genuine vertical writing.",
        "11. Orientation mismatch safeguard: if text inside a crop is visibly sideways, upside-down, or runs in an unexpected reading direction relative to its slot (horizontal row vs upright top-to-bottom vertical column), mark status `UNCERTAIN` within the five-status schema (`OK`, `TRUNCATED`, `NOISE`, `UNCERTAIN`, `MULTILINE`) and record a separate sidecar orientation review (`crop_quality.jsonl` / `orientation_review`). Do NOT invent an orientation status and do NOT treat the three-column pipe transcript as correcting page/crop orientation.",
        "12. Multi-line & mixed-orientation quarantine rule (`MULTILINE`): mark `MULTILINE` ONLY when (a) a crop contains 2 or more genuinely stacked rows or side-by-side columns of text (e.g. dish name on top + price below, or two adjacent vertical columns), OR (b) a crop mixes or crosses horizontal and vertical text lines (e.g. vertical dish name + horizontal price/digits, or a horizontal line crossing a vertical line). In both cases, you MUST separate the lines/segments with a literal `\\n` escape (two characters `\\` and `n`, keeping output strictly on one line, e.g. `[07] | 豚の角煮\\n800 | MULTILINE`). NEVER output `MULTILINE` without `\\n`, and NEVER join stacked or crossing lines with a space and mark `OK`. Conversely, a single horizontal row or single vertical column that merely changes font size, boldness, or spacing along the SAME reading axis (e.g. `・冷やし 胡麻油 焙煎胡麻油使用` or `コムタンクッパ ¥1000`) is a SINGLE line — mark `OK`, NOT `MULTILINE`.",
        "13. Strict certainty & anti-hallucination rule (prefer UNCERTAIN over guessing): mark `OK` ONLY if the crop is a SINGLE line and you can clearly read EVERY single character stroke-by-stroke with high certainty. If a crop is blurry, heavily stylized/cursive handwritten, or makes you uncertain about even 1-2 characters, you MUST mark status `UNCERTAIN` (dropping uncertain crops is strongly preferred over guessing). NEVER invent or autocomplete plausible Japanese menu boilerplate (e.g. 仕入れ状況により…, 天然素材…, モーニング…, デザインが変更…) from vague or partially legible strokes.",
    ]
    flagged = [f"[{i:02d}]" for i, item in enumerate(items, 1) if item.get('review_required')]
    minor_flagged = [f"[{i:02d}]" for i, item in enumerate(items, 1) if item.get('minor_overlap_allowed')]
    if flagged:
        prompt.append("Detector core-overlap review flags (major/unresolved): " + ", ".join(flagged) + ". Inspect for neighboring text; use UNCERTAIN if the target line is ambiguous.")
    if minor_flagged:
        prompt.append("Detector minor core-overlap allowed (<10% area & perpendicular): " + ", ".join(minor_flagged) + ". Advisory only; transcribe target line normally unless ambiguous.")
    if hint_lines:
        prompt.append("")
        prompt.append("Optional source-sidecar candidates, NOT ground truth: generation hints can differ from the image. Never use them to infer text presence, replace unreadable glyphs, or complete a cut-off word. Pixels take precedence:")
        prompt.extend(hint_lines)
    return "\n".join(prompt) + "\n"


def pack_canvases(
    crops: Sequence[Dict],
    output_root: Path,
    items_per_canvas: int = 25,
    separate_vertical: bool = True,
    include_hints: bool = True,
) -> Dict:
    if items_per_canvas < 1:
        raise ValueError("items_per_canvas must be positive")
    canvases_dir = output_root / "canvases"
    canvases_dir.mkdir(parents=True, exist_ok=True)

    if separate_vertical:
        groups = [
            ("horiz", [c for c in crops if not c["is_vertical"]], False),
            ("vert", [c for c in crops if c["is_vertical"]], True),
        ]
    else:
        groups = [("mixed", list(crops), False)]

    canvas_entries = []
    canvas_counter = 0

    for prefix, group_items, use_vertical_columns in groups:
        for start in range(0, len(group_items), items_per_canvas):
            batch = group_items[start : start + items_per_canvas]
            if not batch:
                continue
            canvas_counter += 1
            canvas_id = f"canvas_{canvas_counter:03d}"
            canvas_rel = f"canvases/{canvas_id}.png"
            prompt_rel = f"canvases/{canvas_id}_prompt.txt"
            canvas_path = output_root / canvas_rel
            prompt_path = output_root / prompt_rel

            if use_vertical_columns:
                size = render_vertical_columns_canvas(batch, output_root, canvas_path)
            else:
                size = render_horizontal_canvas(batch, output_root, canvas_path)

            prompt_text = build_vlm_prompt(f"{canvas_id}.png", batch, include_hints=include_hints)
            prompt_path.write_text(prompt_text, encoding="utf-8")

            slots = []
            for slot_idx, item in enumerate(batch, start=1):
                slot_tag = f"[{slot_idx:02d}]"
                slots.append(
                    {
                        "slot": slot_tag,
                        "slot_index": slot_idx,
                        "crop_id": item["crop_id"],
                        "source_menu": item["source_menu"],
                        "source_image": item["source_image"],
                        "detector_class": item["detector_class"],
                        "confidence": item["confidence"],
                        "is_vertical": item["is_vertical"],
                        "orientation_flag": item["orientation_flag"],
                        "display_crop": item["display_crop"],
                        "ctc_crop": item["ctc_crop"],
                        "image": item["ctc_crop"],
                        "obb_polygon": item["obb_polygon"],
                        "padded_polygon": item.get("padded_polygon", item["obb_polygon"]),
                        **{k:item[k] for k in ('valid_width','canvas','input_length','scaled_height','ctc_sha256','source_ids','padding_scale','review_required','legacy_review_required','overlap_severity','minor_overlap_allowed','minor_overlap_policy_version','overlap_source_ids','source_id','source_sha256','photo_sha256','oriented_image_rel','oriented_sha256','rotation_correction_cw_degrees','source_frame_core_polygon','source_frame_crop_polygon','cache_key','provider','collection_name','batch_id','restaurant_id','photo_id','namespaced_id','split','source_repo_rel','group_id','domain_type','detector_profile','raw_polygon','display_sha256') if k in item},
                    }
                )
            canvas_entries.append(
                {
                    "canvas_id": canvas_id,
                    "layout": "vertical_columns" if use_vertical_columns else "horizontal_rows",
                    "image": canvas_rel,
                    "prompt_file": prompt_rel,
                    "size": list(size),
                    "sha256": sha256_file(canvas_path),
                    "num_items": len(batch),
                    "slots": slots,
                }
            )

    manifest = {
        "total_crops": len(crops),
        "total_canvases": len(canvas_entries),
        "items_per_canvas": items_per_canvas,
        "separate_vertical": separate_vertical,
        "canvases": canvas_entries,
    }
    write_json_atomic(output_root / "canvas_manifest.json", manifest)
    return manifest


def parse_vlm_transcriptions(
    output_dir: Path,
    responses_path: Path,
    keep_statuses: Sequence[str] = ("OK",),
) -> Dict:
    """Parse VLM responses and join with `canvas_manifest.json` to emit `labeled_crops.jsonl` and `ctc_labels.txt`."""
    output_dir = output_dir.resolve()
    manifest_path = output_dir / "canvas_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"canvas_manifest.json not found in {output_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    current_canvas_id = manifest["canvases"][0]["canvas_id"] if len(manifest["canvases"]) == 1 else None
    parsed_by_canvas_slot: Dict[Tuple[str, int], Tuple[str, str]] = {}
    raw_text = responses_path.read_text(encoding="utf-8")

    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_canvas = re.search(r"(canvas_\d{3})", line, re.IGNORECASE)
        if m_canvas and "|" not in line and not line.startswith("{"):
            current_canvas_id = m_canvas.group(1).lower()
            continue

        if line.startswith("{") and line.endswith("}"):
            obj = json.loads(line)
            cid = str(obj.get("canvas_id") or current_canvas_id or "").lower()
            slot_str = str(obj.get("slot") or obj.get("id") or "")
            m_slot = re.search(r"(\d+)", slot_str)
            if cid and m_slot:
                parsed_by_canvas_slot[(cid, int(m_slot.group(1)))] = (
                    str(obj.get("text", "")).strip(),
                    str(obj.get("status", "OK")).strip().upper(),
                )
            continue

        m_pipe = re.match(
            r"^(?:(canvas_\d{3})\s*)?\[?0*(\d+)\]?\s*\|\s*(.*?)(?:\s*\|\s*(OK|TRUNCATED|NOISE|UNCERTAIN|MULTILINE))?\s*$",
            line,
            re.IGNORECASE,
        )
        if m_pipe:
            cid = (m_pipe.group(1) or current_canvas_id or "").lower()
            if not cid:
                raise ValueError(
                    f"Line '{line}' does not specify a canvas_id (`canvas_001`) and multiple canvases exist. "
                    "Add a `# canvas_001` header before each canvas block."
                )
            slot_idx = int(m_pipe.group(2))
            text_val = m_pipe.group(3).strip()
            status_val = (m_pipe.group(4) or ("NOISE" if not text_val else "OK")).upper()
            if status_val == "OK" and ("\\n" in text_val or "\n" in text_val):
                status_val = "MULTILINE"
            parsed_by_canvas_slot[(cid, slot_idx)] = (text_val, status_val)

    keep_set = {s.upper() for s in keep_statuses}
    labeled_records = []
    ctc_lines = []
    status_counts: Counter = Counter()

    for canvas in manifest["canvases"]:
        cid = canvas["canvas_id"]
        for slot in canvas["slots"]:
            s_idx = int(slot["slot_index"])
            text_val, status_val = parsed_by_canvas_slot.get((cid, s_idx), ("", "UNLABELED"))
            status_counts[status_val] += 1
            rec = {
                **slot,
                "canvas_id": cid,
                "text": text_val,
                "status": status_val,
            }
            labeled_records.append(rec)
            if status_val in keep_set and text_val:
                ctc_lines.append(f"{slot['ctc_crop']}\t{text_val}")

    (output_dir / "labeled_crops.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in labeled_records) + ("\n" if labeled_records else ""),
        encoding="utf-8",
    )
    (output_dir / "ctc_labels.txt").write_text(
        "\n".join(ctc_lines) + ("\n" if ctc_lines else ""),
        encoding="utf-8",
    )
    summary = {
        "total_slots": len(labeled_records),
        "exported_ctc_lines": len(ctc_lines),
        "status_counts": dict(status_counts),
        "labeled_crops_jsonl": str(output_dir / "labeled_crops.jsonl"),
        "ctc_labels_txt": str(output_dir / "ctc_labels.txt"),
    }
    write_json_atomic(output_dir / "parse_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary
