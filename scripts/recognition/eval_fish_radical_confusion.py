"""Evaluate augmented single-char 魚-radical fish kanji confusion matrix using the shared unified_renderer."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import sys
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.recognition.checkpointing import resolve_checkpoint_state
from src.recognition.model import ARCH_SPECS, MenuRecognizer, load_recognizer_state
from src.recognition.preprocessing import preprocess_crop_per_crop_std
from src.recognition.render.unified_renderer import RendererConfig, render_specs

FISH_KANJI: tuple[str, ...] = (
    "鯛", "鯵", "鯖", "鰯", "鮭", "鮪", "鰹", "鱈",
    "鰤", "鰻", "鱧", "鮎", "鰆", "鰈", "鱒", "鮑",
    "鯨", "鯉", "鮮", "鮫", "鰭", "鰌", "鱶", "鱸",
)

STRESSOR_POOLS: tuple[list[str], ...] = (
    [],
    ["mild_blur"],
    ["low_contrast"],
    ["perspective_tilt"],
    ["sensor_noise"],
    ["mild_blur", "low_contrast"],
)


def build_benchmark_manifest(bench_dir: Path, vocab_path: Path, samples_per_char: int = 20, seed: int = 20261209) -> Path:
    manifest_p = bench_dir / "fish_bench_manifest.jsonl"
    if manifest_p.is_file():
        return manifest_p
    bench_dir.mkdir(parents=True, exist_ok=True)
    vocab_chars = list(json.loads(vocab_path.read_text(encoding="utf-8"))["characters"])
    rng = random.Random(seed)
    specs = []
    for ch in FISH_KANJI:
        for k in range(samples_per_char):
            ori = k % 2
            stressors = rng.choice(STRESSOR_POOLS)
            specs.append({
                "record_id": f"fishbench_{ord(ch):x}_{k:03d}",
                "text": ch,
                "original_text": ch,
                "orientation_flag": ori,
                "stream": "fish_radical_bench",
                "stressor_list": stressors,
                "render_seed": seed + ord(ch) * 1000 + k,
            })
    render_specs(
        specs,
        fonts_dir=ROOT / "data/resources/fonts",
        out_images_dir=bench_dir / "images",
        rel_prefix="images",
        vocab_chars=vocab_chars,
        config=RendererConfig(base_seed=seed),
        workers=4,
        manifest_out_path=manifest_p,
        audit_out_path=bench_dir / "render_audit.json",
    )
    return manifest_p


def ctc_greedy(logits_tbc: torch.Tensor, valid_t: int, i2c: dict[int, str]) -> str:
    ids = logits_tbc[:valid_t, 0].argmax(dim=-1).tolist()
    out = []
    prev = 0
    for tok in ids:
        if tok != 0 and tok != prev:
            ch = i2c.get(tok, "")
            if ch:
                out.append(ch)
        prev = tok
    return "".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--vocab", type=Path, default=ROOT / "checkpoints/l5_v03/vocab.json")
    ap.add_argument("--arch", default="l5_mnv4m_h4_conformer2")
    ap.add_argument("--arm", default="ema")
    ap.add_argument("--bench-dir", type=Path, default=ROOT / "outputs/recognition/evaluation/ad_hoc/fish_radical_bench_v1")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--samples-per-char", type=int, default=20)
    args = ap.parse_args()

    manifest_p = build_benchmark_manifest(args.bench_dir, args.vocab, samples_per_char=args.samples_per_char)

    vocab_obj = json.loads(args.vocab.read_text(encoding="utf-8"))
    chars = vocab_obj["characters"]
    c2i = {c: i + 1 for i, c in enumerate(chars)}
    i2c = {i + 1: c for i, c in enumerate(chars)}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sd, _, _, _ = resolve_checkpoint_state(args.checkpoint, arm_key=args.arm)
    model = MenuRecognizer(len(chars) + 1, use_bilstm=False, **ARCH_SPECS[args.arch])
    load_recognizer_state(model, sd)
    model.to(device).eval()

    rows = [json.loads(l) for l in manifest_p.read_text(encoding="utf-8").splitlines() if l.strip()]

    per_char_tot = Counter()
    per_char_ok = Counter()
    per_char_to_tai = Counter()
    confusions: dict[str, Counter[str]] = defaultdict(Counter)

    with torch.inference_mode():
        for row in rows:
            gt = str(row["canonical_text"])
            ori = int(row.get("orientation_flag", 0))
            valid_w = int(row["valid_width"])
            vt = max(1, (valid_w + 3) // 4)
            img = Image.open(args.bench_dir / row["image_rel"]).convert("RGB")
            x_t, _ = preprocess_crop_per_crop_std(img, bucket_width=int(row["bucket"]), valid_width=valid_w)
            x = x_t.to(device)
            ori_t = torch.tensor([ori], dtype=torch.int64, device=device)
            len_t = torch.tensor([vt], dtype=torch.int64, device=device)
            logits = model(x, ori_t, lengths=len_t)  # [T, 1, C]
            pred = ctc_greedy(logits, vt, i2c)
            per_char_tot[gt] += 1
            if pred == gt:
                per_char_ok[gt] += 1
            else:
                confusions[gt][pred if pred else "<BLANK>"] += 1
                if "鯛" in pred and gt != "鯛":
                    per_char_to_tai[gt] += 1

    total = sum(per_char_tot.values())
    correct = sum(per_char_ok.values())
    non_tai_tot = sum(v for k, v in per_char_tot.items() if k != "鯛")
    non_tai_ok = sum(v for k, v in per_char_ok.items() if k != "鯛")
    to_tai_tot = sum(per_char_to_tai.values())

    summary = {
        "checkpoint": str(args.checkpoint),
        "total_samples": total,
        "overall_exact_pct": round(100.0 * correct / max(1, total), 2),
        "non_tai_exact_pct": round(100.0 * non_tai_ok / max(1, non_tai_tot), 2),
        "tai_exact_pct": round(100.0 * per_char_ok["鯛"] / max(1, per_char_tot["鯛"]), 2),
        "non_tai_mispred_as_tai_count": to_tai_tot,
        "non_tai_mispred_as_tai_pct": round(100.0 * to_tai_tot / max(1, non_tai_tot), 2),
        "per_char": {},
    }
    print(f"\n=== Fish-Radical Augmented Benchmark ({total} samples, {args.checkpoint.name}) ===")
    print(f"Overall Exact: {summary['overall_exact_pct']:.2f}% | Non-鯛 Exact: {summary['non_tai_exact_pct']:.2f}% | 鯛 Exact: {summary['tai_exact_pct']:.2f}% | Non-鯛 -> 鯛: {to_tai_tot}/{non_tai_tot} ({summary['non_tai_mispred_as_tai_pct']:.2f}%)")
    print(f"{'GT':<4} {'Acc%':>6} {'->鯛':>5}  Top Confusions")
    for ch in FISH_KANJI:
        n = per_char_tot[ch]
        acc = 100.0 * per_char_ok[ch] / max(1, n)
        tt = per_char_to_tai[ch]
        top_c = confusions[ch].most_common(4)
        summary["per_char"][ch] = {
            "n": n,
            "exact_pct": round(acc, 2),
            "to_tai": tt,
            "top_confusions": top_c,
        }
        c_str = ", ".join(f"{p}:{c}" for p, c in top_c)
        print(f"{ch:<4} {acc:6.1f}% {tt:5d}  {c_str}")

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
