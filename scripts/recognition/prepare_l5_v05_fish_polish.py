"""Generate targeted 魚-radical hard-negative synthetic specs + L5_v05 unified pipeline recipe."""
from __future__ import annotations

import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = ROOT / "outputs/recognition/training_runs/l5_v05_fish_radical_polish_2ep_20261209"
L5_V04_DIR = ROOT / "outputs/recognition/training_runs/l5_v04_blank_polish_2ep_20261209"

# Empirically measured hard-negative confusion groups from fish_radical_confusion_l5_v04a.json
CONFUSION_GROUPS: list[list[str]] = [
    ["鰯", "鯛", "鍋"],
    ["鱈", "鯖", "鯛", "麺"],
    ["鰈", "鮮", "鮭", "鰻"],
    ["鱒", "鯖", "鮮", "鯵"],
    ["鮫", "飯", "飲"],
    ["鰭", "鯖", "鮨", "鮮"],
    ["鰌", "鮨", "鯖", "鱈"],
    ["鱶", "鰻", "鯵", "鮮", "鮭"],
    ["鱸", "鱧", "鮭"],
    ["鱧", "鮭", "鯵", "鮨"],
    ["鮎", "鮨", "鮑"],
    ["鰹", "翠", "鮭", "鮪"],
    ["鰆", "鯖", "鮨", "鯛"],
    ["鯵", "鯛", "豚", "鯖"],
    ["鯉", "鯛", "鱧"],
    ["鮪", "鯖", "鮭", "鯛"],
    ["鰻", "炙", "鱶", "鱧"],
    ["鯨", "鮭", "飯"],
    ["鮟", "鱇", "鯛", "鮮"],
    ["鰊", "鯡", "鯖", "鰯"],
    ["鮓", "鮨", "鯛", "鯖"],
]

WEAK_FISH: list[str] = [
    "鰈", "鱒", "鰭", "鰌", "鱶", "鱸", "鮫", "鰯", "鱈",
    "鮎", "鰹", "鱧", "鯵", "鰆", "鮟", "鱇", "鰊", "鯡",
]
STRONG_FISH: list[str] = ["鯛", "鯖", "鮭", "鮪", "鰤", "鰻", "鮑", "鯨", "鯉", "鮮", "鮨", "鮓"]

FISH_DISH_TEMPLATES: list[str] = [
    "{f}の刺身", "{f}の塩焼き", "{f}の煮付け", "{f}のたたき", "{f}の天ぷら",
    "{f}の唐揚げ", "{f}の西京焼き", "{f}の幽庵焼き", "{f}のカルパッチョ",
    "{f}の南蛮漬け", "{f}の湯引き", "{f}の洗い", "{f}のちり鍋", "{f}の握り",
    "焼{f}", "煮{f}", "〆{f}", "生{f}", "活{f}", "鮮{f}", "{f}刺", "{f}焼",
    "{f}酒", "{f}鍋", "{f}飯", "姿煮", "軟骨",
]

SPECIAL_DISHES: list[str] = [
    "鱶鰭姿煮", "鱶鰭スープ", "鰭酒", "鰌鍋", "柳川鰌", "鮫軟骨", "梅水晶鮫",
    "鰈の煮付け", "子持ち鰈", "鱒の塩焼き", "虹鱒塩焼", "鱸の洗い", "鱸のポワレ",
    "鱧の湯引き", "鱧落とし", "鱧天ぷら", "鰯の刺身", "鰯の梅煮", "真鰯塩焼",
    "鱈の白子", "真鱈ちり鍋", "鮎の塩焼き", "若鮎天ぷら", "鰹のたたき", "初鰹刺身",
    "鰆の西京焼き", "鯵のたたき", "真鯵フライ", "鮟鱇鍋", "鮟鱇唐揚げ", "鰊の甘露煮",
    "鯉の洗い", "鯉こく", "鯨のベーコン", "鯨の竜田揚げ", "鮑の踊り焼き", "鯛の兜焼き",
]

STRESSORS: list[list[str]] = [
    [],
    ["mild_blur"],
    ["low_contrast"],
    ["perspective_tilt"],
    ["sensor_noise"],
    ["mild_blur", "low_contrast"],
    ["mild_blur", "perspective_tilt"],
]


def main() -> int:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    (RUN_DIR / "manifests").mkdir(parents=True, exist_ok=True)
    (RUN_DIR / "payload").mkdir(parents=True, exist_ok=True)

    vocab_set = set(json.loads((ROOT / "checkpoints/l5_v03/vocab.json").read_text(encoding="utf-8"))["characters"]) | {" "}
    valid_groups = [[c for c in g if c in vocab_set] for g in CONFUSION_GROUPS]
    valid_groups = [g for g in valid_groups if len(g) >= 2]
    valid_weak = [c for c in WEAK_FISH if c in vocab_set]
    valid_strong = [c for c in STRONG_FISH if c in vocab_set]
    valid_special = [d for d in SPECIAL_DISHES if all(ch in vocab_set for ch in d)]
    valid_tmpls = [t for t in FISH_DISH_TEMPLATES if all(ch in vocab_set for ch in t.replace("{f}", ""))]

    rng = random.Random(202612091)
    specs: list[dict] = []
    idx = 0

    # 1. 4,800 same-line confusing-pair / triple hard-negative lines
    for _ in range(4800):
        grp = list(rng.choice(valid_groups))
        rng.shuffle(grp)
        k = rng.choice([2, 3, min(4, len(grp))])
        sub = grp[:k]
        sep = rng.choice(["", "", "", " ", "・", "、"])
        text = sep.join(sub)
        ori = 1 if rng.random() < 0.35 else 0
        specs.append({
            "record_id": f"fish_hn_pair_{idx:05d}",
            "text": text,
            "original_text": text,
            "orientation_flag": ori,
            "stream": "fish_hardneg_pairs",
            "stressor_list": rng.choice(STRESSORS),
            "render_seed": 7000000 + idx,
        })
        idx += 1

    # 2. 3,600 single-character fish kanji (78% weak fish, 22% strong fish)
    for _ in range(3600):
        ch = rng.choice(valid_weak) if rng.random() < 0.78 else rng.choice(valid_strong)
        ori = 1 if rng.random() < 0.40 else 0
        specs.append({
            "record_id": f"fish_hn_1ch_{idx:05d}",
            "text": ch,
            "original_text": ch,
            "orientation_flag": ori,
            "stream": "fish_hardneg_single",
            "stressor_list": rng.choice(STRESSORS),
            "render_seed": 7000000 + idx,
        })
        idx += 1

    # 3. 3,600 realistic fish dish lines
    for _ in range(3600):
        if rng.random() < 0.35 and valid_special:
            text = rng.choice(valid_special)
        else:
            f = rng.choice(valid_weak) if rng.random() < 0.75 else rng.choice(valid_strong)
            tmpl = rng.choice(valid_tmpls)
            text = tmpl.format(f=f) if "{f}" in tmpl else f"{f}{tmpl}"
        ori = 1 if rng.random() < 0.40 else 0
        specs.append({
            "record_id": f"fish_hn_dish_{idx:05d}",
            "text": text,
            "original_text": text,
            "orientation_flag": ori,
            "stream": "fish_hardneg_dish",
            "stressor_list": rng.choice(STRESSORS),
            "render_seed": 7000000 + idx,
        })
        idx += 1

    specs_path = RUN_DIR / "manifests/fish_hardneg_specs.jsonl"
    specs_path.write_text("\n".join(json.dumps(s, ensure_ascii=False) for s in specs) + "\n", encoding="utf-8")

    # Write unified pipeline recipe matching l5_v04a schema verbatim
    recipe = {
        "name": "l5_v05_fish_radical_polish_2ep",
        "schema_version": "recognition_manifest_v1",
        "render_jobs": [
            {
                "name": "fish_hardneg_synth",
                "specs_manifest": "manifests/fish_hardneg_specs.jsonl",
                "vocab_path": str(ROOT / "checkpoints/l5_v03/vocab.json"),
                "fonts_dir": str(ROOT / "data/resources/fonts"),
                "out_images_dir": "images/fish_hardneg",
                "rel_prefix": "images/fish_hardneg",
                "workers": 6,
                "out_manifest": "manifests/fish_hardneg_rendered.jsonl",
                "out_audit": "manifests/fish_hardneg_render_audit.json",
                "renderer_config": {"base_seed": 202612091},
            }
        ],
        "assemble_jobs": [
            {
                "name": "fish_polish_mix",
                "seed": 202612092,
                "out_manifest": "manifests/fish_polish_combined.jsonl",
                "out_audit": "manifests/fish_polish_assemble_audit.json",
                "inputs": [
                    {
                        "manifest": "manifests/fish_hardneg_rendered.jsonl",
                        "target_count": 12000,
                    },
                    {
                        "manifest": str(L5_V04_DIR / "manifests/real_r45_only.jsonl"),
                        "target_count": 36000,
                    },
                    {
                        "manifest": str(L5_V04_DIR / "manifests/synth_pos_reuse.jsonl"),
                        "target_count": 24000,
                    },
                    {
                        "manifest": str(L5_V04_DIR / "manifests/proc_blanks_reuse.jsonl"),
                        "target_count": 4000,
                        "stream": "proc_blank_negative",
                        "kl_mask": False,
                    },
                    {
                        "manifest": str(L5_V04_DIR / "manifests/real_blanks_enriched.jsonl"),
                        "target_count": 4000,
                        "stream": "real_blank_negative",
                        "kl_mask": False,
                    },
                ],
            }
        ],
        "stages": [
            {
                "stage_name": "l5_v05_fish_polish_2ep",
                "arch_name": "l5_mnv4m_h4_conformer2",
                "source_ckpt": str(L5_V04_DIR / "checkpoints/round1_w10/epoch_02.pt"),
                "source_key": "ema",
                "expected_source_sha": "25755c62974ddefc8eb8b22b4a8f0169729878bad5c8d4a036783defce803aa5",
                "vocab_path": str(ROOT / "checkpoints/l5_v03/vocab.json"),
                "rendered_manifest": "manifests/fish_polish_combined.jsonl",
                "val_manifest": str(L5_V04_DIR / "manifests/val_eval.jsonl"),
                "early_stop_patience": 3,
                "out_dir": "checkpoints/fish_polish_2ep",
                "row_policy": "all",
                "frozen_modules": [],
                "freeze_bn_buffers": True,
                "freeze_bn_affine": False,
                "epochs": 2,
                "batch_size": 32,
                "warmup_steps": 100,
                "module_lrs": {
                    "encoder": 1e-5,
                    "projection": 3e-5,
                    "condition": 3e-5,
                    "temporal": 3e-5,
                    "recurrent": 3e-5,
                    "classifier": 3e-5,
                },
                "default_lr": 3e-5,
                "min_lr_ratio": 0.1,
                "weight_decay": 1e-4,
                "ema_decay": 0.999,
                "blank_nll_weight": 1.0,
                "teacher_kl_weight": 0.0,
                "expected_negative_fraction": 0.10,
                "negative_fraction_tolerance": 0.005,
                "input_norm_mode": "per_crop_std",
                "input_norm_std_floor": 0.05,
                "input_norm_valid_only": True,
                "num_workers": 4,
                "seed": 202612093,
                "preflight_strict": True,
                "audit_scope": "full",
            }
        ],
    }
    recipe_path = RUN_DIR / "payload/l5_v05_recipe.json"
    recipe_path.write_text(json.dumps(recipe, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(specs)} fish hard-negative specs -> {specs_path}")
    print(f"Wrote unified pipeline recipe -> {recipe_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
