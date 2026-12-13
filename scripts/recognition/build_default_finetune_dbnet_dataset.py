#!/usr/bin/env python3
"""Build the Default Finetuning Dataset (L5_v10+) over all available DBNet crops:
  - Gold HW x5
  - Rank 5 Standard x4
  - Rank 5 Handwritten x3 (including r5_diagsplit_20261212)
  - Rank 4 Standard x3
  - Other Rank 3-4 (Rank 4 HW + Rank 3 Std/HW) x1
  - Unranked / Rank < 3: EXCLUDED (x0)
  - Positive split: 50% Real / 50% Synthetic
  - Standing 5% Verified Blank Negatives (proc + real + dbnet noise blanks)
  - Checks new CTC characters vs source checkpoint vocab.json (new_char_gate).
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.ppocrv6_vlm_labeler import crop_contract
from src.data.vlm_efficiency import ResultCache
from src.recognition.manifest_schema import SCHEMA_VERSION, canonicalize_text, validate_manifest_preflight

RUN_DIR = ROOT / "outputs/recognition/training_runs/l5_v10_default_ft_5ep_20261213"
MANIFESTS_DIR = RUN_DIR / "manifests"
V09_MANIFESTS = ROOT / "outputs/recognition/training_runs/l5_v09_dbnet_all165k_20261212/manifests"
V04_MANIFESTS = ROOT / "outputs/recognition/training_runs/l5_v04_blank_polish_2ep_20261209/manifests"
V03_SYNTH = ROOT / "outputs/recognition/training_runs/l5_v03_mnv4_r5new_5ep_20261209/manifests/synth_pos_reuse.jsonl"
SOURCE_VOCAB = ROOT / "checkpoints/l5_v09/vocab.json"
SHARED_CACHE = ROOT / "data/processed/recognition/vlm_shared_cache_20261211"

# Default finetuning weights & quotas
BUCKET_WEIGHTS = {
    "gold_hw": 5,
    "r5_std": 4,
    "r5_hw": 3,
    "r4_std": 3,
    "other_r34": 1,
}
REAL_POS_TARGET = 95000
SYNTH_POS_TARGET = 95000
BLANK_NEG_TARGET = 10000  # 10,000 / 200,000 = exact 5.0% verified blank negatives
SEED = 20261213


def _load_manual_labels() -> dict[str, tuple[int | None, bool]]:
    label_map: dict[str, tuple[int | None, bool]] = {}
    for fn in [
        "reviews/menu_2259_manual_labels.json",
        "reviews/menu_batch6_manual_labels.json",
        "reviews/menu_batch7_manual_labels.json",
        "reviews/menu_batch8_hi10_manual_labels.json",
        "reviews/menu_remaining_unranked_manual_labels.json",
    ]:
        p = ROOT / fn
        if not p.is_file():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        for v in (d.get("labels") or {}).values():
            if not isinstance(v, dict):
                continue
            pid = str(v.get("page_id") or "").strip()
            lbl = str(v.get("label") or "").strip()
            try:
                rank = int(lbl)
            except Exception:
                rank = None
            hw = bool(v.get("heavily_handwritten", False))
            if pid:
                label_map[pid] = (rank, hw)
    return label_map


def _classify_rank(pid: str, label_map: dict[str, tuple[int | None, bool]]) -> str:
    info = label_map.get(pid)
    if info is None:
        return "unranked"
    rank, hw = info
    if rank == 5 and not hw:
        return "r5_std"
    if rank == 5 and hw:
        return "r5_hw"
    if rank == 4 and not hw:
        return "r4_std"
    if rank in (3, 4):
        return "other_r34"
    return "unranked"


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _bucket_for_width(w: int) -> int:
    for b in (128, 256, 384, 512):
        if w <= b:
            return b
    return 512


def _make_schema_v1_from_crop(
    *,
    record_id: str,
    text: str,
    img_path: Path,
    orientation_flag: int,
    parent_id: str,
    source: str,
    stream: str,
    is_negative: bool = False,
    neg_source: str = "",
) -> dict[str, Any] | None:
    if not img_path.is_file():
        return None
    with Image.open(img_path) as im:
        im_rgb = im.convert("RGB")
        w, h = im_rgb.size
        if h != 64 or w <= 0 or w > 512:
            return None
        valid_w = w
        if not is_negative:
            text_canon = canonicalize_text(text)
            # CTC capacity check (width_stride=4)
            min_frames = len(text_canon) + sum(1 for i in range(1, len(text_canon)) if text_canon[i] == text_canon[i - 1])
            if min_frames > (valid_w // 4):
                return None
        else:
            text_canon = ""
        bkt = _bucket_for_width(w)
        out_img = img_path.resolve()
        if w != bkt:
            pad_dir = RUN_DIR / "images/padded_new"
            pad_dir.mkdir(parents=True, exist_ok=True)
            out_img = (pad_dir / f"{record_id}.png").resolve()
            if not out_img.is_file():
                canvas = Image.new("RGB", (bkt, 64), (0, 0, 0))
                canvas.paste(im_rgb, (0, 0))
                canvas.save(out_img, format="PNG")
    return {
        "schema_version": SCHEMA_VERSION,
        "record_id": record_id,
        "original_text": "" if is_negative else text,
        "canonical_text": text_canon,
        "image_rel": str(out_img),
        "image_sha256": _sha256_file(out_img),
        "native_width": w,
        "native_height": h,
        "physical_width": bkt,
        "physical_height": h,
        "valid_width": valid_w,
        "bucket": bkt,
        "orientation_flag": int(orientation_flag),
        "split": "train",
        "source": source,
        "parent_id": parent_id,
        "provider": "dbnet",
        "stream": stream,
        "kl_mask": False,
        "is_negative": is_negative,
        "negative_verified": is_negative,
        "negative_verification_source": neg_source if is_negative else "",
        "render_seed": 0,
        "font_name": "",
        "recipe_version": "default_ft_v1",
        "width_adjustment": None,
    }


def _load_vocab_chars(vocab_path: Path) -> set[str]:
    v = json.loads(vocab_path.read_text(encoding="utf-8"))
    if isinstance(v, dict) and "chars" in v:
        return set(v["chars"])
    if isinstance(v, dict) and "char_to_id" in v:
        return set(v["char_to_id"].keys())
    if isinstance(v, list):
        return set(v)
    return set(v.keys())


def _sample_weighted_exact(
    rng: random.Random,
    pools: dict[str, list[dict[str, Any]]],
    weights: dict[str, int],
    target_total: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    # Compute target presentations per bucket strictly proportional to (len(pool) * weight)
    weighted_sizes = {k: len(pools[k]) * weights[k] for k in weights if pools.get(k)}
    total_w = sum(weighted_sizes.values())
    if total_w <= 0:
        raise RuntimeError("No eligible real crops found!")
    quotas: dict[str, int] = {}
    rem = target_total
    keys = list(weighted_sizes.keys())
    for i, k in enumerate(keys):
        if i == len(keys) - 1:
            quotas[k] = rem
        else:
            q = int(round(target_total * weighted_sizes[k] / total_w))
            quotas[k] = q
            rem -= q

    out: list[dict[str, Any]] = []
    for k, q in quotas.items():
        pool = pools[k]
        if not pool or q <= 0:
            continue
        full_reps, extra = divmod(q, len(pool))
        for _ in range(full_reps):
            out.extend(pool)
        if extra > 0:
            idxs = rng.sample(range(len(pool)), extra)
            out.extend(pool[i] for i in idxs)
    return out, quotas


def main() -> int:
    rng = random.Random(SEED)
    MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)
    vocab_chars = _load_vocab_chars(SOURCE_VOCAB)
    label_map = _load_manual_labels()
    print(f"Loaded {len(vocab_chars)} vocab chars and {len(label_map)} manual menu labels.", flush=True)

    real_pools: dict[str, list[dict[str, Any]]] = {k: [] for k in BUCKET_WEIGHTS}
    seen_img_rel: set[str] = set()
    oov_dropped = 0
    unranked_dropped = 0

    def add_real(rec: dict[str, Any], bucket: str) -> None:
        nonlocal oov_dropped, unranked_dropped
        if bucket not in BUCKET_WEIGHTS:
            unranked_dropped += 1
            return
        img_key = str(rec.get("image_rel") or "")
        if not img_key or img_key in seen_img_rel:
            return
        txt = str(rec.get("canonical_text") or "")
        if not txt or any(ch not in vocab_chars for ch in txt):
            oov_dropped += 1
            return
        r2 = dict(rec)
        r2["stream"] = f"real_{bucket}"
        r2["kl_mask"] = False
        seen_img_rel.add(img_key)
        real_pools[bucket].append(r2)

    # 1. Gold HW (from L5_v09 rebased gold manifests)
    for fn in ["real_pixel_gold_aux2d_rebased.jsonl", "hw2_other_3ch_rebased.jsonl"]:
        for ln in (V09_MANIFESTS / fn).read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            add_real(json.loads(ln), "gold_hw")

    # 2. L5_v09 R3-5 DBNet manifests (prior6 auto + batch8 + rem83_gold)
    for fn in ["prior6_r35_dbnet.jsonl", "batch8_r35_dbnet.jsonl", "rem83_gold_r35.jsonl"]:
        for ln in (V09_MANIFESTS / fn).read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            pid = str(r.get("parent_id") or "").strip()
            add_real(r, _classify_rank(pid, label_map))

    # 3. r5_diagsplit_20261212 (1,696 brand-new Rank-5 HW crops!)
    ds_dir = ROOT / "data/processed/recognition/r5_diagsplit_20261212"
    ds_added = 0
    for ln in (ds_dir / "r5_diagsplit_merged_train.jsonl").read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        txt = str(r.get("text") or r.get("final_text") or "").strip()
        img_p = Path(str(r.get("ctc_abs") or (ds_dir / str(r.get("ctc_crop") or ""))))
        rec = _make_schema_v1_from_crop(
            record_id=f"r5ds_{r.get('crop_id')}",
            text=txt,
            img_path=img_p,
            orientation_flag=1 if r.get("is_vertical") else 0,
            parent_id=str(r.get("page_id") or r.get("source_menu") or ""),
            source="r5_diagsplit_20261212",
            stream="real_r5_hw",
        )
        if rec is not None:
            before = len(real_pools["r5_hw"])
            add_real(rec, "r5_hw")
            if len(real_pools["r5_hw"]) > before:
                ds_added += 1

    # 4. Harvest newly transcribed prior_r35 VLM conflicts from shared SHA-256 cache!
    p35_vlm_root = ROOT / "data/processed/recognition/prior_r35_dbnet_rebased_20261211/vlm_conflicts"
    cache = ResultCache(SHARED_CACHE)
    cm = json.loads((p35_vlm_root / "canvas_manifest.json").read_text(encoding="utf-8"))
    p35_new_ok = 0
    p35_new_noise_recs: list[dict[str, Any]] = []
    for canvas in cm["canvases"]:
        for slot in canvas["slots"]:
            contract = crop_contract(p35_vlm_root, slot, "gemini-3.8-flash", "menu")
            cached = cache.get("crops", contract)
            if not isinstance(cached, dict) or not cached.get("validated"):
                continue
            status = cached.get("status")
            txt = str(cached.get("text") or "").strip()
            img_p = (p35_vlm_root / str(slot["ctc_crop"])).resolve()
            pid = str(slot.get("page_id") or slot.get("source_menu") or slot.get("source_image") or "").strip()
            ori = 1 if slot.get("is_vertical") else 0
            if status == "OK" and txt:
                rec = _make_schema_v1_from_crop(
                    record_id=f"p35vlm_{slot['crop_id']}",
                    text=txt,
                    img_path=img_p,
                    orientation_flag=ori,
                    parent_id=pid,
                    source="prior_r35_vlm_20261213",
                    stream="real_prior35_vlm",
                )
                if rec is not None:
                    bkt = _classify_rank(pid, label_map)
                    before = sum(len(v) for v in real_pools.values())
                    add_real(rec, bkt)
                    if sum(len(v) for v in real_pools.values()) > before:
                        p35_new_ok += 1
            elif status == "NOISE":
                nrec = _make_schema_v1_from_crop(
                    record_id=f"p35noise_{slot['crop_id']}",
                    text="",
                    img_path=img_p,
                    orientation_flag=ori,
                    parent_id=pid,
                    source="prior_r35_vlm_noise_20261213",
                    stream="real_blank_negative",
                    is_negative=True,
                    neg_source="vlm_prior_r35_noise",
                )
                if nrec is not None:
                    p35_new_noise_recs.append(nrec)

    print(f"Added r5_diagsplit={ds_added}, prior_r35_new_vlm_ok={p35_new_ok}, prior_r35_new_noise={len(p35_new_noise_recs)}", flush=True)
    print(f"Dropped unranked/<3={unranked_dropped}, OOV={oov_dropped}", flush=True)
    print("Unique eligible DBNet real pools:", {k: len(v) for k, v in real_pools.items()}, flush=True)

    # Sample exact weighted 95,000 Real positives
    real_sampled, real_quotas = _sample_weighted_exact(rng, real_pools, BUCKET_WEIGHTS, REAL_POS_TARGET)

    # 5. Load Synthetic positives (60,000 synth_pos_reuse + 6,000 aux2d_synth_6k) and sample exact 95,000
    synth_pool: list[dict[str, Any]] = []
    for sp in [V03_SYNTH, V09_MANIFESTS / "aux2d_synth_6k.jsonl"]:
        if not sp.is_file():
            continue
        for ln in sp.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            txt = str(r.get("canonical_text") or "")
            if not txt or any(ch not in vocab_chars for ch in txt):
                continue
            r2 = dict(r)
            r2["stream"] = "synthetic_positive"
            r2["kl_mask"] = False
            synth_pool.append(r2)
    print(f"Loaded {len(synth_pool)} verified synthetic positives.", flush=True)
    full_s, extra_s = divmod(SYNTH_POS_TARGET, len(synth_pool))
    synth_sampled = synth_pool * full_s + [synth_pool[i] for i in rng.sample(range(len(synth_pool)), extra_s)]

    # 6. Load Verified Blank Negatives (exact 10,000 = 5.0% of 200,000)
    neg_pool: list[dict[str, Any]] = []
    for np_path, st_name in [
        (V04_MANIFESTS / "proc_blanks_reuse.jsonl", "proc_blank_negative"),
        (V09_MANIFESTS / "b8_dbnet_noise_blank.jsonl", "b8_dbnet_noise_blank"),
        (V04_MANIFESTS / "real_blanks_enriched.jsonl", "real_blank_negative"),
    ]:
        if not np_path.is_file():
            continue
        for ln in np_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            r2 = dict(r)
            r2["stream"] = st_name
            r2["kl_mask"] = False
            neg_pool.append(r2)
    neg_pool.extend(p35_new_noise_recs)
    print(f"Loaded {len(neg_pool)} verified blank negatives.", flush=True)
    full_n, extra_n = divmod(BLANK_NEG_TARGET, len(neg_pool))
    neg_sampled = neg_pool * full_n + [neg_pool[i] for i in rng.sample(range(len(neg_pool)), extra_n)]

    # Combine, deduplicate record_ids cleanly per presentation, and shuffle
    combined = real_sampled + synth_sampled + neg_sampled
    rng.shuffle(combined)
    for idx, r in enumerate(combined):
        r_copy = dict(r)
        r_copy["record_id"] = f"ep_{idx:06d}_{r.get('record_id', idx)}"
        combined[idx] = r_copy

    out_train = MANIFESTS_DIR / "train_combined.jsonl"
    out_train.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in combined) + "\n", encoding="utf-8")

    # Smoke manifest (256 samples: 120 real + 120 synth + 16 blank negatives, both H and V)
    smoke_recs = real_sampled[:120] + synth_sampled[:120] + neg_sampled[:16]
    rng.shuffle(smoke_recs)
    smoke_fixed = []
    for idx, r in enumerate(smoke_recs):
        rc = dict(r)
        rc["record_id"] = f"smoke_{idx:04d}"
        smoke_fixed.append(rc)
    out_smoke = MANIFESTS_DIR / "smoke_combined.jsonl"
    out_smoke.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in smoke_fixed) + "\n", encoding="utf-8")

    # Copy val_3ch.jsonl from L5_v09
    val_src = V09_MANIFESTS / "val_3ch.jsonl"
    val_dst = MANIFESTS_DIR / "val_3ch.jsonl"
    val_dst.write_bytes(val_src.read_bytes())

    summary = {
        "total_epoch_presentations": len(combined),
        "real_positive_presentations": len(real_sampled),
        "synthetic_positive_presentations": len(synth_sampled),
        "blank_negative_presentations": len(neg_sampled),
        "real_pct_of_positives": round(100.0 * len(real_sampled) / (len(real_sampled) + len(synth_sampled)), 2),
        "blank_pct_of_total": round(100.0 * len(neg_sampled) / len(combined), 2),
        "unique_real_pools": {k: len(v) for k, v in real_pools.items()},
        "bucket_weights": BUCKET_WEIGHTS,
        "real_bucket_quotas_per_epoch": real_quotas,
        "r5_diagsplit_added": ds_added,
        "prior_r35_new_vlm_ok_added": p35_new_ok,
        "prior_r35_new_noise_added": len(p35_new_noise_recs),
        "unranked_dropped": unranked_dropped,
        "oov_dropped": oov_dropped,
        "stream_counts": dict(Counter(r["stream"] for r in combined)),
    }
    (MANIFESTS_DIR / "dataset_build_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[DATASET READY]\n" + json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
