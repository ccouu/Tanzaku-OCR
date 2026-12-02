# Stage 3 — recognition implementation, status and experiment records

**Active promoted model (2026-11-28): `L2_v08` (`epoch_02.pt`, `ema`)** — `h4_k41`, `2,250` characters + blank `0`, `per_crop_std` (`std_floor=0.05`, `valid_only=True`), width buckets `[64, 128, 256, 384, 512]`, `147/147` frozen BN buffers, at [`checkpoints/l2_v08/epoch_02.pt`](../../checkpoints/l2_v08/epoch_02.pt) and resolved by [`src/recognition/current_model.json`](../../src/recognition/current_model.json). Rollback backup: `checkpoints/l2_v08/previous_registry_l2_v06.json`.

**Latest evaluated candidate (not yet promoted): `L2_v09` (`l2_retty_batch5_200x7_20261128`, `epoch_04.pt`, `ema`)** — trained on `35,312` unique real menu crops (incl. `200` new Retty Batch 5 restaurants), achieving `HFR 2.783%` (`len_1 4.83%`, `len_2 3.12%`), `GenAI 101–130 1.330%`, `Batch5_TEST 26.39%`, `Phase1_TEST 27.88%`, `Phase2_TEST 27.27%`, and `Retty300_TEST 26.68%`.

---

## Core Guides & Lineage Records (`7` files)

| Document | Scope |
|---|---|
| **[L2_v01–L2_v09: datasets, purpose and weight setup](l2_v01_v09_dataset_training_summary.md)** | **Primary L2 lineage record** — exact datasets, crop counts, vocabulary evolution (`1,779 → 2,250`), LRs, BN policies, and comparable cohort metrics from `L2_v01` through promoted `L2_v08` and `L2_v09` candidate. |
| **[Unified training pipeline](unified_training_pipeline.md)** | Shared `src.recognition.pipeline`, `trainer_v2.run_training()`, `colab_runner`, and standing `5–10%` verified blank-negative policy. |
| **[Evaluation default cohorts](evaluation_default_cohorts.md)** | Standing evaluation suites (`HFR`, `GenAI 101–130`, `Blk25`, `BdrBlk200`, Retty/Magazine splits). |
| **[Current status snapshot](current_status.md)** | Architecture, vertical geometry, and historical adaptation reference. |
| **[V60–V75 dataset & training summary](v60_v75_dataset_training_summary.md)** | Historical H2 Conv2d height-collapse lineage (`V60–V75`). |
| **[Char-LM validation](char_lm_validation.md)** | Historical Char-LM R1 validation & unapplied decoder candidate review. |

## Related Data & Pipeline Guides

- [Automated menu collection & training pipeline](../data/automated_menu_collection_training_pipeline.md)
- [PP-OCRv6 crop & canvas pipeline](../data/ppocrv6_crop_canvas_pipeline.md)
