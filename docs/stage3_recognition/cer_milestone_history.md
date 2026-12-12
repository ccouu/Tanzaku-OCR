# Recognition CER Milestone History (`V43 → L5_v09`)

> Concise record of **major recognition milestones** — architectural changes, new human-gold / real datasets, detector crop rebases, and Character-LM decoding upgrades (minor polishing runs omitted).
>
> *Note:* Real-menu evaluation benchmarks evolved alongside our text detector (`YOLO` → `PP-OCRv6 Clean Held-Out v2/v3` → `MNv4-Med DBNet Held-Out`).

---

## 1. Major-Milestone CER Progression (`V43 → L5_v09`)

| Milestone | What Changed (Architecture / Gold Data / Rebase / Decoding) | Synthetic / GenAI CER | Real Menu Crop CER |
| :--- | :--- | :--- | :--- |
| **`V43 → V60`** *(L1 early)* | **Arch:** Replaced `mean(dim=2)` height pooling (`V43/V53`) with learned `Conv2d(960, 256, k=(2,1))` height projection (`V60`); horizontal-only (`1,779` chars) | Textured synth: `34.48% → 29.15%` (`-5.33 pp`); Remote synth: `6.79%` | Real YOLO holdout: `57.14% → 55.16%` (`-1.98 pp`); Vertical menus: `89.24%` *(no V data)* |
| **`V68`** *(L1 H/V)* | **Data / Arch:** Native 50/50 H+V random-start (`196K` H/V synth) | Fixed H/V synth: **`6.79%`** (`H 6.12%` / `V 7.46%`) | Real YOLO menus 101–130: **`28.08%`** |
| **`V75`** *(L1 real adapt)* | **Data:** First real YOLO menu adaptation (`2,053` real crops) | Fixed H/V synth: **`7.12%`** | YOLO Old / New test: **`34.43%` / `34.82%`** |
| **`L2_v06`** *(H4 + First CharLM)* | **Arch + Decoding:** Upgraded height projection `H2 → H4` (`Conv2d(4,1)` + BiLSTM); **first 4-gram `CharLM` (`HP1010`) + R1 short-greedy routing** | — | `val10` (`129` crops): `5.71%` greedy → **`3.62%`** CharLM (`-2.09 pp`); `test5` (`62`): `7.84%` → **`6.58%`** (`-1.26 pp`) |
| **`L2_v14`** *(PP-OCRv6 Rebase)* | **Rebase + Data:** **PP-OCRv6 `poly960` rebase**; expanded to `2,326` chars + Retty Batches 1–6 (`R3–5`) + `CharLM v3` | HFR: **`2.677%`** · GenAI 101–130: **`0.927%`** (`95.30%` ex) | Combined Real (`13,414` PPv6): **`26.85%`** greedy / **`24.79%`** CharLM (`R5_std`: `15.00%`) |
| **`L4_v05 → L4_v13`** *(Conformer-2)* | **Arch:** Replaced BiLSTM + temporal Conv1d with **2× Compact Conformer** (`l4_h4_conformer2`, pure FP16 Core ML parity) | HFR: **`1.987%`** · GenAI 101–130: **`0.403%`** (`98.51%` ex) | Clean Held-Out v2: **`18.12%`** (`R5_std`: `~9.5%`) |
| **`L4_v15`** *(Batch 7 + CharLM v4)* | **Data + Decoding:** Added **Retty Batch 7** (`+9,335` R4–5 crops) + 5× hard-partial mining + **`CharLM v4`** (exact context-aware `digit_neutral` + Confidence-Gated Adaptive Beam) | HFR: **`1.932%`** · GenAI 101–130: **`0.443%`** (`98.02%` ex) | Clean Held-Out v2: `18.88%` greedy → **`17.09%`** CharLM (`17.02%` adaptive, `3.11×` faster; `R5_std`: **`9.12%`**) |
| **`L4_v17 → L4_v19`** *(Overlap Mask + Batch 8)* | **Data / Rebase:** **Neighbor-polygon overlap masking** + **Batch 8** (`2,330` chars) + multiline-cleaned pool | HFR: **`1.978%`** · GenAI 101–130: **`0.443%`** (`98.27%` ex) | Clean Held-Out v3 (`13,033` → `6,812`): **`15.79%` → `14.62%`** (`R5_std`: **`8.42%`** / `R5_hw`: **`18.90%`**) |
| **`L5_v01 → L5_v05`** *(MNv4-Medium)* | **Arch:** Upgraded encoder **MNv4-Small → MNv4-Medium** (`l5_mnv4m_h4_conformer2`) | Retained `<2%` HFR / `<0.5%` GenAI | Old Golden HW (512-clip): **`20.21%`** |
| **`L5_v08`** *(Aux2D + HW2 Gold 86)* | **Arch + Gold Data:** Crop-level **`AuxSpatialStrokeHead`** (`16.5K` params, `0.0 ms` when dropped) + **HW2 Gold 86** (`3,140` gold crops, `2,362` chars) + `6K` cluttered Aux2D synth | — | Old Golden HW (stitched): **`17.08%`** (`46.69%` ex) · **Held-Out DBNet (`4,025`):** **`11.32%`** (`50.36%` ex) |
| **`L5_v09`** *(100% DBNet Rebase + Rem 83 Gold)* | **Rebase + Gold Data:** **100% DBNet rebase** across all `4,421` real R3–5 menus (`165K` DBNet/Gold crops, zero PP-OCRv6) + **Remaining 83 Gold** (`3,818` gold crops) | — | Old Golden HW (stitched, Aux2D): **`16.52%`** (`47.46%` ex) · **Held-Out DBNet (`4,025`):** **`9.94%`** (`53.34%` ex; `>512px`: **`8.37%`**) |

---

## 2. Controlled Ablation — Mean Height Pooling (`V53`) vs. Learned Height Projection (`V60`)

Exact matched-seed, matched-corpus comparison (`128,000` synthetic records, 10 epochs EMA; source: [v60_v75_dataset_training_summary.md](v60_v75_dataset_training_summary.md#L46)):

| Evaluation Cohort | `V53` (`mean(dim=2)` Pool) | `V60` (`Conv2d(960, 256, k=(2,1))` Projection) | Delta |
| :--- | ---: | ---: | ---: |
| **Textured synthetic application images** | `34.48%` | **`29.15%`** | **`-5.33 pp`** |
| **Real YOLO menu holdout** | `57.14%` | **`55.16%`** | **`-1.98 pp`** |
| **Remote synthetic held-out** | — | **`6.79%`** (EMA) / `6.84%` (RAW) | — |
| **Legacy held-out digits** *(initial trade-off)* | `21.59%` | `36.34%` | `+14.75 pp` *(recovered in `V63`)* |

In **`L2` (`h4_k41`)**, this projection was expanded from `H=2` (`Conv2d(2,1)`) to **`H=4` (`Conv2d(4,1)`)**, preserving 4 vertical feature rows per horizontal frame and becoming the permanent height-collapse design across `L2`, `L4`, and `L5`.

---

## 3. Character-LM Decoding Introduction & Evolution

| Milestone | CharLM Version & Key Change | Greedy CER | CharLM CER | Gain / Speed |
| :--- | :--- | ---: | ---: | :--- |
| **`L2_v06`** *(2026-11-19)* | **Introduced `CharLM` (`HP1010` 4-gram)** + `R1` short-greedy routing (`<=2` chars) ([char_lm_validation.md](char_lm_validation.md)) | `val10`: `5.71%` (`107` ex) · `test5`: `7.84%` (`50` ex) | `val10`: **`3.62%`** (`117` ex) · `test5`: **`6.58%`** (`53` ex) | **`-2.09 pp`** val / **`-1.26 pp`** test |
| **`L2_v14`** *(2026-12-01)* | **`CharLM v3`** (`2,326` vocab) on `13,414` real PP-OCRv6 crops | `26.85%` (`40.55%` ex) | **`24.79%`** (`44.85%` ex) | **`-2.06 pp`** (`+4.30 pp` exact) |
| **`L4_v15`** *(2026-12-03)* | **`CharLM v4`** + exact context-aware `digit_neutral` + **Confidence-Gated Adaptive Beam (`Tier 0/1/2`)** on `Clean Held-Out v2` | `18.88%` | **`17.09%`** fixed / **`17.02%`** adaptive (`R5_std`: **`9.12%`**) | **`-1.86 pp`** CER, **`+4.21 pp`** exact, **`3.11×` faster** (`-84.5%` frames) |
| **`L5_v03–v09`** *(2026-12-09+)* | **`CharLM v6-strict`** (`2,330`/`2,362` vocab, strict culinary corpus) paired with Space-Insensitive 3-Stage Lexicon Cascade | — | Active production iOS / inspector decoder | Eliminates non-culinary hallucinations |

---

## 4. Top 5 CER Drivers Across the Project

1. **Height Projection + Native H/V (`V53 → V60 → V68 → L2`):** Cut textured synth by `-5.33 pp` and vertical real menus from `89% → 28%`.
2. **Conformer-2 Architecture (`L2_v14 → L4_v13`):** Slashed real menu CER from `26.85% → 18.12%` and GenAI to `0.40%` with pure FP16 Core ML parity.
3. **4-Gram `CharLM` + Adaptive Beam (`L2_v06`, `L4_v15`):** Consistently cut real menu CER by `-1.8 to -2.1 pp` (`+4.2 pp` exact) while running `3.11×` faster.
4. **Overlap Masking + Crop-Level `AuxSpatialStrokeHead` + HW2 Gold (`L4_v17 → L5_v08`):** Cut messy handwritten clutter (`Old Golden HW` to `17.08%`, `Held-Out DBNet` to `11.32%`).
5. **100% DBNet Rebase (`4,421` menus) + 83 New Gold Menus (`L5_v08 → L5_v09`):** Broke sub-10% on Held-Out DBNet (**`9.94%`**, `-1.37 pp` / `+2.98 pp` exact; `>512px` **`8.37%`**) and **`16.52%`** on Old Golden HW.

---

## 5. Lineage-to-Lineage Architecture & Earliest-Version CER Comparison (`L1 → L5`)

| Lineage (Earliest Matched) | Major Architectural Change vs. Previous Lineage | Params / BN | Synthetic / GenAI CER | Real Menu Crop CER | Key Takeaway |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **`L1` (`V60` / `V68` / `V75`)** | `MobileNetV4-Conv-Small` + **`H=2` `Conv2d(2,1)`** height projection + 2× temporal `Conv1d` + 1-layer BiLSTM | `~3.4M` / `147` | Fixed H/V synth (`V68`): **`6.79%`** | YOLO 101–130 (`V68`): **`28.08%`** · YOLO test (`V75`): **`34.43%`** | Proved height projection (`-5.33 pp` vs mean-pool) & 50/50 native H/V |
| **`L2` (`L2_v01 → L2_v14`)** | Doubled preserved height **`H=2 → H=4`** (`Conv2d(4,1)`, stride `((2,2),(2,1),(2,1),(2,1),(1,2))`), kept BiLSTM | `3.51M` / `147` | HFR: **`2.677%`** · GenAI: **`0.927%`** (`95.30%` ex) | Combined Real `13,414` (`L2_v14`): **`26.85%`** greedy / **`24.79%`** CharLM (`R5_std`: `16.09%`) | `H=4` preserved vertical kanji strokes; became our first strong real-menu baseline |
| **`L3` (`L3A` / `L3B`, `20 ep`)** | Kept `H=4` + BiLSTM, **deferred early spatial downsampling** (`(1,1)` in stage 1 or stem) for higher early resolution | `3.51M` / `147` | `L3A`: HFR **`3.109%`** · GenAI **`1.128%`** | Combined Real `13,414`: **`30.62%`** (`L3A`) / **`32.87%`** (`L3B`) (`R5_std`: `18.74%`) | **`+3.77 pp` worse** than `L2_v14` & `+38%` slower (smaller receptive field) → **abandoned** |
| **`L4` (`L4_v1` `20 ep` → `L4_v19`)** | Kept `L2`'s `H=4` strides; **replaced 2× temporal `Conv1d` + BiLSTM with `2× Compact Conformer` blocks** | `4.63M` / `135` | `L4` 20ep: HFR **`2.833%`** · GenAI **`0.564%`** (`98.02%` ex) | Combined Real `13,414` (`L4` 20ep): **`26.53%`** greedy (`R5_std`: `15.55%`) · `L4_v19` Clean v3 (`6,812`): **`14.62%`** (`R5_hw`: `18.90%`) | **Crushed `L3A` by `-4.09 pp`** on identical 20ep data, beat `L2_v14` at same speed, unlocked pure **FP16 Core ML** |
| **`L5` (`L5_v01` → `L5_v09`)** | Upgraded backbone **`MNv4-Small → MNv4-Medium`** (+ `AuxSpatialStrokeHead` `16.5K` in `L5_v08`/`v09`) | `10.6M` / `228` | Retained `<2%` HFR / `<0.5%` GenAI | `L5_v01` Clean v3 (`6,812`): **`13.47%`** (`-1.15 pp` vs `L4_v19`; `R5_hw`: **`16.77%`**, `-2.13 pp`) · `L5_v09` Held-Out DBNet: **`9.94%`** | Higher backbone capacity unlocked **`-2.13 pp`** on hard handwritten menus right at `L5_v01`, then **`9.94%`** after DBNet rebase |

