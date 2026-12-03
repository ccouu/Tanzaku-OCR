# Stage 1 data preparation

Current recognition datasets are experiment-specific and include two YOLO/VLM crop collections, native vertical rendering and procedural menu backgrounds. The commands below describe the original Stage1 base generator; they are not instructions to overwrite current V75–V77 assets. See [current recognition status](../stage3_recognition/current_status.md).

The synthetic base is `data/processed/synthetic_base_v1/`; shared resources are `data/resources/fonts/`, `data/raw/` and `data/processed/lexicon/`. Explicit custom `--data-root` directories keep the original self-contained layout.

Build commands below change derived data; they are not needed to inspect the existing datasets:

```powershell
python -m scripts.download_fonts --jmdict
python -m src.data.lexicon_builder
python -m src.data.synthetic_renderer --workers 1
```

Offline checks can write fresh reports without replacing the historical evidence:

```powershell
python -m scripts.data.verify_stage1_dataset --report outputs/reorganization/stage1_audit.json
python -m scripts.data.verify_menu_augmentation --data-root data/processed/augmentation/run_500 --report outputs/reorganization/augmentation_500_audit.json
```

The 1,100-pair and 500-pair augmentation runs remain separate. Do not combine correlated crops as independent examples. Retain the existing generation ledger and source licenses.

## Collection & local review contracts (2026-12-03)

- **Shared `src/` implementations:** Both manual photo labellers share [src/data/photo_label_review.py](../../src/data/photo_label_review.py) and [src/data/photo_label_review.html](../../src/data/photo_label_review.html). Together with [src/data/menu_selection_review.py](../../src/data/menu_selection_review.py) ([src/data/menu_selection_review.html](../../src/data/menu_selection_review.html)), they use the shared loopback write capability in [src/common/local_review.py](../../src/common/local_review.py) and [src/common/review_capability.js](../../src/common/review_capability.js). Saved photo identity is resolved strictly from the server inventory.
- **Printed session write URL & packaged UI resources:** Open the launch URL printed by the review server process — its URL fragment authorizes edits for that browser session. Share the plain URL (without fragment) for read-only viewing. Include the `.html` and `.js` resources when packaging these UIs, and restart older running processes to pick up changes.
- **Streaming scrape limits:** [src/data/tabelog_collection.py](../../src/data/tabelog_collection.py) enforces decoded response byte caps during streaming rather than buffering unbounded responses in memory.

[Summary and limitations](stage1_summary.md) · [Augmentation](menu_augmentation.md) · [Photo collection](tabelog_scraper_review.md)
