"""Placeholder batch script to enrich `fish_profiles` in culinary_menu.db using Gemini.

Usage (later, when ready to run Gemini enrichment):
    python scripts/data/enrich_fish_profiles_gemini.py --db data/processed/lexicon/culinary_menu_v6_fish_offal.db --dry-run

Populates `season`, `taste_texture`, `origin_regions`, and `best_served` for every row
where `enrichment_status = 'placeholder'` and marks them `'curated'`.
"""
from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description="Batch-enrich fish_profiles via Gemini (placeholder)")
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=25)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    con = sqlite3.connect(str(args.db))
    pending = con.execute(
        "SELECT fish_id, canonical_jp, name_en FROM fish_profiles WHERE enrichment_status = 'placeholder' ORDER BY fish_id"
    ).fetchall()
    con.close()

    print(f"[fish_profiles] Pending placeholder rows: {len(pending)} (batches of {args.batch_size} = {(len(pending) + args.batch_size - 1) // args.batch_size} calls)")
    if args.dry_run or not pending:
        for row in pending[:10]:
            print("  sample:", row)
        return 0

    raise NotImplementedError(
        "Gemini enrichment is intentionally left as a placeholder per user request. "
        "Wire GEMINI_API_KEY + structured JSON batch call here when ready."
    )


if __name__ == "__main__":
    raise SystemExit(main())
