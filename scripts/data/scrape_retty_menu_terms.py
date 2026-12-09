#!/usr/bin/env python3
"""CLI for polite Retty menu text scraping (Course title, sector title, menu item only; zero images)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.retty_menu_text_scraper import (  # noqa: E402
    DEFAULT_LEXICON_DB,
    DEFAULT_LEXICON_JSON_GZ,
    run_retty_menu_term_scrape,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data/raw/retty_menu_terms_20261203")
    ap.add_argument("--batch-size", type=int, default=20, help="Restaurants with menus per step (default: 20)")
    ap.add_argument("--max-restaurants", type=int, default=1000, help="Stop after this many restaurants with menus")
    ap.add_argument("--min-new-ratio", type=float, default=0.10, help="Stop when batch new-term ratio < this (default: 0.10)")
    ap.add_argument("--delay", type=float, default=5.0, help="Polite HTTP spacing in seconds (>=5.0)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lexicon-json-gz", type=Path, default=ROOT / DEFAULT_LEXICON_JSON_GZ)
    ap.add_argument("--lexicon-db", type=Path, default=ROOT / DEFAULT_LEXICON_DB)
    ap.add_argument("--extra-seed-url", action="append", default=[])
    args = ap.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "scraper.log"

    def log(msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    res = run_retty_menu_term_scrape(
        out_dir=out_dir,
        batch_size=args.batch_size,
        max_restaurants=args.max_restaurants,
        min_new_ratio=args.min_new_ratio,
        delay_seconds=args.delay,
        seed=args.seed,
        lexicon_json_gz=args.lexicon_json_gz,
        lexicon_db=args.lexicon_db,
        raw_root=ROOT / "data/raw",
        extra_seed_paths=args.extra_seed_url,
        log_fn=log,
    )
    log(f"FINAL_SUMMARY {json.dumps({k: v for k, v in res.items() if k not in ('visited_rids', 'visited_areas', 'queue_paths', 'area_queue')}, ensure_ascii=False)}")
    return 0 if res.get("status") == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
