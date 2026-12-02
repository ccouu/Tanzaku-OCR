"""CLI wrapper to politely scrape HotPepper Gourmet text menus across diverse genres with persistent ID tracking."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.hotpepper_menu_scraper import scrape_diverse_restaurants


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=300)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--area", default="SA11")
    p.add_argument("--areas", default="", help="Comma-separated area codes (e.g. SA23,SA22,SA91,SA41)")
    p.add_argument("--out-dir", type=Path, default=ROOT / "data" / "raw" / "hotpepper_menus")
    args = p.parse_args()

    area_codes = tuple(a.strip() for a in args.areas.split(",") if a.strip()) or (args.area,)
    summary = scrape_diverse_restaurants(
        n_restaurants=args.count, seed=args.seed, area_codes=area_codes, out_dir=args.out_dir
    )
    print(
        f"SCRAPE_DONE new_restaurants={summary['newly_scraped_restaurants']} "
        f"new_items={summary['new_items']} total_tracked={summary['total_tracked_restaurants']} -> {args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
