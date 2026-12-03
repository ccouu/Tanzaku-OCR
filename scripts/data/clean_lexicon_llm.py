"""CLI wrapper for conservative LLM cleanup of JMdict food terms and HotPepper menu titles."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.lexicon_cleaner import clean_lexicon_and_hotpepper


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--lexicon",
        type=Path,
        default=ROOT / "outputs" / "recognition" / "training_runs" / "h4_k41_l2_v06_p5pct_pairs_ep04" / "payload" / "menu_lexicon.json",
    )
    p.add_argument("--hotpepper", type=Path, default=ROOT / "data" / "raw" / "hotpepper_menus" / "hotpepper_menus.jsonl")
    p.add_argument("--out-dir", type=Path, default=ROOT / "data" / "processed" / "lexicon_cleaned_argon")
    p.add_argument("--model", default="gemini-4-argon")
    p.add_argument("--workers", type=int, default=10)
    args = p.parse_args()

    res = clean_lexicon_and_hotpepper(args.lexicon, args.hotpepper, args.out_dir, model=args.model, workers=args.workers)
    print("CLEAN_DONE", res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
