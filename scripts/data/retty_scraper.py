#!/usr/bin/env python3
"""Thin CLI controller for Retty public raw menu-photo collection (multi-photo policy: >=7 photos/restaurant by default).

Uses `src/data/retty_collection.py` and `src/notifications/agy_herdr_notifier.py`
(session-discovered `agent == "agy"`, zero LLM polling).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.retty_collection import (  # noqa: E402
    DEFAULT_AREA_SEEDS,
    DEFAULT_MAX_CANDIDATES_PER_RESTAURANT,
    DEFAULT_MIN_PHOTOS_PER_RESTAURANT,
    DEFAULT_SEED_GALLERY_URL,
    JP_TOP5_AREA_SEEDS,
    run_retty_pilot,
)
from src.notifications.agy_herdr_notifier import AgyHerdrNotifier  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-id", default="retty_pilot_20")
    ap.add_argument("--target", type=int, default=20)
    ap.add_argument("--dataset-root", type=Path, default=ROOT / "data/raw/retty_menu_pilot_20_20261121")
    ap.add_argument("--exp-root", type=Path, default=ROOT / "outputs/recognition/collection/retty_menu_pilot_20")
    ap.add_argument("--seed-url", default=DEFAULT_SEED_GALLERY_URL)
    ap.add_argument("--delay", type=float, default=5.0)
    ap.add_argument("--max-restaurants", type=int, default=100)
    ap.add_argument("--max-discovery-pages", type=int, default=40)
    ap.add_argument("--max-candidates", type=int, default=DEFAULT_MAX_CANDIDATES_PER_RESTAURANT)
    ap.add_argument(
        "--min-photos-per-restaurant",
        type=int,
        default=DEFAULT_MIN_PHOTOS_PER_RESTAURANT,
        help="Minimum qualifying distinct MENU photos required to accept a restaurant (default: 7)",
    )
    ap.add_argument(
        "--max-photos-per-restaurant",
        type=int,
        default=None,
        help="Optional cap on accepted photos per restaurant (defaults to --min-photos-per-restaurant)",
    )
    ap.add_argument("--import-pilot-manifest", type=Path, default=None)
    ap.add_argument("--exclude-manifest", type=Path, action="append", default=[])
    ap.add_argument("--allowed-prefectures", default="", help="Comma-separated Retty prefecture codes (e.g. PRE13,PRE27,PRE26,PRE01,PRE40)")
    ap.add_argument("--use-jp-top5-seeds", action="store_true", help="Use interleaved Tokyo/Osaka/Kyoto/Hokkaido/Fukuoka area seeds")
    ap.add_argument("--exclude-foreign-cuisine", action="store_true", help="Skip Chinese/Indian/Western/foreign restaurants")
    ap.add_argument("--skip-yolo-quality", action="store_true", help="Skip legacy YOLO during scrape (use downstream PP-OCRv6 box filter)")
    ap.add_argument("--notify-agy", action="store_true")
    args = ap.parse_args()

    exp_root = args.exp_root.resolve()
    dataset_root = args.dataset_root.resolve()
    log_path = exp_root / "logs/retty_collector.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    job_id = f"{args.run_id}_{int(time.time())}"
    notifier = AgyHerdrNotifier(workspace_root=ROOT, outbox_path=exp_root / "notifications/outbox.json", log_fn=log) if args.notify_agy else None
    launch_sent = False

    def _on_progress(prog: dict) -> None:
        nonlocal launch_sent
        log(
            f"PROGRESS status={prog['status']} acc_rest={prog['accepted_restaurants']}/{args.target} "
            f"acc_photos={prog.get('accepted_photos', prog['accepted_restaurants'])} "
            f"att={prog['attempted_restaurants']} disc={prog['discovery_pages_fetched']}"
        )
        if notifier and not launch_sent and prog["attempted_restaurants"] >= 1:
            launch_sent = True
            tag_prefix = args.run_id.upper()
            notifier.notify(
                job_id=job_id,
                stage="collection",
                event="launch_verified",
                message=(
                    f"{tag_prefix}_LAUNCH_VERIFIED: job_id={job_id}, pid={os.getpid()}, "
                    f"attempted={prog['attempted_restaurants']}, accepted={prog['accepted_restaurants']}/{args.target}, "
                    f"accepted_photos={prog.get('accepted_photos', prog['accepted_restaurants'])}, "
                    f"dataset={dataset_root}"
                ),
            )

    log(
        f"START job_id={job_id} pid={os.getpid()} target={args.target} "
        f"min_photos={args.min_photos_per_restaurant} max_photos={args.max_photos_per_restaurant} "
        f"max_candidates={args.max_candidates} delay={args.delay}s dataset={dataset_root}"
    )
    allowed_prefs = [p.strip() for p in args.allowed_prefectures.split(",") if p.strip()] or None
    area_seeds = JP_TOP5_AREA_SEEDS if args.use_jp_top5_seeds else DEFAULT_AREA_SEEDS
    mf = run_retty_pilot(
        dataset_root=dataset_root,
        exp_root=exp_root,
        target=args.target,
        seed_gallery_url=args.seed_url,
        area_seeds=area_seeds,
        delay_seconds=args.delay,
        max_restaurants=args.max_restaurants,
        max_discovery_pages=args.max_discovery_pages,
        max_candidates_per_restaurant=args.max_candidates,
        min_photos_per_restaurant=args.min_photos_per_restaurant,
        max_photos_per_restaurant=args.max_photos_per_restaurant,
        prior_raw_root=ROOT / "data/raw",
        import_pilot_manifest=args.import_pilot_manifest,
        exclude_manifests=args.exclude_manifest,
        allowed_prefectures=allowed_prefs,
        exclude_foreign_cuisine=args.exclude_foreign_cuisine,
        skip_yolo_quality=args.skip_yolo_quality,
        on_progress=_on_progress,
    )
    summary = {
        "job_id": job_id,
        "status": mf["status"],
        "accepted_restaurants": mf["accepted_restaurants"],
        "accepted_photos": mf.get("accepted_photos", len(mf.get("accepted_items", []))),
        "min_photos_per_restaurant": mf.get("min_photos_per_restaurant"),
        "non_qualifying_restaurants": mf["non_qualifying_restaurants"],
        "attempted_restaurants": mf["attempted_restaurants"],
        "discovery_pages_fetched": mf["discovery_pages_fetched"],
        "blocked_error": mf["blocked_error"],
        "review_links": mf["review_link_audit"],
        "review_html": str(dataset_root / "review/index.html"),
    }
    log(f"DONE {json.dumps(summary, ensure_ascii=False)}")
    if notifier:
        tag_prefix = args.run_id.upper()
        tag = f"{tag_prefix}_COMPLETED" if mf["status"] == "completed" else f"{tag_prefix}_{mf['status'].upper()}"
        notifier.notify(
            job_id=job_id,
            stage="collection",
            event=tag.lower(),
            message=(
                f"{tag}: job_id={job_id}, status={mf['status']}, accepted={mf['accepted_restaurants']}/{args.target}, "
                f"non_qualifying={mf['non_qualifying_restaurants']}, attempted={mf['attempted_restaurants']}, "
                f"blocked_error={mf['blocked_error']}, links={mf['review_link_audit']}, "
                f"review={dataset_root / 'review/index.html'}"
            ),
        )
    return 0 if mf["status"] in ("completed", "partial") else 1


if __name__ == "__main__":
    raise SystemExit(main())
