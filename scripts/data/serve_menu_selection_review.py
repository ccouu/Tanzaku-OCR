#!/usr/bin/env python3
"""Thin CLI to build a deduplicated provider all-menus catalog (Retty or Tabelog) and serve
the non-destructive Keep/Exclude review UI on 127.0.0.1 (preferring 8780 for Retty, 8781 for Tabelog).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.menu_selection_review import (  # noqa: E402
    DecisionStore,
    build_retty_all_menus_catalog,
    build_tabelog_all_menus_catalog,
    create_review_server,
    find_free_localhost_port,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--provider",
        choices=("retty", "tabelog"),
        default="retty",
        help="Source provider catalog to build/serve (default: retty)",
    )
    ap.add_argument(
        "--review-root",
        type=Path,
        default=None,
        help="Review output directory (defaults to outputs/recognition/review/<provider>_all_menus_selection)",
    )
    ap.add_argument("--port", type=int, default=None, help="Preferred localhost port (default: 8780 retty, 8781 tabelog)")
    ap.add_argument("--raw-dir", type=Path, default=None, help="Optional single raw collection directory to scope the review catalog to")
    ap.add_argument("--splits-json", type=Path, default=None, help="Optional frozen splits JSON for --raw-dir")
    ap.add_argument("--screening-jsonl", type=Path, default=None, help="Optional VLM screening JSONL for --raw-dir")
    ap.add_argument("--batch-id", type=str, default=None, help="Optional batch_id label when --raw-dir is set")
    ap.add_argument("--scope-name", type=str, default=None, help="Optional scope_name override when --raw-dir is set")
    ap.add_argument("--display-title", type=str, default=None, help="Optional UI title override")
    ap.add_argument("--build-only", action="store_true", help="Build catalog/thumbnails/audit and exit without serving")
    ap.add_argument("--skip-build", action="store_true", help="Reuse existing catalog.json instead of rebuilding")
    args = ap.parse_args()

    default_root = (
        ROOT / "outputs/recognition/review/tabelog_all_menus_selection"
        if args.provider == "tabelog"
        else ROOT / "outputs/recognition/review/retty_all_menus_selection"
    )
    default_port = 8781 if args.provider == "tabelog" else 8780
    review_root = (args.review_root or default_root).resolve()
    preferred_port = int(args.port) if args.port is not None else default_port

    review_root.mkdir(parents=True, exist_ok=True)
    catalog_path = review_root / "catalog.json"

    if args.skip_build and catalog_path.is_file():
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
        audit = json.loads((review_root / "inventory_audit.json").read_text(encoding="utf-8")) if (review_root / "inventory_audit.json").is_file() else {}
    elif args.provider == "tabelog":
        catalog, audit = build_tabelog_all_menus_catalog(
            repo_root=ROOT,
            review_root=review_root,
            generate_thumbnails=True,
        )
    else:
        single_collections = None
        if args.raw_dir is not None:
            raw_dir = args.raw_dir.resolve()
            single_collections = [
                {
                    "batch_id": args.batch_id or raw_dir.name,
                    "collection_name": raw_dir.name,
                    "raw_dir": raw_dir,
                    "screening_jsonl": args.screening_jsonl.resolve() if args.screening_jsonl else None,
                    "splits_json": args.splits_json.resolve() if args.splits_json else None,
                }
            ]
        catalog, audit = build_retty_all_menus_catalog(
            repo_root=ROOT,
            review_root=review_root,
            collections=single_collections,
            generate_thumbnails=True,
            scope_name=args.scope_name or (f"{args.raw_dir.name}_selection" if args.raw_dir else "retty_all_menus_selection"),
            display_title=args.display_title,
        )

    store = DecisionStore(review_root, catalog)
    print(
        f"[MENU_REVIEW:{args.provider}] catalog_unique={catalog['total_unique_photos']} "
        f"restaurants={catalog.get('unique_restaurants_count')} "
        f"accepted={audit.get('unique_accepted')} "
        f"dedup_aliases={audit.get('dedup_aliases_merged')} missing={audit.get('missing_files_count')}",
        flush=True,
    )
    if args.build_only:
        return 0

    port = find_free_localhost_port(preferred=preferred_port)
    server = create_review_server(store, host="127.0.0.1", port=port)
    url = f"http://127.0.0.1:{port}/"
    server_info = {
        "provider": args.provider,
        "scope_name": catalog.get("scope_name"),
        "url": url,
        "host": "127.0.0.1",
        "port": port,
        "pid": os.getpid(),
        "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "review_root": str(review_root),
        "catalog_path": str(catalog_path),
        "inventory_audit_path": str(review_root / "inventory_audit.json"),
        "decisions_path": str(store.decisions_path),
        "selection_manifest_path": str(store.manifest_path),
        "log_path": str(review_root / "server.log"),
    }
    tmp = review_root / "server.json.tmp"
    tmp.write_text(json.dumps(server_info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, review_root / "server.json")
    print(f"[MENU_REVIEW:{args.provider}] SERVING {server.launch_url} pid={os.getpid()} review_root={review_root}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
