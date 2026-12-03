"""Mac-only Stage 4 v2 Core ML runtime `.predict()` parity validator CLI (L2_v09 + PP-OCRv6_small_det)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.deployment.stage4_v2_export import verify_coreml_v2_runtime_parity


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Mac-only Stage 4 v2 Core ML runtime .predict() parity gate")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs/deployment/coreml_export_l2v09_ppv6_20261128")
    ap.add_argument(
        "--goldens",
        type=Path,
        default=ROOT / "outputs/deployment/coreml_export_l2v09_ppv6_20261128/golden_fixtures/coreml_v2_golden_parity_fixtures.json",
    )
    ap.add_argument(
        "--ppv6-ref-npz",
        type=Path,
        default=ROOT / "outputs/deployment/coreml_export_l2v09_ppv6_20261128/ppocrv6_menu101_ref.npz",
    )
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rep = verify_coreml_v2_runtime_parity(
        mlpackage_dir=args.out_dir / "mlpackages",
        golden_fixtures_path=args.goldens,
        ppv6_ref_npz=args.ppv6_ref_npz,
        root=ROOT,
    )
    out_file = args.out_dir / "coreml_v2_runtime_parity_fp32.json"
    out_file.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    if not (rep.get("passed") and rep.get("runtime_verified")):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
