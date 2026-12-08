"""Stage only reviewed release data from a repository asset bundle."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import tempfile

from src.common.paths import workspace_relative

PINS = Path(__file__).resolve().parents[2] / "configs/deployment/ios_release_assets.json"


def stage_bundle(archive, destination, expected, *, workspace_layout=False):
    destination = Path(destination).resolve()
    seen = set()
    total = 0
    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp)
        with tarfile.open(archive, "r|gz") as bundle:
            for index, member in enumerate(bundle):
                if index >= 1024:
                    raise ValueError("Too many archive members")
                name = member.name.removeprefix("./")
                if member.isdir() and (name in {"", "."} or any(p.startswith(name + "/") for p in expected)):
                    continue
                if not member.isfile() or name not in expected or name in seen:
                    raise ValueError(f"Unexpected archive member: {name}")
                total += member.size
                if total > 512 * 1024 * 1024:
                    raise ValueError("Expanded bundle exceeds size limit")
                target = staging / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.extractfile(member) as source, target.open("xb") as stream:
                    shutil.copyfileobj(source, stream)
                with target.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() not in expected[name]:
                        raise ValueError(f"Release manifest digest mismatch: {name}")
                seen.add(name)
        if seen != set(expected):
            raise ValueError(f"Missing pinned assets: {sorted(set(expected) - seen)}")
        targets = {}
        for name in sorted(seen):
            relative = workspace_relative(name) if workspace_layout else name
            target = destination / relative
            if target.resolve() != target or not target.is_relative_to(destination):
                raise ValueError(f"Unsafe staging destination: {name}")
            if target in targets:
                raise ValueError(f"Duplicate staging destination: {relative}")
            targets[target] = name
        for target, name in targets.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(staging / name, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", choices=["l4", "l5_mnv4", "reference", "mlpackages"])
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    stage_bundle(
        args.archive,
        args.destination,
        json.loads(PINS.read_text())[args.profile],
        workspace_layout=args.profile == "reference",
    )
