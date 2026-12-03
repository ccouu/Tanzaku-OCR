"""Versioned inference data distributed separately from Python source."""
from pathlib import Path
import argparse
import shutil
import tempfile
from .checkpointing import sha256_file

CHARLM_V3 = Path(__file__).resolve().parents[2] / "data/resources/recognition/char_lm_4g_v3_2326.json.gz"
CHARLM_V3_SHA256 = "c669e852eef54539c6a9b2f20d7760945f717edf847e3585a8b8b501f41cf7de"


def install_charlm(source):
    CHARLM_V3.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=CHARLM_V3.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        shutil.copyfile(source, tmp)
        if sha256_file(tmp) != CHARLM_V3_SHA256:
            raise ValueError("CharLM v3 digest mismatch")
        tmp.replace(CHARLM_V3)
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Install the pinned CharLM v3 from a supplied asset")
    parser.add_argument("source", type=Path)
    install_charlm(parser.parse_args().source)
