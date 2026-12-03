import hashlib
import io
import tarfile

import pytest

from src.stage4.release_assets import stage_bundle


@pytest.mark.parametrize("extra, digest_ok", [(False, True), (True, True), (False, False)])
def test_only_complete_approved_bundle_is_installed(tmp_path, extra, digest_ok):
    package = tmp_path / "assets.tar.gz"
    with tarfile.open(package, "w:gz") as archive:
        for name in (["vocab.json", "unexpected.txt"] if extra else ["vocab.json"]):
            item = tarfile.TarInfo(name)
            item.size = 2
            archive.addfile(item, io.BytesIO(b"{}"))
    expected = {"vocab.json": [hashlib.sha256(b"{}" if digest_ok else b"[]").hexdigest()]}
    output = tmp_path / "installed"
    if extra or not digest_ok:
        with pytest.raises(ValueError):
            stage_bundle(package, output, expected)
        assert not output.exists()
    else:
        stage_bundle(package, output, expected)
        assert (output / "vocab.json").read_bytes() == b"{}"
