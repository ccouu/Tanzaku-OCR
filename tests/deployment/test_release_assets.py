import hashlib
import io
import tarfile

import pytest

from src.deployment.release_assets import stage_bundle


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


def test_reference_archive_members_install_under_canonical_paths(tmp_path):
    package = tmp_path / "reference.tar.gz"
    files = {
        "outputs/stage4/export/golden.json": "outputs/deployment/export/golden.json",
        "outputs/recognition/experiments/run/payload/vocab.json": (
            "outputs/recognition/training_runs/run/payload/vocab.json"
        ),
    }
    payload = b"{}"
    with tarfile.open(package, "w:gz") as archive:
        for old_path in files:
            member = tarfile.TarInfo(old_path)
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))
    expected = {old_path: [hashlib.sha256(payload).hexdigest()] for old_path in files}
    output = tmp_path / "installed"
    stage_bundle(package, output, expected, workspace_layout=True)
    for new_path in files.values():
        assert (output / new_path).read_bytes() == payload
