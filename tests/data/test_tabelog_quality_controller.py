"""Unit tests for parameterized reusable Tabelog quality collection controller."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from archive.yolo_legacy.scripts.data import tabelog_quality_controller as ctl


def test_build_worker_command_propagates_target_paths_exclusions_and_seeds(tmp_path):
    ex1 = tmp_path / "m1.json"
    ex2 = tmp_path / "m2.json"
    ex1.write_text("{}", encoding="utf-8")
    ex2.write_text("{}", encoding="utf-8")

    cmd = ctl.build_worker_command(
        python_exe=Path("python.exe"),
        dataset_root=tmp_path / "ds_500",
        status_path=tmp_path / "status.json",
        target=500,
        seed_urls=["https://tabelog.com/en/osaka/rstLst/izakaya/", "https://tabelog.com/en/kyoto/rstLst/washoku/"],
        exclude_manifests=[ex1, ex2],
        delay=2.5,
        max_pages=600,
        max_restaurants=5000,
        max_photos_per_restaurant=8,
        yolo_conf=0.35,
    )
    assert "--target" in cmd and cmd[cmd.index("--target") + 1] == "500"
    assert "--output-dir" in cmd and cmd[cmd.index("--output-dir") + 1] == str(tmp_path / "ds_500")
    assert "--status-path" in cmd and cmd[cmd.index("--status-path") + 1] == str(tmp_path / "status.json")
    assert "--start-url" in cmd and cmd[cmd.index("--start-url") + 1] == "https://tabelog.com/en/osaka/rstLst/izakaya/"
    assert "--extra-start-url" in cmd and cmd[cmd.index("--extra-start-url") + 1] == "https://tabelog.com/en/kyoto/rstLst/washoku/"
    assert cmd.count("--exclude-manifest") == 2
    assert "--yolo-quality" in cmd


def test_controller_rejects_fast_delay():
    with pytest.raises(ValueError, match="delay"):
        ctl.build_worker_command(
            python_exe=Path("python.exe"),
            dataset_root=Path("ds"),
            status_path=Path("st.json"),
            target=10,
            seed_urls=["https://tabelog.com/en/osaka/rstLst/izakaya/"],
            exclude_manifests=[],
            delay=1.0,
        )


def test_dry_run_config_writes_immutable_run_config(tmp_path):
    ex = tmp_path / "prior.json"
    ex.write_text("{}", encoding="utf-8")
    exp_root = tmp_path / "exp_500"
    ds_root = tmp_path / "ds_500"
    rc = ctl.main([
        "--run-id", "tabelog_q500_test",
        "--target", "500",
        "--dataset-root", str(ds_root),
        "--exp-root", str(exp_root),
        "--exclude-manifest", str(ex),
        "--dry-run-config",
    ])
    assert rc == 0
    cfg = json.loads((exp_root / "run_config.json").read_text(encoding="utf-8"))
    assert cfg["run_id"] == "tabelog_q500_test"
    assert cfg["target_accepted_restaurants"] == 500
    assert cfg["stage_authorization"] == "collection_and_yolo_quality_review_only"
    assert cfg["detector_sha256"].startswith("0cab3e12")
    assert len(cfg["seed_urls"]) >= 10
    assert str(ex.resolve()) in cfg["exclude_manifests"]
    assert len(cfg["config_hash"]) == 64
