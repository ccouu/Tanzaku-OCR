"""Safety boundaries for the explicitly authorized2026-11-23 storage cleanup."""
from scripts.recognition.prune_regenerable_storage import old_legacy_checkpoint, reason_to_delete


def test_legacy_recognition_versions_not_yolo_or_l2():
    assert old_legacy_checkpoint('outputs/recognition/training/v38_yolo25_fullpasses4/best.pt')
    assert old_legacy_checkpoint('outputs/recognition/evaluation/v35_checkpoint_averages/average3.pt')
    assert old_legacy_checkpoint('archive/stage3_legacy_20261111/outputs/recognition/v27/best.pt')
    assert not old_legacy_checkpoint('outputs/detection/training/banana130_finetune_v5/best.pt')
    assert not old_legacy_checkpoint('checkpoints/yolo11n_menu_obb_best.pt')
    assert not old_legacy_checkpoint('checkpoints/l2_v06/epoch_02.pt')
    assert not old_legacy_checkpoint('outputs/recognition/training_runs/h4_k41_l2_v01_p1_rand160k/last.pt')
    assert not old_legacy_checkpoint('outputs/recognition/training_runs/l2_selected2105_short_recovery_1000/downloads/short_recovery/step_1000.pt')


def test_newer_and_mixed_phase_protection():
    assert not old_legacy_checkpoint('outputs/recognition/training_runs/v73_v65_scale_background_after_v72_colab/downloads/epoch_01.pt')
    assert not old_legacy_checkpoint('outputs/recognition/training_runs/h4_k41_v72_v73_from_v71ep08/downloads/v73/checkpoints/epoch_01.pt')
    assert old_legacy_checkpoint('outputs/recognition/training_runs/h4_k41_v72_v73_from_v71ep08/downloads/v72/checkpoints/epoch_01.pt')
    assert not old_legacy_checkpoint('outputs/recognition/training_runs/v75_test/epoch_01.pt')


def test_disposable_data_rules_do_not_reach_source_or_eval():
    assert reason_to_delete('.cache/test-runs/old_job/scratch.pt')
    assert reason_to_delete('outputs/recognition/training_runs/finished/chunks/input_bundle.tar.gz')
    assert reason_to_delete('data/processed/synthetic_base_v1/ctc_lines/images/train/1.png')
    for rel in (
        'data/raw/retty_menu_quality_300_20261121/menu.jpg',
        'data/raw/genai_seeds/menu_images/menu.jpg',
        'data/processed/synthetic_base_v1/ctc_lines/images/test/1.png',
        'outputs/recognition/training_runs/finished/evaluation/images/train/1.png',
        'outputs/recognition/training_runs/finished/images/real/1.png',
        'outputs/recognition/training_runs/finished/downloads/epoch_01.pt',
        'outputs/deployment/coreml_export_iphone_20261123/mlpackages/weights.bin',
    ):
        assert reason_to_delete(rel) is None
