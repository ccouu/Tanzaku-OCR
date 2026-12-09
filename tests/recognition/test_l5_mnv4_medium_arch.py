from pathlib import Path
import torch

from src.recognition.model import ARCH_SPECS, MenuRecognizer, load_recognizer_state
from src.recognition.strategies import TrainConfig
from src.recognition.trainer_v2 import _build_recognizer


def test_l5_mnv4_medium_arch_forward_and_config(tmp_path: Path):
    assert "l5_mnv4m_h4_conformer2" in ARCH_SPECS
    cfg = TrainConfig(
        stage_name="l5_smoke",
        base_dir=tmp_path,
        source_ckpt=tmp_path / "dummy.pt",
        out_dir=tmp_path / "out",
        rendered_manifest=tmp_path / "m.jsonl",
        arch_name="l5_mnv4m_h4_conformer2",
    )
    assert cfg.backbone == "mobilenetv4_conv_medium.e250_r384_in12k_ft_in1k"
    assert cfg.drop_path_rate == 0.1
    assert cfg.expected_h == 4

    model = _build_recognizer(num_classes=2331, config=cfg).eval()
    n_params = sum(p.numel() for p in model.parameters())
    assert 9_000_000 < n_params < 12_000_000, f"Unexpected param count: {n_params}"

    x = torch.randn(2, 3, 64, 512)
    ori = torch.tensor([0, 1], dtype=torch.long)
    lengths = torch.tensor([128, 96], dtype=torch.long)
    with torch.inference_mode():
        logits = model(x, ori, lengths)
    assert logits.shape == (128, 2, 2331)

    # Strict state-dict round-trip via load_recognizer_state
    model2 = MenuRecognizer(classes=2331, pretrained=False, use_bilstm=True, **ARCH_SPECS["l5_mnv4m_h4_conformer2"]).eval()
    removed = load_recognizer_state(model2, model.state_dict())
    assert removed == []
