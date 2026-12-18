from __future__ import annotations

from pathlib import Path
import torch

from src.recognition.model import ARCH_SPECS, MenuRecognizer
from src.recognition.strategies import TrainConfig
from src.recognition.trainer_v2 import _configure_model_and_optimizer, _maybe_expand_stem_state


def test_l5b_sc3_zero_shock_warmstart_and_gradients():
    torch.manual_seed(42)
    n_classes = 2363
    base = MenuRecognizer(n_classes, pretrained=False, **ARCH_SPECS["l5_mnv4m_h4_conformer2"]).eval()
    sc3 = MenuRecognizer(n_classes, pretrained=False, **ARCH_SPECS["l5_mnv4m_h4_conformer2_sc3"]).eval()

    # Warm-start SC3 from base L5B state via _maybe_expand_stem_state + strict=True
    sd = _maybe_expand_stem_state(base.state_dict(), sc3)
    sc3.load_state_dict(sd, strict=True)

    x = torch.randn(2, 3, 64, 128)
    ori = torch.tensor([0, 1], dtype=torch.long)
    lens = torch.tensor([32, 28], dtype=torch.long)

    with torch.no_grad():
        out_base = base(x, ori, lens)
        out_sc3 = sc3(x, ori, lens)
        draft_sc3 = sc3.last_sc_draft_logits

    assert out_sc3.shape == out_base.shape == (32, 2, n_classes)
    assert draft_sc3 is not None and draft_sc3.shape == out_base.shape
    # Step-0 bit-for-bit parity (zero-init residual_scale)
    assert float((out_sc3 - out_base).abs().max().item()) == 0.0
    assert float((draft_sc3 - out_base).abs().max().item()) == 0.0

    # Verify parameter delta (~1.45M)
    p_base = sum(p.numel() for p in base.parameters())
    p_sc3 = sum(p.numel() for p in sc3.parameters())
    delta_m = (p_sc3 - p_base) / 1e6
    assert 1.1 < delta_m < 1.8, f"Unexpected SC3 param delta: {delta_m:.3f}M"

    # Verify 2-step backward activates residual_scale (step 1) and feedback/conformer (step 2)
    sc3.train()
    opt = torch.optim.AdamW(sc3.parameters(), lr=1e-3)
    for step in range(2):
        opt.zero_grad()
        logits = sc3(x, ori, lens)
        draft = sc3.last_sc_draft_logits
        loss = 0.7 * logits.pow(2).mean() + 0.3 * draft.pow(2).mean()
        loss.backward()
        if step == 0:
            assert sc3.sc_refiner.residual_scale.grad is not None
            assert sc3.sc_refiner.residual_scale.grad.abs().item() > 0.0
        else:
            assert sc3.sc_refiner.feedback.weight.grad is not None
            assert sc3.sc_refiner.feedback.weight.grad.abs().sum().item() > 0.0
        opt.step()


def test_l5b_sc3_train_config_builds_refiner_and_lr_group():
    n_classes = 64
    base = MenuRecognizer(n_classes, pretrained=False, **ARCH_SPECS["l5_mnv4m_h4_conformer2"]).eval()
    cfg = TrainConfig(
        stage_name="sc3_test",
        base_dir=Path("."),
        source_ckpt=Path("dummy.pt"),
        out_dir=Path("out"),
        rendered_manifest=Path("train.jsonl"),
        val_manifest=Path("val.jsonl"),
        vocab_path=Path("vocab.txt"),
        arch_name="l5_mnv4m_h4_conformer2_sc3",
        module_lrs={
            "encoder": 2e-5,
            "projection": 4e-5,
            "condition": 4e-5,
            "recurrent": 4e-5,
            "classifier": 4e-5,
            "sc_refiner": 2e-4,
        },
        sc_aux_ctc_weight=0.30,
    )
    assert cfg.self_cond_refiner is True
    model, opt, summary, _, _ = _configure_model_and_optimizer(cfg, base.state_dict(), n_classes, None, torch.device("cpu"))
    assert model.sc_refiner is not None
    grp_lrs = {g["name"]: g["lr"] for g in summary["groups"]}
    assert grp_lrs.get("sc_refiner") == 2e-4
    assert grp_lrs.get("encoder") == 2e-5
