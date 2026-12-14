import dataclasses

import pytest
import torch

from helpers import TINY_CFG, make_tiny_model
from medvqa.training.checkpoint import (
    CheckpointError,
    load_checkpoint,
    read_checkpoint,
    save_checkpoint,
)


def _trainable_names(model):
    return {n for n, p in model.named_parameters() if p.requires_grad}


def test_roundtrip_restores_only_saved_parameters(tmp_path):
    src = make_tiny_model(seed=1)
    src.configure_trainable(False)
    names = _trainable_names(src)
    save_checkpoint(tmp_path / "c.pt", src, names, TINY_CFG, extra={"epoch": 3})
    dst = make_tiny_model(seed=2)
    before = {n: p.detach().clone() for n, p in dst.named_parameters()}
    extra = load_checkpoint(tmp_path / "c.pt", dst, TINY_CFG)
    assert extra == {"epoch": 3}
    source = dict(src.named_parameters())
    for n, p in dst.named_parameters():
        expected = source[n] if n in names else before[n]  # saved -> copied, others untouched
        assert torch.equal(p, expected), n
    payload = read_checkpoint(tmp_path / "c.pt")
    assert set(payload["state_dict"]) == names


def test_t5_base_checkpoint_is_refused_for_t5_large(tmp_path):
    model = make_tiny_model()
    base_cfg = dataclasses.replace(TINY_CFG, generator_name="google-t5/t5-base")
    save_checkpoint(tmp_path / "base.pt", model, {"fusion.modality_embedding.weight"}, base_cfg)
    large_cfg = dataclasses.replace(TINY_CFG, generator_name="google-t5/t5-large")
    with pytest.raises(CheckpointError, match="generator_name"):
        load_checkpoint(tmp_path / "base.pt", model, large_cfg)


def test_shape_mismatch_is_refused(tmp_path):
    a, b = make_tiny_model(), make_tiny_model(fusion_dim=16)
    save_checkpoint(tmp_path / "a.pt", a, {"fusion.modality_embedding.weight"}, TINY_CFG)
    cfg16 = dataclasses.replace(TINY_CFG, fusion_dim=16)
    # metadata differs first (fusion_dim), which is also an error
    with pytest.raises(CheckpointError):
        load_checkpoint(tmp_path / "a.pt", b, cfg16)
    # same metadata but incompatible tensor shapes
    save_checkpoint(tmp_path / "b.pt", b, {"fusion.modality_embedding.weight"}, TINY_CFG)
    with pytest.raises(CheckpointError, match="Shape mismatch"):
        load_checkpoint(tmp_path / "b.pt", a, TINY_CFG)


def test_missing_corrupt_and_legacy_files(tmp_path):
    model = make_tiny_model()
    with pytest.raises(CheckpointError, match="not found"):
        load_checkpoint(tmp_path / "missing.pt", model, TINY_CFG)
    (tmp_path / "corrupt.pt").write_bytes(b"not a zip archive")
    with pytest.raises(CheckpointError, match="corrupt"):
        load_checkpoint(tmp_path / "corrupt.pt", model, TINY_CFG)
    torch.save({"t5.shared.weight": torch.zeros(2, 2)}, tmp_path / "legacy.pth")
    with pytest.raises(CheckpointError, match="not a medvqa checkpoint"):
        load_checkpoint(tmp_path / "legacy.pth", model, TINY_CFG)


def test_unknown_parameter_cannot_be_saved(tmp_path):
    with pytest.raises(CheckpointError):
        save_checkpoint(tmp_path / "x.pt", make_tiny_model(), {"nope.weight"}, TINY_CFG)
