import importlib
import pkgutil
from pathlib import Path

import pytest

import medvqa
from medvqa.config import ConfigError, ModelConfig, load_config

ROOT = Path(__file__).resolve().parent.parent


def test_repository_configs_are_valid():
    cfg = load_config(ROOT / "configs")
    assert cfg.model.generator_name == "google-t5/t5-large"
    assert cfg.model.vision_name == "google/vit-large-patch16-224"
    assert "bluebert" in cfg.model.text_name
    assert cfg.model.fusion_dim == 1024
    assert [p.name for p in cfg.train.phases] == [
        "fusion_warmup", "generator_finetune", "encoder_finetune"]
    assert cfg.train.selection_metric == "exact_match"


def test_unknown_key_is_rejected(tmp_path):
    for name in ("model", "dataset", "training"):
        (tmp_path / f"{name}.yaml").write_text((ROOT / "configs" / f"{name}.yaml").read_text())
    (tmp_path / "model.yaml").write_text("fusion_dimm: 8\n")
    with pytest.raises(ConfigError, match="Unknown key"):
        load_config(tmp_path)


def test_invalid_head_count_rejected():
    with pytest.raises(ConfigError):
        ModelConfig(fusion_dim=100, fusion_heads=8)


def test_missing_config_file(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path)


def test_every_module_imports():
    names = [m.name for m in pkgutil.walk_packages(medvqa.__path__, "medvqa.")]
    assert len(names) > 15
    for name in names:
        importlib.import_module(name)
