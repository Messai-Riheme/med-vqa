"""Typed, validated configuration loaded from the YAML files in ``configs/``."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when a configuration file is inconsistent or contains unknown keys."""


def _build(cls: type, data: dict[str, Any] | None, section: str):
    data = dict(data or {})
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ConfigError(f"Unknown key(s) in '{section}': {sorted(unknown)}")
    return cls(**data)


@dataclass
class ModelConfig:
    vision_name: str = "google/vit-large-patch16-224"
    text_name: str = "bionlp/bluebert_pubmed_mimic_uncased_L-12_H-768_A-12"
    generator_name: str = "google-t5/t5-large"
    fusion_dim: int = 1024
    fusion_heads: int = 8
    fusion_layers: int = 2
    fusion_ff_dim: int = 2048
    fusion_dropout: float = 0.1
    max_question_length: int = 32
    max_answer_length: int = 32

    def __post_init__(self) -> None:
        if self.fusion_dim % self.fusion_heads != 0:
            raise ConfigError("fusion_dim must be divisible by fusion_heads")
        if self.fusion_layers < 1:
            raise ConfigError("fusion_layers must be >= 1")


@dataclass
class DataConfig:
    name: str = "vqa-rad"
    root: str = "data/vqa-rad"
    train_json: str = "trainset.json"
    test_json: str = "testset.json"
    val_json: str | None = None
    image_dir: str = "images"
    val_fraction: float = 0.1
    split_seed: int = 42

    def __post_init__(self) -> None:
        if not 0.0 < self.val_fraction < 0.5:
            raise ConfigError("val_fraction must be in (0, 0.5)")


@dataclass
class PhaseConfig:
    """One training phase. The fusion module is always trainable."""

    name: str
    epochs: int
    optimizer: str = "adamw"
    lr_fusion: float = 1e-4
    lr_generator: float = 1e-4
    lr_encoders: float = 1e-5
    train_generator: bool = False
    vision_unfrozen_layers: int = 0
    text_unfrozen_layers: int = 0

    def __post_init__(self) -> None:
        if self.epochs < 1:
            raise ConfigError(f"phase '{self.name}': epochs must be >= 1")
        if self.optimizer not in {"adamw", "adafactor"}:
            raise ConfigError(f"phase '{self.name}': optimizer must be adamw or adafactor")


@dataclass
class TrainConfig:
    seed: int = 42
    deterministic: bool = False
    output_dir: str = "runs/default"
    batch_size: int = 8
    eval_batch_size: int = 16
    grad_accum_steps: int = 4
    max_grad_norm: float = 1.0
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    scheduler: str = "linear"
    amp: bool = True
    gradient_checkpointing: bool = True
    num_workers: int = 2
    selection_metric: str = "exact_match"
    val_num_beams: int = 1
    test_num_beams: int = 4
    max_new_tokens: int = 32
    early_stopping_patience: int = 4
    phases: list[PhaseConfig] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.scheduler not in {"linear", "cosine"}:
            raise ConfigError("scheduler must be 'linear' or 'cosine'")
        if self.grad_accum_steps < 1 or self.batch_size < 1:
            raise ConfigError("batch_size and grad_accum_steps must be >= 1")
        self.phases = [
            p if isinstance(p, PhaseConfig) else _build(PhaseConfig, p, "training.phases")
            for p in self.phases
        ]
        if not self.phases:
            raise ConfigError("training.phases must contain at least one phase")


@dataclass
class Config:
    model: ModelConfig
    data: DataConfig
    train: TrainConfig


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def load_model_config(config_dir: str | Path) -> ModelConfig:
    return _build(ModelConfig, _read_yaml(Path(config_dir) / "model.yaml"), "model")


def load_config(config_dir: str | Path = "configs") -> Config:
    """Load ``model.yaml``, ``dataset.yaml`` and ``training.yaml`` from ``config_dir``."""
    config_dir = Path(config_dir)
    return Config(
        model=load_model_config(config_dir),
        data=_build(DataConfig, _read_yaml(config_dir / "dataset.yaml"), "data"),
        train=_build(TrainConfig, _read_yaml(config_dir / "training.yaml"), "train"),
    )


def to_dict(config: Config) -> dict[str, Any]:
    return dataclasses.asdict(config)
