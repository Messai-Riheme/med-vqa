"""Checkpoint saving/loading with architecture compatibility checks.

A checkpoint stores only the parameters that were ever trainable during the run (fusion, generator
and any unfrozen encoder layers); frozen pretrained weights are re-downloaded from the Hugging Face
Hub when the model is built. Metadata records which pretrained backbones the weights belong to, so
a T5-Base checkpoint can never be silently loaded into a T5-Large model.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
from torch import nn

from medvqa.config import ModelConfig

logger = logging.getLogger(__name__)

FORMAT_VERSION = 1
_META_KEYS = ("vision_name", "text_name", "generator_name", "fusion_dim", "fusion_layers")


class CheckpointError(RuntimeError):
    """Raised when a checkpoint cannot be read or does not match the model."""


def _meta_from_config(cfg: ModelConfig) -> dict[str, Any]:
    return {key: getattr(cfg, key) for key in _META_KEYS}


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    names: set[str],
    model_cfg: ModelConfig,
    extra: dict[str, Any] | None = None,
) -> None:
    """Save the parameters called ``names`` (CPU copies) and the architecture metadata."""
    state = model.state_dict()
    unknown = names - set(state)
    if unknown:
        raise CheckpointError(f"Cannot save unknown parameters: {sorted(unknown)[:3]}")
    payload = {
        "format_version": FORMAT_VERSION,
        "meta": _meta_from_config(model_cfg),
        "extra": extra or {},
        "state_dict": {k: state[k].detach().cpu() for k in sorted(names)},
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)  # atomic: a crash never leaves a half-written checkpoint under ``path``
    logger.info("Saved checkpoint %s (%d tensors)", path, len(payload["state_dict"]))


def read_checkpoint(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise CheckpointError(f"Checkpoint not found: {path}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # corrupt zip, truncated download, pickled objects, ...
        raise CheckpointError(f"Checkpoint {path} is unreadable or corrupt: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("format_version") != FORMAT_VERSION:
        raise CheckpointError(
            f"{path} is not a medvqa checkpoint (format version {FORMAT_VERSION} required). "
            "Legacy '.pth' files from the original project use a different architecture."
        )
    return payload


def check_metadata(payload: dict[str, Any], model_cfg: ModelConfig) -> None:
    """Raise if the checkpoint was produced with a different architecture than ``model_cfg``."""
    expected = _meta_from_config(model_cfg)
    mismatched = {
        k: (payload["meta"].get(k), expected[k])
        for k in _META_KEYS
        if payload["meta"].get(k) != expected[k]
    }
    if mismatched:
        detail = "; ".join(f"{k}: checkpoint={a!r} vs config={b!r}" for k, (a, b) in mismatched.items())
        raise CheckpointError(f"Checkpoint/config mismatch ({detail}).")


def apply_checkpoint(payload: dict[str, Any], model: nn.Module, model_cfg: ModelConfig) -> dict[str, Any]:
    """Copy the tensors of an already-read checkpoint into ``model`` after verifying shapes."""
    check_metadata(payload, model_cfg)
    state = model.state_dict()
    for name, tensor in payload["state_dict"].items():
        if name not in state:
            raise CheckpointError(f"Checkpoint parameter '{name}' does not exist in the model.")
        if state[name].shape != tensor.shape:
            raise CheckpointError(
                f"Shape mismatch for '{name}': checkpoint {tuple(tensor.shape)} "
                f"vs model {tuple(state[name].shape)}."
            )
    result = model.load_state_dict(payload["state_dict"], strict=False)
    if result.unexpected_keys:
        raise CheckpointError(f"Unexpected keys: {result.unexpected_keys[:3]}")
    logger.info("Loaded %d tensors", len(payload["state_dict"]))
    return payload["extra"]


def load_checkpoint(path: str | Path, model: nn.Module, model_cfg: ModelConfig) -> dict[str, Any]:
    """Read ``path`` and load it into ``model`` (metadata and shapes are verified first)."""
    return apply_checkpoint(read_checkpoint(path), model, model_cfg)
