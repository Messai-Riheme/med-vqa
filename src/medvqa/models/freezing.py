"""Helpers to freeze transformer stacks and unfreeze only their last layers."""

from __future__ import annotations

from collections.abc import Sequence

from torch import nn


def set_requires_grad(module: nn.Module, flag: bool) -> None:
    for param in module.parameters():
        param.requires_grad = flag


def unfreeze_last_layers(
    layers: Sequence[nn.Module], n: int, extra: Sequence[nn.Module] = ()
) -> None:
    """Make the last ``n`` entries of ``layers`` (plus ``extra`` modules) trainable.

    ``n == 0`` leaves everything as it is. Callers freeze the whole backbone first.
    """
    if n < 0 or n > len(layers):
        raise ValueError(f"cannot unfreeze {n} layers out of {len(layers)}")
    if n == 0:
        return
    for layer in layers[len(layers) - n :]:
        set_requires_grad(layer, True)
    for module in extra:
        set_requires_grad(module, True)
