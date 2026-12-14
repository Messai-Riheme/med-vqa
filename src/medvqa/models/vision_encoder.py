"""ViT-Large image encoder."""

from __future__ import annotations

import torch
from torch import nn
from transformers import ViTModel

from medvqa.models.freezing import set_requires_grad, unfreeze_last_layers


class VisionEncoder(nn.Module):
    """Wraps a Hugging Face ``ViTModel`` and returns the full token sequence.

    The output keeps the ``[CLS]`` token *and* all patch tokens
    (``[B, 1 + (H/P)*(W/P), hidden]``, i.e. ``[B, 197, 1024]`` for ViT-Large/16 at 224 px) so the
    fusion module can attend to spatial information instead of a single pooled vector.
    Inputs must be normalised with the statistics of the pretrained checkpoint.
    """

    def __init__(self, backbone: ViTModel) -> None:
        super().__init__()
        self.backbone = backbone
        self.out_dim: int = backbone.config.hidden_size

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.backbone(pixel_values=pixel_values).last_hidden_state

    def configure_trainable(self, unfrozen_layers: int) -> None:
        """Freeze everything, then unfreeze the last ``unfrozen_layers`` blocks + final norm."""
        set_requires_grad(self, False)
        unfreeze_last_layers(
            list(self.backbone.encoder.layer), unfrozen_layers, extra=[self.backbone.layernorm]
        )
