"""BlueBERT question encoder."""

from __future__ import annotations

import torch
from torch import nn
from transformers import BertModel

from medvqa.models.freezing import set_requires_grad, unfreeze_last_layers


class TextEncoder(nn.Module):
    """Wraps a Hugging Face ``BertModel`` (BlueBERT) and returns token-level states.

    Output: ``[B, L, hidden]`` (hidden = 768). The attention mask is forwarded so padding tokens
    never influence the contextual representations.
    """

    def __init__(self, backbone: BertModel) -> None:
        super().__init__()
        self.backbone = backbone
        self.out_dim: int = backbone.config.hidden_size

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state

    def configure_trainable(self, unfrozen_layers: int) -> None:
        set_requires_grad(self, False)
        unfreeze_last_layers(list(self.backbone.encoder.layer), unfrozen_layers)
