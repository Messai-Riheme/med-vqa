"""T5-Large answer generator fed with multimodal embeddings."""

from __future__ import annotations

import torch
from torch import nn
from transformers import T5ForConditionalGeneration


class AnswerGenerator(nn.Module):
    """Wraps ``T5ForConditionalGeneration``.

    The fused multimodal sequence is passed to the T5 *encoder* through ``inputs_embeds`` (the
    embedding lookup is bypassed), and the decoder generates the answer tokens. No numeric vector
    is ever serialised into the text prompt.
    """

    def __init__(self, t5: T5ForConditionalGeneration) -> None:
        super().__init__()
        self.t5 = t5
        self.d_model: int = t5.config.d_model

    def forward(
        self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        """Teacher-forced cross-entropy loss. ``labels`` use -100 on padding."""
        return self.t5(
            inputs_embeds=inputs_embeds, attention_mask=attention_mask, labels=labels
        ).loss

    @torch.no_grad()
    def generate(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        **generation_kwargs,
    ) -> torch.Tensor:
        return self.t5.generate(
            inputs_embeds=inputs_embeds, attention_mask=attention_mask, **generation_kwargs
        )
