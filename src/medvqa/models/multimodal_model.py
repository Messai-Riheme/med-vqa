"""End-to-end Med-VQA model: ViT -> BlueBERT -> co-attention -> T5."""

from __future__ import annotations

import contextlib
from typing import Any

import torch
from torch import nn

from medvqa.models.cross_attention import CoAttentionFusion, FusionOutput
from medvqa.models.text_encoder import TextEncoder
from medvqa.models.text_generator import AnswerGenerator
from medvqa.models.vision_encoder import VisionEncoder


class MultimodalVQA(nn.Module):
    """Composes the four components and exposes ``forward`` (loss) and ``generate`` (token ids).

    Mixed precision: when ``use_amp`` is set and the input lives on CUDA, the encoders and the
    fusion run under fp16 autocast, then the fused sequence is cast back to fp32 before it enters
    T5, which is numerically fragile in fp16.
    """

    def __init__(
        self,
        vision: VisionEncoder,
        text: TextEncoder,
        fusion: CoAttentionFusion,
        generator: AnswerGenerator,
    ) -> None:
        super().__init__()
        if fusion.out_dim != generator.d_model:
            raise ValueError(
                f"fusion output dim ({fusion.out_dim}) != generator d_model ({generator.d_model})"
            )
        self.vision = vision
        self.text = text
        self.fusion = fusion
        self.generator = generator
        self.use_amp = False

    # ------------------------------------------------------------------ encoding
    def encode(
        self,
        pixel_values: torch.Tensor,
        question_ids: torch.Tensor,
        question_mask: torch.Tensor,
    ) -> FusionOutput:
        """Image + question -> fused ``[B, L + N, d_model]`` sequence in fp32."""
        amp = self.use_amp and pixel_values.is_cuda
        ctx = torch.autocast("cuda", dtype=torch.float16) if amp else contextlib.nullcontext()
        with ctx:
            image_states = self.vision(pixel_values)
            text_states = self.text(question_ids, question_mask)
            fused = self.fusion(text_states, question_mask, image_states)
        return FusionOutput(fused.embeds.float(), fused.attention_mask)

    def forward(
        self,
        pixel_values: torch.Tensor,
        question_ids: torch.Tensor,
        question_mask: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        fused = self.encode(pixel_values, question_ids, question_mask)
        return self.generator(fused.embeds, fused.attention_mask, labels)

    @torch.no_grad()
    def generate(
        self,
        pixel_values: torch.Tensor,
        question_ids: torch.Tensor,
        question_mask: torch.Tensor,
        **generation_kwargs: Any,
    ) -> torch.Tensor:
        fused = self.encode(pixel_values, question_ids, question_mask)
        return self.generator.generate(fused.embeds, fused.attention_mask, **generation_kwargs)

    # ------------------------------------------------------------ training setup
    def configure_trainable(
        self,
        train_generator: bool,
        vision_unfrozen_layers: int = 0,
        text_unfrozen_layers: int = 0,
    ) -> None:
        """Select which parameters receive gradients. The fusion module is always trainable."""
        self.vision.configure_trainable(vision_unfrozen_layers)
        self.text.configure_trainable(text_unfrozen_layers)
        for param in self.fusion.parameters():
            param.requires_grad = True
        for param in self.generator.parameters():
            param.requires_grad = train_generator

    def enable_gradient_checkpointing(self) -> None:
        kwargs = {"gradient_checkpointing_kwargs": {"use_reentrant": False}}
        for module in (self.vision.backbone, self.text.backbone, self.generator.t5):
            module.gradient_checkpointing_enable(**kwargs)

    def train(self, mode: bool = True) -> MultimodalVQA:
        """Keep frozen *encoders* in eval mode so their features are dropout-free.

        The generator is left in train mode even when frozen: gradients still flow through it to
        the fusion module, and its dropout then acts as a regulariser (as in prompt tuning).
        """
        super().train(mode)
        if mode:
            for module in (self.vision, self.text):
                if not any(p.requires_grad for p in module.parameters()):
                    module.eval()
        return self

    def count_parameters(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for name in ("vision", "text", "fusion", "generator"):
            params = list(getattr(self, name).parameters())
            out[name] = {
                "total": sum(p.numel() for p in params),
                "trainable": sum(p.numel() for p in params if p.requires_grad),
            }
        return out
