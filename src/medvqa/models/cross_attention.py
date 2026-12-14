"""Bidirectional cross-attention (co-attention) fusion of text and image tokens."""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn


class FusionOutput(NamedTuple):
    """Sequence handed to the answer generator.

    ``embeds``: ``[B, L + N, D]`` (text tokens followed by image tokens).
    ``attention_mask``: ``[B, L + N]``, 1 for real tokens and 0 for padded question tokens.
    """

    embeds: torch.Tensor
    attention_mask: torch.Tensor


class CoAttentionBlock(nn.Module):
    """One ViLBERT-style co-attention block.

    * text -> image: question tokens are the queries, image tokens the keys/values.
    * image -> text: image tokens are the queries, (unpadded) question tokens the keys/values.

    Both directions read the *input* states of the block, each followed by a residual connection,
    LayerNorm and a position-wise feed-forward network.
    """

    def __init__(self, dim: int, heads: int, ff_dim: int, dropout: float) -> None:
        super().__init__()
        self.text_to_image = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.image_to_text = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm_text_attn = nn.LayerNorm(dim)
        self.norm_image_attn = nn.LayerNorm(dim)
        self.ffn_text = self._ffn(dim, ff_dim, dropout)
        self.ffn_image = self._ffn(dim, ff_dim, dropout)
        self.norm_text_ffn = nn.LayerNorm(dim)
        self.norm_image_ffn = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _ffn(dim: int, ff_dim: int, dropout: float) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(dim, ff_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff_dim, dim)
        )

    def forward(
        self, text: torch.Tensor, image: torch.Tensor, text_padding: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``text_padding`` is a bool tensor ``[B, L]`` that is True on padded positions."""
        text_ctx, _ = self.text_to_image(text, image, image, need_weights=False)
        image_ctx, _ = self.image_to_text(
            image, text, text, key_padding_mask=text_padding, need_weights=False
        )
        new_text = self.norm_text_attn(text + self.dropout(text_ctx))
        new_image = self.norm_image_attn(image + self.dropout(image_ctx))
        new_text = self.norm_text_ffn(new_text + self.dropout(self.ffn_text(new_text)))
        new_image = self.norm_image_ffn(new_image + self.dropout(self.ffn_image(new_image)))
        return new_text, new_image


class CoAttentionFusion(nn.Module):
    """Projects both modalities to ``fusion_dim``, applies co-attention and builds the T5 input.

    Dimensions (ViT-Large / BlueBERT / T5-Large defaults):
    image ``[B, 197, 1024]`` and text ``[B, L, 768]`` are projected to ``[B, 197, D]`` and
    ``[B, L, D]``. After ``num_layers`` co-attention blocks, both streams are concatenated along
    the sequence axis with a learned modality-type embedding, giving ``[B, L + 197, D]``. ``D``
    should equal the generator's ``d_model`` so the sequence can be fed to the T5 encoder as
    ``inputs_embeds``; otherwise a linear layer maps it to ``generator_dim``.
    """

    def __init__(
        self,
        vision_dim: int,
        text_dim: int,
        fusion_dim: int,
        generator_dim: int,
        heads: int = 8,
        num_layers: int = 2,
        ff_dim: int = 2048,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.vision_proj = nn.Sequential(nn.Linear(vision_dim, fusion_dim), nn.LayerNorm(fusion_dim))
        self.text_proj = nn.Sequential(nn.Linear(text_dim, fusion_dim), nn.LayerNorm(fusion_dim))
        self.blocks = nn.ModuleList(
            CoAttentionBlock(fusion_dim, heads, ff_dim, dropout) for _ in range(num_layers)
        )
        self.modality_embedding = nn.Embedding(2, fusion_dim)  # 0 = text, 1 = image
        self.out_proj: nn.Module = (
            nn.Identity() if fusion_dim == generator_dim else nn.Linear(fusion_dim, generator_dim)
        )
        self.out_dim = generator_dim

    def forward(
        self,
        text_states: torch.Tensor,
        text_mask: torch.Tensor,
        image_states: torch.Tensor,
    ) -> FusionOutput:
        text = self.text_proj(text_states)
        image = self.vision_proj(image_states)
        text_padding = text_mask == 0
        for block in self.blocks:
            text, image = block(text, image, text_padding)
        text = text + self.modality_embedding.weight[0]
        image = image + self.modality_embedding.weight[1]
        embeds = self.out_proj(torch.cat([text, image], dim=1))
        image_mask = torch.ones(
            image.shape[:2], dtype=text_mask.dtype, device=text_mask.device
        )
        return FusionOutput(embeds, torch.cat([text_mask, image_mask], dim=1))
