"""Builds the real pretrained model, tokenizers and image transform from a ``ModelConfig``."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from transformers import (
    AutoImageProcessor,
    AutoTokenizer,
    BertModel,
    PreTrainedTokenizerBase,
    T5ForConditionalGeneration,
    ViTModel,
)

from medvqa.config import ModelConfig
from medvqa.data.preprocessing import ImageTransform
from medvqa.models.cross_attention import CoAttentionFusion
from medvqa.models.multimodal_model import MultimodalVQA
from medvqa.models.text_encoder import TextEncoder
from medvqa.models.text_generator import AnswerGenerator
from medvqa.models.vision_encoder import VisionEncoder

logger = logging.getLogger(__name__)


@dataclass
class Tokenizers:
    question: PreTrainedTokenizerBase  # BlueBERT WordPiece tokenizer
    answer: PreTrainedTokenizerBase  # T5 SentencePiece tokenizer


def build_fusion(
    cfg: ModelConfig, vision_dim: int, text_dim: int, generator_dim: int
) -> CoAttentionFusion:
    return CoAttentionFusion(
        vision_dim=vision_dim,
        text_dim=text_dim,
        fusion_dim=cfg.fusion_dim,
        generator_dim=generator_dim,
        heads=cfg.fusion_heads,
        num_layers=cfg.fusion_layers,
        ff_dim=cfg.fusion_ff_dim,
        dropout=cfg.fusion_dropout,
    )


def build_model(cfg: ModelConfig) -> MultimodalVQA:
    """Download (or load from the local cache) the three pretrained backbones and assemble."""
    logger.info("Loading ViT: %s", cfg.vision_name)
    vision = VisionEncoder(ViTModel.from_pretrained(cfg.vision_name, add_pooling_layer=False))
    logger.info("Loading BlueBERT: %s", cfg.text_name)
    text = TextEncoder(BertModel.from_pretrained(cfg.text_name, add_pooling_layer=False))
    logger.info("Loading generator: %s", cfg.generator_name)
    generator = AnswerGenerator(T5ForConditionalGeneration.from_pretrained(cfg.generator_name))
    fusion = build_fusion(cfg, vision.out_dim, text.out_dim, generator.d_model)
    return MultimodalVQA(vision, text, fusion, generator)


def build_tokenizers(cfg: ModelConfig) -> Tokenizers:
    return Tokenizers(
        question=AutoTokenizer.from_pretrained(cfg.text_name),
        answer=AutoTokenizer.from_pretrained(cfg.generator_name),
    )


def build_image_transform(cfg: ModelConfig) -> ImageTransform:
    """Use the resize/mean/std published with the pretrained ViT (0.5/0.5 for google/vit)."""
    processor = AutoImageProcessor.from_pretrained(cfg.vision_name)
    size = processor.size
    side = size["height"] if "height" in size else size["shortest_edge"]
    return ImageTransform(size=side, mean=tuple(processor.image_mean), std=tuple(processor.image_std))
