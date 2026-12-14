"""Tiny randomly initialised components so tests run offline on CPU in seconds."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import (
    BatchEncoding,
    BertConfig,
    BertModel,
    T5Config,
    T5ForConditionalGeneration,
    ViTConfig,
    ViTModel,
)

from medvqa.config import ModelConfig
from medvqa.models.cross_attention import CoAttentionFusion
from medvqa.models.multimodal_model import MultimodalVQA
from medvqa.models.text_encoder import TextEncoder
from medvqa.models.text_generator import AnswerGenerator
from medvqa.models.vision_encoder import VisionEncoder

ALPHABET = " abcdefghijklmnopqrstuvwxyz0123456789"
IMAGE_SIZE, PATCH = 32, 8  # -> 16 patches + CLS = 17 image tokens
N_IMAGE_TOKENS = (IMAGE_SIZE // PATCH) ** 2 + 1
D_MODEL = 32

TINY_CFG = ModelConfig(
    vision_name="tiny-vit", text_name="tiny-bert", generator_name="tiny-t5",
    fusion_dim=D_MODEL, fusion_heads=4, fusion_layers=2, fusion_ff_dim=64,
    fusion_dropout=0.0, max_question_length=16, max_answer_length=8,
)


class CharTokenizer:
    """Deterministic character-level tokenizer (pad=0, eos=1) mimicking the HF call API."""

    def __call__(self, texts, padding=True, truncation=True, max_length=16, return_tensors="pt"):
        ids = [[ALPHABET.index(c) + 2 for c in t.lower() if c in ALPHABET][: max_length - 1] + [1]
               for t in texts]
        width = max(map(len, ids))
        input_ids = torch.zeros(len(ids), width, dtype=torch.long)
        mask = torch.zeros(len(ids), width, dtype=torch.long)
        for i, row in enumerate(ids):
            input_ids[i, : len(row)] = torch.tensor(row)
            mask[i, : len(row)] = 1
        return BatchEncoding({"input_ids": input_ids, "attention_mask": mask})

    def batch_decode(self, ids, skip_special_tokens=True):
        return ["".join(ALPHABET[i - 2] for i in row if 2 <= i < 2 + len(ALPHABET))
                for row in ids.tolist()]


def make_tiny_model(seed: int = 0, fusion_dim: int = D_MODEL) -> MultimodalVQA:
    torch.manual_seed(seed)
    vit = ViTModel(
        ViTConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
                  image_size=IMAGE_SIZE, patch_size=PATCH), add_pooling_layer=False)
    bert = BertModel(
        BertConfig(hidden_size=24, num_hidden_layers=2, num_attention_heads=2,
                   intermediate_size=48, vocab_size=64), add_pooling_layer=False)
    t5 = T5ForConditionalGeneration(
        T5Config(vocab_size=64, d_model=D_MODEL, d_kv=8, d_ff=64, num_layers=2, num_heads=4,
                 decoder_start_token_id=0, pad_token_id=0, eos_token_id=1))
    vision, text, generator = VisionEncoder(vit), TextEncoder(bert), AnswerGenerator(t5)
    fusion = CoAttentionFusion(
        vision.out_dim, text.out_dim, fusion_dim, generator.d_model, heads=4, num_layers=2,
        ff_dim=64, dropout=0.0)
    return MultimodalVQA(vision, text, fusion, generator)


def make_batch(batch_size: int = 3, seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    tok = CharTokenizer()
    q = tok(["is it normal", "what organ", "is this an mri scan"][:batch_size], max_length=16)
    a = tok(["yes", "lung", "no"][:batch_size], max_length=8)
    labels = a["input_ids"].clone()
    labels[a["attention_mask"] == 0] = -100
    return {
        "pixel_values": torch.randn(batch_size, 3, IMAGE_SIZE, IMAGE_SIZE, generator=g),
        "question_ids": q["input_ids"],
        "question_mask": q["attention_mask"],
        "labels": labels,
    }


def write_synthetic_dataset(root: Path, n_images: int = 10, seed: int = 0) -> None:
    """Create ``root/images`` plus train/test JSON files in the VQA-RAD layout."""
    rng = np.random.default_rng(seed)
    (root / "images").mkdir(parents=True, exist_ok=True)
    questions = [("is it normal", "yes"), ("what organ", "lung"), ("is this an mri", "no")]

    def build(prefix: str, count: int) -> list[dict]:
        items = []
        for i in range(count):
            name = f"{prefix}{i}.jpg"
            arr = rng.integers(0, 255, (40, 40, 3), dtype=np.uint8)
            Image.fromarray(arr).save(root / "images" / name)
            for q, a in questions:
                items.append({"image_name": name, "question": q, "answer": a,
                              "answer_type": "CLOSED" if a in ("yes", "no") else "OPEN"})
        return items

    (root / "trainset.json").write_text(json.dumps(build("tr", n_images)), encoding="utf-8")
    (root / "testset.json").write_text(json.dumps(build("te", 3)), encoding="utf-8")
