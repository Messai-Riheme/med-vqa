"""Single-question inference on top of a trained checkpoint."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from medvqa.config import ModelConfig, load_model_config
from medvqa.data.preprocessing import ImageTransform
from medvqa.models.multimodal_model import MultimodalVQA

logger = logging.getLogger(__name__)

MAX_QUESTION_CHARS = 300


class InputError(ValueError):
    """Raised for an invalid image or question supplied by the user."""


@dataclass(frozen=True)
class Prediction:
    answer: str
    question: str
    seconds: float
    question_truncated: bool


class Predictor:
    """Wraps model, tokenizers and image transform behind ``answer(image, question)``."""

    def __init__(
        self,
        model: MultimodalVQA,
        question_tokenizer: Any,
        answer_tokenizer: Any,
        transform: ImageTransform,
        model_cfg: ModelConfig,
        device: torch.device,
        num_beams: int = 4,
        max_new_tokens: int = 32,
    ) -> None:
        self.model = model.to(device).eval()
        self.model.use_amp = device.type == "cuda"
        self.question_tokenizer = question_tokenizer
        self.answer_tokenizer = answer_tokenizer
        self.transform = transform
        self.model_cfg = model_cfg
        self.device = device
        self.num_beams = num_beams
        self.max_new_tokens = max_new_tokens

    @property
    def description(self) -> dict[str, str]:
        """Names of the pretrained components, for display in the UI."""
        return {
            "vision": self.model_cfg.vision_name,
            "text": self.model_cfg.text_name,
            "generator": self.model_cfg.generator_name,
            "device": str(self.device),
        }

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: str | Path,
        config_dir: str | Path = "configs",
        device: str | None = None,
        num_beams: int = 4,
    ) -> Predictor:
        """Build the pretrained backbones, then overlay the fine-tuned weights."""
        from medvqa.models.factory import build_image_transform, build_model, build_tokenizers
        from medvqa.training.checkpoint import apply_checkpoint, check_metadata, read_checkpoint

        model_cfg = load_model_config(config_dir)
        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        payload = read_checkpoint(checkpoint)  # fail fast, before downloading ~5 GB of backbones
        check_metadata(payload, model_cfg)
        model = build_model(model_cfg)
        apply_checkpoint(payload, model, model_cfg)
        tokenizers = build_tokenizers(model_cfg)
        return cls(model, tokenizers.question, tokenizers.answer, build_image_transform(model_cfg),
                   model_cfg, dev, num_beams=num_beams)

    def answer(self, image: Image.Image, question: str) -> Prediction:
        question = " ".join((question or "").split())
        if not question:
            raise InputError("The question is empty.")
        if not isinstance(image, Image.Image):
            raise InputError("The image could not be decoded.")
        truncated = len(question) > MAX_QUESTION_CHARS
        question = question[:MAX_QUESTION_CHARS]
        start = time.perf_counter()
        pixel_values = self.transform(image).unsqueeze(0).to(self.device)
        tokens = self.question_tokenizer(
            [question], padding=True, truncation=True,
            max_length=self.model_cfg.max_question_length, return_tensors="pt",
        ).to(self.device)
        with torch.inference_mode():
            ids = self.model.generate(
                pixel_values, tokens["input_ids"], tokens["attention_mask"],
                num_beams=self.num_beams, max_new_tokens=self.max_new_tokens,
            )
        text = self.answer_tokenizer.batch_decode(ids, skip_special_tokens=True)[0].strip()
        return Prediction(text, question, time.perf_counter() - start, truncated)
