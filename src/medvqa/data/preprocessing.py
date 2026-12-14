"""Image transform, answer normalisation and the batch collator."""

from __future__ import annotations

import re
import string
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from PIL import Image
from torchvision import transforms

from medvqa.data.dataset import VQASample

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = str.maketrans("", "", string.punctuation)


def normalize_answer(text: str) -> str:
    """Lower-case, strip punctuation and articles, collapse whitespace.

    Used for every metric so that ``"Yes."`` and ``"yes"`` are the same answer.
    """
    text = str(text).lower().translate(_PUNCT)
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


@dataclass(frozen=True)
class ImageTransform:
    """Resize to ``size`` x ``size``, convert to a float tensor and normalise.

    ``mean``/``std`` must be those of the pretrained vision backbone (0.5/0.5 for
    ``google/vit-large-patch16-224``). No flip or rotation is applied: mirroring a radiograph
    swaps left and right, which changes the answer to many questions.
    """

    size: int = 224
    mean: tuple[float, float, float] = (0.5, 0.5, 0.5)
    std: tuple[float, float, float] = (0.5, 0.5, 0.5)

    def __post_init__(self) -> None:
        pipeline = transforms.Compose(
            [
                transforms.Resize((self.size, self.size), interpolation=Image.BICUBIC),
                transforms.ToTensor(),
                transforms.Normalize(self.mean, self.std),
            ]
        )
        object.__setattr__(self, "_pipeline", pipeline)

    def __call__(self, image: Image.Image) -> torch.Tensor:
        return self._pipeline(image.convert("RGB"))


class VQACollator:
    """Tokenises questions (BlueBERT) and answers (T5) and stacks images.

    ``labels`` carry -100 on padding so padded positions are ignored by the loss. The raw answer
    strings and answer types are kept for metric computation.
    """

    def __init__(
        self,
        question_tokenizer: Any,
        answer_tokenizer: Any,
        max_question_length: int = 32,
        max_answer_length: int = 32,
    ) -> None:
        self.question_tokenizer = question_tokenizer
        self.answer_tokenizer = answer_tokenizer
        self.max_question_length = max_question_length
        self.max_answer_length = max_answer_length

    def __call__(self, samples: Sequence[VQASample]) -> dict[str, Any]:
        questions = [s.question for s in samples]
        answers = [s.answer for s in samples]
        q = self.question_tokenizer(
            questions,
            padding=True,
            truncation=True,
            max_length=self.max_question_length,
            return_tensors="pt",
        )
        a = self.answer_tokenizer(
            answers,
            padding=True,
            truncation=True,
            max_length=self.max_answer_length,
            return_tensors="pt",
        )
        labels = a["input_ids"].clone()
        labels[a["attention_mask"] == 0] = -100
        return {
            "pixel_values": torch.stack([s.image for s in samples]),
            "question_ids": q["input_ids"],
            "question_mask": q["attention_mask"],
            "labels": labels,
            "questions": questions,
            "answers": answers,
            "answer_types": [s.answer_type for s in samples],
        }
