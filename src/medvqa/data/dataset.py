"""VQA records, the PyTorch dataset and leakage-safe splitting."""

from __future__ import annotations

import json
import logging
import random
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

CLOSED_ANSWERS = {"yes", "no"}


class DataError(RuntimeError):
    """Raised for malformed datasets or detected train/validation leakage."""


@dataclass(frozen=True)
class VQARecord:
    """One question about one image. ``image_id`` groups all questions of the same image."""

    image_id: str
    image_path: Path
    question: str
    answer: str
    answer_type: str  # "OPEN" or "CLOSED"


@dataclass
class VQASample:
    image: torch.Tensor
    question: str
    answer: str
    answer_type: str


def _infer_answer_type(answer: str) -> str:
    return "CLOSED" if answer.strip().lower() in CLOSED_ANSWERS else "OPEN"


def load_records(json_path: str | Path, image_dir: str | Path) -> list[VQARecord]:
    """Read a VQA-RAD style JSON file (list of dicts) and validate that the images exist.

    Required keys: ``image_name``, ``question``, ``answer``. ``answer_type`` is optional and is
    inferred from the answer (yes/no -> CLOSED) when missing.
    """
    json_path, image_dir = Path(json_path), Path(image_dir)
    if not json_path.is_file():
        raise DataError(f"Annotation file not found: {json_path}")
    if not image_dir.is_dir():
        raise DataError(f"Image directory not found: {image_dir}")
    with json_path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    records: list[VQARecord] = []
    missing: list[str] = []
    for i, item in enumerate(raw):
        try:
            name, question, answer = item["image_name"], item["question"], str(item["answer"])
        except KeyError as exc:
            raise DataError(f"{json_path}: item {i} lacks key {exc}") from exc
        path = image_dir / name
        if not path.is_file():
            missing.append(name)
            continue
        answer_type = str(item.get("answer_type") or _infer_answer_type(answer)).strip().upper()
        if answer_type not in {"OPEN", "CLOSED"}:
            raise DataError(f"{json_path}: item {i} has invalid answer_type '{answer_type}'")
        records.append(VQARecord(name, path, str(question).strip(), answer.strip(), answer_type))
    if missing:
        raise DataError(f"{len(missing)} image(s) listed in {json_path} are missing, e.g. {missing[:3]}")
    if not records:
        raise DataError(f"No records found in {json_path}")
    return records


def split_by_image(
    records: Sequence[VQARecord], val_fraction: float, seed: int
) -> tuple[list[VQARecord], list[VQARecord]]:
    """Split into train/validation so that no image appears in both.

    Splitting by *image* (not by question) matters because VQA-RAD has several questions per
    image: a question-level split would let the model see the validation image during training.
    """
    by_image: dict[str, list[VQARecord]] = defaultdict(list)
    for record in records:
        by_image[record.image_id].append(record)
    image_ids = sorted(by_image)
    random.Random(seed).shuffle(image_ids)
    n_val = max(1, round(len(image_ids) * val_fraction))
    val_ids = set(image_ids[:n_val])
    train = [r for r in records if r.image_id not in val_ids]
    val = [r for r in records if r.image_id in val_ids]
    if not train or not val:
        raise DataError("Split produced an empty train or validation set")
    return train, val


def check_leakage(
    train: Sequence[VQARecord], val: Sequence[VQARecord], test: Sequence[VQARecord]
) -> dict[str, int]:
    """Verify the validation set is independent of training and report test overlap.

    Raises ``DataError`` if a training image is also in validation. Train/test overlap is only
    *reported*: the official VQA-RAD split is question-level, so some test images also appear
    in the training set. This is a property of the benchmark, but it is logged for transparency.
    """
    train_images = {r.image_id for r in train}
    val_images = {r.image_id for r in val}
    test_images = {r.image_id for r in test}
    if train_images & val_images:
        raise DataError(f"{len(train_images & val_images)} image(s) shared by train and validation")
    train_pairs = {(r.image_id, r.question.lower()) for r in train}
    report = {
        "train_images": len(train_images),
        "val_images": len(val_images),
        "test_images": len(test_images),
        "test_images_seen_in_train": len(test_images & train_images),
        "test_questions_identical_to_train": sum(
            (r.image_id, r.question.lower()) in train_pairs for r in test
        ),
    }
    logger.info("Leakage report: %s", report)
    return report


class VQADataset(Dataset):
    """Loads an image from disk and applies ``transform`` lazily."""

    def __init__(
        self, records: Sequence[VQARecord], transform: Callable[[Image.Image], torch.Tensor]
    ) -> None:
        self.records = list(records)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> VQASample:
        record = self.records[index]
        with Image.open(record.image_path) as image:
            tensor = self.transform(image)
        return VQASample(tensor, record.question, record.answer, record.answer_type)
