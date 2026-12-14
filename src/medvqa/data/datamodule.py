"""Builds train/validation/test data loaders with a leakage-safe split."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from medvqa.config import DataConfig
from medvqa.data.dataset import (
    VQADataset,
    VQARecord,
    check_leakage,
    load_records,
    split_by_image,
)
from medvqa.data.preprocessing import ImageTransform, VQACollator
from medvqa.utils.seed import worker_init_fn

logger = logging.getLogger(__name__)


@dataclass
class DataSplits:
    train: list[VQARecord]
    val: list[VQARecord]
    test: list[VQARecord]
    leakage_report: dict[str, int]


def build_splits(cfg: DataConfig) -> DataSplits:
    """Load the annotation files and produce train / validation / test records."""
    root = Path(cfg.root)
    image_dir = root / cfg.image_dir
    train_all = load_records(root / cfg.train_json, image_dir)
    test = load_records(root / cfg.test_json, image_dir)
    if cfg.val_json:
        train, val = train_all, load_records(root / cfg.val_json, image_dir)
    else:
        train, val = split_by_image(train_all, cfg.val_fraction, cfg.split_seed)
    report = check_leakage(train, val, test)
    logger.info("Split sizes: train=%d val=%d test=%d", len(train), len(val), len(test))
    return DataSplits(train, val, test, report)


def make_loader(
    records: list[VQARecord],
    transform: ImageTransform,
    collator: VQACollator,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        VQADataset(records, transform),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collator,
        worker_init_fn=worker_init_fn,
        generator=generator,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
