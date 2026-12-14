"""Command-line training entry point: ``python -m medvqa.training.train``."""

from __future__ import annotations

import argparse
import json
import logging
import platform
from pathlib import Path

import torch
import yaml

from medvqa.config import Config, load_config, to_dict
from medvqa.data.datamodule import build_splits, make_loader
from medvqa.data.preprocessing import VQACollator
from medvqa.models.factory import build_image_transform, build_model, build_tokenizers
from medvqa.training.trainer import Trainer
from medvqa.utils.logging import setup_logging
from medvqa.utils.seed import seed_everything

logger = logging.getLogger(__name__)


def write_run_info(cfg: Config, out_dir: Path) -> None:
    """Persist the exact configuration and software versions of the run."""
    import transformers

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(to_dict(cfg)), encoding="utf-8")
    info = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "python": platform.python_version(),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the Med-VQA model.")
    parser.add_argument("--config-dir", default="configs", type=Path)
    parser.add_argument("--output-dir", default=None, help="Overrides train.output_dir")
    args = parser.parse_args(argv)

    setup_logging()
    cfg = load_config(args.config_dir)
    if args.output_dir:
        cfg.train.output_dir = args.output_dir
    seed_everything(cfg.train.seed, cfg.train.deterministic)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        logger.warning("No GPU detected: training the full model on CPU is impractical.")
    write_run_info(cfg, Path(cfg.train.output_dir))

    splits = build_splits(cfg.data)
    tokenizers = build_tokenizers(cfg.model)
    transform = build_image_transform(cfg.model)
    collator = VQACollator(tokenizers.question, tokenizers.answer,
                           cfg.model.max_question_length, cfg.model.max_answer_length)
    train_loader = make_loader(splits.train, transform, collator, cfg.train.batch_size, True,
                               cfg.train.num_workers, cfg.train.seed)
    val_loader = make_loader(splits.val, transform, collator, cfg.train.eval_batch_size, False,
                             cfg.train.num_workers, cfg.train.seed)
    model = build_model(cfg.model)
    trainer = Trainer(model, cfg.train, cfg.model, train_loader, val_loader, tokenizers.answer,
                      device)
    best = trainer.fit()
    logger.info("Training finished. Evaluate once on the test split with:\n"
                "  medvqa-eval --checkpoint %s --split test", best)


if __name__ == "__main__":
    main()
