"""Evaluation of a trained checkpoint on the validation or test split."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from medvqa.evaluation.metrics import compute_metrics, format_report
from medvqa.models.multimodal_model import MultimodalVQA

logger = logging.getLogger(__name__)


@torch.no_grad()
def generate_predictions(
    model: MultimodalVQA,
    loader: Iterable[dict[str, Any]],
    answer_tokenizer: Any,
    device: torch.device,
    num_beams: int = 1,
    max_new_tokens: int = 32,
    show_progress: bool = False,
) -> list[dict[str, Any]]:
    """Run generation over a loader and return one dict per question."""
    model.eval()
    rows: list[dict[str, Any]] = []
    for batch in tqdm(loader, disable=not show_progress, desc="generate"):
        ids = model.generate(
            batch["pixel_values"].to(device),
            batch["question_ids"].to(device),
            batch["question_mask"].to(device),
            num_beams=num_beams,
            max_new_tokens=max_new_tokens,
        )
        texts = answer_tokenizer.batch_decode(ids, skip_special_tokens=True)
        for q, gold, kind, pred in zip(
            batch["questions"], batch["answers"], batch["answer_types"], texts, strict=True
        ):
            rows.append(
                {"question": q, "answer": gold, "answer_type": kind, "prediction": pred.strip()}
            )
    return rows


def evaluate_loader(
    model: MultimodalVQA,
    loader: DataLoader,
    answer_tokenizer: Any,
    device: torch.device,
    num_beams: int = 1,
    max_new_tokens: int = 32,
    show_progress: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = generate_predictions(
        model, loader, answer_tokenizer, device, num_beams, max_new_tokens, show_progress
    )
    metrics = compute_metrics(
        [r["prediction"] for r in rows],
        [r["answer"] for r in rows],
        [r["answer_type"] for r in rows],
    )
    return metrics, rows


def save_evaluation(
    out_dir: Path, metrics: dict[str, Any], rows: list[dict[str, Any]], max_errors: int = 50
) -> None:
    """Write metrics.json, predictions.jsonl and a sample of misclassified questions."""
    from medvqa.evaluation.metrics import exact_match

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    errors = [r for r in rows if not exact_match(r["prediction"], r["answer"])][:max_errors]
    (out_dir / "error_examples.json").write_text(
        json.dumps(errors, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> None:
    from medvqa.config import load_config
    from medvqa.data.datamodule import build_splits, make_loader
    from medvqa.data.preprocessing import VQACollator
    from medvqa.models.factory import build_image_transform, build_model, build_tokenizers
    from medvqa.training.checkpoint import load_checkpoint
    from medvqa.utils.logging import setup_logging
    from medvqa.utils.seed import seed_everything

    parser = argparse.ArgumentParser(description="Evaluate a Med-VQA checkpoint.")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--config-dir", default="configs", type=Path)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--num-beams", type=int, default=None)
    args = parser.parse_args(argv)

    setup_logging()
    cfg = load_config(args.config_dir)
    seed_everything(cfg.train.seed, cfg.train.deterministic)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(cfg.model)
    load_checkpoint(args.checkpoint, model, cfg.model)
    model.to(device)
    model.use_amp = cfg.train.amp
    tokenizers = build_tokenizers(cfg.model)
    transform = build_image_transform(cfg.model)
    collator = VQACollator(
        tokenizers.question, tokenizers.answer, cfg.model.max_question_length,
        cfg.model.max_answer_length,
    )
    splits = build_splits(cfg.data)
    records = splits.test if args.split == "test" else splits.val
    loader = make_loader(records, transform, collator, cfg.train.eval_batch_size, False,
                         cfg.train.num_workers, cfg.train.seed)
    beams = args.num_beams or cfg.train.test_num_beams
    metrics, rows = evaluate_loader(model, loader, tokenizers.answer, device, beams,
                                    cfg.train.max_new_tokens, show_progress=True)
    print(format_report(metrics))
    out_dir = args.out_dir or Path(cfg.train.output_dir) / f"eval_{args.split}"
    save_evaluation(out_dir, metrics, rows)
    logger.info("Saved evaluation to %s", out_dir)


if __name__ == "__main__":
    main()
