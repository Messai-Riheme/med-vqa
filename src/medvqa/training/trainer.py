"""Multi-phase trainer with validation-based model selection."""

from __future__ import annotations

import json
import logging
import math
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_scheduler
from transformers.optimization import Adafactor

from medvqa.config import ModelConfig, PhaseConfig, TrainConfig
from medvqa.evaluation.evaluate import evaluate_loader
from medvqa.models.multimodal_model import MultimodalVQA
from medvqa.training.checkpoint import load_checkpoint, save_checkpoint

logger = logging.getLogger(__name__)

_NO_DECAY = ("bias", "LayerNorm.weight", "layer_norm.weight", "norm", "embedding")


class Trainer:
    """Trains ``MultimodalVQA`` through the phases of ``TrainConfig.phases``.

    Model selection uses the **validation** split only: ``test`` is never touched here. The best
    checkpoint of each phase is restored at the end of the phase, and the best over all phases is
    stored in ``<output_dir>/best.pt``.
    """

    def __init__(
        self,
        model: MultimodalVQA,
        train_cfg: TrainConfig,
        model_cfg: ModelConfig,
        train_loader: DataLoader,
        val_loader: DataLoader,
        answer_tokenizer: Any,
        device: torch.device,
    ) -> None:
        self.model = model.to(device)
        self.cfg = train_cfg
        self.model_cfg = model_cfg
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.answer_tokenizer = answer_tokenizer
        self.device = device
        self.output_dir = Path(train_cfg.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.model.use_amp = train_cfg.amp and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.model.use_amp)
        self.ever_trainable: set[str] = set()
        self.best_score = -math.inf
        if train_cfg.gradient_checkpointing:
            self.model.enable_gradient_checkpointing()

    # ------------------------------------------------------------------ optimiser
    def _param_groups(self, phase: PhaseConfig) -> list[dict[str, Any]]:
        components = {
            "fusion": (self.model.fusion, phase.lr_fusion),
            "generator": (self.model.generator, phase.lr_generator),
            "vision": (self.model.vision, phase.lr_encoders),
            "text": (self.model.text, phase.lr_encoders),
        }
        groups: list[dict[str, Any]] = []
        for _, (module, lr) in components.items():
            for decay in (True, False):
                params = [
                    p
                    for n, p in module.named_parameters()
                    if p.requires_grad and (not any(k in n for k in _NO_DECAY)) == decay
                ]
                if params:
                    groups.append(
                        {"params": params, "lr": lr,
                         "weight_decay": self.cfg.weight_decay if decay else 0.0}
                    )
        if not groups:
            raise RuntimeError(f"Phase '{phase.name}' has no trainable parameters")
        return groups

    def _optimizer(self, phase: PhaseConfig) -> torch.optim.Optimizer:
        groups = self._param_groups(phase)
        if phase.optimizer == "adafactor":
            return Adafactor(groups, scale_parameter=False, relative_step=False, warmup_init=False)
        return torch.optim.AdamW(groups)

    # ---------------------------------------------------------------------- loop
    def _to_device(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        return {
            k: batch[k].to(self.device, non_blocking=True)
            for k in ("pixel_values", "question_ids", "question_mask", "labels")
        }

    def _train_epoch(
        self, optimizer: torch.optim.Optimizer, scheduler: Any, label: str
    ) -> float:
        self.model.train()
        accum = self.cfg.grad_accum_steps
        total_loss, n_batches = 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        n = len(self.train_loader)
        for i, batch in enumerate(tqdm(self.train_loader, desc=label, leave=False), start=1):
            loss = self.model(**self._to_device(batch))
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite loss ({loss.item()}) at batch {i}. Lower the learning rate or "
                    "disable amp."
                )
            self.scaler.scale(loss / accum).backward()
            total_loss += loss.item()
            n_batches += 1
            if i % accum == 0 or i == n:
                self.scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                self.scaler.step(optimizer)
                self.scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        return total_loss / max(n_batches, 1)

    def _validate(self) -> dict[str, Any]:
        metrics, _ = evaluate_loader(
            self.model, self.val_loader, self.answer_tokenizer, self.device,
            num_beams=self.cfg.val_num_beams, max_new_tokens=self.cfg.max_new_tokens,
        )
        return metrics

    def _log(self, record: dict[str, Any]) -> None:
        with (self.output_dir / "history.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

    def _run_phase(self, index: int, phase: PhaseConfig) -> None:
        self.model.configure_trainable(
            phase.train_generator, phase.vision_unfrozen_layers, phase.text_unfrozen_layers
        )
        self.ever_trainable |= {n for n, p in self.model.named_parameters() if p.requires_grad}
        counts = self.model.count_parameters()
        logger.info("Phase %d '%s' trainable parameters: %s", index, phase.name,
                    {k: v["trainable"] for k, v in counts.items()})
        optimizer = self._optimizer(phase)
        steps_per_epoch = math.ceil(len(self.train_loader) / self.cfg.grad_accum_steps)
        total_steps = steps_per_epoch * phase.epochs
        scheduler = get_scheduler(
            self.cfg.scheduler, optimizer,
            num_warmup_steps=int(self.cfg.warmup_ratio * total_steps),
            num_training_steps=total_steps,
        )
        phase_path = self.output_dir / f"phase{index}_{phase.name}_best.pt"
        phase_best, patience = -math.inf, 0
        for epoch in range(1, phase.epochs + 1):
            start = time.time()
            loss = self._train_epoch(optimizer, scheduler, f"{phase.name} {epoch}/{phase.epochs}")
            metrics = self._validate()
            score = metrics["overall"][self.cfg.selection_metric]
            logger.info("[%s] epoch %d loss=%.4f val %s=%.4f", phase.name, epoch, loss,
                        self.cfg.selection_metric, score)
            self._log({"phase": phase.name, "epoch": epoch, "train_loss": loss,
                       "val": {k: metrics[k] for k in ("overall", "open", "closed")},
                       "seconds": round(time.time() - start, 1)})
            if score > phase_best:
                phase_best, patience = score, 0
                save_checkpoint(phase_path, self.model, self.ever_trainable, self.model_cfg,
                                extra={"phase": phase.name, "epoch": epoch, "val_score": score,
                                       "selection_metric": self.cfg.selection_metric})
            else:
                patience += 1
                if patience >= self.cfg.early_stopping_patience:
                    logger.info("Early stopping in phase '%s' at epoch %d", phase.name, epoch)
                    break
        load_checkpoint(phase_path, self.model, self.model_cfg)  # restore the phase-best weights
        if phase_best > self.best_score:
            self.best_score = phase_best
            shutil.copyfile(phase_path, self.output_dir / "best.pt")

    def fit(self) -> Path:
        """Run all phases and return the path of the best checkpoint (by validation score)."""
        for index, phase in enumerate(self.cfg.phases, start=1):
            self._run_phase(index, phase)
        best = self.output_dir / "best.pt"
        logger.info("Best validation %s = %.4f -> %s", self.cfg.selection_metric,
                    self.best_score, best)
        return best
