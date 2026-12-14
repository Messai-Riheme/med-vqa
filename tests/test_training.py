import json

import pytest
import torch

from helpers import TINY_CFG, CharTokenizer, make_tiny_model, write_synthetic_dataset
from medvqa.config import DataConfig, PhaseConfig, TrainConfig
from medvqa.data.datamodule import build_splits, make_loader
from medvqa.data.preprocessing import ImageTransform, VQACollator
from medvqa.evaluation.evaluate import evaluate_loader, save_evaluation
from medvqa.training.checkpoint import load_checkpoint
from medvqa.training.trainer import Trainer
from medvqa.utils.seed import seed_everything


def _loaders(root, batch_size=8):
    splits = build_splits(DataConfig(root=str(root), val_fraction=0.2))
    tf = ImageTransform(size=32)
    col = VQACollator(CharTokenizer(), CharTokenizer(), 16, 8)
    return (
        make_loader(splits.train, tf, col, batch_size, True, 0, seed=0),
        make_loader(splits.val, tf, col, 8, False, 0, seed=0),
        make_loader(splits.test, tf, col, 8, False, 0, seed=0),
    )


def _train_cfg(tmp_path, **kw):
    phases = [
        PhaseConfig("warmup", 1, "adamw", lr_fusion=1e-3),
        PhaseConfig("gen", 2, "adafactor", lr_fusion=1e-3, lr_generator=1e-3, train_generator=True),
        PhaseConfig("enc", 1, "adamw", lr_fusion=1e-3, lr_generator=1e-3, lr_encoders=1e-4,
                    train_generator=True, vision_unfrozen_layers=1, text_unfrozen_layers=1),
    ]
    base = dict(output_dir=str(tmp_path / "run"), batch_size=8, grad_accum_steps=2, amp=True,
                gradient_checkpointing=False, num_workers=0, early_stopping_patience=5,
                phases=phases, warmup_ratio=0.1)
    base.update(kw)
    return TrainConfig(**base)


def test_end_to_end_training_selects_on_validation_and_evaluates_test(tmp_path):
    write_synthetic_dataset(tmp_path / "data")
    train, val, test = _loaders(tmp_path / "data")
    seed_everything(0)
    model = make_tiny_model()
    cfg = _train_cfg(tmp_path)
    trainer = Trainer(model, cfg, TINY_CFG, train, val, CharTokenizer(), torch.device("cpu"))
    best = trainer.fit()

    run = tmp_path / "run"
    assert best == run / "best.pt" and best.is_file()
    history = [json.loads(line) for line in (run / "history.jsonl").read_text().splitlines()]
    assert [h["phase"] for h in history] == ["warmup", "gen", "gen", "enc"]
    assert all(0.0 <= h["val"]["overall"]["exact_match"] <= 1.0 for h in history)
    # parameters trained in earlier phases stay in the checkpoint of later phases
    assert any(n.startswith("fusion.") for n in trainer.ever_trainable)
    assert any(n.startswith("generator.") for n in trainer.ever_trainable)

    fresh = make_tiny_model()
    load_checkpoint(best, fresh, TINY_CFG)
    metrics, rows = evaluate_loader(fresh, test, CharTokenizer(), torch.device("cpu"), 2, 6)
    assert metrics["overall"]["count"] == len(rows) == 9
    save_evaluation(tmp_path / "eval", metrics, rows)
    assert {"metrics.json", "predictions.jsonl", "error_examples.json"} <= {
        p.name for p in (tmp_path / "eval").iterdir()}


def test_loss_decreases_when_overfitting_a_tiny_dataset(tmp_path):
    write_synthetic_dataset(tmp_path / "data", n_images=4)
    train, val, _ = _loaders(tmp_path / "data", batch_size=12)
    seed_everything(0)
    model = make_tiny_model()
    cfg = _train_cfg(tmp_path, grad_accum_steps=1, early_stopping_patience=1000, phases=[
        PhaseConfig("gen", 25, "adamw", lr_fusion=3e-3, lr_generator=3e-3, train_generator=True)])
    Trainer(model, cfg, TINY_CFG, train, val, CharTokenizer(), torch.device("cpu")).fit()
    history = [json.loads(line)["train_loss"]
               for line in (tmp_path / "run" / "history.jsonl").read_text().splitlines()]
    assert history[-1] < 0.6 * history[0], history


def test_training_is_reproducible_with_a_fixed_seed(tmp_path):
    write_synthetic_dataset(tmp_path / "data")
    finals = []
    for run in ("a", "b"):
        seed_everything(7)
        train, val, _ = _loaders(tmp_path / "data")
        model = make_tiny_model(seed=7)
        cfg = _train_cfg(tmp_path, output_dir=str(tmp_path / run), phases=[
            PhaseConfig("gen", 2, "adamw", lr_fusion=1e-3, lr_generator=1e-3, train_generator=True)])
        Trainer(model, cfg, TINY_CFG, train, val, CharTokenizer(), torch.device("cpu")).fit()
        finals.append({k: v.clone() for k, v in model.state_dict().items()})
    assert all(torch.equal(finals[0][k], finals[1][k]) for k in finals[0])


def test_non_finite_loss_aborts(tmp_path):
    write_synthetic_dataset(tmp_path / "data")
    train, val, _ = _loaders(tmp_path / "data")
    model = make_tiny_model()
    cfg = _train_cfg(tmp_path, phases=[PhaseConfig("gen", 1, "adamw", lr_fusion=1e-3)])
    with torch.no_grad():
        model.fusion.vision_proj[0].weight.fill_(float("nan"))
    trainer = Trainer(model, cfg, TINY_CFG, train, val, CharTokenizer(), torch.device("cpu"))
    with pytest.raises(FloatingPointError):
        trainer.fit()


def test_trainer_has_no_access_to_test_data():
    import inspect
    params = inspect.signature(Trainer.__init__).parameters
    assert "test_loader" not in params and "val_loader" in params
