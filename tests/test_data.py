import json

import pytest
import torch
from PIL import Image

from helpers import CharTokenizer, write_synthetic_dataset
from medvqa.config import DataConfig
from medvqa.data.datamodule import build_splits, make_loader
from medvqa.data.dataset import (
    DataError,
    VQADataset,
    VQARecord,
    check_leakage,
    load_records,
    split_by_image,
)
from medvqa.data.preprocessing import ImageTransform, VQACollator, normalize_answer


def test_normalize_answer():
    assert normalize_answer("  The Lung.  ") == "lung"
    assert normalize_answer("Yes!") == normalize_answer("yes")
    assert normalize_answer("an  MRI") == "mri"


def test_image_transform_uses_vit_statistics():
    tf = ImageTransform(size=224)
    white, black = tf(Image.new("RGB", (50, 80), "white")), tf(Image.new("RGB", (50, 80), "black"))
    assert white.shape == (3, 224, 224)
    assert torch.allclose(white, torch.ones_like(white))  # (1 - 0.5) / 0.5
    assert torch.allclose(black, -torch.ones_like(black))
    gray = tf(Image.new("L", (10, 10), 128))  # greyscale input is converted to RGB
    assert gray.shape == (3, 224, 224)


def test_load_records_validates(tmp_path):
    write_synthetic_dataset(tmp_path)
    recs = load_records(tmp_path / "trainset.json", tmp_path / "images")
    assert len(recs) == 30 and {r.answer_type for r in recs} == {"OPEN", "CLOSED"}
    with pytest.raises(DataError, match="not found"):
        load_records(tmp_path / "nope.json", tmp_path / "images")
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"image_name": "ghost.jpg", "question": "q", "answer": "a"}]))
    with pytest.raises(DataError, match="missing"):
        load_records(bad, tmp_path / "images")
    bad.write_text(json.dumps([{"question": "q", "answer": "a"}]))
    with pytest.raises(DataError, match="image_name"):
        load_records(bad, tmp_path / "images")


def test_answer_type_inferred_when_absent(tmp_path):
    write_synthetic_dataset(tmp_path)
    items = [{"image_name": "tr0.jpg", "question": "q", "answer": "Yes"},
             {"image_name": "tr0.jpg", "question": "q2", "answer": "lung"}]
    (tmp_path / "x.json").write_text(json.dumps(items))
    recs = load_records(tmp_path / "x.json", tmp_path / "images")
    assert [r.answer_type for r in recs] == ["CLOSED", "OPEN"]


def test_split_by_image_has_no_leakage_and_is_deterministic(tmp_path):
    write_synthetic_dataset(tmp_path)
    recs = load_records(tmp_path / "trainset.json", tmp_path / "images")
    train, val = split_by_image(recs, 0.2, seed=1)
    assert {r.image_id for r in train}.isdisjoint({r.image_id for r in val})
    assert len(train) + len(val) == len(recs)
    assert len({r.image_id for r in val}) == 2
    train2, val2 = split_by_image(recs, 0.2, seed=1)
    assert val == val2 and train == train2
    assert split_by_image(recs, 0.2, seed=2)[1] != val


def test_check_leakage_detects_shared_image(tmp_path):
    write_synthetic_dataset(tmp_path)
    recs = load_records(tmp_path / "trainset.json", tmp_path / "images")
    with pytest.raises(DataError, match="shared"):
        check_leakage(recs, recs[:3], recs[:1])


def test_check_leakage_reports_test_overlap():
    def rec(img, q):
        return VQARecord(img, None, q, "a", "OPEN")
    report = check_leakage([rec("a", "q1"), rec("b", "q2")], [rec("c", "q3")],
                           [rec("a", "q1"), rec("z", "q9")])
    assert report["test_images_seen_in_train"] == 1
    assert report["test_questions_identical_to_train"] == 1


def test_collator_masks_padding_and_keeps_text(tmp_path):
    write_synthetic_dataset(tmp_path)
    recs = load_records(tmp_path / "trainset.json", tmp_path / "images")[:3]
    tf = ImageTransform(size=32)
    ds = VQADataset(recs, tf)
    batch = VQACollator(CharTokenizer(), CharTokenizer(), 16, 8)([ds[i] for i in range(3)])
    assert batch["pixel_values"].shape == (3, 3, 32, 32)
    assert batch["question_ids"].shape == batch["question_mask"].shape
    assert (batch["labels"][batch["labels"] != -100] >= 1).all()
    assert (batch["labels"] == -100).any()  # "lung" is longer than "no"/"yes"
    assert batch["answers"] == [r.answer for r in recs]


def test_build_splits_and_loader(tmp_path):
    write_synthetic_dataset(tmp_path)
    cfg = DataConfig(root=str(tmp_path), val_fraction=0.2)
    splits = build_splits(cfg)
    assert splits.leakage_report["test_images_seen_in_train"] == 0
    loader = make_loader(splits.train, ImageTransform(size=32),
                         VQACollator(CharTokenizer(), CharTokenizer(), 16, 8), 4, True, 0, seed=0)
    first = next(iter(loader))
    assert first["pixel_values"].shape[0] == 4
