import pytest
import torch
from PIL import Image

from helpers import TINY_CFG, CharTokenizer, make_tiny_model
from medvqa.data.preprocessing import ImageTransform
from medvqa.inference.predictor import InputError, Predictor


@pytest.fixture()
def predictor():
    tok = CharTokenizer()
    return Predictor(make_tiny_model(), tok, tok, ImageTransform(size=32), TINY_CFG,
                     torch.device("cpu"), num_beams=2, max_new_tokens=6)


def test_answer_returns_text_and_metadata(predictor):
    pred = predictor.answer(Image.new("L", (64, 48), 100), "Is this an MRI?")
    assert isinstance(pred.answer, str) and pred.seconds >= 0
    assert pred.question == "Is this an MRI?" and not pred.question_truncated


def test_answer_is_deterministic(predictor):
    img = Image.new("RGB", (40, 40), "gray")
    assert predictor.answer(img, "what organ").answer == predictor.answer(img, "what organ").answer


def test_invalid_inputs_are_rejected(predictor):
    with pytest.raises(InputError, match="empty"):
        predictor.answer(Image.new("RGB", (8, 8)), "   ")
    with pytest.raises(InputError, match="image"):
        predictor.answer("not an image", "is it normal")


def test_long_question_is_truncated(predictor):
    pred = predictor.answer(Image.new("RGB", (8, 8)), "a " * 400)
    assert pred.question_truncated and len(pred.question) <= 300


def test_description_names_the_components(predictor):
    assert predictor.description["generator"] == "tiny-t5"
    assert not predictor.model.training


def test_from_checkpoint_fails_fast_without_downloading_backbones(tmp_path):
    from medvqa.training.checkpoint import CheckpointError

    with pytest.raises(CheckpointError, match="not found"):
        Predictor.from_checkpoint(tmp_path / "missing.pt", config_dir="configs")
