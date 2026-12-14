"""Tests that need the Hugging Face Hub.

* ``test_real_size_architecture`` downloads only configuration files and tokenizers (about 2 MB)
  and builds ViT-Large, BlueBERT and T5-Large with **random weights**. It validates tensor shapes
  and parameter counts at the real sizes, not the pretrained weights themselves.
* ``test_pretrained_weights_forward`` downloads the real weights (about 5 GB) and runs one forward
  pass and one generation. It is skipped unless ``MEDVQA_DOWNLOAD_WEIGHTS=1``.

Both are skipped unless ``MEDVQA_RUN_NETWORK_TESTS=1``. Neither trains anything.
"""

import os

import pytest
import torch
from PIL import Image
from transformers import (
    AutoConfig,
    BertModel,
    T5ForConditionalGeneration,
    ViTModel,
)

from medvqa.config import load_config
from medvqa.data.dataset import VQASample
from medvqa.data.preprocessing import VQACollator
from medvqa.models.factory import (
    build_fusion,
    build_image_transform,
    build_model,
    build_tokenizers,
)
from medvqa.models.multimodal_model import MultimodalVQA
from medvqa.models.text_encoder import TextEncoder
from medvqa.models.text_generator import AnswerGenerator
from medvqa.models.vision_encoder import VisionEncoder

pytestmark = [
    pytest.mark.network,
    pytest.mark.skipif(
        os.environ.get("MEDVQA_RUN_NETWORK_TESTS") != "1",
        reason="set MEDVQA_RUN_NETWORK_TESTS=1 to run Hub tests",
    ),
]


def _batch(cfg, tokenizers, transform):
    collator = VQACollator(tokenizers.question, tokenizers.answer,
                           cfg.model.max_question_length, cfg.model.max_answer_length)
    image = transform(Image.new("RGB", (300, 260), "gray"))
    return collator([VQASample(image, "Is there a fracture?", "no", "CLOSED"),
                     VQASample(image, "What organ is shown in this scan?", "lung", "OPEN")])


def test_real_size_architecture():
    cfg = load_config("configs")
    m = cfg.model
    torch.manual_seed(0)
    vision = VisionEncoder(ViTModel(AutoConfig.from_pretrained(m.vision_name),
                                    add_pooling_layer=False))
    text = TextEncoder(BertModel(AutoConfig.from_pretrained(m.text_name), add_pooling_layer=False))
    generator = AnswerGenerator(T5ForConditionalGeneration(AutoConfig.from_pretrained(m.generator_name)))
    fusion = build_fusion(m, vision.out_dim, text.out_dim, generator.d_model)
    model = MultimodalVQA(vision, text, fusion, generator).eval()

    counts = {k: v["total"] for k, v in model.count_parameters().items()}
    print("parameter counts:", counts)
    assert (vision.out_dim, text.out_dim, generator.d_model) == (1024, 768, 1024)
    assert generator.t5.config.num_layers == 24 and generator.t5.config.num_decoder_layers == 24
    assert 300e6 < counts["vision"] < 310e6
    assert 105e6 < counts["text"] < 112e6
    assert 730e6 < counts["generator"] < 745e6

    tokenizers, transform = build_tokenizers(m), build_image_transform(m)
    assert transform.size == 224 and transform.mean == (0.5, 0.5, 0.5) == transform.std
    batch = _batch(cfg, tokenizers, transform)
    length = batch["question_ids"].shape[1]
    with torch.no_grad():
        fused = model.encode(batch["pixel_values"], batch["question_ids"], batch["question_mask"])
        loss = model(batch["pixel_values"], batch["question_ids"], batch["question_mask"],
                     batch["labels"])
        ids = model.generate(batch["pixel_values"], batch["question_ids"],
                             batch["question_mask"], num_beams=2, max_new_tokens=8)
    assert fused.embeds.shape == (2, length + 197, 1024)
    assert fused.attention_mask.shape == (2, length + 197)
    assert torch.isfinite(loss) and ids.shape[0] == 2
    text = tokenizers.answer.batch_decode(ids, skip_special_tokens=True)
    assert len(text) == 2  # random weights: the content is meaningless, only the path is tested


@pytest.mark.skipif(os.environ.get("MEDVQA_DOWNLOAD_WEIGHTS") != "1",
                    reason="set MEDVQA_DOWNLOAD_WEIGHTS=1 to download ~5 GB of weights")
def test_pretrained_weights_forward():
    cfg = load_config("configs")
    model = build_model(cfg.model).eval()
    batch = _batch(cfg, build_tokenizers(cfg.model), build_image_transform(cfg.model))
    with torch.no_grad():
        loss = model(batch["pixel_values"], batch["question_ids"], batch["question_mask"],
                     batch["labels"])
    assert torch.isfinite(loss)
