import pytest
import torch

from helpers import D_MODEL, N_IMAGE_TOKENS, TINY_CFG, make_batch, make_tiny_model
from medvqa.models.cross_attention import CoAttentionFusion
from medvqa.models.factory import build_fusion


def test_component_shapes():
    model, batch = make_tiny_model(), make_batch(3)
    model.eval()
    with torch.no_grad():
        image = model.vision(batch["pixel_values"])
        text = model.text(batch["question_ids"], batch["question_mask"])
        fused = model.fusion(text, batch["question_mask"], image)
    length = batch["question_ids"].shape[1]
    assert image.shape == (3, N_IMAGE_TOKENS, 32)  # CLS + patches are all kept
    assert text.shape == (3, length, 24)
    assert fused.embeds.shape == (3, length + N_IMAGE_TOKENS, D_MODEL)
    assert fused.attention_mask.shape == (3, length + N_IMAGE_TOKENS)
    assert fused.attention_mask[:, length:].all()  # image tokens are always attended
    assert torch.equal(fused.attention_mask[:, :length], batch["question_mask"])


def test_forward_loss_and_backward_reach_every_trainable_part():
    model, batch = make_tiny_model(), make_batch()
    model.configure_trainable(train_generator=True, vision_unfrozen_layers=1, text_unfrozen_layers=1)
    model.train()
    loss = model(**batch)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    fusion_grad = sum(p.grad.abs().sum() for p in model.fusion.parameters() if p.grad is not None)
    assert fusion_grad > 0
    assert model.generator.t5.lm_head.weight.grad is not None
    last_vit = model.vision.backbone.encoder.layer[-1]
    assert next(last_vit.parameters()).grad is not None
    assert model.vision.backbone.embeddings.cls_token.grad is None  # frozen


def test_fusion_receives_gradient_through_a_frozen_generator():
    """Proves the fused sequence really enters T5 (it is not a detached/serialised prompt)."""
    model, batch = make_tiny_model(), make_batch()
    model.configure_trainable(train_generator=False)
    model.train()
    model(**batch).backward()
    assert all(p.grad is None for p in model.generator.parameters())
    assert model.fusion.vision_proj[0].weight.grad.abs().sum() > 0
    assert model.fusion.text_proj[0].weight.grad.abs().sum() > 0


def test_prediction_depends_on_the_image():
    model, batch = make_tiny_model(), make_batch()
    model.eval()
    other = dict(batch, pixel_values=batch["pixel_values"] + 1.0)
    with torch.no_grad():
        assert not torch.allclose(model(**batch), model(**other))


def test_prediction_depends_on_the_question():
    model, batch = make_tiny_model(), make_batch()
    model.eval()
    other = dict(batch, question_ids=batch["question_ids"].flip(0))
    with torch.no_grad():
        assert not torch.allclose(model(**batch), model(**other))


def test_padding_does_not_leak_into_image_tokens():
    model, batch = make_tiny_model(), make_batch()
    model.eval()
    with torch.no_grad():
        image = model.vision(batch["pixel_values"])
        text = model.text(batch["question_ids"], batch["question_mask"])
        mask = batch["question_mask"]
        noisy = text.clone()
        noisy[mask == 0] += 100.0  # garbage at padded positions
        a = model.fusion(text, mask, image).embeds[:, mask.shape[1]:]
        b = model.fusion(noisy, mask, image).embeds[:, mask.shape[1]:]
    assert torch.allclose(a, b, atol=1e-5)


def test_generate_returns_token_ids_for_greedy_and_beam():
    model, batch = make_tiny_model(), make_batch()
    for beams in (1, 3):
        ids = model.generate(batch["pixel_values"], batch["question_ids"],
                             batch["question_mask"], num_beams=beams, max_new_tokens=6)
        assert ids.shape[0] == 3 and 1 <= ids.shape[1] <= 7 and ids.dtype == torch.long


def test_configure_trainable_counts_and_modes():
    model = make_tiny_model()
    model.configure_trainable(False)
    counts = model.count_parameters()
    assert counts["vision"]["trainable"] == 0 and counts["text"]["trainable"] == 0
    assert counts["generator"]["trainable"] == 0 and counts["fusion"]["trainable"] > 0
    model.train()
    assert not model.vision.training and not model.text.training  # frozen encoders -> eval
    assert model.generator.training  # frozen generator keeps dropout (gradients still flow)
    model.configure_trainable(True, vision_unfrozen_layers=2, text_unfrozen_layers=1)
    model.train()
    assert model.vision.training and model.text.training
    counts = model.count_parameters()
    assert 0 < counts["text"]["trainable"] < counts["text"]["total"]
    with pytest.raises(ValueError):
        model.configure_trainable(True, vision_unfrozen_layers=99)


def test_dimension_mismatch_is_handled_or_rejected():
    model = make_tiny_model(fusion_dim=16)  # fusion_dim != d_model -> projection is inserted
    assert isinstance(model.fusion.out_proj, torch.nn.Linear)
    model.eval()
    batch = make_batch()
    with torch.no_grad():
        assert torch.isfinite(model(**batch))
    wrong = CoAttentionFusion(32, 24, 32, generator_dim=48, heads=4)
    with pytest.raises(ValueError, match="d_model"):
        type(model)(model.vision, model.text, wrong, model.generator)


def test_build_fusion_follows_config():
    fusion = build_fusion(TINY_CFG, 32, 24, 32)
    assert len(fusion.blocks) == TINY_CFG.fusion_layers


def test_gradient_checkpointing_runs():
    model, batch = make_tiny_model(), make_batch()
    model.enable_gradient_checkpointing()
    model.configure_trainable(True, 1, 1)
    model.train()
    loss = model(**batch)
    loss.backward()
    assert torch.isfinite(loss)
