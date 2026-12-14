# Model architecture

**ViT-Large + BlueBERT + bidirectional cross-attention + T5-Large.** The model reads a medical
image and a free-text question and *generates* the answer. Every box below is a class in
`src/medvqa/models/`; the dimensions are those of the shipped configuration (`configs/model.yaml`)
and were checked by `tests/test_pretrained.py::test_real_size_architecture` (official model
configurations, random weights).

```mermaid
flowchart TB
    subgraph V["Vision branch"]
        IMG["Medical image<br/>any size, RGB or greyscale"] --> PRE["ImageTransform<br/>RGB · bicubic resize 224×224 · normalise (x − 0.5) / 0.5"]
        PRE --> VIT["VisionEncoder<br/>ViT-Large/16 · 24 layers · hidden 1024"]
        VIT --> VE["Visual embeddings<br/>[B, 197, 1024]<br/>CLS + 14×14 patches"]
    end
    subgraph T["Text branch"]
        Q["Medical question"] --> TOK["BlueBERT WordPiece tokenizer<br/>[CLS] … [SEP], ≤ 32 tokens + attention mask"]
        TOK --> BERT["TextEncoder<br/>BlueBERT-base · 12 layers · hidden 768"]
        BERT --> TE["Text embeddings<br/>[B, L, 768]"]
    end
    VE --> PV["Linear 1024→1024 + LayerNorm"]
    TE --> PT["Linear 768→1024 + LayerNorm"]
    PV --> CA
    PT --> CA
    subgraph CA["CoAttentionFusion · 2 × CoAttentionBlock · 8 heads"]
        direction LR
        T2I["text → image attention<br/>Q = text · K, V = image"]
        I2T["image → text attention<br/>Q = image · K, V = text (padding masked)"]
    end
    CA --> SEQ["Multimodal fused sequence<br/>[B, L + 197, 1024] + mask [B, L + 197]"]
    SEQ -- "inputs_embeds" --> ENC["T5-Large encoder<br/>24 layers · d_model 1024"]
    ENC --> DEC["T5-Large decoder<br/>24 layers · autoregressive"]
    DEC --> ANS["Generated answer<br/>e.g. “yes”, “left lower lobe”"]
```

`B` is the batch size and `L` the length of the longest tokenised question in the batch
(at most 32). `197 = 1 + (224 / 16)²`.

## A. Visual encoder: ViT-Large (`vision_encoder.py`)

**Role.** A Vision Transformer cuts the image into 16 × 16 pixel patches, embeds each patch as a
vector, and lets every patch attend to every other patch through 24 self-attention layers. Unlike a
convolutional network, whose receptive field grows slowly, each layer can relate distant regions
(for example both lungs, or a lesion and the organ around it), which is useful for questions about
position, laterality or comparison.

**Preprocessing** (`ImageTransform` in `data/preprocessing.py`):

1. convert to RGB (greyscale radiographs are replicated over three channels);
2. resize to 224 × 224 with bicubic interpolation;
3. scale pixel values to [0, 1] and normalise with `mean = std = (0.5, 0.5, 0.5)`, the statistics
   published in the checkpoint's `preprocessor_config.json` (`factory.build_image_transform` reads
   them from the Hub instead of hard-coding them).

No random flip or rotation is applied: mirroring a radiograph swaps left and right and changes the
correct answer to many questions.

**Feature extraction.** `VisionEncoder.forward` returns the full `last_hidden_state` of
`google/vit-large-patch16-224`: one `[CLS]` token plus 196 patch tokens, each of dimension 1024,
i.e. `[B, 197, 1024]`. Keeping the patch tokens, rather than only the pooled `[CLS]` vector, lets the
fusion attend to specific regions of the image.

**Why pretrained.** VQA-RAD has about 300 images. Learning visual features from scratch on so little
data is not realistic; a backbone pretrained on ImageNet-21k (14 M images) already encodes edges,
textures, shapes and spatial layout. Its weights come from natural images, not medical ones, which
is a known limitation (see the roadmap). `configure_trainable(n)` freezes the backbone and can
unfreeze only its last `n` blocks for fine-tuning.

## B. Text encoder: BlueBERT (`text_encoder.py`)

**Why BlueBERT.** `bionlp/bluebert_pubmed_mimic_uncased_L-12_H-768_A-12` is BERT-base further
pre-trained on PubMed abstracts and MIMIC-III clinical notes (Peng et al., 2019). Radiology questions
use clinical vocabulary ("effusion", "hilar", "hyperdense", "axial plane"); a model that has read
clinical text represents those words and their context better than a general-domain BERT.

**Tokenisation.** The question is lower-cased and split into WordPiece sub-words (vocabulary of
30,522 tokens), wrapped as `[CLS] question [SEP]`, truncated to 32 tokens and padded to the longest
question of the batch. The collator (`VQACollator`) returns `question_ids` `[B, L]` and
`question_mask` `[B, L]`.

**Contextual representations.** BERT adds token, position and segment embeddings, then runs 12
self-attention layers. Each output vector depends on the whole question, so "left" in "Is the left
lung clear?" is encoded differently from "left" in "What is left of the heart?". `TextEncoder`
returns all token states, `[B, L, 768]`.

**Attention mask.** The mask has 1 on real tokens and 0 on padding. Inside BlueBERT it prevents
attention to padding; it is then reused by the fusion (as a key-padding mask) and passed on to T5, so
padding never influences the answer. `test_padding_does_not_leak_into_image_tokens` checks this.

## C. Multimodal fusion: bidirectional cross-attention (`cross_attention.py`)

**Projection.** Both streams are mapped to a common width `D = 1024` with a linear layer followed by
LayerNorm: image `[B, 197, 1024] → [B, 197, 1024]`, text `[B, L, 768] → [B, L, 1024]`.

**One `CoAttentionBlock`** (ViLBERT-style co-attention) performs, from the same input states:

| Direction | Queries | Keys / values | Output | What it learns |
|---|---|---|---|---|
| text → image | question tokens | image tokens | `[B, L, 1024]` | which image regions answer each word ("fracture" → bone patches) |
| image → text | image tokens | question tokens (padding masked) | `[B, 197, 1024]` | which words each region is relevant to |

Each stream then gets a residual connection and LayerNorm, a feed-forward network
(1024 → 2048 → 1024, GELU, dropout 0.1), and a second residual connection and LayerNorm. Attention
uses 8 heads of dimension 128.

**Two blocks.** The block is applied twice (`fusion_layers: 2`), so the second round of attention
works on representations that are already conditioned on the other modality.

**Fused sequence.** After the blocks, a learned modality embedding (index 0 for text, 1 for image)
is added to every token, and the two streams are concatenated along the sequence axis:

```
fused  = concat([text tokens  (L), image tokens (197)], dim=1)   -> [B, L + 197, 1024]
mask   = concat([question_mask (L), ones (197)],        dim=1)   -> [B, L + 197]
```

Because `D` equals T5-Large's `d_model` (1024), no further projection is needed
(`out_proj = Identity`); for other configurations a linear layer is inserted, and `MultimodalVQA`
refuses to assemble components whose widths do not match.

**Why cross-attention rather than concatenating two vectors.** Concatenating a pooled image vector and
a pooled question vector produces one fixed vector per sample: the model can only combine the two
*summaries*, and the question cannot select which part of the image matters. Cross-attention works at
the token level: every word weights every image patch according to their content, and the weights
change with each question. The same image can therefore yield different evidence for "Is there a
fracture?" and "Which plane is this?". It also keeps 197 + L tokens instead of one vector, so the
decoder still sees spatial detail. The cost is about 35.4 M extra parameters and quadratic attention
over the sequence.

## D. Answer generation: T5-Large (`text_generator.py`)

**Role.** `google-t5/t5-large` is an encoder-decoder Transformer (24 + 24 layers, `d_model` 1024,
737.7 M parameters) pre-trained as a text-to-text model. Here its encoder reads the fused multimodal
sequence and its decoder writes the answer, which allows both one-word closed answers and multi-word
open answers with one model.

**Passing the fused sequence with `inputs_embeds`.** Normally T5 looks up token ids in its embedding
table. `AnswerGenerator` instead calls `t5(inputs_embeds=fused, attention_mask=mask, ...)`: the
embedding lookup is skipped and the continuous fused vectors enter the first encoder layer directly,
with T5's relative position bias applied over the `L + 197` positions.

**Decoding.**

* Training: teacher forcing. The answer is tokenised with T5's SentencePiece tokenizer (≤ 32 tokens),
  padding positions are set to `-100`, and T5 returns the token-level cross-entropy loss.
* Inference: `generate` runs the decoder autoregressively from the start token, one token at a time,
  each step attending to the encoder output, until the end token or 32 new tokens. The demo and the
  final evaluation use beam search with 4 beams; validation during training uses greedy decoding.
  Tokens are decoded back to text with special tokens removed.

**Why not convert embeddings into a text prompt.** The original notebook wrote the first 30 values of a
pooled vector as decimal numbers in the prompt (`"question: … context: 0.1234 -0.5678 …"`). T5 then
tokenises those numbers as ordinary text: most of the vector is dropped, the values are rounded, and
the model has no reason to read digits as features. The numbers were also computed under
`.detach()`, so no gradient reached the fusion or the encoders. With `inputs_embeds`, the full
`[B, L + 197, 1024]` tensor is the encoder input, the graph is end-to-end differentiable, and
`test_fusion_receives_gradient_through_a_frozen_generator` verifies that the answer loss produces
gradients in the fusion layers.

## Inference pipeline, end to end

```mermaid
sequenceDiagram
    participant U as User / app
    participant P as Predictor
    participant M as MultimodalVQA
    participant T5 as T5-Large
    U->>P: answer(image, question)
    P->>P: validate inputs, ImageTransform → [1, 3, 224, 224]
    P->>P: BlueBERT tokenizer → ids, mask [1, L]
    P->>M: generate(pixel_values, ids, mask, num_beams=4)
    M->>M: ViT-Large → [1, 197, 1024]
    M->>M: BlueBERT → [1, L, 768]
    M->>M: CoAttentionFusion ×2 → [1, L + 197, 1024]
    M->>T5: generate(inputs_embeds, attention_mask)
    T5-->>M: answer token ids
    M-->>P: token ids
    P->>P: T5 tokenizer decode
    P-->>U: Prediction(answer, seconds, question_truncated)
```

On a GPU, the encoders and the fusion run under fp16 autocast and the fused sequence is cast back to
fp32 before T5, which overflows easily in fp16.

## Parameter budget

| Component | Parameters |
|---|---:|
| ViT-Large/16 | 303.3 M |
| BlueBERT-base | 108.9 M |
| Co-attention fusion (2 blocks) | 35.4 M |
| T5-Large | 737.7 M |
| **Total** | **≈ 1.19 B** |

Measured by `MultimodalVQA.count_parameters()` on the real-size architecture.
