# Methodology

This page describes the training and evaluation methodology of the **organized implementation**. The
protocol of the original PFE experiments (Google Colab, no validation set, separate overall and
open-ended models, closed-question classifiers) and their results are described in
[results.md](results.md).

## Task formulation

Med-VQA is cast as **conditional text generation**: given an image and a question, the model
generates the answer string. One model handles both closed (yes/no) and open-ended questions; the
answer type is *not* given to the model and is only used to report separate metrics.

## Data

* **VQA-RAD** (Lau et al., 2018): radiology images with clinician-written questions. The official
  split has 3,064 training and 451 test question-answer pairs (179 open, 272 closed).
* **Path-VQA** (He et al., 2020): pathology images with questions generated from textbooks. The
  same code path applies; it is selected through `configs/dataset.yaml`.
* Datasets are **not** redistributed; `scripts/prepare_data.py` converts the public Hugging Face
  copies to the layout expected by `medvqa.data` (see the README).

### Splits and leakage prevention

| Split | Source | Used for |
|---|---|---|
| train | training file minus validation images | gradient updates |
| validation | `val_fraction` (10 %) of the training **images**, drawn with `split_seed` | early stopping, checkpoint selection, hyper-parameter choices |
| test | official test file | one final evaluation after model selection |

* The validation split is made **by image**: VQA-RAD has several questions per image, and a
  question-level split would put the same image in training and validation.
  `check_leakage` raises if a training image is also in validation.
* The test set is never read by `Trainer` (it receives only a training and a validation loader).
* The official VQA-RAD split is question-level, so some test images also occur in the training set.
  This is a property of the benchmark; `check_leakage` logs the exact numbers
  (`test_images_seen_in_train`, `test_questions_identical_to_train`) and results must be read with
  that in mind. Published numbers on VQA-RAD share this caveat.

## Training procedure

Training is organised in **phases** (`configs/training.yaml`). The fusion module is trained from
scratch in every phase; pretrained components are unfrozen progressively.

| Phase | Trainable | Optimiser | Rationale |
|---|---|---|---|
| `fusion_warmup` | fusion only | AdamW | the fusion is randomly initialised; training it first avoids sending random gradients into pretrained weights |
| `generator_finetune` | fusion + T5 | Adafactor | adapt T5 to read fused embeddings and to emit short medical answers |
| `encoder_finetune` | + last 4 ViT blocks, last 4 BlueBERT layers | Adafactor | adapt high-level visual/text features with a small learning rate (1e-5) |

Other choices, and why:

* **Effective batch 32** (`batch_size 8 × grad_accum_steps 4`): fits in 16 GB while keeping
  gradient noise low on a small dataset.
* **Mixed precision**: ViT, BlueBERT and the fusion run in fp16 autocast; T5 runs in fp32 because
  T5 is prone to overflow in fp16 (a T4 has no bf16 support). A `GradScaler` handles fp16 gradients.
* **Gradient checkpointing** on all three backbones trades ~30 % speed for a large memory saving.
* **Adafactor** keeps optimiser state factored (much smaller than AdamW's two fp32 moments per
  parameter), which is what makes full T5-Large fine-tuning feasible on a 16 GB GPU.
* **Linear warm-up (10 %) then linear decay** per phase; **weight decay 0.01** except on
  biases/norms/embeddings; **gradient clipping 1.0**.
* **Early stopping** (patience 4 epochs) per phase, on validation exact match. The best checkpoint
  of each phase is restored at the end of the phase; the best over all phases is `best.pt`.
* **Seeds**: `seed_everything` seeds Python, NumPy and PyTorch; data-loader shuffling uses a seeded
  generator. `deterministic: true` additionally enables deterministic kernels (slower). GPU runs are
  not guaranteed to be bit-identical across hardware or library versions.

These hyper-parameters are **initial, untuned defaults**: no sweep has been run. Candidate
experiments, in the order we would try them, are listed in [results.md](results.md).

## Generation

* Validation during training: greedy decoding (`val_num_beams: 1`) for speed.
* Final test evaluation and the demo: beam search with 4 beams (`test_num_beams`), at most 32 new
  tokens. Beam search is deterministic.
* Answers are free text, so closed questions can in principle produce something other than
  yes/no; this is reported as the `other` row of the closed confusion matrix.

## Evaluation

All text metrics use **normalised answers**: lower-case, punctuation removed, articles
(`a`, `an`, `the`) removed, whitespace collapsed. Results are reported for `overall`, `open` and
`closed` questions.

| Metric | Definition |
|---|---|
| Exact match (accuracy) | 1 if the normalised prediction equals the normalised reference |
| Token precision / recall / F1 | multiset overlap of normalised tokens (SQuAD-style), averaged over questions |
| BLEU-1 / BLEU-4 | sentence BLEU, one reference, NLTK smoothing method 1, averaged over questions |
| ROUGE-L | F-measure of the longest common subsequence of normalised tokens, no stemming |
| METEOR | NLTK METEOR on normalised tokens; reported as `n/a` if the WordNet corpus is not installed |
| Closed confusion matrix | reference vs prediction over `{yes, no, other}` |

Notes for correct interpretation:

* Exact match is strict for open questions ("left lung" ≠ "left lower lung") and is the primary
  selection metric because it is the one reported in the Med-VQA literature. Token F1 and ROUGE-L
  give partial credit.
* Sentence-level BLEU on one- or two-word answers is noisy; treat it as a secondary indicator.
* Metrics are averaged over questions, so images with many questions weigh more.

## Comparison with the original experiments

| Aspect | Original notebook | This repository |
|---|---|---|
| Validation set | none | image-level split from the training set |
| Checkpoint selection | best **test** accuracy each epoch | best **validation** exact match |
| Fusion → T5 | 30 decimals of a pooled vector pasted in the prompt | fused token sequence as `inputs_embeds` |
| Image normalisation | CLIP mean/std | ViT mean/std read from the checkpoint |
| Fusion gradients | detached | end-to-end |
| Seeds | none | all RNGs + loader generator |
| Metrics | exact match, BLEU, ROUGE-L, Jaccard, F1 | adds precision/recall, BLEU-1, METEOR, per-type split, confusion matrix |
