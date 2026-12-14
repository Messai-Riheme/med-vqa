# Med-VQA: A Multimodal Deep Learning System for Medical Visual Question Answering

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.3-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Hugging Face Transformers](https://img.shields.io/badge/Transformers-4.x-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/docs/transformers)
[![Streamlit](https://img.shields.io/badge/demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](docs/app.md)
[![Lint: Ruff](https://img.shields.io/badge/lint-ruff-261230)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**ViT-Large + BlueBERT + Bidirectional Cross-Attention + T5-Large**

A research and engineering project in multimodal deep learning for Medical Visual Question
Answering (Med-VQA): given a radiology image and a clinical question in natural language, the model
**generates** the answer. A Vision Transformer encodes the image, a biomedical BERT encodes the
question, bidirectional cross-attention lets the two modalities interact token by token, and T5-Large
decodes the answer from the fused multimodal sequence.

During our final-year project we **trained and evaluated dozens of model configurations** in Google
Colab on VQA-RAD and Path-VQA (image encoders, biomedical text encoders, fusion strategies,
classification and generative decoders) and selected this architecture from those experiments. This
repository presents those results with their provenance, and an **organized PyTorch implementation**
of the retained model with a leakage-aware training and evaluation pipeline, a Streamlit demo and a
tested code base.

**Authors:** Rihem Messai and Sahar Bahloul. Final-year project (PFE), ISIMS Sfax, University of
Sfax, 2025.

> [!IMPORTANT]
> **Research prototype, not a medical device.** It must not be used for diagnosis or any clinical
> decision.

**Highlights**

* Retained model (ViT-Large + BlueBERT + co-attention + T5-Large): **60.75 % overall accuracy** on
  VQA-RAD in our PFE runs (verified in the notebook outputs), and **57.43 % open-ended accuracy**
  reported in the PFE report (not found in the accessible notebook outputs).
* Closed-question classifier: **75.7 % accuracy** on VQA-RAD closed questions.
* Systematic comparison of text encoders, image encoders, decoders and fine-tuning strategies.
* Organized, tested PyTorch re-implementation with end-to-end fusion through `inputs_embeds`.

See [Experimental results](#experimental-results-and-model-evaluation) for the protocol, the source of
every number and the limitations. The trained PFE weights are not distributed.

---

## Contents

[Motivation](#motivation) ·
[Medical VQA](#what-is-medical-visual-question-answering) ·
[Objectives](#objectives) ·
[Project overview](#project-overview) ·
[Architecture](#architecture) ·
[Technologies](#technologies) ·
[Datasets](#datasets) ·
[Preprocessing](#data-preprocessing) ·
[Training](#training-methodology) ·
[Evaluation](#evaluation-methodology) ·
[Experimental results](#experimental-results-and-model-evaluation) ·
[Code](#source-code-organisation) ·
[Software tests](#software-testing) ·
[Installation](#installation) ·
[Inference](#inference) ·
[Streamlit app](#streamlit-application) ·
[Deployment](#deployment) ·
[Limitations](#limitations-and-future-work) ·
[References](#references-and-licences)

## Motivation

Reading medical images takes time and expertise. A system that can answer questions such as
*"Is there a pleural effusion?"* or *"Which plane is this image taken in?"* could support teaching,
research on triage or report drafting. It is a hard problem: public datasets are tiny (a few
thousand questions), answers range from yes/no to free text, and general vision-language models have
seen little medical imagery or clinical vocabulary.

Our final-year project explored this problem experimentally, then this repository turned the
retained model into maintainable code. Before rebuilding, we audited the original notebooks
([docs/audit.md](docs/audit.md)); the methodological issues it found (no validation set, fusion
passed to T5 as text) are documented with the results and fixed in the new implementation.

## What is Medical Visual Question Answering?

Med-VQA takes two inputs, a **medical image** (X-ray, CT, MRI, pathology slide) and a **question**
about it, and produces an **answer**:

| Question type | Example | Expected answer |
|---|---|---|
| Closed | "Is there evidence of an aortic aneurysm?" | yes / no |
| Open | "How is the patient oriented?" | "posterior-anterior" |

The model must understand the image, understand the question, and relate the two: the same image
calls for different visual evidence depending on what is asked.

## Objectives

1. Compare image encoders, biomedical text encoders, fusion mechanisms and answer decoders for
   medical VQA, and select the best architecture experimentally (PFE).
2. Implement the selected architecture, **ViT-Large + BlueBERT + cross-attention + T5-Large**, as a
   modular and readable PyTorch package.
3. Make the multimodal fusion genuinely end-to-end: the fused representation must reach T5 as
   embeddings, not as text.
4. Provide a scientifically sound pipeline: image-level validation split, selection on validation
   only, reproducible seeds, documented metrics.
5. Make it trainable on a single 16 GB GPU (design target).
6. Offer a usable research demo and a test suite that verifies the software.

## Project overview

The project has two parts, which this README keeps distinct.

### Original PFE experiments (2025)

* Trained and evaluated in Google Colab on **VQA-RAD** and **Path-VQA**.
* **Closed questions:** multimodal classifiers (ViT + BERT-family encoders + concatenation,
  cross-attention, bidirectional co-attention or MFB fusion); best accuracy 75.7 % on VQA-RAD.
* **Open questions and overall:** generative models with T5-Base, T5-Large or BioBART decoders and
  several biomedical text encoders (BlueBERT, BioLinkBERT, BioMed-RoBERTa, PubMedBERT, ClinicalBERT).
* Hyper-parameter studies: number of trainable encoder layers, dropout, epochs, batch size.
* Comparison with fine-tuned general vision-language models (CLIP, GIT, BLIP, ViLT) and with
  published Med-VQA methods.
* Outcome: **ViT-Large + BlueBERT + co-attention + T5-Large** retained as the generative model.
* Results, sources and limitations: [Experimental results](#experimental-results-and-model-evaluation)
  and [docs/results.md](docs/results.md).

### Organized PyTorch implementation (this repository)

* Re-implements the retained architecture as a Python package (`src/medvqa`) with typed YAML
  configuration, phased training, documented metrics and a Streamlit app.
* Fixes the issues found in the notebooks: fused tokens passed to T5 through `inputs_embeds`,
  correct ViT normalisation, image-level validation split, checkpoint selection on validation only.
* Verified as software by an automated test suite and continuous integration; **not yet retrained**,
  so it has no accuracy of its own yet.

## Architecture

```mermaid
flowchart LR
    IMG["Medical image"] --> VIT["ViT-Large"]
    VIT --> VE["Visual embeddings<br/>[B, 197, 1024]"]
    Q["Medical question"] --> BERT["BlueBERT"]
    BERT --> TE["Text embeddings<br/>[B, L, 768]"]
    VE --> CA["Bidirectional cross-attention<br/>2 blocks · 8 heads · D = 1024"]
    TE --> CA
    CA --> SEQ["Multimodal fused sequence<br/>[B, L + 197, 1024]"]
    SEQ -- "inputs_embeds" --> ENC["T5-Large encoder"]
    ENC --> DEC["T5-Large decoder"]
    DEC --> ANS["Generated answer"]
```

`B` = batch size, `L` = question length in BlueBERT tokens (≤ 32), `197` = 1 `[CLS]` + 14 × 14
image patches. All dimensions were verified on the real-size architecture
(`tests/test_pretrained.py`).

| Component | Pretrained model | Output | Parameters |
|---|---|---|---:|
| Visual encoder | `google/vit-large-patch16-224` | `[B, 197, 1024]` | 303.3 M |
| Text encoder | `bionlp/bluebert_pubmed_mimic_uncased_L-12_H-768_A-12` | `[B, L, 768]` | 108.9 M |
| Fusion | trained from scratch | `[B, L + 197, 1024]` | 35.4 M |
| Answer generator | `google-t5/t5-large` | answer tokens | 737.7 M |

### Visual encoder: ViT-Large

The image is converted to RGB, resized to 224 × 224 and normalised with the statistics of the
pretrained checkpoint (mean = std = 0.5). ViT-Large splits it into 196 patches of 16 × 16 pixels,
embeds them, prepends a `[CLS]` token and applies 24 self-attention layers, so every patch can relate
to every other region of the image. We keep **all 197 output tokens** (`[B, 197, 1024]`) so the
fusion can look at specific regions. Pretraining on ImageNet-21k gives general visual features that
a dataset of a few hundred medical images could never teach from scratch.

### Text encoder: BlueBERT

BlueBERT is BERT-base further pre-trained on PubMed abstracts and MIMIC-III clinical notes, so it
represents clinical vocabulary ("effusion", "hilar", "hyperdense") better than a general-domain
model. The question is lower-cased, split into WordPiece tokens, wrapped as `[CLS] … [SEP]`,
truncated to 32 tokens and padded. BERT sums token and position embeddings and applies 12
self-attention layers, giving one contextual vector per token (`[B, L, 768]`). The **attention mask**
marks padding so that it is ignored by BlueBERT, by the fusion and by T5.

### Multimodal fusion: bidirectional cross-attention

Both streams are projected to `D = 1024` (linear + LayerNorm). Each of the **two co-attention
blocks** then runs, in parallel:

* **text → image**: question tokens are the queries, image tokens the keys and values; each word
  gathers the visual evidence relevant to it;
* **image → text**: image tokens are the queries, question tokens the keys and values (padding
  masked); each region is re-weighted by the question;

followed, for each stream, by residual connections, LayerNorm and a feed-forward network
(1024 → 2048 → 1024). A learned modality embedding is added, and the two streams are concatenated
into the **fused sequence** `[B, L + 197, 1024]` with its mask `[B, L + 197]`.

Concatenating two pooled vectors would give the model one summary per modality and no way for the
question to choose *where* to look. Cross-attention works token by token, adapts to each question,
and keeps the spatial detail of the 196 patches.

### Answer generation: T5-Large

T5-Large (24 encoder + 24 decoder layers, `d_model` 1024) receives the fused sequence through
**`inputs_embeds`**: its embedding lookup is bypassed and the continuous multimodal vectors enter the
encoder directly. The decoder then generates the answer autoregressively (teacher forcing with
cross-entropy during training; beam search with 4 beams and at most 32 new tokens at inference).

The original notebook instead wrote 30 rounded numbers of a pooled vector into the T5 text prompt.
T5 reads such numbers as ordinary text, most of the representation is lost, and because they were
computed under `.detach()`, the fusion and encoders never received gradients. Here the graph is
end-to-end, and a test checks that the answer loss reaches the fusion layers through T5.

### Complete inference pipeline

1. `image → ImageTransform → ViT-Large → [1, 197, 1024]`
2. `question → BlueBERT tokenizer → BlueBERT → [1, L, 768]`
3. `CoAttentionFusion × 2 → fused sequence [1, L + 197, 1024]`
4. `T5 encoder (inputs_embeds) → T5 decoder (beam search) → token ids → text answer`

Full explanation with a sequence diagram: [docs/architecture.md](docs/architecture.md).

## Technologies

| Area | Tools |
|---|---|
| Deep learning | PyTorch (mixed precision, gradient checkpointing), Hugging Face Transformers |
| Models | Vision Transformer, BlueBERT, T5, multi-head cross-attention |
| Data | Pillow, torchvision transforms, Hugging Face Datasets (data preparation only) |
| Evaluation | NLTK (BLEU, METEOR), custom exact match, token F1 and ROUGE-L |
| Application | Streamlit |
| Quality | pytest, Ruff, type hints, YAML configuration, GitHub Actions workflow |

## Datasets

| Dataset | Content | Licence (dataset card) |
|---|---|---|
| **VQA-RAD** (Lau et al., 2018) | radiology images, clinician-written questions; original split 3,064 train / 451 test questions | CC0-1.0 |
| **Path-VQA** (He et al., 2020) | pathology images, about 32,800 textbook-derived questions | MIT |

No data is included in the repository. `scripts/prepare_data.py` converts the Hugging Face copies to
the expected layout. Two points matter when reading any VQA-RAD number:

* **Two versions exist.** The Hugging Face copy has 1,793 training questions (versus 3,064 in the
  original release) and different open/closed counts. Scores on one are not comparable with scores
  on the other.
* **The benchmark split overlaps by image.** All 203 test images of the original release also appear
  in the training file (188 remain in our training split after the validation images are removed,
  and 14 test questions are identical to training questions). VQA-RAD test scores therefore measure
  answering new questions about *seen* images. Our image-level validation split prevents
  train/validation overlap, but it **does not** change the official test split.

Details: [docs/datasets.md](docs/datasets.md). This repository's Path-VQA preparation script has not been run yet.

## Data preprocessing

* **Images:** RGB conversion, bicubic resize to 224 × 224, normalisation with the ViT checkpoint's
  statistics; no flips or rotations (they would swap left and right).
* **Questions:** BlueBERT WordPiece tokenisation, ≤ 32 tokens, attention mask.
* **Answers:** T5 SentencePiece tokenisation, ≤ 32 tokens, padding replaced by -100 in the labels.
* **Validation:** missing images, missing fields or invalid answer types stop loading with an
  explicit error.

## Training methodology

Training procedure of the organized implementation (the PFE protocol is described in
[Experimental results](#experimental-results-and-model-evaluation)).

| Phase | Trainable parts | Optimiser | Purpose |
|---|---|---|---|
| 1. Fusion warm-up (5 epochs) | fusion | AdamW, lr 3e-4 | train the randomly initialised fusion without disturbing pretrained weights |
| 2. Generator fine-tuning (15 epochs) | fusion + T5-Large | Adafactor, lr 1e-4 (fusion), 3e-4 (T5) | teach T5 to read fused embeddings and emit medical answers |
| 3. Encoder fine-tuning (10 epochs) | + last 4 ViT and 4 BlueBERT layers | Adafactor, lr 1e-5 for encoders | adapt high-level visual and textual features |

* Effective batch size 32 (8 × 4 accumulation steps), warm-up then linear decay, weight decay 0.01,
  gradient clipping 1.0.
* Encoders and fusion in fp16 autocast, T5 in fp32 (T5 is unstable in fp16), gradient checkpointing,
  Adafactor: sized for a 16 GB GPU such as a Colab T4 (design target, **not measured**).
* Validation after every epoch, checkpoint selection and early stopping (patience 4) on validation
  exact match. The test split is never seen by the trainer.
* Seeds for Python, NumPy, PyTorch and data loaders; each run saves its configuration and library
  versions.

These hyper-parameters are untuned starting values. Details: [docs/methodology.md](docs/methodology.md).

## Evaluation methodology

Evaluation of the organized implementation. Answers are normalised (lower case, no punctuation, no articles) and scored for **overall**,
**open** and **closed** questions:

| Metric | Definition |
|---|---|
| Exact match (accuracy) | normalised prediction equals normalised reference |
| Token precision / recall / F1 | multiset token overlap, averaged over questions |
| BLEU-1 / BLEU-4 | sentence BLEU, NLTK smoothing method 1 |
| ROUGE-L | F-measure of the longest common subsequence |
| METEOR | NLTK METEOR, when the WordNet corpus is installed |
| Confusion matrix | closed questions, labels yes / no / other |

Evaluation also writes every prediction and a sample of errors for qualitative analysis.

## Experimental Results and Model Evaluation

All results below come from the **original PFE experiments** (Google Colab, VQA-RAD, official
split: 3,064 training / 451 test questions). Each number is marked **verified** (printed in the saved
output of the linked notebook) or **reported** (written in the PFE report or the experiment sheet,
not found in an accessible notebook output). Full tables, notebook identifiers and consistency
notes: [docs/results.md](docs/results.md).

**Protocol.** *Overall*: a model trained on all training questions and evaluated on the 451 test
questions. *Open-ended*: a separate model trained and evaluated on open questions. *Closed-ended*:
classification models on the 272 closed test questions.

### Retained model: ViT-Large + BlueBERT + co-attention + T5-Large

| Source | Question type | Accuracy | BLEU | ROUGE-L | F1 |
|---|---|---:|---:|---:|---:|
| Reported only (PFE report, tables 3.5 and 14; not found in notebook outputs) | Open-ended | **57.43 %** | 31.24 % | 69.54 % | 49.70 % |
| Reported only (PFE report, table 14) | Overall | **60.98 %** | 34.10 % | 64.77 % | 53.96 % |
| Verified, notebook F51 (10 epochs, final epoch) | Overall | **60.75 %** | 32.97 % | 63.61 % | 52.11 % |
| Verified, notebook H80 (20 epochs, best epoch on test) | Overall | **60.75 %** | 33.24 % | 63.86 % | 52.61 % |
| Verified, notebook H80 | Open-ended | 38.55 % | 27.56 % | 44.93 % | 38.38 % |
| Verified, notebook F53 (10 epochs, batch 16, final epoch) | Overall | 59.20 % | 32.22 % | 62.13 % | 51.22 % |

F51 and H80 both print 60.75 % but are not equivalent: **F51** evaluates the model after its last
epoch, without using the test set during training; **H80** keeps the best of 20 epochs according to
test accuracy, which is optimistic.

### Comparison of generative variants (verified, overall, 451 test questions)

| Variant | Accuracy | BLEU | ROUGE-L | F1 |
|---|---:|---:|---:|---:|
| ViT-Large + **BlueBERT** + co-attention + T5-Large | **60.75 %** | 32.97 % | 63.61 % | 52.11 % |
| ViT-Large + **BioLinkBERT** + co-attention + T5-Large | **60.75 %** | 32.80 % | 64.00 % | 51.71 % |
| ViT-Large + **BioMed-RoBERTa** + co-attention + T5-Large | 58.76 % | 33.86 % | 61.96 % | 53.30 % |
| **ViT-Base** + BERT-base + cross-attention + T5-Large | 58.54 % | 30.93 % | 61.05 % | 48.80 % |
| ViT-Large + Clinical ModernBERT + co-attention + **T5-Base** | 54.77 % | 30.10 % | 58.26 % | 48.12 % |
| ViT-Large + BlueBERT + co-attention + T5-Large, **frozen encoders** | 37.43 % | 28.35 % | 45.28 % | 40.31 % |
| ViT-Base + PubMedBERT + unidirectional cross-attention + T5-Large¹ | 62.53 % | 34.66 % | 65.72 % | 54.94 % |

¹ Best of 20 epochs selected on the test set; best overall score quoted in the PFE report.

### Closed-ended questions (classification)

| Model | Source | Accuracy |
|---|---|---:|
| ViT-Large + BlueBERT + co-attention + MLP, last 4 encoder layers trainable | reported (report, table 13) | **75.70 %** |
| ViT-Base + BlueBERT + bidirectional co-attention, 10 epochs | verified (precision 0.795, recall 0.757, F1 0.776) | **75.74 %** |
| ViT-Large + BlueBERT + co-attention + MLP, all layers trainable | reported (report, table 13) | 70.22 % |

Tuning studies **reported** in the PFE selected 4 trainable layers per encoder, dropout 0.3 and 10
epochs for this classifier.

**Path-VQA (reported only):** the report gives 16.8 % open-ended accuracy and above 50 % overall
accuracy for the retained generative model. The corresponding notebooks are no longer accessible, so
these values could not be verified.

### Why this architecture was retained

* The **T5-Large** decoder gives the best generative scores; the only verified T5-Base run is about
  6 points lower (with a different text encoder), consistent with the decoder comparison in the
  report.
* **Fine-tuning the encoders** is essential: frozen encoders drop overall accuracy from 60.75 % to
  37.43 %.
* **ViT-Large + BlueBERT** reaches the top verified overall accuracy of the retained family and the
  best open-ended score reported in the PFE; biomedical text encoders perform similarly to each other.
* **Co-attention fusion** lets the question select image regions, which concatenation cannot do;
  measuring its contribution precisely with `inputs_embeds` is part of the future work.

### How to read these numbers

* **Different sources disagree on some values.** 57.43 % (open) is stated in the report and the
  sheet but was not found in any readable notebook output; the verified open-ended scores of this
  architecture are 38.55 % (H80) and 33.52 % (frozen encoders), and 33–41 % across all verified
  generative variants. 60.98 % (overall) also appears in the output of the ViT-Base + PubMedBERT
  notebook. Details in [docs/results.md](docs/results.md#6-consistency-notes).
* **No validation set** was used in the PFE: configurations (and, in some notebooks, the best
  epoch) were chosen on the test set, so the best scores are optimistic.
* **Image overlap:** all VQA-RAD test images also appear in the training file.
* In the PFE notebooks, the fused vector reached T5 as rounded numbers in the text prompt, which
  limits how much of the fusion the decoder could use. The organized implementation fixes this.
* All numbers in this section are **PFE results**; they are not claimed for the organized
  implementation (see [Project overview](#organized-pytorch-implementation-this-repository)).

## Source-code organisation

```
med-vqa/
├── configs/                 model.yaml · dataset.yaml · training.yaml
├── src/medvqa/
│   ├── config.py            typed, validated configuration
│   ├── models/              vision_encoder · text_encoder · cross_attention · text_generator
│   │                        multimodal_model · factory · freezing
│   ├── data/                dataset · preprocessing · datamodule
│   ├── training/            trainer · checkpoint · train (CLI)
│   ├── evaluation/          metrics · evaluate (CLI)
│   ├── inference/           predictor
│   └── utils/               seed · logging
├── app/                     app.py (Streamlit) · ui.py (tested helpers)
├── scripts/                 prepare_data.py
├── notebooks/               data exploration · Colab training · evaluation
├── tests/                   pytest suite
├── docs/                    architecture · code_overview · datasets · methodology · results
│                            app · deployment · audit · publication_checklist
└── results/                 evaluated runs (metrics only, no weights)
```

| Module | Role |
|---|---|
| `vision_encoder.py` | ViT-Large wrapper returning all 197 tokens; partial unfreezing |
| `text_encoder.py` | BlueBERT wrapper returning masked token states |
| `cross_attention.py` | co-attention blocks and construction of the fused sequence |
| `text_generator.py` | T5-Large loss and generation from `inputs_embeds` |
| `multimodal_model.py` | assembles the four parts; mixed precision; trainable-part selection |
| `dataset.py` | record loading and validation, image-level split, leakage checks |
| `preprocessing.py` | image transform, batch collation and tokenisation, answer normalisation |
| `datamodule.py` | train / validation / test splits and seeded data loaders |
| `trainer.py` | multi-phase training, validation-based selection, early stopping |
| `checkpoint.py` | compact checkpoints with architecture metadata and strict verification |
| `evaluate.py` | generation over a split and result files |
| `metrics.py` | documented Med-VQA metrics |
| `predictor.py` | single-question inference API used by the app |
| `app.py` | Streamlit interface calling `Predictor` |

How these modules communicate, with data-flow diagrams: [docs/code_overview.md](docs/code_overview.md).

## Software testing

The organized implementation is checked by an automated test suite (`pytest`, run on every push by
GitHub Actions together with the Ruff linter):

* **56 offline tests** with small randomly initialised models and synthetic data: tensor shapes,
  attention masking, gradient flow through the fusion and T5, freezing, metrics, data loading and
  leakage checks, checkpoint save/load and rejection of incompatible files, training loop and early
  stopping, inference API, Streamlit helpers.
* A **full-size architecture test** with the official ViT-Large, BlueBERT and T5-Large configurations
  (random weights) and real tokenizers: fused sequence `[B, L + 197, 1024]`, finite loss, generation.
* A pipeline run on the real VQA-RAD files with a tiny model (data loading, split, one epoch,
  validation).

These tests use random weights: they validate the software, not the accuracy of the model.

## Installation

```bash
git clone https://github.com/Messai-Riheme/med-vqa.git
cd med-vqa
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

Install the PyTorch build that matches your CUDA version first if you need a GPU
(<https://pytorch.org/get-started/locally/>). Python 3.10 or newer is required.

Run the tests:

```bash
pip install -r requirements-dev.txt
ruff check .
pytest -m "not network"
```

## Inference

Inference requires a checkpoint produced by `python -m medvqa.training.train`. **No trained
checkpoint is distributed with this repository.**

```python
from PIL import Image
from medvqa.inference.predictor import Predictor

predictor = Predictor.from_checkpoint("runs/my-run/best.pt", config_dir="configs")
prediction = predictor.answer(Image.open("chest_xray.png"), "Is there a pleural effusion?")
print(prediction.answer, f"({prediction.seconds:.1f} s)")
```

Training and evaluation commands:

```bash
python scripts/prepare_data.py --dataset vqa-rad --root data/vqa-rad    # needs: pip install "datasets<4"
python -m medvqa.training.train --output-dir runs/my-run
python -m medvqa.evaluation.evaluate --checkpoint runs/my-run/best.pt --split test
```

## Streamlit application

```bash
export MEDVQA_CHECKPOINT=runs/my-run/best.pt      # PowerShell: $env:MEDVQA_CHECKPOINT = "runs/my-run/best.pt"
streamlit run app/app.py
```

1. Upload a PNG or JPEG image (≤ 10 MB).
2. Type a question in English or pick an example.
3. Click **Analyse** to generate the answer; the sidebar shows the models and device in use and the
   limitations of the system.

The model is loaded once per server process. Without a compatible checkpoint the page explains what
is missing instead of running. Answers are generated text without a confidence score and must be
read as research output. No screenshots are shown because no trained checkpoint exists yet.
Guide: [docs/app.md](docs/app.md).

### Demo video of the original PFE interface

[▶ Watch the demo video (MP4, 1 min 55 s, 8 MB)](assets/original_pfe_interface_demo.mp4)

This recording shows the **Streamlit interface built during the original PFE** ("RadiologieAnalyse
IA"), not the application of this repository. Please read it with these facts in mind:

* **It does not run the ViT-Large + BlueBERT + cross-attention + T5-Large model described above.**
  "Détaillée" (detailed) answers come from an earlier BlueBERT + ViT-Large + **T5-Base** model with
  simple concatenation (`best_open_model_bluebert_T5base_concatSimpleRAD.pth`), loaded with
  `strict=False`; "Courte" (short) answers come from a separate classification model.
* **Some answers in that interface are hard-coded.** Three image/question pairs return a fixed
  answer without calling any model, and two of them appear in the video: `synpic676.jpg` with
  "Do you see cardiomegaly?" (→ "No") and `synpic20208.jpg` with "In what plane was this image
  taken?" (→ "Axial plane").
* The other answers in the video are produced by those earlier models and are not evaluated.

The video documents the user interface of the PFE. It is not evidence of the model's performance.

## Deployment

The demo can run locally on CPU (slow) or GPU. [docs/deployment.md](docs/deployment.md) covers
hosting a checkpoint on the Hugging Face Hub, secrets (`HF_TOKEN` as a platform secret), a Hugging
Face Spaces plan and a CPU `Dockerfile` (not built). **No deployment exists at the moment.**

## Limitations and future work

**Limitations**

* The organized implementation has not been retrained yet; the results above come from the PFE
  notebooks, whose trained weights are not distributed.
* PFE results come from single runs without a validation set, and some report values could not be
  traced to a notebook output.
* Integration of the organized implementation with the real pretrained weights was not run end to
  end.
* VQA-RAD is small and its official test images also appear in training; results on it do not
  measure generalisation to new patients.
* The vision encoder was pretrained on natural images, and 224 × 224 inputs lose fine detail.
* Generated answers can be fluent but wrong, and carry no confidence estimate.
* Training needs a 16 GB GPU for several hours (estimate, not measured); CPU inference is slow.
* No clinical validation of any kind.

**Future work**

* Retrain the organized implementation and report results over several seeds, with a
  majority-answer baseline, to compare with the PFE results under a stricter protocol.
* Ablation without cross-attention to measure the contribution of the fusion.
* Medical vision encoders (e.g. BiomedCLIP), parameter-efficient fine-tuning (LoRA).
* Constrained decoding for closed questions; attention-based explanations.
* Image-disjoint evaluation protocol; experiments on Path-VQA and SLAKE.

## References and licences

* A. Dosovitskiy et al., *An Image is Worth 16x16 Words: Transformers for Image Recognition at
  Scale*, ICLR 2021 (ViT).
* Y. Peng, S. Yan, Z. Lu, *Transfer Learning in Biomedical Natural Language Processing: An
  Evaluation of BERT and ELMo on Ten Benchmarking Datasets*, BioNLP 2019 (BlueBERT).
* C. Raffel et al., *Exploring the Limits of Transfer Learning with a Unified Text-to-Text
  Transformer*, JMLR 2020 (T5).
* J. Lu et al., *ViLBERT: Pretraining Task-Agnostic Visiolinguistic Representations for
  Vision-and-Language Tasks*, NeurIPS 2019 (co-attention).
* J. J. Lau et al., *A dataset of clinically generated visual questions and answers about radiology
  images*, Scientific Data 2018 (VQA-RAD).
* X. He et al., *PathVQA: 30000+ Questions for Medical Visual Question Answering*, 2020.

| Component | Licence |
|---|---|
| This code | [MIT](LICENSE) |
| ViT-Large, T5-Large | Apache-2.0 |
| BlueBERT | CC0-1.0 |
| VQA-RAD / Path-VQA | CC0-1.0 / MIT (not redistributed here) |

No third-party source code is included. To cite this project, see [CITATION.cff](CITATION.cff).
