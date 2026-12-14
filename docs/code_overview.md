# Source code overview

The code is a Python package, `medvqa` (`src/medvqa/`), plus a Streamlit app (`app/`). Each module
has one responsibility; they communicate through small typed objects rather than global state.

```mermaid
flowchart LR
    CFG["config.py<br/>ModelConfig · DataConfig · TrainConfig"] --> FAC
    CFG --> DM
    subgraph data["data/"]
        DS["dataset.py<br/>VQARecord · VQADataset<br/>split_by_image · check_leakage"]
        PP["preprocessing.py<br/>ImageTransform · VQACollator<br/>normalize_answer"]
        DM["datamodule.py<br/>build_splits · make_loader"]
        DS --> DM
        PP --> DM
    end
    subgraph models["models/"]
        FAC["factory.py<br/>build_model · build_tokenizers<br/>build_image_transform"]
        VE["vision_encoder.py"] --> MM
        TE["text_encoder.py"] --> MM
        CA["cross_attention.py"] --> MM
        TG["text_generator.py"] --> MM
        MM["multimodal_model.py<br/>MultimodalVQA"]
        FAC --> MM
    end
    subgraph training["training/"]
        TR["trainer.py<br/>Trainer"]
        CK["checkpoint.py"]
        TP["train.py (CLI)"]
        TP --> TR
        TR --> CK
    end
    subgraph evaluation["evaluation/"]
        EV["evaluate.py"]
        ME["metrics.py"]
        EV --> ME
    end
    PR["inference/predictor.py<br/>Predictor"]
    APP["app/app.py + ui.py"]
    DM --> TR
    MM --> TR
    TR --> EV
    CK --> PR
    MM --> PR
    PR --> APP
```

## Models (`src/medvqa/models/`)

| File | Technical role |
|---|---|
| `vision_encoder.py` | `VisionEncoder` wraps a Hugging Face `ViTModel` (no pooling head) and returns all 197 token states `[B, 197, 1024]`. `configure_trainable(n)` freezes the backbone and unfreezes the last `n` transformer blocks plus the final LayerNorm. |
| `text_encoder.py` | `TextEncoder` wraps BlueBERT (`BertModel`, no pooler) and returns token states `[B, L, 768]` computed with the attention mask. Same `configure_trainable(n)` mechanism on its 12 layers. |
| `cross_attention.py` | `CoAttentionBlock`: one bidirectional cross-attention layer (text→image and image→text multi-head attention, residuals, LayerNorms, feed-forward networks). `CoAttentionFusion`: input projections to `D = 1024`, a stack of blocks, modality embeddings, concatenation into the fused sequence and its mask (`FusionOutput`). |
| `text_generator.py` | `AnswerGenerator` wraps `T5ForConditionalGeneration`. `forward` returns the teacher-forced loss from `inputs_embeds`; `generate` runs autoregressive decoding (greedy or beam search) from the same embeddings. |
| `multimodal_model.py` | `MultimodalVQA` composes the four parts. `encode` runs vision, text and fusion (fp16 autocast on CUDA) and returns the fp32 fused sequence; `forward` returns the loss; `generate` returns answer token ids. It checks that the fusion width equals T5's `d_model`, selects trainable parts (`configure_trainable`), enables gradient checkpointing and keeps frozen encoders in eval mode. |
| `freezing.py` | helpers to freeze a module and unfreeze its last layers. |
| `factory.py` | builds the real model from `ModelConfig` (downloads or reads the pretrained weights from the Hugging Face cache), the two tokenizers (BlueBERT for questions, T5 for answers) and the image transform with the statistics of the pretrained ViT. Tests build the same classes from tiny configurations instead. |

## Data (`src/medvqa/data/`)

| File | Technical role |
|---|---|
| `dataset.py` | `load_records` reads a VQA-RAD-style JSON file into immutable `VQARecord`s (image id, image path, question, answer, `OPEN`/`CLOSED`), checks that every image exists and rejects malformed items. `split_by_image` creates the validation split by image. `check_leakage` raises if an image is in both train and validation and reports overlap with the test set. `VQADataset` loads and transforms images lazily and returns `VQASample`s. |
| `preprocessing.py` | `ImageTransform` (resize, tensor, normalise; no flips). `VQACollator` tokenises a batch of questions and answers and builds the batch dictionary: `pixel_values`, `question_ids`, `question_mask`, `labels` (padding = -100), plus the raw `questions`, `answers` and `answer_types` used by the metrics. `normalize_answer` is the single normalisation used by all metrics. |
| `datamodule.py` | `build_splits` turns a `DataConfig` into train / validation / test records and the leakage report; `make_loader` creates a `DataLoader` with a seeded shuffling generator and seeded workers. |

## Training (`src/medvqa/training/`)

| File | Technical role |
|---|---|
| `trainer.py` | `Trainer` runs the phases of `training.yaml`. For each phase it sets the trainable parameters, builds parameter groups with per-component learning rates (no weight decay on biases, norms and embeddings), creates an AdamW or Adafactor optimiser and a warm-up + decay scheduler, then loops over epochs: mixed-precision forward pass, gradient accumulation, gradient clipping, non-finite loss detection, validation by generation, checkpoint of the best validation score, early stopping. At the end of a phase it restores that phase's best weights; the best checkpoint overall is copied to `best.pt`. It receives **no test loader**. |
| `checkpoint.py` | saves only the parameters that were ever trainable (frozen pretrained weights are re-downloaded) together with metadata (backbone names, fusion size). Loading reads the file safely (`weights_only=True`), verifies the metadata and every tensor shape, and refuses foreign files, so a T5-Base checkpoint can never be loaded into T5-Large. Writes are atomic. |
| `train.py` | command-line entry point: loads the configuration, seeds everything, writes `config.yaml` and `run_info.json` (library versions, GPU), builds data, model and `Trainer`, and prints the evaluation command to run afterwards. |

## Evaluation (`src/medvqa/evaluation/`)

| File | Technical role |
|---|---|
| `evaluate.py` | `generate_predictions` decodes answers for a loader; `evaluate_loader` adds the metrics; `save_evaluation` writes `metrics.json`, `predictions.jsonl` and `error_examples.json`. The CLI loads a checkpoint into a freshly built model and evaluates the `val` or `test` split. |
| `metrics.py` | exact match, token precision/recall/F1, BLEU-1/BLEU-4, ROUGE-L, METEOR (optional), aggregated for overall / open / closed questions, and a yes/no/other confusion matrix for closed questions. Each function documents its formula. |

## Inference and application

| File | Technical role |
|---|---|
| `inference/predictor.py` | `Predictor.from_checkpoint` reads and validates the checkpoint *before* downloading the backbones (fail fast), builds the model, overlays the fine-tuned weights and loads tokenizers and transform. `answer(image, question)` validates inputs, truncates questions over 300 characters, runs beam-search generation and returns a `Prediction` (answer, time, truncation flag). |
| `app/app.py` | Streamlit page. Resolves the checkpoint from environment variables, loads the `Predictor` once per server process with `st.cache_resource`, shows the models and limitations in the sidebar, takes an image and a question, calls `predictor.answer` and displays the answer or a readable error. |
| `app/ui.py` | Streamlit-free helpers, unit-tested: settings from the environment, optional Hub download of the checkpoint, upload validation (type, 10 MB, 50 megapixels, decodability), disclaimer and limitation texts. |

## Configuration

`configs/model.yaml`, `configs/dataset.yaml` and `configs/training.yaml` are loaded by
`config.load_config` into dataclasses (`ModelConfig`, `DataConfig`, `TrainConfig` with a list of
`PhaseConfig`). Unknown keys and inconsistent values (for example `fusion_dim` not divisible by
`fusion_heads`) raise `ConfigError` at start-up instead of failing mid-run. Every training run saves
the resolved configuration next to its checkpoints.

## How data moves through the code

```
JSON + images ──load_records──▶ VQARecord ──VQADataset──▶ VQASample(image tensor, question, answer, type)
      ──VQACollator──▶ batch {pixel_values [B,3,224,224], question_ids/mask [B,L], labels [B,A], …}
      ──MultimodalVQA.encode──▶ fused [B, L+197, 1024] + mask
      ──AnswerGenerator──▶ loss (training) | answer token ids (inference) ──decode──▶ text
      ──metrics.compute_metrics──▶ overall / open / closed scores
```

## Training, evaluation and inference flows

* **Training**: `python -m medvqa.training.train` → `build_splits` → loaders → `build_model` →
  `Trainer.fit` (phases, validation-based selection) → `runs/<name>/best.pt`.
* **Evaluation**: `python -m medvqa.evaluation.evaluate --checkpoint best.pt --split test` → fresh
  model + `load_checkpoint` → `evaluate_loader` → files in `eval_test/`.
* **Inference**: `Predictor.from_checkpoint(best.pt)` → `answer(image, question)`.
* **Application**: `streamlit run app/app.py` → `get_predictor` (cached) → `Predictor.answer`.
