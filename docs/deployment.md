# Deployment

## Hardware requirements

| Task | Minimum | Notes |
|---|---|---|
| Training | 1 GPU with 16 GB (Colab T4) and 12 GB RAM | `batch_size 8`, accumulation 4, fp16 encoders, fp32 T5, Adafactor, gradient checkpointing (design target, **not measured on a T4**; lower `batch_size` if you hit out-of-memory) |
| Inference, GPU | 8 GB VRAM | encoders in fp16, T5 in fp32 |
| Inference, CPU | about 8 GB RAM | works but slow: ViT-Large + T5-Large beam search takes several seconds to tens of seconds per question (not benchmarked) |

## Local setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .
```

Install PyTorch with the command matching your CUDA version first if you need GPU support
(<https://pytorch.org/get-started/locally/>).

## Data

```bash
pip install "datasets<4"
python scripts/prepare_data.py --dataset vqa-rad --root data/vqa-rad
```

The Hugging Face copy of VQA-RAD has **1,793 training / 451 test** questions, fewer than the 3,064 /
451 of the original OSF release, and derives the open/closed label from the answer text (open: 200,
closed: 251 on the test split, versus 179 / 272 originally). If you hold the original files
(`trainset.json`, `testset.json`, image folder), point `configs/dataset.yaml` to them instead
(`root`, `image_dir`). **State which version produced your numbers**: they are not comparable.

## Training on Colab

```python
!git clone https://github.com/Messai-Riheme/med-vqa.git med-vqa && cd med-vqa
!pip install -q -r requirements.txt && pip install -q -e .
!python scripts/prepare_data.py --dataset vqa-rad --root data/vqa-rad
!python -m medvqa.training.train --output-dir /content/drive/MyDrive/medvqa-runs/run1
```

Mount Google Drive first if you want the checkpoints to survive the session. A run writes
`config.yaml`, `run_info.json`, `history.jsonl`, `phase*_best.pt` and `best.pt` (about 3 GB: only
the parameters that were trained are stored; frozen weights are re-downloaded from the Hub).

## Evaluation

```bash
python -m medvqa.evaluation.evaluate --checkpoint runs/<run>/best.pt --split test
```

Run it once on `test` after the checkpoint has been chosen on validation.

## Streamlit demo

```bash
export MEDVQA_CHECKPOINT=runs/<run>/best.pt        # PowerShell: $env:MEDVQA_CHECKPOINT = "..."
streamlit run app/app.py
```

| Variable | Meaning |
|---|---|
| `MEDVQA_CHECKPOINT` | path to a `best.pt` produced by this repository |
| `MEDVQA_HF_REPO`, `MEDVQA_HF_FILENAME` | alternative: download the checkpoint from a Hub repository at start-up |
| `HF_TOKEN` | token for a private Hub repository; store it as a **secret** of the platform, never in the repository |
| `MEDVQA_CONFIG_DIR` | configuration folder (default `configs`) |
| `MEDVQA_NUM_BEAMS` | beam width for the demo (default 4; use 1 on CPU for speed) |

The model is loaded once per server process (`st.cache_resource`). The first start downloads the
three pretrained backbones (about 5 GB) into the Hugging Face cache.

The app refuses to start inference without a compatible checkpoint and says why. A checkpoint of the
wrong generator size (for example T5-Base) is rejected by name, never loaded partially.

## Hosting the weights

* **Hugging Face Hub model repository** (recommended): `huggingface-cli upload <user>/med-vqa best.pt`.
  Check the licences of the upstream models first: ViT-Large and T5-Large are Apache-2.0 and BlueBERT
  is CC0-1.0, which permit redistributing fine-tuned derivatives, and the training data (VQA-RAD,
  CC0-1.0) places no restriction. Path-VQA (MIT) derives from textbook figures; review its card
  before publishing weights trained on it.
* **GitHub Release**: files are limited to 2 GB each, so a 3 GB checkpoint does not fit; split it or
  use the Hub.
* Never commit `*.pt`, `*.pth` or `*.zip` (they are ignored by `.gitignore`).

## Hosting the demo

**Hugging Face Spaces** is the natural target. This has **not been deployed or verified** here.
Points to check before you rely on it:

* Free CPU Spaces offer 16 GB of RAM, enough to hold the model, but cold start downloads about 5 GB
  and inference is slow; use `MEDVQA_NUM_BEAMS=1`. A GPU Space is paid.
* Choose the Streamlit SDK or a Docker Space (the Space settings list what is currently available).
  The Space needs `requirements.txt`, the `src/` package (`pip install -e .` or a `PYTHONPATH`
  entry), `configs/`, and the secrets/variables from the table above.
* Add a visible research-use disclaimer (the app already shows one).

A minimal `Dockerfile` for a CPU Space is provided at the repository root. It has **not been
built**; treat it as a starting point.

## Testing the application

```bash
pip install -r requirements-dev.txt
pytest                                    # offline tests, tiny random models, CPU
MEDVQA_RUN_NETWORK_TESTS=1 pytest tests/test_pretrained.py -s   # downloads ~5 GB
```

Manual check once a checkpoint exists: start the app, upload a PNG, ask "Is this an MRI?", verify
that an answer appears, that an empty question disables the button, that a text file is rejected,
and that the sidebar names the models.
