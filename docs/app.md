# Streamlit application

A web page to ask a question about a medical image and read the generated answer.
**Research prototype only: it is not a medical diagnostic tool**, and the page says so permanently.
No screenshot is included because no trained checkpoint exists yet; the app is **not deployed
online**.

## 1. Install

```bash
pip install -r requirements.txt
pip install -e .
```

## 2. Load a model

The app needs a checkpoint produced by this repository's training (`best.pt`). Provide it through
environment variables, never through the page:

```bash
export MEDVQA_CHECKPOINT=runs/my-run/best.pt          # PowerShell: $env:MEDVQA_CHECKPOINT = "runs/my-run/best.pt"
streamlit run app/app.py
```

or download it from a Hugging Face model repository at start-up with `MEDVQA_HF_REPO` and
`MEDVQA_HF_FILENAME` (plus `HF_TOKEN`, stored as a secret, for a private repository).

At the first start, the pretrained backbones (about 5 GB) are downloaded into the Hugging Face
cache. The model is then loaded **once per server process** (`st.cache_resource`) and shared by all
sessions. Without a checkpoint, or with an unreadable or incompatible one (for example a T5-Base
checkpoint), the page shows an explicit error and does not run inference.

## 3. Use it

1. **Upload an image** (PNG or JPEG, at most 10 MB and 50 megapixels). Invalid files are rejected
   with a message; the image is previewed.
2. **Type a question** in English (at most 300 characters), or click one of the example questions.
3. Click **Analyse**. The button stays disabled until both an image and a question are present.
4. The **answer** appears with the generation time and the device used. The sidebar lists the exact
   models in use (ViT, BlueBERT, T5 names and device) and the known limitations.

## 4. Interpret the output

* The answer is **generated text**, chosen by beam search (4 beams by default; `MEDVQA_NUM_BEAMS`).
  It is the most likely sequence according to the model, not a verified fact.
* No confidence score is displayed: the model does not provide a calibrated one.
* A fluent answer can be wrong. Closed questions may receive an answer other than yes/no.
* The model only knows what VQA-RAD contains (a few hundred radiology images); images from other
  modalities, scanners or body regions are outside its training distribution.

## 5. Hardware

On CPU the app works but each answer takes several seconds or more (not benchmarked); setting
`MEDVQA_NUM_BEAMS=1` makes it faster. With a CUDA GPU, the encoders run in fp16.

Deployment options (Hugging Face Spaces, Docker) are described in [deployment.md](deployment.md).
