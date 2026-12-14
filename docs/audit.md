# Audit of the original PFE project

This document records what was inspected, what was found, and which decisions the repository is
built on. It separates **confirmed** findings (read in the code or reproduced) from **limits of the
audit**.

## 1. Scope and method

| Source | What was done |
|---|---|
| PFE folder (about 25 GB) | listed and sized; interface code read; checkpoint files opened with `torch.load(mmap=True, weights_only=True)` to read tensor names and shapes |
| Report (115 pages) and slides | report text extracted and read for the architecture, experiments and results; slides not analysed beyond the file listing |
| Google Sheets index (6 sheets) | exported read-only; every hyperlink extracted |
| Colab notebooks | each unique link requested once (read-only download) to test accessibility; the retained notebook read **cell by cell**; the others only scanned automatically |

### Notebook accessibility

The sheet holds 201 Colab hyperlinks pointing to **171 distinct notebooks**.

| Outcome | Count |
|---|---|
| Readable (HTTP 200), valid notebook JSON | 106 |
| HTTP 200 but not a parsable notebook | 16 |
| **Not accessible (HTTP 404: private or deleted)** | **49** |

The 49 inaccessible notebooks include the Path-VQA counterparts of the retained model (column N of
"Feuille 8" and cell A14 of the "Path-VQA" sheet). **No code or result could be audited for them.**

### Limits of the audit

* Only notebook **H80/H100** was read in full. For the runs listed in [results.md](results.md), the
  evaluation outputs and the data-loading code were read to identify what each printed score
  measures. The other readable notebooks were scanned with
  keyword patterns (backbones, fusion, epochs, presence of a validation set). Those scans are
  indicative, not a review: e.g. comments mentioning `t5-large` can trigger false positives.
* Three variants (H76/H96, H78/H98, H79/H99) were diffed against H80; the differences are listed
  below.
* No notebook was executed, and nothing was modified.

## 2. Which notebook is the retained model?

* Cells **H80** and **H100** of "Feuille 8" link to the **same** notebook
  (`1lnbiR4mhaIv5dO7p1Ot9ODElZiu9IhYn`), although the sheet gives two different scores
  (0.5743 and 0.6098). One notebook cannot yield both unless it was run twice; the sheet does not
  say which run is which.
* Architecture in that notebook: `google/vit-large-patch16-224` + BlueBERT
  (`bionlp/bluebert_pubmed_mimic_uncased_L-12_H-768_A-12`) + a ViLBERT-style co-attention module
  (hidden size 512) + `t5-large`. This matches the report's "ViT-Large + BlueBERT + cross-attention
  + T5-Large".
* Variants compared by diff: H76/H96 loads **`t5-base`** and unfreezes the last 4 layers of the
  encoders; H78/H98 uses **ViT-base**; H79/H99 uses **PubMedBERT + ViT-base** and a different
  fusion class. They are ablations, not the retained model.

### Results stored in the retained notebook vs. the report

| Source | Open | Overall |
|---|---|---|
| Report (T5-Large, ViT-Large + BlueBERT, cross-attention) | exact match **57.43 %**, F1 49.70 %, BLEU 31.24 % | 60.98 % (table 14) |
| Sheet cell H80 / H100 | 0.5743 / n.a. | n.a. / 0.6098 |
| **Saved cell outputs of the notebook** (451 test questions) | **38.55 %** (179 questions), BLEU 0.2756, ROUGE-L 0.4493, F1 0.3838 | **60.75 %**, BLEU 0.3324, ROUGE-L 0.6386, F1 0.5261 |

The 57.43 % figure is **not found in the stored outputs** of this notebook, nor in any other readable
notebook of the index. The stored outputs come from a model trained with 20 epochs
(`EPOCHS = 20`) whereas the sheet labels say "10 epoch" in places. Other runs of the same
architecture are verified at 58–61 % overall accuracy; all PFE results, their sources and their
consistency are collected in [results.md](results.md). This notebook saved its best checkpoint on
the test set (below), so its scores are optimistic.

## 3. Confirmed defects in the retained notebook (H80)

| # | Cell | Finding | Consequence | Handling here |
|---|---|---|---|---|
| 1 | 20, 28 | `best_model.pth` is saved when **test** accuracy improves, evaluated on the test loader each epoch | test-set leakage: reported scores are optimistic | image-level validation split; selection on validation only |
| 2 | 12-15 | no validation set exists | no unbiased selection or early stopping | `split_by_image` + `check_leakage` |
| 3 | 8 | the fused vector is turned into text: `" ".join(f"{x:.4f}" for x in vec[:30])` inside the T5 prompt | only 30 of 512 values, rounded, as text: the visual evidence reaches T5 at best as noise | fused token sequence passed as `inputs_embeds` |
| 4 | 8 | `.detach().cpu().numpy()` on the fused vector | the fusion module, projections and both encoders receive **no gradient** from the answer loss; only T5 learns | end-to-end graph; a unit test checks gradients reach the fusion through a frozen T5 |
| 5 | 10 | `Normalize(mean=[0.481, 0.458, 0.408], std=[0.269, 0.261, 0.276])` labelled "CLIP" | ViT-Large expects mean = std = 0.5 | statistics read from the checkpoint's preprocessor config |
| 6 | 8 | comment "T5-3B" while `t5-large` is loaded; comment in cell 12 says "first 100 questions" while all are loaded | misleading documentation | removed |
| 7 | 20 | the last line calls `evaluate()` without its two required arguments | `TypeError` when the cell is run to the end | proper `evaluate` CLI with explicit arguments |
| 8 | 20 | the first `metrics_func` ignores the `"exact_match"` key it is asked for; "Accuracy" is computed separately | metric naming is inconsistent between the overall and open sections | one metric module, documented |
| 9 | 14, 26 | `criterion = nn.CrossEntropyLoss()` defined and never used | dead code | removed |
| 10 | 0, 12, 15... | Google Drive paths hard-coded (`/content/drive/MyDrive/...`) | not portable | YAML configuration |
| 11 | 1, 16 | `!pip install --upgrade transformers` unpinned | non-reproducible environment | version bounds in `requirements.txt` |
| 12 | all | no random seed | non-reproducible runs | `seed_everything`, seeded loaders |
| 13 | 18 | deletes `~/nltk_data/tokenizers/punkt` with `shutil.rmtree` | destructive side effect on the user's machine | not carried over |
| 14 | 20 | whole-model fp32 training of ViT-L + BlueBERT + T5-Large with Adam, no accumulation, no checkpointing | needs far more than a T4's 16 GB (about 18 GB for fp32 weights, gradients and Adam states) | phased training, Adafactor, mixed precision, gradient checkpointing |
| 15 | 20/28 | two separate trainings: one on all questions (`trainset.json`) and one on open-only questions (`train_open.json`) | the "open" score comes from a different model than the "overall" score | one model, scores split by question type |
| 16 | 8 | unused objects (`answer_to_idx` kept only to map answers to integers and back) | needless complexity | answers stay strings |

Other VQA-RAD facts confirmed on the local copy of the dataset: the official test set has 451
questions (179 open, 272 closed) on 203 images. **All 203 test images also appear in the full
training file**, and 14 test questions are identical (same image and same question) to a training
question. After the validation images are carved out of the training file by this repository's
split (seed 42), 188 of the 203 test images remain in the training split and 12 identical
questions remain. This is a property of the benchmark and is now logged by `check_leakage`.
Among the 272
"CLOSED" test questions, 251 are yes/no and 21 are multiple-choice style.

## 4. The interface and the T5-Base / T5-Large inconsistency

`interface/appvfinale.py` (Streamlit, French UI "RadiologieAnalyse AI") offers a "short answer"
mode (classification) and a "detailed answer" mode (generation).

| Checkpoint | Size | Inspection result |
|---|---|---|
| `best_open_model_bluebert_T5base_concatSimpleRAD.pth` | 2.5 GB | readable. Keys: `vit`, `bert`, `t5`, `image_proj`, `text_proj`. **`t5.shared.weight` has shape (32128, 768) → T5-Base**; projections are 512-d; **there is no co-attention module in the weights** |
| `best_model_generationl.pth` | 2.8 GB | **unreadable** (`failed finding central directory`): corrupt or truncated copy |
| `best_model_classification.pth` | 1.7 GB | readable; 57-way classifier, ViLBERT fusion |
| `modified_model_classification.pth` | 1.7 GB | same weights with a 17-way classifier head produced by `modify_checkpoint_classes` |

Findings:

1. The demonstrated "detailed answer" model is **ViT-Large + BlueBERT + simple concatenation +
   T5-Base**, not the model of the report. The code builds `t5-base` and the weights confirm it.
2. Both loaders use `load_state_dict(..., strict=False)`, which silently ignores missing or
   unexpected keys; a mismatched checkpoint would run with partly random weights and no error.
3. The T5-Large generation checkpoint that would match the report is not usable (corrupt) or not
   present. **No readable checkpoint of the retained architecture exists in the folder.**
4. The legacy checkpoints use the "vector as text" prompt hack and 512-d projections; they cannot be
   loaded into the architecture of this repository (and the loader refuses them with an explicit
   error rather than guessing).

## 5. Folder hygiene (why it cannot be pushed as is)

* 25 GB total; `interface.zip` and `interface (2).zip` are 7.6 GB duplicates of the `interface`
  folder; four `.pth` files of 1.7–2.8 GB.
* Nine cloned third-party repositories or copies (`vqa-mfb-master`, `med-vqa`, `med-vqa-master`,
  `Medical-Visual-Question-Answering-using-Multimodal-Fusion` (twice), `Medical-VQA-main`,
  `PMC-VQA`, `VQA-Med`, `Visual-Question-Answering-using-Gemini-LLM-main`, ...) whose licences were
  **not** reviewed. None of their code was copied.
* Virtual environments (`.venv`), `.idea`, `.DS_Store`, `desktop.ini`, notebook checkpoints.
* The report and slides carry the names of two students and the supervisors.

## 6. Decisions

| # | Decision | Reason |
|---|---|---|
| D1 | Keep the architecture of the report: ViT-Large + BlueBERT + co-attention + T5-Large | requested; no component replaced |
| D2 | Re-implement from scratch instead of patching the notebook | the notebook's core design (vector-as-text, detached graph) cannot be fixed by deleting lines |
| D3 | Pass the fused tokens to T5 via `inputs_embeds` | the standard way to feed continuous inputs to an encoder-decoder |
| D4 | Fusion dimension 1024 (= T5-Large `d_model`), 2 co-attention blocks | no extra projection, enough capacity without exploding memory |
| D5 | One generative model for open and closed questions | matches the notebook's overall setting and gives per-type scores from one model |
| D6 | Validation split by image from the training set | prevents image-level leakage between train and validation |
| D7 | Do **not** reuse or convert legacy checkpoints | wrong sizes (T5-Base, 512-d), different input mechanism, one corrupt |
| D8 | Report no result **from this code** until it is trained; present the PFE results separately, with their source | no GPU was available for this work; the PFE results come from other code |
| D9 | Third-party code is not copied; datasets are not redistributed | licence and size constraints |
