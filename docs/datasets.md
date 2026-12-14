# Datasets and data preparation

No dataset is included in the repository. The code reads a simple layout that can be produced from
public sources.

## VQA-RAD

* Lau et al., 2018, *A dataset of clinically generated visual questions and answers about radiology
  images* (Scientific Data). Radiology images (head CT/MRI, chest X-ray, abdominal CT) with questions
  written by clinicians. Licence: CC0-1.0 (as stated on the Hugging Face dataset card).
* Question types: **closed** (yes/no, or a choice named in the question) and **open** (free answer).

Two versions were observed during the audit, and they are **not interchangeable**:

| Version | Train questions | Test questions | Test open / closed | How the type is defined |
|---|---:|---:|---:|---|
| Original release (local copy used in the PFE) | 3,064 | 451 | 179 / 272 | `answer_type` field written by the dataset authors |
| Hugging Face copy `flaviagiammarino/vqa-rad` | 1,793 | 451 | 200 / 251 | inferred by `prepare_data.py`: yes/no → closed |

Among the 272 closed test questions of the original release, 251 have a yes/no answer and 21 a
multiple-choice answer, which explains the 251 closed questions of the converted copy. Numbers
obtained on one version must not be compared with numbers obtained on the other.

## Path-VQA

* He et al., 2020, *PathVQA: 30000+ Questions for Medical Visual Question Answering*. Pathology
  images extracted from textbooks and digital libraries, with questions generated semi-automatically
  (about 32,800 question-answer pairs on about 5,000 images, according to the paper). Licence: MIT
  (Hugging Face card). It has an official validation split, which `prepare_data.py` writes as
  `valset.json`; set `val_json: valset.json` in `configs/dataset.yaml` to use it.
* The Path-VQA conversion and any training on it have **not been run** in this repository.

## Preparation

```bash
pip install "datasets<4"
python scripts/prepare_data.py --dataset vqa-rad --root data/vqa-rad
```

The script downloads the Hugging Face copy, writes every image once as `images/<hash>.png` (the
name is a hash of the pixels, so identical images share a name and are grouped correctly by the
split) and writes `trainset.json`, `testset.json` (and `valset.json` when available). To use the
original VQA-RAD release instead, point `root` and `image_dir` in `configs/dataset.yaml` to its
`trainset.json`, `testset.json` and image folder.

## How a sample is represented

| Stage | Object | Content |
|---|---|---|
| file | JSON item | `image_name`, `question`, `answer`, optional `answer_type` |
| record | `VQARecord` | image id, image path, question, answer, `OPEN` or `CLOSED` |
| sample | `VQASample` | image tensor `[3, 224, 224]`, question, answer, type |
| batch | dict | `pixel_values [B, 3, 224, 224]`, `question_ids` / `question_mask [B, L]`, `labels [B, A]` with -100 on padding, raw questions, answers, types |

Missing images, missing keys and invalid answer types stop the loading with an explicit error.

## Split strategy and leakage safeguards

| Split | Origin | Use |
|---|---|---|
| train | training file minus the validation images | gradient updates |
| validation | 10 % of the training **images** (seeded) | early stopping, checkpoint selection, hyper-parameter choice |
| test | official test file | one final evaluation after selection |

Safeguards implemented:

* **Image-level validation split.** VQA-RAD has several questions per image. Splitting by question
  would put the same image in training and validation and inflate validation scores.
  `split_by_image` assigns whole images to one side, and `check_leakage` raises an error if an image
  appears in both.
* **The test set is not used for selection.** `Trainer` receives only training and validation
  loaders; the test split is evaluated by a separate command.
* **Test overlap is measured and logged** at every run (`test_images_seen_in_train`,
  `test_questions_identical_to_train`).

## What the safeguards do *not* fix: the VQA-RAD benchmark split

The official VQA-RAD split is made by question, not by image. Measured during the audit:

| Statistic | Original release | Hugging Face copy |
|---|---:|---:|
| Test images | 203 | 203 |
| **Test images also present in the full training file** | **203** | **202** |
| Test images still in the training split after the validation images are removed (seed 42) | 188 | 183 |
| Test questions identical (same image, same question) to a training question | 14 | 0 |

Implications:

* Test scores mostly measure answering **new questions about images already seen in training**, not
  generalisation to new patients or images. They are optimistic with respect to clinical use.
* This is a property of the benchmark, shared by published VQA-RAD results, so the official split is
  still useful for comparison with the literature.
* The new validation strategy removes image overlap between **train and validation** only. It does
  **not** remove the train/test overlap, and this repository does not claim that the benchmark has
  been corrected. A stricter image-disjoint test protocol is listed as future work.
