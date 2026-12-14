# Experimental results and model evaluation

During the PFE, Rihem Messai and Sahar Bahloul trained and evaluated a large set of Med-VQA models
in Google Colab: closed-question classifiers and generative models, with several image encoders,
biomedical text encoders, fusion strategies and decoders, on VQA-RAD and Path-VQA. The runs are
indexed in the project's experiment sheet (tab "our Evaluation"), each row linking to its Colab
notebook. This page gathers the results and states, for each number, **where it comes from**:

* **verified**: read in the saved outputs of the linked notebook (the evaluation cell printed it);
* **reported**: written in the PFE report or the experiment sheet, but not found in an accessible
  notebook output.

The audit downloaded 171 linked notebooks: 106 were readable, 49 returned "not found" and 16 were
not notebooks. Numbers were not recomputed; they are copied from the outputs.

The organized PyTorch implementation in this repository has **not been retrained yet**; none of the
numbers below comes from it.

## 1. Evaluation protocol of the PFE experiments

| Item | Protocol |
|---|---|
| Dataset | VQA-RAD, original release: 3,064 training and 451 test questions (179 open, 272 closed) |
| Overall setting | one model trained on all training questions, evaluated on the 451 test questions |
| Open-ended setting | a separate model trained on the open training questions, evaluated on the open test questions |
| Closed-ended setting | classification models (answer classes) trained and evaluated on the closed questions |
| Metrics | exact-match accuracy, BLEU, ROUGE-L, Jaccard, token F1 (generation); accuracy, precision, recall, F1 (classification) |
| Training | Adam, learning rate 1e-4, 10 or 20 epochs, batch size 2 to 16, single Colab GPU |
| Validation | no separate validation set; configurations were compared on the test set |

In the generative notebooks, the fused image-question representation was passed to T5 as numbers
written in the text prompt (see [audit.md](audit.md)); the organized implementation replaces this
with `inputs_embeds`.

## 2. Retained generative model: ViT-Large + BlueBERT + co-attention + T5-Large

### Reported only (PFE report and sheet, not found in notebook outputs)

PFE report, tables 3.5 and 14, and the "our model" row of the experiment sheet:

| Question type | Accuracy | BLEU | ROUGE-L | Jaccard | F1 |
|---|---:|---:|---:|---:|---:|
| Open-ended | **57.43 %**† | 31.24 % | 69.54 % | 49.01 % | 49.70 % |
| Overall | **60.98 %** | 34.10 % | 64.77 % | 53.15 % | 53.96 % |
| Closed-ended (classification model, section 4) | **75.70 %** | | | | |

† Reported in the PFE report and the sheet, **not verified**: this value was not found in the
outputs of any accessible notebook (section 6).

These values could not be traced to a single notebook output (see section 6). They are kept
separate from the verified runs below.

### Verified in notebook outputs

ViT-Large (`google/vit-large-patch16-224`) + BlueBERT (`bionlp/bluebert_pubmed_mimic_uncased_L-12_H-768_A-12`)
+ bidirectional co-attention + T5-Large, VQA-RAD, values printed by the notebooks:

| Run (notebook, sheet cell) | Epochs | Batch | Overall Acc | BLEU | ROUGE-L | F1 | Open Acc | BLEU | ROUGE-L | F1 | Model evaluated |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `1aL_4kWl…` (F51) | 10 | 2 | **60.75 %** | 0.3297 | 0.6361 | 0.5211 | – | – | – | – | final epoch |
| `1lnbiR4m…` (H80) | 20 | 16 | **60.75 %** | 0.3324 | 0.6386 | 0.5261 | 38.55 % | 0.2756 | 0.4493 | 0.3838 | best epoch on test |
| `1-C17gW6…` (F53) | 10 | 16 | 59.20 % | 0.3222 | 0.6213 | 0.5122 | (53.22 %)¹ | 0.2984 | 0.5587 | 0.4704 | final epoch |
| `16qZ4lMX…` (F52) | 20 | 16 | 58.31 % | 0.3279 | 0.6176 | 0.5200 | – | – | – | – | test monitored per epoch |
| `1AWGBj6I…` (F50, frozen encoders) | 10 | 2 | 37.43 % | 0.2835 | 0.4528 | 0.4031 | 33.52 % | 0.2519 | 0.4101 | 0.3590 | final epoch |

¹ In this notebook the model trained on open questions is evaluated on the full test set (451
questions), so this value is not an open-question score.

**F51 and H80 both print 60.75 %, but they are not equivalent.** F51 evaluates the model obtained
after its last (10th) epoch, without looking at the test set during training: it is the cleaner of
the two measurements. H80 evaluates the test set after every epoch and keeps the epoch with the best
test accuracy, so its 60.75 % is a best-of-20 value chosen on the test set and is optimistic. The
two runs also differ in epochs, batch size and image normalisation (H80 uses CLIP statistics).

Overall accuracy of about **60 %** on VQA-RAD is obtained by several runs of this architecture.
Freezing the encoders drops it to 37 %, which shows the benefit of fine-tuning them.

## 3. Comparison of generative variants (verified)

Same pipeline and protocol; only the named components change.

| Variant | Notebook (sheet) | Overall Acc | BLEU | ROUGE-L | F1 | Open Acc | Open F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| ViT-Large + **BlueBERT** + co-attention + T5-Large | `1aL_4kWl…` (F51) | **60.75 %** | 0.3297 | 0.6361 | 0.5211 | – | – |
| ViT-Large + **BioLinkBERT-base** + co-attention + T5-Large | `1e9YekLy…` (F62) | **60.75 %** | 0.3280 | 0.6400 | 0.5171 | 40.22 % | 0.4237 |
| ViT-Large + **BioMed-RoBERTa-base** + co-attention + T5-Large | `16Y5yIaK…` (F61) | 58.76 % | 0.3386 | 0.6196 | 0.5330 | 40.78 % | 0.4216 |
| **ViT-Base** + BERT-base + cross-attention + T5-Large | `1pEMrpoI…` | 58.54 % | 0.3093 | 0.6105 | 0.4880 | – | – |
| ViT-Large + Clinical ModernBERT + co-attention + **T5-Base** | `1apY0wSr…` (F63) | 54.77 % | 0.3010 | 0.5826 | 0.4812 | 32.96 % | 0.3647 |
| ViT-Large + BlueBERT + co-attention + T5-Large, **frozen encoders** | `1AWGBj6I…` (F50) | 37.43 % | 0.2835 | 0.4528 | 0.4031 | 33.52 % | 0.3590 |
| **ViT-Base + PubMedBERT + unidirectional cross-attention** + T5-Large | `1qd8Yi3p…` | 62.53 %² | 0.3466 | 0.6572 | 0.5494 | – | – |

² Best of 20 epochs, chosen on the test set (the notebook saves the checkpoint with the highest
test accuracy); this is the best overall score quoted in the report.

What these comparisons show:

* **Decoder size**: the only T5-Base run of this group is about 6 points below the T5-Large runs
  overall (its text encoder also differs), in line with the decoder comparison of the PFE report
  (table 3.5).
* **Biomedical text encoders** (BlueBERT, BioLinkBERT, BioMed-RoBERTa) reach similar overall scores
  (58.8–60.8 %); with single runs, these differences are too small to rank them.
* **ViT-Large vs. ViT-Base**: ViT-Large runs reach 60.75 % against 58.54 % for the ViT-Base +
  BERT-base run, a small gap that also mixes in the change of text encoder.
* **Fine-tuning the encoders** is necessary (37 % when frozen).
* **Open-ended questions are much harder** than the overall mix: the verified open-question
  accuracies are 33–41 %, versus 55–63 % overall (fine-tuned encoders), because the overall score includes the
  yes/no questions.

The report also compares fine-tuned general vision-language models (CLIP, GIT, BLIP, ViLT, table
3.2) and the decoder BioBART; those notebooks were not re-checked here.

## 4. Closed-ended questions: classification models

| Model | Source | Closed accuracy | Other metrics |
|---|---|---:|---|
| ViT-Base + BlueBERT + bidirectional co-attention + classification head, 10 epochs | **verified**, notebook `13fUPLVJ…` (272 closed test questions) | **75.74 %** (final epoch; 76.10 % at epoch 9) | precision 0.795, recall 0.757, F1 0.776 |
| ViT-Large + BlueBERT + co-attention + MLP, last 4 layers trainable | reported, PFE report table 13 | **75.70 %** | |
| Same model, all layers trainable | reported, PFE report table 13 | 70.22 % | |

Hyper-parameter studies **reported** in the PFE (appendix A.1, not re-checked in notebook outputs) on this classifier: 4 trainable
layers in each encoder (best 75.7 %), dropout 0.3 (best 0.757), and 10 epochs (0.757; 0.753 after
20 epochs). The report also compares these results with published methods (tables 3.7 and 3.8).

## 5. Path-VQA (reported only)

PFE report, table 3.6, ViT-Large + BlueBERT + cross-attention + T5-Large: open-ended accuracy
16.8 % and BLEU 11.5 %; overall accuracy above 50 % and BLEU 31.75 %.

**Not verified:** the Path-VQA notebooks of the retained model linked from the index are no longer
accessible (see [audit.md](audit.md)), so these values rest on the report alone.

## 6. Consistency notes

* **57.43 % (open-ended)** is stated in the report and the sheet but was not found in the outputs of
  any of the 106 readable notebooks; it may come from one of the notebooks that are no longer
  accessible. The verified open-question scores of this architecture are lower (38.55 % in H80).
* **60.98 % (overall)** matches the printed overall accuracy of notebook `1qd8Yi3p…`, which uses
  ViT-Base + PubMedBERT; the verified overall accuracy of the ViT-Large + BlueBERT + T5-Large runs
  is 60.75 %.
* The sheet labels notebook F51 "20 epoch", but its code and printed losses show 10 epochs with
  batch size 2.
* The sheet's batch-size study (batch 2, 8, 16) could not be matched consistently to notebook
  outputs; for example its "batch 2, open" values equal the footnoted F53 value above.

## 7. Limitations of the PFE evaluation

These points do not erase the experimental work, but they define how far the numbers can be read:

* **No validation set.** Configurations and some checkpoints (H80, F52, `1qd8…`) were chosen using
  the test set, so the best scores are optimistic. Runs evaluated at the final epoch (F50, F51,
  F53, F61–F63) are not affected by checkpoint selection.
* **Image overlap.** All 203 VQA-RAD test images also appear in the training file
  ([datasets.md](datasets.md)), so the scores measure answering new questions about seen images.
* **Fusion passed as text.** In the generative notebooks, the fused vector reached T5 as about 30
  rounded numbers in the prompt, computed without gradient; most of the multimodal signal was
  therefore not used by the decoder.
* **Single runs.** Each configuration was trained once; differences of one or two points are within
  run-to-run variation.

## 8. Trained weights and their compatibility

The generative runs saved their weights to Google Drive (for example
`vqa_model_finetuned_OverAll_T5-large.pth`); those files are not in the PFE folder. The original
Streamlit interface uses other checkpoints: a closed-question classifier and a BlueBERT + ViT-Large +
**T5-Base** concatenation model, plus one corrupt file. None of them matches the architecture or the
checkpoint format of the organized implementation, so **no PFE checkpoint is loaded by this
repository**.

## 9. Organized PyTorch implementation: status

The organized implementation re-implements the retained architecture with the fixes above
(`inputs_embeds`, image-level validation split, selection on validation only) and passes its
software tests (random weights, see the README). **It has not been retrained yet**; its results will
be added here from `python -m medvqa.evaluation.evaluate` and are not expected to equal the PFE
numbers, since the protocol is stricter.

## 10. Planned experiments

1. Train the organized implementation with the shipped configuration and evaluate once on test.
2. Ablation without co-attention, to measure the fusion's contribution with `inputs_embeds`.
3. Learning rates and number of unfrozen encoder layers, chosen on validation.
4. Fusion depth (1, 2, 4 blocks).
5. Constrained yes/no decoding for closed questions.
6. Medical vision encoders (e.g. BiomedCLIP) and parameter-efficient fine-tuning (LoRA).
7. An image-disjoint test protocol for VQA-RAD.
