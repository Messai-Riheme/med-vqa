# Publication checklist

Tick every line before making the repository public.

## Consent and personal data

- [ ] **Both authors agree** to the publication (Rihem Messai and Sahar Bahloul).
      `CITATION.cff` and the README citation list both names: remove or edit them if consent is missing.
- [ ] The supervisors are not named in the repository. If you want to thank them, ask them first.
- [ ] Decide whether the **report PDF and slides** are published. They were deliberately **not**
      copied: the university may own or restrict them, they carry names and signatures, and the
      report contains the unverified results discussed in [audit.md](audit.md). If you publish them,
      add a note pointing to the audit.
- [x] Replace the repository URL placeholder in
      `notebooks/02_training.ipynb` with the real repository URL.
- [ ] The git author identity of your commits (`git config user.name/user.email`) is what you want
      to show publicly.

## Licences

| Item | Licence (as shown on its Hugging Face card, **re-check at publication time**) | Redistributed here? |
|---|---|---|
| This code | MIT (`LICENSE`); confirm that the licence choice suits you and your institution | yes |
| `google/vit-large-patch16-224` | Apache-2.0 | no (downloaded at run time) |
| `bionlp/bluebert_pubmed_mimic_uncased_L-12_H-768_A-12` | CC0-1.0 | no |
| `google-t5/t5-large` | Apache-2.0 | no |
| VQA-RAD | CC0-1.0 | **no**, converted locally by `scripts/prepare_data.py` |
| Path-VQA | MIT (derived from textbook figures; review the card) | **no** |
| Third-party repositories cloned in the PFE folder | not reviewed | **no code was copied** |

## Content hygiene

- [ ] No checkpoint, archive or dataset is tracked (`git ls-files | xargs ls -l` shows only small files).
- [ ] No API key, token or personal path is present: `git grep -n -i -E "hf_[A-Za-z0-9]{20,}|api[_-]?key|token|C:\\\\Users"`.
- [ ] The README states no number that is not in `results/`.
- [ ] Screenshots, if added, do not show real patient data. VQA-RAD images are de-identified
      public images; still avoid uploading anything else.
- [ ] The disclaimer "research prototype, not a medical device" is kept in the README and the app.

## Weights

- [ ] If you publish a checkpoint, host it on the Hugging Face Hub (not Git), add a model card
      with the training data, configuration, seed, metrics and limitations, and link it in the README.
