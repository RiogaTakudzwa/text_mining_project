# Appendix A: Resources and licences

> Draft, 2026-12-16 (Takudzwa). Sources: DECISIONS D02, D12, D18–D20, D24, O7; `configs/`; `requirements.txt`;
> `data/translations/LICENSE`. Licences checked on 2026-12-16 against the Hugging Face model and dataset cards, the
> installed package metadata, the Stanza documentation and the Universal Dependencies treebank READMEs.

Every resource below was used for non-commercial academic work only. Tables A.1–A.3 list what we used and under which
licence; the last part says what this project redistributes and under which terms.

## A.1 Data

*Table A.1. Dataset.*

| Resource | Version | Licence | How we used it |
|---|---|---|---|
| ParlaSent (Mochtak, Rupnik & Ljubešić, 2023), `classla/ParlaSent` | Hugging Face revision `0587c2b` | CC BY-SA 4.0 | Czech, Slovenian and English subsets: training and evaluation. Slovak, BCS and the two additional test sets: training only (Section 5.1). |

## A.2 Pretrained models

*Table A.2. Pretrained models. Hugging Face models are pinned to the commit shown (Appendix B); the three LLMs ran
locally in LM Studio, named by their LM Studio key.*

| Model | Source | Licence | How we used it |
|---|---|---|---|
| XLM-RoBERTa base | `FacebookAI/xlm-roberta-base` @ `e73636d` | MIT | fine-tuned sentiment classifier (Section 4.3); its out-of-fold vectors as a clustering space |
| LaBSE | `sentence-transformers/LaBSE` @ `836121a` | Apache 2.0 | sentence embeddings for clustering; source–translation similarity check (Section 3.3) |
| MADLAD-400 3B MT | `google/madlad400-3b-mt` @ `fa184c6` | Apache 2.0 | main MT system: every Czech, Slovenian, Slovak and BCS sentence (D20, D22) |
| NLLB-200 distilled 600M | `facebook/nllb-200-distilled-600M` @ `f8d333a` | **CC BY-NC 4.0** | second, weaker MT system: every Czech and Slovenian sentence (D12, D20) |
| NLLB-200 3.3B | `facebook/nllb-200-3.3B` @ `1a07f7d` | **CC BY-NC 4.0** | MT comparison only, 200 sentences (D20) |
| Gemma 4 12B, instruction-tuned, QAT | LM Studio `google/gemma-4-12b-qat` | Apache 2.0 | MT comparison only, 200 sentences (D20); judge candidate (D19) |
| Ministral 3 14B Reasoning | LM Studio `mistralai/ministral-3-14b-reasoning` | Apache 2.0 | judge candidate (D19) |
| Qwen3.8 27B | LM Studio `qwen3.8-27b-gsq-rco` | Apache 2.0 | translation fidelity judge (D19, D20, D23) |
| Stanza pipelines: Czech `pdtc`, Slovenian and English `combined` | Stanza 1.15 defaults | not stated; see below | tokenisation, part of speech and lemmas for the sparse models (D24) |
| spaCy stop-word lists, Czech, Slovenian, English | spaCy 3.8.18 | MIT | stop-word removal variant of the sparse models (D24) |

The three LLMs are quantised GGUF releases of the base models, and each keeps its base model's licence: Gemma from
`lmstudio-community/gemma-4-12B-it-QAT-GGUF` (base `google/gemma-4-12B-it-qat-q4_0-unquantized`), Ministral from
`lmstudio-community/Ministral-3-14B-Reasoning-2512-GGUF` (base `mistralai/Ministral-3-14B-Reasoning-2512`), Qwen from
`ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF` (base `Qwen/Qwen3.8-27B`).

**Stanza's pipelines and their training data.** Stanza's code is Apache 2.0, but its documentation states no licence for
the pretrained pipelines. They are trained on Universal Dependencies treebanks, two of which are non-commercial:

- Czech `pdtc`: UD Czech-PDTC (Prague Dependency Treebank – Consolidated), **CC BY-NC-SA 4.0**.
- Slovenian `combined`: UD Slovenian-SSJ and Slovenian-SST, both CC BY-SA 4.0, with the Sloleks lemma dictionary
  (CC BY-SA 4.0) and the SUK corpus.
- English `combined`: UD English-EWT (CC BY-SA 4.0), English-GUM (**CC BY-NC-SA 4.0**), English-GUMReddit (CC BY 4.0),
  English-PUD (CC BY-SA 3.0) and English-Pronouns (CC BY-SA 4.0), with the SPECIALIST Lexicon (US National Library of
  Medicine terms).

We only run these pipelines; their output (tokens and lemmas) is cached locally and not redistributed.

**Not used.** The released XLM-R-ParlaSent model was never run, because it was trained on sentences in our test folds
(D21); its published results are quoted as context only (Section 4.3).

## A.3 Software and services

*Table A.3. Software. Versions as pinned in `requirements.txt` (SciPy, a dependency of scikit-learn, as installed);
licences from the installed package metadata.*

| Software | Version | Licence | Role |
|---|---|---|---|
| Python | 3.12.3 | PSF License | |
| PyTorch | 2.11.0 (CUDA 12.8 build) | BSD-3-Clause | model training and inference |
| Transformers | 5.27.0 | Apache 2.0 | XLM-R, MADLAD-400, NLLB-200 |
| Sentence-Transformers | 6.3.0 | Apache 2.0 | LaBSE |
| Datasets, Accelerate, SentencePiece | 5.2.0, 1.16.0, 0.2.3 | Apache 2.0 | data loading, training, tokenisation |
| scikit-learn | 1.9.1 | BSD-3-Clause | TF-IDF, logistic regression, k-means, HDBSCAN, metrics |
| umap-learn | 0.6.0 | BSD-3-Clause | dimension reduction before HDBSCAN; figures |
| Stanza | 1.15.1 | Apache 2.0 | preprocessing for the sparse models |
| spaCy | 3.8.18 | MIT | stop-word lists |
| SciPy | 1.18.1 | BSD-3-Clause | exact binomial test (McNemar) |
| pandas, NumPy, PyArrow | 3.1.2, 2.5.5, 26.0.1 | BSD-3-Clause; BSD-3-Clause; Apache 2.0 | data handling |
| Matplotlib | 3.11.2 | Matplotlib License (PSF-based) | figures |
| httpx, pydantic, PyYAML | 0.29.0, 2.14.4, 6.0.4 | BSD-3-Clause; MIT; MIT | calls to the local LLM server; structured judge output; configs |
| LM Studio | desktop application | proprietary, free to use under its terms | serving the three local LLMs |

**AI assistance.** Claude Opus 5.5 (Anthropic), used through Claude Code, read the 20 calibration controls in their
source language and gave the reference verdicts the judges were compared against (D19, `judge/control_review.csv`). No
other experimental output comes from it: the fidelity judgments that enter the results are Qwen3.8 27B's.
**[TO DECIDE (both): whether and how to state the use of Claude Code for writing code and drafting the report, as the
course rules require.]**

## A.4 What this project redistributes

- **Machine translations** (`data/translations/`): derivative work of ParlaSent, released under CC BY-SA 4.0 with
  attribution (`data/translations/LICENSE`; open item O7). The NLLB-200 translations come from models released under
  CC BY-NC 4.0; the licence note says so and asks that they be used for non-commercial purposes only.
- **Judge outputs** (`data/translations/*/judge/`): they quote the ParlaSent source sentences and translations, so the
  same licence applies.
- **Fold assignments, predictions, metrics, out-of-fold XLM-R vectors and figures** (`data/folds/`, `results/`): sentence
  identifiers, labels and numbers, with no sentence text.
- **Not redistributed:** the ParlaSent files themselves (the `data` stage downloads them at the pinned revision), model
  weights, and the Stanza cache.
- **Our code:** **[TO DECIDE (both): the repository has no licence file yet.]**
