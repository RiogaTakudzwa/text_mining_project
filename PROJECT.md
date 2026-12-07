# Does Machine Translation Preserve Sentiment?
### Classification and clustering of original vs. machine-translated parliamentary speech

**Course:** Text Mining and Search (TM&S), Università Milano-Bicocca, 2026–27
**Core tasks:** (1) Text classification, (2) Text clustering
**Status:** Proposal sent to Prof. Viviani / S. Molari for feedback (7 Dec 2026). Dataset not yet registered in the course Sheet.

---

## 1. Research question

When parliamentary speech is machine-translated into English, does it keep its sentiment?

We break this into two parts, one for each core task:

- **RQ1 (classification):** Does the sentiment label survive translation? Compare classifier performance against human gold labels on originals vs. their English translations, and how often the predictions for each pair agree.
- **RQ2 (clustering):** Do an original and its translation end up in the same place in representation space? Compare clusterings of originals and translations in several representation spaces.

### Hypotheses (state these before running anything)
- **H1:** MT shifts sentiment toward *neutral* (it weakens hedges, intensifiers, irony and politeness formulas).
- **H2:** Because Czech is mostly negative and Slovenian mostly neutral, H1 should show up as large negative→neutral changes in Czech and little visible change in Slovenian.
- **H3:** General semantic embeddings (LaBSE, trained on translation pairs) keep pairs together almost by design. Sentiment-tuned embeddings (fine-tuned XLM-R) keep them together less often. If so, translation preserves *meaning* while shifting *sentiment*.

---

## 2. Data

### 2.1 Primary: ParlaSent
- Source: `classla/ParlaSent` (Hugging Face). Licence: **CC BY-SA 4.0**
- Paper: Mochtak, Rupnik & Ljubešić (2023), arXiv:2309.09783
- Sentence-level sentiment from national parliaments, labelled by two annotators plus a reconciliation step.
- Fields used: `sentence`, `label` (Negative/Neutral/Positive), `split`, `country`, `document_id`, `sentence_id`

| Subset | Rows | Neg / Neu / Pos | Positives in test | Raw annotator agreement |
|---|---|---|---|---|
| **CZ** | 2,600 | 54% / 33% / 13% | 48 | 0.77 |
| **SL** | 2,600 | 39% / 54% / 7% | **25** | 0.74 |
| EN (UK, control) | 2,600 | 49% / 26% / 25% | — | 0.78 |

Splits are 2054 / 180 / 366 (train/dev/test) in every subset.

**Checked:** the EN and CZ subsets are *independent corpora*, not translations of each other (no shared sentence IDs or speakers). We produce the translated pairs ourselves.

**Known quirk:** in the EN subset, the `ruling` field is "Opposition" for 2,511/2,600 rows, which looks like a coding artefact. Don't use it.

### 2.2 Why Czech and Slovenian
- **Linguistic coverage:** one West Slavic language (CZ) and one South Slavic language (SL).
- **CZ over SK:** Czech and Slovak are very close, so using both would be redundant. Czech also has more tooling (Stanza/spaCy, MT data).
- **Excluding BCS:** the subset mixes Bosnian, Croatian and Serbian. MT needs a source-language code for each sentence, so variety-ID errors would be confounded with translation effects.
- **Contrasting label distributions** (CZ mostly negative, SL mostly neutral) give us a built-in test of H2.

### 2.3 Translations (produced by us)
- Main MT system: **NLLB-200 (600M distilled)**, source codes `ces_Latn` / `slv_Latn` → `eng_Latn`
- Optional: M2M-100 (418M) and OPUS-MT, to test whether results depend on the MT system
- Inference only, no training. Store every translation alongside its source ID, MT model and decoding parameters.

### 2.4 Optional: unlabelled ParlaMint sentences (for clustering only)
- ParlaMint-CZ and ParlaMint-SI (CLARIN), same parliaments and domain
- 10–20k extra sentences per language, translated in the same way
- Used only for the pair-based clustering metrics, which need no gold labels

### 2.5 Native-English control
ParlaSent EN shows how hard *English* is to classify. It is **not** a parallel reference, because it's a different parliament (UK).

---

## 3. Method

### 3.1 Preprocessing (only where appropriate)
- **Sparse models:** tokenisation, lowercasing, stop-word removal, lemmatisation (Stanza for CZ/SL; spaCy or Stanza for EN).
- **Transformers:** raw text, no stop-word removal or lemmatisation. Justify this in the report: it would destroy the context the model relies on.
- Document which steps help or hurt each model (the brief asks for this explicitly).

### 3.2 Task 1: Classification (RQ1)

| | Model | Representation |
|---|---|---|
| **Baseline** | Logistic regression, **one model per language** (CZ, SL, EN) | TF-IDF (word + char n-grams) |
| **Alternative** | Fine-tuned **XLM-RoBERTa-base**, one model for every language | Contextual |
| *(Reference)* | Published XLM-R-ParlaSent results | — |

- A sparse model can't work across languages, so translations are scored by the EN TF-IDF model. Discuss this.
- **XLM-R training data:** all ParlaSent subsets (BCS, CZ, EN, SK, SL and the two additional test sets), *excluding* the held-out CZ/SL fold.

**Evaluation**
- Macro-F1 against gold labels on (a) originals, (b) translations, (c) native EN
- Cohen's κ between the predictions for each original and its translation
- Confusion matrix of label changes, original → translation
- McNemar test on whether each prediction is right or wrong (paired)
- Bootstrap 95% CIs on F1 and κ

### 3.3 Task 2: Clustering (RQ2)

| | Algorithm | Space |
|---|---|---|
| **Baseline** | k-means | TF-IDF + truncated SVD, **separately** per language (originals vs. translations) |
| **Alternative A** | k-means (and HDBSCAN) | **LaBSE** sentence embeddings, originals and translations together |
| **Alternative B** | k-means | **Fine-tuned XLM-R** embeddings ([CLS] / mean-pooled), out-of-fold only |

**Evaluation**
- **Pair co-assignment rate:** % of (original, translation) pairs in the same cluster (joint spaces only)
- **ARI** between the clustering of originals and the clustering of translations (all spaces)
- **NMI** against gold sentiment labels (labelled data only)
- Silhouette, and stability across random seeds
- k = 3 as the main setting (matches the label set). Also try k ∈ {5, 10, 20} for robustness.

**Note for the report:** clustering in the fine-tuned XLM-R space partly reproduces the classifier's own labels by design. State this up front.

### 3.4 Evaluation protocol and leakage rules ⚠️
1. **5-fold stratified CV** over all 2,600 sentences per language, so every sentence gets an out-of-fold prediction. Each fold holds out a dev split for model selection: train / select / evaluate stay separate, as the brief requires.
2. **Never score the translation of a sentence the classifier was trained on.** Its translation shares that content.
3. Use only **out-of-fold** XLM-R embeddings for Alternative B clustering.
4. **No back-translation augmentation.** Translation is the variable we're studying.
5. Fix random seeds and log every configuration.

---

## 4. Repository structure (proposed)

```
tms-mt-sentiment/
├── README.md               # install + run instructions, versions, external downloads
├── requirements.txt
├── configs/                # YAML per experiment (model, seed, k, MT system)
├── data/
│   ├── raw/                # ParlaSent jsonl (not committed; download script)
│   ├── translations/       # MT output + metadata
│   └── folds/              # fixed CV fold assignments
├── src/
│   ├── data.py             # loading, fold creation
│   ├── preprocess.py       # per-language sparse preprocessing
│   ├── translate.py        # NLLB / M2M-100 / OPUS-MT inference
│   ├── classify_sparse.py  # TF-IDF + LR
│   ├── classify_xlmr.py    # XLM-R fine-tuning (CV)
│   ├── embed.py            # LaBSE + XLM-R embeddings
│   ├── cluster.py          # k-means / HDBSCAN
│   └── evaluate.py         # F1, κ, McNemar, bootstrap, ARI, NMI, co-assignment
├── notebooks/              # EDA, error analysis, figures
├── results/                # metrics (CSV/JSON), figures
└── report/                 # report + slides (PowerPoint, required)
```

---

## 5. Task list

### Phase 0: Admin
- [ ] Wait for professor's feedback on the proposal; adjust scope if needed
- [ ] Register group + dataset in the course Google Sheet (max 2 groups per dataset)
- [ ] Set up repo, environment, `requirements.txt`, README skeleton

### Phase 1: Data
- [ ] Download script for ParlaSent (all subsets)
- [ ] EDA: label distributions, sentence lengths, agreement per subset
- [ ] Create and save fixed 5-fold stratified splits for CZ and SL
- [ ] Translate CZ and SL → EN with NLLB-600M; save with metadata
- [ ] Spot-check translation quality (sample ~30 pairs per language)
- [ ] *(Optional)* Translate with M2M-100 / OPUS-MT
- [ ] *(Optional)* Extract and translate unlabelled ParlaMint-CZ/SI sentences

### Phase 2: Classification
- [ ] Preprocessing pipelines per language (sparse only)
- [ ] TF-IDF + LR baseline per language; tune on dev folds
- [ ] XLM-R fine-tuning with CV (training on all ParlaSent languages minus the held-out fold)
- [ ] Predictions on originals, translations and native EN
- [ ] Metrics: macro-F1, κ, label-change matrix, McNemar, bootstrap CIs
- [ ] Compare with published ParlaSent results

### Phase 3: Clustering
- [ ] TF-IDF + SVD + k-means (separate per language) → ARI
- [ ] LaBSE embeddings → joint k-means / HDBSCAN → co-assignment, ARI, NMI
- [ ] Out-of-fold XLM-R embeddings → joint k-means → same metrics
- [ ] Robustness over k and seeds
- [ ] 2D visualisation (UMAP/t-SNE) of pairs, coloured by language and label

### Phase 4: Analysis and write-up
- [ ] Test H1–H3; error analysis of label changes (qualitative examples)
- [ ] Discuss limitations (see §6)
- [ ] Report: problem, data, preprocessing/representations, models, experiments, results, limitations
- [ ] Document all pretrained models and external resources and their licences
- [ ] PowerPoint slides for the oral exam
- [ ] Share everything in the Google Drive folder ≥ 7 days before the written exam

---

## 6. Known limitations (to discuss in the report)
- No human reference translations, so MT quality is only spot-checked.
- One main MT system unless the optional extras are done.
- Labels are per sentence, so the context of the whole speech is lost.
- Few Slovenian positives (181 in total), so positive-class results are noisy even with CV.
- Annotator agreement (0.74–0.77) caps achievable F1. SL's lower agreement means the CZ/SL gap is not purely a translation effect.
- The native EN control comes from a different parliament.
- Clustering in the fine-tuned model's space is partly circular.

---

## 7. Resources

**Datasets**
- ParlaSent: https://huggingface.co/datasets/classla/ParlaSent (CC BY-SA 4.0)
- ParlaMint (optional): CLARIN.SI repository

**Pretrained models**
- `xlm-roberta-base`
- `facebook/nllb-200-distilled-600M` (optional: `facebook/m2m100_418M`, Helsinki-NLP OPUS-MT)
- `sentence-transformers/LaBSE`
- Reference: XLM-R-ParlaSent (CLASSLA)

**Libraries**
`transformers`, `datasets`, `sentence-transformers`, `scikit-learn`, `stanza`/`spacy`, `statsmodels` (McNemar), `umap-learn`, `hdbscan`, `pandas`, `matplotlib`

**References**
- Mochtak, M., Rupnik, P. & Ljubešić, N. (2023). *The ParlaSent Multilingual Training Dataset for Sentiment Identification in Parliamentary Proceedings.* arXiv:2309.09783
- Erjavec, T. et al. (2022). *The ParlaMint corpora of parliamentary proceedings.* Language Resources and Evaluation.
- Feng, F. et al. (2022). *Language-agnostic BERT Sentence Embedding (LaBSE).* ACL.
- NLLB Team (2022). *No Language Left Behind.* arXiv:2207.04672
