# Report outline

**Working title:** *Does Machine Translation Preserve Sentiment? Classification and Clustering of Original vs. Machine-Translated Parliamentary Speech*

How to use this file: each section lists what it must contain, where the content comes from (`Dxx` = [DECISIONS.md](../docs/DECISIONS.md),
`results/...` = metric files), and the figures and tables it needs. Fill sections in as the work progresses, then move them into the final report format.

---

## Coverage of the brief

| Requirement from the brief | Section |
|---|---|
| Problem | 1 |
| Data, subset justification, sampling criteria | 3 |
| Preprocessing / representations (what helps or hurts each model) | 4.1–4.2 |
| Models: baseline vs. meaningful alternative (mandatory) | 4.3–4.4 |
| Separate training / model selection / final evaluation, no leakage | 5.1–5.2 |
| Metrics appropriate to the task | 5.3 |
| Results | 6 |
| Critical discussion: failure cases, dataset biases, reasons for differences | 7 |
| Limitations | 8 |
| Pretrained models, external resources, licences | Appendix A |
| Reproducibility | Appendix B |

---

## Abstract (~150 words, written last)
Research question, data, the two tasks, headline numbers for RQ1 and RQ2, and the main conclusion on H1–H3.

## 1. Introduction
- Motivation: MT as a preprocessing step in multilingual text mining (e.g. translating to English, then applying English tools), and why sentiment might not survive it.
- RQ1 (classification) and RQ2 (clustering).
- Hypotheses H1–H3, **stated before the results**.
- Contributions (3 bullets) and roadmap.

## 2. Related work
- ParlaSent and XLM-R-ParlaSent (Mochtak et al., 2023).
- Sentiment preservation under MT and cross-lingual sentiment transfer (_to research_).
- Multilingual sentence embeddings: LaBSE (Feng et al., 2022).
- MT systems used: NLLB (NLLB Team, 2022).

## 3. Data
### 3.1 ParlaSent
- Source, licence (CC BY-SA 4.0), annotation procedure, fields used. D08 (`ruling` field).
- **Table 1:** rows, label distribution and annotator agreement per subset (from the EDA notebook).
### 3.2 Subset selection and sampling
- Why CZ + SL, why not BCS or SK (D01). Why EN is a control and not a parallel reference.
- Whether any subsampling was done, and the criteria if so (the brief asks for this explicitly).
### 3.3 Machine translation
- System and decoding settings (D02, O6), what metadata is stored, the optional extra systems.
- Spot-check procedure and findings: ~30 pairs per language, with a few illustrative examples.
### 3.4 Exploratory analysis
- **Figure 1:** label distributions; sentence-length distributions for originals vs. translations.

## 4. Methods
### 4.1 Preprocessing
- Sparse pipeline per language (tokenisation, lowercasing, stop-words, lemmatisation with Stanza/spaCy).
- Transformers get raw text (D04).
- **Ablation:** which steps help or hurt the sparse baseline (table).
### 4.2 Representations
- TF-IDF (word + char n-grams), TF-IDF + truncated SVD, LaBSE, fine-tuned XLM-R (CLS vs. mean pooling).
### 4.3 Classification models (RQ1)
- Baseline: TF-IDF + LR per language (D05). Alternative: XLM-R-base fine-tuned on all ParlaSent subsets except the held-out folds. Optional: the translate-train condition (O5).
- Hyperparameter search space and selection criterion (dev macro-F1).
### 4.4 Clustering (RQ2)
- Baseline: TF-IDF + SVD + k-means, per language. Alternative A: LaBSE, joint space. Alternative B: out-of-fold XLM-R embeddings.
- k = 3 main setting, robustness k ∈ {5, 10, 20} (D07); HDBSCAN parameters.
- State that Alternative B is partly circular, and say so up front.

## 5. Experimental setup
### 5.1 Evaluation protocol
- 5-fold stratified (grouped?) CV (D03, O1, O2). How the dev split is drawn (O3). **Figure 2:** diagram of a single fold showing train/dev/test for originals, translations and EN.
### 5.2 Leakage prevention
- Never score the translation of a training sentence; out-of-fold embeddings only; no back-translation (D06); no published checkpoint on our folds (O4); the automated leakage check in data.py.
### 5.3 Metrics and statistical tests
- Classification: macro-F1, Cohen's κ between original and MT predictions, label-change matrix, McNemar (paired correctness), bootstrap 95% CIs.
- Clustering: pair co-assignment, ARI (original vs. MT clusterings), NMI vs. gold, silhouette, stability across seeds.
- Why each metric fits its question (one sentence each).
### 5.4 Implementation details
- Hardware (RTX 5060 Ti 16 GB), library versions, seeds, runtimes.

## 6. Results
### 6.1 RQ1: Does the sentiment label survive translation?
- **Table 2:** macro-F1 [95% CI] × {sparse, XLM-R} × {CZ orig, CZ MT, SL orig, SL MT, EN native}.
- **Table 3:** κ and McNemar p-values, original vs. MT.
- **Figure 3:** label-change matrices (original → MT prediction), CZ and SL side by side. This is the direct test of H1 and H2.
- Comparison with published ParlaSent numbers (with the caveats in O4).
### 6.2 RQ2: Do originals and translations land in the same place?
- **Table 4:** co-assignment, ARI and NMI per space (TF-IDF/SVD, LaBSE, XLM-R), k = 3.
- **Figure 4:** UMAP of the joint space, original–translation pairs linked, coloured by language and label.
- **Figure 5:** robustness over k and seeds.
### 6.3 Optional extras
- Other MT systems; ParlaMint unlabelled data.

## 7. Discussion
- **H1–H3:** supported or not, with the evidence for each.
- **Failure cases:** qualitative examples of label changes (irony, hedges, politeness formulas, negation), sampled from the label-change matrix.
- **Reasons behind performance differences:** sparse vs. contextual; CZ vs. SL; why LaBSE vs. XLM-R behave differently.
- **Dataset biases:** class imbalance (only 181 SL positives), parliamentary register, annotator agreement as a ceiling on F1, and the different parliament behind the EN control.

## 8. Limitations
Draw from PROJECT.md §6, plus anything we find during the work:
no reference translations; one main MT system; sentence-level labels without speech context; noisy positive class in SL;
annotator agreement differs between CZ and SL; EN control from a different parliament; circular clustering in Alternative B.

## 9. Conclusion and future work

## References

## Appendix A: Resources and licences
| Resource | Type | Licence | How we used it |
|---|---|---|---|
| ParlaSent | dataset | CC BY-SA 4.0 | training and evaluation |
| xlm-roberta-base | model | _check_ | fine-tuned |
| nllb-200-distilled-600M | model | _check (CC BY-NC 4.0?)_ | MT inference |
| LaBSE | model | _check_ | embeddings |
| Stanza / spaCy models | tools | _check_ | lemmatisation |

## Appendix B: Reproducibility
- Pointer to the README run instructions, the configs, the committed fold assignments, and the committed translations.
- The three run profiles (D10): which numbers a CPU-only reader can recompute, and which come from committed GPU outputs. Include rough runtimes for each profile on GPU and CPU.
