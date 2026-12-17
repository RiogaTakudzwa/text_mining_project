# Report outline

**Working title:** *Does Machine Translation Preserve Sentiment? Classification and Clustering of Original vs. Machine-Translated Parliamentary Speech*

How to use this file: each section lists what it must contain, where the content comes from (`Dxx` = [DECISIONS.md](../docs/DECISIONS.md),
`results/...` = metric files), and the figures and tables it needs. Fill sections in as the work progresses, then move them into the final report format.

**Drafts written so far** (in [sections/](sections/); each marks what is still **[TO FILL]**):
- [3.1 ParlaSent and 3.2 Subset selection](sections/3.1-3.2_data.md) (Table 1)
- [3.3 Machine translation](sections/3.3_machine_translation.md)
- [3.4 Exploratory analysis](sections/3.4_exploratory_analysis.md) (uses the audit figures)
- [4.3 Classification models: XLM-R](sections/4.3_xlmr.md)
- [5.1 Evaluation protocol and 5.2 Leakage prevention](sections/5.1-5.2_protocol_and_leakage.md)
- [6.1 RQ1: XLM-R results and error analysis](sections/6.1_h1_xlmr_and_error_analysis.md)
- [6.1 RQ1, continued: sparse baseline and baseline vs XLM-R](sections/6.1_sparse_and_summary.md) (Table 2 of the outline = Table 6.1g)
- [4.1 Preprocessing](sections/4.1_preprocessing.md) (with the ablation table)
- [4.3 Classification models: the sparse baseline](sections/4.3_sparse_baseline.md)
- [4.4 Clustering](sections/4.4_clustering.md)
- [6.2 RQ2: clustering results](sections/6.2_rq2_clustering.md)
- [Abstract](sections/0_abstract.md), [1 Introduction](sections/1_introduction.md), [2 Related work](sections/2_related_work.md)
- [4.2 Representations](sections/4.2_representations.md), [6.3 Representations compared](sections/6.3_representations.md)
- [7 Discussion](sections/7_discussion.md), [8 Limitations](sections/8_limitations.md), [9 Conclusion and future work](sections/9_conclusion.md)
- [5.4 Implementation details and tooling](sections/5.4_implementation_and_tooling.md), [Appendix A](sections/appendix_a_resources.md), [References](sections/references.md)
- The whole draft in one Word file: `report/draft.docx` (built by `report/tools/combine.py` and `convert.js`)
- [5.3 Metrics and statistical tests](sections/5.3_metrics.md)
- [Appendix B: Reproducibility](sections/appendix_b_reproducibility.md)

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
**Draft:** [sections/0_abstract.md](sections/0_abstract.md) (about 190 words).
Research question, data, the two tasks, headline numbers for RQ1 and RQ2, and the main conclusion on H1–H3.

## 1. Introduction
**Draft:** [sections/1_introduction.md](sections/1_introduction.md).
- Motivation: MT as a preprocessing step in multilingual text mining (e.g. translating to English, then applying English tools), and why sentiment might not survive it.
- RQ1 (classification) and RQ2 (clustering).
- Hypotheses H1–H3, **stated before the results**.
- Contributions (3 bullets) and roadmap.

## 2. Related work
**Draft:** [sections/2_related_work.md](sections/2_related_work.md). References checked in [sections/references.md](sections/references.md).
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
**Draft:** [sections/3.3_machine_translation.md](sections/3.3_machine_translation.md). Waits on the LLM judge's results.
- System and decoding settings (D02, D12), what metadata is stored, the optional extra systems.
- Transcriber notes removed before translation, kept as metadata (D14).
- Automatic failure flags: 91 of 5,176 flagged, kept rather than filtered (D16). **Tables 3.3a–b:** flags per language, flagged examples.
- LLM fidelity check, grounded in the source (D18): 100 random translations per language + every flagged one, calibrated with planted errors. Sentiment is not checked here: that is H1.
### 3.4 Exploratory analysis
- **Figures 2–4:** label mix, annotator agreement, sentence length (Figure 1, flagged translations by label, is in 3.3).

## 4. Methods
### 4.1 Preprocessing
- Sparse pipeline per language (tokenisation, lowercasing, stop-words, lemmatisation with Stanza/spaCy).
- Transformers get raw text (D04).
- **Ablation:** which steps help or hurt the sparse baseline (table).
### 4.2 Representations
**Draft:** [sections/4.2_representations.md](sections/4.2_representations.md) (D29). The three families of the brief: sparse (binary, TF, TF-IDF), static (aligned fastText, averaged), contextual (XLM-R, LaBSE); Table 4.2a.
### 4.3 Classification models (RQ1)
**Draft (XLM-R part):** [sections/4.3_xlmr.md](sections/4.3_xlmr.md). Five training setups, pooled and per language (D21, D22).
- Baseline: TF-IDF + LR per language (D05). Alternative: XLM-R-base fine-tuned on all ParlaSent subsets except the held-out folds. Optional: the translate-train condition (O5).
- Hyperparameter search space and selection criterion (dev macro-F1).
### 4.4 Clustering (RQ2)
- Baseline: TF-IDF + SVD + k-means, per language. Alternative A: LaBSE, joint space. Alternative B: out-of-fold XLM-R embeddings.
- k = 3 main setting, robustness k ∈ {5, 10, 20} (D07); HDBSCAN parameters.
- State that Alternative B is partly circular, and say so up front.

## 5. Experimental setup
### 5.1 Evaluation protocol
**Draft:** [sections/5.1-5.2_protocol_and_leakage.md](sections/5.1-5.2_protocol_and_leakage.md). Figure 2 still to draw.
- 5-fold CV instead of the official split (D03). Folds stratified and grouped by document and near-duplicate, made per language and combined; dev = a tenth of each fold's training part (D15). **Table 5.1:** fold composition. **Figure 5:** diagram of a single fold showing train/dev/test for originals, translations and EN.
### 5.2 Leakage prevention
- Never score the translation of a training sentence; out-of-fold embeddings only; no back-translation (D06); no published checkpoint on our folds (O4); the automated leakage check in data.py (D15).
- Classical track to confirm in the draft: TF-IDF/SVD/scalers fitted on each fold's training part only.
### 5.3 Metrics and statistical tests
- Classification: macro-F1, Cohen's κ between original and MT predictions, label-change matrix, McNemar (paired correctness), bootstrap 95% CIs.
- Clustering: pair co-assignment, ARI (original vs. MT clusterings), NMI vs. gold, silhouette, stability across seeds.
- Why each metric fits its question (one sentence each).
### 5.4 Implementation details and tooling
**Draft:** [sections/5.4_implementation_and_tooling.md](sections/5.4_implementation_and_tooling.md). Both machines, where each
model ran (MT, judge, XLM-R, LaBSE, Stanza) with settings and runtimes, seeds and determinism, and how AI assistance was
used. Open: Giorgio's machine, his use of AI tools, the clustering runtime after D27.

## 6. Results
### 6.1 RQ1: Does the sentiment label survive translation?
**Draft (XLM-R part and error analysis):** [sections/6.1_h1_xlmr_and_error_analysis.md](sections/6.1_h1_xlmr_and_error_analysis.md) (D22, D23). Its closing H1/H2 paragraph can move to Section 7.
- **Table 2:** macro-F1 [95% CI] × {sparse, XLM-R} × {CZ orig, CZ MT, SL orig, SL MT, EN native}.
- **Table 3:** κ and McNemar p-values, original vs. MT.
- **Figure 6:** label-change matrices (original → MT prediction), CZ and SL side by side. This is the direct test of H1 and H2. **Figures 7–9:** error analysis.
- Comparison with published ParlaSent numbers (with the caveats in O4).
### 6.2 RQ2: Do originals and translations land in the same place?
- **Table 4:** co-assignment, ARI and NMI per space (TF-IDF/SVD, LaBSE, XLM-R), k = 3.
- **Figure 11:** UMAP of the joint space, original–translation pairs linked, coloured by language and label.
- **Figure 10:** robustness over k and seeds. **Figures 12–13:** structure by k, dendrograms.
### 6.3 Representations compared
**Draft:** [sections/6.3_representations.md](sections/6.3_representations.md) (D29). Binary vs TF vs TF-IDF (Table 6.3a); averaged static vectors, plain and centred (Table 6.3b); translate-train across five representations.
### 6.4 Optional extras
- Other MT systems; ParlaMint unlabelled data.

## 7. Discussion
**Draft:** [sections/7_discussion.md](sections/7_discussion.md): hypotheses (Table 7a), failure cases, why the models differ, dataset biases, practice.
- **H1–H3:** supported or not, with the evidence for each.
- **Failure cases:** qualitative examples of label changes (irony, hedges, politeness formulas, negation), sampled from the label-change matrix.
- **Reasons behind performance differences:** sparse vs. contextual; CZ vs. SL; why LaBSE vs. XLM-R behave differently.
- **Dataset biases:** class imbalance (only 181 SL positives), parliamentary register, annotator agreement as a ceiling on F1, and the different parliament behind the EN control.

## 8. Limitations
**Draft:** [sections/8_limitations.md](sections/8_limitations.md). Clustering items to extend (Giorgio).
Draw from PROJECT.md §6, plus anything we find during the work:
no reference translations; one main MT system; sentence-level labels without speech context; noisy positive class in SL;
annotator agreement differs between CZ and SL; EN control from a different parliament; circular clustering in Alternative B;
translation quality judged by an LLM, not by speakers of the languages (D18); flagged translations kept (D16).

## 9. Conclusion and future work
**Draft:** [sections/9_conclusion.md](sections/9_conclusion.md).

## References
**Draft:** [sections/references.md](sections/references.md), every entry checked at source; clustering references to add.

## Appendix A: Resources and licences
**Draft:** [sections/appendix_a_resources.md](sections/appendix_a_resources.md). Data, pretrained models (licences checked
on the model cards; NLLB-200 is CC BY-NC 4.0, Stanza's Czech and English pipelines are trained partly on CC BY-NC-SA
treebanks), software, and what we redistribute.

## Appendix B: Reproducibility
**Draft:** [sections/appendix_b_reproducibility.md](sections/appendix_b_reproducibility.md). Waits on XLM-R, metrics and runtimes.
- Pointer to the README run instructions, the configs, the committed fold assignments, and the committed translations.
- The three run profiles (D10): which numbers a CPU-only reader can recompute, and which come from committed GPU outputs. Include rough runtimes for each profile on GPU and CPU.
