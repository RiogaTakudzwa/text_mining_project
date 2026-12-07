# Decision log

This file records every design choice and the reason for it, so we can write the report's
justifications from it and answer "why did you…?" in the oral exam.
Add an entry in the same PR as the change. Never delete an entry: if we change our mind, mark the old one *Superseded by Dxx*.

**Template**
```
### Dxx: <short title>
- **Status:** decided | open | superseded by Dyy · **Owner:** · **Date:**
- **Decision:**
- **Why:**
- **Alternatives considered:**
- **Report section:**
```

---

## Decided (taken from PROJECT.md)

### D01: Study Czech and Slovenian; exclude BCS and Slovak
- **Status:** decided · **Date:** 2026-12-07
- **Decision:** CZ (West Slavic) and SL (South Slavic) are the source languages.
- **Why:** They cover two Slavic branches. CZ is close to SK, so using both would be redundant, and CZ has better tooling. BCS mixes three varieties, so variety-ID errors would be confounded with MT effects. Their label distributions differ (CZ mostly negative, SL mostly neutral), which gives a built-in test of H2.
- **Alternatives considered:** SK instead of CZ; including BCS.
- **Report section:** 3.2 Subset selection

### D02: NLLB-200 600M distilled as the main MT system
- **Status:** decided · **Date:** 2026-12-07
- **Decision:** `facebook/nllb-200-distilled-600M`, inference only. M2M-100 and OPUS-MT are optional robustness checks.
- **Why:** _to fill: open licence, covers ces/slv, fits on a 16 GB GPU, widely used baseline…_
- **Report section:** 3.3 Translation

### D03: 5-fold stratified CV instead of the official ParlaSent split
- **Status:** decided · **Date:** 2026-12-07
- **Decision:** Every sentence gets an out-of-fold prediction, and each fold has its own dev split for model selection.
- **Why:** The official test split has only 25 SL positives, which is too few for stable per-class or paired statistics. CV puts all 2,600 sentences per language in the evaluation.
- **Alternatives considered:** the official 2054/180/366 split (see O4 for comparability with published numbers).
- **Report section:** 5.1 Evaluation protocol

### D04: No stop-word removal or lemmatisation for transformer inputs
- **Status:** decided · **Date:** 2026-12-07
- **Why:** Contextual models depend on function words and inflection. Negation and hedges ("not", "hardly") carry the sentiment we are testing for.
- **Report section:** 4.1 Preprocessing

### D05: One TF-IDF model per language; the EN model scores translations
- **Status:** decided · **Date:** 2026-12-07
- **Why:** Sparse features don't transfer across languages. **Caveat to discuss:** the EN model is trained on UK parliament, so on translations it confounds MT effects with domain shift. See O5.
- **Report section:** 4.3 Classification models

### D06: No back-translation augmentation
- **Status:** decided · **Date:** 2026-12-07
- **Why:** Translation is the variable under study. Using it to augment training would contaminate the comparison.
- **Report section:** 5.2 Leakage prevention

### D07: k = 3 as the main clustering setting
- **Status:** decided · **Date:** 2026-12-07
- **Why:** It matches the label set, which makes NMI against gold labels interpretable. k ∈ {5, 10, 20} is a robustness check.
- **Report section:** 4.4 Clustering

### D08: Ignore the `ruling` field
- **Status:** decided · **Date:** 2026-12-07
- **Why:** In EN it is "Opposition" for 2,511 of 2,600 rows, which looks like a coding artefact.
- **Report section:** 3.1 Data

### D09: HDBSCAN from scikit-learn, not the `hdbscan` package
- **Status:** decided · **Date:** 2026-12-07
- **Decision:** use `sklearn.cluster.HDBSCAN` (scikit-learn ≥ 1.3).
- **Why:** the standalone package compiles C extensions, which often fails on Windows and macOS. Anyone running our code, the lecturer included, should be able to install with pip alone.
- **Report section:** 4.4 Clustering, Appendix B

### D10: One setup script for every machine; three run profiles
- **Status:** decided · **Date:** 2026-12-07
- **Decision:** `setup_env.py` detects the GPU and installs the matching PyTorch build. Everything else is identical. `run_pipeline.py` has three profiles: `full` (everything, GPU), `reproduce` (reuses the committed translations and XLM-R outputs, recomputes the rest on CPU) and `smoke` (tiny subset, checks the code runs).
- **Why:** GPU and CPU machines need the same code, but not the same work. A CPU-only reviewer can't rerun five XLM-R fine-tunes in reasonable time, but can verify every other step and every reported number from committed artefacts.
- **Alternatives considered:** separate GPU/CPU requirement files or scripts (more to keep in sync); Docker (heavy for a course project, and GPU passthrough is fiddly).
- **Report section:** Appendix B

### D11: Split the work by hardware, not by task
- **Status:** decided · **Date:** 2026-12-07
- **Decision:** a neural track (Takudzwa, GPU: data, translation, XLM-R, LaBSE) and a classical track (Giorgio, CPU: preprocessing, sparse baseline, clustering, statistics, metrics). See WORKPLAN §4.
- **Why:** each task-based stream contained exactly one GPU job, so the person without a GPU would have written training code they couldn't run. With this split, each of us owns one side of every baseline-vs-alternative comparison, and the models are evaluated by the person who didn't build them.
- **Alternatives considered:** one person per task (classification vs. clustering), which was the first plan.

---

## Open: decide before or during M0

### O1: Group folds by `document_id`?
- **Recommendation:** yes. Use `StratifiedGroupKFold` with `document_id` as the group.
- **Why it matters:** Sentences from the same speech share speaker, topic and phrasing. If they fall on both sides of a split, test scores come out too high. This is a subtle form of train/test leakage, and the brief asks us to prevent leakage.
- **Check first:** how many sentences each document has. If most documents have one sentence, grouping changes little.

### O2: Put the EN subset in the same 5-fold scheme
- **Recommendation:** yes. XLM-R trains on EN, so scoring native EN fairly needs EN out-of-fold predictions too. Each XLM-R run *k* holds out fold *k* of CZ, SL and EN at once: 5 fine-tuning runs in total, not 15.

### O3: How each fold's dev split is drawn
- **Options:** (a) a stratified (grouped) 10% of the training folds; (b) the next fold round-robin, which leaves only 60% for training.
- **Recommendation:** (a). Decide whether dev comes only from CZ/SL/EN or also from the other ParlaSent subsets.

### O4: Comparing with published XLM-R-ParlaSent results
- Published numbers are on the official test split, and the released model was **trained on sentences that are in our CV folds**. **Never run that model on our folds**: that would be leakage. Options: quote published numbers only as context, or also report our XLM-R on the official split for a like-for-like comparison.

### O5: Add a "translate-train" sparse condition?
- Train TF-IDF + LR on the *translated* training folds of CZ/SL and test on the translated test fold. This removes the UK-domain confound in D05, because the same sentences and labels are used and only the language changes. It is not augmentation (D06), because translated and original data are never mixed in one model. Cost: little, since the translations already exist.

### O6: MT decoding parameters
- Beam size, `max_new_tokens`, and how to handle sentences longer than the model limit. Fix these before translating anything, and record them in every translation row.

### O8: How to ship the XLM-R out-of-fold embeddings
- The reproduce profile needs them for clustering Alternative B, and they come from GPU training. For now `.gitignore` allows `results/embeddings/xlmr_oof/`.
- **Recommendation:** save them as float16 `.npz` (about 20 MB in total) and commit them once, when the final XLM-R run is done. Each recommit adds another 20 MB to git history. The alternative is attaching them to a GitHub Release and having the runner download them.

### O9: Cloud storage or compute (Azure)?
- **Recommendation:** no, for now. Keep git as the data store (and a GitHub Release if a file gets too large), and run GPU work on the RTX 5060 Ti.
- **Why:** all our artefacts together are tens of MB. A private cloud store would stop the lecturer from reproducing without our credentials. Azure free-trial subscriptions normally have no GPU quota, and their credits expire after 30 days.
- **When to revisit:** if the GPU machine becomes unavailable, or the optional ParlaMint extension grows past what git handles. For occasional GPU time without the main machine, Kaggle or Colab are simpler.

### O7: Licence of committed translations
- ParlaSent is CC BY-SA 4.0. Our translations are derivative work, so if we commit them to this public repo they must carry the same licence and attribution. Add a `data/translations/LICENSE` note.
