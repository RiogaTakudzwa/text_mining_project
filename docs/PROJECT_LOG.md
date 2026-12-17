# Project log

A short diary of what each of us did, so the other can pull the repo and catch up without a call.
**Newest entry first.** One entry per person per working day, written at the end of the day and committed with that day's
work (or on its own, straight to `main`: it's only this file).

**When you pull:** read every entry since your last one. Anything under **For you** needs your attention.
The details live elsewhere. This file only points to them: decisions in [DECISIONS.md](DECISIONS.md), data findings
in [DATA_NOTES.md](DATA_NOTES.md), plans in [WORKPLAN.md](WORKPLAN.md).

**Template** (leave out the parts with nothing to say)
```
## YYYY-MM-DD · Name
**Done:** what changed, with PR numbers
**Decided:** Dxx: one line each
**For you (other person):** what you need to read, review, or do differently, and why
**Open questions:** things to settle together
**Next:** what you'll do next
```

---

## 2026-12-17 · Takudzwa

**Done**
- Merged #25 (second training run, D30; figure numbers; README and requirements) and #26 (the slide deck, 23 slides, in the repo root; the slide 11 chart now shows the second XLM-R run, and `src/seed_noise.py` writes the translate-train numbers against both runs).
- Report: "seven of ten" translate-train gains is now "six once training noise is allowed for" (6.3.3, 7.5, 9): the Slovenian XLM-R gain is not reproduced by the second run; the other six come from models without training noise.
- **Appendix B filled:** exact library versions, the metrics row, run-to-run variation (D30), and runtimes per profile: `reproduce` takes **71 min on an 8-core CPU** with the GPU hidden (48 min of it is `classify_sparse`); `full` about 5 h on the GPU (summed from logged stage times).
- **The final report build:** `python report/tools/build_final.py --node-modules <dir with the npm package docx>` writes `report/report.docx` and `report/report.pdf`: title page, a contents page with page numbers, chapters 3–6 as in the outline (the two halves of 4.3 and of 6.1 become one section each), no "About this draft" page. It warns about any [TO FILL] / [TO CHECK] left. `report/draft.docx` stays the review copy.

**For you (Giorgio)**
- **HDBSCAN is sensitive to tiny changes in the embeddings.** The CPU-only reproduce run recomputed every classification metric exactly, and k-means and retrieval to within 0.005, but on CPU-computed LaBSE vectors (cosines within 0.001 of the GPU ones) Slovenian MADLAD no longer collapses: about 10 clusters, 39% noise, instead of 2–3. The committed results are the GPU ones; Appendix B now says this. It may belong in your clustering limitations (8).
- Your six markers are the only ones left in the report: 5.4 (your machine: CPU, RAM, system; your AI-tool use), the 6.2.5 [TO CHECK], and 8 (clustering limitations). Once they are filled, rerun `build_final.py`, or tell me and I will.

**Next:** rehearse with a timer; the Drive package.

---

## 2026-12-16 · Takudzwa

**Done**
- Merged #17 (4.3/6.1 fixes: English Neutral share, 6.1 intervals now from `metrics_classification`), #18 (Figure 2, the fold diagram, `report/tools/fold_diagram.py`), #19 (Appendix A resources and licences; 5.4 implementation and tooling).
- **Published-baseline check (D28)**, #20 (merged), branch `feat/xlmr-published`: `src/xlmr_published.py`, `configs/xlmr_published.yaml`, stage `xlmr_published` (heavy; `reproduce` reads the committed outputs). XLM-R-base as a regressor, as in the ParlaSent paper, 5 seeds, 25 min. It **replicates** the paper: BCS-addtest R² 0.489 ± 0.017 (published 0.500), EN-addtest 0.553 ± 0.008 (0.561). Written up as Table 4.3c and a paragraph in 6.1.1.
- **Representation comparisons (D29)**, #21 (merged), covering the brief's "several techniques" gap:
  - `src/sparse_weighting.py`: your D25 setups rerun with binary, TF and TF-IDF weighting (your `run_setup`, unchanged). The TF-IDF run reproduces `sparse_lr*.csv` on 100% of rows. Weighting barely matters (19 of 22 differences span zero). The Czech translate-train gain holds under all three; the Slovenian one doesn't (+0.040 / −0.018 / +0.008).
  - `src/static_vectors.py` + `src/classify_static.py`: aligned fastText vectors (cs/sl/en in one space), averaged per sentence, + LR. Within-language CZ 0.554, SL 0.504, EN 0.636 (above TF-IDF on CZ and EN). A model trained on originals reading the translations needs per-language centring (added after seeing the plain result, which collapsed to 0.24). Centred: CZ −0.074, SL −0.021 (n.s.), 34–41% labels change, no shift to Neutral.
  - Drafts: 4.2 Representations (new), 6.3 Representations compared (new), Appendix A row for the vectors, 5.4 runtimes.
- **Report drafts**, #22 (merged): 1 Introduction, 2 Related work, 8 Limitations, a references list (every entry checked at source; ParlaSent is now cited as LREC-COLING 2024, not the 2023 arXiv). `src/flag_sensitivity.py` (stage `flag_sensitivity`) delivers the check 3.3 promised: without flagged translations, the H1 comparisons move by at most 0.002. `report/SLIDES_PLAN.md`: the slide plan, with sources and status (cut to 12 slides in #23, below).
- **Slides**, #23 (merged): the talk is **12 minutes, strictly timed**, then Q&A. The plan is cut to 12 slides budgeted at 11:30 (30 s of slack), each with a time and a presenter, plus backup slides for Q&A. `report/tools/slide_figures.py` draws five slide charts from the committed metrics (`results/figures/slide_*.png`). Giorgio: slides 3, 10 and 11 are yours in the plan; slide 10 (RQ2) waits on the clustering rewrite. Takudzwa is building the PowerPoint from the plan and these charts. Slides 10 and 12 (H3) stay placeholders until 6.2 is rewritten.
- **Label-change heatmap in 6.1** (#23): `results/figures/label_changes.png`, under Table 6.1d (Czech 260 changes into Neutral vs 93 out; Slovenian 215 vs 214). `report/draft.docx` rebuilt; its opening note now lists what is drafted and what is still open per section.
- **Housekeeping:** all 13 merged branches deleted, locally and on GitHub, and the three extra worktrees removed. Left on GitHub: `main` and your four (`docs/report-clustering`, `feat/clustering`, `feat/metrics`, `feat/sparse-baseline`); delete those that are merged when you're ready.

**Decided:** D28: published-baseline comparison with the paper's own setup (amends D21/O4). D29: representation comparisons (binary/TF/TF-IDF; averaged aligned fastText, plain and centred).

**For you (Giorgio)**
- The new published-baseline table is **Table 4.3c** (in my 4.3 file), so 6.1's table letters are unchanged and your 6.1f/6.1g still follow on.

**Merged #16 (and with it #15)**, after merging `main` into `docs/report-clustering` (conflicts only in this file and DECISIONS.md; both sides kept). Your branches are not deleted. Your 6.2 rewrite and the D27 wording were already done in #16 when I looked.

**Done after #16 (Takudzwa), branch `docs/discussion-conclusion`**
- **Drafts:** Abstract (`0_abstract.md`), 7 Discussion (`7_discussion.md`, with Table 7a: the three hypotheses), 9 Conclusion and future work (`9_conclusion.md`), the RQ2 contribution in the Introduction, and the D27 line in 5.2 point 4. Slides 10 and 12 in the plan are now ready.
- **HDBSCAN over five UMAP seeds** (your item 2, done here so you don't have to): `configs/cluster.yaml` (`umap.seeds`), `src/cluster.py` (one HDBSCAN run per UMAP seed, column `seed`), `src/metrics_clustering.py` (HDBSCAN summarised under k = 0 with its range, plus the agreement between UMAP seeds as `seed_stability`). Result: 13–21 clusters with 37–63% noise for most sets, but some Slovenian sets collapse to 2–3 clusters (the MADLAD translations under every seed, NLLB under one; your CPU run collapsed the originals instead); ARI between UMAP seeds 0.32–0.63; NMI ≤ 0.04 throughout. It confirms your reading: a qualitative check, not a test of H3. **I edited your text for it:** the HDBSCAN paragraph of 6.2.5, one sentence each in 4.4 and 5.3, an amendment line in D26, and an HDBSCAN item in 8 Limitations. Please check them. Only the HDBSCAN rows of `clustering_{scores,runs}.csv` changed: the rerun reproduced your k-means and retrieval numbers (612 rows, largest difference 0.005, LaBSE embedded on my GPU), and your committed rows and figures are kept.
- `report/draft.docx` now holds every section, yours included, in report order.

**Done later (Takudzwa), branch `feat/seed-noise`**
- **Training noise (D30):** the per-language XLM-R models retrained with seed 100 (10 min per language), compared by `src/seed_noise.py`. Two runs that differ only in the seed give different labels to **14.3% (CZ) / 16.9% (SL)** of sentences on the same original text; translation changes 17.4% / 18.2%. H1 holds on the second run (−0.007 for both, intervals span zero), and so does the Czech drift into Neutral (257 in, 125 out). Slovenian originals: 0.607 vs 0.637 between runs, so 2–3 point differences are noise; the Slovenian translate-train gain does not survive the second run, the Czech one does. Written into 6.1.2 (end), 6.1.3, 6.1.4, 7, 8, 9, the Introduction and the Abstract.
- **Figures numbered 1–13** in report order (Figure 1 is new in the draft: flagged translations by label, 3.3; the fold diagram is now Figure 5).
- **README and `requirements.txt`:** the README lists MADLAD, the fastText download and the LM Studio models (judge, Gemma), describes the profiles correctly and maps the repository; `requirements.txt` drops the unused statsmodels, seaborn and datasets and pins scipy, joblib and tokenizers.
- 5.4: your clustering-runtime [TO FILL] is filled from my rerun (13 min on my CPU); replace it with yours if you prefer.

**Please review (Giorgio):** D29 and Section 6.3 rerun your sparse setups with other weightings. If you'd rather present them differently (e.g. in 4.1's ablation table, or only TF-IDF vs binary), say so and I'll move them. 6.3 says your Slovenian translate-train result (6.1.5) is weighting-dependent; you may want a sentence on that in 6.1.5.

**Waiting on (Giorgio), any time**
- **Report:** extend the clustering items in 8 Limitations; add clustering references to `references.md`; cite ParlaSent as Mochtak et al. (2024) in your sections; check the slides plan's split of presenters.
- **5.4 [TO FILL]:** your machine (Table 5.4a), your AI-tool use, and the clustering runtime after D27.
- ~~"Several techniques" gap~~: done by Takudzwa (D29, above), pending your review.

**Not yet assigned:** the self-contained Google Drive package, due at least 7 days before the written exam.

**Please read (Giorgio):** 7 Discussion and the Abstract use your 6.2 numbers. Check that 7.1 (H3) and 7.2 (clustering failure cases) say what you would say, and that the 6.2.5 [TO CHECK] still stands.

**Next:** finish the slide placeholders and rehearse with a timer; the Drive package.

---

## 2026-12-16 · Giorgio

**Done**
- **`src/metrics_classification.py`** + `configs/metrics.yaml` (branch `feat/metrics`, on top of `feat/sparse-baseline`; first filed under 12-14 by mistake). Reads every prediction file and writes `results/metrics/classification_{scores,pairs,change_matrix,ablation}.csv` (tidy rows, WORKPLAN §3). Pairs: within each file every CZ/SL variant against the originals, plus the cross-file comparisons in the config (translate-train, MT system, baseline vs XLM-R). Paired bootstrap 2,000 resamples, seed 0; exact McNemar.
- **It reproduces the 6.1 draft:** every macro-F1, κ, change rate, discordant pair, McNemar p and Table 6.1d count is identical. Bootstrap interval ends differ by at most 0.002 (different random draws), e.g. CZ MADLAD − original +0.011 [−0.009, +0.030] here vs [−0.008, +0.029] in the draft.
- **Sparse results** (`classification_pairs.csv`):
  - Translate-train vs originals: CZ +0.052 [+0.029, +0.075], SL +0.008 [−0.020, +0.035]. No measurable loss from translation, the same picture as XLM-R.
  - EN model on the translations: CZ +0.001 [−0.027, +0.028], SL −0.127 [−0.157, −0.096]. The EN model labels only 21% of SL translations Neutral (gold 54%, translate-train 54%; corrected 12-16, first written as gold 63%): the label-prior shift of D22 again, not translation.
  - XLM-R minus TF-IDF on the same text: CZ +0.236, SL +0.083, EN native +0.234, all intervals well above 0. The SL gap is much smaller.
  - The sparse comparison shows no Czech drift towards Neutral (the EN model goes the other way; translate-train keeps 33%).
- **Ablation** (`classification_ablation.csv`, report 4.1): removing stop-words lowers macro-F1 in almost every case (SL originals 0.525 → 0.486); lemmas vs word forms make little difference. Choosing the variant per fold on a dev set of about 200 sentences is noisy: CZ originals score 0.456 with dev selection, while the fixed `forms` variant gets 0.478.

- **Clustering, RQ2** (branch `feat/clustering`, on top of `feat/metrics`): `src/embed_sparse.py`, `src/cluster.py`, `src/metrics_clustering.py`, `configs/{embed_sparse,cluster}.yaml`, clustering section of `configs/metrics.yaml` (D26). Ran `embed` (LaBSE, 11 min on my CPU), `embed_sparse`, `cluster` (13 min), `metrics_clustering`. Results in `results/metrics/clustering_{runs,scores}.csv`; cluster assignments are not committed (D26, `.gitignore`).
- **First results, k-means k = 3** (mean over 5 seeds). Chance-corrected co-assignment: share of (original, translation) pairs in the same cluster, rescaled so 0 = chance and 1 = all pairs together:

  | | LaBSE CZ | LaBSE SL | XLM-R CZ | XLM-R SL |
  |---|---|---|---|---|
  | pairs together (chance), MADLAD | 0.55 (0.26) | 0.58 (0.28) | 0.80 (0.36) | 0.67 (0.36) |
  | chance-corrected, MADLAD | 0.39 | 0.42 | 0.69 | 0.48 |
  | chance-corrected, NLLB-600M | 0.32 | 0.42 | 0.67 | 0.49 |

  - **H3 is not supported at k = 3:** the sentiment-tuned XLM-R space keeps pairs together more often than LaBSE, not less. But LaBSE's k = 3 clusters have almost no structure (silhouette 0.02–0.03, NMI with gold ≈ 0.01), so a weak, arbitrary split can separate pairs; XLM-R's space is organised by the classifier (silhouette 0.27–0.35). Robustness over k below.
  - Only XLM-R clusters follow sentiment (NMI 0.11–0.16 on CZ/SL, 0.27 on EN), partly by design (PROJECT.md 3.3).
  - TF-IDF baseline: clusterings of originals and translations agree a little for CZ (ARI 0.17) and more for SL (0.35–0.40); NMI with gold ≤ 0.03.
- **Robustness over k** (`results/figures/cl_coassign_by_k.png`): LaBSE's chance-corrected co-assignment rises with k (CZ 0.39 → 0.59 → 0.65 → 0.75, SL 0.42 → 0.45 → 0.66 → 0.72 at k = 3, 5, 10, 20), while XLM-R's stays flat (CZ ≈ 0.70, SL ≈ 0.50). LaBSE overtakes XLM-R at k = 10 (SL) and k = 20 (CZ). So **H3 holds once the clusters are fine enough to follow meaning**; at k = 3 LaBSE's split is close to arbitrary (silhouette ≈ 0.02 at every k, `cl_structure_by_k.png`). Worth checking together: are the pairs XLM-R separates the sentences whose label changes after translation (6.1)?
- **k-free check, pair retrieval** (no clustering): is an original's nearest translation its own? XLM-R: 30% (CZ), 8% (SL), median rank 10 and 70. LaBSE: 99.8% (CZ) and 100% (SL), median rank 1: H3 in its clearest form, independent of k. Fine-tuning made XLM-R's space about sentiment, not about which sentence it is.
- **Why k = 3 rather than a k read off the data:** no space has a k with clearly better separation (silhouette by k); the Ward dendrograms (`cl_dendrograms.png`) show a clear top split only for XLM-R (last merges 22.0, 17.6, 14.7); HDBSCAN is the data-driven check. k is the same across spaces so that co-assignment is comparable (D26).
- **HDBSCAN on LaBSE (after UMAP):** 17–21 clusters with 50–58% noise for most sets, but 2 clusters for the SL originals and NLLB translations; NMI with gold ≤ 0.04. Unstable: a qualitative check only, not a test of H3. Its silhouette now leaves noise out.
- **HDBSCAN fix:** on raw LaBSE vectors it put every sentence in one group (the ARI 1.000 and NMI 0 of the first run were artefacts of that). Now UMAP to 10 dimensions first, and degenerate clusterings are flagged instead of scored (D26).

**For you (Takudzwa)**
- 6.1 can cite `results/metrics/` instead of the scratch script; only the interval ends move (≤ 0.002).
- Within `sparse_lr`, "changed" and κ compare two models (CZ/SL model vs EN model), so they are not the same-model test of Table 6.1c; I would report only F1 differences for the sparse side.

- H3 at k = 3 comes out opposite to the hypothesis; worth discussing together before 6.2 and Section 7.

- **Report drafts** (branch `docs/report-clustering`): [4.4 Clustering](../report/sections/4.4_clustering.md) and [6.2 RQ2](../report/sections/6.2_rq2_clustering.md). New metric for 6.2.4: in the XLM-R space, pairs whose (pooled-model) label changes after translation are split far more often than pairs whose label stays (k = 3: CZ 46% vs 14%, SL 50% vs 25%), so in that space RQ2 largely restates RQ1 (`split_if_label_*` in `clustering_scores.csv`, config `label_change_link`).

- **More report drafts** (same branch): [4.1 Preprocessing](../report/sections/4.1_preprocessing.md) with the ablation table, [4.3 sparse baseline](../report/sections/4.3_sparse_baseline.md) (a separate file next to yours, so 4.3_xlmr.md is untouched), [5.3 Metrics](../report/sections/5.3_metrics.md). Filled the "Classical track to confirm" placeholder in your 5.2 (point 3). Corrected the SL gold Neutral share in this morning's entry (54%, not 63%).

**For you (Takudzwa), report**
- 4.1: choosing the preprocessing variant on dev picked a worse variant than the fixed `forms` setting (CZ 0.456 vs 0.478): dev sets of ~207 sentences can't separate variants. Reported as is; worth a line in Limitations.
- 5.3 says we report κ/McNemar/label-change matrices only for same-model pairs (XLM-R), and no multiplicity correction (effect sizes and repeated patterns instead). Check it fits how you wrote 6.1.

- **Data and results drafts** (same branch): [3.1–3.2 Data](../report/sections/3.1-3.2_data.md) with Table 1, [3.4 Exploratory analysis](../report/sections/3.4_exploratory_analysis.md) (cites your `audit_*` figures), [6.1 continued: sparse baseline and baseline vs XLM-R](../report/sections/6.1_sparse_and_summary.md) (Table 2 of the outline as Table 6.1g). New `src/data_stats.py` (stage `data_stats`) writes `results/metrics/data_subsets.csv` (label mix, annotator agreement: κ 0.53 SL to 0.66 EN) and `data_lengths.csv` (translations 13–22% longer than their originals), so Section 3's numbers come from files too.

**For you (Takudzwa), 6.1**
- Table 3 of the outline (κ, McNemar) is XLM-R only, as 5.3 says; I didn't add sparse rows to it. Your 6.1 header still says the sparse rows are to add: they are in the new file.

- **Problem found with the UMAP figure (D27):** the out-of-fold XLM-R vectors form five islands, one per fold model, because the five fine-tuned models' spaces don't line up. Clustering all folds at once partly recovered the folds (CZ k = 10: NMI with fold 0.52, with gold 0.19) and inflated XLM-R's co-assignment. k-means now runs within each fold, in every space; retrieval compares within the fold. For XLM-R this changes the picture: co-assignment falls with k (CZ 0.70 → 0.37, SL 0.44 → 0.14) instead of staying flat, so the H3 conclusion gets stronger, but **6.2's numbers are out of date** (marked at the top of the section) until the rerun with LaBSE. Retrieval is unchanged.
- **UMAP figure** `cl_umap.png` (Figure 4 of the outline): fold 0, LaBSE and XLM-R, Czech and Slovenian, gold colours, 150 pairs linked.

**For you (Takudzwa)**
- D27 affects how the XLM-R OOF embeddings can be used: vectors from different fold models shouldn't be compared directly (also relevant if you use them anywhere else).

- **Rerun done, 6.2 rewritten** with the per-fold numbers, 4.4 updated (new paragraph on clustering within each fold). Per fold, chance-corrected co-assignment at k = 3, 5, 10, 20: LaBSE CZ 0.72 → 0.79 → 0.89 → 0.92, SL 0.72 → 0.83 → 0.89 → 0.93; XLM-R CZ 0.70 → 0.61 → 0.46 → 0.37, SL 0.44 → 0.32 → 0.22 → 0.14. **H3 is supported from k = 5 on** (and by retrieval: LaBSE 99.9–100% vs XLM-R 8–30%); at k = 3 LaBSE's partition is unstable (seed ARI 0.42–0.57, runs 0.31–0.95). In XLM-R, split pairs are mostly label changes (CZ k = 3: split 68% if the label changed, 9% if not).
- Dendrograms now use fold 0 too (all folds would show XLM-R's fold islands as the top merges). XLM-R fold 0: last merges 15.8, 9.2, 6.3, then ~4.

**Next:** together: introduction, discussion, limitations, conclusion, abstract; slides.

---

## 2026-12-14 · Giorgio

**Done**
- **Sparse baseline** (branch `feat/sparse-baseline`): `src/stats.py`, `src/preprocess.py`, `src/classify_sparse.py`, `configs/preprocess.yaml`, `configs/sparse.yaml`. Full run on CPU: preprocess 8 min (Stanza), classify_sparse 68 min. Predictions in `results/predictions/sparse_lr.csv` and `sparse_lr-tt-madlad3b.csv`, plus `_ablation.csv` (every preprocessing variant) and `_selection.csv` (dev scores of every combination tried).
- Out-of-fold macro-F1 (quick check printed by classify_sparse; reported numbers and tests will come from `metrics_classification.py`):

  | | original (own-language model) | EN model on MADLAD / NLLB | translate-train on MADLAD / NLLB |
  |---|---|---|---|
  | CZ | 0.456 | 0.458 / 0.451 | 0.509 / 0.506 |
  | SL | 0.524 | 0.397 / 0.393 | 0.531 / 0.530 |
  | EN native | 0.544 | | |

  - With translate-train (same sentences and labels, only the language changes) translation costs nothing measurable: SL 0.524 vs 0.531, CZ even higher (0.456 vs 0.509).
  - The large SL drop with the EN model (0.524 → 0.397) is therefore the UK-parliament model, not the translation (D05), like the label-prior shift of the pooled XLM-R in D22.
  - The sparse models are well below XLM-R, as a baseline should be.
- Stanza has no Slovenian multi-word-token model: preprocess logs `ERROR: Cannot load model ... sl/mwt` and falls back to tokenize + pos + lemma. Harmless.

**Decided**
- D24: Stanza runs once; four preprocessing variants chosen per fold on dev; negation words never removed with the stop-words.
- D25: sparse setups; EN model without the additional EN test set; translate-train included (resolves O5).

**For you (Takudzwa)**
- Please review the PR. The leakage point in report 5.2 (3): TF-IDF vocabulary and IDF are fitted on each fold's training rows only (`run_setup` in classify_sparse.py).
- The translate-train result answers your Czech-drift question from 12-12 for the sparse side; the label-change comparison with XLM-R comes with the metrics.

**Next:** `metrics_classification.py` (Tables 6.1 from the prediction files, κ, McNemar, bootstrap), then clustering.

## 2026-12-12 · Takudzwa

**Done**
- Merged #7, #9, #8, #10 and #11 (error analysis) into `main`.
- **Report drafts** (branch `docs/report-xlmr`): [4.3 XLM-R](../report/sections/4.3_xlmr.md) and [6.1 RQ1, XLM-R results and error analysis](../report/sections/6.1_h1_xlmr_and_error_analysis.md). The 5.1–5.2 and Appendix B drafts now fill their XLM-R placeholders. 6.1 adds κ, McNemar and label-change matrices. Two new findings:
  - Change rates are the same with MADLAD and NLLB-600M (about 18%), although NLLB-600M makes three times as many major errors. This is the test 3.3 set up, and it points away from translation errors as the cause.
  - The pooled model pushes SL labels *away* from Neutral after translation, the opposite of H1.
- **Error analysis of label changes** (branch `feat/error-analysis`, D23). The per-language XLM-R changes the label of 922 CZ/SL sentences after translation (about 18%). Qwen judged all of them overnight (921; one timed out). Notebook: `notebooks/error_analysis.ipynb`; figures `results/figures/ea_*.png`.
  - **Label changes are mostly not translation errors.** About 1 in 10 changed sentences has a major error, the same rate as sentences whose label didn't change. The changes sit on sentences the model was unsure about.
  - When a major error does change the label (SL), the label usually goes from right to wrong.
  - Czech drifts towards Neutral after translation, but a model trained on the translations doesn't: the drift is the Czech-trained model reading English, not MADLAD flattening sentiment.

**Decided**
- D23: label changes are defined on the per-language model and judged; the judged random sample is the baseline.

**For you (Giorgio)**
- `results/error_analysis/label_changes.csv` has every CZ/SL test sentence with both models' labels and confidences, if you want to compare the sparse model's changes against XLM-R's.
- If the sparse model also shows a Czech drift towards Neutral, the same check applies: train it on the translations (O5) and see whether the drift goes away.
- 6.1 is the XLM-R half of your Section 6. Its intervals and McNemar tests come from a scratch script (paired bootstrap, 2,000 resamples, seed 0; exact McNemar). `metrics_classification.py` should reproduce them; please check once it exists. Tables 6.1a–d are laid out so the sparse rows can be added.
- 6.1.4 states verdicts on H1 and H2 from the XLM-R side. It can move to Section 7 (shared), and needs your sparse results before it is final.

**Next**
- Report: 4.2 (dense representations), 5.4 (implementation details), Appendix A licences.
- If time: a second seed on one fold, to measure how often labels change between two training runs on the same text (the noise floor for the 18% change rate).

## 2026-12-11 · Takudzwa

**Done**
- **MT comparison finished (#9, D20).** On the same 200 random sentences, judged by Qwen: NLLB-600M 32.5% major errors, NLLB-3.3B 21.5%, Gemma 4 12B 13.0%, **MADLAD-400 3B 10.5%**. MADLAD is now the main system and translated all 5,176 sentences (33 min). NLLB-600M stays as a weaker second system. Report 3.3 covers both.
- LaBSE embeddings for originals and both translations (#8, about 3 min on CPU).
- **XLM-R trained** (this branch, D21): 5 folds, about 4 minutes each on the GPU. Out-of-fold macro-F1:

  | | Original | MADLAD | NLLB-600M |
  |---|---:|---:|---:|
  | CZ | 0.726 | 0.727 | 0.710 |
  | SL | 0.679 | 0.579 | 0.572 |
  | EN (native) | 0.778 | | |

**For you (Giorgio)**
- **The Slovenian drop is not mainly translation errors.** Both systems lose the same 10 points, although MADLAD makes a third of NLLB's errors. Slovenian annotators label 54% of sentences Neutral and 7% Positive. XLM-R learned that Slovenian text is usually neutral, and once a sentence is in English it labels it by English habits instead: of the SL sentences it called Neutral in the original, 385 become Negative and 296 Positive after translation. Czech, whose label mix is closer to English, barely moves. This matters for how we read H1; see the open question.
- `results/predictions/xlmr.csv` follows the WORKPLAN contract, with variants `orig`, `native`, `mt-madlad3b`, `mt-nllb600m`. The OOF embeddings are not committed yet (they will be once the design is settled; O8 says once).

- **Separated the two effects (D22).** Per-language XLM-R models (one per language, so the label mix is fixed) show **no measurable loss from translation**: trained and tested on MADLAD's English, SL scores 0.654 against 0.607 on the originals, CZ 0.722 against 0.692. The 10-point SL drop only appears in the pooled model, which mixes languages with different label habits. MADLAD also translated SK and BCS (55 min) for an all-English pooled model; it doesn't help SL (0.592). Per-language models needed 20 epochs instead of 4: at 4 they were stuck near the majority class.

  | Model | Test text | CZ | SL |
  |---|---|---:|---:|
  | Pooled, originals | original | 0.726 | 0.679 |
  | | MADLAD | 0.727 | 0.579 |
  | Per language, originals | original | 0.692 | 0.607 |
  | Per language, MADLAD English | MADLAD | 0.722 | 0.654 |

**Decided**
- D22: H1's headline comparison uses one model per language (originals vs translations); the pooled results are a second finding about multilingual models and label habits.

**For you (Giorgio), continued**
- The new prediction files (`xlmr-cz.csv`, `xlmr-tt-madlad3b-sl.csv` and so on) follow the same contract as `xlmr.csv`. D22 lists which is which.
- O5 (translate-train for TF-IDF) now has a matching XLM-R result. Your per-language TF-IDF trained on translated CZ/SL would make the sparse and neural sides line up.

**Next**
- Commit the D21 OOF embeddings (O8) and open the PR for `feat/xlmr`.
- Error analysis: judge the sentences whose label changes.

## 2026-12-10 · Takudzwa

**Done**
- Merged #5 (LLM fidelity check) and #6 (report drafts and this log).
- The fidelity judge now runs on **local models via LM Studio**: free and on the GPU. The Claude API is still an option in the config. Each judge writes to its own folder, `data/translations/nllb600m/judge/<judge>/`.
- Calibrated three local judges (Gemma 4 12B, Ministral 3 14B, Qwen3.8 27B) on the 60 planted-error and control items. Qwen won (D19).
- The controls held 3 real NLLB errors that the automatic flags missed. One is "Neboli" ("in other words"), read as "not", which turns "it was irony" into "It wasn't irony". See `judge/control_review.csv` and report Table 3.3d.
- Qwen judged the 288-sentence sample: 30% of CZ and 35% of SL random translations have a **major** error, against 67% of the flagged ones. A spot review of 20 of its majors found 15 real ("konjunktura" became "conjunctivitis", "Škocjan Caves" became "Scottish Caves"), so the true rate is about a quarter. The automatic flags catch only a small share of the errors.

- Started a **comparison of MT systems** (branch `feat/mt-bakeoff`, D20). NLLB-3.3B, MADLAD-400 3B and Gemma 4 12B translated the same 200 random sentences, and Qwen judges them overnight against NLLB-600M's 30–35% major-error rate. `translate.py` now has MADLAD and local-LLM backends and a `uids:` option to translate a subset.
- We also considered switching to NusaX, a sentiment dataset with human translations. We decided against it for now: ParlaSent's labels are human, the errors are part of what we measure, and a stronger MT system addresses the quality worry.

**Decided**
- D19: the judge is Qwen3.8 27B (local). Its *major* verdicts count as translation errors; its *minor* ones are often pedantic.
- D20 (in progress): the main MT system will be the one with the fewest major errors on the shared sample. NLLB-600M stays as the weaker second system.

**For you (Giorgio)**
- **This matters for the analysis.** About a quarter of translations change the meaning, so a label change after MT is often a translation error, not a faithful shift of sentiment. Dropping flagged rows (D16) doesn't fix that. The plan: judge every sentence whose label changes, and report both kinds of change (D19).
- Nothing changes in the files you read. If you want to see what NLLB gets wrong, `judge/qwen3.8-27b/fidelity.csv` has an English gloss of each source sentence next to the translation, plus the errors found.

**For you (Giorgio), continued**
- The main translations may change from NLLB-600M to a stronger system once the comparison is in (D20). Code that reads `data/translations/<system>/` should take the system name from config, not hard-code `nllb600m`.

**Next**
- Read the comparison, then translate everything with the winner and rerun the flags and judge on it.
- Meanwhile: `classify_xlmr.py` (O4, O8), `embed.py`, pin `requirements.txt`.

## 2026-12-09 · Takudzwa

**Done**
- Merged #1–#4 into `main`:
  - **#1 Canonical table:** `data/processed/parlasent.parquet` is built from ParlaSent, pinned to one dataset revision. `setup_env.py` now downloads the data (step 6/6; skip it with `--skip-data`).
  - **#2 Translations:** NLLB-200 600M translations, CZ/SL → EN, committed in `data/translations/nllb600m/`. They take about 3 min on the GPU and are deterministic.
  - **#3 Folds:** `data/folds/assignments.csv` holds 5 folds, with a leakage check in `data.py`.
  - **#4 Audit:** a translation QA script (`check_translations.py`), plus the audit notebook `notebooks/data_audit.ipynb` and its figures in `results/figures/audit_*.png`.
- Opened **#5 LLM fidelity check**. Claude reads each source sentence and its English translation and lists the translation errors. It is calibrated with planted errors (D18). The real run waits on API credentials and a cost check (about $10).
- Opened **#6 Report drafts**:
  - drafts of 3.3 Machine translation, 5.1–5.2 Protocol and leakage, and Appendix B, in `report/sections/`;
  - the outline updated to point at them;
  - this log.

**Decided**
- D12: NLLB decoding is beam 4, fp32, no sampling, max 256 new tokens.
- D13: `uid = <lang>-<orig_split>-<document_id>-<sentence_id>`, because ParlaSent reuses ID pairs across splits.
- D14: Transcriber notes (`[[...]]`) are moved out of `sentence` into `notes`, not deleted. Rows that are only a note are marked `note_only`.
- D15: 5 folds, stratified and grouped (by document and near-duplicates), made per language, then combined. Dev is a tenth of each fold's training part. SK, BCS and the additional test sets are always train.
- D16: Translation QA flags failures and never filters them (91 of 5,176 flagged).
- D17: Models learn the 3-class `label`. The 6-level `label6` is kept for the error analysis.
- D18 (in #5): Translation fidelity is checked by an LLM that sees the source. Sentiment is not checked before the experiment, because that is H1.

**For you (Giorgio)**
- Read [DATA_NOTES.md](DATA_NOTES.md), especially "For the classical track: what to do" (items 1–8). Short version:
  - use `sentence`, not `sentence_raw`;
  - drop `note_only` rows;
  - read the folds from `assignments.csv`; never re-split;
  - the 3-class `label` is the target.
- Please review #5 and #6. In #6, 5.2 asks you to confirm one thing: TF-IDF, SVD and scalers are fitted on each fold's training part only.
- The audit notebook has the label mix, annotator agreement and sentence lengths, which may save you some EDA work.

**Open questions**
- O4: how to compare with the published XLM-R-ParlaSent numbers.
- O5: should we add a translate-train sparse condition?
- O8: how to ship the XLM-R out-of-fold embeddings.
- O9: Azure?

**Next**
- Reading literature on sentiment preservation under MT, for Related work and the error analysis.
- The LLM judge's real run: a 10-request pilot first, then the full run.
- `classify_xlmr.py` (settle O4 and O8 first), `embed.py` (LaBSE), pin `requirements.txt`.

## 2026-12-07 · Takudzwa

**Done:** project scaffold, environment setup (`setup_env.py`), pipeline runner (`run_pipeline.py`), the work split by
hardware (WORKPLAN §4), and decisions D01–D11.
