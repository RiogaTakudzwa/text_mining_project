# 8. Limitations

> Draft, 2026-12-16 (Takudzwa). Sources: PROJECT.md §6, OUTLINE §8, DECISIONS D16, D18, D22, D27, D29; Sections 3.3,
> 6.1, 6.3. The clustering items are a first pass. Giorgio: please extend them from 4.4/6.2 after the D27 rewrite.

**Translation quality is judged by one model, not by people.** There are no human reference translations, and none of
us reads Czech or Slovenian. Fidelity comes from one open-weight LLM judge (Qwen3.8 27B). It found all 40 planted errors
and the three genuine major errors among 20 hand-checked controls (Section 3.3), but it also missed errors we found by
reading (Table 6.1e, row 5). The major-error rates are therefore lower bounds. The judge was asked about meaning, not
sentiment, by design. A translation that keeps the meaning but drops a hedge or flattens irony, the mechanism H1
proposes, may be judged faithful or only "minor". Our finding that nine in ten label changes happen on faithful
translations therefore says that the meaning survived, not that every nuance did.

**Two MT systems, one direction.** We translate only into English, with one strong and one weaker system, both
open-weight encoder–decoder models. LLM translators were tried on 200 sentences only (Section 3.3), and commercial
systems not at all. Translating out of English, or between two other languages, may behave differently.

**Two languages, one register.** Czech and Slovenian are both Slavic, and the text is parliamentary speech, which is
formal and often indirect. The results need not hold for informal text, for languages further from English, or for
sentiment that depends on context beyond one sentence.

**Sentence-level labels, without the speech.** Each label was given to one sentence out of context. Sentiment that
depends on the surrounding speech is invisible to both the annotators and the models.

**Label quality caps what can be measured.** Raw agreement between annotators is 0.77 (Czech) and 0.74 (Slovenian), so
part of every "error" is disagreement about the gold label, and a translation cannot do better than that ceiling.
Slovenian has only 181 positive sentences in total, so its positive-class F1 is noisy even with five folds. The
subsets also differ in labelling habits: 54% of Slovenian sentences are Neutral, against 33% of Czech ones. This is why
pooled models confound translation with label priors (Section 4.3), and why we measure H1 per language.

**The English control comes from another parliament.** Native English sentences are from the UK parliament. They show
how hard English parliamentary sentiment is, but they are not a parallel reference for the Czech or Slovenian
sentences, and their label mix differs.

**Training noise is not in the intervals.** The paired bootstrap resamples test sentences, not training runs. We
measured training noise only for the per-language XLM-R models, with one second run (Section 6.1.2). It is large: the
two runs give different labels to 14–17% of sentences on the same text, and their macro-F1 on Slovenian originals differs
by 0.030, an interval that excludes zero. Differences of two or three points between setups, such as the Slovenian
translate-train gain, are therefore within training noise even when the bootstrap interval excludes zero. The other
setups (pooled, translate-train, sparse, static) were trained once, and two runs give only a rough idea of the spread.

**Some design choices were made after seeing results.** The per-language XLM-R models (D22) were adopted after the
pooled model's Slovenian result. Their training length was raised to 20 epochs after the first run undertrained (before
looking at test results). Centring the static vectors (D29) was added after the plain version collapsed. Each change
is reported together with the result that prompted it, and the earlier versions are reported where they are
informative.

**XLM-R is not tuned.** We use standard fine-tuning settings, not a hyperparameter search (D21). Our F1 is therefore
probably a little below what a tuned model would reach. This affects the absolute scores, not the comparison between
originals and translations, which uses one fixed model.

**Sparse and static models cannot read both texts cleanly.** A sparse model has one vocabulary per language, so its
comparisons always involve two models. Static vectors share a space, but loosely: a model trained on one language loses
0.02–0.12 reading the other, even without translation (Section 6.3.2). Only XLM-R gives a clean same-model test.

**Flagged translations are kept.** Translations with automatic failure flags (1.0% for MADLAD, 1.8% for NLLB-600M) stay
in every result (D16), because removing them would remove the hardest sentences. Without them, the H1 comparisons move
by at most 0.002 (Section 6.1.2).

**Clustering.** The fine-tuned XLM-R space is partly circular: it is the classifier's own representation, so its
clusters partly reproduce its labels. Its out-of-fold vectors come from five different fold models, so a clustering of
all folds at once partly recovers the folds. Clustering is therefore done within each fold (D27).
HDBSCAN, after a UMAP reduction, is unstable on these spaces: its clusters change with the UMAP seed (mean ARI between
seeds 0.32–0.63), and some Slovenian sets collapse to two or three clusters under some seeds and not others (6.2.5). We
therefore use it only as a qualitative check, not as a test of H3.
HDBSCAN is also sensitive to tiny changes in the input: on LaBSE vectors computed on a CPU, which differ from the GPU
ones by about 0.001 in cosine, the Slovenian MADLAD set gives about 10 clusters with 39% noise instead of 2–3, while
k-means and pair retrieval move by at most 0.005. The committed results use the GPU vectors (Appendix B).

The k-means results depend on k, and at k = 3 LaBSE's partition is not determined by the data: seeds disagree (mean ARI
0.42–0.57), the co-assignment ranges from 0.31 to 0.95 between runs, and clustering all folds at once gave 0.39 instead
of 0.72 (6.2.1). Our conclusion on H3 therefore rests on k ≥ 5 and on the nearest-neighbour test, not on the main
setting k = 3. Clustering within each fold (D27) also means small samples, about 515 originals and 515 translations, so
at k = 20 a cluster holds about 50 sentences, and LaBSE's partitions at k ≥ 10 change from seed to seed (ARI 0.11–0.24
over all fits).
The two pair measures can disagree: co-assignment in a joint fit rises with k for LaBSE, while the ARI between separate
fits falls (6.2.2), so a conclusion drawn from one measure alone would depend on that choice. The TF-IDF baseline's
preprocessing for clustering was fixed in advance (lemmas, no stop-words) and never varied. Finally, the UMAP figure is a
two-dimensional projection that distorts distances; it illustrates the result, and every number comes from the full
spaces.
