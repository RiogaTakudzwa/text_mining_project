# 7. Discussion

> Draft, 2026-12-16 (Takudzwa). Sources: Sections 3.3, 3.4, 4.4, 6.1–6.3; DECISIONS D22, D23, D25–D29. Every number
> here is reported, with its interval, in the section cited next to it. The verdict paragraphs of 6.1.4 and 6.2.7 can
> shrink to one line each once this section is final, to avoid saying everything twice.

## 7.1 The hypotheses

*Table 7a. The three hypotheses, stated before any experiment (Section 1), and what we found.*

| Hypothesis | Verdict | Main evidence |
|---|---|---|
| **H1:** MT shifts sentiment towards Neutral | **Not supported** as a loss of sentiment | Same per-language model: no accuracy loss on translations (Czech 0.692 → 0.703, Slovenian 0.607 → 0.606), in each of two training runs; trained on translations, at least as good (6.1.1, 6.1.2) |
| **H2:** many Negative → Neutral changes in Czech, little visible change in Slovenian | **The pattern holds; the cause is different** | Czech 260 changes into Neutral vs 93 out, Slovenian 215 vs 214 (6.1.2); a model trained on the Czech translations recovers the gold label mix (6.1.3) |
| **H3:** LaBSE keeps pairs together, sentiment-tuned XLM-R less often | **Supported** | Own translation nearest: LaBSE 99.9–100%, XLM-R 30% / 8% (6.2.3); co-assignment at k = 20: 0.92–0.93 vs 0.37 / 0.14 (6.2.2) |

**H1.** The hypothesis named a mechanism: translation weakens hedges, intensifiers, irony and politeness formulas,
so sentiment fades towards Neutral. We see the mechanism at work on single sentences. In Table 6.1e, row 1, the
ironic *ten onen slavný* becomes a plain "famous". But we do not see it in the aggregate. Labels change on 17–18% of
sentences, yet accuracy does not fall, and retraining the same model with another seed changes almost as many labels
(14–17%) without any translation at all. A classifier trained on the English translations finds the sentiment in them as
well as, or better than, a classifier trained on the originals finds it in the source. If translation had removed the
sentiment, no classifier trained on translations could recover it. At the resolution of three sentence-level labels,
what translation removes is the surface cue a particular model relied on, not the sentiment.

**H2.** The predicted asymmetry is there, but for a different reason than we expected. We expected MADLAD to weaken
Czech negativity, which Czech has a lot of. Instead, the shift comes from the classifier: a model that learnt
Czech cues for negativity falls back to Neutral when it reads English, where those cues are absent. The model trained
on the English of the same sentences labels them with the gold mix (53.8 / 31.6 / 14.6% against 53.8 / 33.3 / 12.9%).
The sparse models show no Czech drift at all (6.1.5). H2 therefore describes what a model trained in one language does
when it reads another, not what translation does to Czech.

**H3.** The two spaces behave as predicted. LaBSE was trained to place a sentence next to its translation, and it does:
an original's nearest translation is its own for essentially every sentence. The fine-tuned XLM-R space (the pooled
classifier's, D21) has given up most of the information about *which* sentence it is reading, and keeps mainly *how the
classifier reads it* (6.2.3). The last clause of H3, that translation "preserves meaning while shifting sentiment",
needs qualifying in the light of RQ1. The pairs that XLM-R separates are mostly those whose label, from the same pooled
model, changes after translation (6.2.4). RQ1 traced such changes to borderline sentences and, for the pooled model on
Slovenian, to label priors, not to sentiment lost in translation (6.1). Translation
preserves the meaning, and it mostly preserves the sentiment as well. Where the classifier's reading does change, the
sentiment space moves the sentence with it.

## 7.2 Failure cases

The label changes fall into four kinds, in decreasing order of frequency (6.1.3).

1. **Borderline sentences, faithfully translated.** Nine in ten changed sentences are judged faithful. They cluster
   where the model was unsure: below 60% confidence, 39% (Czech) and 63% (Slovenian) change label, against 12–13%
   above 95%. On these sentences neither label is reliably right (the original's label is correct for 40–49%, the
   translation's for 44–46%). This is a change of reading, not of meaning. Retraining alone moves the same kind of
   sentence: 36–40% of the sentences that change under translation also change between two training runs on the
   original (6.1.2).
2. **Lost surface cues.** Irony and evaluative idiom can survive as meaning but lose the cue a model learnt. Table 6.1e,
   row 1, is the clearest case. Row 2 shows the more common form: a plainly negative English sentence ("a serious
   threat") that the Slovenian-trained model labels Neutral, because it did not learn English negativity.
3. **Translation errors that change the sentiment.** About one in ten changed sentences has a major translation error,
   usually a single mistranslated word (79 of 98) or a name (16). In row 3, *spuščal* rendered as "underestimate" turns
   a reproach into a compliment. On Slovenian, such changes usually cost accuracy (the original's label is right 60%
   of the time, the translation's 34%). They are rare, and no more common among changed than among unchanged
   sentences (10–11% either way).
4. **Errors the judge misses.** In row 5 an insult (*nesvéprávných*, "legally incapacitated") becomes "not arbitrary",
   and the judge accepts it. The major-error rates are lower bounds, and some changes we count as faithful are not.

For clustering, the failure cases are of method, not of translation. A k = 3 partition of LaBSE's space is close to
arbitrary, because the space has no coarse structure (silhouette 0.03): seeds disagree with one another, and the
co-assignment ranges from 0.31 to 0.95 between runs (6.2.1). Clustering out-of-fold XLM-R vectors from all folds at
once partly recovered the folds, more than the sentiment, and made XLM-R look stable across k (D27). Both were caught by
checks that do not depend on the clustering: the seed stability, and the nearest-neighbour test.

## 7.3 Why the models differ

**Sparse vs contextual.** XLM-R is 0.24 macro-F1 ahead on Czech and native English, and 0.08 on Slovenian (6.1.6).
A bag of words has no access to negation scope, irony or word order, all of which parliamentary sentiment relies on.
On Czech it also suffers from inflection: each lemma has many word forms, and lemmatising makes little difference
(4.1). This is a likely reason why the Czech sparse model gains most from translate-train (+0.052): a model trained on
the English of the same sentences has about a quarter fewer features, so the same training data covers them more
densely (6.1.5).
The choice of weighting (binary, TF, TF-IDF) matters much less than the choice of family (6.3.1).

**Czech vs Slovenian.** Slovenian is harder for every XLM-R setup (0.607 against 0.692 on originals), and the gap to
the sparse model is smallest there. Three properties of the data make it harder. It is the most Neutral subset (54%,
against 33% for Czech), so the two minority classes are small: only 181 Positive sentences (7%) in total, which makes
Positive F1 noisy. Its annotator agreement is lower (0.74 against 0.77), and its models are less stable: two training runs that differ
only in the seed score 0.607 and 0.637 on the same Slovenian originals, against 0.692 and 0.701 on Czech (6.1.2). And its labelling habits differ from those of the subsets a
pooled model learns from: the pooled model labels 33% of Slovenian translations Neutral, against 54% gold, and loses 10
points on them (6.1.1). Slovenian's label changes are also not concentrated in one direction (215 into Neutral, 214
out), probably because there is less negativity to lose and the Slovenian model's Neutral prior is already high.

**Pooled vs per-language.** The largest losses in this project do not come from translation. A pooled XLM-R model
loses 10 points on Slovenian translations, and the sparse English model 13. Both disappear when the classifier is
trained on the same subset it is tested on. Each subset of ParlaSent comes with its own labelling habits: 26% of UK
English sentences are Neutral, against 54% of Slovenian ones. A model trained on one subset brings that prior to
another, and through translation it is applied to text that now looks like the training language. This is the confound
the per-language design removes (D22), and it would be easy to mistake for a translation effect.

**LaBSE vs XLM-R.** The two spaces were trained for different things. LaBSE was trained to rank a sentence's
translation above other sentences, so meaning, not language or wording, decides where a sentence lands. Our XLM-R was
fine-tuned to predict three sentiment labels, which pulls sentences with the same label together, whatever they say
(silhouette 0.52–0.58 at k = 3, NMI with gold 0.22–0.29). Neither space is wrong. Each answers a different question about
the same pair. The static fastText space sits between them: aligned across languages, but loosely. Each language's average vectors
sit in their own region, so an original and its translation are close only after each language is centred (6.3.2).

## 7.4 Dataset biases

- **Label priors differ between subsets.** The largest source of apparent "translation loss" in this data. Any
  multilingual or cross-parliament model on ParlaSent should be checked per subset before its errors are attributed to
  language or translation.
- **Class imbalance.** Positive sentences are rare in every subset, and very rare in Slovenian. We report macro-F1,
  which weights the rare class fully, so Slovenian scores carry more noise than their size suggests.
- **Register.** Parliamentary speech is formal, indirect and procedural. Sentiment is often carried by courtesy and
  irony, which is what H1 is about, but this also means our sentences are not typical of the text that sentiment tools
  are usually built for.
- **The annotation ceiling.** Two annotators agree on 74–77% of sentences. Part of every disagreement between a model
  and the gold label is a disagreement between people, and on Czech, sentences the annotators disagreed on change
  label after translation more often (25.0% against 13.9%).
- **Sentences out of context.** Labels were given to single sentences. Sentiment that depends on the speech around a
  sentence is invisible to annotators, to models, and to our comparison.
- **The English control is not parallel.** UK parliamentary English differs from the Czech and Slovenian parliaments
  in topics and label mix. It shows how hard English parliamentary sentiment is, not what the translations should
  score.

## 7.5 What this means in practice

Translating parliamentary text into English before classifying it does not lose measurable sentence-level sentiment,
with either a strong or a weaker open MT system, *provided the classifier is trained on translated text too*. Training
on translations was never significantly worse than training on originals in ten comparisons across five
representations, and significantly better in seven (6.3.3), six of which do not depend on a training seed. The risk lies elsewhere: applying a classifier trained on one parliament's labels
to another's text, translated or not. For clustering, the choice of space decides the answer. A translation-trained
space such as LaBSE treats an original and its translation as the same sentence. A sentiment-tuned space treats them as
the same only when it reads the same sentiment in both.
