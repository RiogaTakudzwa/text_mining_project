# 1. Introduction

> Draft, 2026-12-16 (Takudzwa). Sources: PROJECT.md §1 (research questions and hypotheses, written on 2026-12-07 before
> any experiment); DECISIONS D20, D22, D23, D26–D29; Sections 3.3, 6.1, 6.2, 6.3.

A common way to analyse text in many languages is to translate it into English first and then use English tools. The
tools are better, there are more of them, and one pipeline serves every language. Machine translation (MT) is now good
enough that this is often the practical choice. Translate-test, as cross-lingual NLP calls it, can be a strong
baseline against multilingual models (Artetxe et al., 2023). But a translation is judged by whether it keeps the
*meaning*. Sentiment often lives in things a translation can keep the meaning of and still lose: a hedge, an
intensifier, irony, a politeness formula. Mohammad et al. (2016) found that translating Arabic posts into English,
manually or automatically, moved positive and negative texts towards neutral in the eyes of human annotators, although
an automatic sentiment system recovered from part of this.

Parliamentary speech is a demanding test of this. Sentiment in debates is often indirect, carried by procedure, irony
and courtesy rather than by evaluative words. It is also a domain where multilingual analysis is in demand: political
scientists study sentiment and position-taking across parliaments (Abercrombie & Batista-Navarro, 2020). ParlaSent
(Mochtak et al., 2024) provides sentence-level sentiment labels for several European parliaments, which lets us
translate sentences with known labels and ask what survives.

We study Czech and Slovenian parliamentary sentences from ParlaSent, translated into English by two open MT systems: a
strong one (MADLAD-400 3B) and a weaker one (NLLB-200 600M), which makes three times as many major errors. Native English
sentences from the UK parliament serve as a control. We ask two questions, one for each of our text-mining tasks:

- **RQ1 (classification):** Does the sentiment label survive translation? We compare classifier accuracy against the
  human labels on originals and on their translations, and how often the two predictions for a sentence agree.
- **RQ2 (clustering):** Does an original and its translation end up in the same place in representation space? We
  compare clusterings of originals and translations in several representation spaces.

Before running any experiment, we stated three hypotheses:

- **H1:** MT shifts sentiment towards *neutral*, because it weakens hedges, intensifiers, irony and politeness formulas.
- **H2:** Czech sentences are mostly negative and Slovenian ones mostly neutral, so H1 should show up as many
  Negative → Neutral changes in Czech and little visible change in Slovenian.
- **H3:** General semantic embeddings (LaBSE, trained on translation pairs) keep an original and its translation
  together almost by design. Sentiment-tuned embeddings (fine-tuned XLM-R) keep them together less often. If so,
  translation preserves *meaning* while shifting *sentiment*.

For classification, a TF-IDF + logistic regression baseline is compared with fine-tuned XLM-R. For clustering, TF-IDF +
SVD is compared with LaBSE and with the fine-tuned XLM-R vectors. Section 6.3 adds binary and term-frequency weightings
and static word embeddings, so that every family of representation is covered.

**Contributions.**

1. **A design that separates translation from everything else that changes with it.** One XLM-R model per language
   reads both the original and its translation, so a label change can only come from the text (D22). We show that the
   usual pooled multilingual model confounds translation with the labelling habits of the different ParlaSent subsets: it
   loses 10 points of macro-F1 on Slovenian translations for that reason alone. A local LLM judge checked the
   faithfulness of every translation whose label changed (D23). Two MT systems of different quality test whether
   better translation keeps sentiment better. Rerunning the ParlaSent paper's own XLM-R-base setup reproduces its
   published results, which validates the pipeline (D28).
2. **H1 is not supported as a loss of sentiment.** Reading the translation instead of the original costs a
   per-language classifier no measurable accuracy, in each of two training runs, and a classifier trained and tested
   on translations does at least as well as one trained and tested on originals. 17–18% of sentences change label,
   but nine in ten of those translations are judged faithful, and retraining with another seed changes almost as many
   labels (14–17%) on the same text. The changes concentrate on sentences the model was already unsure about, and the weaker MT
   system changes as many labels as the stronger one. The Czech shift towards Neutral that H2 predicted does appear,
   without costing accuracy. These results hold across five representations (Section 6.3).
3. **H3 is supported, and it ties RQ2 back to RQ1.** In LaBSE, an original's nearest translation is its own for
   99.9–100% of sentences; in the fine-tuned XLM-R space, for 30% (Czech) and 8% (Slovenian). Clustered, LaBSE keeps
   more pairs together than XLM-R at every k from 5 on, and the gap widens as the clusters get finer. The pairs that
   the XLM-R space separates are mostly those whose label changes after translation. Translation keeps the meaning, and
   where it does move a sentence in the sentiment space, the label moves with it. We also show that out-of-fold
   vectors from different fold models of a fine-tuned encoder cannot be clustered together (D27).

**Roadmap.** Section 2 reviews related work. Section 3 describes the data and the translations, including the check of
translation fidelity. Section 4 covers preprocessing, representations and models. Section 5 sets out the evaluation
protocol, the precautions against leakage and the metrics. Section 6 reports the results for RQ1, RQ2 and the
representation comparison. Section 7 discusses them, and Sections 8 and 9 give limitations and conclusions.
