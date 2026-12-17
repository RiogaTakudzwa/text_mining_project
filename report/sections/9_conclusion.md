# 9. Conclusion and future work

> Draft, 2026-12-16 (Takudzwa). Sources: Sections 6.1–6.3 and 7. No new numbers.

We asked whether machine translation into English preserves the sentiment of Czech and Slovenian parliamentary
sentences (RQ1), and whether an original and its translation end up in the same place in representation space (RQ2).

**RQ1.** At the level of three sentence labels, translation preserves sentiment. One per-language XLM-R model, reading
the original and then its translation, scores both equally well, in each of two training runs. A model trained and
tested on translations does at least as well as one trained and tested on originals. Labels change on 17–18% of
sentences, but nine in ten of those translations are faithful, the changes fall on sentences the model was already
unsure about, and retraining the model with another seed changes almost as many labels (14–17%) on the same text. A weaker MT system,
with three times as many major errors, changes as many labels and costs no more accuracy. The Czech drift towards
Neutral that we predicted appears, but it comes from a model trained on Czech reading English, not from what
translation did to the Czech. The same answer holds for the sparse baseline and across five representations: training on
translations never loses significantly, and gains significantly in seven of ten comparisons (six once training noise
is allowed for).

**RQ2.** It depends on the space, as H3 predicted. A space trained on translation pairs (LaBSE) keeps an original and its
translation together: the nearest translation is the sentence's own in essentially every case, and with clustering,
pairs stay together more often as clusters get finer. A sentiment-tuned space (fine-tuned XLM-R) keeps them together far
less often, and the pairs it separates are mostly those whose label changes. RQ2 thus ties back to RQ1: translation
keeps the meaning, and mostly the sentiment too.

**For practice.** Translate-then-classify is a sound pipeline for this kind of text, if the classifier is trained on
translated text as well. The larger risk is a different one: a model trained on one parliament's labels and applied to
another's carries over that parliament's labelling habits, and the resulting loss is easily mistaken for a translation
effect.

**Future work.**

- **More training runs.** One second run showed that training noise is as large as the effects in question. Several
  runs per setup, for every model family, would turn the label-change rates and the small F1 differences into
  estimates with a spread.
- **Look for the H1 mechanism directly.** Our labels have three levels, and the nuances H1 is about (hedges,
  intensifiers, irony) may move a sentence within a level. Contrast sets of sentences with and without such markers,
  or ParlaSent's six-level labels, would test it with more resolution.
- **Human judgements of translation.** Fluent readers of Czech and Slovenian could judge fidelity *and* sentiment
  directly, which our LLM judge was deliberately not asked to do.
- **More languages and directions.** Languages further from English, translation out of English, LLM and commercial
  MT systems, and informal text, where sentiment is carried differently.
- **Context.** Labelling and translating whole speeches instead of single sentences would show whether context protects
  sentiment through translation, or exposes losses that single sentences hide.
