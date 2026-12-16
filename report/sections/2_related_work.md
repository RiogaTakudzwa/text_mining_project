# 2. Related work

> Draft, 2026-12-16 (Takudzwa). References checked on 2026-12-16 (see references.md). Giorgio: add a paragraph on
> clustering and cluster-stability evaluation if you think 4.4 needs one here.

**Sentiment after translation.** The question of whether sentiment survives MT is about as old as multilingual sentiment
analysis. Balahur and Turchi (2012) translated training data with three MT systems and concluded that MT was mature
enough to build sentiment classifiers for languages with few resources. Araújo et al. (2020) applied sixteen English
sentence-level methods to machine-translated text and compared them with three language-specific methods on fourteen
labelled datasets. Both measure *accuracy*: whether a classifier on translations does as well as one on originals. The
closest study to ours is Mohammad et al. (2016). They had Arabic social-media posts and their English translations
(manual and automatic) labelled independently by human annotators. Translation introduced marked changes in sentiment,
and positive and negative posts were often translated into neutral ones. Sentiment expressions were often mistranslated
as neutral, but an automatic sentiment system recovered from part of this. This is the source of our H1. A recent
preprint (Kathunia et al., 2024) reports little change in F1 after translating French, German and Spanish product
reviews into English, and a clear drop for Japanese and Chinese, though without significance tests.

Our study differs in three ways. First, it asks whether *the same model* gives the same label to a sentence and its
translation, not only whether accuracy holds: equal accuracy can hide many changed labels. Second, every changed label
is checked for whether the translation was faithful, which separates translation errors from changes on faithful
translations. Third, the domain is parliamentary speech in two Slavic languages, where sentiment is often indirect.

**MT for cross-lingual classification.** Cross-lingual NLP uses MT in two standard ways: translate the test set into
English and use an English model (*translate-test*), or translate the training set and train in the target language
(*translate-train*). Both were defined as baselines on the XNLI benchmark (Conneau et al., 2018). Translated text has
properties of its own: translating parts of an example independently changes cues that models rely on (Artetxe et al.,
2020). Artetxe et al. (2023) show that translate-test does much better than assumed once the MT system is strong and the
mismatch between training on original text and testing on translated text is reduced. One of their remedies is to make
the training data look like MT output. Our translate-train condition, which trains and tests on MADLAD's English, uses
this logic. It removes that mismatch from the comparison with originals.

**Multilingual representations.** XLM-R (Conneau et al., 2020) is a multilingual encoder pretrained on CommonCrawl in
100 languages, and the usual starting point for fine-tuned classification across languages. LaBSE (Feng et al., 2022)
is trained on translation pairs to place a sentence and its translation close together, so it is the natural space in
which to ask whether a translation "lands in the same place" (RQ2). Static word embeddings can share a space too: the
aligned fastText vectors (Bojanowski et al., 2017; Joulin et al., 2018) map each language's word vectors into one space
shared with English. Multilingual representations carry a language-specific component, which centring each language's
representations reduces (Libovický et al., 2020). We needed this for averaged static vectors (Section 6.3.2).

**Parliamentary sentiment and ParlaSent.** Abercrombie and Batista-Navarro (2020) review 61 studies of sentiment and
position-taking in parliamentary debates. ParlaSent (Mochtak et al., 2024) adds sentence-level sentiment labels for seven
languages of European parliaments. The authors treat sentiment as regression on a
six-level scale and release XLM-R-parla, an XLM-R further pretrained on parliamentary proceedings and fine-tuned on
ParlaSent. We use its data, reproduce its XLM-R-base baseline (Section 4.3), and keep its three-class labels for our
own experiments.

**Judging translations without references.** We have no human reference translations, so translation quality cannot be
scored by reference-based metrics. Large language models have been shown to be state-of-the-art evaluators of
translation quality, with or without references (Kocmi & Federmann, 2023). We follow this approach with an open-weight
model run locally, calibrated on planted errors and hand-checked controls (Section 3.3). The MT systems themselves are
MADLAD-400 3B (Kudugunta et al., 2023) and NLLB-200 (NLLB Team, 2022).
