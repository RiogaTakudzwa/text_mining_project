# Abstract

> Draft, 2026-12-16 (Takudzwa). About 190 words. Numbers from Sections 6.1–6.3.

Pipelines that translate text into English before analysing it assume that sentiment survives machine translation
(MT). We test this on Czech and Slovenian parliamentary sentences from ParlaSent, translated by a strong (MADLAD-400 3B)
and a weaker (NLLB-200 600M) open MT system, with native English as a control. For classification, one fine-tuned
XLM-R model per language reads each original and its translation. It loses no measurable accuracy on translations
(macro-F1 Czech 0.692 → 0.703, Slovenian 0.607 → 0.606), and training on translations does better still. Labels change
on 17–18% of sentences, but nine in ten of these translations are judged faithful by an LLM judge, and the changes fall
on sentences the model was unsure about. The predicted Czech drift towards Neutral appears, but comes from the
classifier, not the translation. The same holds for a TF-IDF baseline and across five representations. For clustering,
LaBSE keeps an original next to its own translation for 99.9–100% of sentences; a sentiment-tuned XLM-R space does so
for 8–30%, and separates mostly the pairs whose label changes. Translation preserves sentence-level sentiment. The
larger risk is a classifier trained on another parliament's labelling habits.
