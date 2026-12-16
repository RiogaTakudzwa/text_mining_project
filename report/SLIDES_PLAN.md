# Slides plan (oral presentation, PowerPoint)

> Draft, 2026-12-16 (Takudzwa). The brief requires PowerPoint slides for the oral presentation and says the discussion
> will also cover theoretical and implementation questions. It gives no time limit: **[TO CONFIRM: talk length]**. This
> plan assumes about 15 minutes, roughly one minute per main slide, plus backup slides for questions.
> Status: **ready** = the figure or table exists; **make** = a new slide graphic is needed; **wait** = depends on open work.

## Principles

- One message per slide, stated as the slide title (a sentence, not a topic).
- Numbers on slides come from `results/metrics/` or the report tables, never retyped from memory.
- Each presenter covers their own track: Giorgio data, sparse models and clustering; Takudzwa MT, XLM-R, error analysis
  and the representation comparison. Presenters are only a suggestion.
- Reuse report figures where possible, and redraw tables as simple charts (no dense tables on slides).

## Main slides

| # | Title (the message) | Content / visual | Source | Status | Presenter |
|---:|---|---|---|---|---|
| 1 | Does machine translation preserve sentiment? | title, names, course | – | make | both |
| 2 | Translate-to-English pipelines assume sentiment survives MT | the translate-then-classify pipeline; why sentiment might not survive (hedges, irony, politeness); Mohammad et al. 2016 | 1, 2 | make | Takudzwa |
| 3 | Two questions, three hypotheses, stated before any results | RQ1 classification, RQ2 clustering; H1–H3 in one line each | 1 | make | Takudzwa |
| 4 | ParlaSent: Czech is mostly negative, Slovenian mostly neutral | label mix per subset; agreement 0.77 / 0.74; UK English as control | `audit_label_mix.png`, 3.1–3.2 | ready | Giorgio |
| 5 | We translated every sentence with a strong and a weak MT system | MADLAD 3B vs NLLB 600M; LLM judge calibrated on planted errors; major errors 10.5% vs 32.5% | Table 3.3e | make (bar chart) | Takudzwa |
| 6 | The design: one model reads both texts, so a change comes from the text | design diagram: original → MT → same per-language model; 5-fold CV grouped by document; translate-train | `protocol_fold.png`, 5.1, D22 | make (diagram) | Takudzwa |
| 7 | Representations: sparse, static, contextual | three families; which share a space across languages | Table 4.2a | make | Giorgio |
| 8 | A pooled multilingual model "loses" 10 points on Slovenian, but not because of translation | pooled vs per-language; labelling habits (54% vs 34% Neutral) | 6.1.1, Table 6.1b | make (chart) | Takudzwa |
| 9 | Reading the translation costs the per-language model nothing | macro-F1 with CIs: original vs MADLAD vs NLLB, and translate-train | Table 6.1a | make (dot plot with CIs) | Takudzwa |
| 10 | 17–18% of labels change, and the changes balance out | change matrix CZ vs SL; Czech drift to Neutral (H2 pattern), Slovenian balanced | Table 6.1c–d | make (two heatmaps = outline Figure 3) | Takudzwa |
| 11 | Nine in ten label changes are faithful translations of borderline sentences | major-error rate changed vs unchanged; change rate by confidence | `ea_errors_vs_changes.png`, `ea_changes_by_confidence.png` | ready | Takudzwa |
| 12 | The sparse baseline agrees, far below XLM-R | TF-IDF vs XLM-R; weighting barely matters | 6.1.5–6.1.6, Table 6.3a | wait (#16) | Giorgio |
| 13 | RQ2: do an original and its translation land in the same cluster? | co-assignment by space and k; LaBSE vs XLM-R vs TF-IDF | `cl_coassign_by_k.png`, `cl_umap.png`, 6.2 | wait (D27 rewrite) | Giorgio |
| 14 | Across five representations, translation never costs measurable accuracy | translate-train − originals: 10 comparisons, 0 losses, 7 gains | 6.3.3 | make (forest plot) | Takudzwa |
| 15 | We reproduce the published ParlaSent baseline | R² 0.489 vs 0.500, 0.553 vs 0.561 | Table 4.3c | make (small table) | Takudzwa |
| 16 | Verdict on H1–H3, and what it means in practice | H1 not supported as loss; H2 pattern without loss; H3 **[wait]**; "translate, but train on translations too" | 6.1.4, 7 | wait (H3) | both |
| 17 | Limitations | LLM judge as lower bound; one direction, two languages; one seed per fold; post-hoc choices disclosed | 8 | make | both |

## Backup slides (for questions)

| Topic | What to have ready | Source |
|---|---|---|
| Leakage | the four leakage checks; document-grouped folds; vocabulary fitted per fold; no back-translation augmentation | 5.2, D06, D15 |
| Statistics | paired bootstrap (what it resamples, what it does not); exact McNemar; Cohen's κ; Wilson intervals | 5.3 |
| Macro-F1 vs accuracy | why macro-F1 with 7% Slovenian positives | 5.3 |
| Preprocessing | which steps help the sparse model (ablation); why transformers get raw text | 4.1, D04, D24 |
| TF-IDF, binary, TF | formulas; L2 normalisation; char n-grams for Slavic morphology | 4.2 |
| Static embeddings | fastText subwords; alignment (RCSLS); why averaging loses negation scope; centring | 4.2, 6.3.2 |
| XLM-R | pretraining, fine-tuning settings, `<s>` token, why per-language models, 20 epochs | 4.3, D21, D22 |
| LaBSE vs XLM-R spaces | trained on translation pairs vs sentiment-tuned; circularity of Alternative B | 4.4 |
| Clustering metrics | ARI, NMI, co-assignment, silhouette; per-fold clustering (D27) | 4.4, 5.3 |
| MT and the judge | MADLAD vs NLLB architecture; judge prompt; calibration with planted errors; costs | 3.3, D18–D20 |
| Published baseline | regression on six levels, R²/MAE, mapping to three classes | 4.3, D28 |
| Reproducibility | three pipeline profiles; committed outputs; hardware and runtimes | Appendix B, 5.4 |
| Error-analysis examples | Table 6.1e rows (mistranslated verb, judge miss) | 6.1.3 |

## New graphics to make (in order of value)

1. Slide 9: dot plot of macro-F1 with 95% intervals, original vs translation, per language and training text (Table 6.1a).
2. Slide 10: two 3×3 label-change heatmaps, Czech and Slovenian (Table 6.1d; outline Figure 3, also wanted in the report).
3. Slide 6: design diagram (original → MT → same model; translate-train), built from `protocol_fold.png`.
4. Slide 14: forest plot of the ten translate-train − originals differences across representations.
5. Slide 5: bar chart of major-error rates for the four MT systems with Wilson intervals.
6. Slide 8: pooled vs per-language bars for Slovenian, with the Neutral shares.

Charts 1, 2 and 4 can be scripted from `results/metrics/` (a `report/tools/slide_figures.py`), so they stay in step
with the numbers.
