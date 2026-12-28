# Slides plan (oral presentation, PowerPoint)

> Draft, 2026-12-16 (Takudzwa). The brief requires PowerPoint slides for the oral presentation, and the discussion
> also covers theoretical and implementation questions. **Format: 12 minutes, strictly timed, then Q&A.** Bring a
> timer. The plan below budgets 11 min 30 s, leaving 30 s of slack.
> Status: **ready** = the graphic exists (`results/figures/`, regenerate with `report/tools/slide_figures.py`);
> **make** = to build in PowerPoint (diagram or text); **wait** = depends on open work.

## Principles

- One message per slide, stated as the slide title (a sentence, not a topic). About one minute per content slide.
- Numbers on slides come from `results/metrics/` or the report tables, never retyped from memory.
- Colour has one meaning across the deck: original text blue, MADLAD translation orange, NLLB-600M aqua. Pooled vs
  per-language models are violet and green.
- Each presenter covers their own track: Giorgio data, sparse models and clustering; Takudzwa MT, XLM-R, error analysis
  and the representation comparison. Presenters are only a suggestion; rehearse the hand-overs.
- Everything else (method details, extra tables) goes in the backup slides, for Q&A.

## Main slides (12 minutes)

| # | Title (the message) | Content / visual | Source | Status | Time | Presenter |
|---:|---|---|---|---|---:|---|
| 1 | Does machine translation preserve sentiment? | title, names, course | – | make | 0:10 | both |
| 2 | Translate-to-English pipelines assume sentiment survives MT | why it might not (hedges, irony, politeness; Mohammad et al. 2016); RQ1, RQ2; H1–H3 in one line each | 1, 2 | make | 1:10 | Takudzwa |
| 3 | ParlaSent: Czech is mostly negative, Slovenian mostly neutral | label mix per subset; agreement 0.77 / 0.74; UK English as control | `audit_label_mix.png` | ready | 0:50 | Giorgio |
| 4 | MADLAD makes a third as many major errors as NLLB-600M | four MT systems, LLM judge calibrated on planted errors | `slide_mt_errors.png` | ready | 0:50 | Takudzwa |
| 5 | The design: one model reads both texts, so a change comes from the text | diagram: original → MT → same per-language model; 5 folds grouped by document; translate-train; three representation families | Table 4.2a (fold diagram `protocol_fold.png` on backup slide 14) | ready | 1:10 | Takudzwa |
| 6 | The pooled model's Slovenian loss comes from English labelling habits | why we measure per language | `slide_pooled_trap.png` | ready | 0:50 | Takudzwa |
| 7 | Reading the translation costs the per-language model nothing | accuracy on originals vs translations, in two training runs; translate-train at least as good | `slide_accuracy.png` | ready | 1:00 | Takudzwa |
| 8 | Labels change on 17–18% of sentences; only Czech drifts towards Neutral | change matrices (the H2 pattern), with the accuracy unchanged; retraining alone changes 14–17% | `slide_label_changes.png` | ready | 1:00 | Takudzwa |
| 9 | Nine in ten label changes are faithful translations of borderline sentences | major-error rate changed vs unchanged; change rate by confidence | `ea_errors_vs_changes.png`, `ea_changes_by_confidence.png` | ready | 1:00 | Takudzwa |
| 10 | RQ2: LaBSE keeps a sentence next to its translation; the sentiment space does not | own translation nearest: LaBSE 99.9–100%, XLM-R 30% / 8%; co-assignment by k (LaBSE rises to 0.92–0.93, XLM-R falls to 0.37 / 0.14); the pairs XLM-R splits are the label changes (68% vs 9% Czech) | `cl_coassign_by_k.png`, `cl_umap.png` as backup, 6.2 | ready | 1:20 | Giorgio |
| 11 | Across five representations: no losses, 7 gains out of 10 | translate-train vs originals; sparse baseline far below XLM-R; published baseline reproduced (one line) | `slide_robustness.png`, Table 4.3c | ready | 0:50 | Giorgio |
| 12 | Verdict on H1–H3, and what it means in practice | H1 not supported as a loss; H2 pattern holds, caused by the classifier; H3 supported; "translate, but train on translations too"; the bigger risk is another parliament's label habits; two limitations (judge is a lower bound; one direction, two languages) | Table 7a, 7.5, 8 | make | 1:20 | both |
| | | | | | **11:30** | |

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
| Sparse baseline vs XLM-R | TF-IDF vs XLM-R macro-F1; binary vs TF vs TF-IDF | 6.1.5–6.1.6, Table 6.3a |
| Static embeddings collapse | plain vs centred averages (0.24 → 0.48) | Table 6.3b |
| Training noise | a second run with another seed: 14–17% of labels change on the same text; H1 and the Czech drift hold; Slovenian F1 0.607 vs 0.637 | 6.1.2, D30 |
| Limitations (full list) | everything in Section 8 | 8 |

## Graphics

Made by `report/tools/slide_figures.py` from the committed metrics (`results/figures/slide_*.png`):
`slide_mt_errors.png` (4), `slide_pooled_trap.png` (6), `slide_accuracy.png` (7), `slide_label_changes.png` (8),
`slide_robustness.png` (11). The design diagram (5) is drawn in PowerPoint, and
`protocol_fold.png` is on backup slide 14; title and verdict slides (1, 2, 12) are text. The deck crops the titles out
of the `slide_*.png` charts, because the slide titles already say the same. Slide 10 uses Giorgio's `cl_coassign_by_k.png` (`src/plot_clustering.py`).

## Timing rehearsal

Run the deck at least twice with a timer. If a run goes over, cut from slides 3, 6 and 11 first; slides 7–9 carry RQ1
and slide 10 carries RQ2.
