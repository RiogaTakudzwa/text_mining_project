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
- **Amended by D20:** the main system is MADLAD-400 3B, chosen by measured fidelity; NLLB-600M stays as a weaker second system.
- **Why:** open weights (CC BY-NC 4.0, non-commercial, which covers coursework), Czech and Slovenian in one model, fits easily on a 16 GB GPU, and a widely used baseline.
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

### D12: MT decoding parameters (resolves O6)
- **Status:** decided · **Owner:** Takudzwa · **Date:** 2026-12-09
- **Decision:** NLLB-200 600M distilled at Hugging Face commit `f8d333a`, float32, beam search with 4 beams, no sampling, `max_new_tokens=256`, no source truncation (a source over 512 tokens stops the run). Every sentence of CZ and SL is translated (all splits), one sentence at a time with no document context. Settings live in `configs/translate_nllb.yaml` and are repeated in every translation row.
- **Why:** deterministic decoding makes the translations reproducible: a rerun on the same machine gives identical output (checked). ParlaSent sentences are short (≤ 261 characters), so 256 new tokens is far above any real output. An output that hits the limit is a degenerate loop and gets reported, and none did. float32 because half precision can change beam-search results. The full run takes about 3 minutes on the RTX 5060 Ti, so there is no speed reason to cut corners.
- **Alternatives considered:** greedy decoding (slightly lower quality, no time to save); larger beams (little gain for short sentences); fp16 (faster, but less reproducible).
- **Report section:** 3.3 Translation, 5.4 Implementation details

### D13: `uid` = `<lang>-<orig_split>-<document_id>-<sentence_id>`
- **Status:** decided · **Owner:** Takudzwa · **Date:** 2026-12-09
- **Decision:** e.g. `CZ-train-200-457`. The two additional test sets get `orig_split = addtest` (e.g. `EN-addtest-…`). `lang` for the BCS subset is `BCS`. data.py checks that the uids are unique.
- **Why:** ParlaSent reuses `(document_id, sentence_id)` pairs across train/dev/test for *unrelated* sentences (546 per subset: every dev and test row shares its pair with a train row from a different speaker and date). The pair is unique only within a split, so the split has to be part of the key. The IDs come from the data itself, so the uid stays stable as long as the dataset revision is pinned (it is, in `src/data.py`).
- **Alternatives considered:** row index (stable only while the file order is), hash of the sentence text (stable but unreadable).
- **Report section:** 3.1 Data

### D14: Transcriber notes become metadata, not deleted (resolves O10)
- **Status:** decided · **Owner:** Takudzwa · **Date:** 2026-12-09 · **Classical track: please review** (it changes the table you read)
- **Decision:** data.py takes bracketed text (`[..]`, `[[..]]`, unclosed `[[..`, a stray leading `]`) out of `sentence` and keeps it, verbatim, in a new `notes` column. The original text stays in `sentence_raw`. Rows with nothing left but punctuation are kept and flagged `note_only` (CZ 24, EN 5; all Neutral but one Negative), and are left out of translation, folds and analysis. Applied to every language, so originals, translations and the native EN control are treated alike. Only the spaces at a cut are tidied; every other sentence is byte-for-byte ParlaSent (checked).
- **Why:** the notes are not speech (timestamps, "noise in the hall", "[Interruption.]", Hansard "[Official Report, …]" references), and the paper's own sampling meant to keep only what speakers said (§3.3: "sentences presented by actual speakers"). Left in, they make MT hallucinate: 9 CZ timestamps became an EU-regulation boilerplate sentence. That would count as a label change caused by data noise, not by translation. Keeping them as metadata rather than deleting them loses nothing: some carry cues useful in error analysis (`[[(s úsměvem)]]` "with a smile", `[[(Hovoří důrazně, hlasitě.)]]` "speaks forcefully, loudly"). The rules are structural only, with no language-specific guessing; any bracket pattern they don't cover stops data.py.
- **Caveats:** annotators labelled `sentence_raw`, so in a few sentences the label may partly reflect a note. One note is a clarification the sentence needs (`50,4 [[(procenta)]] nosnic`: "50.4 [percent] of hens"); it is removed like the others. The paper says nothing about notes or cleaning.
- **Alternatives considered:** delete notes and note-only rows outright (loses information); keep everything (MT hallucinations end up in the results); language-specific rules for closing brackets (guesswork in languages we don't speak).
- **Report section:** 3.1 Data, 3.3 Translation, 8 Limitations

### D15: Fold design (resolves O1, O2, O3)
- **Status:** decided · **Owner:** Takudzwa · **Date:** 2026-12-09
- **Decision:** 5 folds, made separately for each evaluated language (CZ, SL, EN; not the additional test sets) with `StratifiedGroupKFold` (stratified by label, seed 0), then combined: fold *k* = CZ fold *k* + SL fold *k* + EN fold *k*. Within each fold's training part, a tenth becomes dev, split the same grouped, stratified way. A group is a document, identified by `(lang, orig_split, document_id)` because of D13, **merged with every near-duplicate sentence** (same text ignoring case and punctuation). SK, BCS and the additional test sets are `train` in every fold and never evaluated. `note_only` rows are left out. data.py runs a leakage check, and never overwrites `assignments.csv`: it regenerates the folds and fails if they differ.
- **Why:** every sentence gets exactly one out-of-fold prediction (D03), so all 181 SL positives are evaluated instead of 25. Folds per language keep each language's label mix in every fold (CZ 67–68, SL 36–37, EN 130–131 positives per fold). Grouping (O1) keeps sentences from one speech on the same side of a split. Near-duplicates had to be grouped too: the MPs' oath appears twice in CZ, from different documents, and would otherwise leak from train to test. English in the same scheme (O2) gives native EN out-of-fold predictions under identical conditions, and XLM-R needs one run per fold, not per language. A dev split inside each fold (O3) keeps model selection off the test fold.
- **How the models use it:** sparse models train one model per language on that language's `train` rows of fold *k*. Fold *k*'s EN model scores both the EN test rows and the translations of CZ/SL test rows. XLM-R trains one model per fold on all `train` rows, every language mixed.
- **Checked:** the leakage check catches a document or near-duplicate split across roles, a sentence never tested or tested twice, and note-only rows. Each was planted on purpose and caught. Rerunning reproduces the file byte for byte.
- **Alternatives considered:** holding out CZ and SL entirely (zero-shot): no CV needed and no leakage, but the model would know English and not Czech, so a better score on translations could mean "the model knows English better", not "MT keeps sentiment". The sparse baseline couldn't run at all. Could be an optional extra. Also considered: folds on all languages pooled (the label mix per language would drift between folds), and dev as the next fold round-robin (leaves only 60% for training).
- **Caveat:** an EN near-duplicate pair carries different labels (Negative vs Neutral; `EN-train-453033-1584`, `EN-train-452719-1045`), a small sign of annotation noise.
- **Report section:** 5.1 Evaluation protocol, 5.2 Leakage prevention

### D16: Translation checks flag failures, never filter them
- **Status:** decided · **Owner:** Takudzwa · **Date:** 2026-12-09
- **Decision:** `src/check_translations.py` scores every translation and flags likely MT *failures*: LaBSE similarity between source and translation below 0.75 (meaning lost), a length ratio outside 0.6–1.8 (something dropped or added), a 3-word sequence repeated 3+ times and more often than in the source (a loop), and two different sources collapsing into one translation. Flags go in `qa.csv`; **no row is dropped**. The analysis reports results on all translations and, as a sensitivity check, without flagged ones. A sample (`spotcheck.csv`: 100 random translations per language for an unbiased error rate, plus every flagged one) is checked for fidelity by an LLM (D18), and never overwritten.
- **Why:** a translation that is faithful but shifts sentiment is exactly what we measure (H1), so filtering on anything sentiment-related would erase the result. Flags only catch technical failures. Even those aren't dropped: they are more common among Negative sentences (2.0–2.2% vs 0.6–1.2% for Positive), so removing them would shift the label mix of what remains. Result on the NLLB translations: 91 of 5,176 flagged (1.8%): CZ 48, SL 43. Typical failures: invented idioms, names translated as words (Babiš → "Grandma"), loops. Same flags on CPU and GPU (similarities differ by ≤ 0.001).
- **Alternatives considered:** dropping flagged rows (biases the label mix); a reference-free MT quality model such as COMET-QE (heavier, and LaBSE is already a project dependency); checking that numbers survive (tested: mostly false alarms, since NLLB rewrites dates and numbers correctly); detecting leftover source-language letters (tested: almost all are names, correctly kept).
- **Report section:** 3.3 Translation, 8 Limitations. Figures: `results/figures/audit_mt_*.png`.

### D17: Models learn the 3-class label; the 6-level annotation is kept for analysis
- **Status:** decided · **Owner:** Takudzwa · **Date:** 2026-12-09
- **Decision:** every classifier is trained and evaluated on `label` (Negative / Neutral / Positive). The 6-level annotation is kept in `label6` (with `annotator1`, `annotator2`) and used only in the analysis, above all the H1 error analysis: do `M_Negative` / `M_Positive` (mixed, leaning) and `N_Neutral` / `P_Neutral` (no sentiment, leaning) sentences change label after translation more often than clear-cut ones?
- **How the six collapse** (ParlaSent's rule, §3.4: keep the part after the underscore): `Negative` + `M_Negative` → Negative; `N_Neutral` + `P_Neutral` → Neutral; `M_Positive` + `Positive` → Positive. Mixed sentences go to a pole; only sentences with no sentiment become Neutral. data.py checks that the data follows this rule.
- **Why:** the mixed classes are too small to learn or evaluate in our languages: SL has 43 `M_Positive` and 44 `M_Negative` sentences in total (about 9 per test fold), CZ 76 and 74. The six levels are noisier: annotators disagree on 35% of sentences at six levels, about 23% at three. The 3-class label is the one the paper and the published XLM-R-ParlaSent model use (O4), and the research question is about polarity.
- **Caveat:** in CZ/SL only 4–5% of negatives and 23–24% of positives are mixed, so the H1 comparisons by `label6` rest on small groups and need confidence intervals.
- **Alternatives considered:** a 6-class model (too sparse, too noisy); an ordinal or soft-label model using the annotators' disagreement (interesting, but adds a modelling question the project doesn't ask).
- **Report section:** 3.1 Data, 6 Results (error analysis)

### D18: Translation fidelity is checked by an LLM that reads the source; sentiment is checked only after the experiment
- **Status:** decided · **Owner:** Takudzwa · **Date:** 2026-12-09 · **Classical track: FYI** (new committed files, nothing you read changes)
- **Decision:** `src/judge_translations.py` sends each sampled source sentence and its English translation to Claude Opus 5.5 (`claude-opus-5-5`, effort `medium`) and gets back a structured judgment: a literal English gloss of the source, every fidelity error with its type (omission, addition, mistranslation, named entity, number, negation, untranslated, garbled), severity and the words involved, and a verdict (`faithful` / `minor` / `major`). It never asks about sentiment. The sample is `spotcheck.csv`: 100 random translations per language plus the 91 flagged by D16 (288). Calibration first: 60 items, 10 each of four errors planted in the English of unflagged, high-similarity translations (negation flipped, clause dropped, name or number changed, evaluative clause added) and 20 unchanged controls. Results go to `data/translations/<system>/judge/` and are committed. Like D16 it flags and never filters.
- **Why:** neither of us reads Czech or Slovenian, so a manual spot-check could not be done honestly. A model that reads both languages can, provided it sees the source (judging the English alone would only measure fluency). Planted errors measure what it catches and controls bound its false alarms, so the report can say how far it is trusted. Sentiment is left out on purpose: whether sentiment survives translation is H1, measured after classification. Checking it beforehand would prejudge the result, and filtering on it would erase the effect (D16). The random sample gives the report an MT error rate (about ±6 points at a 10% rate); the flagged rows show whether the cheap automatic flags find real errors. Later, the same script can judge the sentences whose predicted label changed (`scope:` a list of uids), which separates "translation error" from "faithful translation, sentiment shifted" in the error analysis.
- **How it runs:** not a `run_pipeline` stage, because it needs API credentials and costs money: about $10 for the 348 requests, re-estimated after a 10-request pilot. `python -m src.judge_translations --config configs/judge_translations.yaml` only plans (counts and cost, no requests); `--run` sends them. Every answer is appended to `judgments.jsonl`, keyed on prompt version, model, effort and the two texts: a rerun pays only for what is new, and the file, not a rerun, is the record (the model is not deterministic). Server-side fallback is on: if Opus declines a request, the API reruns it on another model, and `served_by` records which one answered.
- **Caveats:** the judge can be wrong. Planted errors are easier to spot than real ones, so calibration recall is an upper bound; the controls are only probably good, so a "false alarm" on one may be a real NLLB error. The ParlaSent sentences sent to the API are public (CC BY-SA 4.0).
- **Alternatives considered:** a manual spot-check (we can't read the languages); reference-free quality estimation such as COMET-QE (a score with no error types or explanation); back-translation (adds a second system's errors); also asking the judge whether sentiment is kept (moved to the post-experiment error analysis).
- **Report section:** 3.3 Translation, 8 Limitations

### D19: The fidelity judge is a local model, Qwen3.8 27B, chosen by calibration (amends D18)
- **Status:** decided · **Owner:** Takudzwa · **Date:** 2026-12-10
- **Decision:** the D18 check runs on a model served locally by LM Studio, not on the Claude API. Three local models that fit the 16 GB GPU were calibrated on the same 60 items (40 planted errors, 20 controls): Gemma 4 12B (QAT), Ministral 3 14B (reasoning) and Qwen3.8 27B. **Qwen3.8 27B** is the judge. Its **major** verdicts are the error signal; its **minor** verdicts are reported, but are often pedantic. Claude stays available as a backend in the same script and config (`--judge claude-opus`), but is not used.
- **Why:** local inference costs nothing and needs no credentials, and the project already has the GPU. On calibration (`judge/calibration_summary.csv`), every model that answered caught all 40 planted errors, so they differ only in reliability and in what they call the controls:

  | Judge | Answered (of 60) | Planted caught | Controls with no major error | Seconds per item |
  |---|---:|---:|---:|---:|
  | Gemma 4 12B | 50 | 100% | 86% | 48 |
  | Ministral 3 14B | 22 | 100% | 80% | 186 |
  | Qwen3.8 27B | 60 | 100% | 85% | 42 |

  Gemma and Ministral often reason until they run out of tokens and give no answer. A judge that skips items can't be used, because it would skip exactly the hard ones. Qwen answered everything and was the fastest.
- **Control review:** "controls" are unflagged translations, not guaranteed to be correct. All 20 were read in the source language during the Claude Code session (Claude Opus 5.5) and given a reference verdict (`judge/control_review.csv`): 12 faithful, 5 minor, **3 major**. The 3 majors are genuine NLLB errors: *řepka* (rapeseed) translated as "rye", *plapola* (the debate drifts) as "goes a little further than", and *Neboli* ("in other words") read as a negation, turning "it was irony" into "It wasn't irony". Qwen called exactly those 3 major and no others. Gemma agreed on every control it answered, but failed to answer the *Neboli* one. Qwen's minor calls agree with the review less well: some are real, others are pedantic or wrong (it wants the Czech reflexive *se* translated).
- **Result on the sample (288 sentences, all answered):**
  - In the random sample, 30% of Czech (95% CI 22–40) and 35% of Slovenian (26–45) translations have a major error.
  - Among D16-flagged translations the rate is 67%.
  - We read 20 of the random-sample majors: 15 are real (e.g. *konjunktura* became "conjunctivitis", Škocjan Caves became "Scottish Caves"), 5 are over-calls (`judge/major_review.csv`). That puts the true rate near a quarter of sentences.
  - **Consequence:** the D16 flags catch only a small share of real errors. H1's label changes will mix faithful sentiment shifts with meaning errors, so the error analysis judges every sentence whose label changes (`scope:` a uid list) and reports the two separately.
- **Caveats:** the reference verdicts come from another LLM, not from speakers of the languages. Twenty controls are a small check. Planted errors turned out to be too easy to separate the models, so the choice rests on the response rate and the controls. Local output at temperature 0 is close to repeatable, but not guaranteed, so the stored answers remain the record (D18). The model is identified by its LM Studio name (`qwen3.8-27b-gsq-rco`).
- **Alternatives considered:** the Claude API (works, about $10 for the sample, but unnecessary spend); a judge running through Claude Code itself (scripted calls go through the API anyway, and are billed separately from the Claude Code plan); Gemma 4 12B (as accurate on the items it answered, but 17% unanswered).
- **Report section:** 3.3 Translation, 8 Limitations, Appendix B

### D20: The main MT system is MADLAD-400 3B, chosen by measured fidelity; NLLB-600M is kept as a weaker second system (amends D02)
- **Status:** decided · **Owner:** Takudzwa · **Date:** 2026-12-11 (comparison run 2026-12-10)
- **Decision:** before XLM-R, compare candidate MT systems on the same 200 sentences: the random half of `spotcheck.csv`, 100 per language (`data/translations/mt_comparison/comparison_sample.csv`). Each system's translations are judged by the D19 judge, Qwen3.8 27B, with the same prompt. The system with the fewest major errors becomes the main system and translates every sentence. NLLB-600M stays as a second, weaker system, since its translations and checks already exist. Candidates:

  | System | Family | Settings |
  |---|---|---|
  | `nllb600m`, NLLB-200 distilled 600M | dedicated MT | D12 (already judged, D19) |
  | `nllb3.3b`, NLLB-200 3.3B @ `1a07f7d` | dedicated MT | as D12, float32, batch 8 |
  | `madlad3b`, MADLAD-400 3B @ `fa184c6` | dedicated MT (T5) | as D12, float32, batch 4, `<2en>` prefix |
  | `gemma4-12b`, Gemma 4 12B QAT in LM Studio | general LLM | one sentence per request, temperature 0, reasoning off, a fixed instruction (`LLM_PROMPT` in `translate.py`) |

- **Result** (`mt_comparison/comparison_qwen3.8-27b.csv`, every sentence judged; 95% Wilson intervals):

  | System | Major errors, all | CZ | SL | Any error | Major only in this system / only in NLLB-600M (paired) |
  |---|---:|---:|---:|---:|---:|
  | NLLB-600M | 32.5% (26–39) | 30% | 35% | 57% | – |
  | NLLB-3.3B | 21.5% (16–28) | 19% | 24% | 48% | 15 / 37 |
  | **MADLAD-400 3B** | **10.5% (7–16)** | 10% | 11% | 30% | 5 / 49 |
  | Gemma 4 12B | 13.0% (9–18) | 6% | 20% | 31% | 9 / 48 |

  MADLAD has the fewest major errors, and the same rate in both languages. Gemma is as good overall (the intervals overlap) and best on Czech, but weaker on Slovenian, a prompt-dependent LLM, and not exactly repeatable. MADLAD is a dedicated MT model with deterministic beam search and an Apache licence, so it is the main system. Of NLLB-600M's 65 major errors, MADLAD avoids 49 and adds 5 of its own.
- **Judge check:** we read 8 of Qwen's major and 8 of its faithful verdicts on MADLAD. 5 of 8 majors are real (*zamijavka*, "the cat meows", became "a nod"; *slana*, "frost", became "salt"), 3 are over-calls; 7 of 8 faithful verdicts are right (the miss: *tunelů*, Czech slang for asset-stripping schemes, became "tunnels"). That matches the precision measured on NLLB-600M (D19), so nothing suggests the judge favours MADLAD's style. Two Gemma judgments ran out of tokens at 20,000 and were rerun with 36,000.
- **Full run:** MADLAD's 5,176 translations have 52 D16 flags (1.0%), mostly false alarms (greetings that translate alike, repetitions the speaker made). On its flagged translations outside the random sample, the judge finds 12 of 51 major (24%), against 67% for NLLB-600M's, so for MADLAD the flags barely separate good from bad translations.
- **Consequences:** MADLAD translates every sentence (`configs/translate_madlad3b.yaml`, stage `translate`), NLLB-600M keeps its stage (`translate_nllb600m`), and the checks, embeddings and XLM-R run on both. With two systems about 20 points apart in major errors, H1 can also ask whether the better translation keeps sentiment better.
- **Why:** the judge puts NLLB-600M's major-error rate near a quarter of sentences (D19). It is the smallest NLLB model, and the GPU can run larger ones. Two systems of different quality also let H1 ask whether better translation preserves sentiment better. Choosing by measurement on a shared sample, rather than by reputation, gives D02 the reason it is missing.
- **Judge independence:** Qwen is not a candidate, because a model judging its own translations tends to favour them. Gemma is a candidate as a translator only; it is not the judge.
- **Settings found along the way:** with reasoning on, Gemma spent 800–4,000 tokens per sentence (15–80 s) and sometimes ran out before answering. With `reasoning_effort: none` it translates in about 0.5 s, which is how LLMs are normally used for MT. At temperature 0 it is not fully repeatable: a rerun gave the same output for 91 of 100 Czech sentences. The committed file is the record. MADLAD in float32 runs out of memory at batch 16, so it uses batch 4.
- **How it runs:** `python -m src.translate --config configs/translate_<system>.yaml` (each config has `uids:` set to the sample), then `python -m src.judge_translations --config configs/judge_translations.yaml --system <system> --scope data/translations/mt_comparison/comparison_sample.csv --run`, and `--compare-systems nllb600m nllb3.3b madlad3b gemma4-12b` for the table (`mt_comparison/comparison_qwen3.8-27b.csv`, with Wilson intervals and a paired count of major errors per sentence). Judging takes about 45 s per sentence, roughly 8 hours for the three new systems.
- **Caveats:** the same judge and the same caveats as D19. A judge may favour one style of translation, for example the more literal one. 200 sentences separate a 30% rate from about 15%, not 30% from 25%.
- **Report section:** 3.3 Translation, Appendix B

---

### D21: XLM-R fine-tuning settings; published results as context only; OOF embeddings committed (resolves O4, O8)
- **Status:** decided · **Owner:** Takudzwa · **Date:** 2026-12-10
- **Decision:** `src/classify_xlmr.py` fine-tunes `FacebookAI/xlm-roberta-base` (commit `e73636d`) once per fold (D15) with standard settings, not tuned on our data: learning rate 2e-5, batch 32, 4 epochs, linear schedule with 10% warmup, weight decay 0.01, gradient clipping at 1.0, bf16 autocast on the GPU, `max_length` 128 (the longest sentence is 71 tokens, so nothing is truncated). Fold *k* uses seed *k*. Each fold's `dev` rows only pick the epoch (best macro-F1). Fold *k*'s model then labels fold *k*'s test rows: CZ/SL in their own language (`orig`), EN (`native`), and CZ/SL through each MT system (`mt-<system>`). Settings live in `configs/xlmr.yaml`.
- **O4:** the published XLM-R-ParlaSent results are quoted as context only, with the caveat that their split and training data differ from ours. The released model was trained on sentences that are in our folds, so it is never run on them.
- **O8:** the out-of-fold embeddings (the `<s>` vector the classification head reads, from the model of the fold that held the sentence out) are saved as float16 `.npz`, sorted by uid like the LaBSE files, and committed once after the final run.
- **Why:** with no hyperparameter search the dev split can't leak into a tuned setting, and the comparison that matters (orig vs MT, same model, same sentence) doesn't depend on squeezing out the last point of F1. One model per fold, applied to both the original and the translation, means any label change comes from the text alone. Embedding only test rows keeps the clustering free of sentences the model was trained on.
- **Caveats:** GPU training is not bit-for-bit repeatable, so the committed predictions are the record. Four epochs and one seed per fold give no estimate of seed variance; if time allows, a second seed on one fold shows how much F1 moves.
- **Alternatives considered:** the HF `Trainer` (more hidden defaults; a short loop is easier to check); a hyperparameter search on dev (costs runs and blurs what dev is for); training on the official split as well (O4: not needed when the published numbers are context only); mean pooling for the embeddings (the `<s>` vector is what the classifier uses).
- **Report section:** 4.3 XLM-R, Appendix B

### D22: H1 is measured with one XLM-R model per language; the pooled model shows a label-prior shift
- **Status:** decided · **Owner:** Takudzwa · **Date:** 2026-12-11
- **Finding that led here:** the pooled XLM-R of D21 (trained on all five languages) loses 10 points of SL macro-F1 on translations, equally through MADLAD and NLLB-600M, although MADLAD makes a third of NLLB's errors. SL annotators label 54% of sentences Neutral and 7% Positive (EN 34% and 26%). The pooled model ties those habits to Slovenian-looking text, and applies the habits of English text to the translation: it predicts Neutral for 56% of SL originals but 33% of their translations.
- **Decision:** H1 (does MT preserve sentiment?) is measured with **one model per language** (`classify_xlmr.py --lang CZ|SL`): train, pick the epoch and test on that language's rows only, once on the originals and once on MADLAD's English of the same rows (translate-train, `configs/xlmr_tt_madlad3b.yaml`). The label mix is then the same in both, and only the language of the text differs. The headline comparison is *trained and tested on originals* vs *trained and tested on translations*. The pooled runs are reported as a second finding: what happens when a multilingual model meets translated text.
- **Settings:** as D21, except `per_lang_epochs: 20` for the per-language models. One language is about a tenth of the pooled data, and at 4 epochs (about 200 updates) dev macro-F1 stayed at the majority-class level (0.235) after epoch 1 and most folds kept their last epoch. At 20 epochs (about 1,000 updates against the pooled model's 2,000) dev macro-F1 is 0.57–0.79 and 19 of 20 folds keep an earlier epoch. 20 was set before seeing the rerun's test results; the 4-epoch runs are not kept.
- **Results** (out-of-fold macro-F1, 95% paired bootstrap interval on the test sentences in brackets):

  | Model | Test text | CZ | SL |
  |---|---|---:|---:|
  | Pooled, trained on originals (D21) | original | 0.726 | 0.679 |
  | | MADLAD | 0.727 | 0.579 |
  | Pooled, CZ/SL trained as MADLAD English | MADLAD | 0.724 | 0.626 |
  | | original | 0.721 | 0.573 |
  | Pooled, all English (CZ/SL/SK/BCS as MADLAD English) | MADLAD | 0.742 | 0.592 |
  | Per language, trained on originals | original | 0.692 | 0.607 |
  | | MADLAD | 0.703 | 0.606 |
  | **Per language, trained on MADLAD English** | **MADLAD** | **0.722** | **0.654** |
  | | NLLB-600M | 0.710 | 0.674 |

  - Per language, translating costs nothing: training and testing on MADLAD's English beats training and testing on the original by +0.030 [+0.009, +0.052] for CZ and +0.047 [+0.019, +0.074] for SL. Even the model trained on originals loses nothing on the translations (CZ +0.011 [−0.008, +0.029], SL −0.000 [−0.026, +0.026]).
  - Pooled, the same SL translations cost −0.100 [−0.125, −0.076]. The loss comes from pooling languages with different label habits, not from translation.
  - The mirror case confirms it: the pooled model trained on SL's translations scores 0.573 on the SL *originals*. Whichever form of the text the model did not train on, it labels by the other languages' habits.
  - All-English pooling does not help SL (0.592). Its training data is then all English, and SL's labels are a small minority in it (SL translations are predicted Neutral 31% of the time).
- **How to read the per-language gain:** XLM-R saw far more English than Czech or Slovenian in pretraining, so with about 1,900 training sentences it learns better from English. The gain is that advantage minus whatever sentiment translation loses. So the result is "no measurable net loss", not "translation adds sentiment". The error analysis (judge the sentences whose label changes, D19) is where actual losses show up.
- **Translations added:** MADLAD translated SK (2,600) and BCS (5,200) for the all-English model (`configs/translate_madlad3b_sk_bcs.yaml`, 55 min, same model and decoding as D20; config saved as `data/translations/madlad3b/config_sk_bcs.yaml`). They are training-only and not judged. Two outputs loop (SK-train-50967-12 "Disgusting, disgusting, …"; BCS-addtest-112542-2372, a list of year ranges); kept, as D16 flags and never filters.
- **Not translation augmentation (D06):** each sentence appears once in a model, either as its original or as its translation, never both.
- **Caveats:** one seed per fold; dev macro-F1 varies by 0.1 between folds, so differences of 1–2 points between models are within training noise even where the bootstrap (test sentences only) excludes zero. The per-language models are weaker than the pooled one on originals (CZ 0.692 vs 0.726, SL 0.607 vs 0.679): pooling adds data, and that is worth more than the label-habit problem it causes on originals.
- **Outputs:** `results/predictions/xlmr-<cz|sl>.csv`, `xlmr-tt-madlad3b-<cz|sl>.csv` (per language), `xlmr-tt-madlad3b.csv`, `xlmr-tt-madlad3b-all.csv` (pooled), each with `_training.csv` and `_config.yaml`. Only the D21 pooled model's embeddings are committed (O8); the others are not needed for clustering.
- **Relation to O5:** O5 asks the same question for the sparse model (Giorgio). The XLM-R result suggests the answer matters there too: a per-language TF-IDF model on translations would be the matching design.
- **Report section:** 4.3 XLM-R, 6 Results (H1), 7 Discussion

### D23: Error analysis of label changes: judged, and mostly not translation errors
- **Status:** decided · **Owner:** Takudzwa · **Date:** 2026-12-12
- **Decision:** a label change is the same model, the same sentence, a different text: the per-language XLM-R trained on originals (D22) labels the original and MADLAD's translation, and the two labels differ. `src/label_changes.py` (`configs/label_changes.yaml`) writes every CZ/SL test sentence with both models' labels and confidences to `results/error_analysis/label_changes.csv`, and the per-language model's 922 changes to `judge_scope.csv`. The D19 judge (Qwen3.8 27B, prompt fidelity-v1) judged them (`judge/qwen3.8-27b/fidelity_judge_scope.csv`, 921 of 922: SL-train-126431-1858 timed out twice). The baseline is the judged random sample (D18, D20) restricted to sentences whose label did not change (167). The analysis is `notebooks/error_analysis.ipynb`, figures `results/figures/ea_*.png`.
- **Why the per-language model:** its changes come from the text alone. The pooled model's SL changes (818) are mostly the label-prior shift of D22, and the two models change largely different sentences (about 175 in common per language), so judging both would mostly measure classifier noise twice. The pooled changes stay in the table; they can be judged later from the same cache.
- **Findings:**
  - 17% (CZ) and 18% (SL) of sentences change label. Major translation errors are no more common among them than among unchanged sentences: CZ 10.0% [7.6, 13.1] vs 11.0% [5.9, 19.6]; SL 11.2% [8.7, 14.4] vs 10.6% [5.7, 18.9]. About 63% of changed sentences are judged faithful, 26% minor, 11% major.
  - Changes sit where the model was unsure of the original: 39% (CZ) and 63% (SL) of sentences below 60% confidence change, 13% and 12% above 95%. On faithful translations neither label is reliably the right one (CZ: original right 40%, translation 46%; SL 49% and 44%).
  - Major errors do cost accuracy when they change the label, on SL: the original's label is right 60%, the translation's 34% (53 sentences). The major error is a mistranslation in 79 of the 98 major-error changes (CZ+SL) and a name in 16; major omissions are rare (3). (The notebook's error-type count includes minor errors in the same sentences.)
  - CZ changes drift towards Neutral, also on faithful translations (Negative→Neutral 121, Neutral→Negative 42). This is the classifier, not MADLAD: the model trained on MADLAD's English labels the CZ translations 54/32/15% Negative/Neutral/Positive, against gold 54/33/13%. A Czech-trained model reading English falls back to Neutral when it hesitates.
  - Mixed and leaning labels (D14) don't change more often consistently; annotator disagreement does on CZ (25% vs 14%).
- **Caveats:** one judge, which misses some errors (one sentence judged faithful turned "nesvéprávných", "legally incapacitated", into "not arbitrary", and the gloss repeats it); the unchanged baseline is small (±7 points); one MT system; one seed per fold.
- **Report section:** 6 Results (H1 error analysis), 7 Discussion

### D24: Sparse preprocessing: Stanza once, variants chosen on dev, negations never removed
- **Status:** decided · **Owner:** Giorgio · **Date:** 2026-12-14
- **Decision:** `src/preprocess.py` runs Stanza (tokenize, pos, lemma) once on every text the sparse models read (CZ/SL/EN originals and both systems' English translations of every CZ/SL sentence) and caches tokens and lemmas in `data/processed/preprocessed.parquet`. Lowercasing, stop-word removal and lemma-vs-form are applied when the text is built (`make_text`), so variants cost no extra Stanza run. Four variants (`forms`, `lemmas`, `forms_stop`, `lemmas_stop`, `configs/sparse.yaml`) are tried in every fold, with C and class weight, and the best dev macro-F1 labels that fold's test rows. Stop-word lists are spaCy's; **negation words are removed from them** (`NEGATIONS` in preprocess.py, config `keep_negations`).
- **Why:** the brief asks which preprocessing steps help or hurt; choosing the variant on dev keeps that choice off the test folds, and every variant's own test predictions (`sparse_lr_ablation.csv`) give the ablation table for report 4.1. spaCy's lists contain "ne", "ni", "not", "never", "without", …: removing them would turn "not good" into "good", the kind of change H1 is about.
- **Report section:** 4.1 Preprocessing, 4.3 Classification models

### D25: Sparse classifier setups (resolves O5)
- **Status:** decided · **Owner:** Giorgio · **Date:** 2026-12-14
- **Decision:** TF-IDF word 1–2-grams + char_wb 2–5-grams (min_df 2, sublinear tf), concatenated, fitted on each fold's training rows only; logistic regression with C ∈ {0.1, 0.3, 1, 3, 10} × class_weight ∈ {none, balanced}, chosen on dev macro-F1. One model per language and fold (D05, D15). The EN model trains on the EN subset only, **without** ParlaSent's additional EN test set, so it has the same amount of data as the CZ and SL models (Table 5.1); it scores native EN and the translations of the fold's CZ/SL test rows (`sparse_lr.csv`). **Translate-train (O5) is included:** per language, a model trained on the MADLAD English of the same training rows scores the translations (`sparse_lr-tt-madlad3b.csv`), the sparse counterpart of `xlmr-tt-madlad3b-{cz,sl}`.
- **Why:** translate-train compares the same sentences and labels in two languages, without the UK-parliament domain shift of the EN model. A sparse model cannot read originals and translations with one vocabulary, so unlike XLM-R it has no "same model, both texts" comparison: κ and McNemar for the sparse side compare the CZ (SL) model on originals with the EN or translate-train model on translations.
- **Report section:** 4.3 Classification models, 6.1 Results

### D26: Clustering setup (RQ2, H3)
- **Status:** decided · **Owner:** Giorgio · **Date:** 2026-12-16
- **Decision:**
  - **Spaces.** Baseline `tfidf_svd`: TF-IDF on lemmas without stop-words (negations kept), 100-dimensional truncated SVD, L2-normalised, one space per language and variant (`configs/embed_sparse.yaml`). Alternative A `labse` (`embed.py`), Alternative B `xlmr_oof` (pooled model, D21). Only evaluated sentences (test folds), as `embed.py`.
  - **Two kinds of fit** (`cluster.py`, column `fit`). *Separate*: originals, each translation and native EN clustered alone, in every space. *Joint* (LaBSE, XLM-R only): a language's originals and one system's translations clustered together.
  - **Algorithms.** k-means with k ∈ {3, 5, 10, 20} (k = 3 main, D07), seeds 0–4, n_init 10. HDBSCAN (D09) on LaBSE, separate fits, min_cluster_size 25, min_samples 5, **after UMAP to 10 dimensions** (cosine, 15 neighbours, min_dist 0, seed 0); noise counts as one extra cluster in NMI and ARI. On the raw 768-dimensional vectors HDBSCAN put every LaBSE sentence in a single group (first run, 2026-12-16); UMAP before HDBSCAN is the usual set-up for sentence embeddings.
  - **Metrics** (`metrics_clustering.py`): ARI between the originals' and the translations' clustering (separate fits, every space; and the two halves of a joint fit), pair co-assignment with its chance level Σ p_orig(c)·p_mt(c) and the chance-corrected `coassign_kappa` = (observed − chance) / (1 − chance) (joint fits), NMI against gold, cosine silhouette, seed stability (mean ARI between seeds). A clustering with fewer than two real clusters is flagged as degenerate and gets no NMI, ARI or silhouette. HDBSCAN silhouette is computed on clustered points only (noise left out). A k-free check of H3 with no clustering: `pair_top1`, the share of originals whose nearest translation (cosine) is their own, and `pair_median_rank` (LaBSE and XLM-R).
  - **Figures** (`src/plot_clustering.py`, stage `plot_clustering`): `cl_coassign_by_k.png`, `cl_structure_by_k.png` (silhouette and NMI by k), `cl_dendrograms.png` (Ward, Czech originals, top 30 merges). Summaries report the mean over seeds with the lowest and highest seed in `ci_low` / `ci_high`.
  - **Cluster assignments are not committed** (`results/clusters/*.csv` in `.gitignore`): about 100 MB, and they regenerate on CPU in a few minutes with fixed seeds. Their metrics are committed.
- **Why:** TF-IDF spaces are per language, so the only comparison open to the baseline is between clusterings (ARI), not points. Joint fits put an original and its translation under the same clustering, which is what H3 asks. Co-assignment rises with fewer, larger clusters, and the chance level differs between spaces (LaBSE 0.23–0.28, XLM-R 0.36 at k = 3), so spaces are compared on `coassign_kappa`. k is not chosen per space from the data (elbow, dendrogram): co-assignment depends on k, so a different k per space would confound the comparison. The silhouette-by-k curves and dendrograms are reported to show that no space has a clearly preferred k except XLM-R's sentiment split, and HDBSCAN is the data-driven check. Preprocessing for clustering is fixed in advance because there are no labels to choose it on.
- **Amended 2026-12-16 (Takudzwa, for Giorgio to confirm):** HDBSCAN runs once per UMAP seed, seeds 0–4 (`umap.seeds` in `configs/cluster.yaml`), and is reported as the mean with the range over seeds, plus the agreement between seeds (`seed_stability`). Result: 13–21 clusters with 37–63% noise for most sets, but some Slovenian sets collapse to 2–3 clusters, and which ones depends on the seed and on small differences in the input; ARI between seeds 0.32–0.63; NMI with gold ≤ 0.04 throughout. This confirms that HDBSCAN is a qualitative check only (6.2.5).
- **Report section:** 4.4 Clustering, 6.2 Results

### D27: Cluster within each fold (amends D26)
- **Status:** decided · **Owner:** Giorgio · **Date:** 2026-12-16
- **Finding:** the out-of-fold XLM-R vectors (D21) come from five fold models, and their spaces don't line up: a UMAP of all Czech originals and translations shows five separate islands, one per fold model; the silhouette of the fold assignment is 0.16 in the XLM-R space and about 0 in TF-IDF. Clustering all sentences at once therefore partly recovers the folds: for Czech originals at k = 10, NMI with the fold is 0.52, with gold sentiment 0.19. An original and its translation are always embedded by the same fold model, so they share an island, which inflated XLM-R's co-assignment and made it look flat in k (0.69–0.72 for Czech).
- **Decision:** k-means runs within each fold (about 515 originals and 515 translations per language), in every space so that spaces stay comparable (`per_fold: true` in `configs/cluster.yaml`; column `fold` in the cluster files). Metrics are computed per fold and averaged over 5 folds × 5 seeds; ranges are over those 25 runs. Pair retrieval compares an original only with the translations of its own fold (`retrieval_within_fold`). HDBSCAN on LaBSE (one model, no fold structure) still runs on all sentences. The UMAP figure shows one fold.
- **Effect:** XLM-R's chance-corrected co-assignment now falls with k (Czech 0.70 → 0.61 → 0.46 → 0.37, Slovenian 0.44 → 0.32 → 0.22 → 0.14 at k = 3, 5, 10, 20) instead of staying flat; its NMI with gold rises (Czech originals at k = 3: 0.29, was 0.12). LaBSE's rises with k (0.72 → 0.92 Czech, 0.72 → 0.93 Slovenian); at k = 3 it varies widely between runs (0.31–0.95) and was 0.39 with all folds together, so its k = 3 value is not well determined. Pair retrieval is unchanged (LaBSE 99.9–100%, XLM-R 30% Czech, 8% Slovenian), because translations in other folds were never close anyway. H3 is now supported at every k from 5 on (6.2).
- **Alternatives considered:** aligning the five fold spaces (e.g. Procrustes on shared anchor sentences): there are no sentences embedded by more than one fold model, so there is nothing to align on. Re-embedding every sentence with one model would use a model trained on it (leakage, 5.2 point 4).
- **Report section:** 4.4 Clustering, 6.2 Results, 8 Limitations

### D28: A published-baseline comparison: XLM-R-base set up as in the ParlaSent paper (amends D21/O4)
- **Status:** decided · **Owner:** Takudzwa · **Date:** 2026-12-16 · **Classical track: FYI** (new stage and files; nothing you read changes)
- **Finding:** the ParlaSent paper (Mochtak, Rupnik & Ljubešić, 2023, §4) reports no macro-F1. Every model is a regressor on the six-level label (0–5), scored by R² and MAE, mean of five runs. Its Table 3 includes XLM-R-base: trained on all 2,600 sentences of each of the five subsets (13,000; lr 8e-6, batch 32, 4 epochs), tested on the two additional test sets: BCS R² 0.500, MAE 0.868; EN R² 0.561, MAE 0.808. Table 5 reports ParlaSent's own split (train on the train splits, test on the 366-sentence test splits) only for the larger XLM-R-parla.
- **Decision:** `src/xlmr_published.py` (`configs/xlmr_published.yaml`) runs XLM-R-base in that setup, five seeds: `replication` (Table 3, like for like) and `official_split` (train splits → each subset's test split). Text is `sentence_raw`, as published. Settings the paper doesn't state (warmup, weight decay, clipping, max length) are ours (D21); no dev selection, the model after epoch 4 is scored. The score is also mapped to three classes as on the released model's card (round, clip, 0–1 Negative, 2–3 Neutral, 4–5 Positive) for a macro-F1. Outputs: `results/metrics/xlmr_published.csv`, `results/predictions/xlmr_published.csv`.
- **Why:** the brief credits comparing "against published baselines/systems evaluated on the same benchmark". Our cross-validated numbers can't be compared with the paper's; the same model, data, task and metric can. If our pipeline reproduces the published XLM-R-base numbers, our fine-tuning is sound.
- **Result (2026-12-16):** replicated. BCS-addtest R² 0.489 ± 0.017 (published 0.500), MAE 0.875 (0.868); EN-addtest R² 0.553 ± 0.008 (0.561), MAE 0.815 (0.808). Official split R² CZ 0.493, SL 0.300, EN 0.689, SK 0.600, BCS 0.619: 0.05–0.12 below the paper's XLM-R-parla, SL 0.22. 25 min on the RTX 5060 Ti. Report: Table 4.3c, 6.1.1.
- **Caveats:** these models train on sentences that are in our test folds, so they never enter H1. Regression with mapped classes is not our classifier; the 3-class macro-F1 is only a bridge.
- **Report section:** 4.3 Classification models, 6.1 Results

### D29: Representation comparisons: binary BoW and term frequency next to TF-IDF; averaged static word vectors
- **Status:** decided · **Owner:** Takudzwa (for both tracks; Giorgio to confirm or adjust) · **Date:** 2026-12-16 · **Classical track: please review** (it reruns your sparse setups)
- **Why:** the brief lists binary BoW, term frequency and TF-IDF as sparse representations, and static embeddings (word2vec, GloVe, …) as a separate family, and grades "use of several techniques". We had TF-IDF and contextual models only.
- **Decision, sparse:** `src/sparse_weighting.py` reruns the D25 setups, folds, preprocessing variants and C/class_weight grid (`run_setup` from classify_sparse) three times, changing only the vectorizer's weighting: binary (presence), tf (raw counts), tfidf (D25: (1 + log tf) × idf). All three stay L2-normalised. The TF-IDF run reproduces `sparse_lr.csv` and `sparse_lr-tt-madlad3b.csv` on 100% of rows (checked by the script). 4 min on 15 CPU threads.
- **Decision, static:** aligned fastText Wikipedia vectors (Joulin et al., 2018; CC BY-SA 3.0), Czech, Slovenian and English in one space, filtered to our vocabulary (`src/static_vectors.py`; 7.7 GB streamed, nothing else kept). A sentence is the mean of its token vectors (lowercased forms, punctuation dropped). 95–99% of tokens have a vector. Logistic regression on standardised features, C and class_weight chosen on dev. Setups mirror the per-language XLM-R models (D22): a CZ/SL model on originals reads originals and both translations; a translate-train model on MADLAD English; EN native as the control (`src/classify_static.py`).
- **Centring (added after seeing results):** with plain averaged vectors, a model trained on Czech labels 90% of the English translations Neutral (macro-F1 0.24). The mean Czech and mean English sentence vectors are nearly unrelated (cosine 0.11). Subtracting each text form's mean over the fold's training rows (no labels, no test rows; Libovický et al., 2020) raises the paired cosine of a sentence and its translation from 0.17 to 0.42 (random pairs 0.01). Both versions are reported. Centring cannot change within-language results, and doesn't.
- **Result:** weighting barely matters: 19 of 22 differences from TF-IDF have intervals spanning zero. The translate-train gain holds for Czech under all three (+0.038 to +0.052) but not for Slovenian (+0.040, −0.018, +0.008). Static vectors: CZ 0.554, SL 0.504, EN 0.636. Same model, centred: CZ −0.074 [−0.098, −0.048] on MADLAD translations, SL −0.021 [−0.046, +0.004]. 34–41% of labels change, with no shift towards Neutral.
- **Caveats:** centring was chosen after seeing the plain result. These are robustness checks on representation, not new tests of H1: XLM-R per-language (D22) remains the H1 measurement.
- **Report section:** 4.2 Representations, 6.3 Representations compared

### D30: A second training run of the per-language XLM-R models, to measure training noise
- **Status:** decided · **Owner:** Takudzwa · **Date:** 2026-12-16 · **Classical track: FYI** (new stages, nothing of yours changes)
- **Why:** every fold was trained once, so the bootstrap intervals cover the test sentences, not the training run. Without a second run we could not say how many of the 17–18% label changes after translation would also happen between two runs on the same text (8 Limitations, 6.1.3).
- **Decision:** retrain the per-language models (D22) with seed 100 + fold instead of 0 + fold, everything else unchanged (`configs/xlmr_seed100.yaml`, stages `classify_xlmr_seed100_cz/_sl`, 10 min per language). `src/seed_noise.py` (`configs/seed_noise.yaml`, stage `seed_noise`) compares the runs: change rate and κ between runs on the same text, macro-F1 per run, the H1 comparisons repeated on the second run, the overlap between translation changes and run-to-run changes, and the two-run average.
- **Result:** the two runs give different labels to 14.3% (Czech) and 16.9% (Slovenian) of sentences on the same original text; translation changes 17.4% and 18.2%. H1 holds on the second run (MADLAD − original: −0.007 for both languages, intervals span zero), and so does the Czech drift into Neutral (257 in, 125 out). Slovenian originals score 0.607 and 0.637 in the two runs (+0.030 [+0.005, +0.056]), so differences of 2–3 points between setups are within training noise; the Slovenian translate-train gain does not survive the second run (+0.017 [−0.012, +0.043]), the Czech one does (+0.022 [+0.001, +0.043]).
- **Caveats:** two runs show that the noise is large, not its full distribution. Only the per-language models were retrained.
- **Report section:** 6.1.2 (end), 6.1.3 caveats, 6.1.4, 7, 8 Limitations

---

## Open: decide before or during M0

### O1: Group folds by `document_id`? (resolved by D15)
- **Recommendation:** yes. Use `StratifiedGroupKFold` with `document_id` as the group.
- **Why it matters:** Sentences from the same speech share speaker, topic and phrasing. If they fall on both sides of a split, test scores come out too high. This is a subtle form of train/test leakage, and the brief asks us to prevent leakage.
- **Check first:** how many sentences each document has. If most documents have one sentence, grouping changes little.
- **Checked (2026-12-09):** most documents have one sentence. Documents with more than one sentence: CZ 114 (243 sentences), SL 30 (60), EN 27 (55); at most 5 sentences in a document. `document_id` is only meaningful **within a split** (see D13), so group by `(orig_split, document_id)`, never by `document_id` alone, which would merge unrelated speeches. A few "documents" even have more than one speaker. Grouping is cheap and still worth doing for CZ.

### O2: Put the EN subset in the same 5-fold scheme (resolved by D15)
- **Recommendation:** yes. XLM-R trains on EN, so scoring native EN fairly needs EN out-of-fold predictions too. Each XLM-R run *k* holds out fold *k* of CZ, SL and EN at once: 5 fine-tuning runs in total, not 15.

### O3: How each fold's dev split is drawn (resolved by D15)
- **Options:** (a) a stratified (grouped) 10% of the training folds; (b) the next fold round-robin, which leaves only 60% for training.
- **Recommendation:** (a). Decide whether dev comes only from CZ/SL/EN or also from the other ParlaSent subsets.

### O4: Comparing with published XLM-R-ParlaSent results (resolved by D21: context only)
- Published numbers are on the official test split, and the released model was **trained on sentences that are in our CV folds**. **Never run that model on our folds**: that would be leakage. Options: quote published numbers only as context, or also report our XLM-R on the official split for a like-for-like comparison.

### O5: Add a "translate-train" sparse condition? (resolved by D25: yes)
- Train TF-IDF + LR on the *translated* training folds of CZ/SL and test on the translated test fold. This removes the UK-domain confound in D05, because the same sentences and labels are used and only the language changes. It is not augmentation (D06), because translated and original data are never mixed in one model. Cost: little, since the translations already exist.

### O6: MT decoding parameters (resolved by D12)
- Beam size, `max_new_tokens`, and how to handle sentences longer than the model limit. Fix these before translating anything, and record them in every translation row.

### O8: How to ship the XLM-R out-of-fold embeddings (resolved by D21: float16 .npz, committed once)
- The reproduce profile needs them for clustering Alternative B, and they come from GPU training. For now `.gitignore` allows `results/embeddings/xlmr_oof/`.
- **Recommendation:** save them as float16 `.npz` (about 20 MB in total) and commit them once, when the final XLM-R run is done. Each recommit adds another 20 MB to git history. The alternative is attaching them to a GitHub Release and having the runner download them.

### O9: Cloud storage or compute (Azure)?
- **Recommendation:** no, for now. Keep git as the data store (and a GitHub Release if a file gets too large), and run GPU work on the RTX 5060 Ti.
- **Why:** all our artefacts together are tens of MB. A private cloud store would stop the lecturer from reproducing without our credentials. Azure free-trial subscriptions normally have no GPU quota, and their credits expire after 30 days.
- **When to revisit:** if the GPU machine becomes unavailable, or the optional ParlaMint extension grows past what git handles. For occasional GPU time without the main machine, Kaggle or Colab are simpler.

### O7: Licence of committed translations
- ParlaSent is CC BY-SA 4.0. Our translations are derivative work, so if we commit them to this public repo they must carry the same licence and attribution. Add a `data/translations/LICENSE` note.
- **Done (2026-12-09):** `data/translations/LICENSE` added with the translations.

### O10: Transcriber notes in the sentences (`[[...]]`) (resolved by D14: notes kept as metadata instead of option (a))
- Some ParlaSent sentences contain transcriber notes: timestamps (`[[(12.20 hodin)]]`), stage directions (`[[(V sále je hlučno.)]]`), interjections. CZ: 33 sentences, 21 of them *only* a note (all labelled Neutral). The closing brackets are not always balanced (`[[(Velmi důrazně.)]`), so match `]]?`. SL: 17 sentences, none only a note.
- **Why it matters:** NLLB hallucinates on note-only input: 9 CZ timestamps became "This Regulation shall enter into force on the twentieth day following that of its publication in the Official Journal of the European Union." Notes inside a sentence are sometimes dropped and sometimes kept. These are artefacts of the data, not the MT effect we are measuring, but they would still count as label changes.
- **Options:** (a) strip `[[...]]` from every sentence in data.py, and drop the sentences that become empty (CZ loses 21 of 2,600, all Neutral); (b) keep the text as it is, and exclude note-only sentences from the analysis; (c) keep everything and discuss it as an MT failure mode.
- **Recommendation:** (a), applied to all languages, so originals, translations and the native EN control are treated the same way. Translation then has to be rerun (3 minutes). Affects the classical track too (preprocessing input), so decide together.
