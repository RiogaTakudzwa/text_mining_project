# Work plan: code components and how we split them

This plan breaks [PROJECT.md](../PROJECT.md) into code components that two people can build in parallel.
It covers what each module does, which files pass between modules, who owns what, and the order of work.
Record any decision you make along the way in [DECISIONS.md](DECISIONS.md).

---

## 1. Pipeline at a glance

```
                       ┌──────────────┐
                       │   data.py    │  ParlaSent → canonical table + fixed folds
                       └──────┬───────┘
        ┌─────────────────────┼──────────────────────────┐
        ▼                     ▼                          ▼
  translate.py ──────► preprocess.py                 embed.py (LaBSE)
  (CZ/SL → EN)              │    └──► embed_sparse.py (TF-IDF+SVD)
        │                   ▼                 │          │
        ├──────────► classify_sparse.py       └────┬─────┘
        └──────────► classify_xlmr.py ── OOF embeddings ──► cluster.py
                            │                              │
                            ▼                              ▼
              metrics_classification.py      metrics_clustering.py
                            └─────────────┬────────────────┘
                                          ▼
                     notebooks/ (figures, error analysis) → report/

  Neural track (GPU): data, translate, classify_xlmr, embed
  Classical track (CPU): preprocess, classify_sparse, embed_sparse, cluster, stats, metrics_*
```

Every stage reads and writes **files** (§3). Nobody imports anybody else's half-finished code,
so the two of us can work at the same time as long as we agree on the file formats.

---

## 2. Components

| # | Module | What it does | Track | Depends on |
|---|---|---|---|---|
| 0 | `src/data.py` | Download every ParlaSent subset, build one canonical table, assign stable `uid`s, create and save the fixed 5-fold assignments with a leakage check | Neural (reviewed by Classical) | — |
| 1 | `src/translate.py` | NLLB-600M (and optional M2M/OPUS) inference for CZ/SL → EN, batched on GPU, writes translations and metadata | Neural | 0 |
| 1b | `src/check_translations.py` | Flags likely MT failures (LaBSE similarity, length, loops, collapsed duplicates) and draws the spot-check sample | Neural | 1 |
| 1c | `src/judge_translations.py` | LLM fidelity check of the spot-check sample: a model reads source and translation and lists errors; calibrated with planted errors (D18). Judges: local models via LM Studio (default, free) or Claude via the API (D19). Not a pipeline stage; outputs committed | Neural | 1b |
| 2 | `src/classify_xlmr.py` | XLM-R-base fine-tuning, 5 runs (one per fold); writes predictions **and out-of-fold embeddings** of each test fold | Neural | 0, 1 |
| 3 | `src/embed.py` | LaBSE sentence embeddings for originals and translations | Neural | 0, 1 |
| 4 | `src/preprocess.py` | Sparse-only pipelines: tokenise, lowercase, stop-words, lemmatise (Stanza), cached to disk | Classical | 0 (1 for translations) |
| 5 | `src/classify_sparse.py` | TF-IDF (word + char) + LR, one model per language, tuned on each fold's dev split; scores originals, translations (with the EN model) and native EN | Classical | 0, 4 |
| 6 | `src/embed_sparse.py` | TF-IDF + truncated SVD vectors, per language, for the clustering baseline | Classical | 4 |
| 7 | `src/cluster.py` | k-means / HDBSCAN over each space, k ∈ {3, 5, 10, 20}, several seeds | Classical | 3, 6 (2 for Alternative B) |
| 8 | `src/stats.py` | Shared statistics helpers: bootstrap CIs, McNemar, seeding | Classical (used by both) | — |
| 9 | `src/metrics_classification.py` | Macro-F1, Cohen's κ (orig vs MT predictions), label-change matrix, McNemar, bootstrap CIs | Classical | 2, 5, 8 |
| 10 | `src/metrics_clustering.py` | Pair co-assignment, ARI (orig vs MT clusterings), NMI vs gold, silhouette, seed stability | Classical | 7, 8 |
| 11 | `notebooks/` | EDA and UMAP plots (Classical); translation spot-check and error analysis of label changes (Neural) | both | results |

Evaluation is split into two files on purpose, so we don't get merge conflicts on a shared `evaluate.py`.

---

## 3. Data contracts (files passed between modules)

These formats let us work independently. **Change one only after agreeing with each other, and record the change in DECISIONS.md.**

**Paths:** never hard-code a path. Get it from `src.common.Paths(smoke=...)`, which encodes this table, so smoke runs write to `data/smoke/` and `results/smoke/` instead of overwriting real results.
**Labels:** use one encoding everywhere, defined once in `src/common.py`: `Negative=0, Neutral=1, Positive=2`.
**Folds:** `data.py` must **not** overwrite an existing `assignments.csv`. If one exists, it regenerates the folds and checks they match, or else it fails loudly.
**Variants:** `orig` (source-language sentence), `mt-<system>` (e.g. `mt-nllb600m`), `native` (ParlaSent EN).

| File | Written by | Columns / contents |
|---|---|---|
| `data/processed/parlasent.parquet` | data.py | `uid, lang, sentence, label, orig_split, document_id, sentence_id, sentence_raw, notes, note_only`. One row per sentence, all subsets. `uid` must be unique and stable across runs, and data.py checks this. `sentence` has transcriber notes taken out (D14); `sentence_raw` is ParlaSent's text; `notes` lists what was removed; **drop `note_only` rows before modelling** (29 rows, `sentence` is empty). Also `label6, annotator1, annotator2`: the 6-level annotations behind `label` (annotator2 is empty for the additional test sets). See [DATA_NOTES.md](DATA_NOTES.md). |
| `data/folds/assignments.csv` | data.py | `fold, uid, role` where fold ∈ 0–4 and role ∈ {train, dev, test}. Long format, one row per (fold, sentence), so leakage can be checked with a single join. Only CZ, SL and EN have dev/test rows; SK, BCS and the additional test sets are `train` in every fold (D15). **Committed to git.** |
| `data/translations/<system>/<lang>.jsonl` | translate.py | `uid, src_text, mt_text, system, model_id, src_code, tgt_code, num_beams, max_new_tokens, lib_versions, created_at`. **Committed** (small, and slow to regenerate exactly). `src_text` is the cleaned `sentence`; `note_only` rows have no translation. |
| `data/translations/<system>/qa.csv` | check_translations.py | `uid, lang, label, labse_sim, len_ratio, rep_src, rep_out, low_sim, odd_length, loop, dup_output, flagged`. Flags likely MT failures; flagged rows are kept, not dropped (D16). **Committed.** |
| `data/translations/<system>/spotcheck.csv` | check_translations.py | The sample the LLM judge checks: 100 random per language + every flagged row; `uid, lang, label, why, src_text, mt_text`. Never overwritten. **Committed.** |
| `data/translations/<system>/judge/<judge>/fidelity.csv` | judge_translations.py | One row per judged translation: `uid, lang, label, why, src_text, mt_text, verdict, error_types, n_errors, notes, gloss, problem, served_by`. `calibration.csv` holds the planted errors and controls; `judgments.jsonl` every raw answer (the cache). One folder per judge model; `judge/calibration_summary.csv` compares them. **Committed.** |
| `results/predictions/<model>.csv` | classify_*.py | `uid, lang, variant, fold, pred, p_neg, p_neu, p_pos`. Out-of-fold only: each row comes from the run where that `uid` was in the test fold. |
| `results/embeddings/<space>/<lang>_<variant>.npz` | embed.py, embed_sparse.py, classify_xlmr.py | arrays `uids` (N,) and `X` (N, d). Spaces: `labse`, `tfidf_svd`, `xlmr_oof`. Only `xlmr_oof` is committed (GPU-only); the others regenerate on CPU. |
| `results/clusters/<space>_<algo>.csv` | cluster.py | `uid, lang, variant, fit, fold, k, seed, cluster`. `fit` is `separate` or `joint:<mt variant>` (D26); `fold` is the fold clustered (D27), -1 for all sentences together. Not committed: regenerates on CPU in minutes. |
| `results/metrics/<name>.csv` | metrics_*.py | Tidy rows: `experiment, lang, variant, metric, value, ci_low, ci_high`. Notebooks and the report read only these. |

**Stage interface:** every module runs as `python -m src.<module> --config configs/<name>.yaml [--smoke]`, and it writes a copy of its config next to its outputs.
- `--smoke` means a tiny subset (e.g. 50 sentences per language), the smallest training run that exercises the code (1 epoch, a few steps), and the same output formats.
- Get the device from `src.common.get_device()` (cuda, then mps, then cpu); never assume CUDA.

**Running it:** `run_pipeline.py` runs the stages in order (see the README for the profiles). When you add a stage, register it in `STAGES` in that file.

---

## 4. Who does what

We split the work **by hardware**: whoever has the GPU owns every GPU-bound module, so nobody writes code they can't run.
Each of us still owns one side of every baseline-vs-alternative comparison, and the classical track evaluates the neural track's models.

### Neural track: Takudzwa (RTX 5060 Ti)
- `data.py`: canonical table, folds, leakage check. Blocks everyone, so it comes first.
- `translate.py`: NLLB runs, committed translations; `check_translations.py` flags; `judge_translations.py` LLM fidelity check (D18).
- `classify_xlmr.py`: 5-fold fine-tuning, out-of-fold predictions and embeddings (committed).
- `embed.py`: LaBSE.
- Error-analysis notebook: qualitative label changes for H1/H2.
- Optional extras (all GPU): M2M-100 / OPUS-MT translations, ParlaMint unlabelled data.

### Classical track: Giorgio (CPU)
- EDA notebook (can start on day one: it loads ParlaSent straight from Hugging Face).
- `preprocess.py`, including the "which steps help or hurt" ablation.
- `classify_sparse.py`: the classification baseline.
- `embed_sparse.py` and `cluster.py`: the clustering baseline, and clustering for every space.
- `stats.py`, `metrics_classification.py`, `metrics_clustering.py`.
- UMAP / t-SNE visualisation notebook.

### Shared
- Testing H1–H3, the discussion section, slides. Each of us writes the report sections for what we built (see the table below).
- **Reviewing every PR from the other person.** The oral exam can ask either of us about any part, so reviews are how we both learn the whole codebase.

| Report section | Writer |
|---|---|
| 1 Introduction, 7 Discussion, 8 Limitations, 9 Conclusion | both |
| 3.1–3.2 Data and subset selection, 3.4 EDA | Classical |
| 3.3 Machine translation | Neural |
| 4.1 Preprocessing, 4.3 sparse baseline, 4.4 Clustering | Classical |
| 4.2 Representations (dense), 4.3 XLM-R | Neural |
| 5.1–5.2 Protocol and leakage | Neural (owns the folds) |
| 5.3 Metrics, 6 Results tables and figures | Classical |
| 5.4 Implementation details, Appendices A–B | Neural |

**Hand-offs.** All of them go from Neural to Classical:
1. **Folds** (M0) → everything.
2. **Translations** (M1) → sparse classification on MT, all clustering. Translation takes minutes on the GPU, so it runs right after the folds.
3. **XLM-R predictions and OOF embeddings** (M2–M3) → metrics and clustering Alternative B.

The classical track is never blocked. Until the real files land, it builds and tests against the sparse baseline's own predictions and smoke-run outputs, which use the same formats (§3).
LaBSE embeddings aren't committed. The classical track regenerates them on CPU with `python run_pipeline.py --only embed`, which takes about 3 minutes (7 files: CZ and SL originals, their MADLAD and NLLB-600M translations, and native EN).

**If one track falls behind,** `metrics_clustering.py` and the UMAP notebook are the easiest pieces to move across.

---

## 5. Order of work

| Milestone | Neural (Takudzwa) | Classical (Giorgio) | Done when |
|---|---|---|---|
| **M0: Foundation** | settle O1/O2, write `data.py` + folds | setup on a CPU machine (tests that path), EDA notebook, review `data.py` | `assignments.csv` committed, leakage check passes, both environments work |
| **M1** | `translate.py`, translations committed, flags + LLM fidelity check | `preprocess.py`, `stats.py`, sparse baseline on originals | translations committed; baseline macro-F1 on originals |
| **M2** | `classify_xlmr.py` 5-fold CV, `embed.py` (LaBSE) | `embed_sparse.py`, `cluster.py` on TF-IDF/SVD and LaBSE, `metrics_classification.py` on sparse predictions | XLM-R predictions + OOF embeddings committed; first clustering results |
| **M3** | optional extras (other MT systems, ParlaMint) | `metrics_clustering.py`, Alternative B clustering, robustness over k and seeds, UMAP | all metric CSVs in `results/metrics/` |
| **M4** (together) | error analysis of label changes | results tables and figures | H1–H3 tested, report + slides drafted |

---

## 6. Working conventions

- **Branches:** one per component (`feat/translate`, `feat/xlmr`, …). Open a PR into `main`, and the other person reviews it before merging.
- **Logic stays in `src/`.** Notebooks only load files from `results/` and make figures or tables, so the pipeline stays reproducible from the command line.
- **Never commit** raw data, model checkpoints or embeddings (see `.gitignore`). **Do commit** folds, translations, predictions and metrics.
- **Seeds:** set them through `stats.set_seed()` and record them in the config.
- **Environment:** set up with `python3 setup_env.py`. It detects the GPU and installs the matching PyTorch: CUDA 12.8 for the RTX 5060 Ti, CPU-only otherwise.
- **Before opening a PR,** run `python run_pipeline.py --profile smoke --only <your stage>`. It should finish in minutes on CPU.
- **After rerunning a GPU-heavy stage** (`translate`, `classify_xlmr`), commit its outputs. The reproduce profile, which the lecturer will use, depends on them.
- **Decisions:** when you choose between alternatives, add an entry to DECISIONS.md in the same PR. Those entries become the "why" in the report.
- **Project log:** at the end of each working day, add a dated entry at the top of [PROJECT_LOG.md](PROJECT_LOG.md): what you did, what you decided, what the other person needs to know, what's next. After pulling, read the entries since your last one.
