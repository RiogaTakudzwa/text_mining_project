# Work plan: code components and how we split them

This plan breaks [PROJECT.md](../PROJECT.md) into code components that two people can build in parallel.
It covers what each module does, which files pass between modules, who owns what, and the order of work.
Record any decision you make along the way in [DECISIONS.md](DECISIONS.md).

---

## 1. Pipeline at a glance

```
                ┌──────────────┐
                │  data.py     │  download ParlaSent → canonical table + fixed folds
                └──────┬───────┘
          ┌────────────┼─────────────────────────────┐
          ▼            ▼                             ▼
   translate.py   preprocess.py                  embed.py ◄──── translations
   (CZ/SL → EN)        │                     (LaBSE, TF-IDF+SVD)
          │            ▼                             │
          │     classify_sparse.py                   ▼
          ├───► classify_xlmr.py ──── OOF embeddings ──► cluster.py
          │            │                             │
          ▼            ▼                             ▼
            metrics_classification.py     metrics_clustering.py
                       └──────────┬──────────────────┘
                                  ▼
                     notebooks/ (figures, error analysis) → report/
```

Every stage reads and writes **files** (§3). Nobody imports anybody else's half-finished code,
so the two of us can work at the same time as long as we agree on the file formats.

---

## 2. Components

| # | Module | What it does | Stream | Depends on |
|---|---|---|---|---|
| 0 | `src/data.py` | Download every ParlaSent subset, build one canonical table, assign stable `uid`s, create and save the fixed 5-fold assignments | **Shared** (one writes, one reviews) | — |
| 1 | `src/translate.py` | NLLB-600M (and optional M2M/OPUS) inference for CZ/SL → EN, batched on GPU, writes translations and metadata | B | 0 |
| 2 | `src/preprocess.py` | Sparse-only pipelines: tokenise, lowercase, stop-words, lemmatise (Stanza CZ/SL, spaCy/Stanza EN), cached to disk | A | 0 |
| 3 | `src/classify_sparse.py` | TF-IDF (word + char) + LR, one model per language, tuned on each fold's dev split; scores originals, translations (with the EN model) and native EN | A | 0, 2 (1 for MT predictions) |
| 4 | `src/classify_xlmr.py` | XLM-R-base fine-tuning, 5 runs (one per fold); writes predictions **and out-of-fold embeddings** of each test fold | A | 0 (1 for MT predictions) |
| 5 | `src/embed.py` | LaBSE sentence embeddings and TF-IDF + truncated SVD vectors for originals and translations | B | 0, 1, 2 |
| 6 | `src/cluster.py` | k-means / HDBSCAN over each space, k ∈ {3, 5, 10, 20}, several seeds | B | 5 (and 4 for Alternative B) |
| 7 | `src/stats.py` | Shared statistics helpers: bootstrap CIs, McNemar, seeding | A (used by both) | — |
| 8 | `src/metrics_classification.py` | Macro-F1, Cohen's κ (orig vs MT predictions), label-change matrix, McNemar, bootstrap CIs | A | 3, 4, 7 |
| 9 | `src/metrics_clustering.py` | Pair co-assignment, ARI (orig vs MT clusterings), NMI vs gold, silhouette, seed stability | B | 6, 7 |
| 10 | `notebooks/` | EDA (B), translation spot-check (B), error analysis of label changes (A), UMAP/t-SNE plots (B) | both | results |

Evaluation is split into two files on purpose: each stream owns one, so we don't get merge conflicts on a shared `evaluate.py`.

---

## 3. Data contracts (files passed between modules)

These formats let us work independently. **Change one only after agreeing with each other, and record the change in DECISIONS.md.**

**Paths:** never hard-code a path. Get it from `src.common.Paths(smoke=...)`, which encodes this table, so smoke runs write to `data/smoke/` and `results/smoke/` instead of overwriting real results.
**Labels:** use one encoding everywhere, defined once in `src/common.py`: `Negative=0, Neutral=1, Positive=2`.
**Folds:** `data.py` must **not** overwrite an existing `assignments.csv`. If one exists, it regenerates the folds and checks they match, or else it fails loudly.
**Variants:** `orig` (source-language sentence), `mt-<system>` (e.g. `mt-nllb600m`), `native` (ParlaSent EN).

| File | Written by | Columns / contents |
|---|---|---|
| `data/processed/parlasent.parquet` | data.py | `uid, lang, sentence, label, orig_split, document_id, sentence_id`. One row per sentence, all subsets. `uid` must be unique and stable across runs, and data.py checks this. |
| `data/folds/assignments.csv` | data.py | `fold, uid, role` where role ∈ {train, dev, test}. Long format, one row per (fold, sentence), so leakage can be checked with a single join. **Committed to git.** |
| `data/translations/<system>/<lang>.jsonl` | translate.py | `uid, src_text, mt_text, system, model_id, src_code, tgt_code, num_beams, max_new_tokens, lib_versions, created_at`. **Committed** (small, and slow to regenerate exactly). |
| `results/predictions/<model>.csv` | classify_*.py | `uid, lang, variant, fold, pred, p_neg, p_neu, p_pos`. Out-of-fold only: each row comes from the run where that `uid` was in the test fold. |
| `results/embeddings/<space>/<lang>_<variant>.npz` | embed.py, classify_xlmr.py | arrays `uids` (N,) and `X` (N, d). Spaces: `labse`, `tfidf_svd`, `xlmr_oof`. Not committed (large). |
| `results/clusters/<space>_<algo>.csv` | cluster.py | `uid, lang, variant, k, seed, cluster` |
| `results/metrics/<name>.csv` | metrics_*.py | Tidy rows: `experiment, lang, variant, metric, value, ci_low, ci_high`. Notebooks and the report read only these. |

**Stage interface:** every module runs as `python -m src.<module> --config configs/<name>.yaml [--smoke]`, and it writes a copy of its config next to its outputs.
- `--smoke` means a tiny subset (e.g. 50 sentences per language), the smallest training run that exercises the code (1 epoch, a few steps), and the same output formats.
- Get the device from `src.common.get_device()` (cuda, then mps, then cpu); never assume CUDA.

**Running it:** `run_pipeline.py` runs the stages in order (see the README for the profiles). When you add a stage, register it in `STAGES` in that file.

---

## 4. Who does what

We suggest two streams that each cover one core task. Put your names in once you've agreed.

**Stream A: Classification (RQ1)** · owner: _______
`preprocess.py`, `classify_sparse.py`, `classify_xlmr.py` (including the OOF embedding dump), `stats.py`, `metrics_classification.py`, error-analysis notebook.

**Stream B: Translation and clustering (RQ2)** · owner: _______
`translate.py` and the spot-check, EDA notebook, `embed.py`, `cluster.py`, `metrics_clustering.py`, visualisation notebook.

**Hand-offs between streams.** These are the only points where one person waits on the other:
1. **B → A: translations.** A can build and tune both classifiers on originals first. B should do translation early, since it only takes minutes on the GPU.
2. **A → B: XLM-R out-of-fold embeddings** for clustering Alternative B. B does the TF-IDF and LaBSE clustering first, so B is never blocked.
3. **Shared GPU** (if we use one machine): translation and XLM-R fine-tuning both need it. Translation runs first; then XLM-R.

---

## 5. Order of work

| Milestone | Stream A | Stream B | Done when |
|---|---|---|---|
| **M0: Foundation** (together) | env, `requirements.txt`, review data.py | write `data.py` + folds | `assignments.csv` committed, leakage check passes |
| **M1** | `preprocess.py`, sparse baseline on originals | `translate.py`, translations committed, spot-check ~30 pairs/lang, EDA | translations in `data/translations/`, baseline macro-F1 on originals |
| **M2** | XLM-R 5-fold CV, predictions + OOF embeddings | LaBSE + TF-IDF/SVD embeddings, k-means/HDBSCAN | predictions for orig / MT / native, clusters for two spaces |
| **M3** | `metrics_classification.py`, all RQ1 numbers with CIs | Alternative B clustering, robustness over k and seeds, UMAP plots, `metrics_clustering.py` | all metric CSVs in `results/metrics/` |
| **M4** (together) | error analysis of label changes | figures | H1–H3 tested, report + slides drafted |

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
