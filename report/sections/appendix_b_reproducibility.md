# Appendix B: Reproducibility

> Draft, 2026-12-09 (Takudzwa). Sources: README, DECISIONS D10, D12, D15, D16, D18. Items marked **[TO FILL]** wait on
> later components.

All code, configuration and intermediate results are in the project repository
(`github.com/RiogaTakudzwa/text_mining_project`). The README gives the commands; this appendix lists what is fixed, what
is committed, and which numbers a reader can recompute on which hardware.

**Pinned inputs.** Every external resource is pinned to an exact version, so a rerun reads the same bytes:

| Resource | Version |
|---|---|
| ParlaSent (`classla/ParlaSent`, Hugging Face) | commit `0587c2b` |
| MADLAD-400 3B (`google/madlad400-3b-mt`), main MT system | commit `fa184c6` |
| NLLB-200 distilled 600M (`facebook/nllb-200-distilled-600M`), second MT system | commit `f8d333a` |
| LaBSE (`sentence-transformers/LaBSE`) | commit `836121a` |
| XLM-R base (`FacebookAI/xlm-roberta-base`) | commit `e73636d` |
| LLM fidelity judge | Qwen3.8 27B via LM Studio (`qwen3.8-27b-gsq-rco`), temperature 0, prompt version `fidelity-v1` |

**Setup.** `python3 setup_env.py` creates a virtual environment and installs the PyTorch build that matches the machine:
CUDA 12.8 when an NVIDIA GPU is found, CPU-only otherwise. It then installs the remaining requirements and downloads the
Stanza models and the ParlaSent files. The same code runs on every machine; only the PyTorch build differs (D10).
Development used Python 3.12.3 and PyTorch 2.11.0 (CUDA 12.8 build) on an RTX 5060 Ti (16 GB). `requirements.txt`
pins every direct dependency to the version the committed outputs were produced with, among them Transformers 5.27.0,
sentence-transformers 6.3.0, tokenizers 0.23.3, scikit-learn 1.9.1 (which includes HDBSCAN), umap-learn 0.6.0,
Stanza 1.15.1, spaCy 3.8.18, SciPy 1.18.1, NumPy 2.5.5, pandas 3.1.2 and Matplotlib 3.11.2.

**Configuration.** Every pipeline stage reads one YAML file in `configs/` and writes a copy of it next to its outputs, so
each result file sits beside the settings that produced it. All random choices use seed 0 unless a configuration says
otherwise.

**Committed artefacts.** Outputs that need a GPU, cost money, or must stay fixed are committed. Everything else is
recomputed.

| Artefact | Path | Why committed |
|---|---|---|
| Fold assignments | `data/folds/assignments.csv` | fixed evaluation protocol; regenerated and compared byte for byte on every run |
| Translations | `data/translations/{madlad3b,nllb600m}/{CZ,SL}.jsonl` | GPU stages |
| MT system comparison (D20) | `data/translations/mt_comparison/`, plus the 200-sentence translations in `data/translations/{nllb3.3b,gemma4-12b}/` | about 8 hours of judging |
| Translation flags, judged sample | `data/translations/<system>/{qa,spotcheck}.csv` | fixed sample for the judge |
| LLM fidelity judgments | `data/translations/<system>/judge/` | hours of GPU time; not exactly reproducible |
| XLM-R predictions, training logs and configurations (nine runs: Section 4.3 and the second training run, 6.1.2) | `results/predictions/xlmr*.{csv,yaml}` | GPU fine-tuning (10–17 min per run); not bit-for-bit repeatable |
| XLM-R out-of-fold embeddings (pooled model on originals) | `results/embeddings/xlmr_oof/` | input to clustering Alternative B |
| Label changes and their judgments (D23) | `results/error_analysis/`, `data/translations/madlad3b/judge/qwen3.8-27b/fidelity_judge_scope.csv` | about 12 hours of judging |
| MADLAD translations of SK and BCS (training only) | `data/translations/madlad3b/{SK,BCS}.jsonl` | 55 min on the GPU |
| Metrics (classification, clustering, training noise, data statistics, the published-baseline check), with the configuration that produced them | `results/metrics/` | the reported numbers; a `reproduce` run rewrites them, and `git diff` shows any change |

The translations are derivative work of ParlaSent and are released under the same licence (CC BY-SA 4.0).

**Run profiles.** `run_pipeline.py` runs the stages in a fixed order, in one of three profiles (D10):

| Profile | What it runs | Hardware | Runtime |
|---|---|---|---|
| `reproduce` (default) | Every stage except translation and XLM-R fine-tuning, which are read from the committed files. Recomputes the flags, LaBSE embeddings, sparse models, clustering and every reported metric. | CPU | 71 min |
| `full` | Every stage from scratch. | NVIDIA GPU | about 5 h |
| `smoke` | Every stage on a small sample (50 sentences per subset and original split), written to separate folders. It only checks that the code runs end to end. | CPU | minutes |

The `reproduce` time was measured on the neural-track machine with the GPU hidden (AMD Ryzen 7 9700X, 8 cores): 48 min
for the sparse models, 13 min for clustering, 4 min for the binary and TF weightings, 3 min for the translation flags,
2.4 min for the LaBSE embeddings, and under a minute for everything else. The `full` time is summed from the logged
stage times on the RTX 5060 Ti: 1.5 h of translation (MADLAD 33 min, NLLB-600M 3 min, MADLAD for Slovak and BCS
55 min), 2.3 h of XLM-R fine-tuning (nine runs and the published-baseline check), a 4 min download of static vectors,
and the `reproduce` stages.

A reader with a CPU-only laptop can therefore recompute every number in the report from the committed GPU outputs (the
HDBSCAN results only roughly; see the determinism checks below), and a
reader with a GPU can also regenerate those outputs. The LLM fidelity check is not part of any profile, because it needs a
local model server (LM Studio) and about 3.5 hours of GPU time for the sample. Its answers are read from the committed
files; `python -m src.judge_translations --config configs/judge_translations.yaml` shows what it would run without
running it.

**Determinism checks.**

- Rerunning translation on the same machine reproduced every translation exactly (NLLB-600M: a full rerun; MADLAD: the full run matched the 200-sentence comparison run, with different batches).
- The fold builder reproduces the committed assignments byte for byte.
- The failure flags are identical on CPU and GPU (LaBSE similarities differ by at most 0.001).
- The LLM judge is not deterministic, so its stored answers are the record. Each answer is keyed on the prompt version,
  model and texts, so a rerun only adds missing ones.
- XLM-R fine-tuning is seeded but not bit-for-bit repeatable on the GPU (5.4). A second training run of the
  per-language models, with seed 100 + fold instead of seed 0 + fold, measures how much the seed matters: on the same
  text, 14% (Czech) and 17% (Slovenian) of labels differ between the two runs (6.1.2, D30,
  `results/metrics/seed_noise.csv`).
- A `reproduce` run on the CPU alone (the timing above) recomputed every classification metric exactly; the sparse
  models differ in one sentence's probabilities, with the same label. Clustering depends on the LaBSE embeddings, which
  on the CPU differ from the GPU ones by about 0.001 in cosine similarity. k-means and retrieval results move by at most
  0.005, but HDBSCAN results do not hold: the Slovenian MADLAD set, which collapses to 2–3 clusters on the committed
  GPU embeddings (6.2.5), gives about 10 clusters with 39% noise on the CPU ones. The committed clustering results come
  from the GPU embeddings.
