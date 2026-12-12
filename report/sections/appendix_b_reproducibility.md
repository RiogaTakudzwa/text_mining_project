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
Development used Python 3.12, PyTorch 2.11 (CUDA 12.8), Transformers 5.27, sentence-transformers 6.3, scikit-learn 1.9 and
pandas 3.1 on an RTX 5060 Ti (16 GB). **[TO FILL: exact versions pinned in `requirements.txt`.]**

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
| XLM-R predictions, training logs and configurations (seven runs, Section 4.3) | `results/predictions/xlmr*.{csv,yaml}` | GPU fine-tuning (10–17 min per run); not bit-for-bit repeatable |
| XLM-R out-of-fold embeddings (pooled model on originals) | `results/embeddings/xlmr_oof/` | input to clustering Alternative B |
| Label changes and their judgments (D23) | `results/error_analysis/`, `data/translations/madlad3b/judge/qwen3.8-27b/fidelity_judge_scope.csv` | about 12 hours of judging |
| MADLAD translations of SK and BCS (training only) | `data/translations/madlad3b/{SK,BCS}.jsonl` | 55 min on the GPU |
| Metrics | `results/metrics/` **[TO FILL]** | the reported numbers |

The translations are derivative work of ParlaSent and are released under the same licence (CC BY-SA 4.0).

**Run profiles.** `run_pipeline.py` runs the stages in a fixed order, in one of three profiles (D10):

| Profile | What it runs | Hardware | Runtime |
|---|---|---|---|
| `reproduce` (default) | Every stage except translation and XLM-R fine-tuning, which are read from the committed files. Recomputes the flags, LaBSE embeddings, sparse models, clustering and every reported metric. | CPU | **[TO FILL]** |
| `full` | Every stage from scratch. | NVIDIA GPU | **[TO FILL]** (translation: about 33 min for MADLAD, 3 min for NLLB-600M) |
| `smoke` | Every stage on a small sample (50 sentences per subset and original split), written to separate folders. It only checks that the code runs end to end. | CPU | minutes |

A reader with a CPU-only laptop can therefore recompute every number in the report from the committed GPU outputs, and a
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
- **[TO FILL: XLM-R run-to-run variation across seeds, if measured.]**
