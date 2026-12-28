# Does Machine Translation Preserve Sentiment?

Classification and clustering of original vs. machine-translated parliamentary speech (Czech and Slovenian → English).
Text Mining and Search, Università Milano-Bicocca, 2026–27.

- Project proposal: [PROJECT.md](PROJECT.md)
- Work plan, module ownership and data contracts: [docs/WORKPLAN.md](docs/WORKPLAN.md)
- Design decisions and their rationale: [docs/DECISIONS.md](docs/DECISIONS.md)
- What we found in the data, and what to do about it: [docs/DATA_NOTES.md](docs/DATA_NOTES.md)
- Who did what, day by day (read it after pulling): [docs/PROJECT_LOG.md](docs/PROJECT_LOG.md)
- **The report: [report/report.pdf](report/report.pdf)** (also `report/report.docx`), built from the section files in [report/sections/](report/sections/) by `python report/tools/build_final.py`. Outline: [report/OUTLINE.md](report/OUTLINE.md); review copy with open items: `report/draft.docx`
- Slides plan: [report/SLIDES_PLAN.md](report/SLIDES_PLAN.md); the deck: `Does_Machine_Translation_Preserve_Sentiment.pptx`

## Installation

Requires Python 3.12+ and about 6 GB of disk space (about 2 GB with CPU-only PyTorch). Works on Linux, macOS and Windows.

```bash
git clone https://github.com/RiogaTakudzwa/text_mining_project.git
cd text_mining_project
python3 setup_env.py              # detects an NVIDIA GPU automatically
source .venv/bin/activate         # Windows: .venv\Scripts\activate
```

`setup_env.py` creates `.venv`, installs PyTorch 2.11.0 (a CUDA 12.8 build if it finds an NVIDIA GPU, the CPU build otherwise, the default build on macOS), installs `requirements.txt`, downloads the Stanza models for Czech, Slovenian and English, and downloads the ParlaSent files into `data/raw/` (about 8 MB, pinned to a fixed dataset revision). It is safe to rerun: it reuses `.venv` and downloads only the files that are missing or incomplete.

| Option | Use it when |
|---|---|
| `--device cpu` | You have a GPU but want the smaller CPU-only install |
| `--torch-index https://download.pytorch.org/whl/cu126` | Your NVIDIA GPU or driver is too old for CUDA 12.8 |
| `--dry-run` | You want to see the commands before running them |
| `--skip-data` | You don't want it to check for or download ParlaSent |

Pretrained models download from Hugging Face the first time a stage uses them, each pinned to a fixed revision:
MADLAD-400 3B (`google/madlad400-3b-mt`, the main MT system) and NLLB-200 600M (the weaker one) for translation,
XLM-R base for classification, and LaBSE for clustering and translation checks. The `static_vectors` stage streams the
aligned fastText vectors for Czech, Slovenian and English (about 7.7 GB) and keeps only the words in our data, in
`data/raw/fasttext_aligned/`.

Two steps run outside the pipeline, on local models served by [LM Studio](https://lmstudio.ai) (its OpenAI-compatible
server at `http://localhost:1234/v1`): the translation-fidelity judge, `src/judge_translations.py` with Qwen3.8 27B
(`configs/judge_translations.yaml`), and the Gemma 4 12B translations of the MT comparison
(`configs/translate_gemma4-12b.yaml`). Their outputs are committed, so no other step needs LM Studio.

## Running the pipeline

```bash
python run_pipeline.py --list                 # show the stages
python run_pipeline.py                        # reproduce: recompute results on any machine (CPU is fine)
python run_pipeline.py --profile full         # everything from scratch (needs a GPU)
python run_pipeline.py --profile smoke        # tiny subset: checks the code runs end to end in minutes
python run_pipeline.py --only translate       # one stage
python run_pipeline.py --from embed           # resume from a stage
```

| Profile | What it does | Hardware | Runtime |
|---|---|---|---|
| `reproduce` (default) | Reuses the committed outputs of the heavy stages (machine translations, XLM-R predictions and embeddings, static-vector results); recomputes everything else, including all reported metrics | CPU is enough | about 70 min on an 8-core CPU |
| `full` | Reruns every stage: MADLAD and NLLB translation, every XLM-R setup (pooled, per language, translate-train, the published-baseline replication), LaBSE, the fastText download | NVIDIA GPU (developed on an RTX 5060 Ti, 16 GB) | about 5 h |
| `smoke` | Every stage on a tiny subset, written to `data/smoke/` and `results/smoke/` | CPU is enough | minutes |

Runtimes, the hardware each model ran on, and the seeds are in report Section 5.4 and Appendix B.

## Where things are

| Path | Contents |
|---|---|
| `src/`, `configs/` | one script per stage, one YAML config per run |
| `data/translations/` | the machine translations and their quality checks (committed) |
| `results/predictions/` | out-of-fold predictions of every classifier (committed) |
| `results/metrics/` | every reported number, as tidy CSV files |
| `results/figures/` | the report and slide figures |
| `report/` | outline, section drafts, the combined draft, slides plan |

## Data, models and licences

- ParlaSent (`classla/ParlaSent`), CC BY-SA 4.0. Our translations in `data/translations/` are derivative work under the same licence.
- Pretrained models and their licences are listed in report Appendix A.
