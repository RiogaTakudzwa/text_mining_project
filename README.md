# Does Machine Translation Preserve Sentiment?

Classification and clustering of original vs. machine-translated parliamentary speech (Czech and Slovenian → English).
Text Mining and Search, Università Milano-Bicocca, 2026–27.

- Project proposal: [PROJECT.md](PROJECT.md)
- Work plan, module ownership and data contracts: [docs/WORKPLAN.md](docs/WORKPLAN.md)
- Design decisions and their rationale: [docs/DECISIONS.md](docs/DECISIONS.md)
- What we found in the data, and what to do about it: [docs/DATA_NOTES.md](docs/DATA_NOTES.md)
- Who did what, day by day (read it after pulling): [docs/PROJECT_LOG.md](docs/PROJECT_LOG.md)
- Report outline: [report/OUTLINE.md](report/OUTLINE.md)

## Installation

Requires Python 3.10+ and about 6 GB of disk space (about 2 GB with CPU-only PyTorch). Works on Linux, macOS and Windows.

```bash
git clone https://github.com/RiogaTakudzwa/text_mining_project.git
cd text_mining_project
python3 setup_env.py              # detects an NVIDIA GPU automatically
source .venv/bin/activate         # Windows: .venv\Scripts\activate
```

`setup_env.py` creates `.venv`, installs PyTorch (a CUDA 12.8 build if it finds an NVIDIA GPU, the CPU build otherwise, the default build on macOS), installs `requirements.txt`, downloads the Stanza models for Czech, Slovenian and English, and downloads the ParlaSent files into `data/raw/` (about 8 MB, pinned to a fixed dataset revision). It is safe to rerun: it reuses `.venv` and downloads only the files that are missing or incomplete.

| Option | Use it when |
|---|---|
| `--device cpu` | You have a GPU but want the smaller CPU-only install |
| `--torch-index https://download.pytorch.org/whl/cu126` | Your NVIDIA GPU or driver is too old for CUDA 12.8 |
| `--dry-run` | You want to see the commands before running them |
| `--skip-data` | You don't want it to check for or download ParlaSent |

Pretrained models (XLM-R, NLLB-200, LaBSE) download from Hugging Face the first time they are used.

## Running the pipeline

```bash
python run_pipeline.py --list                 # show the stages
python run_pipeline.py                        # reproduce: recompute results on any machine (CPU is fine)
python run_pipeline.py --profile full         # everything from scratch (needs a GPU)
python run_pipeline.py --profile smoke        # tiny subset: checks the code runs end to end in minutes
python run_pipeline.py --only translate       # one stage
python run_pipeline.py --from embed           # resume from a stage
```

| Profile | What it does | Hardware |
|---|---|---|
| `reproduce` (default) | Reuses the committed machine translations and XLM-R outputs; recomputes everything else, including all reported metrics | CPU is enough |
| `full` | Reruns every stage, including NLLB translation and five XLM-R fine-tuning runs | NVIDIA GPU (developed on an RTX 5060 Ti, 16 GB) |
| `smoke` | Every stage on a tiny subset, written to `data/smoke/` and `results/smoke/` | CPU is enough |

## Data, models and licences

- ParlaSent (`classla/ParlaSent`), CC BY-SA 4.0. Our translations in `data/translations/` are derivative work under the same licence.
- Pretrained models and their licences are listed in report Appendix A.
