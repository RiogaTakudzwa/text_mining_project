#!/usr/bin/env python3
"""Create the project environment on Linux, macOS or Windows, with or without an NVIDIA GPU.

    python3 setup_env.py                # detect the GPU automatically
    python3 setup_env.py --device cpu   # CPU-only PyTorch (much smaller download)
    python3 setup_env.py --dry-run      # print the commands without running them

Safe to rerun: it reuses the environment and downloads only the data and models that are missing.

To start over, delete the .venv folder and run this again.
"""
from __future__ import annotations

import argparse
import platform
import shlex
import shutil
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MIN_PYTHON = (3, 12)  # NumPy 2.5 and SciPy 1.18 need it
TORCH_INDEX = {
    # CUDA 12.8 builds are required for RTX 50-series (Blackwell) GPUs and also cover recent older cards.
    "cuda": "https://download.pytorch.org/whl/cu128",
    "cpu": "https://download.pytorch.org/whl/cpu",
}
TORCH = "torch==2.11.0"  # the version the committed results were produced with; 2.16 cannot load the Stanza models
STANZA_LANGS = ["cs", "sl", "en"]


def detect_device() -> str:
    if platform.system() == "Darwin":
        return "mps"  # the default PyPI wheel supports Apple silicon
    if shutil.which("nvidia-smi"):
        try:
            subprocess.run(["nvidia-smi", "-L"], check=True, capture_output=True)
            return "cuda"
        except (subprocess.CalledProcessError, OSError):
            pass
    return "cpu"


def venv_python(venv_dir: Path) -> Path:
    if platform.system() == "Windows":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def run(cmd: list[str], dry_run: bool) -> None:
    print("  $", " ".join(shlex.quote(str(c)) for c in cmd), flush=True)
    if not dry_run:
        subprocess.run([str(c) for c in cmd], check=True, cwd=ROOT)


def main() -> None:
    parser = argparse.ArgumentParser(description="Set up the project environment.")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu", "mps"], default="auto")
    parser.add_argument("--torch-index", help="Override the PyTorch wheel index URL (e.g. .../whl/cu126 for older GPUs).")
    parser.add_argument("--venv", default=".venv", help="Virtual environment folder (default: .venv)")
    parser.add_argument("--skip-nlp-models", action="store_true", help="Don't download the Stanza models.")
    parser.add_argument("--skip-data", action="store_true", help="Don't check for or download the ParlaSent files.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if sys.version_info < MIN_PYTHON:
        sys.exit(f"Python {'.'.join(map(str, MIN_PYTHON))}+ is required; this is {platform.python_version()}.")

    device = detect_device() if args.device == "auto" else args.device
    print(f"[1/6] Device: {device}  ({platform.system()}, Python {platform.python_version()})")

    venv_dir = ROOT / args.venv
    py = venv_python(venv_dir)
    print(f"[2/6] Virtual environment: {venv_dir}")
    if py.exists():
        print("  already exists, reusing it")
    elif not args.dry_run:
        try:
            venv.EnvBuilder(with_pip=True).create(venv_dir)
        except Exception as exc:  # most often: Debian/Ubuntu without the python3-venv package
            sys.exit(f"Could not create the virtual environment: {exc}\n"
                     f"On Debian/Ubuntu: sudo apt install python{sys.version_info.major}.{sys.version_info.minor}-venv")
    run([py, "-m", "pip", "install", "--upgrade", "pip"], args.dry_run)

    print("[3/6] PyTorch")
    if device == "mps" and not args.torch_index:
        run([py, "-m", "pip", "install", TORCH], args.dry_run)
    else:
        index = args.torch_index or TORCH_INDEX["cuda" if device == "cuda" else "cpu"]
        run([py, "-m", "pip", "install", TORCH, "--index-url", index], args.dry_run)

    print("[4/6] Project requirements")
    run([py, "-m", "pip", "install", "-r", ROOT / "requirements.txt"], args.dry_run)

    if args.skip_nlp_models:
        print("[5/6] Stanza models: skipped")
    else:
        print(f"[5/6] Stanza models: {', '.join(STANZA_LANGS)}")
        code = ("import stanza; "
                f"[stanza.download(l, processors='tokenize,pos,lemma', verbose=False) for l in {STANZA_LANGS!r}]")
        run([py, "-c", code], args.dry_run)

    if args.skip_data:
        print("[6/6] ParlaSent data: skipped")
    else:
        print("[6/6] ParlaSent data: data/raw/ (downloads only missing or incomplete files)")
        run([py, "-c", "import sys; sys.path.insert(0, '.'); from src.data import download_raw; download_raw()"],
            args.dry_run)

    print("\nCheck:")
    run([py, "-c", "import sys; sys.path.insert(0, '.'); import torch; from src.common import get_device; "
                   "print(f'  torch {torch.__version__}, device used by the pipeline: {get_device()}')"], args.dry_run)

    activate = rf"{args.venv}\Scripts\activate" if platform.system() == "Windows" else f"source {args.venv}/bin/activate"
    print(f"\nDone. Activate with:  {activate}\nThen run:             python run_pipeline.py --list")


if __name__ == "__main__":
    main()
