"""Where each method's environment and assets are below the data root (paths.py); the install scripts use the same layout."""

from pathlib import Path

from .paths import DATA_ROOT


def home(method):
    return DATA_ROOT / method


def venv(method):
    return home(method) / "venv"


def python(method):
    return venv(method) / "bin/python"


MEM0_SOURCE = home("mem0") / "source"
MIRIX_EVALS = home("mirix") / "evals"
ZEP_HF = home("zep") / "hf"
