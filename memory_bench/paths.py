"""Where this machine keeps what the methods run on: one place, outside the repository."""

import os
from pathlib import Path

# "~" is expanded and a relative path made absolute against the working directory, without resolving symbolic links
# (a venv is entered by the path it was made under). scripts/env/common.sh does the same for shell.
DATA_ROOT = Path(os.path.abspath(os.path.expanduser(os.environ.get("MEMORY_BENCH_HOME") or Path.home() / ".local/share/memory-bench")))
MODELS = DATA_ROOT / "models" / "BAAI"
BGE_SMALL = MODELS / "bge-small-en-v1.5"
BGE_LARGE = MODELS / "bge-large-en-v1.5"
BEAM_DATA = Path.home() / ".cache/memeval-data/beam"
