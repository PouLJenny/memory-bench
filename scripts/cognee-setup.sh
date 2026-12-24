#!/usr/bin/env bash
# The environment of the cognee method (docs/spec-p2-adapters.md, "cognee"): the cognee 1.6.18 wheel from PyPI with
# the versions of third_party/cognee/requirements.lock, torch for the CPU, in an interpreter of its own.
#
#   scripts/cognee-setup.sh            make what is missing, then check
#   scripts/cognee-setup.sh --check    only check (offline)
#   scripts/cognee-setup.sh --relock   write third_party/cognee/requirements.lock again (needs the network)
#
# The wheel, not the source: the Ladybug JSON extension that cognee loads offline is only in the published wheel.
# Its files are compared with the pinned commit of the source checkout, which is only read; --relock takes the
# upstream pyproject.toml and uv.lock from that commit too, never from the checkout's working tree.
# What is already there is only checked, never changed: move a wrong environment away yourself. An install this script
# began and did not finish (killed, power lost) is marked by .venv-installing. If the venv verifies, installation
# clears the marker and --check reports it. Otherwise installation rebuilds the unfinished venv. --check writes
# nothing under the data root (only in a temporary directory of its own).
# Downloads only from PyPI and the PyTorch CPU index, never with a token.
# Environment: MEMORY_BENCH_HOME (default ~/.local/share/memory-bench).
set -uo pipefail

root="$(cd -- "$(dirname -- "$0")/.." && pwd)"
data="${MEMORY_BENCH_HOME:-$HOME/.local/share/memory-bench}"
base="$data/cognee"
source="$base/source" venv="$base/venv" hf_home="$base/hf" record="$base/install.json"
installing="$base/.venv-installing"
embedder="$data/models/BAAI/bge-small-en-v1.5"
lock="$root/third_party/cognee/requirements.lock"
tag=v1.6.18 version=1.6.18
expected_commit=ca35e580c182882cccd4e315fb6987117e808bbf
pypi=https://pypi.org/simple cpu=https://download.pytorch.org/whl/cpu
indexes=(--index-url "$pypi" --extra-index-url "$cpu" --index-strategy unsafe-best-match)
export GIT_OPTIONAL_LOCKS=0 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 TELEMETRY_DISABLED=1
unset HF_HUB_CACHE HUGGINGFACE_HUB_CACHE HF_TOKEN HUGGING_FACE_HUB_TOKEN UV_INDEX_URL UV_EXTRA_INDEX_URL PIP_INDEX_URL PIP_EXTRA_INDEX_URL

case "${1-}" in
    "") mode=install ;;
    --check) mode=check ;;
    --relock) mode=relock ;;
    *) echo "usage: scripts/cognee-setup.sh [--check | --relock]" >&2; exit 2 ;;
esac

failed=0
check() { # check DESCRIPTION EXPECTED FOUND
    if [[ "$3" == "$2" ]]; then
        printf 'ok    %s\n' "$1"
    else
        printf 'FAIL  %s: expected %s, found %s\n' "$1" "$2" "${3:-nothing}" >&2
        failed=1
    fi
}
unfinished=()
trap '[[ ${#unfinished[@]} -eq 0 ]] || rm -rf -- "${unfinished[@]}"' EXIT
trap 'exit 130' INT TERM
give_up() { echo "FAIL  $1" >&2; exit 1; }

if [[ ! -e "$source" ]]; then
    printf 'FAIL  cognee source checkout is missing at %s. Run:\n' "$source" >&2
    printf '  git clone --depth 1 --branch %q https://github.com/topoteretes/cognee.git %q\n' "$tag" "$source" >&2
    exit 1
fi

check "cognee $tag of the source is commit" "$expected_commit" \
    "$(git -C "$source" rev-parse --verify --quiet "$tag^{commit}" 2>/dev/null)"
[[ "$failed" == 0 ]] || exit 1

if [[ "$mode" == relock ]]; then
    work="$(mktemp -d)" || give_up "cannot create a temporary directory"
    unfinished=("$work")
    # The versions upstream tested: pyproject.toml and uv.lock of the pinned commit, less the CUDA stack; the extras
    # cognee needs here on top. Run inside the temporary directory with relative names, so that the "# via" comments
    # of the lock name requirements.in and constraints.txt only: the same resolution gives the same bytes.
    mkdir -- "$work/project" && git -C "$source" archive "$expected_commit" -- pyproject.toml uv.lock |
        tar -x -C "$work/project" || give_up "cannot read pyproject.toml and uv.lock of $expected_commit"
    cd -- "$work" || give_up "cannot enter $work"
    uv export --project project --frozen --no-dev --no-emit-project --no-hashes --quiet -o upstream.txt ||
        give_up "cannot export the uv.lock of $expected_commit"
    grep -vE '^(torch|triton|nvidia-[a-z0-9-]+|cuda-[a-z0-9-]+)==' upstream.txt > constraints.txt
    cat > requirements.in <<IN
cognee==$version
torch==2.14.0+cpu
sentence-transformers==5.7.0
transformers==4.57.6
pytest
IN
    uv pip compile --quiet requirements.in -c constraints.txt --generate-hashes --no-header \
        --python-version 3.12 --python-platform x86_64-manylinux_2_28 "${indexes[@]}" -o lock ||
        give_up "cannot resolve the requirements"
    mkdir -p -- "$(dirname -- "$lock")"
    { echo "# Written by scripts/cognee-setup.sh --relock: constraints.txt is uv export --frozen of the pyproject.toml"
      echo "# and uv.lock of cognee $tag ($expected_commit) less torch, triton and nvidia-*; requirements.in is in"
      echo "# the script. Python 3.12, x86_64 Linux; install with --require-hashes from PyPI and the PyTorch CPU index."
      cat lock; } > lock.out && mv -- lock.out "$lock" || give_up "cannot write $lock"
    echo "ok    wrote $lock"
    exit 0
fi

verify_venv() {
    "$venv/bin/python" -I -B "$root/scripts/upstream_install.py" check --package cognee --version "$version" \
        --source "$source" --commit "$expected_commit" --lock "$lock" --out "$record" || return 1
    "$venv/bin/python" -I -B - "$lock" <<'PY'
import importlib.metadata as metadata
from pathlib import Path
import re
import sys

lock = sys.argv[1]
failed = 0
def say(ok, text):
    global failed
    print(("ok    " if ok else "FAIL  ") + text, file=sys.stdout if ok else sys.stderr)
    failed |= not ok

say(sys.version_info[:2] == (3, 12), "python %d.%d" % sys.version_info[:2])
wrong = []
for name, version in re.findall(r"^([A-Za-z0-9_.\-]+)==([^\s;\\]+)", Path(lock).read_text(), re.M):
    try:
        found = metadata.version(name)
    except metadata.PackageNotFoundError:
        found = None
    if found != version:
        wrong.append(f"{name} {found} (lock {version})")
say(not wrong, "installed versions are those of the lock" + (f": {wrong[:5]}" if wrong else ""))
sys.exit(failed)
PY
}

[[ -s "$lock" ]] || give_up "no $lock: run scripts/cognee-setup.sh --relock"
venv_verified=0
if [[ -e "$installing" ]]; then
    if [[ -x "$venv/bin/python" && -f "$record" ]] && verify_venv; then
        venv_verified=1
        if [[ "$mode" == install ]]; then
            rm -f -- "$installing" || give_up "cannot clear $installing"
        else
            echo "note  installation completed but marker remains: $installing"
        fi
    else
        [[ "$mode" == install ]] ||
            give_up "an install into $venv was interrupted ($installing is there): run scripts/cognee-setup.sh"
        echo "note  an install into $venv was interrupted: making it again"
        rm -rf -- "$venv" "$record" || give_up "cannot remove the unfinished $venv"
    fi
elif [[ -e "$venv" && ! -e "$record" ]]; then
    give_up "$venv has no install record $record: this script did not make it; move it away, then run scripts/cognee-setup.sh"
fi
if [[ "$mode" == install && ! -e "$venv" ]]; then
    mkdir -p -- "$base" && : > "$installing" || give_up "cannot write $installing"
    unfinished=("$venv" "$record" "$installing")
    uv venv --quiet --python 3.12 "$venv" &&
        uv pip sync --quiet --python "$venv/bin/python" --require-hashes "${indexes[@]}" "$lock" ||
        give_up "cannot install into $venv"
    "$venv/bin/python" -I -B "$root/scripts/upstream_install.py" record --package cognee --version "$version" \
        --source "$source" --commit "$expected_commit" --lock "$lock" --out "$record" || give_up "the wheel is not $tag"
    mkdir -p -- "$hf_home" && rm -f -- "$installing" || give_up "cannot finish $venv"
    unfinished=()
fi

# --- check
[[ -x "$venv/bin/python" ]] || give_up "no interpreter in $venv: run scripts/cognee-setup.sh"
[[ "$venv_verified" == 1 ]] || verify_venv || failed=1
work="$(mktemp -d)" || give_up "cannot create a temporary directory"
unfinished=("$work")
HF_HOME="$hf_home" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    "$venv/bin/python" -I -B - "$embedder" "$work" <<'PY' || failed=1
from pathlib import Path
import sys

embedder, work = sys.argv[1:]
failed = 0
def say(ok, text):
    global failed
    print(("ok    " if ok else "FAIL  ") + text, file=sys.stdout if ok else sys.stderr)
    failed |= not ok

import ladybug
from cognee_db_workers import _kuzu_helpers as helpers

database = ladybug.Database(str(Path(work) / "ladybug-check"))
connection = ladybug.Connection(database)
# The adapter's order (cognee.py::_offline_graph_extensions): by name, else the binary the wheel bundles.
try:
    connection.execute("LOAD EXTENSION JSON;")
    say(True, "the Ladybug JSON extension loads offline by name")
except Exception as error:
    path = helpers.bundled_json_extension_path(connection.execute) if "not been installed" in str(error) else None
    say(path is not None, f"the wheel bundles the Ladybug JSON extension ({path or error})")
    if path:
        connection.execute("LOAD EXTENSION '%s';" % path.replace("'", "''"))
        say(True, "the bundled Ladybug JSON extension loads offline")
connection.close()
database.close()

from sentence_transformers import SentenceTransformer

if Path(embedder).is_dir():
    dims = len(SentenceTransformer(embedder, device="cpu", local_files_only=True).encode("dimension check"))
    say(dims == 384, f"embedder {embedder}: {dims} dimensions")
else:
    say(False, f"embedder {embedder} is missing")
sys.exit(failed)
PY
exit "$failed"
