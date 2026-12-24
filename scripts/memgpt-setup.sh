#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "$0")/.." && pwd)"
source "$root/scripts/env/common.sh"
destination="$MB_ROOT/memgpt"
checkout="$HOME/workspace/src/letta-v1"
python_bin=3.12.12
source_only=0
while (($#)); do
    case "$1" in
        --root) destination="$2"; shift 2 ;;
        --checkout) checkout="$2"; shift 2 ;;
        --python) python_bin="$2"; shift 2 ;;
        --source-only) source_only=1; shift ;;
        *) printf 'Usage: %s [--root DIR] [--checkout DIR] [--python EXE] [--source-only]\n' "$0" >&2; exit 2 ;;
    esac
done
partial="$destination/.source-partial"
if [[ -e "$partial" ]]; then
    printf 'Copying the MemGPT source was interrupted. Remove %s and rerun this script.\n' "$partial" >&2
    exit 1
fi
if [[ -d "$destination/source" && ! -e "$destination/source/.memgpt-install.json" ]]; then
    printf 'The MemGPT source at %s has no .memgpt-install.json, so an earlier copy was interrupted. Move %s aside and rerun this script.\n' \
        "$destination/source" "$destination/source" >&2
    exit 1
fi
pending="$destination/.venv-installing"
if ((!source_only)) && [[ -e "$pending" ]]; then
    printf 'MemGPT installation was interrupted. Use a fresh --root directory, or move the incomplete venv and its .venv-installing marker aside before retrying.\n' >&2
    exit 1
fi
commit=1131535716e8a31c9a437f8695e25ac98f203a24
patch=0001-use-agent-config-for-compaction.patch
actual="$(git -C "$checkout" rev-parse '0.16.8^{commit}')"
if [[ "$actual" != "$commit" ]]; then
    printf 'Letta 0.16.8 tag does not resolve to the pinned commit\n' >&2
    exit 1
fi
mkdir -p -- "$destination"
destination="$(cd -- "$destination" && pwd)"
stage="$(mktemp -d)"
trap 'rm -rf -- "$stage"' EXIT
mkdir -- "$stage/source"
git -C "$checkout" archive "$commit" | tar -x -C "$stage/source"
patch -d "$stage/source" -p1 --fuzz=0 --batch < "$root/third_party/memgpt/$patch"
python3 -B - "$stage/source" "$destination/source" "$commit" "$patch" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

source, installed, commit, patch = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]

def file_hashes(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()
            and "__pycache__" not in p.parts and p.name != ".memgpt-install.json"
            and p.suffix not in (".pyc", ".pyo")}

files = {name: value for name, value in file_hashes(source).items() if name.startswith("letta/")}
(source / ".memgpt-install.json").write_text(json.dumps({"commit": commit, "patches": [patch], "files": files}))
if installed.exists():
    if ((installed / ".memgpt-install.json").read_bytes() != (source / ".memgpt-install.json").read_bytes()
            or file_hashes(installed) != file_hashes(source)):
        raise SystemExit(f"Installed MemGPT source differs from the pinned and patched checkout. If an earlier "
                         f"copy was interrupted, move {installed} aside and rerun this script.")
PY
if [[ ! -e "$destination/source" ]]; then
    # The stage may be on another filesystem; copy beside the target, then rename in one step.
    cp -a -- "$stage/source" "$partial"
    mv -T -- "$partial" "$destination/source"
fi
printf 'MemGPT source ready at %s/source\n' "$destination"
((source_only)) && exit 0

export UV_CACHE_DIR="${UV_CACHE_DIR:-$stage/uv-cache}"
uv export --project "$destination/source" --offline --frozen --no-dev --no-emit-project --no-hashes \
    --extra server --extra postgres --output-file "$stage/requirements.txt" >/dev/null
if [[ -e "$destination/req.lock.txt" ]]; then
    diff -u <(sed '/^[[:space:]]*#/d' "$destination/req.lock.txt") \
        <(sed '/^[[:space:]]*#/d' "$stage/requirements.txt")
else
    if [[ -e "$destination/venv" ]]; then
        printf 'Existing MemGPT environment is missing req.lock.txt\n' >&2
        exit 1
    fi
    cp -- "$stage/requirements.txt" "$destination/req.lock.txt"
fi

interpreter="$destination/venv/bin/python"
pending="$destination/.venv-installing"
if [[ ! -e "$destination/venv" ]]; then
    (set -o noclobber; : > "$pending")
    uv venv --python "$python_bin" "$destination/venv"
    uv pip install --python "$interpreter" -r "$destination/req.lock.txt"
    uv pip install --python "$interpreter" --no-deps "$destination/source"
    uv pip install --python "$interpreter" --index https://download.pytorch.org/whl/cpu \
        --constraint "$destination/req.lock.txt" 'torch==2.14.0+cpu'
    uv pip install --python "$interpreter" --constraint "$destination/req.lock.txt" 'sentence-transformers==5.7.0'
fi
if ! "$interpreter" -B - "$destination/req.lock.txt" <<'PY'
from importlib.metadata import version
from pathlib import Path
import sys

from packaging.requirements import Requirement

if sys.version_info[:3] != (3, 12, 12):
    raise SystemExit("MemGPT requires Python 3.12.12")
requirements = [line.strip() for line in Path(sys.argv[1]).read_text().splitlines()
                if line.strip() and not line.lstrip().startswith("#")]
for line in [*requirements, "letta==0.16.8", "torch==2.14.0+cpu", "sentence-transformers==5.7.0"]:
    requirement = Requirement(line)
    if (not requirement.marker or requirement.marker.evaluate()) and version(requirement.name) not in requirement.specifier:
        raise SystemExit(f"Installed version differs from lock for {requirement.name}")
print("MemGPT environment verified")
PY
then
    printf 'MemGPT environment verification failed. Use a fresh --root directory, or move the incomplete venv and any .venv-installing marker aside before retrying.\n' >&2
    exit 1
fi
if [[ -e "$pending" ]]; then
    rm -- "$pending"
fi
