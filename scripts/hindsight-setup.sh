#!/usr/bin/env bash
# The environment of the hindsight method (docs/spec-p2-adapters.md, "hindsight"): the hindsight-api-slim 1.4.1 wheel
# from PyPI with the versions of third_party/hindsight/requirements.lock, torch for the CPU, the reranker in a
# Hugging Face cache and the PostgreSQL that pg0 unpacks, all of its own.
#
#   scripts/hindsight-setup.sh            make what is missing, then check
#   scripts/hindsight-setup.sh --check    only check (offline; starts and drops a throwaway pg0 instance in a
#                                         temporary PG0_HOME of its own, on a free port)
#   scripts/hindsight-setup.sh --relock   write third_party/hindsight/requirements.lock again (needs the network)
#
# The wheel's files are compared with the pinned commit of the source checkout, which is only read; --relock takes
# the upstream pyproject.toml files and uv.lock from that commit too, never from the checkout's working tree.
# What is already there is only checked, never changed: move a wrong environment away yourself. One exception, as
# in BEAM's setup: a PostgreSQL library that keeps /bin/sh from starting is moved aside once (see below). An install
# this script began and did not finish (killed, power lost) is marked by .venv-installing. If the venv verifies,
# installation clears the marker and --check reports it. Otherwise installation rebuilds the unfinished venv.
# The reranker cache is checked by revision and offline loading. --check writes nothing under the data root (only in temporary
# directories of its own), so any number of checks may run at once.
# Downloads only from PyPI, the PyTorch CPU index and the Hugging Face mirror (HF_ENDPOINT, default hf-mirror.com),
# never with a token. Environment: MEMORY_BENCH_HOME (default ~/.local/share/memory-bench), HF_ENDPOINT.
set -uo pipefail

root="$(cd -- "$(dirname -- "$0")/.." && pwd)"
data="${MEMORY_BENCH_HOME:-$HOME/.local/share/memory-bench}"
base="$data/hindsight"
source="$base/source" venv="$base/venv" hf_home="$base/hf" record="$base/install.json"
installing="$base/.venv-installing" pg0_installation="$base/pg0/installation"
embedder="$data/models/BAAI/bge-small-en-v1.5"
lock="$root/third_party/hindsight/requirements.lock"
tag=v1.4.1 version=1.4.1
expected_commit=7dcd90ed76fe565b22fbc47a520b71963196f09f
reranker=hindsight-ai/hs-rerank-1 reranker_revision=6bc7caf42bfcd5873ed76309cd0785cb1f550f51
reranker_cache="$hf_home/hub/models--${reranker/\//--}"
reranker_done="$reranker_cache/.memory-bench-complete-$reranker_revision"
pypi=https://pypi.org/simple cpu=https://download.pytorch.org/whl/cpu
indexes=(--index-url "$pypi" --extra-index-url "$cpu" --index-strategy unsafe-best-match)
export GIT_OPTIONAL_LOCKS=0 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HOME="$hf_home"
export PG0_INSTALLATION_DIR="$pg0_installation"
unset HF_HUB_CACHE HUGGINGFACE_HUB_CACHE HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_TOKEN_PATH PG0_EXECUTABLE PG0_HOME
unset UV_INDEX_URL UV_EXTRA_INDEX_URL PIP_INDEX_URL PIP_EXTRA_INDEX_URL

case "${1-}" in
    "") mode=install ;;
    --check) mode=check ;;
    --relock) mode=relock ;;
    *) echo "usage: scripts/hindsight-setup.sh [--check | --relock]" >&2; exit 2 ;;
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
    printf 'FAIL  hindsight source checkout is missing at %s. Run:\n' "$source" >&2
    printf '  git clone --depth 1 --branch %q https://github.com/vectorize-io/hindsight.git %q\n' "$tag" "$source" >&2
    exit 1
fi

check "hindsight $tag of the source is commit" "$expected_commit" \
    "$(git -C "$source" rev-parse --verify --quiet "$tag^{commit}" 2>/dev/null)"
[[ "$failed" == 0 ]] || exit 1

if [[ "$mode" == relock ]]; then
    work="$(mktemp -d)" || give_up "cannot create a temporary directory"
    unfinished=("$work")
    # The versions upstream tested: the workspace uv.lock and pyproject.toml files of the pinned commit, the two
    # extras a local engine needs, less any CUDA stack. Run inside the temporary directory with relative names, so
    # that the "# via" comments of the lock name requirements.in and constraints.txt only: the same resolution gives
    # the same bytes.
    projects="$(git -C "$source" ls-tree -r --name-only "$expected_commit" | grep -E '(^|/)pyproject\.toml$')" &&
        mkdir -- "$work/project" && git -C "$source" archive "$expected_commit" -- uv.lock $projects |
        tar -x -C "$work/project" || give_up "cannot read the pyproject.toml files and uv.lock of $expected_commit"
    cd -- "$work" || give_up "cannot enter $work"
    uv export --project project --package hindsight-api-slim --extra local-ml --extra embedded-db --frozen --no-dev \
        --no-emit-workspace --no-hashes --quiet -o upstream.txt || give_up "cannot export the uv.lock of $expected_commit"
    grep -vE '^(torch|torchvision|triton|nvidia-[a-z0-9-]+|cuda-[a-z0-9-]+)==' upstream.txt > constraints.txt
    cat > requirements.in <<IN
hindsight-api-slim[local-ml,embedded-db]==$version
torch==2.13.0+cpu
torchvision==0.28.0+cpu
pytest
IN
    uv pip compile --quiet requirements.in -c constraints.txt --generate-hashes --no-header \
        --python-version 3.12 --python-platform x86_64-manylinux_2_28 "${indexes[@]}" -o lock ||
        give_up "cannot resolve the requirements"
    mkdir -p -- "$(dirname -- "$lock")"
    { echo "# Written by scripts/hindsight-setup.sh --relock: constraints.txt is uv export --frozen of the uv.lock and"
      echo "# pyproject.toml files of hindsight $tag ($expected_commit), hindsight-api-slim with local-ml and"
      echo "# embedded-db, less torch, torchvision, triton and nvidia-*; requirements.in is in the script."
      echo "# Python 3.12, x86_64 Linux; install with --require-hashes from PyPI and the PyTorch CPU index."
      cat lock; } > lock.out && mv -- lock.out "$lock" || give_up "cannot write $lock"
    echo "ok    wrote $lock"
    exit 0
fi

pg0_installed() {
    # pg0-embedded 0.18.1 in the lock unpacks PostgreSQL 18.7.0.
    local postgres="$pg0_installation/18.7.0"
    [[ -x "$postgres/bin/postgres" && -x "$postgres/bin/pg_ctl" && -x "$postgres/bin/initdb" &&
        -r "$postgres/share/postgres.bki" &&
        -r "$postgres/lib/vector.so" && -r "$postgres/share/extension/vector--0.8.7.sql" &&
        -r "$postgres/share/extension/vector.control" ]]
}

pg0_check() { # start and drop a throwaway instance in a PG0_HOME of this run only
    local home
    home="$(mktemp -d)" || give_up "cannot create a temporary directory for pg0"
    unfinished+=("$home")
    PG0_HOME="$home" "$venv/bin/python" -I -B - <<'PY'
import os
from pathlib import Path
import re
import socket
import sys

from pg0 import Pg0, Pg0Error

used_ports = set()
for attempt in range(4):  # initial try and at most three retries after a port collision
    port = 5432
    while port == 5432 or port in used_ports:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
    used_ports.add(port)
    name = f"memory-bench-setup-check-{attempt}"
    start_log = Path(os.environ["PG0_HOME"]) / "instances" / name / "data/start.log"
    pg = Pg0(name=name, port=port, username="hindsight", password="hindsight", database="hindsight",
             config={"listen_addresses": "127.0.0.1", "logging_collector": "off"})
    started = False
    try:
        instance = pg.start()
        started = True
    except Pg0Error as error:
        message = str(error).lower()
        if start_log.is_file():
            message += "\n" + start_log.read_text(errors="replace").lower()
        if attempt == 3 or not ("address already in use" in message or
                                re.search(rf"\bport {port} (?:is )?(?:already )?in use\b", message)):
            raise
        print(f"note  pg0 port {port} is in use, retrying")
    else:
        print(f"ok    pg0 starts PostgreSQL {instance.uri.rsplit('@', 1)[-1]}")
        break
    finally:
        try:
            try:
                pg.stop()
            finally:
                pg.drop()  # only the instance of this run's PG0_HOME
        except Pg0Error as error:
            if started:
                raise
            print(f"note  pg0 cleanup after failed start: {error}", file=sys.stderr)
PY
}

verify_venv() {
    "$venv/bin/python" -I -B "$root/scripts/upstream_install.py" check --package hindsight-api-slim \
        --version "$version" --source "$source" --commit "$expected_commit" --prefix hindsight-api-slim \
        --lock "$lock" --out "$record" || return 1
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

reranker_check() {
    local actual
    actual="$(cat "$reranker_cache/refs/main" 2>/dev/null)"
    if [[ "$actual" != "$reranker_revision" ]]; then
        echo "FAIL  reranker $reranker revision: expected $reranker_revision, found ${actual:-nothing}" >&2
        return 1
    fi
    echo "ok    reranker $reranker revision"
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
        "$venv/bin/python" -I -B - reranker-check "$reranker" "$reranker_revision" <<'PY'
from pathlib import Path
import sys

from huggingface_hub import try_to_load_from_cache
from sentence_transformers import CrossEncoder

_, reranker, revision = sys.argv[1:]
found = try_to_load_from_cache(reranker, "config.json")  # the name resolves through refs/main
loaded = Path(found).parent.name if isinstance(found, str) else None
if loaded != revision:
    sys.exit(f"FAIL  reranker {reranker} by name resolves to {loaded}, expected {revision}")
print(f"ok    reranker {reranker} by name is revision {loaded}")
CrossEncoder(reranker, device="cpu")
print(f"ok    reranker {reranker} loads offline")
PY
}

[[ -s "$lock" ]] || give_up "no $lock: run scripts/hindsight-setup.sh --relock"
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
            give_up "an install into $venv was interrupted ($installing is there): run scripts/hindsight-setup.sh"
        echo "note  an install into $venv was interrupted: making it again"
        rm -rf -- "$venv" "$record" || give_up "cannot remove the unfinished $venv"
    fi
elif [[ -e "$venv" && ! -e "$record" ]]; then
    give_up "$venv has no install record $record: this script did not make it; move it away, then run scripts/hindsight-setup.sh"
fi
if [[ "$mode" == install && ! -e "$venv" ]]; then
    mkdir -p -- "$base" && : > "$installing" || give_up "cannot write $installing"
    unfinished=("$venv" "$record" "$installing")
    uv venv --quiet --python 3.12 "$venv" &&
        uv pip sync --quiet --python "$venv/bin/python" --require-hashes "${indexes[@]}" "$lock" ||
        give_up "cannot install into $venv"
    "$venv/bin/python" -I -B "$root/scripts/upstream_install.py" record --package hindsight-api-slim \
        --version "$version" --source "$source" --commit "$expected_commit" --prefix hindsight-api-slim \
        --lock "$lock" --out "$record" || give_up "the wheel is not $tag"
    rm -f -- "$installing" || give_up "cannot finish $venv"
    unfinished=()
fi
[[ -x "$venv/bin/python" ]] || give_up "no interpreter in $venv: run scripts/hindsight-setup.sh"
[[ "$venv_verified" == 1 ]] || verify_venv || failed=1
if [[ "$mode" == install && ! -e "$reranker_done" ]]; then
    if ! reranker_check; then
        # Resume the pinned revision and set the reference Hindsight reads when loading by name offline.
        HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}" HF_TOKEN_PATH="$base/no-hf-token" \
            "$venv/bin/python" -I -B - download "$reranker" "$reranker_revision" "$reranker_cache" <<'PY' ||
from pathlib import Path
import sys

from huggingface_hub import snapshot_download

_, name, revision, cache = sys.argv[1:]
print("ok    reranker in", snapshot_download(name, revision=revision, token=False, ignore_patterns=["onnx/*"]))
refs = Path(cache) / "refs"
refs.mkdir(parents=True, exist_ok=True)
(refs / "main.part").write_text(revision)
(refs / "main.part").replace(refs / "main")
PY
            give_up "cannot download the reranker"
        reranker_check || give_up "the reranker $reranker at $reranker_revision does not load offline"
    fi
    : > "$reranker_done" || give_up "cannot write $reranker_done"
else
    reranker_check || failed=1
fi
if [[ "$mode" == check ]] && ! pg0_installed; then
    give_up "no usable PostgreSQL installation in $pg0_installation: run scripts/hindsight-setup.sh"
fi
if ! pg0_check; then
    [[ "$mode" == install ]] || give_up "pg0 cannot start PostgreSQL: run scripts/hindsight-setup.sh"
    # pg0 runs initdb with LD_LIBRARY_PATH on its bundled libraries, and initdb starts /bin/sh. A host bash built
    # against a newer readline then fails with "undefined symbol: rl_print_keybinding". Only psql links readline, so
    # let everything use the system copy and try once more (BEAM scripts/setup_hindsight_env.sh does the same).
    moved=0
    for lib_dir in "$pg0_installation"/*/lib; do
        if [[ -e "$lib_dir/libreadline.so.8" ]] && ! LD_LIBRARY_PATH="$lib_dir" /bin/sh -c true 2>/dev/null; then
            mv -- "$lib_dir/libreadline.so.8" "$lib_dir/libreadline.so.8.bundled" ||
                give_up "cannot move the bundled readline library"
            echo "note  pg0: moved aside the bundled $lib_dir/libreadline.so.8 (/bin/sh cannot start with it)"
            moved=1
        fi
    done
    [[ "$moved" == 1 ]] && pg0_check || give_up "pg0 cannot start PostgreSQL"
fi

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$venv/bin/python" -I -B - "$embedder" \
    <<'PY' || failed=1
from pathlib import Path
import sys

from sentence_transformers import SentenceTransformer

embedder = sys.argv[1]
if not Path(embedder).is_dir():
    sys.exit(f"FAIL  embedder {embedder} is missing")
dims = len(SentenceTransformer(embedder, device="cpu", local_files_only=True).encode("dimension check"))
if dims != 384:
    sys.exit(f"FAIL  embedder {embedder}: found {dims} dimensions, expected 384")
print(f"ok    embedder {embedder}: {dims} dimensions")
PY
exit "$failed"
