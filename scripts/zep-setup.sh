#!/usr/bin/env bash
# The environment of the zep method (docs/spec-zep.md): Graphiti's pinned source and an interpreter with the
# versions of its uv.lock, torch for the CPU.
#
#   scripts/zep-setup.sh           make what is missing, then check
#   scripts/zep-setup.sh --check   only check
#
# What is already there is only checked, never changed: move a wrong checkout or environment away yourself.
# The two model directories and the Neo4j image are only checked, not downloaded.
# Environment: ZEP_BASE (default <data root>/zep, MEMORY_BENCH_HOME moves the root; elsewhere, methods.json needs the new path of the
# interpreter), ZEP_EMBEDDER, ZEP_HF_HOME.
set -uo pipefail

source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/env/common.sh"
base="${ZEP_BASE:-$MB_ROOT/zep}"
embedder="${ZEP_EMBEDDER:-$MB_MODELS/bge-small-en-v1.5}"
hf_home="${ZEP_HF_HOME:-$MB_ROOT/zep/hf}"  # where memory_bench/method_paths.py looks; ZEP_BASE does not move it
repo="$base/graphiti" venv="$base/venv"
source_url=https://github.com/getzep/graphiti.git
tag=v1.0.1
expected_commit=946db6bd543ae45aa657bf855afd8d8a64ef1e16
image=neo4j@sha256:0bf0ec1c55ca60ea3841fe33615921909b3dd355cd77c1f37ef121fb7192cc88
export GIT_OPTIONAL_LOCKS=0

case "${1-}" in
    "") install=yes ;;
    --check) install=no ;;
    *) echo "usage: scripts/zep-setup.sh [--check]" >&2; exit 2 ;;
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
present() { if [[ -s "$1" ]]; then echo yes; else echo no; fi; }

# --- make what is missing; whatever this run could not finish is removed again
unfinished=()
trap '[[ ${#unfinished[@]} -eq 0 ]] || rm -rf -- "${unfinished[@]}"' EXIT
trap 'exit 130' INT TERM
give_up() { echo "FAIL  $1" >&2; exit 1; }

if [[ "$install" == yes && ! -e "$repo" ]]; then
    mkdir -p "$base"
    part="$base/graphiti.part.$$"
    unfinished=("$part")
    git clone --quiet --depth 1 --branch "$tag" "$source_url" "$part" || give_up "cannot fetch $source_url $tag"
    found="$(git -C "$part" rev-parse --verify HEAD)"
    [[ "$found" == "$expected_commit" ]] || give_up "$tag is commit $found, expected $expected_commit"
    mv -T -- "$part" "$repo" || give_up "cannot create $repo"
    unfinished=()
fi

check "Graphiti commit" "$expected_commit" "$(git -C "$repo" rev-parse --verify HEAD 2>/dev/null)"
if changes="$(git -C "$repo" status --porcelain 2>/dev/null)"; then
    check "Graphiti has no local changes" "none" "${changes:-none}"
fi

if [[ "$install" == yes && ! -e "$venv" && "$failed" == 0 ]]; then
    lock="$base/lock.part.$$"
    unfinished=("$venv" "$lock" "$lock.cpu")
    into=(uv pip install --python "$venv/bin/python")
    uv venv --python 3.12 "$venv" &&
        uv export --project "$repo" --frozen --extra sentence-transformers --no-dev --no-emit-project --no-hashes \
            --quiet -o "$lock" || give_up "cannot prepare $venv"
    torch="$(grep -oE '^torch==[0-9.]+' "$lock")" || give_up "no torch version in uv.lock"
    grep -vE '^(torch|triton|nvidia-[a-z0-9-]+|cuda-[a-z0-9-]+)==' "$lock" > "$lock.cpu"
    "${into[@]}" --no-deps --index-url https://download.pytorch.org/whl/cpu "$torch" &&
        "${into[@]}" -r "$lock.cpu" &&
        "${into[@]}" pytest tiktoken &&  # not in the lock; tiktoken counts raw_tokens in the worker
        "${into[@]}" --no-deps -e "$repo" || give_up "cannot install into $venv"
    rm -f -- "$lock" "$lock.cpu"
    unfinished=()
fi

# --- check
said="$("$venv/bin/python" -I -B - 2>/dev/null <<'PY'
import importlib.metadata as metadata
import importlib.util as util
import sys

print("origin", getattr(util.find_spec("graphiti_core"), "origin", None))
print("python", "%d.%d" % sys.version_info[:2])
for name in ("graphiti-core", "torch", "neo4j", "openai", "sentence-transformers", "transformers"):
    try:
        print(name, metadata.version(name))
    except metadata.PackageNotFoundError:
        print(name, "missing")
for name in ("pytest", "tiktoken"):
    print(name, "yes" if util.find_spec(name) else "no")
PY
)"
of() { sed -n "s|^$1 ||p" <<<"$said"; }
check "graphiti_core of the environment" "$repo/graphiti_core/__init__.py" "$(of origin)"
while read -r name version; do
    check "$name $version" "$version" "$(of "$name")"
done <<'VERSIONS'
python 3.12
graphiti-core 1.0.1
torch 2.14.0+cpu
neo4j 6.1.0
openai 2.32.0
sentence-transformers 6.0.1
transformers 5.16.1
VERSIONS
if [[ "$(of tiktoken)" == no ]]; then
    echo "note  tiktoken is missing in $venv: raw_tokens of single writes stay empty"
fi
check "embedder in $embedder" yes "$(present "$embedder/model.safetensors")"
reranker=no
for file in "$hf_home"/hub/models--BAAI--bge-reranker-v2-m3/snapshots/*/model.safetensors; do
    [[ -s "$file" ]] && reranker=yes
done
check "reranker in $hf_home" yes "$reranker"
check "Neo4j image" yes "$(docker image inspect "$image" >/dev/null 2>&1 && echo yes || echo no)"
exit "$failed"
