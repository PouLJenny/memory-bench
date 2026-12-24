#!/usr/bin/env bash
# What the methods run on, made outside the repository (memory_bench/paths.py; MEMORY_BENCH_HOME moves the root).
#
#   scripts/env-setup.sh NAME [--check] [--from DIR]
#
# NAME  light | mem0 | everos | mirix    a venv from third_party/env/NAME.lock.txt (uv; downloads from PyPI, the PyTorch
#                                        CPU index and GitHub, nothing else) and its pinned source
#       models | zep-hf | data           copied from DIR (where they lie now), checked against third_party/env/NAME.sha256
#       all                              all of these, then scripts/cognee-setup.sh and scripts/hindsight-setup.sh
#
# Without --check: makes what is missing and checks. What is there is only checked, never changed; an install that was
# interrupted leaves NAME/.installing and stops further runs until you remove the half-made directory.
# --check writes nothing and needs no DIR. Exit 0 only if everything checked is right.
set -uo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$script_dir/env/common.sh"
source "$script_dir/env/lib.sh"

name="" only=no from=""
while (( $# )); do
    case "$1" in
    --check) only=yes ;;
    --from) from="${2:?--from needs a directory}"; shift ;;
    -h|--help) sed -n '2,14p' "${BASH_SOURCE[0]}"; exit 0 ;;
    -*) die "unknown option $1" ;;
    *) [[ -z "$name" ]] || die "one NAME only"; name="$1" ;;
    esac
    shift
done
[[ "$name" =~ ^[a-z0-9-]*$ ]] || die "bad NAME"
[[ -n "$name" ]] || { sed -n '2,14p' "${BASH_SOURCE[0]}" >&2; exit 2; }
[[ -z "$from" ]] || from="$(cd -- "$from" && pwd)" || die "--from $from is not a directory"

run_env() { env_load "$1"; if [[ "$only" == yes ]]; then env_check; else env_install; fi; }
run_asset() { asset_load "$1"; asset_main "$only" "$from"; }

case "$name" in
all)
    for item in models zep-hf data; do run_asset "$item"; done
    for item in light mem0 everos mirix; do run_env "$item"; done
    setup_args=()
    if [[ "$only" == yes ]]; then setup_args+=(--check); fi
    for item in cognee hindsight; do
        "$script_dir/$item-setup.sh" "${setup_args[@]}" || failed=1
    done ;;
*)  # what has a lock file here is an environment, what has a manifest an asset
    if [[ -f "$LOCK_DIR/$name.lock.txt" && -f "$script_dir/env/$name.sh" ]]; then run_env "$name"
    elif [[ -f "$LOCK_DIR/$name.sha256" && -f "$script_dir/env/$name.sh" ]]; then run_asset "$name"
    else die "unknown NAME $name"; fi ;;
esac
exit "$failed"
