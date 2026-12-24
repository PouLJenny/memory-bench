#!/usr/bin/env bash
# LightMem results use 8021186 + the patches in third_party/lightmem/.
# LIGHTMEM_REPO may point at a disposable clone for setup verification.
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
patch_dir="$script_dir/../third_party/lightmem"
lightmem_repo="${LIGHTMEM_REPO:-$HOME/.local/share/memory-bench/upstreams/LightMem}"
expected_commit=80211869f55e9c2276a7e7f564356d6cb03b7d8c

actual_commit=$(git -C "$lightmem_repo" rev-parse --verify HEAD)
if [[ "$actual_commit" != "$expected_commit" ]]; then
    printf 'LightMem HEAD mismatch: expected %s, found %s\n' "$expected_commit" "$actual_commit" >&2
    exit 1
fi

export LC_ALL=C
shopt -s nullglob
patches=("$patch_dir"/*.patch)
if (( ${#patches[@]} == 0 )); then
    printf 'No LightMem patches found in %s\n' "$patch_dir" >&2
    exit 1
fi

for patch_file in "${patches[@]}"; do
    if git -C "$lightmem_repo" apply --reverse --check "$patch_file" >/dev/null 2>&1; then
        printf 'LightMem 8021186 + %s: already applied; skipping.\n' "${patch_file##*/}"
        continue
    fi
    git -C "$lightmem_repo" apply --check "$patch_file"
    git -C "$lightmem_repo" apply "$patch_file"
    printf 'LightMem 8021186 + %s: applied.\n' "${patch_file##*/}"
done
