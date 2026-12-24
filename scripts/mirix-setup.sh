#!/usr/bin/env bash
# Build the MIRIX API image memory-bench runs against: upstream df4dacd plus every
# patch in third_party/mirix/ (sorted by name). The image carries the commit and
# the patch list and the patches' content digest (also in the tag) as labels; scripts/mirix-service.sh copies them into service.json
# and the adapter refuses a service whose labels differ from the checkout.
# Also checks the worker venv (<data root>/mirix/venv: mirix 0.1.0 SDK from the same commit)
# and the local bge-small embedder. Builds nothing else and starts nothing.
#   MIRIX_SOURCE_DIR  upstream checkout (default $HOME/.local/share/memory-bench/upstreams/MIRIX)
#   MIRIX_VENV        worker venv (default <data root>/mirix/venv; scripts/env-setup.sh mirix makes it)
#   MIRIX_EMBEDDER    bge-small-en-v1.5 directory
#   MIRIX_BASE_IMAGE  an mb-mirix-api image of the same commit: build on it without network, replacing
#                     only /app/mirix with the newly patched tree (its dependencies stay those of that
#                     image; for a patch change when the dependency layers cannot be rebuilt offline)
set -euo pipefail
export LC_ALL=C

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
patch_dir="$script_dir/../third_party/mirix"
source_dir="${MIRIX_SOURCE_DIR:-$HOME/.local/share/memory-bench/upstreams/MIRIX}"
source "$script_dir/env/common.sh"
venv="${MIRIX_VENV:-$MB_ROOT/mirix/venv}"
embedder="${MIRIX_EMBEDDER:-$MB_MODELS/bge-small-en-v1.5}"
commit=df4dacd7f8f5f27404da806c9aadbb5bd3514454

die() { printf 'mirix-setup: %s\n' "$*" >&2; exit 1; }

actual=$(git -C "$source_dir" rev-parse --verify HEAD)
[[ "$actual" == "$commit" ]] || die "MIRIX HEAD mismatch: expected $commit, found $actual"

shopt -s nullglob
patches=("$patch_dir"/*.patch)
(( ${#patches[@]} > 0 )) || die "no patches in $patch_dir"
names=$(for p in "${patches[@]}"; do printf '%s\n' "${p##*/}"; done | sort | paste -sd, -)
patch_hash=$(cat -- "${patches[@]}" | sha256sum | cut -c1-12)  # the glob is in name order (LC_ALL=C)
image="mb-mirix-api:${commit:0:7}-$patch_hash"

# Worker venv: the SDK must be mirix 0.1.0 and its client package byte-identical to the commit.
[[ -x "$venv/bin/python" ]] || die "missing worker venv $venv"
version=$("$venv/bin/python" -I -c 'import importlib.metadata as m; print(m.version("mirix"))')
[[ "$version" == 0.1.0 ]] || die "worker venv has mirix $version, expected 0.1.0"
"$venv/bin/python" -I - "$source_dir" "$commit" <<'PY' || die "worker venv mirix/client differs from the pinned commit"
import hashlib, pathlib, subprocess, sys
import mirix
source, commit = sys.argv[1:]
root = pathlib.Path(mirix.__file__).parent
listed = subprocess.run(["git", "-C", source, "ls-tree", "-r", "--name-only", commit, "mirix/client"],
                        check=True, capture_output=True, text=True).stdout.split()
bad = []
for name in listed:
    if not name.endswith(".py"):
        continue
    want = subprocess.run(["git", "-C", source, "show", f"{commit}:{name}"], check=True, capture_output=True).stdout
    path = root.parent / name
    if not path.is_file() or hashlib.sha256(path.read_bytes()).digest() != hashlib.sha256(want).digest():
        bad.append(name)
if bad:
    print("differs:", *bad, file=sys.stderr)
    sys.exit(1)
PY
for f in config.json model.safetensors tokenizer.json modules.json; do
    [[ -s "$embedder/$f" ]] || die "embedder $embedder lacks $f"
done

if docker image inspect "$image" >/dev/null 2>&1; then
    printf 'mirix-setup: %s already built (patches %s)\n' "$image" "$names"
    exit 0
fi

work=$(mktemp -d "${TMPDIR:-/tmp}/mb-mirix-build.XXXXXX")
trap 'rm -rf "$work"' EXIT
GIT_NO_LAZY_FETCH=1 git -C "$source_dir" archive "$commit" \
    Dockerfile requirements.txt pyproject.toml README.md mirix init.sql | tar -x -C "$work"
git -C "$work" init -q
for p in "${patches[@]}"; do
    git -C "$work" apply --check "$p" || die "patch ${p##*/} does not apply to $commit"
    git -C "$work" apply "$p"
done
rm -rf "$work/.git"

service_version=$(sed -n 's/^__version__ = "\([^"]*\)"$/\1/p' "$work/mirix/__init__.py")
[[ -n "$service_version" ]] || die "missing MIRIX source version"
labels=(--label "org.memory-bench.mirix.version=$service_version" --label "org.memory-bench.mirix.commit=$commit" --label "org.memory-bench.mirix.patches=$names"
        --label "org.memory-bench.mirix.patch_digest=$patch_hash")
if [[ -n "${MIRIX_BASE_IMAGE:-}" ]]; then
    base_commit=$(docker image inspect --format '{{index .Config.Labels "org.memory-bench.mirix.commit"}}' \
        "$MIRIX_BASE_IMAGE") || die "base image $MIRIX_BASE_IMAGE missing"
    [[ "$base_commit" == "$commit" ]] || die "base image $MIRIX_BASE_IMAGE is of commit $base_commit, not $commit"
    printf '%s\n' "FROM $MIRIX_BASE_IMAGE" "USER root" "RUN rm -rf /app/mirix" \
        "COPY --chown=mirix:mirix mirix/ /app/mirix/" "USER mirix" > "$work/Dockerfile.mb-source"
    docker build --network none -f "$work/Dockerfile.mb-source" -t "$image" "${labels[@]}" \
        --label "org.memory-bench.mirix.base_image=$MIRIX_BASE_IMAGE" "$work"
    printf 'mirix-setup: built %s on %s (commit %s, patches %s)\n' "$image" "$MIRIX_BASE_IMAGE" "$commit" "$names"
else
    docker build -t "$image" "${labels[@]}" "$work"
    printf 'mirix-setup: built %s (commit %s, patches %s)\n' "$image" "$commit" "$names"
fi
printf 'mirix-setup: start it with scripts/mirix-service.sh up\n'
