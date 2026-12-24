# Functions of scripts/env-setup.sh (sourced; needs scripts/env/common.sh first).
#
# An environment definition (scripts/env/<name>.sh) sets:
#   ENV_PYTHON         exact Python version of the venv
#   ENV_TORCH          optional: the torch requirement installed first, from ENV_TORCH_INDEX; the lock still names it
#   ENV_SOURCE_PKG     optional: the package installed from a pinned source, not from the lock
#   ENV_SOURCE_KIND    editable (a clone this script makes) | git (an existing repository, installed at the commit)
#                      | export (git archive of the commit made into ENV_SOURCE_DIR, which stays as the install record)
#   ENV_SOURCE_DIR / ENV_SOURCE_COMMIT / ENV_SOURCE_REPO (where the clone or the export comes from)
#   env_after_install, env_extra_check   optional hooks
# An asset definition sets ASSET_ROOT, ASSET_NAMES, ASSET_FROM (below --from), ASSET_MANIFEST, optionally ASSET_VERSIONS=1.

ENV_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd -- "$ENV_DIR/../.." && pwd)"
LOCK_DIR="$REPO_DIR/third_party/env"
TORCH_CPU_INDEX=https://download.pytorch.org/whl/cpu
failed=0

die() { printf 'env-setup: %s\n' "$*" >&2; exit 1; }
ok() { printf 'ok    %s\n' "$*"; }
bad() { printf 'FAIL  %s\n' "$*" >&2; failed=1; }
check() { # check DESCRIPTION COMMAND...: the command's stderr names what differs
    local what="$1"; shift
    if "$@"; then ok "$what"; else bad "$what"; return 1; fi
}
need() { command -v "$1" >/dev/null 2>&1 || die "missing command: $1"; }

# ------------------------------------------------------------------ environments (venv)
env_load() {
    ENV_NAME="$1"
    unset ENV_PYTHON ENV_TORCH ENV_TORCH_INDEX ENV_SOURCE_PKG ENV_SOURCE_KIND ENV_SOURCE_DIR ENV_SOURCE_COMMIT ENV_SOURCE_REPO
    unset -f env_after_install env_extra_check 2>/dev/null || true
    # shellcheck source=/dev/null
    source "$ENV_DIR/$1.sh"
    ENV_HOME="$MB_ROOT/$1"
    ENV_VENV="$ENV_HOME/venv"
    ENV_LOCK="$LOCK_DIR/$1.lock.txt"
    ENV_MARK="$ENV_HOME/.installing"
    [[ -f "$ENV_LOCK" ]] || die "missing lock file $ENV_LOCK"
}

env_check() {
    local py="$ENV_VENV/bin/python" skip=() allow bases=()
    if [[ ( -e "$ENV_MARK" || -L "$ENV_MARK" ) && -z "${ENV_FINALIZING:-}" ]]; then
        bad "$ENV_NAME: an install was interrupted ($ENV_MARK exists). Nothing is deleted for you: look at $ENV_VENV${ENV_SOURCE_PKG:+ and $ENV_SOURCE_DIR}, move or remove what the install made, then remove the marker and run again"
        return
    fi
    [[ -x "$py" ]] || { bad "$ENV_NAME: no environment at $ENV_VENV (scripts/env-setup.sh $ENV_NAME)"; return; }
    check "$ENV_NAME: Python $ENV_PYTHON" test "$("$py" -I -B -c 'import platform; print(platform.python_version())')" = "$ENV_PYTHON"
    [[ -n "${ENV_SOURCE_PKG:-}" ]] && skip=(--skip "$ENV_SOURCE_PKG")
    check "$ENV_NAME: packages are exactly those of $(basename "$ENV_LOCK")" python3 -I -B "$ENV_DIR/envcheck.py" lock "$ENV_LOCK" "$py" "${skip[@]}"
    if [[ -n "${ENV_SOURCE_PKG:-}" ]]; then
        check "$ENV_NAME: $ENV_SOURCE_PKG from ${ENV_SOURCE_COMMIT:0:7} in $ENV_SOURCE_DIR" \
            python3 -I -B "$ENV_DIR/envcheck.py" source "$py" "$ENV_SOURCE_PKG" "$ENV_SOURCE_DIR" "$ENV_SOURCE_COMMIT" "$ENV_SOURCE_KIND"
        [[ "$ENV_SOURCE_KIND" == export ]] && check "$ENV_NAME: $ENV_SOURCE_DIR is the export of ${ENV_SOURCE_COMMIT:0:7}" \
            python3 -I -B "$ENV_DIR/envcheck.py" tree "$ENV_SOURCE_REPO" "$ENV_SOURCE_COMMIT" . "$ENV_SOURCE_DIR"
    fi
    check "$ENV_NAME: uv pip check" bash -c 'out=$(uv pip check --python "$1" 2>&1) || { printf "%s\n" "$out" >&2; exit 1; }' _ "$py"
    allow=("$MB_ROOT")
    [[ "${ENV_SOURCE_KIND:-}" == git || "${ENV_SOURCE_KIND:-}" == editable ]] && allow+=("$ENV_SOURCE_DIR")
    # The interpreter underneath is uv's own or the system's, never another project's environment.
    bases=("$(uv python dir 2>/dev/null || true)" /usr /bin)
    check "$ENV_NAME: nothing leads outside $MB_ROOT, the base interpreter is uv's or the system's" \
        python3 -I -B "$ENV_DIR/envcheck.py" links "$ENV_VENV" --allow "${allow[@]}" --python-base "${bases[@]}"
    if declare -F env_extra_check >/dev/null; then env_extra_check; fi
}

env_source_validate() { # what can be seen before anything is written
    case "$ENV_SOURCE_KIND" in
    editable)
        [[ ! -e "$ENV_SOURCE_DIR" || -d "$ENV_SOURCE_DIR/.git" ]] || die "$ENV_SOURCE_DIR exists and is not a checkout"
        [[ ! -d "$ENV_SOURCE_DIR/.git" || "$(git -C "$ENV_SOURCE_DIR" rev-parse HEAD)" == "$ENV_SOURCE_COMMIT" ]] \
            || die "$ENV_SOURCE_DIR is not at $ENV_SOURCE_COMMIT" ;;
    git)
        [[ -d "$ENV_SOURCE_DIR/.git" ]] || die "$ENV_SOURCE_PKG source is missing: $ENV_SOURCE_DIR"
        git -C "$ENV_SOURCE_DIR" cat-file -e "$ENV_SOURCE_COMMIT^{commit}" 2>/dev/null \
            || die "$ENV_SOURCE_DIR has no commit $ENV_SOURCE_COMMIT" ;;
    export)
        [[ -d "$ENV_SOURCE_REPO/.git" ]] || die "$ENV_SOURCE_PKG repository is missing: $ENV_SOURCE_REPO"
        git -C "$ENV_SOURCE_REPO" cat-file -e "$ENV_SOURCE_COMMIT^{commit}" 2>/dev/null \
            || die "$ENV_SOURCE_REPO has no commit $ENV_SOURCE_COMMIT"
        [[ ! -e "$ENV_SOURCE_DIR" ]] || die "$ENV_SOURCE_DIR exists but $ENV_NAME has no environment: move it away" ;;
    esac
}

env_source_make() { # the source the package is installed from; the marker is there already
    case "$ENV_SOURCE_KIND" in
    editable)
        if [[ ! -d "$ENV_SOURCE_DIR/.git" ]]; then
            git clone --quiet "$ENV_SOURCE_REPO" "$ENV_SOURCE_DIR" || die "$ENV_NAME: cannot clone $ENV_SOURCE_REPO into $ENV_SOURCE_DIR"
            git -C "$ENV_SOURCE_DIR" checkout --quiet --detach "$ENV_SOURCE_COMMIT" || die "$ENV_NAME: cannot check out $ENV_SOURCE_COMMIT"
            git -C "$ENV_SOURCE_DIR" remote set-url origin "${ENV_SOURCE_ORIGIN:-$ENV_SOURCE_REPO}" || die "$ENV_NAME: cannot set origin"
        fi
        [[ "$(git -C "$ENV_SOURCE_DIR" rev-parse HEAD)" == "$ENV_SOURCE_COMMIT" ]] || die "$ENV_SOURCE_DIR is not at $ENV_SOURCE_COMMIT" ;;
    export)
        mkdir -p "$ENV_SOURCE_DIR" && git -C "$ENV_SOURCE_REPO" archive "$ENV_SOURCE_COMMIT" | tar -x -C "$ENV_SOURCE_DIR" \
            || die "$ENV_NAME: cannot export $ENV_SOURCE_COMMIT of $ENV_SOURCE_REPO into $ENV_SOURCE_DIR" ;;
    esac
}

env_install() {
    local py="$ENV_VENV/bin/python" before stay
    if [[ -x "$py" || -e "$ENV_MARK" || -L "$ENV_MARK" ]]; then
        printf '%s: already there, only checking\n' "$ENV_NAME"
        env_check
        return
    fi
    require_missing_venv
    need uv; need git
    [[ -n "${ENV_SOURCE_PKG:-}" ]] && env_source_validate
    # From here on something is written: the marker comes first and goes only when everything below worked.
    mkdir -p "$ENV_HOME" && (set -o noclobber; : > "$ENV_MARK") || die "$ENV_NAME: cannot create $ENV_MARK; inspect any existing marker before retrying"
    stay="$ENV_NAME: stopped half way; $ENV_MARK stays and nothing made so far is removed"
    [[ -n "${ENV_SOURCE_PKG:-}" ]] && env_source_make
    require_missing_venv
    (unset UV_VENV_CLEAR UV_VENV_ALLOW_EXISTING; uv venv --quiet --python "$ENV_PYTHON" "$ENV_VENV") \
        || die "$ENV_NAME: cannot make the venv. $stay"
    if [[ -n "${ENV_TORCH:-}" ]]; then
        uv pip install --quiet --python "$py" --no-deps --index-url "${ENV_TORCH_INDEX:-$TORCH_CPU_INDEX}" "$ENV_TORCH" \
            || die "$ENV_NAME: cannot install $ENV_TORCH. $stay"
    fi
    grep -v '^#' "$ENV_LOCK" | { if [[ -n "${ENV_TORCH:-}" ]]; then grep -v '^torch=='; else cat; fi; } \
        | uv pip install --quiet --python "$py" --no-deps -r - || die "$ENV_NAME: cannot install the lock. $stay"
    case "${ENV_SOURCE_KIND:-}" in
    editable) uv pip install --quiet --python "$py" --no-deps --editable "$ENV_SOURCE_DIR" || die "$ENV_NAME: cannot install $ENV_SOURCE_PKG. $stay" ;;
    export) uv pip install --quiet --python "$py" --no-deps "$ENV_SOURCE_DIR" || die "$ENV_NAME: cannot install $ENV_SOURCE_PKG. $stay" ;;
    git) uv pip install --quiet --python "$py" --no-deps "$ENV_SOURCE_PKG @ git+file://$ENV_SOURCE_DIR@$ENV_SOURCE_COMMIT" \
            || die "$ENV_NAME: cannot install $ENV_SOURCE_PKG. $stay" ;;
    esac
    if declare -F env_after_install >/dev/null; then env_after_install || die "$ENV_NAME: the step after the install failed. $stay"; fi
    before=$failed failed=0
    ENV_FINALIZING=1 env_check
    if (( failed )); then
        printf '%s: the environment does not check out, so %s stays; look at what FAIL says above\n' "$ENV_NAME" "$ENV_MARK" >&2
        return
    fi
    failed=$before
    rm -f "$ENV_MARK" || bad "$ENV_NAME: cannot clear the install marker $ENV_MARK"
}

require_missing_venv() {
    if [[ -e "$ENV_VENV" || -L "$ENV_VENV" ]]; then
        die "$ENV_NAME: $ENV_VENV already exists; inspect it and move or remove it yourself before installing"
    fi
}

# ------------------------------------------------------------------ copied assets (models, caches, data)
asset_load() {
    ASSET_NAME="$1"
    unset ASSET_ROOT ASSET_NAMES ASSET_FROM ASSET_VERSIONS
    # shellcheck source=/dev/null
    source "$ENV_DIR/$1.sh"
    ASSET_MANIFEST="$LOCK_DIR/$1.sha256"
    [[ -f "$ASSET_MANIFEST" ]] || die "missing manifest $ASSET_MANIFEST"
}

asset_part() { # the manifest lines below one top-level name
    awk -F'\t' -v n="$1/" '/^#/ { next } { if (index($2, n) == 1) print }' "$ASSET_MANIFEST"
}

asset_verify() { # asset_verify ROOT NAME
    local part; part="$(mktemp)"; asset_part "$2" > "$part"
    [[ -s "$part" ]] || { rm -f "$part"; die "the manifest has nothing for $2"; }
    python3 -I -B "$ENV_DIR/envcheck.py" verify "$1" "$part" --exact; local status=$?
    rm -f "$part"
    return $status
}

asset_main() { # asset_main CHECK_ONLY FROM
    local only="$1" from="$2" name present=0
    for name in $ASSET_NAMES; do
        if [[ -e "$ASSET_ROOT/$name" || -L "$ASSET_ROOT/$name" ]]; then
            check "$ASSET_NAME: $name matches the manifest" asset_verify "$ASSET_ROOT" "$name"
            continue
        fi
        if [[ "$only" == yes ]]; then bad "$ASSET_NAME: $name is missing from $ASSET_ROOT"; continue; fi
        [[ -n "$from" ]] || die "$ASSET_NAME: $name is missing; copy it with --from <the directory it lies in now>"
        local source="$from/$ASSET_FROM/$name"
        [[ -e "$source" ]] || die "$ASSET_NAME: $source does not exist"
        check "$ASSET_NAME: source $name matches the manifest" asset_verify "$from/$ASSET_FROM" "$name" || continue
        mkdir -p "$ASSET_ROOT" || die "$ASSET_NAME: cannot write $ASSET_ROOT"
        local staging
        staging="$(mktemp -d "$ASSET_ROOT/.copying.$name.XXXXXX")" || die "$ASSET_NAME: cannot make a staging directory in $ASSET_ROOT"
        cp -a "$source" "$staging/$name" || die "$ASSET_NAME: copying $name failed; what was copied is left in $staging"
        check "$ASSET_NAME: copied $name matches the manifest" asset_verify "$staging" "$name" || continue
        # -n: never replaces, -T: never moves into, an existing target.
        mv -nT "$staging/$name" "$ASSET_ROOT/$name" || die "$ASSET_NAME: cannot publish $name; my copy is in $staging/$name"
        if [[ -e "$staging/$name" || -L "$staging/$name" ]]; then
            die "$ASSET_NAME: $ASSET_ROOT/$name appeared while it was being copied; it is not overwritten. My copy is in $staging/$name"
        fi
        rmdir "$staging"
    done
    if [[ "${ASSET_VERSIONS:-}" == 1 && -d "$ASSET_ROOT" ]]; then
        check "$ASSET_NAME: dataset versions of the four sizes" python3 -I -B "$ENV_DIR/envcheck.py" data-versions "$ASSET_ROOT" "$ASSET_MANIFEST"
    fi
}
