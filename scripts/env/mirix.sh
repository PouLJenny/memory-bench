# mirix (memory_bench/methods/mirix.py): the worker's SDK from MIRIX df4dacd, and the upstream evals/ of that commit.
ENV_PYTHON=3.11.14
ENV_TORCH="torch==2.15.0+cpu"
ENV_SOURCE_PKG=mirix
ENV_SOURCE_KIND=export  # as the BEAM setup did: installed from an export, not a checkout (a checkout adds docs/docker files as package data)
ENV_SOURCE_REPO="${MIRIX_SOURCE_DIR:-$HOME/workspace/src/MIRIX}"
ENV_SOURCE_DIR="$MB_ROOT/mirix/source"
ENV_SOURCE_COMMIT=df4dacd7f8f5f27404da806c9aadbb5bd3514454

env_after_install() { # evals/ beside the venv: memory_bench.methods.mirix imports the upstream evaluation code from there
    local evals="$ENV_HOME/evals" staging
    [[ ! -e "$evals" ]] || { echo "mirix: $evals exists; move it away" >&2; return 1; }
    staging="$(mktemp -d "$ENV_HOME/.evals.copying.XXXXXX")" || return 1
    git -C "$ENV_SOURCE_REPO" archive "$ENV_SOURCE_COMMIT" evals | tar -x -C "$staging" || return 1
    mv -T "$staging/evals" "$evals" && rmdir "$staging"
}

env_extra_check() {
    check "mirix: evals/ is the evals/ of ${ENV_SOURCE_COMMIT:0:7}" \
        python3 -I -B "$ENV_DIR/envcheck.py" tree "$ENV_SOURCE_REPO" "$ENV_SOURCE_COMMIT" evals "$ENV_HOME/evals"
    check "mirix: the SDK's mirix/client is that of ${ENV_SOURCE_COMMIT:0:7}" \
        python3 -I -B "$ENV_DIR/envcheck.py" client "$ENV_VENV/bin/python" mirix "$ENV_SOURCE_REPO" "$ENV_SOURCE_COMMIT" mirix/client
}
