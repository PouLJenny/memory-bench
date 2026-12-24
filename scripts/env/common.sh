# Sourced by the setup and service scripts: the one place a shell script learns where this machine keeps what the
# methods run on. Same layout as memory_bench/paths.py; MEMORY_BENCH_HOME moves all of it.
mb_absolute() { # ~, ~/x and ~user/x expanded, a relative path made absolute; lexical, symbolic links are kept (as paths.py)
    local path="$1" user home
    case "$path" in
    "~"|"~/"*) path="$HOME${path#\~}" ;;
    "~"*)
        user="${path%%/*}"; user="${user#\~}"
        home="$(getent passwd "$user" 2>/dev/null | cut -d: -f6)"
        [[ -z "$home" ]] || path="$home${path#\~"$user"}" ;;
    esac
    [[ "$path" == /* ]] || path="$(pwd -P)/$path"
    realpath -m -s -- "$path"
}
MB_ROOT="$(mb_absolute "${MEMORY_BENCH_HOME:-$HOME/.local/share/memory-bench}")"
MB_MODELS="$MB_ROOT/models/BAAI"
MB_BEAM_DATA="$HOME/.cache/memeval-data/beam"
MB_SRC_BEAM="$HOME/.cache/memeval-data/src-beam"
