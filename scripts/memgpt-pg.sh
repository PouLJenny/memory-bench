#!/usr/bin/env bash
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/env/common.sh"

name=memory-bench-memgpt-pg
image=pgvector/pgvector:0.8.0-pg17
state_dir="${MEMGPT_HOME:-$MB_ROOT/memgpt}"
secret="$state_dir/pg-secret"
action="${1:-}"
case "$action" in
    up|down|status) ;;
    *) printf 'Usage: %s up|down|status\n' "$0" >&2; exit 2 ;;
esac

check_volume() {
    local label
    label="$(docker inspect --type volume --format '{{index .Labels "app"}}' "$name" 2>/dev/null)" || {
        printf 'Cannot inspect volume %s\n' "$name" >&2
        exit 1
    }
    if [[ "$label" != "$name" ]]; then
        printf 'Refusing volume %s with a different app label\n' "$name" >&2
        exit 1
    fi
}

require_secret() {
    # The initialised data directory only accepts the password it was made with.
    if [[ ! -e "$secret" ]]; then
        if [[ "${1:-}" == container ]]; then
            printf 'Container %s still uses the original password file at %s. Restore the old file at that path (mode 0600).\n' "$name" "$secret" >&2
        else
            printf 'Volume %s already exists but %s is missing. Restore that password file; a new one would not match the initialized database. Use the data root that holds the old memgpt/pg-secret (MEMORY_BENCH_HOME=<that root>, or MEMGPT_HOME=<its memgpt directory>), or copy the old file to %s (mode 0600). Nothing was changed.\n' \
                "$name" "$secret" "$secret" >&2
        fi
        exit 1
    fi
    if [[ ! -s "$secret" || -L "$secret" || "$(stat -c %a -- "$secret")" != 600 ]]; then
        printf 'The local PostgreSQL secret file must be nonempty and have mode 0600\n' >&2
        exit 1
    fi
}

if info="$(docker inspect --type container --format '{{index .Config.Labels "app"}} {{.State.Running}}' "$name" 2>/dev/null)"; then
    read -r label running <<< "$info"
    if [[ "$label" != "$name" ]]; then
        printf 'Refusing container %s with a different app label\n' "$name" >&2
        exit 1
    fi
    mounts="$(docker inspect --type container --format '{{range .Mounts}}{{if and (eq .Type "bind") (eq .Destination "/run/secrets/memgpt-pg")}}{{println "secret" .Source}}{{else}}{{println .Type .Name .Destination}}{{end}}{{end}}' "$name")"
    mount="$(awk '$NF == "/var/lib/postgresql/data"' <<< "$mounts")"
    if [[ "$mount" != "volume $name /var/lib/postgresql/data" ]]; then
        printf 'Container %s must mount volume %s at /var/lib/postgresql/data\n' "$name" "$name" >&2
        exit 1
    fi
    check_volume
    if [[ "$action" == up ]]; then
        secret_mount="$(sed -n 's/^secret //p' <<< "$mounts")"
        secret="${secret_mount:-$secret}"
        require_secret container
    fi
    case "$action:$running" in
        up:true|down:false) ;;
        up:false) docker start "$name" ;;
        down:true) docker stop "$name" ;;
        status:*) printf '%s running=%s\n' "$name" "$running" ;;
        *) exit 1 ;;
    esac
elif ! docker version --format '{{.Server.Version}}' >/dev/null 2>&1; then
    printf 'Docker is unavailable; cannot %s %s\n' "$action" "$name" >&2
    exit 1
elif [[ "$action" == up ]]; then
    if docker inspect --type volume --format '{{.Name}}' "$name" >/dev/null 2>&1; then
        check_volume
        require_secret
    else
        docker volume create --label "app=$name" "$name" >/dev/null
        check_volume
    fi
    if [[ ! -e "$secret" ]]; then
        mkdir -p -- "$state_dir"
        (umask 077; set -o noclobber; openssl rand -hex 32 > "$secret")
    fi
    if [[ ! -s "$secret" || -L "$secret" || "$(stat -c %a -- "$secret")" != 600 ]]; then
        printf 'The local PostgreSQL secret file must be nonempty and have mode 0600\n' >&2
        exit 1
    fi
    docker run -d --pull never --name "$name" --label "app=$name" \
        -p 127.0.0.1:25435:5432 \
        --mount "type=volume,source=$name,target=/var/lib/postgresql/data" \
        --mount "type=bind,source=$secret,target=/run/secrets/memgpt-pg,readonly" \
        -e POSTGRES_USER=memgpt -e POSTGRES_DB=postgres \
        -e POSTGRES_PASSWORD_FILE=/run/secrets/memgpt-pg "$image"
elif [[ "$action" == status ]]; then
    printf '%s is missing\n' "$name" >&2
    exit 1
else
    printf '%s is missing; nothing to stop\n' "$name" >&2
fi
