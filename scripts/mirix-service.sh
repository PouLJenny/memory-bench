#!/usr/bin/env bash
# Keep the memory-bench MIRIX service (image from scripts/mirix-setup.sh + Postgres) running.
# The adapter only connects: it reads $MB_MIRIX_HOME/service.json and $MB_MIRIX_HOME/api-key.
#   up                start (or keep) the service, provision a client API key, write service.json
#   down              stop the containers; the data in $MB_MIRIX_HOME/pgdata stays
#   status            show containers and API health
#   backup            pg_dump -Fc into $MB_MIRIX_HOME/backups/
#   restore-db FILE   replace the database with a dump made by backup (API stopped meanwhile): the dump is
#                     read through first, then restored in one transaction that stops at the first error,
#                     so a broken dump leaves the database as it was
#   check-restore     test restore-db's all-or-nothing behaviour on a scratch database in the same Postgres
#                     (dumps the live one, restores it and a truncated copy there; never writes the live one)
# Before up, down, backup, restore-db and check-restore it checks that the containers of project mb-mirix
# belong to this MB_MIRIX_HOME (label org.memory-bench.mirix.home, Postgres data mounted from its pgdata)
# and stops otherwise. MB_MIRIX_ADOPT=1 accepts containers without the label whose Postgres data is this
# home's (containers started before the label existed); a label naming another home is never accepted.
# Every cache_dir receipt refers to users in this database: copying a cache_dir without the
# database (or a backup of it) cannot restore those memories.
# Secrets live in 0600 files and travel only through curl --config, never argv or output.
set -euo pipefail
export LC_ALL=C

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
patch_dir="$script_dir/../third_party/mirix"
source_dir="${MIRIX_SOURCE_DIR:-$HOME/.local/share/memory-bench/upstreams/MIRIX}"
commit=df4dacd7f8f5f27404da806c9aadbb5bd3514454
source "$script_dir/env/common.sh"
export MB_MIRIX_HOME="${MB_MIRIX_HOME:-$MB_ROOT/mirix}"
export MIRIX_API_PORT="${MIRIX_API_PORT:-28531}"
export MIRIX_PG_PORT="${MIRIX_PG_PORT:-28532}"
MB_MIRIX_HOME=$(realpath -m -- "$MB_MIRIX_HOME")
home_dir="$MB_MIRIX_HOME"
url="http://127.0.0.1:$MIRIX_API_PORT"
key_file="$home_dir/api-key"
dashboard_email="memory-bench-mirix@example.com"
compose=(docker compose -p mb-mirix --project-directory "$script_dir" -f "$script_dir/mirix-compose.yml")
scratch=

die() { printf 'mirix-service: %s\n' "$*" >&2; exit 1; }

# The containers of project mb-mirix must be this home's: refuse to act on another setup's service.
check_containers() {
    local ids
    ids=$(docker ps -a -q --filter "label=com.docker.compose.project=mb-mirix") \
        || die "cannot list docker containers"
    [[ -n "$ids" ]] || return 0
    # shellcheck disable=SC2086
    docker inspect $ids | python3 -I -c '
import json, os, sys
home = os.path.realpath(sys.argv[1])
adopt = sys.argv[2] == "1"
problems = []
for c in json.load(sys.stdin):
    labels = (c.get("Config") or {}).get("Labels") or {}
    name = (c.get("Name") or c.get("Id") or "?").lstrip("/")
    service = labels.get("com.docker.compose.service")
    label = labels.get("org.memory-bench.mirix.home")
    if label is None:
        if not adopt:
            problems.append(f"{name} has no org.memory-bench.mirix.home label (home unknown; MB_MIRIX_ADOPT=1 accepts "
                            "it when its Postgres data is this home'"'"'s)")
    elif os.path.realpath(label) != home:
        problems.append(f"{name} belongs to home {label}")
    if service == "postgres":
        data = [m.get("Source") for m in c.get("Mounts") or [] if m.get("Destination") == "/var/lib/postgresql/data"]
        if not data or os.path.realpath(data[0]) != os.path.join(home, "pgdata"):
            problems.append(f"{name} has its data in {data[0] if data else None}, not in {home}/pgdata")
if problems:
    print("containers of project mb-mirix are not this home'"'"'s (" + home + "): " + "; ".join(problems), file=sys.stderr)
    sys.exit(1)
' "$home_dir" "${MB_MIRIX_ADOPT:-0}" || die "refusing to act on them (another MB_MIRIX_HOME runs project mb-mirix?)"
}

image_name() {
    shopt -s nullglob
    local patches=("$patch_dir"/*.patch)
    (( ${#patches[@]} > 0 )) || die "no patches in $patch_dir"
    local hash
    hash=$(cat -- "${patches[@]}" | sha256sum | cut -c1-12)  # the glob is in name order (LC_ALL=C)
    printf 'mb-mirix-api:%s-%s' "${commit:0:7}" "$hash"
}

load_secret() {
    local name="$1" path="$home_dir/$2"
    if [[ ! -s "$path" ]]; then
        local temp
        temp=$(mktemp "$path.XXXXXX")
        openssl rand -hex 32 > "$temp"
        chmod 600 "$temp"
        mv "$temp" "$path"
    fi
    chmod 600 "$path"
    printf -v "$name" '%s' "$(<"$path")"
    export "$name"
}

prepare() {
    umask 077
    mkdir -p "$home_dir" "$home_dir/pgdata" "$home_dir/backups"
    exec 9>"$home_dir/service.lock"
    flock 9
    check_containers
    load_secret MIRIX_PG_PASSWORD pg-password
    load_secret MIRIX_JWT_SECRET_KEY jwt-secret
    MB_MIRIX_IMAGE=$(image_name)
    export MB_MIRIX_IMAGE
    docker image inspect "$MB_MIRIX_IMAGE" >/dev/null 2>&1 \
        || die "image $MB_MIRIX_IMAGE missing; run scripts/mirix-setup.sh first"
    if [[ ! -s "$home_dir/init.sql" ]]; then
        git -C "$source_dir" show "$commit:init.sql" > "$home_dir/init.sql"
    fi
    chmod a+r "$home_dir/init.sql"  # read by the postgres container user
    # restore-db runs prepare a second time (through up): one directory, removed by the trap.
    [[ -n "$scratch" ]] || scratch=$(mktemp -d "$home_dir/scratch.XXXXXX")
    trap '[[ -z "$scratch" ]] || rm -rf "$scratch"' EXIT
}

# http METHOD PATH OUT: extra curl config lines (headers, body) come from stdin; prints the status.
http() {
    local method="$1" path="$2" out="$3" cfg="$scratch/curl.cfg" code rc=0
    : > "$cfg"
    cat >> "$cfg"
    code=$(curl --noproxy '*' --silent --show-error --max-time 30 --config "$cfg" \
        --request "$method" --output "$out" --write-out '%{http_code}' "$url$path" 2>/dev/null) || rc=$?
    rm -f "$cfg"
    [[ $rc -eq 0 && "$code" =~ ^[0-9]{3}$ ]] || code=000
    printf '%s' "$code"
}

json_get() {
    python3 -I -c 'import json,sys
v = json.load(open(sys.argv[1]))
for part in sys.argv[2].split("."):
    v = v[part]
print(v)' "$1" "$2" 2>/dev/null
}

store_key() {
    local temp
    temp=$(mktemp "$key_file.XXXXXX")
    printf '%s\n' "$1" > "$temp"
    chmod 600 "$temp"
    mv "$temp" "$key_file"
}

key_valid() {
    local key status
    [[ -s "$key_file" ]] || return 1
    chmod 600 "$key_file"
    key=$(<"$key_file")
    key="${key//[[:space:]]/}"
    [[ -n "$key" && "$key" != *[\"\\]* ]] || return 1
    status=$(printf 'header = "X-API-Key: %s"\n' "$key" | http GET /agents "$scratch/agents.json")
    case "$status" in
        2??) return 0 ;;
        401|403) return 1 ;;
        *) die "checking the stored API key failed (HTTP $status); not issuing a new key" ;;
    esac
}

provision_key() {
    local password status token client_id key body="$scratch/body.json"
    key_valid && return 0
    load_secret password dashboard-password
    printf '{"email": "%s", "password": "%s"}' "$dashboard_email" "$password" > "$body"
    status=$(printf 'header = "Content-Type: application/json"\ndata-binary = "@%s"\n' "$body" \
        | http POST /admin/auth/login "$scratch/auth.json")
    if [[ "$status" == 404 ]]; then
        printf '{"email": "%s", "password": "%s", "name": "memory-bench"}' "$dashboard_email" "$password" > "$body"
        status=$(printf 'header = "Content-Type: application/json"\ndata-binary = "@%s"\n' "$body" \
            | http POST /admin/auth/register "$scratch/auth.json")
        [[ "$status" == 2* ]] || die "dashboard registration failed (HTTP $status)"
    elif [[ "$status" != 2* ]]; then
        die "dashboard login failed (HTTP $status)"
    fi
    token=$(json_get "$scratch/auth.json" access_token) && client_id=$(json_get "$scratch/auth.json" client.id) \
        || die "unexpected dashboard auth response"
    printf '{"name": "memory-bench", "permission": "all"}' > "$body"
    status=$(printf 'header = "Authorization: Bearer %s"\nheader = "Content-Type: application/json"\ndata-binary = "@%s"\n' \
        "$token" "$body" | http POST "/clients/$client_id/api-keys" "$scratch/key.json")
    [[ "$status" == 2* ]] || die "creating the client API key failed (HTTP $status)"
    key=$(json_get "$scratch/key.json" api_key) && [[ -n "$key" ]] || die "unexpected API key response"
    store_key "$key"
    rm -f "$scratch"/*.json
}

# service.json tells the adapter where the API is and which commit + patches the image holds.
write_service_json() {
    local labels temp versions
    labels=$(docker image inspect --format '{{index .Config.Labels "org.memory-bench.mirix.commit"}}|{{index .Config.Labels "org.memory-bench.mirix.patches"}}|{{index .Config.Labels "org.memory-bench.mirix.patch_digest"}}|{{index .Config.Labels "org.memory-bench.mirix.version"}}' "$MB_MIRIX_IMAGE")
    versions=$("${compose[@]}" exec -T postgres psql -U mirix -d mirix -At -v ON_ERROR_STOP=1 -c \
        "SELECT current_setting('server_version'), coalesce((SELECT extversion FROM pg_extension WHERE extname = 'vector'), '')" 2>/dev/null) || versions=
    temp=$(mktemp "$home_dir/service.json.XXXXXX")
    python3 -I - "$url" "$labels" "$versions" "$MIRIX_PG_PORT" > "$temp" <<'PYTHON'
import json, sys
url, labels, versions, port = sys.argv[1:]
commit, patches, digest, version = (labels.split("|") + [""] * 4)[:4]
postgres, vector = (versions.split("|") + [""])[:2]
print(json.dumps({"api_url": url, "commit": commit, "patches": sorted(patches.split(",")),
                  "patch_digest": digest, "version": version, "postgres_port": int(port),
                  "postgres_version": (postgres.split() or [None])[0], "pgvector_version": vector or None}))
PYTHON
    chmod 600 "$temp"
    mv "$temp" "$home_dir/service.json"
}

api_ready() { curl --noproxy '*' --fail --silent --max-time 5 "$url/health" >/dev/null 2>&1; }

cmd_up() {
    prepare
    "${compose[@]}" up --wait --wait-timeout "${MB_MIRIX_READY_TIMEOUT:-180}" \
        || die "services did not become ready; inspect: docker compose -p mb-mirix logs"
    api_ready || die "API health check failed at $url/health"
    provision_key
    write_service_json
    printf 'mirix-service: ready at %s (image %s, home %s)\n' "$url" "$MB_MIRIX_IMAGE" "$home_dir"
}

cmd_backup() {
    prepare
    local out="$home_dir/backups/mirix-$(date -u +%Y%m%dT%H%M%SZ).dump"
    "${compose[@]}" exec -T postgres pg_dump -U mirix -d mirix -Fc > "$out.part"
    mv "$out.part" "$out"
    printf 'mirix-service: backup %s\n' "$out"
}

# readable DUMP: the whole archive lists (a truncated or foreign file fails here, before anything stops).
dump_readable() {
    "${compose[@]}" exec -T postgres pg_restore -l < "$1" > /dev/null
}

# restore_into DB DUMP: one transaction, stopped at the first error; on failure DB is as it was.
restore_into() {
    "${compose[@]}" exec -T postgres pg_restore -U mirix -d "$1" --clean --if-exists --no-owner \
        --single-transaction --exit-on-error < "$2"
}

cmd_restore_db() {
    local dump="${1:-}"
    [[ -s "$dump" ]] || die "usage: $0 restore-db FILE (a dump made by backup)"
    prepare
    dump_readable "$dump" || die "$dump is not a readable pg_dump archive; nothing was changed"
    "${compose[@]}" stop api
    if ! restore_into mirix "$dump"; then
        printf 'mirix-service: restoring %s failed; the transaction was rolled back, the database is unchanged\n' \
            "$dump" >&2
        cmd_up
        exit 1
    fi
    cmd_up
}

# Row count of every table of DB, one line (compares a database before and after a failed restore).
table_counts() {
    "${compose[@]}" exec -T postgres psql -U mirix -d "$1" -At -v ON_ERROR_STOP=1 -c \
        "select coalesce(string_agg(table_name || '=' || (xpath('/row/c/text()', query_to_xml(format('select count(*) as c from %I.%I', table_schema, table_name), false, true, '')))[1]::text, ',' order by table_name), '') from information_schema.tables where table_schema = 'public' and table_type = 'BASE TABLE'"
}

finish_restore_check() {
    local status=$?
    psql_admin "drop database $1" >/dev/null || status=1
    rm -rf "$scratch" || status=1
    exit "$status"
}

cmd_check_restore() {
    prepare
    local db live="$scratch/live.dump" broken="$scratch/broken.dump" before after size
    psql_admin() { "${compose[@]}" exec -T postgres psql -U mirix -d postgres -v ON_ERROR_STOP=1 -q -c "$1"; }
    "${compose[@]}" exec -T postgres pg_dump -U mirix -d mirix -Fc > "$live"
    db="mb_restore_check_$(openssl rand -hex 12)"
    psql_admin "create database $db"
    trap "finish_restore_check '$db'" EXIT
    restore_into "$db" "$live" || die "check-restore: restoring a fresh dump of the live database failed"
    before=$(table_counts "$db")
    [[ "$before" == "$(table_counts mirix)" ]] || die "check-restore: the restored copy differs from the live database"
    size=$(stat -c %s "$live")
    head -c $((size * 2 / 3)) "$live" > "$broken"
    if restore_into "$db" "$broken" 2>/dev/null; then
        die "check-restore: a truncated dump restored without an error"
    fi
    after=$(table_counts "$db")
    [[ "$before" == "$after" ]] || die "check-restore: the failed restore changed the database ($before -> $after)"
    printf 'garbage' > "$broken"
    if dump_readable "$broken" 2>/dev/null; then die "check-restore: a garbage file passed the dump check"; fi
    printf 'mirix-service: check-restore ok (%s tables; a truncated dump failed and left them unchanged; a garbage file is refused before anything stops)\n' \
        "$(tr ',' '\n' <<< "$before" | grep -c .)"
}

case "${1:-}" in
    up) cmd_up ;;
    down) mkdir -p "$home_dir"; check_containers
        MB_MIRIX_IMAGE=$(image_name) MIRIX_PG_PASSWORD=unused MIRIX_JWT_SECRET_KEY=unused \
        "${compose[@]}" down --remove-orphans ;;
    status)
        MB_MIRIX_IMAGE=$(image_name) MIRIX_PG_PASSWORD=unused MIRIX_JWT_SECRET_KEY=unused "${compose[@]}" ps -a
        if api_ready; then echo "API ready at $url"; else echo "API unavailable at $url"; fi ;;
    backup) cmd_backup ;;
    restore-db) shift; cmd_restore_db "$@" ;;
    check-restore) cmd_check_restore ;;
    *) die "usage: $0 up|down|status|backup|restore-db FILE|check-restore" ;;
esac
