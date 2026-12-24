#!/usr/bin/env bash
# The Neo4j service of the zep method (docs/spec-zep.md): its own container, port and data volume.
#
#   scripts/zep-neo4j.sh up                     start it (or find it running) and wait until it answers
#   scripts/zep-neo4j.sh down                   remove the container; the data volume stays
#   scripts/zep-neo4j.sh status                 say what is there; changes nothing
#   scripts/zep-neo4j.sh backup FILE            stop, dump the database to the new FILE (0600), start again
#   scripts/zep-neo4j.sh load FILE --overwrite  stop, REPLACE the database by the dump, start again
#
# The password is made on the first start and kept in <data root>/zep/neo4j-secret (0600). Neo4j takes
# it over only when the volume is new: keep the file as long as the volume. No command deletes the volume.
# Container and volume carry the label app=memory-bench-zep. Of the same name without it they are somebody else's: no
# command changes them or tells them the password.
# Environment: ZEP_NEO4J_READY_TIMEOUT (seconds, default 180).
set -euo pipefail

name=memory-bench-zep-neo4j
label=memory-bench-zep
image=neo4j@sha256:0bf0ec1c55ca60ea3841fe33615921909b3dd355cd77c1f37ef121fb7192cc88 # neo4j:5.26, community 5.26.34
port=17687
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/env/common.sh"
secret_file="$MB_ROOT/zep/neo4j-secret"
ready_timeout="${ZEP_NEO4J_READY_TIMEOUT:-180}"

die() {
    echo "zep-neo4j: $*" >&2
    exit 1
}

# Without this, a docker that does not answer would look like a container that is not there.
need_docker() { docker version >/dev/null 2>&1 || die "docker does not answer"; }

# What one look at the container told: its id (empty: there is none), whether it runs, what is at /data, its label.
# Every later command goes to that id: by the name it could reach another container.
cid=
state=
mounts=
found_label=
look_format='{{.Id}}|{{.State.Running}}|{{range .Mounts}}{{if eq .Destination "/data"}}{{.Type}} {{.Name}}{{end}}{{end}}|{{index .Config.Labels "app"}}'

# Only docker saying that there is no such container means there is none; any other failure stops the command.
# Never call this in $( ): die would leave only that shell.
look() {
    local out status=0 errors
    errors="$(mktemp)"
    out="$(docker container inspect --format "$look_format" "$name" 2>"$errors")" || status=$?
    local said
    said="$(<"$errors")"
    rm -f -- "$errors"
    cid=
    if ((status)); then
        [[ "${said,,}" == *"no such container"* ]] || die "cannot look at container $name: $said"
        return 0
    fi
    cid="${out%%|*}"
    out="${out#*|}"
    state="${out%%|*}"
    out="${out#*|}"
    mounts="${out%%|*}"
    found_label="${out#*|}"
    [[ -n "$cid" ]] || die "docker gave no id for container $name"
}

exists() { [[ -n "$cid" ]]; }
running() { [[ "$state" == true ]]; }
volume_exists() { docker volume inspect --format '{{.Name}}' "$name" >/dev/null 2>&1; }

# Every command asks this first.
only_ours() {
    look
    if exists; then
        [[ "$found_label" == "$label" ]] || die "container $name does not carry the label app=$label; leaving it alone"
    fi
}

our_volume() {
    local found
    found="$(docker volume inspect --format '{{index .Labels "app"}}' "$name" 2>/dev/null)" || die "no volume $name"
    [[ "$found" == "$label" ]] || die "volume $name does not carry the label app=$label; leaving it alone"
}

# Every command that starts the database or reads or writes its files asks this as well: the volume is ours, and it is
# the one the container really uses.
only_our_data() {
    if exists; then
        our_volume
        [[ "$mounts" == "volume $name" ]] ||
            die "container $name keeps its data in '${mounts:-nothing}', not in the volume $name; leaving it alone"
    elif volume_exists; then
        our_volume
    fi
}

need_image() { docker image inspect "$image" >/dev/null 2>&1 || die "image $image is not on this machine"; }

# A database that is already there only opens with the password it was made with; a new one would wait for a timeout.
# Looks at the state only.
require_password_of_existing_database() {
    [[ -s "$secret_file" ]] && return 0
    if exists || volume_exists; then
        die "the database ($name) is already there, but $secret_file is not (the data root is $MB_ROOT). A new password would not open it. Use the data root that holds the old zep/neo4j-secret (MEMORY_BENCH_HOME=<that root>) or copy the old file to $secret_file (mode 0600). Nothing was changed."
    fi
}

read_secret() {
    require_password_of_existing_database
    [[ -s "$secret_file" ]] || die "no password in $secret_file; run: $0 up"
    NEO4J_PASSWORD="$(<"$secret_file")"
    export NEO4J_USERNAME=neo4j NEO4J_PASSWORD
}

make_secret() {
    [[ -s "$secret_file" ]] && return
    (umask 077 && mkdir -p "$(dirname "$secret_file")" && openssl rand -hex 24 >"$secret_file")
}

# The password travels in the environment, never in an argument: arguments are visible to every user.
answers() {
    docker exec -e NEO4J_USERNAME -e NEO4J_PASSWORD "$cid" cypher-shell "RETURN 1" >/dev/null 2>&1
}

still_running() {
    local out
    out="$(docker container inspect --format '{{.State.Running}}' "$cid")" || die "cannot look at container $name"
    [[ "$out" == true ]]
}

wait_ready() {
    local deadline=$((SECONDS + ready_timeout))
    until answers; do
        still_running || die "the container stopped; see: docker logs $name"
        ((SECONDS < deadline)) || die "not ready after ${ready_timeout}s; see: docker logs $name"
        sleep 1
    done
}

# Each step says itself when it failed: a backup calls this where set -e does not work.
start() {
    if ! exists; then
        volume_exists || docker volume create --label "app=$label" "$name" >/dev/null || die "cannot make the volume $name"
        our_volume # docker says nothing when somebody else has just made one of this name
        cid="$(NEO4J_AUTH="neo4j/$NEO4J_PASSWORD" docker run -d --pull=never --name "$name" --label "app=$label" \
            -p "127.0.0.1:$port:7687" -v "$name:/data" -e NEO4J_AUTH "$image")" || die "cannot run the container $name"
    elif ! running; then
        docker start "$cid" >/dev/null || die "cannot start the container $name"
    fi
    state=true
    wait_ready
}

# neo4j-admin works on a stopped database. As the image's own user, so that the files stay readable for the server;
# without the image's start script, so that nothing but the dump is written to standard output.
admin() {
    docker run --rm -i --pull=never --label "app=$label" --user neo4j --entrypoint neo4j-admin -v "$name:/data" \
        "$image" database "$@"
}

cmd_up() {
    need_image
    only_ours
    only_our_data
    require_password_of_existing_database
    make_secret
    read_secret
    start
    echo "ready at bolt://127.0.0.1:$port"
    printf 'before a run: export ZEP_NEO4J_SECRET="$(cat %q)"\n' "$secret_file"
}

cmd_down() {
    only_ours
    if exists; then
        if running; then docker stop --time 120 "$cid" >/dev/null; fi
        docker rm "$cid" >/dev/null
    fi
    echo "stopped; the data stays in the volume $name"
}

cmd_status() {
    only_ours
    if ! exists; then
        echo "no container $name"
    elif ! running; then
        echo "container $name is stopped"
    elif [[ -s "$secret_file" ]] && read_secret && answers; then
        echo "ready at bolt://127.0.0.1:$port"
    else
        echo "container $name runs but does not answer"
    fi
}

ready_for_admin() {
    need_image
    only_ours
    exists || die "no container $name; run: $0 up"
    only_our_data
    read_secret
}

stop_service() {
    if running; then docker stop --time 120 "$cid" >/dev/null; fi
    state=false
}

part= # the unfinished backup of this run
trap '[[ -z "$part" ]] || rm -f -- "$part"' EXIT

cmd_backup() {
    local file="${1:-}"
    [[ -n "$file" ]] || die "usage: $0 backup FILE"
    [[ ! -e "$file" && ! -L "$file" ]] || die "$file exists; choose another name"
    [[ -d "$(dirname -- "$file")" ]] || die "no directory $(dirname -- "$file")"
    ready_for_admin
    part="$(mktemp -- "$(dirname -- "$file")/.zep-backup.XXXXXXXXXX")" || die "cannot write beside $file"
    stop_service
    if ! admin dump neo4j --to-stdout >"$part" || [[ ! -s "$part" ]]; then
        start
        die "the dump failed; the service runs again"
    fi
    # The finished dump gets its name before the service is started again: a failed start must not cost the backup.
    # A link, unlike a move, never replaces a file that has appeared in the meantime.
    # Whatever stops the publishing, the finished dump stays where it is and is named: it cost a whole stop of the service.
    local failed=
    if ! ln -T -- "$part" "$file"; then
        if [[ -e "$file" || -L "$file" ]]; then
            failed="$file has appeared meanwhile and is left as it is; the finished backup is kept as $part"
        else
            failed="cannot link $file; the finished backup is $part"
        fi
        part=
    fi
    if ! (start); then
        die "the service did not start again; ${failed:-the backup is saved to $file}"
    fi
    [[ -z "$failed" ]] || die "$failed"
    echo "saved to $file"
}

cmd_load() {
    local file="${1:-}"
    [[ -s "$file" ]] || die "usage: $0 load FILE --overwrite (no dump in '$file')"
    [[ "${2:-}" == --overwrite ]] || die "this replaces every memory in the volume $name; add --overwrite to do it"
    ready_for_admin
    stop_service
    if ! admin load neo4j --from-stdin --overwrite-destination=true <"$file"; then
        die "the load failed; the database may be incomplete and the service is left stopped"
    fi
    start
    echo "loaded $file"
}

command="${1:-}"
shift || true
case "$command" in up | down | status | backup | load) need_docker ;; esac
case "$command" in
    up) cmd_up ;;
    down) cmd_down ;;
    status) cmd_status ;;
    backup) cmd_backup "$@" ;;
    load) cmd_load "$@" ;;
    *) die "usage: $0 up|down|status|backup FILE|load FILE --overwrite" ;;
esac
