"""Back up or restore one cache database. Use the MemGPT interpreter."""

import argparse
from contextlib import closing
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from psycopg2 import connect, sql

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from third_party.memgpt.backend import DB_NAME, pg_settings
from memory_bench.storage import atomic_json


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_new(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream)


def run_client(args, env):
    result = subprocess.run(args, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if result.returncode:
        message = result.stderr.strip()
        if secret := env["PGPASSWORD"]:
            message = message.replace(secret, "[redacted]")
        raise SystemExit(f"{args[0]} exited {result.returncode}\n{message}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["backup", "restore"])
    parser.add_argument("store", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("dump", type=Path)
    args = parser.parse_args()
    receipt = json.loads(args.receipt.read_text())
    database = receipt["database"]
    if not DB_NAME.fullmatch(database):
        parser.error("invalid MemGPT database name")
    dsn = pg_settings()
    env = {"PATH": os.defpath, "LANG": "C.UTF-8", "PGHOST": "127.0.0.1", "PGPORT": dsn["port"],
           "PGDATABASE": database, "PGPASSFILE": "/dev/null", "PGCONNECT_TIMEOUT": "5"}
    if "user" in dsn:
        env["PGUSER"] = dsn["user"]
    env["PGPASSWORD"] = os.environ.get("MEMGPT_PG_SECRET", "")
    if "sslmode" in dsn:
        env["PGSSLMODE"] = dsn["sslmode"]
    marker = args.store / f"{database}.json"
    integrity = args.dump.with_suffix(args.dump.suffix + ".json")
    if args.action == "backup":
        state = json.loads(marker.read_text())
        if state.get("database") != database or state.get("temporary") is not False or state.get("sealed") is not True:
            parser.error("database is not a sealed cache database")
        if args.dump.exists() or integrity.exists():
            parser.error("backup destination already exists")
        with tempfile.NamedTemporaryFile(dir=args.dump.parent) as staged:
            run_client(["pg_dump", "--format=custom", "--file", staged.name], env)
            sha = checksum(Path(staged.name))
            os.link(staged.name, args.dump)
            write_new(integrity, {"sha256": sha, "state_fingerprint": receipt["state_fingerprint"]})
    else:
        # Recovery keeps the handle from the receipt and requires that it be absent in the destination.
        expected = {"sha256": checksum(args.dump), "state_fingerprint": receipt["state_fingerprint"]}
        if json.loads(integrity.read_text()) != expected:
            parser.error("backup fingerprint mismatch")
        args.store.mkdir(parents=True, exist_ok=True)
        if marker.exists():
            parser.error("use a fresh storage directory for recovery")
        with (args.store / ".memgpt.lock").open("a") as lease, closing(
            connect(**dsn, connect_timeout=5, passfile="/dev/null", password=env["PGPASSWORD"])
        ) as connection:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            connection.autocommit = True
            with connection.cursor() as cursor:
                cursor.execute("SELECT 1 FROM pg_database WHERE datname = %s", (database,))
                if marker.exists() or cursor.fetchone():
                    parser.error("restore database already exists")
                pending = {"database": database, "temporary": False, "sealed": False, "managed": True}
                atomic_json(marker, pending)
                cursor.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(database)))
                try:
                    run_client(["pg_restore", "--exit-on-error", "--single-transaction", "--no-owner",
                                "--dbname", database, str(args.dump)], env)
                    # The supplied receipt may live outside this cache and already owns the restored database.
                    atomic_json(marker, {**pending, "sealed": True, "managed": False})
                except BaseException:
                    cursor.execute(sql.SQL("DROP DATABASE {}").format(sql.Identifier(database)))
                    marker.unlink(missing_ok=True)
                    raise


if __name__ == "__main__":
    main()
