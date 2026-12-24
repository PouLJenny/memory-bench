"""`memory-bench source-lookup-check`: does a source lookup keep its promises on a real store? (docs/spec-hm1-metrics.md)

The store is copied, the copy is made to use its own files, and only after the opened databases have named paths
inside the copy is anything recalled: evidence, lookup, evidence again. No LLM can be reached: the roles point at a
local server that refuses and counts. The original is read, never opened. Exit codes: 0 passed, 1 a promise is broken,
2 nothing could be said."""

from contextlib import contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import import_module
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
RESERVE = 512 * 1024 * 1024  # free space to leave for what opening a database writes (logs, WAL)
STATE_ROUNDS = 10
PROTOCOL = ("source_lookup", "relocate_store", "planned_locations", "store_locations", "store_state")


class CannotCheck(Exception):
    """Exit code 2: the message holds no text from the memory."""


# ---------------------------------------------------------------- the command
def add_parser(commands, benchmarks):
    parser = commands.add_parser(
        "source-lookup-check", help="try the source lookup of a method on a copy of a store that a run has built")
    parser.add_argument("--benchmark", choices=benchmarks, required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--method_config", type=json.loads, default={}, help="as in the run that built the store")
    parser.add_argument("--llm_config", required=True, help="as in the run that built the store; no model is called")
    parser.add_argument("--data")
    parser.add_argument("--cache_dir", default=str(Path.home() / ".cache/memory-bench"))
    parser.add_argument("--chats", nargs="+", metavar="ID", help="default: the first conversation with a finished store")
    parser.add_argument("--questions", type=int, default=3, help="questions per conversation (default: 3)")
    parser.add_argument("--timeout", type=float, default=60.0, help="seconds for one lookup (default: 60, at most 86400)")
    parser.add_argument("--sample", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", default="100K")
    parser.add_argument("--work_dir", help="where the copy is made (default: the system's temporary directory)")
    parser.add_argument("--keep", action="store_true", help="keep the copy and the log")


def main(args):
    try:
        return _check(args)
    except CannotCheck as error:
        print(f"source-lookup-check: cannot check: {error}", file=sys.stderr)
    except Exception as error:
        print(f"source-lookup-check: cannot check: {type(error).__name__}: {error}", file=sys.stderr)
    return 2


def _check(args):
    from . import runner
    from .llm import load_config
    from .storage import run_lock

    from .source_lookup import MAX_SECONDS

    if args.questions < 1 or not 0 < args.timeout <= MAX_SECONDS:
        raise CannotCheck(f"--questions and --timeout must be positive, --timeout {MAX_SECONDS} at most")
    if not Path(args.cache_dir).expanduser().is_dir():
        raise CannotCheck(f"no cache directory {args.cache_dir}")
    with run_lock(args.cache_dir):  # no run may use the store meanwhile
        entry, config, env, _, identity = runner._method_identity(args, load_config(args.llm_config), None)
        loader = import_module(f"memory_bench.benchmarks.{args.benchmark}")
        options = {"beam": {"size": args.size, "chats": args.chats},
                   "longmemeval": {"sample": args.sample, "seed": args.seed}}.get(args.benchmark, {})
        histories, questions = loader.load(
            Path(args.data or runner.DEFAULT_DATA[args.benchmark]).expanduser().resolve(), **options)
        histories, questions = runner._select_chats(args, histories, questions)
        stores = Path(config["store_root"]).resolve()
        jobs = _jobs(args, histories, questions, identity, stores)
        parent = Path(args.work_dir or tempfile.gettempdir()).expanduser().resolve()
        if parent.is_relative_to(stores) or not parent.is_dir():
            raise CannotCheck(f"--work_dir must be an existing directory outside the stores: {parent}")
        before = {job["key"]: _fingerprint(stores / job["key"]) for job in jobs}
        _require_space(parent, sum(entry["bytes"] for found in before.values() for entry in found.values()))
        work = Path(tempfile.mkdtemp(prefix="source-lookup-check-", dir=parent))
        try:
            copy = work / "stores"
            copy.mkdir()
            for job in jobs:
                shutil.copytree(stores / job["key"], copy / job["key"], symlinks=True)
            for job in jobs:
                copied_store = copy / job["key"]
                for path in copied_store.rglob("*"):
                    if path.is_symlink():
                        _link_target(path, copied_store)
            result = _run_inner(work, args, entry, {**config, "store_root": str(copy)}, env, jobs, stores)
            changed = [job["key"] for job in jobs if _fingerprint(stores / job["key"]) != before[job["key"]]]
        finally:
            kept = _clean(work, args.keep)
        return _report(args, result, changed, sum(len(found) for found in before.values()), kept)


def _jobs(args, histories, questions, identity, stores):
    from .neutral import neutral_history
    from .storage import receipt_path

    jobs = []
    for history in histories:
        receipt, neutral = receipt_path(args.cache_dir, identity, history), neutral_history(history)
        missing = (f"no finished memory of {history.id} for exactly this method configuration" if not receipt.is_file()
                   else f"no store of {history.id}" if not (stores / neutral["key"]).is_dir() else None)
        if missing is not None:
            if args.chats is None:
                continue
            raise CannotCheck(missing)
        asked = [q for q in questions if q.history_id == history.id][:args.questions]
        if not asked:
            raise CannotCheck(f"{history.id} has no questions")
        jobs.append({"history_id": history.id, "key": neutral["key"], "history": neutral,
                     "receipt": json.loads(receipt.read_text(encoding="utf-8")),
                     "questions": [{"id": q.id, "text": q.text, "as_of": q.as_of, "benchmark": q.benchmark} for q in asked]})
        if args.chats is None:
            break
    if not jobs:
        raise CannotCheck("no conversation has a finished memory for exactly this method configuration")
    return jobs


def _fingerprint(store):
    """Everything in a store that a write would change. Refuses a store that is in use or reaches outside itself."""
    found = {}
    for path in [store, *sorted(store.rglob("*"))]:
        name, info = str(path.relative_to(store)), path.lstat()
        if path.is_symlink():
            content = _link_target(path, store)
        elif path.name == "postmaster.pid":
            raise CannotCheck(f"the store is in use or was not shut down ({name})")
        elif path.is_file():
            with path.open("rb") as stream:
                content = hashlib.file_digest(stream, "sha256").hexdigest()
        else:
            content = None
        found[name] = {"content": content, "bytes": info.st_size, "mtime_ns": info.st_mtime_ns, "mode": info.st_mode}
    return found


def _link_target(path, store):
    target = os.readlink(path)
    if os.path.isabs(target) or not (path.parent / target).resolve().is_relative_to(store):
        raise CannotCheck(f"the store holds a link out of its copy: {path.relative_to(store)}")
    return target


def _require_space(parent, size):
    needed, free = size + RESERVE, shutil.disk_usage(parent).free
    if free < needed:
        raise CannotCheck(f"not enough disk space: the copy needs {needed / 1e6:.0f} MB ({size / 1e6:.0f} MB of store and "
                          f"{RESERVE / 1e6:.0f} MB to work with), {free / 1e6:.0f} MB are free in {parent}; see --work_dir")


def _run_inner(work, args, entry, config, env, jobs, stores):
    """Open the copy in the method's own Python."""
    from .methods.worker import SECRET_SUFFIXES, configure_worker_environment
    from .runner import _no_proxy_env

    job, out, log = work / "job.json", work / "out.json", work / "check.log"
    job.write_text(json.dumps({"module": entry["module"], "config": config, "histories": jobs, "timeout": args.timeout,
                               "copy": config["store_root"], "original": str(stores)}, ensure_ascii=False), encoding="utf-8")
    keys = {role["api_key_env"] for role in config.get("llm_roles", {}).values()}
    child = {k: v for k, v in os.environ.items() if k not in keys and not k.upper().endswith(SECRET_SUFFIXES)}
    child.update({**env, **{key: "no-key-source-lookup-check" for key in keys}})
    child = {**child, **_no_proxy_env(child)}
    configure_worker_environment(entry["module"], child)
    child["PYTHONPATH"] = os.pathsep.join([str(ROOT), *filter(None, [child.get("PYTHONPATH")])])
    with log.open("wb") as stream:
        process = subprocess.Popen([entry.get("python") or sys.executable, "-m", "memory_bench.source_check", str(job), str(out)],
                                   cwd=work, env=child, stdin=subprocess.DEVNULL, stdout=stream, stderr=stream)
        try:
            code = process.wait()
        except BaseException:  # Ctrl-C reaches the child too: let it shut its database down
            try:
                process.wait(timeout=120)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait()
            raise
    if not out.is_file():
        return {"cannot": f"the process with the copy ended without a result (exit code {code})", "histories": [], "requests": 0}
    return json.loads(out.read_text(encoding="utf-8"))


def _clean(work, keep):
    """Remove what this command made. A database server that may still run on the copy keeps its files."""
    running = [str(path) for path in work.rglob("postmaster.pid")]
    if running:
        return f"copy kept, a database may still run on it ({', '.join(running)}): {work}"
    if keep:
        return f"copy and log kept: {work}"
    shutil.rmtree(work)
    return None


def _report(args, result, changed, files, kept):
    print(f"source-lookup-check: {args.method} on {args.benchmark}")
    problems, covered = len(changed), 0
    for history in result["histories"]:
        print(f"conversation {history['history_id']}: databases open inside the copy: {', '.join(history['locations']) or 'none'}")
        for found in history["questions"]:
            problems, covered = problems + len(found["problems"]), covered + bool(found["with_refs"] and not found["problems"])
            print(f"  {found['id']}: {found['status']}{f' ({found_reason})' if (found_reason := found['reason']) else ''}, "
                  f"{found['with_refs']} of {found['items']} recalled items got sources, {found['seconds']:.2f} s"
                  + "".join(f"; BROKEN {problem}" for problem in found["problems"]))
    print(f"original store: {'CHANGED: ' + ', '.join(changed) if changed else f'unchanged ({files} files and directories compared)'}")
    print(f"LLM requests from opening to closing the copy: {result['requests']}"
          + ("; BROKEN llm_request, no lookups after the first" if result["requests"] else ""))
    problems += result["requests"]
    if kept:
        print(kept)
    if problems:
        print("FAIL: do not use --source-lookup with this method")
        return 1
    if result["cannot"]:
        print(f"CANNOT CHECK: {result['cannot']}")
        return 2
    if not covered:
        print("NOT COVERED: no question got a source, so nothing is shown; try more --questions or other --chats")
        return 2
    print("PASS")
    return 0


# ---------------------------------------------------------------- in the method's Python, on the copy
@contextmanager
def _refusing_server():
    """An LLM endpoint that answers every request with 403 and counts it."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def _refuse(self):
            seen.append(self.path)
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            body = b'{"error": {"message": "source-lookup-check allows no request", "code": "refused"}}'
            self.send_response(403)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = do_POST = do_HEAD = do_PUT = do_PATCH = do_DELETE = do_OPTIONS = _refuse

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1", seen
    finally:
        server.shutdown()
        server.server_close()


def _require_copy(locations, copy):
    from .source_lookup import inside

    for name, path in locations.items():
        inside(path, copy, name)
    if not locations:
        raise CannotCheck("the method names no database")


def _settled(method, key):
    """The contents of the store once work left over from the last operation is done."""
    state = method.store_state(key)
    for _ in range(STATE_ROUNDS):
        time.sleep(0.2)
        last, state = state, method.store_state(key)
        if state == last:
            return state
    raise CannotCheck("the store keeps changing by itself")


def _inner(job, result):
    from .neutral import rebuild_history, rebuild_question
    from .source_lookup import LookupEnd, _checked, inside, outcome
    from .types import Evidence

    copy = Path(job["copy"]).resolve()
    with _refusing_server() as (url, seen):
        result["requests"] = seen  # all of them, until the method is closed
        config = job["config"]
        config["llm_roles"] = {name: {**role, "base_url": url} for name, role in config.get("llm_roles", {}).items()}
        method = import_module(job["module"]).create(config)
        if missing := [name for name in PROTOCOL if not callable(getattr(method, name, None))]:
            raise CannotCheck(f"this method has no source lookup to check (it lacks {', '.join(missing)})")
        try:
            keys = [item["key"] for item in job["histories"]]
            for apply in (False, True):  # every path of every store is looked at before the first change
                for key in keys:
                    inside(copy / key, copy, "the store")
                    method.relocate_store(key, job["original"], apply=apply)
            for key in keys:
                _require_copy(method.planned_locations(key), copy)  # before anything is opened
            for item in job["histories"]:
                key = item["key"]
                locations = method.store_locations(key)
                _require_copy(locations, copy)
                found = {"history_id": item["history_id"], "locations": sorted(locations), "questions": []}
                result["histories"].append(found)
                method.restore(rebuild_history(item["history"]), item["receipt"])
                for asked in item["questions"]:
                    question = rebuild_question(key, asked["text"], asked["as_of"], asked["benchmark"])
                    if seen:
                        return
                    first = method.recall(question).to_dict()
                    before = _settled(method, key)
                    if seen:
                        return
                    began = time.monotonic()
                    problems = []
                    try:
                        looked = method.source_lookup(question, Evidence.from_dict(json.loads(json.dumps(first))), job["timeout"])
                        looked = _checked(looked, len(first["items"]))
                    except LookupEnd as end:
                        looked = end.result()
                    except Exception as error:
                        looked = outcome("failed", f"error {type(error).__name__}")
                        print(f"{asked['id']}: {type(error).__name__}: {error}", file=sys.stderr)
                    seconds = time.monotonic() - began
                    after = _settled(method, key)
                    again = method.recall(question).to_dict()
                    if looked["status"] in ("failed", "mismatch"):
                        problems.append(f"{looked['status']}: {looked['reason']}")
                    if changed := sorted(n for n in {*before, *after} if before.get(n) != after.get(n)):
                        problems.append(f"store_changed: {', '.join(changed)}")
                    if again != first:
                        problems.append("recall_changed")
                    found["questions"].append({
                        "id": asked["id"], "status": looked["status"], "reason": looked["reason"], "problems": problems,
                        "items": len(first["items"]), "with_refs": sum(bool(i["sources"]["refs"]) for i in looked["items"]),
                        "seconds": seconds})
                    if seen or looked["reason"] in ("timeout", "restore_failed"):
                        return  # a run looks up nothing more either
        finally:
            if hasattr(method, "close"):
                method.close()


def _inner_main(job_path, out_path):
    from .source_lookup import OutsideCopy

    result = {"cannot": None, "histories": [], "requests": []}
    try:
        _inner(json.loads(Path(job_path).read_text(encoding="utf-8")), result)
    except CannotCheck as error:
        result["cannot"] = str(error)
    except OutsideCopy as error:
        result["cannot"] = f"{error}; nothing was recalled"
    except Exception as error:
        import traceback
        traceback.print_exc()  # into the log: the message may quote the memory
        result["cannot"] = f"{type(error).__name__} while the copy was in use; run again with --keep and read check.log"
    result["requests"] = len(result["requests"])
    Path(out_path).write_text(json.dumps(result), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(_inner_main(*sys.argv[1:]))
