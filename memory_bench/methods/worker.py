"""Synchronous UTF-8 JSONL worker transport; stdout is reserved for protocol replies."""

import argparse
from contextlib import redirect_stdout, suppress
import importlib
import json
import os
from pathlib import Path
import re
import select
import subprocess
import sys
import threading
import time

from .base import MemoryMethod
from ..neutral import neutral_history, rebuild_history, rebuild_question
from ..types import Evidence


ROOT = Path(__file__).resolve().parents[2]
READY_FD_ENV = "MEMORY_BENCH_WORKER_READY_FD"
LOOKUP_GRACE = 30.0  # seconds beyond the limit of a source lookup before the runner says that it is waiting
SECRET_SUFFIXES = ("_API_KEY", "_TOKEN", "_SECRET")


def configure_worker_environment(module, env):
    if module == "memory_bench.methods.lightmem":
        env.pop("OPENROUTER_API_KEY", None)
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env.setdefault("TIKTOKEN_CACHE_DIR", str(Path.home() / ".cache/memory-bench/tiktoken"))


def _error_message(error, key_envs=()):
    message = f"{type(error).__name__}: {error}"
    secrets = {value for name, value in os.environ.items()
               if value and (name.endswith(SECRET_SUFFIXES) or name in key_envs)}
    if secrets:
        pattern = "|".join(re.escape(value) for value in sorted(secrets, key=len, reverse=True))
        message = re.sub(pattern, "***", message)
    return message


class WorkerError(RuntimeError):
    pass


class SubprocessMethod(MemoryMethod):
    def __init__(self, python_exe, module, config=None, *, env=None, close_grace_seconds=120):
        self._close_grace = close_grace_seconds
        self._close_timed_out = False
        self.name = module.rsplit(".", 1)[-1]
        # Include the implementation module in the cache/resume identity.
        self.config = {"module": module, "config": config or {}}
        self._lock = threading.RLock()
        self._history_keys = {}
        worker_env = {**os.environ, **(env or {})}
        configure_worker_environment(module, worker_env)
        pythonpath = worker_env.get("PYTHONPATH")
        worker_env["PYTHONPATH"] = os.pathsep.join([str(ROOT), pythonpath]) if pythonpath else str(ROOT)
        # The worker writes one byte here once the method object has been created (or failed to).
        ready_read, ready_write = os.pipe()
        worker_env[READY_FD_ENV] = str(ready_write)
        try:
            self._process = subprocess.Popen(
                [python_exe, "-m", "memory_bench.methods.worker", "--module", module,
                 "--config", json.dumps(config or {}, ensure_ascii=False)],
                env=worker_env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                text=True, encoding="utf-8", bufsize=1, pass_fds=(ready_write,))
        except BaseException:
            os.close(ready_read)
            raise
        finally:
            os.close(ready_write)
        self._ready_fd = ready_read
        self._closed = False
        self.overlap_hint = False
        self.local_models_lost = False  # the worker ended with calls it had not reported
        self.exited = False  # an operation found the worker gone

    def wait_ready(self):
        """Block until the worker has finished creating its method (or has exited)."""
        if self._ready_fd is None:
            return
        try:
            while True:
                if select.select([self._ready_fd], [], [], 1.0)[0]:
                    # A byte, or EOF when the worker is gone. "2": the method settles while it writes.
                    self.overlap_hint = os.read(self._ready_fd, 1) == b"2"
                    return
                if self._process.poll() is not None:
                    return
        finally:
            os.close(self._ready_fd)
            self._ready_fd = None

    def _request(self, op, **payload):
        with self._lock:
            if self._closed:
                raise WorkerError("Worker is closed")
            sent = time.monotonic_ns()
            try:
                self._process.stdin.write(json.dumps({"op": op, **payload}, ensure_ascii=False) + "\n")
                self._process.stdin.flush()
                if op == "close" and not select.select([self._process.stdout], [], [], self._close_grace)[0]:
                    self._close_timed_out = self.local_models_lost = True
                    raise WorkerError("Worker did not acknowledge close")
                if op == "source_lookup" and not select.select(
                        [self._process.stdout], [], [], payload["timeout_seconds"] + LOOKUP_GRACE)[0]:
                    # Killing the worker would lose the memory it holds open: the limit is the method's to keep.
                    print(f"memory-bench: a source lookup runs well beyond its limit of {payload['timeout_seconds']:g} s; "
                          "waiting for it", file=sys.stderr)
                while True:
                    # As bytes: a message can end inside a character.
                    line = self._process.stdout.buffer.readline()
                    if not line.endswith(b"\n"):  # nothing, or half a message: its writer is gone
                        self.exited = self.local_models_lost = True
                    if not line:
                        raise WorkerError("Unexpected worker EOF")
                    response = json.loads(line.decode("utf-8"))
                    if isinstance(response, dict):
                        self._take_over(response, sent)
                    if isinstance(response, dict) and response.get("event") == "telemetry":
                        sink = getattr(self, "_telemetry_sink", None)
                        if sink is not None:
                            sink(response["data"])
                        # Acknowledge before the worker continues to an HTTP request.
                        self._process.stdin.write('{"event_ack": true}\n')
                        self._process.stdin.flush()
                        continue
                    break
                if not isinstance(response, dict) or not isinstance(response.get("ok"), bool):
                    raise WorkerError("Invalid worker response")
                self.settle_overlap = bool(response.get("settle_overlap", False))
                self.background_requests = bool(response.get("background_requests", False))
                if not response["ok"]:
                    raise WorkerError(str(response.get("error", "Worker request failed")))
                if "result" not in response:
                    raise WorkerError("Worker response is missing result")
                return response["result"]
            except (OSError, ValueError) as error:
                self.local_models_lost = True  # the worker is gone, or a message of it cannot be read
                self.exited = self.exited or isinstance(error, OSError)
                raise WorkerError(f"Invalid worker response: {error}") from error

    def _take_over(self, message, sent):
        """Keep the local model calls a message carries. Parent and worker read the same monotonic clock; if the
        worker's reading does not fall between sending and receiving, only the durations are worth keeping."""
        for gap in message.get("local_models_gaps") or []:
            self.local_calls.gap(**gap)
        rows, at = message.get("local_models") or [], message.get("mono_ns")
        shared = isinstance(at, int) and sent <= at <= time.monotonic_ns()
        for row in rows:
            if not shared:
                row.update(start_ns=None, end_ns=None, start_utc_ns=None, end_utc_ns=None)
                row.pop("merged", None)
                row.pop("intervals", None)
            self.local_calls.add(row)

    def ingest(self, history):
        payload = neutral_history(history)
        with self._lock:
            result = self._request("ingest", history=payload)
            if not isinstance(result, dict):
                raise WorkerError("ingest result must be an object")
            self._history_keys[history.id] = payload["key"]
            return result

    def restore(self, history, receipt):
        payload = neutral_history(history)
        with self._lock:
            result = self._request("restore", history=payload, receipt=receipt)
            if result is not None:
                raise WorkerError("restore result must be null")
            self._history_keys[history.id] = payload["key"]

    def _request_for_question(self, op, question, **more):
        with self._lock:
            key = self._history_keys.get(question.history_id)
            if key is None:
                raise WorkerError("No ingested or restored history for this question")
            return self._request(op, history_key=key, text=question.text,
                                 as_of=question.as_of, benchmark=question.benchmark, **more)

    def recall(self, question):
        result = self._request_for_question("recall", question)
        try:
            return Evidence.from_dict(result)
        except (TypeError, KeyError, ValueError) as error:
            raise WorkerError(f"Invalid evidence: {error}") from error

    def native_answer(self, question):
        result = self._request_for_question("native_answer", question)
        if result is not None and not isinstance(result, str):
            raise WorkerError("native_answer result must be a string or null")
        return result

    def source_lookup(self, question, evidence, timeout_seconds=60.0):
        return self._request_for_question("source_lookup", question, evidence=evidence.to_dict(),
                                          timeout_seconds=timeout_seconds)

    def close(self):
        with self._lock:
            if self._ready_fd is not None:
                os.close(self._ready_fd)
                self._ready_fd = None
            if self._closed:
                return
            told, lost = self.exited, self.local_models_lost
            try:
                if self._process.poll() is None:
                    self._request("close")
                else:
                    self.local_models_lost = True
            except WorkerError:
                # Reap the child even when the protocol is no longer usable.
                pass
            finally:
                if told:  # the operation that found it has said so: closing learns nothing new
                    self.local_models_lost = lost
                self._closed = True
                # EOF on stdin lets wrapper pipelines finish; stdout stays open until exit.
                with suppress(BrokenPipeError):
                    self._process.stdin.close()
                try:
                    # A child that never replied has already used up its grace period.
                    self._process.wait(timeout=0 if self._close_timed_out else self._close_grace)
                except subprocess.TimeoutExpired:
                    self._process.terminate()
                    try:
                        self._process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        self._process.kill()
                        self._process.wait()
                self._process.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def main(argv=None):
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--module", required=True)
    parser.add_argument("--config", default="{}")
    args = parser.parse_args(argv)
    configure_worker_environment(args.module, os.environ)
    ready_fd = os.environ.pop(READY_FD_ENV, None)  # not passed on to the method's own children
    protocol = sys.stdout
    method = None
    startup_error = None
    key_envs = set()
    try:
        config = json.loads(args.config)
        if isinstance(config, dict) and isinstance(config.get("llm_roles"), dict):
            key_envs = {settings["api_key_env"] for settings in config["llm_roles"].values()
                        if isinstance(settings, dict) and isinstance(settings.get("api_key_env"), str)}
        with redirect_stdout(sys.stderr):
            method = importlib.import_module(args.module).create(config)
    except Exception as error:
        startup_error = _error_message(error, key_envs)
    _signal_ready(ready_fd, b"2" if (getattr(method, "settle_overlap", False)
                                     or getattr(method, "background_requests", False)) else b"1")
    event_lock = threading.Lock()

    def emit(event):
        with event_lock:
            # Finished local model calls ride along, so that they outlive a worker that dies later.
            protocol.write(json.dumps({"event": "telemetry", "data": event, **_local_models(method)},
                                      ensure_ascii=False) + "\n")
            protocol.flush()
            ack = json.loads(sys.stdin.readline())
            if ack != {"event_ack": True}:
                raise WorkerError("Invalid telemetry acknowledgement")

    if method is not None:
        method._telemetry_sink = emit
    for line in sys.stdin:
        closing, local = False, {}
        try:
            request = json.loads(line)
            op = request["op"]
            closing = op == "close"
            if startup_error is not None and not closing:
                response = {"ok": False, "error": startup_error}
            else:
                with redirect_stdout(sys.stderr):
                    result = _dispatch(method, op, request)
                local = _local_models(method)
                response = {"ok": True, "result": result,
                            "settle_overlap": bool(getattr(method, "settle_overlap", False)),
                            "background_requests": bool(getattr(method, "background_requests", False)), **local}
            encoded = json.dumps(response, ensure_ascii=False, allow_nan=False)
        except Exception as error:
            encoded = json.dumps({"ok": False, "error": _error_message(error, key_envs),
                                  "settle_overlap": bool(getattr(method, "settle_overlap", False)),
                            "background_requests": bool(getattr(method, "background_requests", False)),
                                  **(local or _local_models(method))}, ensure_ascii=False)
        try:
            protocol.write(encoded + "\n")
            protocol.flush()
        except BrokenPipeError:
            # The parent has left. Point stdout at devnull so the exit flush cannot fail.
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, protocol.fileno())
            os.close(devnull)
            break
        if closing:
            break
    return 0


def _signal_ready(fd, state=b"1"):
    if fd is None:
        return
    with suppress(OSError, ValueError):
        os.write(int(fd), state)
    with suppress(OSError, ValueError):
        os.close(int(fd))


def _local_models(method):
    """What a message says about local models: finished calls, gaps, and the clock they were read on."""
    take = getattr(method, "take_local_models", None)
    if not callable(take):
        return {}
    return {"local_models": take(), "local_models_gaps": method.local_models_gaps, "mono_ns": time.monotonic_ns()}


def _dispatch(method, op, request):
    if op == "ingest":
        return method.ingest(rebuild_history(request["history"]))
    if op == "restore":
        method.restore(rebuild_history(request["history"]), request["receipt"])
        return None
    if op in {"recall", "native_answer", "source_lookup"}:
        question = rebuild_question(request["history_key"], request["text"], request["as_of"], request["benchmark"])
        if op == "recall":
            return method.recall(question).to_dict()
        if op == "source_lookup":
            lookup = getattr(method, "source_lookup", None)
            return lookup(question, Evidence.from_dict(request["evidence"]), request["timeout_seconds"]) if lookup else None
        return method.native_answer(question)
    if op == "close":
        if hasattr(method, "close"):
            method.close()
        return None
    raise ValueError(f"Unknown operation: {op}")


if __name__ == "__main__":
    raise SystemExit(main())
