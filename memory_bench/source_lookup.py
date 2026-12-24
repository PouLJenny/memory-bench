"""Finding the sources of recalled evidence after a question is judged (docs/spec-hm1-metrics.md, source_lookup).

In the method's process: `run_limited` and `LookupEnd` for adapters. In the runner: `SourceLookup` asks the method
about each question and keeps source_lookup.jsonl. Nothing here may change a score, a recall or the run's outcome:
what goes wrong leaves the sources of that question blank and says why."""

import json
import os
from pathlib import Path
import re
import sys
import time

from .methods.base import MemoryMethod
from .sources import validate_sources
from .storage import Checkpoint, digest
from .trace import StopRun
from .types import Evidence

MAX_SECONDS = 86400  # a lookup may take a day at most: far larger limits reach the worker as unusable timeouts
STATUSES = ("ok", "mismatch", "unavailable", "failed")
FINAL = ("ok", "mismatch", "unavailable")  # asking again would say the same
# After these the state of the method is not certain, or it is not the free operation it has to be.
STOPS = {"proxy_request": "stopped_after_proxy_request", "timeout": "stopped_after_timeout",
         "worker_exited": "stopped_after_worker_exit", "restore_failed": "stopped_after_restore_failed"}


# ---------------------------------------------------------------- in the method's process
class LookupEnd(Exception):
    """A lookup that ends without sources."""

    def __init__(self, status, reason):
        super().__init__(reason)
        self.status, self.reason = status, reason

    def result(self):
        return outcome(self.status, self.reason)


class OutsideCopy(ValueError):
    """source-lookup-check: a path that has to be in the copy of a store is not."""


def inside(path, root, what):
    """`path` without links and `..`, once it is known to be in the directory `root`. For everything the check command
    reads, writes or removes, before it does."""
    if isinstance(path, (str, Path)) and os.path.isabs(path):
        found = Path(path).resolve()
        if found.is_relative_to(Path(root).resolve()):
            return found
    raise OutsideCopy(f"{what} is outside the copy")


class Limit:
    """What is left of the seconds of one lookup."""

    def __init__(self, seconds):
        self._end = time.monotonic() + seconds

    def left(self):
        return max(0.0, self._end - time.monotonic())

    def check(self):
        if self.left() <= 0:
            raise LookupEnd("failed", "timeout")


def outcome(status, reason=None, items=()):
    return {"status": status, "reason": reason, "items": list(items)}


def run_limited(loop, coroutine, seconds):
    """Run a coroutine on the adapter's own loop for `seconds` at most. It is cancelled and unwound inside that loop,
    never abandoned, so the clients it uses stay usable. Raises LookupEnd("failed", "timeout"), or "cancelled" when
    upstream gave its own work up; an interruption of the process passes through."""
    import asyncio

    task, expired = loop.create_task(coroutine), []

    def expire():
        expired.append(True)
        task.cancel()

    timer = loop.call_later(max(0.0, seconds), expire)
    try:
        result = loop.run_until_complete(task)
    except (Exception, asyncio.CancelledError) as error:
        if expired:  # also when upstream turned the cancellation into an error of its own
            raise LookupEnd("failed", "timeout") from error
        if isinstance(error, asyncio.CancelledError):  # no Exception: it would end the worker
            raise LookupEnd("failed", "cancelled") from error
        raise
    finally:
        timer.cancel()
        if not task.done():  # interrupted from outside
            task.cancel()
            try:
                loop.run_until_complete(task)
            except (Exception, asyncio.CancelledError):
                pass
        elif not task.cancelled():
            task.exception()  # looked at: an interruption is raised by the loop itself
    if expired:
        raise LookupEnd("failed", "timeout")
    return result


# ---------------------------------------------------------------- in the runner
class SourceLookup:
    """`operation` times one call as a stage of its own; `opened(history_id)` says whether the memory of a history is
    open in this launch: a lookup never builds or restores one."""

    def __init__(self, path, *, method, operation, opened, trace, collector, timeout_seconds):
        try:
            self.log = _open_log(Path(path))
        except (OSError, ValueError) as error:
            self.log = None
            print(f"memory-bench: {Path(path).name} cannot be used ({_said(error)}); it is left as it is and no sources "
                  "are looked up in this launch", file=sys.stderr)
        self.method, self.operation, self.opened, self.trace = method, operation, opened, trace
        self.collector, self.seconds = collector, timeout_seconds
        self._stopped = None  # reason of every later question
        self._supported = getattr(type(method), "source_lookup", None) not in (None, MemoryMethod.source_lookup)

    def ask(self, question, recall):
        """Look up one question whose other rows are all stored."""
        if self.log is None or self.trace.stop_reason() is not None:
            return
        evidence = recall["evidence"] if recall["status"] == "ok" else None
        mark = digest(evidence) if evidence is not None else None
        old = self.log.get(question.id)
        same = old is not None and old["evidence_digest"] == mark
        if same and old["status"] in FINAL:
            return
        row = {"question_id": question.id, "history_id": question.history_id, "status": "not_run", "reason": None,
               "error": None, "stage_id": None, "evidence_digest": mark, "proxy_requests": 0, "items": []}
        if evidence is None:
            row["reason"] = "recall_not_ok"
        elif not self._supported:
            row.update(status="unavailable", reason="not_supported")
        elif self._stopped is not None:
            row["reason"] = self._stopped
        elif not self.opened(question.history_id):
            row["reason"] = "history_not_opened"
        else:
            self._look(question, evidence, row)
        if same and old["status"] == "failed" and row["status"] == "not_run":
            return  # the older row says more
        try:
            self.log.put(row)
        except (OSError, ValueError) as error:
            print(f"memory-bench: {self.log.path.name} cannot be written ({_said(error)}); no more sources are looked up",
                  file=sys.stderr)
            self.log = None

    def _look(self, question, evidence, row):
        requests = self._requests()
        measured = None
        try:
            with self.operation(f"source_lookup:{question.id}", measure_credits=False, question=question) as measured:
                result = self.method.source_lookup(question.public(), Evidence.from_dict(evidence), self.seconds)
                if result is None:
                    self._supported = False
                if self._requests() != requests:  # decided before the stage ends, so that the stage says so too
                    raise LookupEnd("failed", "proxy_request")
                if result is not None:
                    result = _checked(result, len(evidence["items"]))
                    if result["status"] == "failed":
                        raise LookupEnd("failed", result["reason"])  # so that the stage says so too
        except StopRun:
            raise
        except LookupEnd as end:
            result = end.result()
        except Exception as error:
            result = outcome("failed", "worker_exited" if getattr(self.method, "exited", False) else "error")
            row["error"] = str(error)
        if result is None:
            result = outcome("unavailable", "not_supported")
        row["stage_id"] = getattr(measured, "stage_id", None)
        row["proxy_requests"] = self._requests() - requests
        if row["proxy_requests"]:  # also one that arrived after the method had returned
            result = outcome("failed", "proxy_request")
        row.update(result)
        if row["status"] == "failed" and row["reason"] in STOPS:
            self._stopped = STOPS[row["reason"]]
            print(f"memory-bench: no more sources are looked up in this launch: {self._stopped} "
                  f"(question {question.id}); the run goes on", file=sys.stderr)

    def _requests(self):
        return self.collector.arrivals if self.collector is not None else 0


_ROW_START = b'{"question_id": '
_ROW_REQUIRED_TEXT = ("question_id", "history_id")
_ROW_OPTIONAL_TEXT = ("reason", "error", "stage_id")
_ROW_FIELDS = {*_ROW_REQUIRED_TEXT, *_ROW_OPTIONAL_TEXT, "status", "evidence_digest", "proxy_requests", "items"}


def _open_log(path):
    """The rows of earlier launches. Raises, and changes nothing, when the file holds anything but such rows; only a
    last row that a killed run did not finish is dropped, as in the other files."""
    if path.exists():
        lines = path.read_bytes().splitlines(keepends=True)
        for index, line in enumerate(lines):
            try:
                row = json.loads(line.decode("utf-8"))
            except ValueError:
                if index == len(lines) - 1 and not line.endswith(b"\n") and (
                        line.startswith(_ROW_START) or _ROW_START.startswith(line)):
                    break
                raise ValueError(f"line {index + 1} is damaged") from None
            except RecursionError:
                raise ValueError(f"line {index + 1} is damaged") from None
            try:
                _check_row(row)
            except (TypeError, ValueError):
                raise ValueError(f"line {index + 1} is no lookup") from None
    return Checkpoint(path)


def _check_row(row):
    if not isinstance(row, dict) or row.keys() != _ROW_FIELDS:
        raise ValueError("fields")
    for key in (*_ROW_REQUIRED_TEXT, *_ROW_OPTIONAL_TEXT):
        value = row[key]
        if value is None and key in _ROW_OPTIONAL_TEXT:
            continue
        if not isinstance(value, str):
            raise ValueError(key)
        value.encode("utf-8")  # a later checkpoint rewrite must be able to store it
    mark = row["evidence_digest"]
    if mark is not None and (not isinstance(mark, str) or re.fullmatch(r"[0-9a-f]{64}", mark) is None):
        raise ValueError("evidence_digest")
    requests = row["proxy_requests"]
    if type(requests) is not int or requests < 0:
        raise ValueError("proxy_requests")
    # The checkpoint keeps the evidence digest, so the original item count is unavailable here.
    _check_result(row["status"], row["reason"], row["items"], None, (*STATUSES, "not_run"))


def _said(error):
    return getattr(error, "strerror", None) or str(error)


def _checked(result, size):
    """The method's result, or LookupEnd when it is outside the interface. What a lookup finds is always a lower bound
    in whole sessions."""
    try:
        if not isinstance(result, dict) or result.keys() != {"status", "reason", "items"}:
            raise ValueError("fields")
        _check_result(result["status"], result["reason"], result["items"], size, STATUSES)
    except (TypeError, KeyError, ValueError) as error:
        raise LookupEnd("failed", "invalid_result") from error
    return result


def _check_result(status, reason, items, size, statuses):
    if status not in statuses or not isinstance(items, list):
        raise ValueError("status or items")
    if status != "ok" and (items or not isinstance(reason, str)):
        raise ValueError("only a finished lookup has items, any other a reason")
    if status == "ok" and reason is not None:
        raise ValueError("a finished lookup has no reason")
    last = -1
    for item in items:
        if not isinstance(item, dict) or item.keys() != {"index", "sources"}:
            raise ValueError("item fields")
        index = item["index"]
        if type(index) is not int or index <= last or (size is not None and index >= size):
            raise ValueError("items name each recalled item once, in order")
        sources = validate_sources(item["sources"])
        if type(sources["v"]) is not int or sources["complete"] or sources["granularity"] not in ("session", None):
            raise ValueError("a lookup finds sessions and cannot know that they are all")
        last = index
