"""Timing of models that run inside a method, without an HTTP request (docs/spec-hm1-metrics.md).

In the method's process: LocalCalls keeps one row per call, Hooks puts timers around upstream functions. In the runner:
LocalLog finds the operation each call belongs to and writes the rows to trace.jsonl once the clock of that operation
has stopped. Nothing here may change what a method does: a failure of the measurement becomes a gap, never an error."""

from contextlib import contextmanager
from datetime import datetime, timezone
import threading
import time

KINDS = ("embed", "sparse_embed", "rerank", "compress", "segment", "nlp", "other")
PHASES = ("load", "infer")
MERGE_ABOVE = 5000  # rows of one operation; beyond it calls are merged, MERGE_SIZE at most into one line
MERGE_SIZE = 1000
_MISSING = object()

_NONE = ("bm25", "fullctx", "pastdev", "openclaw")
_SOME = ("lightmem", "everos", "cognee", "hindsight", "light", "mem0",
         "memgpt", "zep", "mirix")  # the last three time their local bge-small


def declared(module, config=None):
    """(status, reason) of the methods this package knows, before anything has run."""
    name = module.removeprefix("memory_bench.methods.")
    if name in _NONE or (name == "lightmem" and (config or {}).get("compress", True) is False):
        return "not_applicable", None
    return ("collected", None) if name in _SOME else ("not_collected", "not_declared")


# ---------------------------------------------------------------- in the method's process
class LocalCalls:
    """The calls of one method since they were last taken. Any thread may add to it."""

    def __init__(self):
        self._lock, self._rows, self.gaps, self.hooks = threading.Lock(), [], [], []

    def add(self, row):
        with self._lock:
            self._rows.append(row)

    def take(self):
        with self._lock:
            rows, self._rows = self._rows, []
        return rows

    def gap(self, kind, model, reason):
        """Something of this model is not measured; said once."""
        entry = {"kind": kind, "model": model, "reason": reason}
        with self._lock:
            if entry not in self.gaps:
                self.gaps.append(entry)

    def restore_hooks(self):
        """Take away every timer that is still around an upstream function."""
        for hooks in reversed(list(self.hooks)):
            hooks.restore()


class Call:
    """Context manager around one call. Inside the block `texts`, `tokens` and `device` may be set (or be functions,
    called after the end); `stop()` ends the time early. With `calls` None nothing is recorded."""

    __slots__ = ("calls", "kind", "phase", "model", "texts", "tokens", "device", "intervals",
                 "failed", "_start", "_start_utc", "_end", "_end_utc")

    def __init__(self, calls, kind, *, model=None, texts=None, tokens=None, device=None, phase="infer"):
        self.calls, self.kind, self.phase = calls, kind, phase
        self.model = None if model is None else str(model)
        self.texts, self.tokens, self.device = texts, tokens, device
        self.intervals, self.failed, self._end = [], False, None  # intervals: of a lazy result, see timed_iter

    def __enter__(self):
        self._start_utc, self._start = time.time_ns(), time.monotonic_ns()
        return self

    def stop(self):
        if self._end is None:
            self._end, self._end_utc = time.monotonic_ns(), time.time_ns()

    def __exit__(self, exc_type, exc, tb):
        broke = exc_type is not None and self._end is None
        self.stop()
        if self.calls is not None:
            try:
                start, end, end_utc = self._start, self._end, self._end_utc
                if self.intervals:
                    start, end = self.intervals[0][0], self.intervals[-1][1]
                    end_utc = self._start_utc + end - start
                self.calls.add({
                    "phase": self.phase, "kind": self.kind, "model": self.model, "device": self._value(self.device),
                    "calls": 1, "texts": self._value(self.texts), "tokens": self._value(self.tokens),
                    "seconds": sum(b - a for a, b in self.intervals or [(start, end)]) / 1e9,
                    "status": "failed" if broke or self.failed else "ok",
                    "error_class": exc_type.__name__ if broke else None,
                    "start_ns": start, "end_ns": end, "start_utc_ns": self._start_utc, "end_utc_ns": end_utc,
                    **({"merged": "lazy_iterator", "intervals": self.intervals} if self.intervals else {})})
            except Exception:
                self.calls.gap(self.kind, self.model, "measure_failed")
        return False

    def _value(self, value):
        try:
            value = value() if callable(value) else value
            return value if value is None or isinstance(value, str) else int(value)
        except Exception:
            self.calls.gap(self.kind, self.model, "measure_failed")
            return None


def size(texts):
    """How many texts an argument holds; None when that cannot be told without consuming it."""
    return 1 if isinstance(texts, str) else len(texts) if hasattr(texts, "__len__") else None


def device_of(model):
    device = getattr(model, "device", None)
    return None if device is None else str(device)


def timed_iter(calls, iterator, kind, **fields):
    """The same lazy items, as one call. Its intervals are the times spent producing items; what the consumer does
    between them is not the model's time."""
    with Call(calls, kind, **fields) as call:
        iterator = iter(iterator)
        try:
            while True:
                began = time.monotonic_ns()
                try:
                    item = next(iterator)
                except StopIteration:
                    return
                finally:
                    add_interval(call.intervals, began, time.monotonic_ns())
                yield item
        except GeneratorExit:  # the consumer has had enough: not a failure of the model
            call.stop()
            if hasattr(iterator, "close"):
                iterator.close()
            raise


def add_interval(intervals, start, end):
    """Add to a list ordered by start; what touches or overlaps the last interval extends it."""
    if intervals and start <= intervals[-1][1]:
        intervals[-1][1] = max(intervals[-1][1], end)
    else:
        intervals.append([start, end])


class Hooks:
    """Timers around upstream functions, all removed by restore(). A target that is not there is a gap. A function has
    one timer at most: a later Hooks takes the place of one that was never restored."""

    def __init__(self, calls):
        self._calls, self._undo = calls, []

    def replace(self, target, name, make, kind, model=None):
        """target.name = make(the original), on an instance, class or module."""
        if self._calls is None:
            return
        try:
            earlier = getattr(vars(target).get(name), "_hooks", None)
            if isinstance(earlier, Hooks):
                earlier._give_up(vars(target)[name])
            original = getattr(target, name)
            own = vars(target).get(name, _MISSING)
            replacement = make(original)
            replacement._hooks = self
            setattr(target, name, replacement)
            self._undo.append((target, name, own, replacement))
            if self not in self._calls.hooks:
                self._calls.hooks.append(self)
        except Exception:
            self._calls.gap(kind, model, "hook_missing")

    def wrap(self, target, name, kind, *, model=None, texts=None, device=None):
        """Time every call of target.name. `texts(args, kwargs)` counts its input."""
        def make(original):
            def timed(*args, **kwargs):
                with Call(self._calls, kind, model=model, device=device,
                          texts=None if texts is None else lambda: texts(args, kwargs)):
                    return original(*args, **kwargs)
            return timed
        self.replace(target, name, make, kind, model)

    def restore(self):
        while self._undo:
            self._put_back(*self._undo.pop())
        if self._calls is not None and self in self._calls.hooks:
            self._calls.hooks.remove(self)

    def _give_up(self, replacement):
        for at, entry in enumerate(self._undo):
            if entry[3] is replacement:
                self._put_back(*self._undo.pop(at))
                return

    @staticmethod
    def _put_back(target, name, own, replacement):
        try:
            if vars(target).get(name) is not replacement:
                return  # replaced again by someone else
            if own is _MISSING:
                delattr(target, name)
            else:
                setattr(target, name, own)
        except Exception:
            pass


def first(args, kwargs):
    """Size of the first argument of a hooked call, however it was passed."""
    return size(args[0] if args else next(iter(kwargs.values())))


# ---------------------------------------------------------------- merging
def merge(rows):
    """Beyond MERGE_ABOVE rows, inferences that differ only in time become lines of up to MERGE_SIZE calls with the
    union of their intervals. Loads, failures and calls without comparable times stay as they are."""
    if len(rows) <= MERGE_ABOVE:
        return rows
    kept, groups = [], {}
    for row in rows:
        if row["phase"] != "infer" or row["status"] != "ok" or row["start_ns"] is None:
            kept.append(row)
        else:
            key = tuple(row[name] for name in ("stage_id", "history_id", "question_id", "attribution", "kind", "model",
                                               "device")) + (row.get("held_by"),)
            groups.setdefault(key, []).append(row)
    for group in groups.values():
        group.sort(key=lambda row: row["start_ns"])
        for at in range(0, len(group), MERGE_SIZE):
            kept.append(_merged(group[at:at + MERGE_SIZE]))
    return sorted(kept, key=lambda row: row["start_ns"] or 0)


def _merged(rows):
    if len(rows) == 1:
        return rows[0]
    intervals = []
    for start, end in sorted(pair for row in rows for pair in row.get("intervals") or [[row["start_ns"], row["end_ns"]]]):
        add_interval(intervals, start, end)

    def total(name):
        values = [row[name] for row in rows]
        return None if None in values else sum(values)

    last = max(rows, key=lambda row: row["end_ns"])
    return {**rows[0], "end_ns": last["end_ns"], "end_utc_ns": last["end_utc_ns"],
            **{name: total(name) for name in ("calls", "texts", "tokens", "seconds")},
            "merged": "interval_union", "intervals": intervals}


# ---------------------------------------------------------------- in the runner
def _utc(ns):
    return datetime.fromtimestamp(ns / 1e9, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class LocalLog:
    """Writes a method's local calls to the trace and says what could be collected."""

    def __init__(self, trace, method, uncertain=None):
        self.trace, self.method = trace, method
        self._uncertain = uncertain or (lambda: False)  # requests showed that the method works in the background
        self._stages = []  # operations of the method, in order
        self._told = []  # gaps already written
        self._held = []  # rows of operations inside an end-to-end time that still runs
        self._status, self._reason, self._seen = "not_collected", "not_declared", False

    def announce(self, module, config):
        self._status, self._reason = declared(module, config)
        status, reason = self._final()
        self.trace.write({"type": "local_models", **self.trace.now(), "launch_id": self.trace.launch_id,
                          "status": status, "reason": reason, "gaps": self._new_gaps()})

    def _gaps(self):
        from .trace import label
        return [{**gap, "model": label(_name(gap["model"]))} for gap in getattr(self.method, "local_models_gaps", None) or []]

    def _new_gaps(self):
        found = [gap for gap in self._gaps() if gap not in self._told]
        self._told += found
        return found

    def _final(self):
        if self._seen:
            return "collected", None
        if self._status == "collected" and self._gaps():
            return "not_collected", "hook_missing"
        return self._status, self._reason

    @contextmanager
    def operation(self, stage):
        """The method's calls that begin while `stage` runs belong to it; they are written when it is finished."""
        self._stages.append(stage)
        stage.local_models = self._finished
        try:
            yield
        finally:
            if self.method_lost() and self._status != "not_applicable":
                stage.extra["local_models_incomplete"] = "worker_exited"

    def method_lost(self):
        lost = getattr(self.method, "local_models_lost", False)
        if lost:
            self.method.local_models_lost = False
        return lost

    def _taken(self):
        take = getattr(self.method, "take_local_models", None)
        return take() if callable(take) else []

    def _finished(self, stage):
        """Called by the stage after its clock has stopped. Returns more fields for its end record."""
        rows = self._placed(self._taken(), stage)
        gaps = self._new_gaps()  # a launch that is killed has no end line to name them
        more = {"local_models_gaps": gaps} if gaps else {}
        span = stage.parent
        if span is None or span.level != "span" or not span.running():
            self._write(rows)
            return more
        # Writing now would lengthen the end-to-end time, which is still running.
        for row in rows:
            row["held_by"] = stage.id
        self._held += rows
        span.local_models = self._release
        return {**more, "local_models_held": sum(row["calls"] for row in rows)} if rows else more

    def _release(self, stage=None):
        held, self._held = self._held, []
        self._write(held)
        return {}

    def _placed(self, rows, brought_by=None):
        uncertain = bool(rows) and (self._uncertain() or getattr(self.method, "settle_overlap", False)
                                    or getattr(self.method, "background_requests", False)
                                    or getattr(self.method, "overlap_hint", False))
        for row in rows:
            stage, history_id = self._place(row["start_ns"], brought_by)
            if stage is not None:
                row["attribution"] = "ambiguous" if uncertain or row["start_ns"] is None else "in_stage"
            else:
                row["attribution"] = "unattributed" if history_id is None else "late"
            row["stage_id"] = stage.id if stage is not None else None
            row["history_id"] = history_id
            row["question_id"] = stage.question_id if stage is not None else None
        return rows

    def _place(self, start, brought_by):
        if start is None:
            if brought_by is not None:
                return brought_by, brought_by.history_id
            return None, self._stages[-1].history_id if self._stages else None
        for stage in reversed(self._stages):
            began, ended = stage.window()
            if began is not None and began <= start:
                return (stage if ended is None or start <= ended else None), stage.history_id
        return None, None

    def _write(self, rows):
        from .trace import label
        self._seen = self._seen or bool(rows)
        for row in merge(rows):
            timed = row["start_ns"] is not None
            record = {"type": "local_model", "local_id": self.trace.new_id("l"),
                      **{name: row[name] for name in ("stage_id", "history_id", "question_id", "attribution", "phase", "kind")},
                      "model": label(_name(row["model"])), "device": label(row["device"]),
                      **{edge: {"utc": _utc(row[f"{edge}_utc_ns"]), "mono_ns": row[f"{edge}_ns"]} if timed else None
                         for edge in ("start", "end")},
                      "clock": "shared" if timed else "foreign",
                      **{name: row[name] for name in ("calls", "texts", "tokens", "seconds", "status")},
                      "error_class": label(row["error_class"]), "merged": row.get("merged")}
            record.update({name: row[name] for name in ("intervals", "held_by") if name in row})
            if not self.trace.write(record):
                return

    def close(self):
        """After the method is closed: what came last, and the final word on the collection."""
        self._release()
        self._write(self._placed(self._taken()))
        status, reason = self._final()
        self.trace.extra.update(local_models_status=status, reason=reason, local_models_gaps=self._gaps())
        if self.method_lost() and self._status != "not_applicable":
            self.trace.extra["local_models_incomplete"] = "worker_exited"


def _name(model):
    """A path on this machine becomes the name of its directory."""
    return model.rstrip("/").rsplit("/", 1)[-1] if isinstance(model, str) and model.startswith(("/", "~", ".")) else model
