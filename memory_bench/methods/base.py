"""Memory methods receive history and public questions only."""

from abc import ABC, abstractmethod
from contextlib import contextmanager
import threading
import time

from ..local_models import KINDS as LOCAL_MODEL_KINDS, PHASES, Call, LocalCalls
from ..types import Evidence, History, Question


_local_calls_lock = threading.Lock()


class MemoryMethod(ABC):
    name: str
    settle_overlap = False
    background_requests = False  # attribution only; never changes waiting or summary
    _local_calls = None

    @contextmanager
    def _span(self, span, **fields):
        sink = getattr(self, "_telemetry_sink", None)
        start = time.monotonic()
        if sink is not None:
            sink({"action": "begin", "span": span, **fields})
        try:
            yield
        finally:
            if sink is not None:
                sink({"action": "end", "span": span, **fields, "seconds": time.monotonic() - start})

    def phase(self, name):
        if name not in ("write", "settle"):
            raise ValueError("phase must be 'write' or 'settle'")
        return self._span("phase", name=name)

    def unit(self, kind, id, raw_tokens=None):
        if raw_tokens is not None and (type(raw_tokens) is not int or raw_tokens < 0):
            raise ValueError("unit raw_tokens must be a nonnegative integer or None")
        return self._span("unit", kind=kind, id=id, raw_tokens=raw_tokens)

    def _api_call(self):
        sink = getattr(self, "_telemetry_sink", None)
        if sink is not None:
            sink({"action": "api_call"})

    def _trace_request(self, **fields):
        """In-process adapters with their own HTTP client: a trace request to mark and end, or None."""
        sink = getattr(self, "_trace_sink", None)
        return sink(**fields) if sink is not None else None

    @property
    def local_calls(self):
        """The recorder of this method's local model calls; adapters hand it to their backend."""
        with _local_calls_lock:
            if self._local_calls is None:
                self._local_calls = LocalCalls()
            return self._local_calls

    def local_model(self, kind, *, model=None, texts=None, device=None, phase="infer", tokens=None):
        """Context manager that times one call of a model running inside the method (no HTTP request) and records it,
        also when it raises. Inside the block `texts`, `tokens` and `device` of the yielded call may be set. Safe on
        any thread. `phase="load"` is for loading the model."""
        if kind not in LOCAL_MODEL_KINDS or phase not in PHASES:
            raise ValueError(f"local model kind must be one of {', '.join(LOCAL_MODEL_KINDS)}; phase one of {', '.join(PHASES)}")
        return Call(self.local_calls, kind, model=model, texts=texts, device=device, phase=phase, tokens=tokens)

    def count_local_model(self, kind, *, model=None, calls=1, texts=None, seconds=0.0, tokens=None, device=None,
                          phase="infer"):
        """Record calls whose duration is known but not when they ran. Prefer `local_model`."""
        if kind not in LOCAL_MODEL_KINDS or phase not in PHASES:
            raise ValueError(f"local model kind must be one of {', '.join(LOCAL_MODEL_KINDS)}; phase one of {', '.join(PHASES)}")
        if any(type(v) is not int or v < 0 for v in (calls, *(n for n in (texts, tokens) if n is not None))) or not seconds >= 0:
            raise ValueError("local model counts must be nonnegative")
        self.local_calls.add({
            "phase": phase, "kind": kind, "model": model, "device": device, "calls": calls, "texts": texts,
            "tokens": tokens, "seconds": float(seconds), "status": "ok", "error_class": None,
            "start_ns": None, "end_ns": None, "start_utc_ns": None, "end_utc_ns": None})

    def local_models_gap(self, kind, model, reason):
        """A local model of this method that is not measured, and why."""
        self.local_calls.gap(kind, model, reason)

    @property
    def local_models_gaps(self):
        return list(self.local_calls.gaps)

    def take_local_models(self):
        """The calls recorded since the last time, one row each."""
        return self.local_calls.take()

    @abstractmethod
    def ingest(self, history: History) -> dict:
        raise NotImplementedError

    def restore(self, history: History, receipt: dict) -> None:
        self.ingest(history)

    @abstractmethod
    def recall(self, question: Question) -> Evidence:
        raise NotImplementedError

    def native_answer(self, question: Question) -> str | None:
        return None

    def source_lookup(self, question: Question, evidence: Evidence, timeout_seconds: float = 60.0) -> dict | None:
        """Sources of items `recall` had to leave open, asked for after the question is judged (--source-lookup).
        {"status": "ok" | "mismatch" | "unavailable" | "failed", "reason": str | None,
        "items": [{"index": position in evidence.items, "sources": ...}]}; None: this method has no lookup. It must
        make no LLM request, leave the memory as it is and unwind its own work when the time is up."""
        return None
