"""Append-only run detail, `trace.jsonl` (docs/spec-hm1-metrics.md).

One JSON object per line: launches, histories, questions, stages and single requests. Token counts exist only on
requests. Nothing written here may contain keys, prompts, answers or error texts: free text is reduced to numbers,
class names, checked labels or hashes before it reaches `Trace.write`.
"""

import ast
from collections import Counter
from datetime import datetime, timezone
import hashlib
import hmac
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import threading
import time
from types import SimpleNamespace
import uuid
import zlib

SCHEMA = 1
PACKAGE = Path(__file__).resolve().parent
KINDS = ("build", "restore", "recall", "answer", "native_answer", "judge_primary", "judge_secondary", "judge_native",
         "source_lookup", "question_e2e")
MAINTENANCE = ("build", "restore")
LEVELS = ("op", "phase", "unit", "span")
USAGE_LEVELS, USAGE_ENTRIES = 4, 64
CLOCK_GAP = 1.0  # seconds the wall clock may run ahead of the monotonic one before a stage is flagged
QUOTA_CODES = {"insufficient_quota", "insufficient_user_quota", "insufficient_credits", "insufficient_balance",
               "billing_hard_limit_reached", "billing_not_active", "credit_balance_too_low", "payment_required"}
# Limits of ResponseReader: one line of an event stream, the kept end of another body, one decoding step.
LINE_LIMIT, TAIL_LIMIT, DECODE_STEP = 8 * 1024 * 1024, 256 * 1024, 256 * 1024
STREAM_ENDS = ("response.completed", "response.failed", "response.incomplete")
UNKNOWN_ROUTE = "{unknown}"
# The only paths that are written. The configured base path in front of them and any other path are not.
ROUTES = tuple((re.compile(pattern), route) for pattern, route in (
    (r"/api/v1/usage", "/api/v1/usage"),  # past.dev
    (r"/api/v1/recall", "/api/v1/recall"),
    (r"/api/v1/audiences/[^/]+", "/api/v1/audiences/{audience}"),
    (r"/api/v1/ingest/batch", "/api/v1/ingest/batch"),
    (r"/api/v1/ingest/[^/]+", "/api/v1/ingest/{ingestion}"),
    (r"(?:.*)/chat/completions", "/chat/completions"),
    (r"(?:.*)/completions", "/completions"),
    (r"(?:.*)/embeddings", "/embeddings"),
    (r"(?:.*)/responses", "/responses"),
    (r"(?:.*)/rerank", "/rerank"),
    (r"(?:.*)/models", "/models"),
    (r"(?:.*)/models/[^/]+", "/models/{model}")))
_LABEL = re.compile(r"(?!sk-)[A-Za-z0-9._:/@+{}\-]{1,128}")
_CODE = re.compile(r"[a-z][a-z0-9_]{0,63}")
_KEY = re.compile(r"[A-Za-z0-9_\-]{1,64}")


class StopRun(RuntimeError):
    """The run ends here on purpose; finished work is kept and --resume continues it."""
    launch_status = "failed"


class TraceError(StopRun):
    """The detail file cannot be written; the run must not go on without it."""


class QuotaStopped(StopRun):
    """A provider reported an exhausted quota and the run was asked to stop then."""
    launch_status = "quota_stopped"


class BalanceStopped(StopRun):
    """An adapter's own balance limit refused a write and the run was asked to stop then."""
    launch_status = "balance_stopped"


# ---------------------------------------------------------------- what may be written
def label(value):
    """An identifier-like string as it is, anything else as a short hash."""
    if value is None:
        return None
    value = str(value)
    return value if _LABEL.fullmatch(value) else "sha256:" + hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def known_route(path):
    """The template of a known API route, else a placeholder."""
    path = path.partition("?")[0].rstrip("/")
    return next((route for pattern, route in ROUTES if pattern.fullmatch(path)), UNKNOWN_ROUTE)


def error_code(value):
    """A provider error code in the plain lower_snake form; anything else could be text and is dropped."""
    return value if isinstance(value, str) and _CODE.fullmatch(value) else None


def _body_error_code(body):
    if not isinstance(body, dict):
        return None
    error = body.get("error")
    candidates = [error.get("code"), error.get("type")] if isinstance(error, dict) else [body.get("code"), error]
    return next((code for code in map(error_code, candidates) if code), None)


def _is_quota(code, status):
    return code in QUOTA_CODES or status == 402


def _status_of(error):
    status = getattr(error, "status_code", None) or getattr(error, "status", None)
    return status if isinstance(status, int) else None


def _count(value):
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _usage_leaves(usage):
    raw, other, dropped = {}, [], 0

    def walk(value, path):
        nonlocal dropped
        for key, child in value.items():
            if not isinstance(key, str) or not _KEY.fullmatch(key) or len(path) >= USAGE_LEVELS:
                dropped += 1
                continue
            name = ".".join([*path, key])
            if isinstance(child, dict):
                walk(child, [*path, key])
            elif child is None or (isinstance(child, (int, float)) and not isinstance(child, bool)):
                if len(raw) >= USAGE_ENTRIES or (isinstance(child, float) and not math.isfinite(child)):
                    dropped += 1
                else:
                    raw[name] = child
            else:
                other.append(name)

    walk(usage, [])
    return raw, sorted(other)[:USAGE_ENTRIES], dropped


def describe_usage(body, path=""):
    """`usage_raw`, `usage` and `usage_status` of a parsed response body. Unlike telemetry.normalize_usage, a
    count the provider did not send stays null."""
    usage = body.get("usage") if isinstance(body, dict) else None
    if usage is None and isinstance(body, dict) and isinstance(body.get("response"), dict):
        usage = body["response"].get("usage")
    if usage is None:
        return {"usage_status": "missing", "usage": None, "usage_raw": None}
    if not isinstance(usage, dict):
        return {"usage_status": "unparsed", "usage": None, "usage_raw": None}
    raw, other, dropped = _usage_leaves(usage)

    def details(*names):
        value = next((usage[n] for n in names if usage.get(n)), None)
        return value if isinstance(value, dict) else {}

    prompt = details("prompt_tokens_details", "input_tokens_details")
    completion = details("completion_tokens_details", "output_tokens_details")
    counts = {"prompt_tokens": _count(usage.get("prompt_tokens", usage.get("input_tokens"))),
              "completion_tokens": _count(usage.get("completion_tokens", usage.get("output_tokens"))),
              "cached_tokens": _count(prompt.get("cached_tokens")),
              "cache_write_tokens": _count(prompt.get("cache_write_tokens")),
              "reasoning_tokens": _count(completion.get("reasoning_tokens"))}
    result = {"usage_status": "reported", "usage": counts, "usage_raw": raw}
    if counts["prompt_tokens"] is None and counts["completion_tokens"] is None:
        result.update(usage_status="unparsed", usage=None)
    else:
        no_output = path.rstrip("/").endswith("embeddings")
        absent = {name: "not_applicable" if no_output and name in ("completion_tokens", "reasoning_tokens")
                  else "not_reported" for name, value in counts.items() if value is None}
        if absent:
            result["usage_null"] = absent
    if other:
        result["usage_other_fields"] = other
    if dropped:
        result["usage_dropped"] = dropped
    return result


# ---------------------------------------------------------------- environment and code identity
def _utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def clock():
    return {"utc": _utc(), "mono_ns": time.monotonic_ns()}


def _boot_id():
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
    except OSError:
        return None


def _module_file(name):
    if name.split(".")[0] == PACKAGE.name:
        base = PACKAGE.joinpath(*name.split(".")[1:])
        return next((p for p in (base.with_suffix(".py"), base / "__init__.py") if p.is_file()), None)
    try:
        origin = importlib.util.find_spec(name).origin
    except (ImportError, AttributeError, ValueError):
        return None
    return Path(origin) if origin and origin.endswith(".py") else None


# Measurement code: it does not influence what a method, a prompt or a score produces.
_NOT_HASHED = {f"{PACKAGE.name}.{name}" for name in ("telemetry", "trace", "storage", "local_models")}


def code_hash(module):
    """Hash of a module and everything it imports from this package, apart from measurement code."""
    files, queue = {}, [module]
    while queue:
        name = queue.pop()
        path = _module_file(name)
        if name in files or name in _NOT_HASHED or path is None:
            continue
        source = path.read_bytes()
        files[name] = hashlib.sha256(source).hexdigest()
        package = name if path.name == "__init__.py" else name.rpartition(".")[0]
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                found = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = package.rsplit(".", node.level - 1)[0] if node.level else ""
                base = ".".join(part for part in (base, node.module) if part)
                found = [base, *(f"{base}.{alias.name}" for alias in node.names)]
            else:
                continue
            queue.extend(n for n in found if n.startswith(PACKAGE.name + "."))
    if module not in files:
        return None
    return hashlib.sha256(json.dumps(sorted(files.items())).encode()).hexdigest()


# ---------------------------------------------------------------- reading
def read_records(path):
    """(records, number of unreadable lines). A cut-off write leaves one unreadable line behind."""
    records, skipped = [], 0
    with Path(path).open("rb") as stream:
        for line in stream:
            try:
                record = json.loads(line)
            except ValueError:
                record = None
            if isinstance(record, dict):
                records.append(record)
            else:
                skipped += 1
    return records, skipped


def _write(fd, data):
    if os.write(fd, data) != len(data):
        raise OSError("incomplete write")


# ---------------------------------------------------------------- stages and requests
def origin(stage=None, *, phase_id=None, unit_id=None, history_id=None, attribution="in_stage", context=None):
    """Where a request belongs, fixed when it arrives."""
    return SimpleNamespace(stage=stage, phase_id=phase_id, unit_id=unit_id, history_id=history_id,
                           attribution=attribution, context=context)


class Stage:
    """One operation (level op), a part of it (phase, unit) or the end-to-end span of a question."""

    def __init__(self, trace, kind, level, history_id, question_id, parent, fields):
        if kind not in KINDS or level not in LEVELS:
            raise ValueError(f"Unknown stage: {kind}/{level}")
        self.trace, self.kind, self.level = trace, kind, level
        self.history_id, self.question_id = history_id, question_id
        self.parent, self.fields = parent, fields
        self.id = trace.new_id("s")
        self.error, self.quota, self.guarded, self.extra = None, set(), False, {}
        self.seconds = None
        self.local_models = None  # callable(stage): writes the local model calls, returns more fields for the end
        self._started = self._stopped = None
        self._done = False

    def start(self):
        self._started = clock()
        self._wall = time.time()
        record = {"type": "stage", "event": "start", **self._started, "stage_id": self.id,
                  "launch_id": self.trace.launch_id, "kind": self.kind, "level": self.level,
                  "history_id": self.history_id, "question_id": self.question_id,
                  "parent_id": self.parent.id if self.parent is not None else None, **self.fields}
        if self.level in ("op", "span"):
            record["attempt"] = self.trace.next_attempt(self.kind, self.history_id, self.question_id)
        self.trace.write(record)
        return self

    def child(self, level, **fields):
        return Stage(self.trace, self.kind, level, self.history_id, self.question_id, self, fields)

    def fail(self, error):
        self.error = error
        if _is_quota(getattr(error, "code", None), _status_of(error)):
            self.quota.add("error")
            self.trace.quota.add("error")
        if getattr(error, "balance_guard", False):  # the adapter's own limit, not the provider's answer
            self.guarded = self.trace.guarded = True

    def stop(self):
        """Fix the end time; what follows (waiting for usage, balances) is not part of the stage."""
        if self._stopped is None:
            self._stopped = clock()
            self._gap = time.time() - self._wall - (self._stopped["mono_ns"] - self._started["mono_ns"]) / 1e9

    def running(self):
        return self._started is not None and self._stopped is None

    def window(self):
        """Monotonic start and end; None for what has not happened."""
        return tuple(at["mono_ns"] if at is not None else None for at in (self._started, self._stopped))

    def finish(self, seconds=None, *, status=None, **extra):
        if self._done:
            return
        self._done = True
        self.stop()
        seconds = seconds if seconds is not None else self.seconds
        if seconds is None and status != "split_launch":
            seconds = (self._stopped["mono_ns"] - self._started["mono_ns"]) / 1e9
        record = {"type": "stage", "event": "end", **self._stopped, "stage_id": self.id,
                  "status": status or ("failed" if self.error is not None else "ok"),
                  "error_class": label(type(self.error).__name__) if self.error is not None else None,
                  "seconds": seconds, **self.extra, **extra}
        if self.quota:
            record["quota_exhausted"] = True
        if self.guarded:
            record["balance_guard"] = True
        if self.local_models is not None:
            record.update(self.local_models(self))
        if abs(self._gap) > CLOCK_GAP:
            record["clock_gap_ms"] = round(self._gap * 1000)
        self.trace.write(record, sync=self.level == "op")


_TIMEOUT_KINDS = {"ConnectTimeout": "connect", "ReadTimeout": "read", "WriteTimeout": "write", "PoolTimeout": "pool"}


def timeout_kind(error):
    """"connect", "read", "write" or "pool" when `error` is a timeout of httpx (also the copy newer OpenAI SDKs
    bring, httpx2) or httpcore, else None."""
    for cls in type(error).__mro__:
        if cls.__module__.split(".")[0] in ("httpx", "httpx2", "httpcore") and cls.__name__ in _TIMEOUT_KINDS:
            return _TIMEOUT_KINDS[cls.__name__]
    return None


TIMEOUT_WHY = "接口超时，未返回用量"


def timeout_totals(path):
    """Timed-out attempts of every launch in a trace.jsonl: {"requests", "seconds" (their waits added up, None when one
    has no time), "by_kind", "with_usage" (they had reported usage before it, which is counted), "without_usage"}.
    A torn or unreadable line is skipped; no file, no timeouts."""
    total = {"requests": 0, "seconds": 0.0, "by_kind": {}, "with_usage": 0, "without_usage": 0}
    try:
        stream = Path(path).open("rb")
    except OSError:
        return total
    with stream:
        for line in stream:
            if b'"timed_out"' not in line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if not (isinstance(record, dict) and record.get("type") == "request" and record.get("event") == "end"
                    and record.get("timed_out") is True):
                continue
            total["requests"] += 1
            kind = record.get("timeout_kind") if isinstance(record.get("timeout_kind"), str) else "unknown"
            total["by_kind"][kind] = total["by_kind"].get(kind, 0) + 1
            known = record.get("usage_status") in ("reported", "interrupted") and isinstance(record.get("usage"), dict)
            total["with_usage" if known else "without_usage"] += 1
            waited = (record.get("t") or {}).get("end") if isinstance(record.get("t"), dict) else None
            total["seconds"] = None if waited is None or total["seconds"] is None or isinstance(waited, bool) \
                or not isinstance(waited, (int, float)) else total["seconds"] + waited / 1e9
    return total


class Request:
    """One HTTP attempt (or one call of an injected client). Times are nanoseconds after its arrival.
    Creating it writes the start record, or raises TraceError: then the request must not be sent."""

    def __init__(self, trace, place, *, role, path, model=None, stream=False, retry_index=None, body=None,
                 transport="http", arrived=None, retry_of=None):
        self.trace, self.place, self.role = trace, place, label(role)
        self.path = known_route(path) if path else ""
        self.id = trace.new_id("r")
        arrived = arrived or clock()
        self._arrived = arrived["mono_ns"]
        self.t = {name: None for name in ("forward", "connected", "sent", "headers", "first_token", "last_chunk")}
        self._done, self._ended = False, None
        self._tag = trace.body_tag(body) if body else None
        self.retry_index = retry_index
        stage = place.stage
        record = {"type": "request", "event": "start", **arrived, "request_id": self.id,
                  "launch_id": trace.launch_id, "stage_id": stage.id if stage is not None else None,
                  "phase_id": place.phase_id, "unit_id": place.unit_id, "attribution": place.attribution,
                  "role": self.role, "transport": transport, "path": self.path,
                  "model": label(model), "stream": bool(stream), "retry_index": retry_index,
                  "request_bytes": len(body) if body is not None else None, "body_tag": self._tag}
        if stage is None:
            record["history_id"] = place.history_id
            if place.context is not None:
                record["context"] = place.context
        previous = retry_of or trace.failed_before(self)
        self.chain_id = trace._chains.get(previous, previous) if previous else self.id
        trace._chains[self.id] = self.chain_id
        if previous is not None:
            record["retry_of"] = previous
            if retry_index is None:
                record["retry_inferred"] = True
        if not trace.write(record):
            trace.refused += 1
            raise trace.failure or TraceError("The run is over; trace.jsonl is closed")

    def chain_key(self, retry_index):
        """Attempts of one logical call share it, apart from their number."""
        stage = self.place.stage
        return self.role, self.path, stage.id if stage is not None else None, self._tag, retry_index

    def mark(self, name, at=None):
        if self.t[name] is None or name == "last_chunk":
            self.t[name] = (at if at is not None else time.monotonic_ns()) - self._arrived

    def stop(self):
        """Fix the end time when the transfer is over or has failed; reading the response comes after it."""
        if self._ended is None:
            self._ended = clock()

    def hook(self, name, info):
        """httpcore's `trace` request extension."""
        event = name.split(".", 1)[-1]
        if event in ("connect_tcp.complete", "connect_unix_socket.complete", "start_tls.complete"):
            self.t["connected"] = time.monotonic_ns() - self._arrived
        elif event == "send_request_headers.complete":
            self.mark("sent")
        elif event == "receive_response_headers.complete":
            self.mark("headers")

    def end(self, *, status=None, body=None, parsed=True, complete=True, error=None, response_bytes=None,
            headers=None, usage_status=None, **extra):
        """`body` is the parsed response; only numbers and checked labels of it are written."""
        self.stop()
        if self._done:
            return
        self._done = True
        body = body if isinstance(body, dict) else {}
        if usage_status == "not_provided":
            usage = {"usage_status": usage_status, "usage": None, "usage_raw": None}
        else:
            usage = describe_usage(body, self.path)
            if not parsed and extra.get("decode_error"):
                usage["usage_status"] = "unparsed"
            elif not complete:
                usage["usage_status"] = "interrupted"  # counts seen before the break are kept
            elif not parsed:
                usage["usage_status"] = "unparsed"
        inner = body.get("response") if isinstance(body.get("response"), dict) else body
        failed = bool(inner.get("error")) or body.get("type") in ("response.failed", "error") or body.get("stream_failed", False)
        code = _body_error_code(inner) if failed or status is None or status >= 400 else None
        if error is not None:
            code = code or error_code(getattr(error, "code", None))
            status = status or _status_of(error)
            if kind := timeout_kind(error):
                # Told apart from every other break: the attempt waited for the whole limit and got nothing more.
                extra = {"timed_out": True, "timeout_kind": kind, **extra}
                code = code or "request_timeout"
        ok = complete and error is None and not failed and (status is None or status < 400)
        at = self._ended
        self.t["end"] = at["mono_ns"] - self._arrived
        record = {"type": "request", "event": "end", **at, "request_id": self.id, "status": status,
                  "error_class": label(type(error).__name__) if error is not None else "ProviderError" if failed else None, "error_code": code,
                  "complete": bool(complete), "response_bytes": response_bytes,
                  "response_model": label(body["model"]) if isinstance(body.get("model"), str) else None,
                  "t": self.t, **usage, **extra}
        if isinstance(body.get("service_tier"), str):
            record["service_tier"] = label(body["service_tier"])
        try:
            processing = float((headers or {}).get("openai-processing-ms"))
            if math.isfinite(processing):
                record["provider_ms"] = int(processing) if processing.is_integer() else processing
        except (TypeError, ValueError):
            pass
        self.trace.request_ended(self, ok, _is_quota(code, status))
        self.trace.write(record)


class DecodeError(ValueError):
    """`reason` is written to the detail: unsupported_encoding or decode_failed."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


class _Inflate:
    """Incremental gzip (also several members) or deflate (zlib or raw), at most DECODE_STEP bytes at a time."""

    def __init__(self, gzipped):
        self._gzip, self._bits = gzipped, 31 if gzipped else 15
        self._engine, self._fresh = zlib.decompressobj(self._bits), True
        self._complete = False

    def __call__(self, data):
        while data:
            part, rest = data[:DECODE_STEP], data[DECODE_STEP:]
            try:
                out = self._engine.decompress(part, DECODE_STEP)
            except zlib.error:
                if self._gzip or not self._fresh or self._bits < 0:
                    raise DecodeError("decode_failed") from None
                self._bits, self._engine = -zlib.MAX_WBITS, zlib.decompressobj(-zlib.MAX_WBITS)
                continue
            self._fresh = False
            self._complete = self._engine.eof
            data = self._engine.unconsumed_tail + rest
            if self._engine.eof:
                data = self._engine.unused_data + rest if self._gzip else b""
                self._engine = zlib.decompressobj(self._bits)
            if out:
                yield out


def _decoders(headers):
    names = [name.strip().lower() for key, value in headers if key.lower() == "content-encoding"
             for name in value.split(",")]
    found = []
    for name in reversed(names):
        if name in ("gzip", "x-gzip", "deflate"):
            found.append(_Inflate(name != "deflate"))
        elif name not in ("", "identity"):
            raise DecodeError("unsupported_encoding")
    return found


class ResponseReader:
    """Reads a response body piece by piece in bounded memory, for what a trace needs: from an event stream the first
    generated token and the last usage, from any other body the usage near its end."""

    def __init__(self, headers):
        self.stream = any(k.lower() == "content-type" and "event-stream" in v.lower() for k, v in headers)
        self.first_token_at = self.first_token_kind = self.error = None
        self.finished = False  # the stream said that it was complete
        self._line, self._skipping = bytearray(), False
        self._tail = bytearray()
        self._found, self._last = {}, None
        try:
            self._decoders = _decoders(headers)
        except DecodeError as error:
            self._decoders, self.error = [], error.reason

    def feed(self, piece, at=None):
        """`at` is the arrival time of the piece."""
        if self.error is None:
            try:
                parts = (piece[:-8], piece[-8:]) if self._decoders and len(piece) > 8 else (piece,)
                for part in parts:
                    for text in self._decoded(part, self._decoders):
                        self._read(text, at)
            except DecodeError as error:
                self.error = error.reason

    def _decoded(self, data, decoders):
        if not decoders:
            yield data
            return
        for part in decoders[0](data):
            yield from self._decoded(part, decoders[1:])

    def _read(self, data, at):
        if not self.stream:
            self._tail += data[-TAIL_LIMIT:]
            del self._tail[:-TAIL_LIMIT]
            return
        start = 0
        while (end := data.find(b"\n", start)) >= 0:
            self._add(data[start:end])
            if not self._skipping:
                self._event(bytes(self._line), at)
            self._line, self._skipping, start = bytearray(), False, end + 1
        self._add(data[start:])

    def _add(self, part):
        if self._skipping or len(self._line) + len(part) > LINE_LIMIT:
            self._line, self._skipping = bytearray(), True  # too long to be read; the next line is read again
        else:
            self._line += part

    def _event(self, line, at):
        if line.startswith(b"event:") and line[6:].strip() in (b"error", b"response.failed"):
            self._found["stream_failed"] = True
        if not line.startswith(b"data:"):
            return
        data = line[5:].strip()
        if data == b"[DONE]":
            self.finished = True
            return
        try:
            event = json.loads(data)
        except ValueError:
            return
        if not isinstance(event, dict):
            return
        self.finished = self.finished or event.get("type") in STREAM_ENDS
        if event.get("type") in ("response.failed", "error"):
            self._found["stream_failed"] = True
        if self.first_token_at is None and (kind := _generated(event)):
            self.first_token_at, self.first_token_kind = at, kind
        inner = event["response"] if isinstance(event.get("response"), dict) else event
        if self._found.get("stream_failed") and (code := _body_error_code(inner)):
            self._found["code"] = code
        for name in ("model", "service_tier", "usage", "error"):
            if inner.get(name) is not None and (name != "model" or "model" not in self._found):
                self._found[name] = inner[name]
        self._last = True

    def result(self):
        """The usage, model, service tier and error seen so far as one body; None when nothing could be read."""
        if self.error is None and any(not decoder._complete for decoder in self._decoders):
            self.error = "decode_failed"
        if self.stream:
            if not self._skipping and self._line:
                self._event(bytes(self._line), None)
                self._line = bytearray()
            return dict(self._found) if self._last or self._found.get("stream_failed") else None
        text = self._tail.decode("utf-8", errors="replace")
        found = {name: value for name in ("usage", "model") if (value := _last_member(text, name)) is not None}
        return {**found, "from_tail": True} if isinstance(found.get("usage"), dict) else None


def _last_member(text, name):
    """The last `"name": value` of a JSON text cut off at the front. Quotes inside strings are escaped there, so
    text that merely looks like a member does not match."""
    for match in reversed(list(re.finditer(rf'(?<!\\)"{name}"\s*:\s*', text))):
        try:
            value = json.JSONDecoder().raw_decode(text, match.end())[0]
        except ValueError:
            continue
        if isinstance(value, dict if name == "usage" else str):
            return value
    return None


def _generated(event):
    """What kind of generated content an event of a stream carries, if any. Roles, empty strings and tool calls
    without a name or arguments are not content."""
    kind = event.get("type")
    if isinstance(kind, str) and kind.endswith("delta"):  # Responses API; its delta is a string
        if not event.get("delta"):
            return None
        return next((name for word, name in (("reasoning", "reasoning"), ("refusal", "refusal"),
                                             ("arguments", "tool_call")) if word in kind), "text")
    choices = event.get("choices")
    for choice in choices if isinstance(choices, list) else []:
        if not isinstance(choice, dict):
            continue
        delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
        if delta.get("content") or choice.get("text"):
            return "text"
        if delta.get("reasoning_content") or delta.get("reasoning"):
            return "reasoning"
        if delta.get("refusal"):
            return "refusal"
        calls = delta.get("tool_calls") if isinstance(delta.get("tool_calls"), list) else []
        functions = [call.get("function") for call in calls if isinstance(call, dict)] + [delta.get("function_call")]
        if any(isinstance(f, dict) and (f.get("name") or f.get("arguments")) for f in functions):
            return "tool_call"
    return None


# ---------------------------------------------------------------- the file
class Trace:
    """Context manager of one launch. `attach` opens the file; it comes before anything that can send a request.
    A failed write is kept and raised by `check()`, which the runner calls between operations, so that a result
    already paid for can still be stored. Only a request that has not been sent yet is refused at once."""

    def __init__(self, *, stop_on_quota=False):
        self.launch_id = uuid.uuid4().hex[:12]
        self.stop_on_quota = stop_on_quota
        self.failure = None
        self.quota = set()  # logical chains whose latest attempt exhausted quota
        self.guarded = False  # an adapter's own balance limit refused a write
        self.refused = 0  # requests that were not sent because their start could not be written
        self.run_id = None
        self._lock = threading.RLock()
        self._started = clock()
        self._key = os.urandom(32)  # never written: body tags are comparable inside one launch only
        self._numbers = Counter()
        self._attempts = Counter()
        self._failed = {}
        self._chains = {}
        self._known = {"history": set(), "question": set()}
        self._raw_tokens = {}
        self._fd = None
        self.extra = {}  # more fields for the launch's end record
        self.local_log = None  # the LocalLog of the running method

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._fd is not None:
            status = ("ok" if exc_type is None else exc_type.launch_status if issubclass(exc_type, StopRun)
                      else "failed" if issubclass(exc_type, Exception) else "interrupted")
            at = clock()
            self.write({"type": "launch", "event": "end", **at, "launch_id": self.launch_id, "status": status,
                        "error_class": label(exc_type.__name__) if exc_type is not None else None,
                        "seconds": (at["mono_ns"] - self._started["mono_ns"]) / 1e9, **self.extra}, sync=True)
            with self._lock:
                os.close(self._fd)
                self._fd = None
        if exc_type is None and self.failure is not None:
            raise self.failure
        return False

    def attach(self, path, *, run_id, resumed, **launch):
        """Open the file for appending and force the start of the launch to disk; raises when that fails."""
        path = Path(path)
        with self._lock:
            launches, torn = self._scan(path)
            self.run_id = run_id
            try:
                self._fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
                if torn:
                    _write(self._fd, b"\n")
            except OSError as error:
                self._fail(error)
            now = datetime.now().astimezone()
            self.write({"type": "launch", "event": "start", **self._started, "launch_id": self.launch_id,
                        "run_id": run_id, "seq": launches + 1, "resumed": bool(resumed), "boot_id": _boot_id(),
                        "timezone": {"name": now.tzname(), "utc_offset_seconds": int(now.utcoffset().total_seconds())},
                        "concurrency": {"questions": 1}, **launch})
            self._sync()
        self.check_written()

    def _scan(self, path):
        """Continue an earlier launch's numbering. A last line without its newline is a cut-off write."""
        launches, last = 0, b"\n"
        if not path.exists():
            return 0, False
        with path.open("rb") as stream:
            for line in stream:
                last = line
                if b'"type":"request"' in line or b'"type":"local_model"' in line:
                    continue
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                kind = record.get("type")
                if kind == "launch" and record.get("event") == "start":
                    launches += 1
                elif kind == "stage" and "attempt" in record:
                    self.next_attempt(record["kind"], record["history_id"], record["question_id"])
                elif kind in self._known:
                    self._known[kind].add(record[f"{kind}_id"])
        return launches, not last.endswith(b"\n")

    # ------------------------------------------------------------ writing
    now = staticmethod(clock)

    def write(self, record, sync=False):
        """Whether the record is in the file."""
        data = (json.dumps({"schema": SCHEMA, **record}, separators=(",", ":"), allow_nan=False) + "\n").encode()
        with self._lock:
            # Without a file the launch is over: a request keeps its start record only, i.e. "interrupted".
            if self.failure is not None or self._fd is None:
                return False
            try:
                _write(self._fd, data)
            except OSError as error:
                self._fail(error)
                return False
            if sync:
                self._sync()
            return True

    def _sync(self):
        if self.failure is None:
            try:
                os.fsync(self._fd)
            except OSError as error:
                self._fail(error)

    def _fail(self, error):
        if self.failure is None:
            self.failure = TraceError(f"Cannot write trace.jsonl, stopping: {type(error).__name__}: "
                                      f"{error.strerror or error}")

    def check_written(self):
        if self.failure is not None:
            raise self.failure

    def check(self):
        if (reason := self.stop_reason()) is not None:
            raise reason

    def stop_reason(self):
        """The StopRun to end the run with, or None while it may go on."""
        if self.failure is not None:
            return self.failure
        if self.stop_on_quota and self.guarded:
            return BalanceStopped("The credit balance is below the adapter's own limit min_credits_left; nothing was "
                                 "written (--stop-on-quota). Finished work is kept; continue with --resume.")
        if self.stop_on_quota and self.quota:
            return QuotaStopped("A provider reported an exhausted quota (--stop-on-quota). Finished work is kept; "
                                "continue with --resume.")
        return None

    # ------------------------------------------------------------ identities
    def new_id(self, prefix):
        with self._lock:
            self._numbers[prefix] += 1
            return f"{prefix}-{self.launch_id}-{self._numbers[prefix]}"

    def next_attempt(self, kind, history_id, question_id):
        with self._lock:
            key = (kind, question_id or history_id)
            self._attempts[key] += 1
            return self._attempts[key]

    def body_tag(self, body):
        return hmac.new(self._key, body, hashlib.sha256).hexdigest()[:16]

    def failed_before(self, request):
        """The failed attempt a request repeats. A client that numbers its attempts starts a new call with 0;
        without numbers the same body on the same route in the same stage is taken for a repetition."""
        index = request.retry_index
        if request._tag is None or index == 0:
            return None
        with self._lock:
            waiting = self._failed.get(request.chain_key(None if index is None else index - 1))
            return waiting.pop() if waiting else None

    def request_ended(self, request, ok, quota):
        with self._lock:
            if not ok and request._tag is not None:
                self._failed.setdefault(request.chain_key(request.retry_index), []).append(request.id)
            for roles in (self.quota, *([request.place.stage.quota] if request.place.stage is not None else [])):
                if quota:
                    roles.add(request.chain_id)
                else:
                    roles.discard(request.chain_id)

    # ------------------------------------------------------------ records
    def history(self, history, count):
        """Write the history once per run; returns its raw token count. `count` computes it."""
        if history.id not in self._raw_tokens:
            self._raw_tokens[history.id] = count(history)
        if history.id not in self._known["history"]:
            self._known["history"].add(history.id)
            try:
                from importlib.metadata import version
                tokenizer = version("tiktoken")
            except Exception:
                tokenizer = None
            content = json.dumps(history.to_dict(), sort_keys=True, ensure_ascii=False).encode("utf-8")
            self.write({"type": "history", **clock(), "run_id": self.run_id, "history_id": history.id,
                        "sessions": len(history.sessions), "messages": sum(len(s.messages) for s in history.sessions),
                        "raw_tokens": self._raw_tokens[history.id],
                        "tokenizer": {"name": "o200k_base", "library": "tiktoken", "version": tokenizer},
                        "content_hash": hashlib.sha256(content).hexdigest()})
        return self._raw_tokens[history.id]

    def knows_history(self, history_id):
        return history_id in self._known["history"]

    def question(self, question, seq):
        if question.id not in self._known["question"]:
            self._known["question"].add(question.id)
            self.write({"type": "question", **clock(), "run_id": self.run_id, "question_id": question.id,
                        "history_id": question.history_id, "category": question.category, "seq": seq})

    def stage(self, kind, *, level="op", history_id=None, question_id=None, parent=None, **fields):
        return Stage(self, kind, level, history_id, question_id, parent, fields)

    def request(self, place, **fields):
        """`place` is an `origin(...)` or an object that carries one."""
        return Request(self, getattr(place, "origin", place), **fields)
