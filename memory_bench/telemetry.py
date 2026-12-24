"""Latency and LLM usage telemetry (docs/spec-p3-telemetry.md).

Usage records have one shape everywhere::

    {"calls", "prompt_tokens", "completion_tokens", "cached_tokens", "cache_write_tokens", "reasoning_tokens",
     "unknown_usage_calls", "by_model": {model: {same counters}}}

plus an optional ``credits`` (past.dev). A counter is ``None`` when it is unknown.
"""

from contextlib import contextmanager
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import socket
import ssl
import statistics
import struct
import threading
import time
from urllib.parse import quote, unquote
import zlib

from .trace import MAINTENANCE, ResponseReader, TraceError, clock, label, origin, timeout_kind

FIELDS = ("calls", "prompt_tokens", "completion_tokens", "cached_tokens", "reasoning_tokens", "cache_write_tokens",
          "unknown_usage_calls")
TOKEN_FIELDS = FIELDS[1:-1]
DEFAULT_UPSTREAM = "https://api.openai.com/v1"
CAPTURE_LIMIT = 64 * 1024 * 1024
ARRIVAL_LIMIT = 100_000  # pieces of one event stream whose arrival times are kept
# Transport limits of the forwarding proxy. They are independent of the telemetry wait (spec 9.5): that one only
# bounds how long an operation waits for usage. A request is stopped when no data moves for the request timeout
# (`--request-timeout-seconds`): no byte from the upstream, no room to send to it, no free connection of the pool.
# Connection setup never takes longer than UPSTREAM_CONNECT_TIMEOUT.
DEFAULT_REQUEST_TIMEOUT = 300.0
UPSTREAM_CONNECT_TIMEOUT = 30.0
HOP_BY_HOP = {"connection", "keep-alive", "proxy-connection", "proxy-authorization", "proxy-authenticate",
              "te", "trailer", "trailers", "upgrade", "transfer-encoding"}


def check_request_timeout(value):
    """The request timeout in seconds as a float; ValueError unless it is a positive finite number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError("request timeout must be a positive finite number of seconds")
    return float(value) if isinstance(value, float) else value


# ---------------------------------------------------------------- usage records
_raw_tokens_unavailable = False
_raw_tokens_lock = threading.Lock()


def count_raw_tokens(text):
    """Fixed, ordinary-text token count; unavailable encodings are never estimated."""
    global _raw_tokens_unavailable
    os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(Path.home() / ".cache/memory-bench/tiktoken"))
    with _raw_tokens_lock:
        if _raw_tokens_unavailable:
            return None
        try:
            import tiktoken
            encoding = tiktoken.get_encoding("o200k_base")
        except Exception:
            # Do not repeat an offline download timeout for every message or unit.
            _raw_tokens_unavailable = True
            return None
    return len(encoding.encode_ordinary(text))


def history_raw_tokens(history):
    total = count_raw_tokens("")
    if total is None:
        return None
    for session in history.sessions:
        for message in session.messages:
            count = count_raw_tokens(message.content)
            if count is None:
                return None
            total += count
    return total


def empty_usage():
    return {**{field: 0 for field in FIELDS}, "by_model": {}}


def unknown_usage(credits=None):
    """Usage of an operation whose internal LLM calls are not visible (e.g. a remote service)."""
    return {**{field: None for field in FIELDS}, "by_model": {}, "credits": credits}


def _int(value):
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def normalize_usage(usage):
    """Token counts from an OpenAI-style usage object (dict); None when no token count is present."""
    if not isinstance(usage, dict):
        return None
    prompt = _int(usage.get("prompt_tokens", usage.get("input_tokens")))
    completion = _int(usage.get("completion_tokens", usage.get("output_tokens")))
    if prompt is None and completion is None:
        return None
    prompt_details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
    completion_details = usage.get("completion_tokens_details") or usage.get("output_tokens_details") or {}
    cached = _int(prompt_details.get("cached_tokens")) if isinstance(prompt_details, dict) else None
    cache_write = _int(prompt_details.get("cache_write_tokens")) if isinstance(prompt_details, dict) else None
    reasoning = _int(completion_details.get("reasoning_tokens")) if isinstance(completion_details, dict) else None
    return {"prompt_tokens": prompt or 0, "completion_tokens": completion or 0,
            "cached_tokens": cached or 0, "cache_write_tokens": cache_write or 0, "reasoning_tokens": reasoning or 0}


def usage_from_object(usage):
    """Like normalize_usage, for SDK objects (pydantic models) or dicts."""
    if usage is None:
        return None
    if not isinstance(usage, dict):
        dump = getattr(usage, "model_dump", None)
        if callable(dump):
            try:
                usage = dump()
            except Exception:
                return None
        else:
            usage = {name: getattr(usage, name, None) for name in (
                "prompt_tokens", "completion_tokens", "input_tokens", "output_tokens",
                "prompt_tokens_details", "completion_tokens_details", "input_tokens_details", "output_tokens_details")}
            for name in ("prompt_tokens_details", "completion_tokens_details", "input_tokens_details", "output_tokens_details"):
                details = usage.get(name)
                if details is not None and not isinstance(details, dict):
                    usage[name] = {key: getattr(details, key, None) for key in ("cached_tokens", "cache_write_tokens", "reasoning_tokens")}
    return normalize_usage(usage)


def add_call(record, model, tokens, prices=None):
    """Count one call (tokens=None: its usage is unknown) into a usage record, in place."""
    entry = record["by_model"].setdefault(model or "unknown", {field: 0 for field in FIELDS})
    targets = [record, entry]
    if tokens is not None:
        price = model_price(model or "unknown", prices or {}) or {}
        threshold = (price.get("long_context") or {}).get("threshold_prompt_tokens")
        tier = "long" if threshold is not None and tokens["prompt_tokens"] > threshold else "standard"
        targets.append(entry.setdefault("tiers", {}).setdefault(tier, {field: 0 for field in FIELDS}))
    for target in targets:
        if target.get("calls") is None:
            continue
        target["calls"] += 1
        if tokens is None:
            target["unknown_usage_calls"] += 1
        else:
            for field in TOKEN_FIELDS:
                target[field] += tokens.get(field, 0)


def _plus(a, b):
    return None if a is None or b is None else a + b


def add_usage(*records):
    """Sum usage records; a counter unknown in any record is unknown in the sum. None records are skipped."""
    records = [r for r in records if isinstance(r, dict)]
    total = empty_usage()
    for record in records:
        for field in FIELDS:
            total[field] = _plus(total[field], record.get(field, 0 if field == "cache_write_tokens" else None))
        for model, entry in (record.get("by_model") or {}).items():
            target = total["by_model"].setdefault(model, {field: 0 for field in FIELDS})
            for field in FIELDS:
                target[field] = _plus(target[field], entry.get(field, 0))
            # Preserve pre-P5 usage when it is summed with newly tiered records on resume.
            tiers = entry.get("tiers") or {"standard": {field: entry.get(field, 0) for field in FIELDS}}
            for tier, counts in tiers.items():
                bucket = target.setdefault("tiers", {}).setdefault(tier, {field: 0 for field in FIELDS})
                for field in FIELDS:
                    bucket[field] = _plus(bucket[field], counts.get(field, 0))
        if "credits" in record:
            total["credits"] = _plus(total.get("credits", 0), record["credits"])
    return total


def _nothing_known(usage):
    """Calls were made and none returned usage: the token counters are zeros that nobody counted."""
    calls, unknown = usage.get("calls"), usage.get("unknown_usage_calls")
    return all(isinstance(n, int) and not isinstance(n, bool) for n in (calls, unknown)) and 0 < calls <= unknown


def tokens_status(usage):
    """"none" (every call lacks usage: the tokens are not known, not 0), "lower" (some do: what is counted is a lower
    bound) or "exact"."""
    if not isinstance(usage, dict):
        return None
    if _nothing_known(usage):
        return "none"
    unknown = usage.get("unknown_usage_calls")
    return "lower" if isinstance(unknown, int) and not isinstance(unknown, bool) and unknown > 0 else "exact"


def mean_usage(records):
    """Field-wise mean over per-question usage records (None when empty or when any value is unknown). When no call of
    them returned usage the token means are None, not 0; when some did they are lower bounds (the mean
    `unknown_usage_calls` says how many calls are missing)."""
    records = [r for r in records if isinstance(r, dict)]
    if not records:
        return None
    mean = {}
    for field in FIELDS:
        values = [r.get(field) for r in records]
        mean[field] = None if any(v is None for v in values) else statistics.fmean(values)
    if any("credits" in r for r in records):
        values = [r.get("credits") for r in records]
        mean["credits"] = None if any(v is None for v in values) else statistics.fmean(values)
    if _nothing_known(add_usage(*records)):
        for field in TOKEN_FIELDS:
            mean[field] = None
    return mean


def timing(seconds):
    return {"seconds": seconds}


def stats(values):
    values = sorted(v for v in values if isinstance(v, (int, float)))
    if not values:
        return None
    # p95: linear interpolation between closest ranks.
    position = 0.95 * (len(values) - 1)
    low = values[math.floor(position)]
    p95 = low + (values[math.ceil(position)] - low) * (position - math.floor(position))
    return {"median": statistics.median(values), "p95": p95, "mean": statistics.fmean(values), "n": len(values)}


# ---------------------------------------------------------------- prices
class PriceTable(dict):
    """Effective model rates, with the provenance kept outside the model namespace."""

    def manifest(self):
        return {"snapshot": self.snapshot, "default_prices": self.defaults,
                "overrides": self.overrides, "models": dict(self)}


def _canonical_price(price, model):
    if not isinstance(price, dict):
        raise ValueError(f"--prices entry for {model} must be an object")
    price = dict(price)
    for old, new in (("prompt", "input"), ("cached", "cached_input"), ("completion", "output")):
        if old in price:
            price.setdefault(new, price.pop(old))
    for field, value in price.items():
        if field == "source":
            if not isinstance(value, str):
                raise ValueError(f"--prices entry for {model} needs a source URL")
        elif field == "long_context":
            price[field] = _canonical_price(value, model + ".long_context")
        elif field in {"input", "cached_input", "cache_write", "output", "threshold_prompt_tokens"}:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"--prices entry for {model} needs a nonnegative numeric {field}")
        else:
            raise ValueError(f"Unknown --prices field: {model}.{field}")
    return price


def _merge_price(base, override):
    merged = {**base, **override}
    if "long_context" in override:
        merged["long_context"] = {**base.get("long_context", {}), **override["long_context"]}
    return merged


def load_prices(value, *, no_default=False):
    """Load the pinned snapshot and apply field-level (including tier-level) overrides."""
    default = json.loads(Path(__file__).with_name("prices_default.json").read_text(encoding="utf-8"))
    table = PriceTable({} if no_default else default["models"])
    table.snapshot = None if no_default else default["snapshot"]
    table.defaults = not no_default
    overrides = {}
    if value is not None:
        if isinstance(value, dict):
            overrides = value
        else:
            text = value.strip()
            if not text.startswith("{"):
                text = Path(value).expanduser().read_text(encoding="utf-8")
            overrides = json.loads(text)
        if not isinstance(overrides, dict):
            raise ValueError("--prices must be a JSON object mapping model to prices")
    table.overrides = {model: _canonical_price(price, model) for model, price in overrides.items()}
    for model, price in table.overrides.items():
        table[model] = _merge_price(model_price(model, table) or {}, price)
    for model, price in table.items():
        if "input" not in price:
            raise ValueError(f"--prices entry for {model} needs a numeric input price")
        if "long_context" in price and "threshold_prompt_tokens" not in price["long_context"]:
            raise ValueError(f"--prices entry for {model} needs threshold_prompt_tokens")
    return table


def model_price(model, prices):
    if model in prices:
        return prices[model]
    return prices.get(re.sub(r"-\d{4}-\d{2}-\d{2}$", "", model))


def usage_cost(usage, prices, unpriced=None):
    """Known USD lower bound and explicit gaps; never discard the priced part."""
    total, missing = 0.0, {}
    usage = usage if isinstance(usage, dict) else unknown_usage()
    unknown = usage.get("unknown_usage_calls")
    complete = unknown == 0 and usage.get("calls") is not None
    for model, entry in sorted((usage.get("by_model") or {}).items()):
        if not entry.get("calls"):
            continue
        price = model_price(model, prices or {})
        if price is None:
            missing[model] = {field: entry.get(field) for field in FIELDS}
            if unpriced is not None:
                unpriced.add(model)
            complete = False
            continue
        # Tiers were chosen per request, never from the aggregate prompt count.
        buckets = entry.get("tiers") or {"standard": entry}
        for tier, counts in buckets.items():
            rates = _merge_price(price, price.get("long_context", {})) if tier == "long" else price
            prompt, cached, written, completion = (counts.get(f, 0) for f in
                ("prompt_tokens", "cached_tokens", "cache_write_tokens", "completion_tokens"))
            if None in (prompt, cached, written, completion):
                complete = False
                continue
            if completion and "output" not in rates:
                complete = False
                missing[model] = {field: entry.get(field) for field in FIELDS}
            total += ((prompt - cached - written) * rates["input"]
                      + cached * rates.get("cached_input", rates["input"])
                      + written * rates.get("cache_write", rates["input"])
                      + completion * rates.get("output", 0)) / 1e6
    return {"total": total, "complete": complete, "missing_models": missing, "unknown_usage_calls": unknown}


def known_usage_usd(usage, cost):
    """No dollar metric for completely unobservable usage; retain measurable lower bounds."""
    if not isinstance(usage, dict) or (usage.get("calls") is None and not usage.get("by_model")):
        return None
    return cost["total"]


def _sum_usd(values):
    values = list(values)
    return None if None in values else sum(values)


# ---------------------------------------------------------------- attribution
class RequestUsage:
    """A single arrival, retained independently of the operation's lifetime."""

    def __init__(self, targets):
        self.targets = tuple(targets)
        self.model = None
        self.recorded = False
        self.recorded_model = None
        self.origin = None  # trace attribution, set with the targets


class UsageCollector:
    """Request-arrival attribution with a bounded wait for unfinished responses."""

    def __init__(self, prices=None, *, wait_timeout=60, trace=None):
        if isinstance(wait_timeout, bool) or not math.isfinite(wait_timeout) or wait_timeout <= 0:
            raise ValueError("telemetry timeout must be a positive finite number of seconds")
        self.wait_timeout = float(wait_timeout)
        self._lock = threading.RLock()
        self._idle = threading.Condition(self._lock)
        self._pending = set()  # still waited for
        self._running = set()  # not finished yet, including those the wait has given up
        self._corrections = []
        self.prices = prices or {}
        self._current = None
        self._usage = None
        self._detail = None
        self._last_history = None
        self.late = {}
        self.unattributed = empty_usage()
        self.trace = trace
        self.background = lambda: False  # whether the method declares background work
        self.starting = False  # the method object is being created
        self._seen_background = False  # it was seen working between or across operations
        self._stage = None
        self.timed_out = 0  # requests given up by the last end()
        self.arrivals = 0  # requests that reached the proxy, whatever became of them

    def begin(self, op, detail=None, stage=None):
        with self._lock:
            # Older requests still running: the method works in the background, now and probably later.
            self._stage, self._seen_background = stage, self._seen_background or bool(self._running)
            self._current, self._usage, self._detail = op, empty_usage(), detail
            if op.startswith("ingest:"):
                self._last_history = op[len("ingest:"):]
                self.late.setdefault(self._last_history, empty_usage())

    def _wait(self, usage=None):
        deadline = time.monotonic() + self.wait_timeout
        while pending := [request for request in self._pending
                          if usage is None or request.targets[0] is usage]:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.timed_out = len(pending)
                for request in pending:
                    self._record(request, None)
                    self._pending.discard(request)
                self._idle.notify_all()
                return
            self._idle.wait(remaining)

    def end(self):
        with self._lock:
            usage = self._usage
            self._current = self._usage = self._detail = self._stage = None
            self.timed_out = 0
            # New arrivals are late; existing requests retain their original buckets.
            self._wait(usage)
            return usage

    def current(self):
        with self._lock:
            self.arrivals += 1
            if self._current is None:
                targets = [self.late[self._last_history] if self._last_history is not None else self.unattributed]
            else:
                targets = [self._usage]
                if self._detail is not None:
                    targets.extend(self._detail.targets())
            request = RequestUsage(targets)
            request.origin = self._origin()
            self._pending.add(request)
            self._running.add(request)
            return request

    def _origin(self):
        if self._current is None:
            if self._last_history is None:
                return origin(attribution="unattributed", context="method_start" if self.starting else None)
            self._seen_background = True
            return origin(history_id=self._last_history, attribution="late")
        if self._stage is None:
            return origin(attribution="unattributed")
        phase_id, unit_id = self._detail.trace_ids() if self._detail is not None else (None, None)
        # A worker's requests do not say which operation caused them. With background work, one that arrives now
        # may be left over from an earlier write, so its stage is only where it arrived.
        certain = not self._seen_background and not self.background()
        return origin(self._stage, phase_id=phase_id, unit_id=unit_id,
                      attribution="in_stage" if certain else "ambiguous")

    def uncertain(self):
        """Whether work of the method may outlast the operation that caused it."""
        return self._seen_background or self.background()

    def identify(self, request, model):
        with self._lock:
            request.model = model

    def _record(self, request, tokens):
        if request.recorded:
            return
        for target in request.targets:
            add_call(target, request.model, tokens, self.prices)
        request.recorded = True
        request.recorded_model = request.model

    def release(self, request, *, ignore=False):
        with self._lock:
            self._running.discard(request)
            if request in self._pending:
                if not ignore:
                    # Transport failures and interrupted responses have no usable usage.
                    self._record(request, None)
                self._pending.discard(request)
                self._idle.notify_all()

    def wait_idle(self):
        with self._lock:
            self._wait()

    def add(self, request, model, tokens, *, timed_out=False):
        with self._lock:
            if request not in self._running:
                return
            request.model = model
            self._running.discard(request)
            if request.recorded and timed_out and tokens is not None:
                # The stage has already checkpointed this arrival as unknown.
                self._corrections.append((request, tokens))
            self._record(request, tokens)
            self._pending.discard(request)
            self._idle.notify_all()

    def reconcile(self):
        """Replace provisional unknown calls with usage retained from timed-out responses."""
        changed = set()
        with self._lock:
            for request, tokens in self._corrections:
                for target in request.targets:
                    if target["calls"] is None:
                        continue
                    old_model = request.recorded_model or "unknown"
                    prior = target["by_model"][old_model]
                    for counters in (target, prior):
                        counters["calls"] -= 1
                        counters["unknown_usage_calls"] -= 1
                    if prior["calls"] == 0:
                        del target["by_model"][old_model]
                    add_call(target, request.model, tokens, self.prices)
                    changed.add(id(target))
            self._corrections.clear()
        return changed


class IngestDetail:
    """The same event consumer is used by local methods and the JSONL worker bridge."""

    def __init__(self, prices, usage_default=None):
        self.prices = prices
        self.usage_default = usage_default
        self.instrumented = False
        self.phase_stack = ["write"]
        self._seen_phases = {"write"}
        self.units = []
        self.unit_stack = []
        self.phases = {"write": self._phase(), "settle": self._phase()}
        self._phase_spans = []
        self.stage = None  # trace stage of the whole operation
        self._traced = {"phase": [], "unit": []}

    def trace_ids(self):
        """Stage ids of the innermost open phase and unit."""
        return tuple(self._traced[span][-1].id if self._traced[span] else None for span in ("phase", "unit"))

    def _trace(self, event):
        action, span = event["action"], event.get("span")
        if self.stage is None or span not in self._traced:
            return
        if action == "begin":
            fields = ({"phase": event["name"]} if span == "phase"
                      else {"unit_kind": label(event["kind"]), "unit_ref": label(event["id"]),
                            "raw_tokens": event.get("raw_tokens")})
            self._traced[span].append(self.stage.child(span, **fields).start())
        else:
            # Timed here on arrival; the method's own clock is kept beside it.
            self._traced[span].pop().finish(status="closed", reported_seconds=event.get("seconds"))

    def _usage(self):
        value = self.usage_default() if callable(self.usage_default) else self.usage_default
        return value if isinstance(value, dict) else empty_usage()

    def _phase(self):
        return {"seconds": 0.0, "usage": self._usage(), "api_calls": 0}

    def targets(self):
        return [self.phases[self.phase_stack[-1]]["usage"],
                *(unit["usage"] for unit in self.unit_stack)]

    def event(self, event):
        action, span = event["action"], event.get("span")
        if action == "api_call":
            self.phases[self.phase_stack[-1]]["api_calls"] += 1
            for unit in self.unit_stack:
                unit["api_calls"] += 1
            return
        self.instrumented = True
        if span == "phase":
            name = event["name"]
            if name not in ("write", "settle"):
                raise ValueError("phase must be 'write' or 'settle'")
            if action == "begin":
                self._seen_phases.add(name)
                self.phases.setdefault(name, self._phase())
                self.phase_stack.append(name)
                self._phase_spans.append(time.monotonic())
            else:
                elapsed = event.get("seconds", time.monotonic() - self._phase_spans[-1])
                self.phases[name]["seconds"] += elapsed
                self._phase_spans.pop()
                self.phase_stack.pop()
        elif span == "unit":
            if action == "begin":
                unit = {"kind": event["kind"], "id": event["id"], "raw_tokens": event.get("raw_tokens"),
                        "seconds": 0.0, "usage": self._usage(), "api_calls": 0, "_start": time.monotonic()}
                self.units.append(unit)
                self.unit_stack.append(unit)
            else:
                unit = self.unit_stack.pop()
                unit["seconds"] = event.get("seconds", time.monotonic() - unit["_start"])
                del unit["_start"]
        self._trace(event)

    def finish(self, measurement):
        for stages in self._traced.values():
            while stages:  # the worker went away inside a phase or unit
                stages.pop().finish(status="interrupted")
        settle_seconds = self.phases["settle"]["seconds"]
        self.phases["write"]["seconds"] = max(0, measurement.timing["seconds"] - settle_seconds)
        if not self.instrumented:
            self.phases["write"]["usage"] = measurement.usage
        if "settle" not in self._seen_phases:
            self.phases["settle"]["usage"] = empty_usage()
        for unit in self.units:
            unit.pop("_start", None)
            unit["calls"] = unit["api_calls"] or unit["usage"].get("calls")
            unit["cost_usd"] = usage_cost(unit["usage"], self.prices)
            unit["usd"] = known_usage_usd(unit["usage"], unit["cost_usd"])
        if "credits" in (measurement.usage or {}):
            # Credits belong to the whole operation; do not invent a phase split.
            for phase in self.phases.values():
                if phase["usage"] is measurement.usage:
                    # The operation's own record (still read for its credits), and no request books into it.
                    phase["usage"] = {k: v for k, v in phase["usage"].items() if k != "credits"}
                else:
                    # In place: running requests keep booking (and correcting) into these same dicts.
                    phase["usage"].pop("credits", None)

    def as_dict(self):
        return {"units": self.units, "phases": {**self.phases,
                "settle": self.phases["settle"] if self.instrumented else None},
                "settle_measured": self.instrumented}


class Measurement:
    def __init__(self):
        self.timing = None
        self.usage = None


@contextmanager
def measure_op(collector, op, *, usage_default=None, credits=None, detail=None, stage=None):
    """Time an operation and collect its proxied usage; credits() returns a balance (or raises).
    `stage`, a trace stage, is started and finished with the operation."""
    before = _balance(credits) if credits is not None else None
    if stage is not None:
        stage.start()
        if detail is not None:
            detail.stage = stage
    if collector is not None:
        collector.begin(op, detail, stage)
    m = Measurement()
    m.detail = detail
    start = time.monotonic()
    try:
        yield m
    except BaseException as error:
        if stage is not None:
            stage.fail(error)
        raise
    finally:
        m.timing = timing(time.monotonic() - start)
        if stage is not None:
            stage.stop()
        if collector is not None:
            m.usage = collector.end()
        elif credits is not None:
            after = _balance(credits)
            spent = before - after if before is not None and after is not None else None
            m.usage = unknown_usage(spent)
        else:
            m.usage = usage_default() if callable(usage_default) else usage_default
        if detail is not None:
            detail.finish(m)
        if stage is not None:
            if collector is not None and collector.timed_out:
                stage.extra["requests_running"] = collector.timed_out
            if isinstance(m.usage, dict) and "credits" in m.usage:
                stage.extra["credits"] = m.usage["credits"]
            stage.finish(m.timing["seconds"])


def _balance(credits):
    try:
        value = credits()
    except Exception:
        return None
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


# ---------------------------------------------------------------- counting proxy
def _decode(body, encoding):
    encoding = (encoding or "").strip().lower()
    if encoding in ("", "identity"):
        return body
    if encoding in ("gzip", "x-gzip"):
        return gzip.decompress(body)
    if encoding == "deflate":
        try:
            return zlib.decompress(body)
        except zlib.error:
            return zlib.decompress(body, -zlib.MAX_WBITS)
    if encoding == "br":
        import brotli  # optional; ImportError -> usage unknown
        return brotli.decompress(body)
    raise ValueError(f"unsupported encoding {encoding}")


def _decoded(headers, body):
    encodings = [v for k, v in headers if k.lower() == "content-encoding"]
    for encoding in reversed(",".join(encodings).split(",") if encodings else []):
        body = _decode(body, encoding)
    return body


def _find_usage(obj):
    if not isinstance(obj, dict):
        return None, None
    model = obj.get("model") if isinstance(obj.get("model"), str) else None
    usage = normalize_usage(obj.get("usage"))
    if usage is None and isinstance(obj.get("response"), dict):  # Responses API stream events
        inner, inner_model = _find_usage(obj["response"])
        return inner, inner_model or model
    return usage, model


def parse_response_usage(headers, body):
    """(tokens or None, response model or None) from a complete upstream response body."""
    return inspect_response(headers, body)[:2]


def inspect_response(headers, body):
    """parse_response_usage plus what the trace needs: the parsed body, or for an event stream the last event with
    usage (else the last one); None when the body cannot be read."""
    try:
        text = _decoded(headers, body).decode("utf-8")
    except Exception:
        return None, None, None
    content_type = ",".join(v for k, v in headers if k.lower() == "content-type").lower()
    if "event-stream" in content_type or text.lstrip().startswith(("data:", "event:")):
        found, model, last, with_usage = None, None, None, None
        for line in text.splitlines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if not data or data == "[DONE]":
                continue
            try:
                event = json.loads(data)
            except ValueError:
                continue
            usage, event_model = _find_usage(event)
            if isinstance(event, dict):
                last = event
                inner = event["response"] if isinstance(event.get("response"), dict) else event
                if inner.get("usage") is not None:
                    with_usage = inner
            model = model or event_model
            if usage is not None:
                found = usage
        described = with_usage or last
        return found, model, {"model": model, **described} if described is not None else None
    try:
        parsed = json.loads(text)
    except ValueError:
        return None, None, None
    return (*_find_usage(parsed), parsed if isinstance(parsed, dict) else None)


def _read_captured(headers, captured, arrivals):
    """A ResponseReader over the bytes captured so far, each with its arrival time."""
    reader, position = ResponseReader(headers), 0
    for size, at in arrivals or [(len(captured), None)]:
        reader.feed(bytes(memoryview(captured)[position:position + size]), at)
        position += size
    return reader


def _decode_problem(headers, reader, captured, whole):
    """Why a body could not be decoded, or None when it could (and is unreadable for another reason). `whole`: every
    byte of the response is in `captured`."""
    if reader is None:
        reader = _read_captured(headers, captured, None)
        reader.result()  # notices a body that ends too early
    if reader.error == "decode_failed" and whole:
        try:
            _decoded(headers, bytes(captured))
            return None  # e.g. padding after the end, which the incremental reader does not accept
        except Exception:
            pass
    return reader.error


def _retry_index(headers):
    """The attempt number newer OpenAI SDKs send; None when the client does not say."""
    value = headers.get("x-stainless-retry-count")
    return int(value) if value is not None and value.isascii() and value.isdigit() and len(value) < 6 else None


class _TrackedStream:
    """A network stream of an upstream connection that the proxy can cut. TLS replaces the socket (the old one gives up
    its descriptor to the new one), so the stream registers the new socket again, and holds a twin of the old one while
    the handshake runs; both ends of the handshake are checked against a close that came meanwhile."""

    def __init__(self, inner, proxy):
        self._inner, self._proxy = inner, proxy

    def read(self, *args, **kwargs):
        return self._inner.read(*args, **kwargs)

    def write(self, *args, **kwargs):
        return self._inner.write(*args, **kwargs)

    def close(self):
        return self._inner.close()

    def get_extra_info(self, *args, **kwargs):
        return self._inner.get_extra_info(*args, **kwargs)

    def start_tls(self, *args, **kwargs):
        import httpcore

        sock = self._inner.get_extra_info("socket")
        # A twin is another descriptor of the same connection: shutting it down also stops the handshake that
        # runs on the descriptor SSL took over. (An SSL socket needs none: TLS over it keeps its descriptor.)
        twin = sock.dup() if sock is not None and not isinstance(sock, ssl.SSLSocket) else None
        try:
            if twin is not None and not self._proxy._track(twin):
                self._inner.close()
                raise httpcore.ConnectError("the counting proxy is closing")
            try:
                stream = self._inner.start_tls(*args, **kwargs)
            finally:
                if twin is not None:
                    self._proxy._untrack(twin)
        finally:
            if twin is not None:
                twin.close()
        if not self._proxy._track(stream.get_extra_info("socket")):
            stream.close()
            raise httpcore.ConnectError("the counting proxy is closing")
        return _TrackedStream(stream, self._proxy)

    def __getattr__(self, name):
        return getattr(self._inner, name)


class _TrackedBackend:
    """The upstream connections' network backend: keeps their sockets, so that closing the proxy can wake a request that
    waits on one, and sets up no new connection once the proxy is closing (queued requests then fail instead of
    going upstream)."""

    def __init__(self, inner, proxy):
        self._inner, self._proxy = inner, proxy

    def connect_tcp(self, *args, **kwargs):
        import httpcore

        proxy = self._proxy
        with proxy._idle:
            if proxy._closing.is_set():
                raise httpcore.ConnectError("the counting proxy is closing")
            proxy._connecting += 1
            proxy._idle.notify_all()
        try:
            stream = self._inner.connect_tcp(*args, **kwargs)
        finally:
            with proxy._idle:
                proxy._connecting -= 1
        if not proxy._track(stream.get_extra_info("socket")):
            stream.close()
            raise httpcore.ConnectError("the counting proxy is closing")
        return _TrackedStream(stream, proxy)

    def __getattr__(self, name):
        return getattr(self._inner, name)


class CountingProxy:
    """Loopback HTTP proxy: /u/<role>/<rest> -> <role upstream base_url>/<rest>, forwarded unchanged."""

    def __init__(self, collector, upstreams, request_timeout=DEFAULT_REQUEST_TIMEOUT, max_connections=100):
        import httpx

        self.request_timeout = check_request_timeout(request_timeout)
        self.collector = collector
        self.upstreams = {role: (base or DEFAULT_UPSTREAM).rstrip("/") for role, base in upstreams.items()}
        # Every wait of the upstream connection is bounded, none by the length of the whole call: a stream may run for
        # as long as data keeps coming. cognify and consolidation calls that are silent for longer than the limit
        # are stopped too (raise --request-timeout-seconds for them).
        limit = self.request_timeout
        self._client = httpx.Client(timeout=httpx.Timeout(connect=min(UPSTREAM_CONNECT_TIMEOUT, limit), read=limit,
                                                          write=limit, pool=limit),
                                    limits=httpx.Limits(max_connections=max_connections), follow_redirects=False)
        self._httpx = httpx
        self._live = set()  # connections of clients that are being served
        self._live_lock = threading.Lock()
        self._closing = threading.Event()
        self._upstream = []  # sockets of the connections to the upstream
        self._active = 0  # requests being handled
        self._connecting = 0  # system connects that may outlive close
        self._idle = threading.Condition(self._live_lock)
        # The default transport and every transport mounted for a system proxy (HTTP_PROXY, HTTPS_PROXY, ALL_PROXY).
        transports = [getattr(self._client, "_transport", None), *getattr(self._client, "_mounts", {}).values()]
        wrapped = set()
        for transport in transports:
            pool = getattr(transport, "_pool", None)
            if pool is not None and id(pool) not in wrapped and hasattr(pool, "_network_backend"):
                wrapped.add(id(pool))
                pool._network_backend = _TrackedBackend(pool._network_backend, self)
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def setup(self):
                super().setup()
                # Also how long a client may keep a connection idle, or leave a response unread.
                self.connection.settimeout(proxy.request_timeout)
                with proxy._live_lock:
                    proxy._live.add(self.connection)

            def finish(self):
                with proxy._live_lock:
                    proxy._live.discard(self.connection)
                super().finish()

            def log_message(self, *args):
                pass

            def _handle(self):
                proxy._forward(self)

            do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = do_HEAD = do_OPTIONS = _handle

        class Server(ThreadingHTTPServer):
            daemon_threads = True

            def handle_error(self, request, client_address):
                pass  # never print request details (headers carry API keys)

        self.server = Server(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self._thread = threading.Thread(target=self.server.serve_forever, name="mb-counting-proxy", daemon=True)

    def _track(self, sock):
        """Keep a socket of an upstream connection to cut it when the proxy closes; False (not kept) once it is
        closing. Decided under the lock that the close takes its list under."""
        with self._live_lock:
            if self._closing.is_set():
                return False
            self._upstream = [s for s in self._upstream if s.fileno() != -1]
            if sock is not None and sock not in self._upstream:
                self._upstream.append(sock)
            return True

    def _untrack(self, sock):
        with self._live_lock:
            self._upstream = [s for s in self._upstream if s is not sock]

    def base_url(self, role):
        return f"http://127.0.0.1:{self.port}/u/{quote(role, safe='')}"

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        with self._idle:
            self._closing.set()
        if self._thread.is_alive():
            self.server.shutdown()
        self.server.server_close()
        # A request that still waits must not hold anything up: its client is cut off at once (a closed socket would
        # not wake a thread that waits on it), and so are the upstream connections.
        with self._live_lock:
            waiting = [*self._live, *self._upstream]
        for connection in waiting:
            try:
                # The socket class's own shutdown: an SSL socket's would first drop its TLS state under the reader.
                socket.socket.shutdown(connection, socket.SHUT_RDWR)
            except OSError:
                pass
        self._client.close()
        # Drain handlers that can still book a response. A system connect may return later;
        # the network backend closes its socket before httpcore can send on it.
        with self._idle:
            self._idle.wait_for(lambda: self._active == self._connecting, timeout=10)

    @staticmethod
    def _read_body(handler):
        """(body, was_chunked); ConnectionError if the client goes away before the body is complete,
        ValueError for a malformed framing."""
        rfile = handler.rfile
        if "chunked" in (handler.headers.get("Transfer-Encoding") or "").lower():
            body = bytearray()
            while True:
                line = rfile.readline()
                if not line:
                    raise ConnectionError("client closed the connection during the request body")
                size = int(line.split(b";")[0].strip() or b"0", 16)
                if size < 0:
                    raise ValueError("negative chunk size")
                if size == 0:
                    while rfile.readline() not in (b"\r\n", b"\n", b""):
                        pass
                    return bytes(body), True
                data = rfile.read(size)
                if len(data) < size:
                    raise ConnectionError("client closed the connection during the request body")
                body += data
                rfile.readline()
        length = int(handler.headers.get("Content-Length") or 0)
        if length < 0:
            raise ValueError("negative Content-Length")
        body = rfile.read(length) if length else b""
        if len(body) < length:
            raise ConnectionError("client closed the connection during the request body")
        return body, False

    def _forward(self, handler):
        op = self.collector.current()  # attribution is fixed when the request arrives
        op.arrived = clock()
        op.trace = None
        with self._live_lock:
            self._active += 1
        try:
            self._forward_captured(handler, op)
        except BaseException as error:
            if op.trace is not None:
                op.trace.stop()
                timed_out = timeout_kind(error) is not None
                partial = op.partial() if op.partial is not None else {}
                op.trace.end(complete=False, error=error, **({"timeout_seconds": self.request_timeout}
                                                             if timed_out else {}), **partial)
                body = partial.get("body")
                if timed_out and isinstance(body, dict):
                    # Usage that came before the silence is real: it is counted (the other breaks stay unknown).
                    tokens, response_model = _find_usage(body)
                    if tokens is not None:
                        self.collector.add(op, op.model or response_model, tokens, timed_out=True)
            raise
        finally:
            self.collector.release(op)
            with self._idle:
                self._active -= 1
                self._idle.notify_all()

    def _forward_captured(self, handler, op):
        match = re.match(r"^/u/([^/?#]+)(.*)$", handler.path, re.S)
        role = unquote(match.group(1)) if match else None
        rest = match.group(2) if match else ""
        try:
            body, was_chunked = self._read_body(handler)
        except ValueError:
            # Malformed request framing: nothing reached the upstream, so it is not a call.
            self.collector.release(op, ignore=True)
            handler.close_connection = True
            handler.send_error(400, "Malformed request body")
            return
        except OSError:
            # The client went away before its request was complete; it was never sent upstream.
            self.collector.release(op, ignore=True)
            handler.close_connection = True
            return
        if role not in self.upstreams or (rest and rest[0] not in "/?"):
            self.collector.release(op, ignore=True)
            handler.send_error(404, "Unknown proxy route")
            return
        if self._closing.is_set():
            self.collector.release(op, ignore=True)
            handler.close_connection = True
            handler.send_error(503, "The counting proxy is closing")
            return
        headers = [(k, v) for k, v in handler.headers.items()
                   if k.lower() not in HOP_BY_HOP and k.lower() != "host"
                   and not (was_chunked and k.lower() == "content-length")]
        model, stream = None, False
        try:
            request_json = json.loads(body) if body else None
            if isinstance(request_json, dict):
                stream = request_json.get("stream") is True
                if isinstance(request_json.get("model"), str):
                    model = request_json["model"]
        except (ValueError, UnicodeDecodeError):
            pass
        trace = self.collector.trace
        self.collector.identify(op, model)
        op.partial = None  # what is known of a response that broke off
        try:
            url = self._httpx.URL(self.upstreams[role] + rest)
            if trace is not None:
                op.trace = trace.request(op, role=role, path=url.path, model=model, stream=stream, body=body,
                                         retry_index=_retry_index(handler.headers), arrived=op.arrived)
                op.trace.mark("forward")
            request = self._httpx.Request(handler.command, url, headers=headers,
                                          content=body if (body or handler.command not in ("GET", "HEAD")) else None,
                                          extensions={"trace": op.trace.hook} if op.trace is not None else None)
            if self._closing.is_set():  # last check before the send, for pools whose connects are not tracked
                raise self._httpx.ConnectError("the counting proxy is closing")
            response = self._client.send(request, stream=True)
        except TraceError:
            # The run is about to stop: a call whose detail would be lost is not sent, so it is not counted either.
            # Status 400 keeps clients from trying again.
            self.collector.release(op, ignore=True)
            handler.send_error(400, "Run detail cannot be written")
            return
        except self._httpx.TimeoutException as error:
            # Nothing has been sent to the client yet: a 504 lets it retry by its own rules.
            kind = timeout_kind(error)
            if op.trace is not None:
                op.trace.end(complete=False, error=error, timeout_seconds=self.request_timeout, sent_status=504)
            self._send_timeout(handler, kind)
            return
        except Exception as error:
            if op.trace is not None:
                op.trace.end(complete=False, error=error)
            handler.send_error(502, f"Upstream unreachable: {type(error).__name__}")
            return
        try:
            self._relay(handler, op, model, response)
        finally:
            response.close()

    def _send_timeout(self, handler, kind):
        body = json.dumps({"error": {"message": f"The upstream sent no data for {self.request_timeout:g} s ({kind})",
                                     "type": "upstream_error", "code": "upstream_timeout"}}).encode()
        try:
            handler.send_response(504)
            for key, value in (("Content-Type", "application/json"), ("Content-Length", str(len(body))),
                               ("X-Memory-Bench-Timeout", kind)):
                handler.send_header(key, value)
            handler.end_headers()
            handler.wfile.write(body)
            handler.wfile.flush()
        except OSError:
            handler.close_connection = True

    @staticmethod
    def _reset(handler):
        """Break the connection of a response that was started and cannot be finished. A reset, not an orderly close:
        a body without a length would otherwise end like a complete one."""
        handler.close_connection = True
        try:
            sock = handler.connection
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            handler.wfile.close()
            handler.rfile.close()
            sock.close()
        except (OSError, ValueError):
            pass

    def _relay(self, handler, op, model, response):
        raw_headers = [(k.decode("latin-1"), v.decode("latin-1")) for k, v in response.headers.raw]
        chunked = any(k.lower() == "transfer-encoding" and "chunked" in v.lower() for k, v in raw_headers)
        length = None
        if not chunked:
            lengths = [v for k, v in raw_headers if k.lower() == "content-length"]
            if lengths:
                try:
                    length = int(lengths[0])
                except ValueError:
                    length = None
        status = response.status_code
        no_body = handler.command == "HEAD" or status in (204, 304) or 100 <= status < 200
        writable = True

        def write(data):
            nonlocal writable
            if not writable or not data:
                return
            try:
                handler.wfile.write(data)
                handler.wfile.flush()
            except OSError:
                writable = False

        try:
            handler.send_response_only(status, response.reason_phrase or None)
            for key, value in raw_headers:
                if key.lower() not in ("connection", "keep-alive"):
                    handler.send_header(key, value)
            if not no_body and not chunked and length is None:
                handler.close_connection = True
            handler.end_headers()
        except OSError:
            writable = False
        captured = bytearray()
        overflow = False
        held = b""
        sent = received = 0
        # For the trace. Nothing is parsed while the response is running: the arrival times are kept and the captured
        # bytes are read afterwards. Only beyond the two limits is it read on the way, in bounded memory.
        arrivals, reader = [], None

        def described(complete):
            nonlocal reader
            found, parsed = {}, None
            whole = complete and not overflow and not is_stream
            if whole:
                parsed = inspected[2]
            else:
                if reader is None:
                    reader = _read_captured(raw_headers, captured, arrivals)
                parsed = reader.result()
            if is_stream and reader.first_token_at is not None:
                op.trace.mark("first_token", reader.first_token_at)
                found["first_token_kind"] = reader.first_token_kind
            if received and (reason := _decode_problem(raw_headers, reader, captured,
                                                        complete and not overflow)):
                found["decode_error"] = reason
            if parsed is not None and parsed.pop("from_tail", None):
                found["usage_from_tail"] = True
            return {"status": status, "body": parsed, "parsed": parsed is not None or received == 0,
                    "response_bytes": received, "headers": response.headers, **found}

        is_stream = ResponseReader(raw_headers).stream
        op.partial = lambda: described(False)

        def pieces():
            try:
                yield from response.iter_raw()
            except self._httpx.TimeoutException:
                # No terminating chunk and no held-back bytes follow: the client must see a broken response.
                self._reset(handler)
                raise

        for piece in ([] if no_body else pieces()):
            if not piece:
                continue
            received += len(piece)
            at = time.monotonic_ns()
            if op.trace is not None:
                op.trace.mark("last_chunk", at)
                if reader is None and not overflow and (len(captured) + len(piece) > CAPTURE_LIMIT
                                                        or len(arrivals) >= ARRIVAL_LIMIT):
                    reader, arrivals = _read_captured(raw_headers, captured, arrivals), []
                if reader is not None:
                    reader.feed(piece, at)
                elif is_stream:
                    arrivals.append((len(piece), at))
            if not overflow:
                if len(captured) + len(piece) > CAPTURE_LIMIT:
                    overflow = True
                    captured = bytearray()
                else:
                    captured += piece
            if chunked:
                write(f"{len(piece):x}\r\n".encode() + piece + b"\r\n")
            elif length is not None and sent + len(piece) >= length:
                # Hold back the final bytes until the usage is recorded, so the method cannot
                # return from its operation before its call is counted.
                held += piece
            else:
                write(piece)
                sent += len(piece)
        if op.trace is not None:
            op.trace.stop()
        inspected = (None, None, None) if overflow else inspect_response(raw_headers, bytes(captured))
        tokens, response_model = inspected[:2]
        if op.trace is not None:
            found = described(True)
            # A body that ends with the connection cannot tell a break from its end; the stream itself can.
            broken = found.get("decode_error") == "decode_failed" or (
                is_stream and not chunked and length is None and found.get("decode_error") is None
                and not reader.finished)
            # Before the usage is booked and the last bytes are released, so it precedes the operation's end.
            op.trace.end(**found, complete=not broken, **({} if writable else {"client_gone": True}))
        self.collector.add(op, model or response_model, tokens)
        if chunked and not no_body:
            write(b"0\r\n\r\n")
        write(held)
        if not writable:
            handler.close_connection = True


# ---------------------------------------------------------------- summary
def _sum_timings(results):
    values = [r.get("timing") for r in results]
    if not values or any(not isinstance(v, dict) or not isinstance(v.get("seconds"), (int, float)) for v in values):
        return None
    return sum(v["seconds"] for v in values)


def _seconds(row, field="timing"):
    value = (row or {}).get(field)
    return value.get("seconds") if isinstance(value, dict) and isinstance(value.get("seconds"), (int, float)) else None


def judge_results(judgement):
    return [judgement[f] for f in ("primary", "secondary", "native")
            if isinstance((judgement or {}).get(f), dict)]


def _attempts(rows):
    return [attempt for row in rows for attempt in [*row.get("previous_attempts", []), row]]


def _metric(parts, prices):
    """Aggregate phase records without mixing times, token counts and USD completeness."""
    usages = [part.get("usage") for part in parts]
    usage = add_usage(*(u if isinstance(u, dict) else unknown_usage() for u in usages))
    seconds = [p.get("seconds") for p in parts]
    cost = usage_cost(usage, prices)
    tokens = None if usage.get("prompt_tokens") is None or usage.get("completion_tokens") is None \
        or _nothing_known(usage) else (usage["prompt_tokens"] + usage["completion_tokens"])
    api_calls = sum(p.get("api_calls", 0) for p in parts)
    return {"usage": usage, "tokens": tokens, "tokens_status": tokens_status(usage), "calls": api_calls or usage.get("calls"),
            "seconds": None if None in seconds else sum(seconds),
            "usd": known_usage_usd(usage, cost), "cost_usd": cost}


def _row_part(row, prefix=""):
    return {"usage": row.get(prefix + "usage"), "seconds": _seconds(row, prefix + "timing")}


def _build_parts(rows, phase):
    parts = []
    for row in rows:
        if isinstance(row.get("phases"), dict):
            if row["phases"].get(phase) is not None:
                parts.append(row["phases"][phase])
        elif phase == "write":
            parts.append(_row_part(row))
    return parts


def _percentiles(values):
    result = stats(values)
    return {"mean": result["mean"], "p50": result["median"], "p95": result["p95"]} if result else None


def _lower_bound(metrics):
    """(sum of the known USD parts or None when none is known, whether every part is fully known)."""
    known = [m["usd"] for m in metrics if m["usd"] is not None]
    complete = all(m["usd"] is not None and (m.get("cost_usd") or {}).get("complete", False) for m in metrics)
    return (sum(known) if known else None), complete


def cost_breakdown(questions, stages, ingest_rows, prices):
    attempts = _attempts(ingest_rows)
    builds = [r for r in attempts if not r.get("cached")]
    restores = [r for r in attempts if r.get("cached")]
    cold_rows = []
    for row in ingest_rows:
        if row.get("cached"):
            cold = row.get("cold_build")
            if not isinstance(cold, dict) and isinstance(row.get("original_usage"), dict):
                cold = {"usage": row["original_usage"], "timing": row.get("original_timing")}
            cold_rows.append(cold if isinstance(cold, dict) else {})
        else:
            cold_rows.append(row)
    measured = any(r.get("settle_measured") for r in attempts + cold_rows)
    result = {name: _metric(_build_parts(builds, name), prices) for name in ("write", "settle")}
    if not measured:
        result["settle"] = None
    result["restore"] = _metric([_row_part(r) for r in restores], prices)
    recalls = [stages["recall"].get(q.id) for q in questions]
    answers = [stages["answers"].get(q.id) for q in questions]
    judges = [r for q in questions for r in judge_results(stages["judgements"].get(q.id))]
    result["recall"] = _metric([_row_part(r) for r in recalls if r and "usage" in r], prices)
    result["native"] = _metric([_row_part(r, "native_") for r in recalls if r and "native_usage" in r], prices)
    result["reader"] = _metric([_row_part(r) for r in answers if r and "usage" in r], prices)
    result["judge"] = _metric([_row_part(r) for r in judges if "usage" in r], prices)
    cold = {name: _metric(_build_parts(cold_rows, name), prices) for name in ("write", "settle")}
    cold_measured = any(r.get("settle_measured") for r in cold_rows)
    if not cold_measured:
        cold["settle"] = None
    cold["histories"] = len(ingest_rows)
    cold["units"] = [unit for row in cold_rows for unit in row.get("units", [])]
    for index, unit in enumerate(cold["units"]):
        cost = usage_cost(unit.get("usage"), prices)
        cold["units"][index] = {**unit, "cost_usd": cost, "usd": known_usage_usd(unit.get("usage"), cost)}
    cold["usage"] = add_usage(cold["write"]["usage"], (cold.get("settle") or {}).get("usage"))
    cold["cost_usd"] = usage_cost(cold["usage"], prices)
    cold["usd"] = known_usage_usd(cold["usage"], cold["cost_usd"])
    raw_counts = [r.get("raw_tokens") for r in ingest_rows]
    raw = sum(raw_counts) if raw_counts and None not in raw_counts else None
    cold_tokens = cold["write"]["tokens"]
    if cold.get("settle"):
        settle_tokens = cold["settle"]["tokens"]
        cold_tokens = None if cold_tokens is None or settle_tokens is None else cold_tokens + settle_tokens
    result["raw_tokens"] = raw
    result["maintenance_ratio"] = cold_tokens / raw if raw and cold_tokens is not None else None
    result["per_1k_raw_tokens_usd"] = cold["usd"] * 1000 / raw if raw and cold["usd"] is not None else None
    result["per_history_usd"] = cold["usd"] / len(ingest_rows) if ingest_rows and cold["usd"] is not None else None
    unit_usds = [u["usd"] for u in cold["units"]]
    result["per_unit_usd"] = _percentiles(unit_usds) if None not in unit_usds else None
    result["per_unit_seconds"] = _percentiles([u.get("seconds") for u in cold["units"]])
    # Spec 1.6 lower bound: a stage whose usage is unknown (e.g. past.dev recall) keeps usd=None, but the
    # per-question totals keep every known part and are flagged incomplete instead of becoming null.
    question_parts = [result[name] for name in ("recall", "native", "reader")]
    build_parts = [result["write"]] + ([result["settle"]] if result.get("settle") is not None else [])
    question_total, question_complete = _lower_bound(question_parts)
    amortized, amortized_complete = _lower_bound(question_parts + build_parts)
    succeeded = sum(1 for recall, answer in zip(recalls, answers) if recall and recall.get("status") == "ok"
                    and answer and answer.get("status") == "ok")
    result["per_question"] = {}
    for key, denominator in (("planned", len(questions)), ("succeeded", succeeded)):
        result["per_question"][key] = {"questions": denominator,
            "recall_usd": result["recall"]["usd"] / denominator
                          if denominator and result["recall"]["usd"] is not None else None,
            "total_usd": question_total / denominator if denominator and question_total is not None else None,
            "amortized_total_usd": amortized / denominator if denominator and amortized is not None else None,
            "complete": question_complete, "amortized_complete": amortized_complete}
    return result, cold, {"settle_measured": measured,
        "settle_overlap": any(r.get("settle_overlap", False) for r in attempts),
        "raw_tokens_measured": raw is not None}


def summarize(questions, stages, ingest_rows, unattributed, prices):
    recall_seconds, answer_seconds, judge_seconds = [], [], []
    method_q, reader_q, judge_q = [], [], []
    method_total, reader_total, judge_total = [], [], []
    with_timing = 0
    for question in questions:
        recall = stages["recall"].get(question.id)
        answer = stages["answers"].get(question.id)
        judgement = stages["judgements"].get(question.id)
        seconds = _seconds(recall)
        if seconds is not None:
            with_timing += 1
            recall_seconds.append(seconds)
        if recall and isinstance(recall.get("usage"), dict):
            parts = [recall["usage"]] + ([recall["native_usage"]] if isinstance(recall.get("native_usage"), dict) else [])
            method_q.append(add_usage(*parts))
            method_total.extend(parts)
        elif recall and isinstance(recall.get("native_usage"), dict):
            method_total.append(recall["native_usage"])
        if _seconds(answer) is not None:
            answer_seconds.append(_seconds(answer))
        if answer and isinstance(answer.get("usage"), dict):
            reader_q.append(answer["usage"])
            reader_total.append(answer["usage"])
        results = judge_results(judgement)
        if results:
            total = _sum_timings(results)
            if total is not None:
                judge_seconds.append(total)
            usages = [r.get("usage") for r in results]
            if all(isinstance(u, dict) for u in usages):
                judge_q.append(add_usage(*usages))
            judge_total.extend(u for u in usages if isinstance(u, dict))
    attempts = _attempts(ingest_rows)
    ingest_usages = [row.get("usage") for row in attempts if isinstance(row.get("usage"), dict)]
    ingest_seconds = [_seconds(row) for row in attempts if _seconds(row) is not None]
    original = [_seconds(row, "original_timing") if row.get("cached") else _seconds(row) for row in ingest_rows]
    totals = {
        "method": add_usage(*ingest_usages, *method_total, *(r.get("late") for r in attempts)),
        "reader": add_usage(*reader_total),
        "judge": add_usage(*judge_total),
        "unattributed": unattributed,
    }
    credit_records = [r for r in ingest_usages + method_total if "credits" in r]
    credits = None
    if credit_records:
        values = [r["credits"] for r in credit_records]
        credits = None if any(v is None for v in values) else sum(values)
    summary = {
        "ingest": {"histories": len(ingest_rows), "cached": sum(1 for r in ingest_rows if r.get("cached")),
                   "seconds": sum(ingest_seconds) if ingest_seconds else None,
                   "original_seconds": None if not original or None in original else sum(original),
                   "usage": add_usage(*ingest_usages)},
        "per_question": {
            "recall_seconds": stats(recall_seconds), "answer_seconds": stats(answer_seconds),
            "judge_seconds": stats(judge_seconds),
            "method_usage_mean": mean_usage(method_q), "reader_usage_mean": mean_usage(reader_q),
            "judge_usage_mean": mean_usage(judge_q),
        },
        "totals": totals,
        "credits": credits,
        "coverage": {"questions_with_timing": with_timing, "questions": len(questions)},
        "cost_usd": None,
    }
    buckets = {"method": usage_cost(add_usage(totals["method"], unattributed), prices),
               "reader": usage_cost(totals["reader"], prices), "judge": usage_cost(totals["judge"], prices)}
    summary["cost_usd"] = usage_cost(add_usage(*totals.values()), prices)
    summary["cost_usd_by_bucket"] = {**{k: v["total"] for k, v in buckets.items()},
                                      "total": summary["cost_usd"]["total"]}
    summary["unpriced_models"] = sorted(summary["cost_usd"]["missing_models"])
    summary["prices"] = prices.manifest() if isinstance(prices, PriceTable) else {"models": prices}
    breakdown, cold, coverage = cost_breakdown(questions, stages, ingest_rows, prices)
    summary["cost_breakdown"], summary["cold_build"] = breakdown, cold
    # The compatibility ingest aggregate is write + settle; restore is an independent real expense.
    phases = [breakdown["write"], breakdown["settle"]]
    phases = [phase for phase in phases if phase is not None]
    summary["ingest"]["usage"] = add_usage(*(phase["usage"] for phase in phases))
    seconds = [phase["seconds"] for phase in phases]
    summary["ingest"]["seconds"] = None if None in seconds else sum(seconds)
    summary["coverage"].update(coverage)
    summary["late_calls"] = sum((r.get("late") or {}).get("calls", 0) or 0 for r in attempts)
    return summary
