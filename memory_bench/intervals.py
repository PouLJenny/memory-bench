"""Time of a stage with the model API and local model time taken out (docs/spec-hm1-metrics.md, "剔除接口时间").

Every stage gets six numbers, each with its own status, bound and completeness:
total_s, api_s (union of its model requests cut to the stage), local_s (union of its local model work),
union_s (of both), excl_api_s = total_s - api_s and excl_both_s = total_s - union_s.
The two exclusions are the time the API (or the API and local models) did *not* occupy: work the method does
while a request runs is inside api_s, so they can be too small, never too large because of that.
Intervals are monotonic nanoseconds of one launch.
"""

from bisect import bisect_left
from collections import Counter
import math
import re

from .telemetry import stats

METRICS = ("total_s", "api_s", "local_s", "union_s", "excl_api_s", "excl_both_s")
METHOD_KINDS = ("build", "restore", "recall", "native_answer", "source_lookup")
CLIENT_KINDS = ("answer", "judge_primary", "judge_secondary", "judge_native")
MODEL_CLASSES = ("chat", "embed", "rerank", "other")
_FLIP = {"exact": "exact", "upper": "lower", "lower": "upper", None: None, "mixed": "mixed"}
_RANK = {"ok": 0, "not_applicable": 1, "not_collected": 2, "not_provided": 3}


# ---------------------------------------------------------------- interval arithmetic
def merge(intervals):
    """Sorted, non-overlapping intervals covering the same time; empty ones are dropped."""
    merged = []
    for start, end in sorted((s, e) for s, e in intervals if e > s):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [tuple(iv) for iv in merged]


def union_ns(intervals):
    return sum(end - start for start, end in merge(intervals))


def clip(interval, window):
    start, end = max(interval[0], window[0]), min(interval[1], window[1])
    return (start, end) if end > start else None


def subtract(intervals, minus):
    """`intervals` without the time covered by `minus`."""
    result = []
    minus = merge(minus)
    for start, end in merge(intervals):
        cursor = start
        for low, high in minus:
            if high <= cursor or low >= end:
                continue
            if low > cursor:
                result.append((cursor, low))
            cursor = max(cursor, high)
        if cursor < end:
            result.append((cursor, end))
    return result


def max_overlap(intervals):
    """Most intervals open at one time; an interval ending where another starts does not overlap it."""
    events = sorted([(s, 1) for s, e in intervals if e > s] + [(e, -1) for s, e in intervals if e > s],
                    key=lambda item: (item[0], item[1]))
    best = depth = 0
    for _, step in events:
        depth += step
        best = max(best, depth)
    return best


def model_class(path):
    if not isinstance(path, str):
        return "other"
    if path.startswith("/api/v1/"):
        return "service"  # past.dev; its model calls are not visible
    if path in ("/chat/completions", "/completions", "/responses"):
        return "chat"
    if path == "/embeddings":
        return "embed"
    if path == "/rerank":
        return "rerank"
    return "other"


def _seconds(ns):
    return ns / 1e9


# ---------------------------------------------------------------- what can be seen
def method_visibility(manifest):
    """(status, basis) of the model requests a method makes inside its own operations."""
    manifest = manifest or {}
    if manifest.get("method") == "pastdev":
        return "not_provided", "remote_service"
    entry = manifest.get("method_entry")
    if not isinstance(entry, dict):
        return "ok", "in_process_object"
    if not entry.get("roles"):
        return "ok", "no_model_calls"
    if entry.get("python"):
        return "ok", "counting_proxy"
    return "not_collected", "in_process_sdk"


GAP_SCOPES = ("write", "settle", "recall", "native_answer", "any")
GAP_KINDS = ("chat", "embed", "rerank", "other")
GAP_REASONS = ("bypasses_proxy", "no_usage_in_response", "remote_service", "not_observable")


def gap_valid(gap):
    """One declared gap of a method's usage: what it is about and why it cannot be seen."""
    return isinstance(gap, dict) and set(gap) == {"scope", "kind", "reason"} and gap["scope"] in GAP_SCOPES \
        and gap["kind"] in GAP_KINDS and gap["reason"] in GAP_REASONS


def gaps_valid(value):
    """The registry's `usage_gaps`: a list of distinct, well-formed gaps. The one test for the runner and trace-check."""
    return isinstance(value, list) and all(gap_valid(g) for g in value) \
        and len({tuple(sorted(g.items())) for g in value}) == len(value)


def usage_gaps(manifest):
    """The gaps the method declared in its registry entry (`usage_gaps`), as the manifest has them; [] for a method
    that declared none and for a declaration that is not well formed (trace-check says so)."""
    entry = (manifest or {}).get("method_entry")
    found = entry.get("usage_gaps") if isinstance(entry, dict) else None
    return list(found) if gaps_valid(found) else []


_PACKAGE = re.compile(r"[A-Za-z0-9_.\-]+(==[A-Za-z0-9_.!+\-]+)?")
_PATCH = re.compile(r"[A-Za-z0-9_.\-]+")
_COMMIT = re.compile(r"[0-9a-f]{40}")


def upstream_valid(upstream):
    """The registry's `upstream`: the package (name or name==version), the full commit, the patches applied."""
    return isinstance(upstream, dict) and set(upstream) <= {"package", "commit", "patches"} \
        and {"package", "commit"} <= set(upstream) \
        and isinstance(upstream["package"], str) and _PACKAGE.fullmatch(upstream["package"]) is not None \
        and isinstance(upstream["commit"], str) and _COMMIT.fullmatch(upstream["commit"]) is not None \
        and ("patches" not in upstream or (isinstance(upstream["patches"], list) and all(
            isinstance(p, str) and _PATCH.fullmatch(p) for p in upstream["patches"])))


def upstream_text(manifest, name):
    """`package@commit16+N patches` of the method's upstream, or None: no declaration, or one that is not well
    formed. Only what the patterns above let through, so it is safe to write as it is."""
    entry = (manifest or {}).get("method_entry")
    upstream = entry.get("upstream") if isinstance(entry, dict) else None
    if not upstream_valid(upstream):
        return None
    patches = upstream.get("patches") or []
    package, separator, version = upstream["package"].partition("==")
    shown = name(package) + (separator + name(version) if separator else "")
    commit = name(upstream["commit"])
    return f"{shown}@{commit[:16] if commit == upstream['commit'] else commit}" + (
        f"+{len(patches)} patches" if patches else "")


def _visibility(run, kinds, requests):
    status, basis = "ok", "reader_judge_client"
    if any(kind not in CLIENT_KINDS for kind in kinds):
        status, basis = method_visibility(run.manifest)
    if any(r.end is not None and r.end.get("usage_status") == "not_provided" for r in requests):
        status, basis = "not_provided", "remote_service"
    return status, basis




def request_ok(request):
    """A request succeeded only by all three: no error class, a complete transfer, a status below 400."""
    end = request.end
    if end is None:
        return False
    status = end.get("status")
    return end.get("error_class") is None and bool(end.get("complete")) and (
        status is None or (isinstance(status, int) and status < 400))


# ---------------------------------------------------------------- local model records (HM1C)
LOCAL_STATUS = ("collected", "not_collected", "not_applicable")
MERGED = (None, "interval_union", "lazy_iterator")


def _memo(run, key, compute):
    cache = run.trace.__dict__.setdefault("_memo", {})
    if key not in cache:
        cache[key] = compute()
    return cache[key]


def _launch_locals(run, launch_id):
    trace = run.trace
    return _memo(run, ("locals", launch_id), lambda: [
        (key, record) for key, record in trace.local_models.items() if trace.launch_of.get(key) == launch_id])


def _local_index(run, launch_id):
    """Shared-clock records of a launch sorted by start, to find those touching a window without a full scan."""
    def compute():
        items = []
        for _, record in _launch_locals(run, launch_id):
            found = local_intervals(record)
            if found:
                items.append((min(a for a, _ in found), max(b for _, b in found), found, record))
        items.sort(key=lambda item: item[0])
        return [item[0] for item in items], items, max((b - a for a, b, _, _ in items), default=0)
    return _memo(run, ("local_index", launch_id), compute)


def _locals_touching(run, launch_id, windows):
    if not windows:
        return []
    starts, items, longest = _local_index(run, launch_id)
    low, high = windows[0][0] - longest, windows[-1][1]
    return [item for item in items[bisect_left(starts, low):bisect_left(starts, high)] if item[1] > windows[0][0]]


def local_state(run, launch_id):
    """(status, reason) of the launch's local model collection. The launch end line's status is final; without an
    end line (killed) the `local_models` line counts, but records of the launch mean it collected."""
    trace = run.trace
    launch = trace.launches.get(launch_id)
    end = launch.end if launch is not None else None
    if end is not None and end.get("local_models_status") in LOCAL_STATUS:
        status, reason = end["local_models_status"], end.get("reason")
    else:
        record = trace.local_status.get(launch_id)
        status, reason = (record or {}).get("status"), (record or {}).get("reason")
        if launch is not None and end is None and _launch_locals(run, launch_id):
            status = "collected"
        if record is None and status is None:
            return "not_collected", "no_local_models_record"
        if status not in LOCAL_STATUS:
            return "not_collected", "unknown_local_models_status"
    return status, reason if status == "not_collected" else None


def _gaps(value):
    return [g for g in value if isinstance(g, dict)] if isinstance(value, list) else []


def local_gaps(run, launch_id):
    """Gaps of a launch: final on its end line, else those of its `local_models` line and of its operations."""
    trace = run.trace

    def compute():
        launch = trace.launches.get(launch_id)
        if launch is not None and launch.end is not None and "local_models_gaps" in launch.end:
            return _gaps(launch.end["local_models_gaps"])
        found = _gaps((trace.local_status.get(launch_id) or {}).get("gaps"))
        for stage in trace.stages.values():
            if trace.launch_of.get(stage.key) == launch_id:
                found += _gaps((stage.end or {}).get("local_models_gaps"))
        return found
    return _memo(run, ("gaps", launch_id), compute)


def held_written(run, op):
    """Calls grouped by the operation that held the record back."""
    def compute():
        calls = Counter()
        for record in run.trace.local_models.values():
            holder, count = record.get("held_by"), record.get("calls")
            if isinstance(holder, str) and _int(count) and count >= 0:
                calls[holder] += count
        return calls
    return _memo(run, "held_written", compute)[op.key]


def _local_reasons(run, launch_id, owners, whole_launch):
    """Why local time may be missing records: these make local_s and union_s lower bounds."""
    trace = run.trace
    reasons = set()
    if local_gaps(run, launch_id):
        reasons.add("local_gaps")
    launch = trace.launches.get(launch_id)
    if launch is not None and (launch.end or {}).get("local_models_incomplete"):
        reasons.add("local_incomplete")
    for owner in owners:
        end = owner.end or {}
        if end.get("local_models_incomplete"):
            reasons.add("local_incomplete")
        held = end.get("local_models_held")
        if isinstance(held, int) and not isinstance(held, bool) and held > held_written(run, owner):
            reasons.add("local_held_missing")
    records = (r for _, r in _launch_locals(run, launch_id)) if whole_launch else \
        trace.local_of(owner.key for owner in owners)
    foreign = 0.0
    for record in records:
        if record.get("clock") == "foreign":
            reasons.add("foreign_clock")
            foreign += record.get("seconds") if isinstance(record.get("seconds"), (int, float)) else 0
    return reasons, foreign


def explicit_intervals(record):
    found = record.get("intervals")
    if isinstance(found, list) and found and all(
            isinstance(iv, list) and len(iv) == 2 and all(_int(x) for x in iv) for iv in found):
        return [tuple(iv) for iv in found]
    return None


def local_intervals(record):
    """Intervals of a shared-clock local model record; None on a foreign clock or without usable times."""
    if record.get("clock") != "shared":
        return None
    if record.get("merged") is not None or record.get("intervals") is not None:
        return explicit_intervals(record)
    start, end = (record.get(k) if isinstance(record.get(k), dict) else {} for k in ("start", "end"))
    if _int(start.get("mono_ns")) and _int(end.get("mono_ns")):
        return [(start["mono_ns"], end["mono_ns"])]
    return None


def _int(value):
    return isinstance(value, int) and not isinstance(value, bool)


# ---------------------------------------------------------------- one window
API_RELATED = ("api_s", "union_s", "excl_api_s", "excl_both_s")


def _metric(value, status="ok", bound="exact", complete=True, reasons=()):
    return {"value": value, "status": status, "bound": bound if value is not None else None,
            "complete": bool(complete) and value is not None, "reasons": sorted(set(reasons))}


def _bound(*bounds):
    found = {b for b in bounds if b not in (None, "exact")}
    return "exact" if not found else found.pop() if len(found) == 1 else "mixed"


def _cut(interval, windows):
    return [p for p in (clip(interval, w) for w in windows) if p]


def blank(reason, status="not_collected"):
    """A result without figures."""
    return {"window": None, "windows": [], "status": status, "stage_status": None, "basis": None,
            "metrics": {name: _metric(None, status, reasons=[reason]) for name in METRICS}, "detail": {}}


def occupancy(run, windows, *, interrupted, launch_id, kinds, requests, owners, owner_stages=(),
              legacy_seconds=0.0, stage_status=None, whole_launch=False):
    """`windows`: the time being measured, one or more intervals. `requests`: every request of the operations
    (`owners`: {stage id: (start, end)}, empty for a whole launch), so that backoff before a retry is found even
    when the retry starts outside the windows. `interrupted`: the windows end only at the launch's last line."""
    windows = merge(windows)
    horizon = windows[-1][1] if windows else None
    total = _metric(_seconds(union_ns(windows)), bound="lower" if interrupted else "exact", complete=not interrupted,
                    reasons=["stage_interrupted"] if interrupted else [])
    detail = Counter()
    api_ivs, by_class, service_ivs, plain, everything = [], {c: [] for c in MODEL_CLASSES}, [], [], []
    proxy = connect = 0
    reasons = set()
    scoped = []
    for request in requests:
        begin = request.t0_ns
        if begin is None:
            continue
        finish = request.t1_ns
        open_end = finish is None
        if open_end and horizon is None:
            continue
        span = (begin, max(begin, horizon) if open_end else finish)
        everything.append(span)
        pieces = _cut(span, windows)
        t = (request.end or {}).get("t") if isinstance((request.end or {}).get("t"), dict) else {}
        forward, sent = t.get("forward"), t.get("sent")
        if _int(forward):
            proxy += union_ns(_cut((begin, begin + forward), windows))
            if _int(sent) and sent >= forward:
                connect += union_ns(_cut((begin + forward, begin + sent), windows))
        if not pieces:
            continue
        scoped.append(request)
        fields = request.fields
        detail["requests"] += 1
        attribution = fields.get("attribution")
        if attribution in ("ambiguous", "late", "unattributed"):
            detail[attribution] += 1
        if attribution == "ambiguous":
            reasons.add("ambiguous_request")
        if open_end:
            detail["interrupted"] += 1
            reasons.add("interrupted_request")
        owner = owners.get(fields.get("stage_id"))
        if owner is not None and not open_end and (begin < owner[0] or finish > owner[1]):
            detail["clipped"] += 1
            reasons.add("request_outlives_stage")
        cls = model_class(fields.get("path"))
        if cls == "service":
            service_ivs.extend(pieces)
        else:
            api_ivs.extend(pieces)
            by_class[cls].extend(pieces)
            plain.extend(pieces)
    status, basis = _visibility(run, kinds, scoped)
    uncertain = bool(detail["ambiguous"] or detail["interrupted"])
    if interrupted:
        api = _metric(None, "not_collected", reasons=["stage_interrupted"])
    elif status != "ok":
        api = _metric(None, status, reasons=[basis])
    else:
        api = _metric(_seconds(union_ns(api_ivs)), bound="upper" if uncertain else "exact",
                      complete=not reasons, reasons=reasons)
    # Waiting between a failed attempt and its retry, where no request of the operations runs.
    gaps = []
    for request in requests:
        previous = run.trace.requests.get(request.fields.get("retry_of"))
        if previous is None or request.t0_ns is None or previous.t1_ns is None or request_ok(previous):
            continue
        if request.t0_ns > previous.t1_ns:
            gaps.extend(_cut((previous.t1_ns, request.t0_ns), windows))
    backoff = union_ns(subtract(gaps, everything))

    lstatus, lreason = local_state(run, launch_id)
    local_reasons, foreign_seconds = _local_reasons(run, launch_id, owner_stages, whole_launch)
    local_ivs, local_seconds = [], legacy_seconds + foreign_seconds
    counted = bool(legacy_seconds or foreign_seconds)
    for _, _, found, record in _locals_touching(run, launch_id, windows):
        pieces = [p for iv in found for p in _cut(iv, windows)]
        if pieces:
            local_ivs.extend(pieces)
            counted = True
            local_seconds += record.get("seconds") if isinstance(record.get("seconds"), (int, float)) else 0
    if interrupted:
        local = _metric(None, "not_collected", reasons=["stage_interrupted"])
    elif lstatus == "not_applicable":
        local = _metric(None, "not_applicable")
    elif lstatus != "collected":
        local = _metric(None, "not_collected", reasons=[lreason or "not_collected"])
    else:
        local = _metric(_seconds(union_ns(local_ivs)), bound="lower" if local_reasons else "exact",
                        complete=not local_reasons, reasons=local_reasons)

    if api["value"] is None:
        union = _metric(None, api["status"], reasons=api["reasons"])
    elif local["status"] == "not_applicable":
        union = dict(api)
    elif local["value"] is None:
        union = _metric(None, local["status"], reasons=local["reasons"])
    else:
        union = _metric(_seconds(union_ns(api_ivs + local_ivs)), bound=_bound(api["bound"], local["bound"]),
                        complete=api["complete"] and local["complete"], reasons=api["reasons"] + local["reasons"])

    def rest(part):
        if part["value"] is None or total["value"] is None:
            return _metric(None, part["status"], reasons=part["reasons"])
        return _metric(total["value"] - part["value"], bound=_bound(_FLIP[part["bound"]], total["bound"]),
                       complete=part["complete"] and total["complete"], reasons=part["reasons"] + total["reasons"])

    visible = status == "ok" and not interrupted
    return {
        "window": [windows[0][0], windows[-1][1]] if windows else None, "windows": [list(w) for w in windows],
        "status": "interrupted" if interrupted else "ok", "stage_status": stage_status, "basis": basis,
        "metrics": {"total_s": total, "api_s": api, "local_s": local, "union_s": union,
                    "excl_api_s": rest(api), "excl_both_s": rest(union)},
        "detail": {
            **{f"{c}_s" if c != "other" else "other_model_s": _seconds(union_ns(by_class[c])) if visible else None
               for c in MODEL_CLASSES},
            "service_s": _seconds(union_ns(service_ivs)),
            "request_sum_s": _seconds(sum(e - s for s, e in plain)) if visible else None,
            "max_concurrency": max_overlap(plain) if visible else None,
            "proxy_wait_s": _seconds(proxy), "connect_wait_s": _seconds(connect), "retry_backoff_s": _seconds(backoff),
            "local_seconds_sum": local_seconds if counted else None,
            **{name: detail[name] for name in ("requests", "ambiguous", "late", "unattributed", "interrupted",
                                               "clipped")}},
    }


# ---------------------------------------------------------------- stages, phases, launches, histories
def _window(run, paired, launch_id):
    start = paired.t0_ns
    if paired.end is not None and paired.t1_ns is not None:
        return (start, paired.t1_ns), False
    last = run.trace.last_ns.get(launch_id)
    return (start, max(last if last is not None else start, start)), True


def _op_of(run, stage):
    seen = set()
    while stage.fields.get("level") not in ("op", None) and stage.fields.get("parent_id") not in seen:
        parent = run.trace.stages.get(stage.fields.get("parent_id"))
        if parent is None:
            break
        seen.add(stage.key)
        stage = parent
    return stage


def _legacy_local(stage):
    """Seconds of the aggregated `local_models` an operation's end line carried before the local_model lines."""
    found = (stage.end or {}).get("local_models")
    return sum(e.get("seconds") or 0 for e in found if isinstance(e, dict)) if isinstance(found, list) else 0.0


def _request_index(run, ids):
    """(starts, items) of the operations' requests, sorted by the first moment each can matter to a window: the end
    of the failed attempt it retries (backoff), else its arrival. An item is (from, to, request); a request without
    an end reaches to infinity."""
    def compute():
        items = []
        for request in run.trace.requests_of(ids):
            begin = request.t0_ns
            if begin is None:
                continue
            low, high = begin, request.t1_ns
            if high is None:
                high = math.inf
            else:
                t = request.end.get("t") if isinstance(request.end.get("t"), dict) else {}
                high = max(high, *(begin + t[name] for name in ("forward", "sent") if _int(t.get(name))), begin)
            previous = run.trace.requests.get(request.fields.get("retry_of"))
            if previous is not None and previous.t1_ns is not None:
                low = min(low, previous.t1_ns)
            items.append((low, high, request))
        items.sort(key=lambda item: item[0])
        return [item[0] for item in items], items
    return _memo(run, ("requests", tuple(ids)), compute)


def _requests_near(run, ids, windows):
    """The operations' requests that can change a figure of the windows; `occupancy` gives the same with all."""
    windows = merge(windows)
    if not windows:
        return []
    starts, items = _request_index(run, ids)
    return [item[2] for item in items[:bisect_left(starts, windows[-1][1])] if item[1] > windows[0][0]]


def _measure(run, stage, windows, interrupted, owners, launch_id):
    owner_windows = {o.key: _window(run, o, launch_id)[0] for o in owners if o.t0_ns is not None}
    ids = [o.key for o in owners]
    return occupancy(run, windows, interrupted=interrupted, launch_id=launch_id,
                     kinds=[o.fields.get("kind") for o in owners], requests=_requests_near(run, ids, windows),
                     owners=owner_windows, owner_stages=owners, legacy_seconds=sum(_legacy_local(o) for o in owners),
                     stage_status=(stage.end or {}).get("status"))


def stage_occupancy(run, stage_id):
    trace = run.trace
    stage = trace.stages[stage_id]
    launch_id = trace.launch_of.get(stage_id)
    level = stage.fields.get("level")
    if (stage.end or {}).get("status") == "split_launch":
        result = blank("split_launch")
    else:
        if level == "span":
            owners = [s for s in trace.children(stage_id) if s.fields.get("level") == "op"]
        else:
            owners = [_op_of(run, stage)]
        window, interrupted = _window(run, stage, launch_id)
        result = _measure(run, stage, [window], interrupted, owners, launch_id)
    result.update(stage_id=stage_id, kind=stage.fields.get("kind"), level=level)
    return result


def phase_occupancy(run, op_id, phase):
    """Write or settle time of an operation. Settle is the union of its settle phases; write is everything else of
    the operation, whether or not a write phase was marked (telemetry: write = total - settle). Without a measured
    settle (`settle_measured` false) neither is known."""
    trace = run.trace
    op = trace.stages[op_id]
    launch_id = trace.launch_of.get(op_id)
    if op.end is None or op.t0_ns is None or op.t1_ns is None:
        result = blank("stage_interrupted")
    elif not op.end.get("settle_measured"):
        result = blank("settle_not_measured")
    else:
        window = (op.t0_ns, op.t1_ns)
        settle = merge(p for child in trace.children(op_id)
                       if child.fields.get("level") == "phase" and child.fields.get("phase") == "settle"
                       and child.t0_ns is not None
                       for p in _cut((child.t0_ns, child.t1_ns if child.t1_ns is not None else op.t1_ns), [window]))
        windows = settle if phase == "settle" else subtract([window], settle)
        result = _measure(run, op, windows, False, [op], launch_id)
    result.update(stage_id=op_id, kind=op.fields.get("kind"), level="phase", phase=phase)
    return result


def launch_occupancy(run, launch_id):
    trace = run.trace
    launch = trace.launches[launch_id]
    window, interrupted = _window(run, launch, launch_id)
    requests = [r for r in trace.requests.values() if trace.launch_of.get(r.key) == launch_id]
    ops = [s for s in trace.stages.values() if trace.launch_of.get(s.key) == launch_id and s.fields.get("level") == "op"]
    leftover = (launch.end or {}).get("local_models")
    result = occupancy(run, [window], interrupted=interrupted, launch_id=launch_id,
                       kinds=sorted({s.fields.get("kind") for s in ops} | set(METHOD_KINDS)), requests=requests,
                       owners={}, owner_stages=ops, whole_launch=True,
                       legacy_seconds=sum(_legacy_local(s) for s in ops) + sum(
                           e.get("seconds") or 0 for e in leftover if isinstance(e, dict))
                       if isinstance(leftover, list) else sum(_legacy_local(s) for s in ops),
                       stage_status=(launch.end or {}).get("status"))
    result.update(launch_id=launch_id)
    return result


def add_up(occupancies, *, extra_reasons=()):
    """Sum of several stages' metrics: a value only when every part has one. `extra_reasons` (late requests)
    make the API figures incomplete, not the stage's own or the local model time."""
    metrics = {}
    for name in METRICS:
        parts = [o["metrics"][name] for o in occupancies]
        if not parts:
            metrics[name] = _metric(None, "not_collected", reasons=["no_stage"])
            continue
        missing = [p for p in parts if p["value"] is None]
        if missing:
            worst = max(missing, key=lambda p: _RANK.get(p["status"], 9))
            metrics[name] = _metric(None, worst["status"], reasons=[r for p in missing for r in p["reasons"]])
            continue
        extra = list(extra_reasons) if name in API_RELATED else []
        metrics[name] = _metric(sum(p["value"] for p in parts), bound=_bound(*(p["bound"] for p in parts)),
                                complete=all(p["complete"] for p in parts) and not extra,
                                reasons=[r for p in parts for r in p["reasons"]] + extra)
    return metrics


def history_maintenance(run, history_id, phase=None):
    """Every build and restore attempt of a history; `phase` ("write", "settle") adds up that part of its builds.
    Late requests of the history make the API figures incomplete: they were not waited for."""
    trace = run.trace
    ops = [s for s in trace.stages.values() if s.fields.get("level") == "op" and s.start is not None
           and s.fields.get("kind") in ("build", "restore") and s.fields.get("history_id") == history_id]
    if phase is None:
        occupancies = [stage_occupancy(run, s.key) for s in ops]
    else:
        ops = [s for s in ops if s.fields.get("kind") == "build"]
        occupancies = [phase_occupancy(run, s.key, phase) for s in ops]
    late = sum(1 for r in trace.requests.values() if r.fields.get("stage_id") is None
               and r.fields.get("attribution") == "late" and r.fields.get("history_id") == history_id)
    return {"history_id": history_id, "phase": phase, "stages": [s.key for s in ops], "late": late,
            "ambiguous": sum(o["detail"].get("ambiguous", 0) for o in occupancies),
            "metrics": add_up(occupancies, extra_reasons=["late_request"] if late else ())}


def run_total(run):
    """Wall time of the run: the sum of its launches (their monotonic clocks are not comparable)."""
    launches = [launch_occupancy(run, key) for key, launch in run.trace.launches.items()
                if launch.start is not None and launch.t0_ns is not None]
    return add_up(launches)["total_s"]


def summarize(occupancies, metric, *, include_failed=False):
    """Mean, P50 and P95 of one metric. The total time counts every stage that ended normally, however its
    requests are attributed; the other metrics count every stage that has a value, with how many are incomplete
    and which way their bounds point."""
    if metric == "total_s":
        statuses = ("ok", "closed", "failed") if include_failed else ("ok", "closed")
        chosen = [o for o in occupancies if o["status"] == "ok" and o.get("stage_status") in statuses]
    else:
        chosen = list(occupancies)
    parts = [o["metrics"][metric] for o in chosen]
    values = [p for p in parts if p["value"] is not None]
    summary = stats([p["value"] for p in values]) or {}
    return {"n": len(values), "excluded": len(occupancies) - len(chosen), "null": len(parts) - len(values),
            "incomplete": sum(1 for p in values if not p["complete"]),
            "bounds": dict(Counter(p["bound"] for p in values)),
            "mean": summary.get("mean"), "p50": summary.get("median"), "p95": summary.get("p95")}
