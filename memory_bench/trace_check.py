"""`python -m memory_bench trace-check RUN_DIR`: the offline check of a run's detail before a paid rerun
(docs/spec-hm1-metrics.md, "自检").

It reads the run directory and writes nothing into it. It checks the fields, keys and start/end pairs of
trace.jsonl, that nothing secret or textual leaked into it, that the times are enough to compute the API-free
stage times, that the manifest names data, code, prices and roles, and that the detail adds up to summary.json.
It also summarises how complete the collection is, per stage and role, for deciding on a formal rerun.

Exit status: 0 passed, 1 failed, 2 not checkable (no directory, no trace, bad --out).
"""

from bisect import bisect_right
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import sys

from . import intervals
from .intervals import request_ok as _ok_request
from .run_reader import read_run
from .sources import validate_sources
from .telemetry import FIELDS as USAGE_FIELDS, add_call, add_usage, empty_usage, stats, unknown_usage, usage_cost
from .trace import KINDS, LEVELS, SCHEMA, USAGE_LEVELS, _KEY, _LABEL

TYPES = ("launch", "history", "question", "stage", "request", "local_model", "local_models")
LAUNCH_STATUS = ("ok", "failed", "quota_stopped", "balance_stopped", "interrupted")
STAGE_STATUS = ("ok", "failed", "skipped", "split_launch", "interrupted", "closed", "blocked")
ATTRIBUTION = ("in_stage", "ambiguous", "late", "unattributed")
USAGE_STATUS = ("reported", "missing", "unparsed", "interrupted", "not_provided")
KNOWN_USAGE_STATUS = ("reported", "interrupted")
LOCAL_STATUS = intervals.LOCAL_STATUS
GAP_REASONS = ("hook_missing", "measure_failed")
LEGACY_SOURCE_METHODS = ("bm25", "pastdev", "openclaw")  # their items are converted by sources.legacy_sources
TEXT_RUN = re.compile(r"[A-Za-z0-9._:/@+{}\-]{24,}")
KEY_PATTERNS = (re.compile(rb"sk-[A-Za-z0-9_\-]{6,}"), re.compile(rb"Bearer\s"))
GRAM = 24
CONTENT_KEYS = {"question_text", "question", "evidence", "prompt", "answer", "raw_answer", "native_answer",
                "raw_native_answer", "error", "native_error", "judge_calls", "reader_extra"}
# Where the framework writes an error message into a result row (runner.py, scoring/common.py): a model name in
# it is not text. The framework writes no model name as a text value of a row (models appear only as keys of
# usage.by_model, which are never read as text). Everything else, evidence included, is text.
ERROR_PATHS = {("error",), ("native_error",), ("previous_attempts", "[]", "error"),
               *((field, "error") for field in ("primary", "secondary", "native")),
               *((field, "judge_calls", "[]", "error") for field in ("primary", "secondary", "native"))}
STRUCTURAL_KEYS = {"id", "question_id", "history_id", "session_id", "source_ids", "stage_id", "native_stage_id",
                   "category", "status", "kind", "rank", "occurred_at", "path", "phase"}
TOKENS = ("prompt_tokens", "completion_tokens", "cached_tokens", "reasoning_tokens", "cache_write_tokens")
OP_KINDS = ("build", "restore", "recall", "answer", "native_answer", "judge_primary", "judge_secondary",
            "judge_native")  # the operations result rows name; source_lookup is never named


# ---------------------------------------------------------------- record shapes
def _is(*types, null=False):
    def check(value):
        if value is None:
            return null
        if bool in types:
            return isinstance(value, bool)
        if int in types and isinstance(value, bool):
            return False
        return isinstance(value, tuple(t for t in types))
    return check


def _one_of(choices, null=False):
    return lambda value: (value is None and null) or (isinstance(value, (str, type(None))) and value in choices)


def _gaps(value):
    return isinstance(value, list) and all(
        isinstance(g, dict) and set(g) == {"kind", "model", "reason"} and STR(g["kind"]) and STR_N(g["model"])
        and g["reason"] in GAP_REASONS for g in value)


STR, STR_N, INT, INT_N, NUM, NUM_N = _is(str), _is(str, null=True), _is(int), _is(int, null=True), \
    _is(int, float), _is(int, float, null=True)
BOOL, DICT, DICT_N, LIST_N = _is(bool), _is(dict), _is(dict, null=True), _is(list, null=True)
COUNT_N = lambda value: value is None or (INT(value) and value >= 0)  # noqa: E731

SHAPES = {
    ("launch", "start"): {"launch_id": STR, "run_id": STR, "seq": INT, "resumed": BOOL, "boot_id": STR_N,
                          "timezone": DICT, "concurrency": DICT},
    ("launch", "end"): {"launch_id": STR, "status": _one_of(LAUNCH_STATUS), "error_class": STR_N, "seconds": NUM},
    ("history", None): {"run_id": STR, "history_id": STR, "sessions": INT, "messages": INT, "raw_tokens": INT_N,
                        "tokenizer": DICT, "content_hash": STR},
    ("question", None): {"run_id": STR, "question_id": STR, "history_id": STR, "category": STR, "seq": INT},
    ("stage", "start"): {"stage_id": STR, "launch_id": STR, "kind": _one_of(KINDS), "level": _one_of(LEVELS),
                         "history_id": STR_N, "question_id": STR_N, "parent_id": STR_N},
    ("stage", "end"): {"stage_id": STR, "status": _one_of(STAGE_STATUS), "error_class": STR_N, "seconds": NUM_N},
    ("request", "start"): {"request_id": STR, "launch_id": STR, "stage_id": STR_N, "phase_id": STR_N,
                           "unit_id": STR_N, "attribution": _one_of(ATTRIBUTION), "role": STR_N,
                           "transport": _one_of(("http", "injected")), "path": STR, "model": STR_N, "stream": BOOL,
                           "retry_index": INT_N},
    ("request", "end"): {"request_id": STR, "status": INT_N, "error_class": STR_N, "error_code": STR_N,
                         "complete": BOOL, "t": DICT, "usage_status": _one_of(USAGE_STATUS), "usage": DICT_N},
    ("local_model", None): {"local_id": STR, "stage_id": STR_N, "history_id": STR_N, "question_id": STR_N,
                            "attribution": _one_of(ATTRIBUTION), "phase": _one_of(("load", "infer")), "kind": STR,
                            "model": STR_N, "device": STR_N, "start": DICT_N, "end": DICT_N,
                            "clock": _one_of(("shared", "foreign")), "calls": INT_N, "texts": INT_N,
                            "tokens": INT_N, "seconds": NUM, "status": _one_of(("ok", "failed")),
                            "error_class": STR_N, "merged": _one_of(intervals.MERGED, null=True)},
    ("local_models", None): {"launch_id": STR, "status": _one_of(LOCAL_STATUS)},
}
OPTIONAL = {  # checked only when present (HM1C)
    ("launch", "end"): {"local_models_status": _one_of(LOCAL_STATUS), "reason": STR_N, "local_models_gaps": _gaps,
                        "local_models_incomplete": STR_N},
    ("stage", "end"): {"local_models_gaps": _gaps, "local_models_incomplete": STR_N, "local_models_held": COUNT_N,
                       "native_result": _one_of(("none", "answered"))},
    ("launch", "start"): {"request_timeout_seconds": NUM},  # absent from traces older than the timeout counts
    ("request", "start"): {"retry_of": STR_N, "history_id": STR_N},
    ("request", "end"): {"usage_from_tail": BOOL, "timed_out": BOOL,
                         "timeout_kind": _one_of(("connect", "read", "write", "pool")), "timeout_seconds": NUM,
                         "sent_status": INT_N},
    ("local_models", None): {"reason": STR_N, "gaps": _gaps},
    ("local_model", None): {"held_by": STR_N},
}
COMMON = {"schema", "type", "event", "utc", "mono_ns"}
ALLOWED = {
    "launch": {"launch_id", "run_id", "seq", "resumed", "boot_id", "timezone", "concurrency", "commit", "code_hashes",
               "status", "error_class", "seconds", "local_models", "local_models_status", "reason",
               "local_models_gaps", "local_models_incomplete", "request_timeout_seconds"},
    "history": {"run_id", "history_id", "sessions", "messages", "raw_tokens", "tokenizer", "content_hash"},
    "question": {"run_id", "question_id", "history_id", "category", "seq"},
    "stage": {"stage_id", "launch_id", "kind", "level", "history_id", "question_id", "parent_id", "attempt", "phase",
              "unit_kind", "unit_ref", "raw_tokens", "status", "error_class", "seconds", "reported_seconds", "credits",
              "settle_measured", "build_run_id", "build_stage_id", "quota_exhausted", "balance_guard",
              "requests_running", "local_models", "clock_gap_ms", "local_models_gaps", "local_models_incomplete",
              "local_models_held", "native_result"},
    "request": {"request_id", "launch_id", "stage_id", "phase_id", "unit_id", "history_id", "attribution", "context",
                "role", "transport", "path", "model", "stream", "retry_index", "request_bytes", "body_tag",
                "retry_of", "retry_inferred", "status", "error_class", "error_code", "complete", "response_bytes",
                "response_model", "service_tier", "provider_ms", "t", "client_gone", "usage_status", "usage",
                "usage_raw", "usage_null", "usage_other_fields", "usage_dropped", "usage_from_tail", "decode_error",
                "first_token_kind", "timed_out", "timeout_kind", "timeout_seconds", "sent_status"},
    "local_model": {"local_id", "launch_id", "stage_id", "history_id", "question_id", "attribution", "phase", "kind",
                    "model", "device", "start", "end", "clock", "calls", "texts", "tokens", "seconds", "status",
                    "error_class", "merged", "intervals", "held_by"},
    "local_models": {"launch_id", "status", "reason", "gaps"},
}
GAP_KEYS = {"kind", "model", "reason"}
NESTED = {  # (type, field) -> the keys its object (or each object of its list) may have; None: any checked name
    ("request", "t"): {"forward", "connected", "sent", "headers", "first_token", "last_chunk", "end"},
    ("request", "usage"): set(TOKENS), ("request", "usage_null"): set(TOKENS), ("request", "usage_raw"): None,
    ("launch", "timezone"): {"name", "utc_offset_seconds"}, ("launch", "concurrency"): None,
    ("launch", "code_hashes"): None, ("launch", "local_models"): {"kind", "model", "calls", "texts", "seconds"},
    ("launch", "local_models_gaps"): GAP_KEYS, ("stage", "local_models"): {"kind", "model", "calls", "texts", "seconds"},
    ("stage", "local_models_gaps"): GAP_KEYS, ("local_models", "gaps"): GAP_KEYS,
    ("history", "tokenizer"): {"name", "library", "version"},
    ("local_model", "start"): {"utc", "mono_ns"}, ("local_model", "end"): {"utc", "mono_ns"},
}
FIELD_NAMES = ("每次请求的起止时间和重试序号", "原始 usage、缺报标记、服务档位", "失败、中断请求的已知用量", "逐题端到端",
               "每次启动的起止时间", "写入／等待就绪的起止和归属标记", "流式响应的首 token 时间", "证据来源编号",
               "数据集版本、档位、抽样参数、代码哈希", "原始历史 token 及分词器版本", "冷建的构建编号")
MISSING = object()


class Report:
    """Errors and warnings. Nothing from the run's files is echoed unless `show` lets it: a checked label that
    no leak rule hit; anything else is described by its type and length only."""

    def __init__(self):
        self.errors, self.warnings = [], []
        self.tainted = set()
        self.blind = False  # the leak check did not finish: no label from the run is shown

    def show(self, value, *, numeric=False, field=False):
        if value is None or (numeric and isinstance(value, (bool, int, float))):
            return value
        if isinstance(value, str) and value and not self.blind and _LABEL.fullmatch(value) \
                and value not in self.tainted \
                and (not field or _KEY.fullmatch(value.replace(".", "_"))) \
                and not any(p.search(value.encode("utf-8", "replace")) for p in KEY_PATTERNS):
            return value
        size = len(value) if isinstance(value, (str, list, dict)) else None
        return f"<{type(value).__name__}{'' if size is None else f', {size} long'}>"

    def show_deep(self, value):
        if isinstance(value, dict):
            return {str(self.show(k)): self.show_deep(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.show_deep(v) for v in value]
        return self.show(value, numeric=True)

    def error(self, code, detail="", *, line=None, id=None):
        self.errors.append({"code": code, "detail": detail, "line": line, "id": self.show(id)})

    def warn(self, code, detail="", *, line=None, id=None):
        self.warnings.append({"code": code, "detail": detail, "line": line, "id": self.show(id)})


def _ratio(part, whole):
    return None if not whole else part / whole


def _lt(a, b):
    return a is not None and b is not None and a < b


# ---------------------------------------------------------------- 1. shapes, keys, pairs
def _check_records(trace, report):
    v = report.show
    for line, record in trace.records:
        kind, event = record.get("type"), record.get("event")
        ident = record.get("local_id" if kind == "local_model" else f"{kind}_id")
        if record.get("schema") != SCHEMA or kind not in TYPES:
            report.error("schema.version", f"schema {v(record.get('schema'))}, type {v(kind)}", line=line)
            continue
        if kind != "local_model" and (not isinstance(record.get("utc"), str) or not INT(record.get("mono_ns"))):
            report.error("field.missing", f"{kind}: utc/mono_ns", line=line, id=ident)
        if kind in ("launch", "stage", "request") and event not in ("start", "end"):
            report.error("field.type", f"{kind}: event {v(event)}", line=line, id=ident)
            continue
        key = (kind, event if kind in ("launch", "stage", "request") else None)
        shape = SHAPES.get(key)
        if shape is None:
            report.error("field.type", f"{kind}: event {v(event)}", line=line, id=ident)
            continue
        for name, check in [*shape.items(), *((n, c) for n, c in OPTIONAL.get(key, {}).items() if n in record)]:
            if name not in record:
                report.error("field.missing", f"{kind}.{name}", line=line, id=ident)
            elif not check(record[name]):
                report.error("field.type", f"{kind}.{name}: {type(record[name]).__name__} {v(record[name])}",
                             line=line, id=ident)
        if kind == "stage" and event == "start":
            if record.get("level") in ("op", "span") and not INT(record.get("attempt")):
                report.error("field.missing", "stage.attempt", line=line, id=ident)
            if record.get("level") == "phase" and record.get("phase") not in ("write", "settle"):
                report.error("field.type", "stage.phase", line=line, id=ident)
        if kind == "request" and event == "end":
            _check_usage(record, report, line)
        if kind == "local_models" and record.get("status") == "not_collected" and not STR(record.get("reason")):
            report.error("field.missing", "local_models.reason (not_collected)", line=line)
        if kind == "launch" and event == "end" and record.get("local_models_status") == "not_collected" \
                and not STR(record.get("reason")):
            report.error("field.missing", "launch.reason (local_models_status not_collected)", line=line)
        if kind == "local_model":
            _check_local_shape(record, report, line)
        if kind == "history":
            tokenizer = record.get("tokenizer") if isinstance(record.get("tokenizer"), dict) else {}
            if not (STR(tokenizer.get("name")) and STR(tokenizer.get("version"))):
                report.error("manifest.tokenizer", f"history {v(record.get('history_id'))}: tokenizer name/version",
                             line=line)
            if record.get("raw_tokens") is None:
                report.warn("history.raw_tokens", f"history {v(record.get('history_id'))}: raw_tokens is null",
                            line=line)


def _check_usage(record, report, line):
    """Validate the five counts and raw usage, including counts seen before an interruption."""
    status, usage, problems = record.get("usage_status"), record.get("usage"), []
    absent = record.get("usage_null")
    if absent is not None and not isinstance(absent, dict):
        problems.append("usage_null is not an object")
        absent = {}
    if status == "reported" or (status == "interrupted" and usage is not None):
        if not isinstance(usage, dict) or set(usage) != set(TOKENS):
            problems.append("usage needs exactly the five counts")
        else:
            for name, count in usage.items():
                if count is None and name not in (absent or {}):
                    problems.append(f"usage.{name} is null without usage_null")
                elif count is not None and not (INT(count) and count >= 0):
                    problems.append(f"usage.{name} is not a nonnegative integer")
        if not isinstance(record.get("usage_raw"), dict):
            problems.append("usage_raw is not an object")
    elif status in USAGE_STATUS and usage is not None:
        problems.append(f"usage_status {status} with counts")
    for problem in problems:
        report.error("usage.invalid", f"request: {problem}", line=line, id=record.get("request_id"))


def _check_local_shape(record, report, line):
    ident = record.get("local_id")
    if record.get("clock") == "shared":
        for side in ("start", "end"):
            value = record.get(side)
            if not (isinstance(value, dict) and STR(value.get("utc")) and INT(value.get("mono_ns"))):
                report.error("field.missing", f"local_model.{side} (shared clock)", line=line, id=ident)
    elif record.get("clock") == "foreign":
        if record.get("start") is not None or record.get("end") is not None:
            report.error("field.type", "local_model start/end must be null on a foreign clock", line=line, id=ident)
        if record.get("intervals") is not None:
            report.error("field.type", "local_model intervals must be null on a foreign clock", line=line, id=ident)
    if record.get("merged") is not None or record.get("intervals") is not None:
        if intervals.explicit_intervals(record) is None:
            report.error("field.missing", "local_model.intervals", line=line, id=ident)


def _check_pairs(trace, report):
    v = report.show
    if not any(launch.start is not None for launch in trace.launches.values()):
        report.error("launch.missing", "trace.jsonl has no launch start line")
    for kind, key, event in trace.duplicates:
        report.error("pair.duplicate_end" if event == "end" else "pk.duplicate", f"{kind} {v(key)} {event or ''}".strip(),
                     id=key)
    for kind, key in trace.unpaired:
        report.error("pair.end_without_start", f"{kind} {v(key)}", id=key)
    stopped = False
    for key, launch in trace.launches.items():
        if launch.end is None and launch.start is not None:
            stopped = True
            report.warn("launch.not_ended", f"launch {v(key)} has no end line (killed?); its last line is its lower "
                        "bound", id=key)
        elif launch.end is not None and launch.end.get("status") != "ok":
            stopped = True
    return stopped


def _retry_problem(request, previous):
    fields, before = request.fields, previous.fields
    index = fields.get("retry_index")
    if INT(index) and (not INT(before.get("retry_index")) or before["retry_index"] != index - 1):
        return "an attempt with the wrong retry_index"
    for name in ("launch_id", "stage_id", "role", "path"):
        if fields.get(name) != before.get(name):
            return f"a different {name}"
    if fields.get("body_tag") and before.get("body_tag") and fields["body_tag"] != before["body_tag"]:
        return "a different body"
    if _ok_request(previous):
        return "a successful attempt"
    if previous.t1_ns is None or request.t0_ns is None or previous.t1_ns > request.t0_ns:
        return "an attempt that had not ended"
    return None


def _infer_predecessors(trace):
    """For reconciliation only: the attempt each unlinked numbered retry most likely repeats. Same launch, stage,
    role and path, the previous number, the same body when both have a tag, earlier in the file, not already
    retried, and not a success that ended before the retry was sent. The latest such attempt; each is used once.
    Retries without one are `trace.unmatched`; `trace.explained` holds the attempts of their own chains that
    nothing links: for a retry numbered n, at most one failed attempt for each number below n, each the latest
    before the one above it, stopping at number 0 (it starts the chain), at an attempt with retry_of or at one
    whose predecessor was inferred above (the chain is linked from there). Any other failed attempt stays a call of
    its own."""
    trace.inferred, trace.unmatched, trace.explained = set(), [], set()
    if not trace.unlinked:
        return
    group = lambda f, index: (f.get("launch_id"), f.get("stage_id"), f.get("role"), f.get("path"), index)  # noqa: E731
    earlier = defaultdict(list)
    for request in trace.requests.values():
        if request.start is not None and INT(request.fields.get("retry_index")):
            earlier[group(request.fields, request.fields["retry_index"])].append(request)

    def latest(fields, index, before, used, ok_until=None):
        best = None
        for candidate in earlier[group(fields, index)]:
            tag, other = fields.get("body_tag"), candidate.fields.get("body_tag")
            if candidate.key in used or candidate.start_line >= before or (tag and other and tag != other):
                continue
            if _ok_request(candidate) and (ok_until is None or (
                    candidate.t1_ns is not None and candidate.t1_ns <= ok_until)):
                continue  # a success ends its call (unless it was still running when the retry was sent)
            if best is None or candidate.start_line > best.start_line:
                best = candidate
        return best

    used, matched = set(trace.retries), set()
    retries = sorted(trace.unlinked, key=lambda k: trace.requests[k].start_line)
    for key in retries:
        retry = trace.requests[key]
        best = latest(retry.fields, retry.fields["retry_index"] - 1, retry.start_line, used,
                      retry.t0_ns if retry.t0_ns is not None else -1)
        if best is None:
            trace.unmatched.append(key)
        else:
            used.add(best.key)
            trace.inferred.add(best.key)
            matched.add(key)
    used.update(trace.unmatched)
    for key in trace.unmatched:
        retry = trace.requests[key]
        before = retry.start_line
        for index in range(retry.fields["retry_index"] - 1, -1, -1):
            found = latest(retry.fields, index, before, used)
            if found is None:
                continue
            used.add(found.key)
            trace.explained.add(found.key)
            before = found.start_line
            if found.fields.get("retry_of") is not None or found.key in matched:
                break


def _check_keys(run, report, stopped):
    trace, v = run.trace, report.show
    trace.retries = set()  # request ids a valid retry_of names
    trace.unlinked = []  # numbered attempts above 0 without retry_of
    for key, launch in trace.launches.items():
        if launch.end is not None and launch.end_pos != key:
            report.error("clock.launch_mismatch", f"launch {v(key)}: end line inside launch {v(launch.end_pos)}",
                         line=launch.end_line, id=key)
    for table, kind in ((trace.stages, "stage"), (trace.requests, "request")):
        for key, entry in table.items():
            declared = entry.fields.get("launch_id")
            if entry.start is not None and entry.start_pos != declared:
                report.error("clock.launch_mismatch", f"{kind} {v(key)}: start line of launch {v(declared)} written "
                             f"inside launch {v(entry.start_pos)}", line=entry.start_line, id=key)
            if entry.end is not None and entry.end_pos != declared:
                report.error("clock.launch_mismatch", f"{kind} {v(key)}: end line written inside launch "
                             f"{v(entry.end_pos)}", line=entry.end_line, id=key)
    for key, stage in trace.stages.items():
        fields, line = stage.fields, stage.start_line
        if stage.start is None:
            continue
        if fields.get("launch_id") not in trace.launches:
            report.error("fk.launch", f"stage {v(key)}: launch {v(fields.get('launch_id'))}", line=line, id=key)
        if fields.get("parent_id") is not None:
            parent = trace.stages.get(fields["parent_id"])
            if parent is None:
                report.error("fk.parent", f"stage {v(key)}: parent {v(fields['parent_id'])}", line=line, id=key)
            elif parent.fields.get("launch_id") != fields.get("launch_id"):
                report.error("clock.launch_mismatch", f"stage {v(key)} and its parent are in different launches",
                             line=line, id=key)
        if fields.get("question_id") is not None and fields["question_id"] not in trace.questions:
            report.error("fk.question", f"stage {v(key)}: question {v(fields['question_id'])}", line=line, id=key)
        if fields.get("history_id") is not None and fields["history_id"] not in trace.histories:
            (report.warn if stopped else report.error)("fk.history", f"stage {v(key)}: history "
                                                       f"{v(fields['history_id'])}", line=line, id=key)
    for key, question in trace.questions.items():
        if question.get("history_id") not in trace.histories:
            (report.warn if stopped else report.error)("fk.history", f"question {v(key)}: history "
                                                       f"{v(question.get('history_id'))} never written", id=key)
    writes = defaultdict(list)
    for stage in trace.stages.values():
        fields = stage.fields
        if fields.get("level") == "op" and fields.get("kind") in ("build", "restore") and stage.t0_ns is not None:
            writes[stage.start_pos].append((stage.t0_ns, stage.start_line, fields.get("history_id")))
    for history_writes in writes.values():
        history_writes.sort()
    for key, request in trace.requests.items():
        fields, line = request.fields, request.start_line
        if request.start is None:
            continue
        if fields.get("launch_id") not in trace.launches:
            report.error("fk.launch", f"request {v(key)}: launch {v(fields.get('launch_id'))}", line=line, id=key)
        stage = trace.stages.get(fields.get("stage_id")) if fields.get("stage_id") is not None else None
        if fields.get("stage_id") is not None and (
                stage is None or stage.start is None or stage.fields.get("level") != "op"):
            report.error("fk.stage", f"request {v(key)}: stage {v(fields.get('stage_id'))} must be an operation",
                         line=line, id=key)
        if stage is not None and stage.fields.get("launch_id") != fields.get("launch_id"):
            report.error("clock.launch_mismatch", f"request {v(key)} is in launch {v(fields.get('launch_id'))}, its "
                         f"stage in {v(stage.fields.get('launch_id'))}: their monotonic times are not comparable",
                         line=line, id=key)
        if fields.get("attribution") == "late":
            history = fields.get("history_id")
            earlier = writes[request.start_pos]
            at = bisect_right(earlier, (request.t0_ns, line)) if request.t0_ns is not None else 0
            latest = earlier[at - 1][2] if at else None
            if history not in trace.histories or history != latest or fields.get("stage_id") is not None:
                report.error("fk.history", f"late request {v(key)}: history {v(history)} must match the latest "
                             f"build or restore ({v(latest)}) in its launch", line=line, id=key)
        for name, level in (("phase_id", "phase"), ("unit_id", "unit")):
            if fields.get(name) is None:
                continue
            part = trace.stages.get(fields[name])
            if part is None or part.fields.get("parent_id") != fields.get("stage_id") or part.fields.get("level") != level:
                report.error("fk.phase_not_child", f"request {v(key)}: {name} {v(fields[name])} is not a {level} of "
                             f"{v(fields.get('stage_id'))}", line=line, id=key)
        retry_of, index = fields.get("retry_of"), fields.get("retry_index")
        problem = None
        if INT(index) and index < 0:
            problem = "retry_index must be nonnegative"
        elif index == 0 and retry_of is not None:
            problem = "retry_index 0 starts a new chain"
        elif retry_of is None and INT(index) and index > 0:
            # Normal: the collector links only to an attempt that already failed and ended. A client that
            # times out resends while the earlier attempt still runs; attempts without a body tag are not linked.
            trace.unlinked.append(key)
            report.warn("retry.unlinked", f"request {v(key)}: retry_index {index} without retry_of", line=line,
                        id=key)
        elif retry_of is not None:
            previous = trace.requests.get(retry_of) if STR(retry_of) else None
            if previous is None or previous.start is None:
                problem = "retry_of points to no such request"
            elif retry_of in trace.retries:
                problem = "retry_of points to an attempt already retried"
            else:
                problem = _retry_problem(request, previous)
        if problem:
            report.error("fk.retry_of", f"request {v(key)}: {problem} (retry_of {v(retry_of)})", line=line, id=key)
        elif STR(retry_of):
            trace.retries.add(retry_of)
    _infer_predecessors(trace)
    for key, record in trace.local_models.items():
        holder = record.get("held_by")
        if holder is not None:
            op = trace.stages.get(holder) if STR(holder) else None
            if (op is None or op.start is None or op.fields.get("level") != "op" or op.end_line is None
                    or op.end_line >= trace.local_line[key] or op.start_pos != trace.launch_of[key]):
                report.error("fk.held_by", f"local_model {v(key)}: held_by {v(holder)} must name an operation "
                             "that ended earlier in this launch", line=trace.local_line[key], id=key)
        stage = trace.stages.get(record.get("stage_id")) if record.get("stage_id") is not None else None
        if record.get("stage_id") is not None and stage is None:
            report.error("fk.stage", f"local_model {v(key)}: stage {v(record['stage_id'])}", id=key)
        if record.get("launch_id") is not None and record["launch_id"] != trace.launch_of.get(key):
            report.error("clock.launch_mismatch", f"local_model {v(key)}: written inside another launch", id=key)
        if record.get("question_id") is not None and record["question_id"] not in trace.questions:
            report.error("fk.question", f"local_model {v(key)}: question {v(record['question_id'])}", id=key)
        if record.get("history_id") is not None and record["history_id"] not in trace.histories:
            report.error("fk.history", f"local_model {v(key)}: history {v(record['history_id'])}", id=key)
        if stage is None and record.get("attribution") == "late" and record.get("history_id") is None:
            report.error("fk.history", f"late local_model {v(key)} names no history", id=key)
        if stage is not None:
            for name in ("history_id", "question_id"):
                if stage.fields.get(name) is not None and record.get(name) != stage.fields[name]:
                    report.error("fk.local", f"local_model {v(key)}: {name} differs from its stage's", id=key)
    for launch in trace.local_status:
        if launch not in trace.launches:
            report.error("fk.launch", f"local_models: launch {v(launch)}", id=launch)


# ---------------------------------------------------------------- 2. time and local model records
SECONDS_ABS_TOL, SECONDS_REL_TOL = 1e-6, 1e-12


def _union_floor(pieces):
    """The least `seconds` a merged record may report: the union of its intervals, less the rounding of the
    collector's float sum of (end - start) / 1e9 (under 2.2e-16 per addition, relative to the total: 1e-12
    covers thousands of merges; 1e-6 s stays far below a real 1 ms error even after days of run time)."""
    union = intervals.union_ns(pieces) / 1e9
    return union - max(SECONDS_ABS_TOL, SECONDS_REL_TOL * union)


def _check_time(run, report):
    trace, v = run.trace, report.show
    computable = Counter()
    for key, launch in trace.launches.items():
        if launch.start is not None and launch.end is not None and _lt(launch.t1_ns, launch.t0_ns):
            report.error("time.end_before_start", f"launch {v(key)}", id=key)

    def outside(entry, launch):
        """Starts before its launch, or starts or ends after the launch's end line."""
        if launch is None or launch.t0_ns is None or entry.t0_ns is None:
            return False
        end = launch.t1_ns if launch.end is not None else None
        return entry.t0_ns < launch.t0_ns or _lt(end, entry.t0_ns) or (entry.end is not None and _lt(end, entry.t1_ns))

    for key, stage in trace.stages.items():
        if stage.start is None:
            continue
        launch = trace.launches.get(stage.fields.get("launch_id"))
        if stage.end is not None:
            computable["stages_ended"] += 1
            if stage.t0_ns is None or stage.t1_ns is None:
                report.error("computable.missing", f"stage {v(key)}: mono_ns", id=key)
                continue
            if stage.t1_ns < stage.t0_ns:
                report.error("time.end_before_start", f"stage {v(key)}", line=stage.end_line, id=key)
                continue
            computable["stages_with_total"] += 1
        if outside(stage, launch):
            report.error("time.outside_launch", f"stage {v(key)}", line=stage.start_line, id=key)
        parent = trace.stages.get(stage.fields.get("parent_id"))
        if parent is not None and parent.start is not None and stage.t0_ns is not None and (
                _lt(stage.t0_ns, parent.t0_ns) or (parent.end is not None and stage.end is not None
                                                   and _lt(parent.t1_ns, stage.t1_ns))):
            report.warn("time.child_outside_parent", f"stage {v(key)} reaches outside {v(parent.key)}", id=key)
    for key, request in trace.requests.items():
        if request.start is None:
            continue
        computable["requests"] += 1
        launch = trace.launches.get(request.fields.get("launch_id"))
        if request.end is not None:
            t = request.end.get("t") if isinstance(request.end.get("t"), dict) else {}
            if not INT(t.get("end")) or request.t0_ns is None:
                report.error("computable.missing", f"request {v(key)}: arrival mono_ns or t.end", line=request.end_line,
                             id=key)
                continue
            end_ns = request.end.get("mono_ns") if INT(request.end.get("mono_ns")) else None
            if t["end"] < 0 or _lt(end_ns, request.t0_ns):
                report.error("time.end_before_start", f"request {v(key)}", line=request.end_line, id=key)
                continue
            if end_ns is not None and end_ns != request.t0_ns + t["end"]:
                report.error("time.end_mismatch", f"request {v(key)}: end line mono_ns is not arrival + t.end",
                             line=request.end_line, id=key)
            computable["requests_with_interval"] += 1
        else:
            computable["requests_with_interval"] += 1  # open to the end of its stage, flagged as interrupted
        if outside(request, launch):
            report.error("time.outside_launch", f"request {v(key)}", line=request.start_line, id=key)
    for key, record in trace.local_models.items():
        stage = trace.stages.get(record.get("stage_id"))
        explicit = intervals.explicit_intervals(record)
        pieces = explicit or intervals.local_intervals(record)
        if not pieces:
            continue
        if any(b <= a for a, b in pieces) or any(b[0] < a[1] for a, b in zip(pieces, pieces[1:])):
            report.error("local.overlap_in_merged", f"local_model {v(key)}: intervals must be ascending and disjoint",
                         id=key)
            continue
        # A call belongs to the operation it began in, also when it ends after that operation has stopped
        # (docs/spec-hm1-metrics.md): it starts inside its stage, if it has one, and ends before its launch did.
        launch = trace.launches.get(trace.launch_of.get(key))
        if record.get("clock") != "shared":
            pass
        elif stage is not None and stage.t0_ns is not None and (
                pieces[0][0] < stage.t0_ns or (stage.end is not None and _lt(stage.t1_ns, pieces[0][0]))):
            report.error("local.outside_stage", f"local_model {v(key)} starts outside stage {v(stage.key)}", id=key)
        elif launch is not None and launch.end is not None and _lt(launch.t1_ns, pieces[-1][1]):
            report.error("local.outside_stage", f"local_model {v(key)} ends after its launch", id=key)
        if explicit and NUM(record.get("seconds")) and record["seconds"] < _union_floor(explicit):
            report.error("local.seconds_mismatch", f"local_model {v(key)}: seconds below the union of its intervals",
                         id=key)
        if stage is not None and trace.launch_of.get(key) != stage.fields.get("launch_id"):
            report.error("clock.launch_mismatch", f"local_model {v(key)} and its stage are in different launches",
                         id=key)
    for key, stage in trace.stages.items():
        held = (stage.end or {}).get("local_models_held")
        if stage.fields.get("level") != "op" or not COUNT_N(held):
            continue
        held = held or 0
        written = intervals.held_written(run, stage)
        launch = trace.launches.get(stage.fields.get("launch_id"))
        # The collector marks an operation or launch whose local records may be lost (e.g. worker_exited).
        incomplete = bool((stage.end or {}).get("local_models_incomplete")) or (
            launch is not None and bool((launch.end or {}).get("local_models_incomplete")))
        if written > held or (written < held and launch is not None and launch.end is not None and not incomplete):
            report.error("local.held_mismatch", f"stage {v(key)}: {held} held local model calls, {written} recorded "
                         "with this held_by", id=key)
        elif written < held:
            report.warn("local.held_missing", f"stage {v(key)}: {held - written} held local model calls were not "
                        "written (launch killed, or marked local_models_incomplete)", id=key)
    return dict(computable)


# ---------------------------------------------------------------- 3. leaks
def _strings(value, path=(), *, keys=False):
    if isinstance(value, dict):
        for key, child in value.items():
            if keys:
                yield (*path, key), key
            yield from _strings(child, (*path, key), keys=keys)
    elif isinstance(value, list):
        for child in value:
            yield from _strings(child, path, keys=keys)
    elif isinstance(value, str):
        yield path, value


def _content(value, inside=False, path=()):
    """Text a run stored in its result files: prompts, answers, evidence, errors, judge calls. Yields
    (text, exempt): exempt only at the error paths the framework writes (ERROR_PATHS), where a model name may
    stand; anywhere else, whatever the key is called, the text is checked as text."""
    if isinstance(value, dict):
        for key, child in value.items():
            if key in STRUCTURAL_KEYS:
                continue
            yield from _content(child, inside or key in CONTENT_KEYS, (*path, key))
    elif isinstance(value, list):
        for child in value:
            yield from _content(child, inside, (*path, "[]"))
    elif isinstance(value, str) and inside:
        yield value, path in ERROR_PATHS


def _model_names(run):
    """Model names the run itself configured or recorded as labels: exempt from the text rule only where one stands
    whole, as one run of name characters, at an error path of a result row."""
    manifest = run.manifest if isinstance(run.manifest, dict) else {}
    roles = manifest.get("roles") if isinstance(manifest.get("roles"), dict) else {}
    prices = (manifest.get("prices") or {}).get("models") if isinstance(manifest.get("prices"), dict) else None
    found = [s.get("model") for s in roles.values() if isinstance(s, dict)]
    found += list(prices) if isinstance(prices, dict) else []
    for _, record in run.trace.records:
        if record.get("type") == "request":
            found.append(record.get("model" if record.get("event") == "start" else "response_model"))
    # The type first: a broken field (a list, an object) must not stop the leak check.
    return {n for n in found if isinstance(n, str) and _LABEL.fullmatch(n) and TEXT_RUN.fullmatch(n)}


def _check_nested(kind, field, value, report, line):
    """Keys inside a field: a fixed set where the format has one, else checked names; usage_raw is flat."""
    allowed = NESTED.get((kind, field), MISSING)
    depth_limit = 1 if (kind, field) == ("request", "usage_raw") else USAGE_LEVELS
    field = report.show(field, field=True)

    def walk(child, depth):
        if isinstance(child, list):
            for item in child:
                walk(item, depth)
            return
        if not isinstance(child, dict):
            return
        if depth >= depth_limit:
            report.error("leak.field_value", f"{kind}.{field}: nested deeper than {depth_limit}", line=line)
            return
        for name, item in child.items():
            if not isinstance(name, str) or not _KEY.fullmatch(name.replace(".", "_")):
                report.error("leak.field_value", f"{kind}.{field}: a key that is not a name "
                             f"({report.show(name, field=True)})", line=line)
                continue
            if depth == 0 and isinstance(allowed, set) and name not in allowed:
                report.error("leak.field_not_allowed", f"{kind}.{field}.{report.show(name, field=True)}", line=line)
            walk(item, depth + 1)

    walk(value, 0)


def _check_leaks(run, report):
    """Find text matches before writing diagnostics that could show the matched labels."""
    trace = run.trace
    leaves = {text for _, record in trace.records for _, text in _strings(record, keys=True) if len(text) >= GRAM}
    candidates = leaves | {text for _, text in _strings(run.manifest, keys=True) if len(text) >= GRAM}
    entry = run.manifest.get("method_entry") if isinstance(run.manifest, dict) else None
    upstream = entry.get("upstream") if isinstance(entry, dict) else None
    if intervals.upstream_valid(upstream):
        candidates.update(part for part in upstream["package"].split("==") if len(part) >= GRAM)
    for rows in run.rows.values():
        candidates.update(qid for qid in rows if len(qid) >= GRAM)
    candidates.update(key for key, _ in _result_stages(run) if STR(key) and len(key) >= GRAM)
    models = _model_names(run)
    grams = defaultdict(set)
    for leaf in candidates:
        for i in range(len(leaf) - GRAM + 1):
            grams[leaf[i:i + GRAM]].add(leaf)
    if grams:
        for name, rows in run.rows.items():
            found = set()
            for row in rows.values():
                for text, exempt in _content(row):
                    for match in TEXT_RUN.finditer(text):
                        token = match.group()
                        hits = set()
                        for i in range(len(token) - GRAM + 1):
                            hits.update(grams.get(token[i:i + GRAM], ()))
                        if exempt and token in models:
                            # The whole name of a model: the hits that are model names are not text.
                            report.tainted.update(hits)
                            hits -= models
                        found.update(hits)
            report.tainted.update(found)
            if not leaves.isdisjoint(found):
                report.error("leak.text", f"a {GRAM}-character piece of text from {name}.jsonl is in trace.jsonl")

    raw = (run.path / "trace.jsonl").read_bytes()
    for pattern in KEY_PATTERNS:
        if pattern.search(raw):
            report.error("leak.key_pattern", f"trace.jsonl contains a value shaped like a credential "
                         f"({'sk-' if b'sk-' in pattern.pattern else 'Bearer'})")
    for line, record in trace.records:
        kind = record.get("type")
        kind = kind if kind in TYPES else "record"
        allowed = ALLOWED.get(kind, set()) | COMMON
        for key, child in record.items():
            field = report.show(key, field=True)
            if key not in allowed:
                report.error("leak.field_not_allowed", f"{kind}.{field}", line=line)
            if isinstance(child, (dict, list)):
                _check_nested(kind, key, child, report, line)
        for path, text in _strings(record):
            if text and not _LABEL.fullmatch(text):
                location = ".".join(str(report.show(p, field=True)) for p in path)
                report.error("leak.field_value", f"{kind}.{location}: not an identifier "
                             f"({report.show(text)})", line=line)
    return True


# ---------------------------------------------------------------- 4. manifest (主控修正 6)
MANIFEST_KEYS = (("run_id",), ("trace_schema",), ("dataset",), ("dataset", "benchmark"), ("dataset", "name"),
                 ("dataset", "tier"), ("dataset", "version"), ("dataset", "chats"), ("dataset", "sample"),
                 ("dataset", "seed"), ("dataset", "limit"), ("dataset", "files"), ("code_hashes",),
                 ("code_hashes", "prompts"), ("code_hashes", "scoring"), ("code_hashes", "adapter"), ("prices",),
                 ("prices", "models"), ("roles",), ("roles", "reader"), ("roles", "judge"), ("retry_limits",))
NOT_NULL = {("run_id",), ("trace_schema",), ("dataset", "benchmark"), ("dataset", "version"), ("code_hashes", "prompts"),
            ("code_hashes", "scoring"), ("code_hashes", "adapter"), ("prices", "models"), ("roles", "reader"),
            ("roles", "judge")}
NOT_NULL_BY_BENCHMARK = {"beam": {("dataset", "tier")},
                         "longmemeval": {("dataset", "sample"), ("dataset", "seed")}}  # 0 is a value


def _check_manifest(run, report):
    manifest, v = run.manifest, report.show
    if manifest is None:
        report.error("manifest.missing", "manifest.json")
        return {"missing": ["manifest.json"]}
    missing = []
    required = NOT_NULL | NOT_NULL_BY_BENCHMARK.get(manifest.get("benchmark"), set())
    for path in MANIFEST_KEYS:
        value, found = manifest, True
        for key in path:
            if not isinstance(value, dict) or key not in value:
                found = False
                break
            value = value[key]
        name = ".".join(path)
        if not found:
            if len(path) == 1 or name.rsplit(".", 1)[0] not in missing:
                missing.append(name)
        elif path in required and value in (None, ""):
            missing.append(name)
        elif path == ("prices", "models") and not value:
            report.warn("manifest.prices_empty", "the price table is empty: every cost is an unpriced lower bound")
    for name in missing:
        report.error("manifest.missing", name)
    roles = manifest.get("roles") if isinstance(manifest.get("roles"), dict) else {}
    for name, value in (manifest.get("code_hashes") or {}).items():
        if value is not None and not (isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)):
            report.error("manifest.code_hash", f"code_hashes.{v(name)}")
    if manifest.get("trace_schema") not in (None, SCHEMA):
        report.error("schema.version", f"manifest trace_schema {v(manifest.get('trace_schema'))}")
    runs = {launch.fields.get("run_id") for launch in run.trace.launches.values() if launch.start is not None}
    if manifest.get("run_id") is not None and runs and runs != {manifest["run_id"]}:
        report.error("manifest.run_id", "launch run_id differs from manifest.json")
    dataset = manifest.get("dataset") if isinstance(manifest.get("dataset"), dict) else {}
    if "benchmark" in dataset and dataset["benchmark"] != manifest.get("benchmark"):
        report.error("manifest.benchmark", "dataset.benchmark differs from benchmark")
    files = dataset.get("files")
    if "files" in dataset and (not isinstance(files, list) or not files or not all(
            isinstance(f, dict) and STR(f.get("path")) and isinstance(f.get("sha256"), str)
            and re.fullmatch(r"[0-9a-f]{64}", f["sha256"]) and INT(f.get("bytes")) for f in files)):
        report.error("manifest.files", "dataset.files must list every file with path, sha256 and bytes")
    entry = manifest.get("method_entry") if isinstance(manifest.get("method_entry"), dict) else {}
    limits = manifest.get("retry_limits") if isinstance(manifest.get("retry_limits"), dict) else {}
    declared = entry.get("roles") or []
    if not isinstance(declared, list) or not all(STR(role) and role for role in declared):
        report.error("manifest.roles", "method_entry.roles must be a list of role names")
        declared = []
    for field, valid in (("usage_gaps", intervals.gaps_valid), ("upstream", intervals.upstream_valid)):
        if field in entry and not valid(entry[field]):
            report.error("manifest.method_entry", f"method_entry.{field} is not in the form the registry declares")
    _check_roles_seen(run, report, entry, declared)
    required = {"reader", "judge", *declared}
    used = set(required)
    for request in run.trace.requests.values():
        fields = request.fields
        role = fields.get("role")
        if STR(role) and intervals.model_class(fields.get("path")) != "service":
            used.add(role)
    for role in sorted(used):
        settings, retry = roles.get(role), limits.get(role)
        for group, valid in (("roles", isinstance(settings, dict) and STR(settings.get("model")) and settings["model"]),
                             ("retry_limits", isinstance(retry, dict) and bool(retry) and "max_retries" in retry
                              and COUNT_N(retry["max_retries"]))):
            if not valid:
                name = f"{group}.{v(role)}"
                if role in required or role in roles:
                    report.error("manifest.roles", f"{name} is missing or incomplete")
                else:  # neither declared nor configured, only used inline: its numbers are still counted
                    report.warn("manifest.roles_inline", f"{name} is missing or incomplete (role not declared)")
                if name not in missing:
                    missing.append(name)
    return {"dataset": {k: v(dataset.get(k), numeric=True) for k in ("benchmark", "name", "tier", "version", "chats",
                                                                     "sample", "seed", "limit")},
            "files": len(files) if isinstance(files, list) else None,
            "code_hashes": report.show_deep(manifest.get("code_hashes")),
            "roles": {str(v(r)): v((s or {}).get("model")) if isinstance(s, dict) else None for r, s in roles.items()},
            "prices": {"snapshot": v((manifest.get("prices") or {}).get("snapshot")),
                       "models": len((manifest.get("prices") or {}).get("models") or {})},
            "retry_limits": report.show_deep(limits), "missing": missing}


RUNNER_KINDS = ("answer", "judge_primary", "judge_secondary", "judge_native")


def _op_ended_ok(run, *kinds):
    return any(s.fields.get("level") == "op" and s.fields.get("kind") in kinds and (s.end or {}).get("status") == "ok"
               for s in run.trace.stages.values())


def _gap_excuses(role, gaps):
    """A declared gap of the maintenance that says this role's requests are not to be seen (by what its name says)."""
    for gap in gaps:
        if gap["scope"] in ("write", "settle", "any"):
            embeds, reranks = "embed" in role, "rerank" in role
            if gap["kind"] == "other" or (gap["kind"] == "embed" and embeds) or (gap["kind"] == "rerank" and reranks) \
                    or (gap["kind"] == "chat" and not (embeds or reranks)):
                return True
    return False


def _check_roles_seen(run, report, entry, declared):
    """A method behind the counting proxy that built something but sent no request of a role it declared has most
    likely reached its model by another way, and its usage would be counted as nothing. Not asked for: a run that built
    nothing (all restored), and `reader`, `judge` unless the method's own answer ran, for they may be used by it alone."""
    if not entry.get("python") or not declared or not _op_ended_ok(run, "build"):
        return
    stages = run.trace.stages
    native = any(s.fields.get("kind") == "native_answer" and s.fields.get("level") == "op"
                 and (s.end or {}).get("status") in ("ok", "failed") and not _native_without_answer(run, s)
                 for s in stages.values())
    # Requests of the method itself: the reader and judge of the runner may have a role of the same name.
    seen = {r.fields.get("role") for r in run.trace.requests.values()
            if getattr(stages.get(r.fields.get("stage_id")), "fields", {}).get("kind") not in RUNNER_KINDS}
    gaps = intervals.usage_gaps(run.manifest)
    for role in declared:
        if role in seen or (role in ("reader", "judge") and not native) or _gap_excuses(role, gaps):
            continue
        report.warn("coverage.role_unseen", f"role {report.show(role)} is declared by the method, which built "
                    "something, but no request of it is in the detail: its usage may bypass the counting proxy",
                    id=role)


# ---------------------------------------------------------------- 5. reconciling with summary.json
def _result_stages(run, report=None):
    """Stage ids the result rows name: summary.json is computed from exactly these."""
    for row in run.rows["ingest"].values():
        attempts = row.get("previous_attempts", [])
        if not isinstance(attempts, list) or any(not isinstance(a, dict) for a in attempts):
            if report is not None:
                report.error("field.type", f"ingest row {report.show(row['history_id'])}: invalid previous_attempts")
            attempts = [a for a in attempts if isinstance(a, dict)] if isinstance(attempts, list) else []
        for attempt in [*attempts, row]:
            yield attempt.get("stage_id"), ("ingest", row["history_id"], attempt)
    for qid, row in run.rows["recall"].items():
        for prefix in ("", "native_"):
            yield row.get(f"{prefix}stage_id"), (f"{prefix}recall", qid, row)
    for qid, row in run.rows["answers"].items():
        yield row.get("stage_id"), ("answer", qid, row)
    for qid, row in run.rows["judgements"].items():
        for field in ("primary", "secondary", "native"):
            result = row.get(field)
            if isinstance(result, dict):
                yield result.get("stage_id"), (f"judge_{field}", qid, result)


def _referenced(run, report):
    refs, has_legacy = {}, False
    for stage_id, entry in _result_stages(run, report):
        what, ident, row = entry
        if stage_id is None:
            # Optional native recall and rows for skipped work need no matching operation.
            present = what != "native_recall" or "native_usage" in row or "native_timing" in row
            if present and row.get("status") != "skipped":
                has_legacy = True
        elif not STR(stage_id) or not stage_id:
            report.error("field.type", f"{what} row {report.show(ident)}: invalid stage_id {report.show(stage_id)}")
        else:
            refs[stage_id] = entry
    return refs, has_legacy


def _bucket(kind):
    return "reader" if kind == "answer" else "judge" if kind.startswith("judge_") else "method"


def _tokens(request):
    end = request.end or {}
    if end.get("usage_status") not in KNOWN_USAGE_STATUS or not isinstance(end.get("usage"), dict):
        return None
    usage = end["usage"]
    if set(usage) != set(TOKENS) or not all(COUNT_N(count) for count in usage.values()):
        return None
    return {name: usage[name] or 0 for name in TOKENS}


def _model(run, request, bucket):
    if bucket in ("reader", "judge"):
        return ((run.manifest or {}).get("roles") or {}).get(request.fields.get("role"), {}).get("model") \
            or request.fields.get("model") or "unknown"
    return request.fields.get("model") or (request.end or {}).get("response_model") or "unknown"


def _given_up(run, refs):
    """Requests whose operation stopped waiting for usage."""
    trace, found = run.trace, set()
    for stage_id in refs:
        stage = trace.stages.get(stage_id)
        running = (stage.end or {}).get("requests_running") if stage is not None else None
        if not INT(running) or not running or stage.t1_ns is None:
            continue
        late = [r for r in trace.requests_of([stage_id]) if r.t1_ns is None or r.t1_ns > stage.t1_ns]
        late.sort(key=lambda r: math.inf if r.t1_ns is None else r.t1_ns, reverse=True)
        found.update(r.key for r in late[:running])
    return found


def _opaque(run, stage):
    """An operation whose model calls summary.json holds as unknown: a remote service (credits) or an in-process
    method calling its models through its own SDK."""
    return stage is not None and ("credits" in (stage.end or {})
                                  or intervals.method_visibility(run.manifest)[0] != "ok")


def _check_attempts(run, refs, report):
    """Result rows name existing stages; an operation no row names needs a reason: a later attempt of the same
    question or history, or a launch that did not finish."""
    trace, v = run.trace, report.show
    later = defaultdict(list)
    for stage in trace.stages.values():
        fields = stage.fields
        if stage.start is not None and fields.get("level") == "op":
            target = fields.get("question_id") or fields.get("history_id")
            later[(fields.get("kind"), target)].append(stage.start_line)
    explained = Counter()
    for key, stage in trace.stages.items():
        fields = stage.fields
        if stage.start is None or fields.get("level") != "op" or fields.get("kind") not in OP_KINDS or key in refs:
            continue
        launch = trace.launches.get(fields.get("launch_id"))
        target = fields.get("question_id") or fields.get("history_id")
        if launch is None or launch.end is None or launch.end.get("status") != "ok":
            explained["unfinished_launch"] += 1
        elif _native_without_answer(run, stage):
            explained["native_without_answer"] += 1
        elif any(line > stage.start_line for line in later[(fields.get("kind"), target)]):
            explained["later_attempt"] += 1
        else:
            report.error("sum.unexplained_attempt", f"{v(fields.get('kind'))} stage {v(key)}: no result row names it,"
                         " no later attempt replaced it and its launch finished", id=key)
    return dict(explained)


def _native_without_answer(run, stage):
    """Use the outcome of this attempt. Old runs can identify the last successful empty attempt by its result rows."""
    if stage.fields.get("kind") != "native_answer" or (stage.end or {}).get("status") != "ok":
        return False
    if "native_result" in stage.end:
        return stage.end["native_result"] == "none"

    def legacy_empty():
        last = {}
        for attempt in run.trace.stages.values():
            question = attempt.fields.get("question_id")
            if attempt.start is not None and isinstance(question, str) \
                    and attempt.fields.get("kind") == "native_answer" and attempt.fields.get("level") == "op":
                last[question] = attempt
        return {s.key for question, s in last.items()
                if (answer := run.rows["answers"].get(question, {})).get("native_status") == "ok"
                and answer.get("native_answer") is None
                and run.rows["recall"].get(question, {}).get("native_stage_id") != s.key}

    return stage.key in intervals._memo(run, "legacy_empty_native", legacy_empty)


def _reconcile(run, report):
    trace = run.trace
    launches = [l for l in trace.launches.values() if l.start is not None]
    last = max(launches, key=lambda l: l.fields.get("seq") if INT(l.fields.get("seq")) else 0) if launches else None
    finished = last is not None and last.end is not None and last.end.get("status") == "ok"
    unavailable = {"available": False, "items": {}, "known_differences": {}}
    refs, has_legacy = _referenced(run, report)
    for stage_id, (what, ident, _) in refs.items():
        if stage_id not in trace.stages or trace.stages[stage_id].start is None:
            report.error("fk.result_stage", f"{what} row {report.show(ident)} names missing stage "
                         f"{report.show(stage_id)}", id=stage_id)
    if run.summary_state == "missing":
        if finished:
            report.error("sum.missing", "the last launch finished but there is no summary.json")
        else:
            report.warn("sum.no_summary", "no summary.json: the run did not finish a launch")
        return unavailable
    if run.summary_state == "unreadable":
        (report.error if finished else report.warn)("sum.unreadable", "summary.json is not readable or has no "
                                                    "telemetry object")
        return unavailable
    summary = run.summary["telemetry"]
    if "stopped_unattributed" in (run.manifest or {}) or not finished:
        report.warn("sum.stale_summary", "the last launch did not finish: summary.json is older than the trace "
                    "(stopped_unattributed waits for the next launch)")
        return unavailable
    first = launches[0].start
    if first.get("resumed") is True and first.get("seq") == 1 and has_legacy:
        report.warn("sum.legacy_results", "the first traced launch resumed earlier work; result rows without "
                    "stage_id cannot be reconciled with summary.json")
        return unavailable
    prices = ((run.manifest or {}).get("prices") or {}).get("models") or {}
    explained = _check_attempts(run, refs, report)
    given_up = _given_up(run, refs)
    model_usage = {name: empty_usage() for name in ("method", "reader", "judge", "unattributed")}
    raw_usage = {name: empty_usage() for name in model_usage}
    known = defaultdict(lambda: defaultdict(lambda: Counter()))
    service = Counter()
    retried = getattr(trace, "retries", set()) | getattr(trace, "inferred", set())
    chain_attempts = getattr(trace, "explained", set())  # unlinked attempts of an unmatched retry's own chain

    def differ(code, bucket, tokens, unknown=False):
        entry = known[code][bucket]
        entry["calls"] += 1
        if unknown or tokens is None:
            entry["unknown_usage_calls"] += 1
        for name, value in (tokens or {}).items():
            entry[name] += value

    for request in trace.requests.values():
        if request.start is None:
            continue
        fields = request.fields
        stage = trace.stages.get(fields.get("stage_id")) if fields.get("stage_id") else None
        launch = trace.launches.get(fields.get("launch_id"))
        tokens = _tokens(request)
        if stage is None:
            bucket = "method" if fields.get("attribution") == "late" else "unattributed"
        else:
            bucket = _bucket(stage.fields.get("kind") or "")
        if intervals.model_class(fields.get("path")) == "service":
            service[bucket] += 1  # a remote memory service, not a model call: its model calls are not visible
            continue
        if stage is None:
            if launch is not None and launch.end is None:
                differ("killed_launch", bucket, tokens)
                continue
        else:
            if stage.fields.get("kind") == "source_lookup":
                differ("source_lookup", bucket, tokens)
                continue
            if fields.get("stage_id") not in refs:
                differ("native_without_answer" if _native_without_answer(run, stage) else "superseded_attempts",
                       bucket, tokens)
                continue
        model = _model(run, request, bucket)
        add_call(raw_usage[bucket], model, tokens, prices)
        counted = tokens
        if bucket in ("reader", "judge"):
            if request.key in retried:
                differ("attempt_vs_call", bucket, tokens)
                continue  # the SDK retried it: one logical call, counted at its last attempt
            if request.key in chain_attempts:
                differ("retry_unmatched", bucket, tokens)
                continue
            counted = tokens if _ok_request(request) else None
        end = request.end or {}
        usage_difference = None
        if tokens is not None and end.get("timed_out") is not True:
            if end.get("usage_from_tail") is True:
                usage_difference = "usage_from_tail"
            elif end.get("usage_status") == "interrupted" and end.get("error_class") not in (None, "ProviderError"):
                # A transport exception releases the collector with unknown usage. The trace keeps the partial body.
                usage_difference = "interrupted_transport"
        if usage_difference is not None:
            differ(usage_difference, bucket, tokens, unknown=True)
            recovered = empty_usage()
            add_call(recovered, model, tokens, prices)
            known[usage_difference][bucket]["usd"] += usage_cost(recovered, prices)["total"]
            counted = None
        elif request.key in given_up and not (end.get("timed_out") is True and tokens is not None):
            differ("late_after_wait", bucket, tokens, unknown=True)
            counted = None
        add_call(model_usage[bucket], model, counted, prices)
    opaque = sum(1 for stage_id, (what, _, _) in refs.items()
                 if what in ("ingest", "recall", "native_recall") and _opaque(run, trace.stages.get(stage_id)))
    if opaque:  # summary.json adds these operations as unknown usage: so does the trace
        model_usage["method"] = add_usage(model_usage["method"], unknown_usage())
        model_usage["method"].pop("credits", None)

    items = {}

    def compare(name, expected, found, tolerance=0.0):
        if found is not None and not NUM(found):
            items[name] = {"summary": report.show(expected, numeric=True) if expected is not MISSING else None,
                           "trace": report.show(found), "diff": None, "ok": False}
            report.error("sum.mismatch", f"{name}: invalid trace value {report.show(found)}")
            return
        if expected is MISSING:
            items[name] = {"summary": None, "trace": found, "diff": None, "ok": False, "missing": True}
            report.error("sum.mismatch", f"{name}: missing from summary.json")
            return
        if expected is not None and not NUM(expected):
            items[name] = {"summary": report.show(expected), "trace": found, "diff": None, "ok": False}
            report.error("sum.mismatch", f"{name}: invalid summary value {report.show(expected)}")
            return
        if expected is None or found is None:
            same = expected is None and found is None
        else:
            same = expected == found if tolerance == 0 else math.isclose(expected, found, rel_tol=0, abs_tol=tolerance)
        items[name] = {"summary": expected, "trace": found,
                       "diff": None if expected is None or found is None else found - expected, "ok": bool(same)}
        if not same:
            report.error("sum.mismatch", f"{name}: summary {report.show(expected, numeric=True)}, "
                         f"trace {report.show(found, numeric=True)}")

    totals = summary.get("totals") if isinstance(summary.get("totals"), dict) else {}
    for bucket, usage in model_usage.items():
        reference = totals.get(bucket) if isinstance(totals.get(bucket), dict) else None
        for field in USAGE_FIELDS:
            expected = MISSING if reference is None else reference.get(
                field, 0 if field == "cache_write_tokens" else MISSING)
            compare(f"{bucket}.{field}", expected, usage.get(field))
    by_bucket = summary.get("cost_usd_by_bucket") if isinstance(summary.get("cost_usd_by_bucket"), dict) else {}
    costs = {"method": usage_cost(add_usage(model_usage["method"], model_usage["unattributed"]), prices),
             "reader": usage_cost(model_usage["reader"], prices), "judge": usage_cost(model_usage["judge"], prices)}
    for bucket, cost in costs.items():
        compare(f"cost_usd.{bucket}", by_bucket.get(bucket, MISSING), cost["total"], 1e-9)
    overall = usage_cost(add_usage(*model_usage.values()), prices)["total"]
    cost = summary.get("cost_usd") if isinstance(summary.get("cost_usd"), dict) else {}
    compare("cost_usd.total", cost.get("total", MISSING), overall, 1e-9)
    compare("cost_usd_by_bucket.total", by_bucket.get("total", MISSING), overall, 1e-9)
    ingest = summary.get("ingest") if isinstance(summary.get("ingest"), dict) else {}
    compare("ingest.seconds", ingest.get("seconds", MISSING), _ingest_seconds(run), 1e-6)
    _reconcile_seconds(run, refs, summary, compare, report.show)
    return {"available": True, "items": items,
            "known_differences": {code: {bucket: dict(c) for bucket, c in buckets.items()}
                                  for code, buckets in known.items()},
            "service_requests": dict(service), "unreferenced_attempts": explained,
            "attempt_totals": {bucket: {f: u.get(f) for f in USAGE_FIELDS} for bucket, u in raw_usage.items()}}


def _ingest_seconds(run):
    """summary.json's ingest seconds: write + settle of every build attempt, where write = max(0, T - settle);
    0 when every history was restored from the cache."""
    trace, total = run.trace, 0.0
    for row in run.rows["ingest"].values():
        for attempt in [*row.get("previous_attempts", []), row]:
            if not isinstance(attempt, dict) or attempt.get("cached"):
                continue
            stage = trace.stages.get(attempt.get("stage_id"))
            seconds = (stage.end or {}).get("seconds") if stage is not None else None
            if not NUM(seconds):
                return None
            settle = 0.0
            if (stage.end or {}).get("settle_measured"):
                for child in trace.children(stage.key):
                    end = child.end or {}
                    if child.fields.get("level") == "phase" and child.fields.get("phase") == "settle":
                        part = end.get("reported_seconds") if NUM(end.get("reported_seconds")) else end.get("seconds")
                        settle += part if NUM(part) else 0
            total += max(seconds, settle)
    return total


def _reconcile_seconds(run, refs, summary, compare, show):
    trace = run.trace
    wrong = 0
    for stage_id, (what, ident, row) in refs.items():
        if not isinstance(row, dict):
            continue
        stage = trace.stages.get(stage_id)
        field = "native_timing" if what == "native_recall" else "timing"
        stored = (row.get(field) or {}).get("seconds") if isinstance(row.get(field), dict) else None
        if stage is None or stored is None:
            continue
        seconds = (stage.end or {}).get("seconds")
        if not NUM(seconds) or not NUM(stored) or not math.isclose(seconds, stored, rel_tol=0, abs_tol=1e-9):
            wrong += 1
            compare(f"rows.{what}.{show(ident)}.seconds", stored, seconds, 1e-9)
    compare("rows.seconds_mismatches", 0, wrong)
    seconds = {s: (trace.stages[s].end or {}).get("seconds") for s in refs if s in trace.stages}
    per_question = summary.get("per_question") or {}
    by_kind = defaultdict(dict)
    for stage_id, (what, ident, _) in refs.items():
        if seconds.get(stage_id) is not None:
            by_kind[what][ident] = seconds[stage_id]
    judged = defaultdict(float)
    complete = defaultdict(lambda: True)
    for row in run.rows["judgements"].values():
        qid = row.get("question_id")
        for field in ("primary", "secondary", "native"):
            result = row.get(field)
            if isinstance(result, dict):
                value = by_kind[f"judge_{field}"].get(qid)
                if value is None:
                    complete[qid] = False
                else:
                    judged[qid] += value
    expected = {"recall_seconds": list(by_kind["recall"].values()), "answer_seconds": list(by_kind["answer"].values()),
                "judge_seconds": [v for q, v in judged.items() if complete[q]]}
    for name, values in expected.items():
        stored, found = per_question.get(name) or {}, stats(values) or {}
        for key in ("n", "mean", "median", "p95"):
            compare(f"per_question.{name}.{key}", stored.get(key), found.get(key), 1e-9)


# ---------------------------------------------------------------- 6. coverage (主控修正 5)
def _coverage(run, report, manifest_summary):
    trace = run.trace
    groups = {}
    attribution = Counter()
    for request in trace.requests.values():
        if request.start is None:
            continue
        fields, end = request.fields, request.end or {}
        stage = trace.stages.get(fields.get("stage_id")) if fields.get("stage_id") else None
        key = (stage.fields.get("kind") if stage else None, fields.get("role"), fields.get("transport"))
        group = groups.setdefault(key, Counter())
        group["requests"] += 1
        label = str(report.show(fields.get("attribution")))
        attribution[label] += 1
        group[f"attribution:{label}"] += 1
        status = end.get("usage_status")
        if request.end is None or status == "interrupted":
            group["interrupted"] += 1
        if _tokens(request) is not None:
            group["usage_reported"] += 1
            usage = end["usage"]
            for name in ("cached_tokens", "reasoning_tokens", "cache_write_tokens"):
                group[f"token:{name}"] += usage.get(name) is not None
        elif status in ("missing", "unparsed"):
            group["usage_missing"] += 1
        elif status == "not_provided":
            group["usage_not_provided"] += 1
        if request.end is not None:
            group["ended"] += 1
            group["failed"] += not _ok_request(request)
            group["service_tier"] += end.get("service_tier") is not None
            group["provider_ms"] += end.get("provider_ms") is not None
        group["retry_index"] += fields.get("retry_index") is not None
        group["stream"] += bool(fields.get("stream"))
        group["first_token"] += bool(fields.get("stream")) and isinstance((end.get("t") or {}).get("first_token"), int)
    requests = []
    for (kind, role, transport), group in sorted(groups.items(), key=lambda item: tuple(map(str, item[0]))):
        reported = group["usage_reported"]
        v = report.show
        requests.append({
            "stage_kind": v(kind), "role": v(role), "transport": v(transport), "requests": group["requests"],
            "usage_reported": reported, "usage_missing": group["usage_missing"],
            "usage_not_provided": group["usage_not_provided"], "interrupted": group["interrupted"],
            "failed": group["failed"],
            "token_fields": {name: _ratio(group[f"token:{name}"], reported)
                             for name in ("cached_tokens", "reasoning_tokens", "cache_write_tokens")},
            "service_tier": _ratio(group["service_tier"], group["ended"]),
            "provider_ms": _ratio(group["provider_ms"], group["ended"]),
            "retry_index": _ratio(group["retry_index"], group["requests"]),
            "attribution": {k.split(":", 1)[1]: n for k, n in group.items() if k.startswith("attribution:")}})
    sources = _sources(run, report)
    local = _local_coverage(run, report)
    fields = _fields(run, groups, sources, manifest_summary)
    return {"requests": requests, "attribution": dict(attribution),
            "retry_unlinked": len(getattr(trace, "unlinked", [])),
            "retry_unmatched": len(getattr(trace, "unmatched", [])),
            "sources": sources, "local_models": local, "fields": fields}


def _sources(run, report):
    count = Counter()
    reasons = Counter()
    for qid, row in run.rows["recall"].items():
        items = ((row.get("evidence") or {}).get("items")) or []
        for item in items:
            if not isinstance(item, dict):
                continue
            count["items"] += 1
            if "sources" not in item:
                count["legacy_fields"] += any(k in item for k in ("source_ids", "path"))
                continue
            try:
                sources = validate_sources(item["sources"])
            except (ValueError, TypeError, KeyError):
                count["invalid"] += 1
                report.error("sources.invalid", f"question {report.show(qid)}: a recall item's sources do not have "
                             "the fixed shape", id=qid)
                continue
            count["valid"] += 1
            count["with_refs"] += bool(sources["refs"])
            count["complete"] += sources["complete"]
            if sources["reason"]:
                reasons[str(report.show(sources["reason"]))] += 1
    method = (run.manifest or {}).get("method")
    if count["items"] and not count["with_refs"] and method not in LEGACY_SOURCE_METHODS:
        report.warn("sources.none", f"method {report.show(method)}: no recall item names its sources; no evidence "
                    "metrics")
    items = count["items"]
    return {"items": items, "valid": count["valid"], "invalid": count["invalid"],
            "valid_ratio": _ratio(count["valid"], items), "with_refs": _ratio(count["with_refs"], items),
            "complete": _ratio(count["complete"], items), "reasons": dict(reasons),
            "legacy_fields": count["legacy_fields"]}


def launches_started(trace):
    return [key for key, launch in trace.launches.items() if launch.start is not None]


def _local_coverage(run, report):
    trace = run.trace
    launches = {}
    for key, launch in trace.launches.items():
        if launch.start is None:
            continue
        record = trace.local_status.get(key)
        final = (launch.end or {}).get("local_models_status")
        # The status the metrics use: final on the end line; a killed launch with records collected.
        launches[str(report.show(key))] = report.show(intervals.local_state(run, key)[0])
        has_work = any(trace.launch_of.get(s) == key and stage.fields.get("level") == "op"
                       for s, stage in trace.stages.items())
        has_records = any(trace.launch_of.get(k) == key for k in trace.local_models)
        if record is None and final is None and has_work and not has_records:
            report.warn("local.status_missing", f"launch {report.show(key)} has no local_models line: local model "
                        "time is not collected", id=key)
    records = list(trace.local_models.values())
    if not records and any(intervals.local_state(run, key)[0] == "collected" for key in launches_started(trace)) \
            and _op_ended_ok(run, "build"):
        report.warn("local.no_calls_recorded", "the method is declared to time local models and wrote a history "
                    "(not restored from the cache), but not one call was recorded: its local model time is "
                    "probably not measured")
    gaps = sum(len(intervals.local_gaps(run, key)) for key in trace.launches)
    return {"launches": launches, "records": len(records),
            "devices": sorted({str(report.show(r.get("device"))) for r in records if r.get("device")}),
            "kinds": {str(report.show(k)): n for k, n in Counter(r.get("kind") for r in records).items()},
            "clocks": {str(report.show(k)): n for k, n in Counter(r.get("clock") for r in records).items()},
            "gaps": gaps,
            "incomplete": sum(1 for p in [*trace.stages.values(), *trace.launches.values()]
                              if (p.end or {}).get("local_models_incomplete")),
            "legacy_aggregates": sum(1 for s in trace.stages.values() if (s.end or {}).get("local_models"))}


def _state(field, state, reason=None):
    return {"field": field, "state": state, "reason": reason}


def _fields(run, groups, sources, manifest_summary):
    trace = run.trace
    requests = [r for r in trace.requests.values() if r.start is not None]
    out = []
    unended = sum(1 for r in requests if r.end is None)
    unnumbered = sum(1 for r in requests if r.fields.get("retry_index") is None)
    unlinked = len(getattr(trace, "unlinked", []))
    if not requests:
        out.append(_state(FIELD_NAMES[0], "缺", "没有请求记录"))
    elif unended or unnumbered or unlinked:
        parts = ([f"{unended} 次请求只有开始行"] if unended else []) + (
            [f"{unnumbered}/{len(requests)} 次请求没有客户端自报的重试序号，重试靠推断"] if unnumbered else []) + (
            [f"{unlinked} 次带序号的重试没接上前一次"] if unlinked else [])
        out.append(_state(FIELD_NAMES[0], "部分", "；".join(parts)))
    else:
        out.append(_state(FIELD_NAMES[0], "齐"))
    ended = [r for r in requests if r.end is not None]
    raw_missing = sum(1 for r in ended if r.end.get("usage_status") == "reported" and r.end.get("usage_raw") is None)
    model = [r for r in ended if intervals.model_class(r.fields.get("path")) != "service"
             and r.fields.get("transport") == "http"]
    tiers = sum(1 for r in model if r.end.get("service_tier") is not None)
    if not ended:
        out.append(_state(FIELD_NAMES[1], "缺", "没有结束的请求"))
    elif raw_missing or (model and tiers < len(model)):
        parts = ([f"{raw_missing} 次有用量但缺 usage_raw"] if raw_missing else []) + (
            [f"service_tier 只在 {tiers}/{len(model)} 个响应中返回"] if model and tiers < len(model) else [])
        out.append(_state(FIELD_NAMES[1], "部分", "；".join(parts)))
    else:
        out.append(_state(FIELD_NAMES[1], "齐"))
    failed = [r for r in requests if not _ok_request(r)]
    unknown = sum(1 for r in failed if _tokens(r) is None)
    if not failed:
        out.append(_state(FIELD_NAMES[2], "不适用", "没有失败或中断的请求"))
    elif unknown:
        out.append(_state(FIELD_NAMES[2], "部分", f"{unknown}/{len(failed)} 次失败或中断的请求没有用量（其中 {unended} "
                                                 "次中断在结束行之前），按未知计"))
    else:
        out.append(_state(FIELD_NAMES[2], "齐"))
    answered = [q for q, row in run.rows["answers"].items() if row.get("status") == "ok"]
    spans = {s.fields.get("question_id"): s for s in trace.stages.values()
             if s.fields.get("kind") == "question_e2e" and s.end is not None and s.end.get("status") == "ok"}
    if not answered:
        out.append(_state(FIELD_NAMES[3], "缺", "没有作答成功的题"))
    else:
        timed = sum(1 for q in answered if q in spans and spans[q].end.get("seconds") is not None)
        out.append(_state(FIELD_NAMES[3], "齐") if timed == len(answered) else _state(
            FIELD_NAMES[3], "部分", f"{len(answered) - timed}/{len(answered)} 题没有端到端时间（召回与作答不在同一次启动，"
                                    "或来自没有明细的启动）"))
    launches = [l for l in trace.launches.values() if l.start is not None]
    open_launches = sum(1 for l in launches if l.end is None)
    out.append(_state(FIELD_NAMES[4], "部分", f"{open_launches} 次启动没有结束行，时长只有下限") if open_launches
               else _state(FIELD_NAMES[4], "齐"))
    builds = [s for s in trace.stages.values() if s.fields.get("kind") == "build" and s.fields.get("level") == "op"
              and s.end is not None]
    unattributed = sum(1 for r in requests if r.fields.get("attribution") is None)
    unsplit = sum(1 for s in builds if not s.end.get("settle_measured"))
    if not builds:
        out.append(_state(FIELD_NAMES[5], "不适用", "本次没有写入"))
    elif unsplit or unattributed:
        out.append(_state(FIELD_NAMES[5], "部分", f"{unsplit}/{len(builds)} 次写入没有写入／等待就绪分段"
                                                 "（方法未上报，settle_measured=false）" if unsplit else
                          f"{unattributed} 次请求没有归属"))
    else:
        out.append(_state(FIELD_NAMES[5], "齐"))
    streams = [r for r in ended if r.fields.get("stream")]
    first = sum(1 for r in streams if isinstance((r.end.get("t") or {}).get("first_token"), int))
    out.append(_state(FIELD_NAMES[6], "不适用", "没有流式请求") if not streams else _state(FIELD_NAMES[6], "齐")
               if first == len(streams) else _state(FIELD_NAMES[6], "部分", f"{len(streams) - first}/{len(streams)} "
                                                                            "个流式响应没有生成内容"))
    if not sources["items"]:
        out.append(_state(FIELD_NAMES[7], "缺", "召回条目为空"))
    elif sources["valid"] == sources["items"] and sources["with_refs"] == 1:
        out.append(_state(FIELD_NAMES[7], "齐"))
    elif sources["valid"] or sources["legacy_fields"]:
        out.append(_state(FIELD_NAMES[7], "部分", f"{sources['valid']}/{sources['items']} 条带 sources，"
                                                 f"{sources['legacy_fields']} 条只有旧字段（导出时转换）"))
    else:
        out.append(_state(FIELD_NAMES[7], "缺", "召回条目没有来源"))
    missing = manifest_summary.get("missing") or []
    if manifest_summary.get("unchecked"):
        out.append(_state(FIELD_NAMES[8], "未检查", "manifest 检查出错（check.internal），未能检查"))
    else:
        out.append(_state(FIELD_NAMES[8], "缺", "manifest 缺 " + "、".join(missing)) if missing
                   else _state(FIELD_NAMES[8], "齐"))
    histories = list(trace.histories.values())
    bad = sum(1 for h in histories if h.get("raw_tokens") is None or not (h.get("tokenizer") or {}).get("version"))
    out.append(_state(FIELD_NAMES[9], "缺", "没有历史记录") if not histories else _state(FIELD_NAMES[9], "齐")
               if not bad else _state(FIELD_NAMES[9], "部分", f"{bad}/{len(histories)} 份历史缺原始 token 或分词器版本"))
    restores = [s for s in trace.stages.values() if s.fields.get("kind") == "restore" and s.fields.get("level") == "op"
                and s.end is not None]
    unnamed = sum(1 for s in restores if not s.end.get("build_stage_id"))
    out.append(_state(FIELD_NAMES[10], "不适用", "本次没有复用记忆") if not restores else _state(FIELD_NAMES[10], "齐")
               if not unnamed else _state(FIELD_NAMES[10], "部分", f"{unnamed}/{len(restores)} 次复用来自没有构建记录的旧缓存"))
    return out


# ---------------------------------------------------------------- 7. stage times without the API
def _occupancy(run):
    trace = run.trace
    by = defaultdict(list)
    for key, stage in trace.stages.items():
        if stage.start is None or stage.t0_ns is None:
            continue
        by[(stage.fields.get("kind"), stage.fields.get("level"))].append(intervals.stage_occupancy(run, key))
    result = defaultdict(dict)
    for (kind, level), found in sorted(by.items(), key=lambda item: tuple(map(str, item[0]))):
        result[kind][level] = {metric: intervals.summarize(found, metric) for metric in intervals.METRICS}
    for key, stage in trace.stages.items():
        if stage.fields.get("level") == "op" and stage.fields.get("kind") == "build" and stage.end is not None:
            for phase in ("write", "settle"):
                by[("build", phase)].append(intervals.phase_occupancy(run, key, phase))
    for phase in ("write", "settle"):
        if by[("build", phase)]:
            result["build"][phase] = {metric: intervals.summarize(by[("build", phase)], metric)
                                      for metric in intervals.METRICS}
    launches = [intervals.launch_occupancy(run, key) for key, launch in trace.launches.items()
                if launch.start is not None and launch.t0_ns is not None]
    result["launch"]["all"] = {metric: intervals.summarize(launches, metric) for metric in intervals.METRICS}
    result["run"] = {"total_s": intervals.run_total(run)}
    return dict(result)


# ---------------------------------------------------------------- entry points
def check_run(path):
    path = Path(path)
    run = read_run(path)
    report = Report()
    base = {"run_dir": str(path), "readable": run.format == "trace"}
    if run.format != "trace":
        reason = "no such directory" if not path.is_dir() else "no trace.jsonl: a run from before the detail"
        return {**base, "ok": False, "reason": reason, "errors": [], "warnings": []}
    trace = run.trace
    if trace.unreadable:
        report.warn("parse.unreadable", f"{trace.unreadable} line(s) of trace.jsonl are not JSON objects "
                    "(a cut-off write is kept and skipped)")
    for name, bad in run.unreadable.items():
        if bad:
            report.warn("parse.unreadable_result", f"{bad} line(s) of {name}.jsonl are not JSON objects")

    def section(name, check, *args, default=None):
        """A check that breaks is an error of its own; only the section and the exception class are shown."""
        try:
            return check(*args)
        except Exception as error:  # noqa: BLE001 - reported, never raised past the check
            report.error("check.internal", f"{name}: {type(error).__name__}")
            return default

    if section("leaks", _check_leaks, run, report, default=False) is not True:
        report.blind = True
    for line in trace.invalid_records:
        report.error("field.type", "trace.jsonl record must be an object", line=line)
    for name, line, key in run.invalid_results:
        detail = f"{key} must be a string" if key else "record must be an object"
        report.error("field.type", f"{name}.jsonl: {detail}", line=line)
    section("records", _check_records, trace, report)
    stopped = section("pairs", _check_pairs, trace, report, default=True)
    section("keys", _check_keys, run, report, stopped)
    computable = section("time", _check_time, run, report, default={})
    manifest_summary = section("manifest", _check_manifest, run, report, default={"missing": [], "unchecked": True})
    reconcile = section("reconcile", _reconcile, run, report,
                        default={"available": False, "items": {}, "known_differences": {}})
    coverage = section("coverage", _coverage, run, report, manifest_summary,
                       default={"requests": [], "attribution": {}, "sources": {}, "local_models": {}, "fields": []})
    occupancy = section("occupancy", _occupancy, run, default={}) if not report.errors else {}
    counts = Counter(str(report.show(record.get("type"))) for _, record in trace.records)
    return {
        **base, "ok": not report.errors, "errors": report.errors, "warnings": report.warnings,
        "counts": {"lines": len(trace.records) + len(trace.invalid_records) + trace.unreadable,
                   "unreadable": trace.unreadable, "by_type": dict(counts), "launches": len(trace.launches),
                   "launches_ended": sum(1 for l in trace.launches.values() if l.end is not None),
                   "stages": len(trace.stages), "requests": sum(1 for r in trace.requests.values() if r.start),
                   "local_models": len(trace.local_models), "histories": len(trace.histories),
                   "questions": len(trace.questions),
                   "interrupted": {kind: sum(1 for p in table.values() if p.start is not None and p.end is None)
                                   for kind, table in (("launches", trace.launches), ("stages", trace.stages),
                                                       ("requests", trace.requests))}},
        "computable": computable, "manifest": manifest_summary, "reconcile": reconcile, "coverage": coverage,
        "occupancy": occupancy}


def _grouped(entries):
    return ", ".join(f"{code} ×{n}" if n > 1 else code for code, n in Counter(e["code"] for e in entries).items())


def _fmt(value):
    return "—" if value is None else f"{value:.0%}" if isinstance(value, float) else str(value)


def render(report):
    """A short plain-text summary for a terminal."""
    lines = [f"trace-check {report['run_dir']}: {'通过' if report['ok'] else '未通过'}"]
    counts = report["counts"]
    lines.append(f"  明细 {counts['lines']} 行：启动 {counts['launches']}（结束 {counts['launches_ended']}）、阶段 "
                 f"{counts['stages']}、请求 {counts['requests']}、本地模型 {counts['local_models']}；读不出 "
                 f"{counts['unreadable']} 行；中断：阶段 {counts['interrupted']['stages']}、请求 "
                 f"{counts['interrupted']['requests']}")
    lines.append(f"  错误 {len(report['errors'])} 项" + (f"：{_grouped(report['errors'])}" if report["errors"] else ""))
    for entry in report["errors"][:20]:
        lines.append(f"    - {entry['code']}: {entry['detail']}" + (f" (第 {entry['line']} 行)" if entry["line"] else ""))
    lines.append(f"  警告 {len(report['warnings'])} 项" + (f"：{_grouped(report['warnings'])}"
                                                         if report["warnings"] else ""))
    reconcile = report["reconcile"]
    if reconcile["available"]:
        wrong = [name for name, item in reconcile["items"].items() if not item["ok"]]
        lines.append(f"  对账 summary.json：{len(reconcile['items'])} 项，" + (f"{len(wrong)} 项不一致" if wrong else "全部一致"))
        if reconcile.get("service_requests"):
            lines.append(f"    记忆服务请求（不是模型调用，不计入用量）：{reconcile['service_requests']}")
        for code, buckets in reconcile["known_differences"].items():
            parts = "；".join(f"{b} 请求 {c.get('calls', 0)}、输入 {c.get('prompt_tokens', 0)}" for b, c in buckets.items())
            lines.append(f"    已知差异 {code}：{parts}")
    else:
        lines.append("  对账 summary.json：跳过（见警告）")
    coverage = report["coverage"]
    lines.append("  请求覆盖（阶段/角色：请求数，有用量/缺用量/中断，缓存/推理字段，service_tier，provider_ms，重试序号）")
    for group in coverage["requests"]:
        tokens = group["token_fields"]
        lines.append(f"    {group['stage_kind']}/{group['role']}: {group['requests']}，{group['usage_reported']}/"
                     f"{group['usage_missing']}/{group['interrupted']}，{_fmt(tokens['cached_tokens'])}/"
                     f"{_fmt(tokens['reasoning_tokens'])}，{_fmt(group['service_tier'])}，{_fmt(group['provider_ms'])}，"
                     f"{_fmt(group['retry_index'])}")
    lines.append(f"  归属：{coverage['attribution']}；带序号但没接上前一次的重试 {coverage.get('retry_unlinked', 0)} 次"
                 f"（找不到前驱 {coverage.get('retry_unmatched', 0)} 次）")
    sources = coverage.get("sources") or {}
    lines.append(f"  来源（占全部条目）：条目 {sources.get('items')}，合法 {_fmt(sources.get('valid_ratio'))}，不合法 "
                 f"{sources.get('invalid')}，有来源 {_fmt(sources.get('with_refs'))}，完整 {_fmt(sources.get('complete'))}，"
                 f"原因 {sources.get('reasons')}，旧字段 {sources.get('legacy_fields')}")
    local = coverage.get("local_models") or {}
    lines.append(f"  本地模型：状态 {local.get('launches')}，记录 {local.get('records')}，设备 {local.get('devices')}，"
                 f"缺口 {local.get('gaps')}，不全 {local.get('incomplete')}")
    lines.append("  重跑必采字段：")
    for entry in coverage["fields"]:
        lines.append(f"    {entry['state']}  {entry['field']}" + (f"（{entry['reason']}）" if entry["reason"] else ""))
    return "\n".join(lines)


def main(args):
    run_dir = Path(args.run_dir)
    out = Path(args.out).expanduser() if args.out else None
    if out is not None:
        resolved, root = out.resolve(), run_dir.resolve()
        if resolved == root or root in resolved.parents:
            print("memory-bench: trace-check writes nothing into the run directory; choose --out elsewhere",
                  file=sys.stderr)
            return 2
        if out.exists():
            print(f"memory-bench: {out} exists; trace-check does not overwrite", file=sys.stderr)
            return 2
    report = check_run(run_dir)
    if not report["readable"]:
        print(f"memory-bench: cannot check {run_dir}: {report['reason']}", file=sys.stderr)
        return 2
    if out is not None:
        with out.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=1)
            stream.write("\n")
    print(json.dumps(report, ensure_ascii=False) if args.json else render(report))
    return 0 if report["ok"] else 1


def add_parser(commands):
    parser = commands.add_parser("trace-check", help="check a run's trace.jsonl offline before a paid rerun")
    parser.add_argument("run_dir")
    parser.add_argument("--out", help="also write the full report as JSON to this new file (outside the run)")
    parser.add_argument("--json", action="store_true", help="print the full report as one JSON line")
    return parser
