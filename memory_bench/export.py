"""`python -m memory_bench export DIR... --out NEW_DIR`: finished runs as CSV files (docs/spec-hm1-metrics.md, "导出").

The CSV files are a view of trace.jsonl: every figure leads back to it through run_id with stage_id, request_id or
launch_id. Run directories are only read. Times come from `intervals`, the check and the reconciliation with
summary.json from `trace_check`; nothing of them is worked out a second time here. Scores, evidence and repeated runs
are in `export_scores`, past.dev's runs from before the trace in `export_legacy`.

An unknown figure is an empty cell, never 0, and its status says why: not_collected, not_provided (a remote service
does not tell) or not_applicable. A figure known only from one side has the bound "lower" or "upper". No question,
answer, memory or error text is written: every column has a type (`TYPES`) that `_complete` holds each cell to, and
strings from a run pass `_Names`.
"""

from collections import Counter, defaultdict
from contextlib import suppress
from copy import copy
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePath
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace

from . import environment, export_environment, export_scores, intervals, method_names, trace_check
from .intervals import API_RELATED, METRICS
from .run_reader import TraceData, read_jsonl, read_run
from .telemetry import (TOKEN_FIELDS, _canonical_price, _merge_price, add_call, empty_usage, load_prices, model_price,
                        usage_cost)
from .trace import KINDS, LEVELS, MAINTENANCE, label

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 2
JUDGE_KINDS = ("judge_primary", "judge_secondary", "judge_native")
SKIPPED_NAMES = {"killed", "stopped", "bad", "smoke", "skipped"}
# In every manifest since there is a trace.jsonl, in none before (runner.py).
NEW_KEYS = {"run_id", "trace_schema", "dataset", "code_hashes"}
TIER = re.compile(r"\d{1,6}[KM]")  # a directory of BEAM's data
NOT_APPLICABLE, NOT_PROVIDED = "不适用", "未提供"  # the drawing script knows these two and the empty cell
METHOD_NAMES = method_names.DISPLAY  # also in the order this round compares them (method_names.ORDER)
UNIFIED_JUDGE = ("judge_primary", "judge_secondary")  # the verdicts of the unified answer; judge_native is the method's
BENCHMARK_NAMES = {"locomo": "LoCoMo", "longmemeval": "LongMemEval", "beam": "BEAM"}
LARGEST = 2 ** 63
MOMENT = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d{1,6})?(Z|[+-]\d\d:\d\d)")
# Findings of trace-check after which the times of the stage or request they name are not used.
UNTIMED = ("time.end_before_start", "time.outside_launch", "time.end_mismatch", "clock.", "computable.", "pair.", "pk.")


# ---------------------------------------------------------------- columns
# Every column is declared with the type its cells must have; `_checked` empties what does not fit.
#   id      an identifier of the run          label   any other string of the run    labels  a list of them
#   bool    true or false, nothing else       int     a whole number                 number  a finite number
#   time    an ISO 8601 moment                path    an argument of the command     text    a sentence written here
#   count, amount   a cell of benchmark-costs.csv: an int or a number, or one of its words for a missing one
#   columns names of that file's columns        word    a fixed word of the exporter
def _columns(*parts):
    """{column: type} in order, from {column: type} parts and strings such as "id: run_id stage_id; bool: ok"."""
    found = []
    for part in parts:
        found += part.items() if isinstance(part, dict) else [
            (name, kind.strip()) for kind, names in (group.split(":") for group in part.split(";"))
            for name in names.split()]
    assert len(dict(found)) == len(found), "a column declared twice"
    return dict(found)


def _metric_columns(prefix=""):
    return _columns({f"{prefix}{name}{part}": kind for name in METRICS
                     for part, kind in (("", "number"), ("_status", "label"), ("_bound", "label"))},
                    {f"{prefix}incomplete": "labels", f"{prefix}reason": "labels"})


def _token_columns():
    return {f"{name}{part}": kind for name in TOKEN_FIELDS
            for part, kind in (("", "int"), ("_status", "label"), ("_bound", "label"))}


def _costs_columns(names, texts):
    return {name: "text" if name in texts else "label" if name == "运行ID" else "columns" if name in ("下限列", "上限列")
            else "count" if name.endswith(("数", "token")) and not name.endswith("秒数") else "amount" for name in names}


COSTS_BASE = [
    "基准", "样本", "方法", "历史份数", "题数", "运行秒数",
    "维护总秒数", *(f"维护{n}" for n in ("请求数", "输入token", "输出token", "缓存命中token", "费用USD")),
    *(f"召回{n}" for n in ("请求数", "输入token", "输出token", "缓存命中token", "费用USD", "平均秒", "P50秒", "P95秒")),
    *(f"作答{n}" for n in ("请求数", "输入token", "输出token", "缓存命中token", "费用USD", "平均秒", "P50秒", "P95秒")),
    *(f"评分{n}" for n in ("请求数", "输入token", "输出token", "缓存命中token", "费用USD", "平均秒", "P50秒", "P95秒")),
    "答题平均秒", "答题P50秒", "答题P95秒", "作答文本估算", "备注"]
COSTS_ADDED = ["运行ID", "维护剔除接口秒", "召回剔除接口平均秒", "召回剔除接口P50秒", "召回剔除接口P95秒", "答题剔除接口P50秒",
               "答题剔除接口P95秒", "维护本地模型秒", "维护推理token", "作答推理token", "维护缓存写入token", "下限列", "上限列",
               "状态说明"]
COSTS_NATIVE = [f"原生{part}{name}" for part in ("作答", "评分") for name in (
    "请求数", "输入token", "输出token", "缓存命中token", "费用USD", "平均秒", "P50秒", "P95秒")] + ["方法版本"]
# Behind the others in every file: what the request timeout stopped (the first 41 columns of benchmark-costs.csv stay).
COSTS_TIMEOUT = ["请求超时次数", "请求超时占用秒"]
# Figures of a stage that come from its requests: unknown when one of them is damaged.
REQUEST_DETAIL = _columns("number: chat_s embed_s rerank_s other_model_s service_s request_sum_s; int: max_concurrency "
                          "requests; number: proxy_wait_s connect_wait_s retry_backoff_s; int: ambiguous late "
                          "unattributed interrupted clipped")
DETAIL = {**REQUEST_DETAIL, "local_seconds_sum": "number"}
TYPES = {
    "runs.csv": _columns(
        "id: run_id; path: source_dir; bool: included; word: exclude_reason check_status; labels: check_errors; "
        "text: status_note; word: format; label: benchmark tier; text: sample; label: method variant reader_model "
        "judge_model reasoning_effort; int: questions_planned questions_done histories launches",
        _metric_columns("run_"), "number: span_s prep_s; int: trace_unreadable; id: group_id; text: method_upstream; labels: usage_gaps; "
        "int: timed_out_requests; number: timeout_wait_s; text: timeout_note"),
    "stages.csv": _columns(
        "id: run_id stage_id launch_id parent_id; label: kind level phase; id: history_id question_id; int: attempt; "
        "label: status error_class; number: seconds reported_seconds; time: start_utc end_utc", _metric_columns(),
        "bool: complete; label: basis", DETAIL, "number: credits; bool: settle_measured; id: build_run_id "
        "build_stage_id"),
    "requests.csv": _columns(
        "id: run_id request_id launch_id stage_id; label: stage_kind; id: phase_id unit_id history_id question_id; "
        "label: attribution role transport path model_class model response_model service_tier; bool: stream; "
        "int: retry_index; id: retry_of; bool: retry_inferred; time: start_utc; number: duration_s forward_s "
        "connect_wait_s headers_s first_token_s; int: http_status; label: error_class error_code; bool: complete ended "
        "ok; label: usage_status", dict.fromkeys(TOKEN_FIELDS, "int"),
        "labels: tokens_missing; number: usd; bool: usd_complete; label: usd_bound; labels: usd_reason; "
        "label: price_tier; bool: timed_out; text: timeout_status; label: timeout_kind; number: timeout_wait_s "
        "timeout_limit_s; text: timeout_reason"),
    "local_models.csv": _columns(
        "id: run_id local_id launch_id stage_id history_id question_id; label: attribution phase kind model device "
        "clock merged; id: held_by; time: start_utc; number: seconds busy_s; label: busy_s_status; int: calls texts "
        "tokens; label: status error_class"),
    "histories.csv": _columns(
        "id: run_id history_id; int: sessions messages raw_tokens; label: tokenizer; bool: cached; id: build_stage_id; "
        "labels: maintenance_stage_ids; int: build_attempts; bool: settle_measured settle_overlap; int: late_requests "
        "ambiguous_requests", *(_metric_columns(p) for p in ("maintenance_", "write_", "settle_"))),
    "questions.csv": _columns(
        "id: run_id question_id history_id; label: category; int: seq; label: recall_status answer_status judge_status "
        "e2e_stage_status; id: recall_stage_id answer_stage_id; labels: judge_stage_ids; id: native_stage_id "
        "e2e_stage_id", *(_metric_columns(p) for p in ("recall_", "answer_", "judge_", "native_", "e2e_")),
        "label: score_status; number: score_primary score_secondary score_native locomo_f1 locomo_judge adversarial "
        "abstention beam_rubric_mean beam_tau_norm beam_f1 beam_final_score; label: ordering_status ordering_reason"),
    "usage.csv": _columns(
        "id: run_id; label: scope; id: scope_id; label: stage_kind role model_class model attribution; int: requests "
        "ok_requests failed_requests unknown_usage_requests", _token_columns(),
        "number: usd; bool: usd_complete; label: usd_bound; labels: usd_reason; number: credits; "
        "int: timed_out_requests; number: timeout_wait_s"),
    "metrics.csv": _columns(
        "id: run_id; label: metric segment stat; number: value; label: unit bound; bool: complete; int: denominator; "
        "label: basis source"),
    "benchmark-costs.csv": _costs_columns(COSTS_BASE + COSTS_ADDED + COSTS_NATIVE + COSTS_TIMEOUT,
                                          ("基准", "样本", "方法", "作答文本估算", "备注", "状态说明", "方法版本")),
    "evidence.csv": _columns(
        "id: run_id question_id; label: granularity label; int: k; number: recall_any recall_all ndcg_any; "
        "label: status reason; bool: complete; label: bound_recall bound_ndcg; int: gold items with_sources "
        "incomplete; bool: short_k; int: lookup_items"),
    "scores.csv": _columns(
        "id: run_id; label: metric category answer_path granularity label; number: value; label: status reason; "
        "bool: complete; label: bound basis; int: n failed skipped undefined unscored"),
    "groups.csv": _columns(
        "id: group_id; label: metric answer_path granularity label; int: runs runs_with_value independent_builds; "
        "number: mean sd min max; label: bound; bool: complete"),
}
COLUMNS = {file: list(types) for file, types in TYPES.items()}


# ---------------------------------------------------------------- strings of a run
class _Names:
    """Identifiers as they are; any other string, key-like or found in the run's texts, as a short hash. The same
    string always gives the same hash, so rows still join. What is no string has no name. `blind`: the texts could not
    be looked through, so nothing is shown."""

    def __init__(self, tainted=(), *, blind=False):
        self.tainted, self.blind = set(tainted), blind

    def __call__(self, value):
        if not isinstance(value, str):
            return None
        raw = value.encode("utf-8", "replace")
        if self.blind or value in self.tainted or any(p.search(raw) for p in trace_check.KEY_PATTERNS):
            return "sha256:" + hashlib.sha256(raw).hexdigest()[:16]
        return label(raw.decode("utf-8"))  # a lone surrogate cannot be written


def _names_of(run):
    """The names of a run, exported or not. trace-check only reports text found in the trace, so the labels of the
    manifest that are pieces of text are looked for here, by its rule."""
    try:
        seen = copy(run)
        lookups, _ = read_jsonl(run.path / "source_lookup.jsonl") if (run.path / "source_lookup.jsonl").is_file() \
            else ([], 0)
        seen.rows = {**run.rows, "source_lookup": {str(i): row for i, row in enumerate(lookups)}}
        seen.trace = run.trace if run.trace is not None else TraceData()
        found = trace_check.Report()
        try:
            trace_check._check_leaks(seen, found)
        except FileNotFoundError:
            if run.trace is not None:
                raise  # else: the texts were compared before it asked for the trace's bytes
        return _Names(found.tainted - _only_named_in_errors(seen, found.tainted))
    except Exception as error:  # noqa: BLE001 - whatever is wrong with the files, no text may get out
        print(f"memory-bench: the texts of a run could not be looked through ({type(error).__name__}); its labels are "
              "written as hashes", file=sys.stderr)
        return _Names(blind=True)


def _only_named_in_errors(run, tainted):
    """The model names that no text holds a piece of, apart from the error messages that name a model."""
    models = trace_check._model_names(run)
    size = trace_check.GRAM
    pieces = {m: {m[i:i + size] for i in range(len(m) - size + 1)} for m in models & tainted}
    if pieces:
        for rows in run.rows.values():
            for row in rows.values():
                for text, exempt in trace_check._content(row):
                    for match in trace_check.TEXT_RUN.finditer(text):
                        if not (exempt and match.group() in models):
                            pieces = {m: p for m, p in pieces.items() if not any(x in match.group() for x in p)}
    return set(pieces)


def _key(value):
    """A reference of a trace line; None when it is not even a string (a run whose check failed)."""
    return value if isinstance(value, str) else None


def _num(value):
    """A finite number of a size that a file or a sum can hold, else None."""
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) and -LARGEST < value < LARGEST \
        else None


def _moment(value):
    try:
        return value if isinstance(value, str) and MOMENT.fullmatch(value) and datetime.fromisoformat(value) else None
    except ValueError:
        return None


def _checked(kind, value, name):
    """`value` when it is what a column of this type holds, else None (an empty cell)."""
    if kind in ("id", "label"):
        return name(value)
    if kind == "labels":
        return [name(v) for v in value if isinstance(v, str)] if isinstance(value, (list, tuple)) else None
    if kind == "columns":
        return [v for v in value if v in TYPES["benchmark-costs.csv"]]
    if kind == "bool":
        return value if isinstance(value, bool) else None
    if kind == "time":
        return _moment(value)
    if kind in ("count", "amount") and value in ("", NOT_APPLICABLE, NOT_PROVIDED):
        return value
    if kind in ("int", "count"):
        return value if isinstance(value, int) and _num(value) is not None else None
    if kind in ("number", "amount"):
        return _num(value)
    return value if isinstance(value, str) else None  # path, text, word: put together here from checked parts


# ---------------------------------------------------------------- times
def _metric_cells(metrics, prefix=""):
    cells = {}
    for name in METRICS:
        metric = metrics[name]
        cells.update({f"{prefix}{name}": metric["value"], f"{prefix}{name}_status": metric["status"],
                      f"{prefix}{name}_bound": metric["bound"]})
    cells[f"{prefix}incomplete"] = [n for n in METRICS
                                    if metrics[n]["value"] is not None and not metrics[n]["complete"]]
    cells[f"{prefix}reason"] = sorted({r for n in METRICS for r in metrics[n]["reasons"]})
    return cells


def _blank(reason, status="not_collected"):
    return intervals.blank(reason, status)


def _without_api(result, reason):
    """The same times without whatever depends on requests whose times or stage are not known."""
    empty = _blank(reason)["metrics"]
    return {**result, "metrics": {n: empty[n] if n in API_RELATED else m for n, m in result["metrics"].items()},
            "detail": {**result["detail"], **dict.fromkeys(REQUEST_DETAIL)}}


def _without_backoff(result):
    return {**result, "detail": {**result["detail"], "retry_backoff_s": None}}


def _damaged_flag(fields):
    return "settle_measured" in fields and not isinstance(fields["settle_measured"], bool)


class _Times:
    """Every stage and launch of a run measured once, by `intervals`. What trace-check found broken is left blank, and
    so is the API time of every window a damaged request may have been in."""

    def __init__(self, run, report):
        self.run, trace = run, run.trace
        # An end before its start would count as no time at all.
        self.broken = {e["id"] for e in report["errors"] if e["id"] is not None and e["code"].startswith(UNTIMED)} | {
            key for table in (trace.launches, trace.stages, trace.requests) for key, entry in table.items()
            if _num(entry.t0_ns) is None or (entry.ended and (_num(entry.t1_ns) is None or entry.t1_ns < entry.t0_ns))}
        # With an unknown parent it is open what belongs to which operation, for every one of them.
        self.indexed = all(kind == "request" for kind, _, _ in trace.bad_references)
        self.launch_broken = {key for key in trace.launches if key in self.broken}
        self.unplaced, self.api_broken = defaultdict(list), defaultdict(list)
        self.backoff_broken = set()  # operations and ("launch", id) with a retry of an attempt not known to have failed
        self.loose, self.phase_broken = {"op": defaultdict(list), "phase": defaultdict(list)}, set()
        self._find_requests(report)
        self._find_stages()
        self.stages = {key: self._part(key, intervals.stage_occupancy) for key in trace.stages}
        self.phases = {(key, phase): self._phase(key, phase)
                       for key, stage in trace.stages.items() for phase in ("write", "settle")
                       if stage.fields.get("level") == "op" and stage.fields.get("kind") == "build"
                       and stage.end is not None}
        self.launches = {key: self._launch(key) for key, launch in trace.launches.items()
                         if launch.start is not None and launch.t0_ns is not None}

    def _find_requests(self, report):
        """A request with an unusable end spoils the API time of its operation from its arrival on, all of it when
        the arrival is not sure either; one of no known operation that of every window it may have run in."""
        trace, errors = self.run.trace, defaultdict(set)
        for error in report["errors"]:
            errors[error["id"]].add(error["code"])
        for key, request in trace.requests.items():
            fields, timed, launch = request.fields, key not in self.broken, trace.launch_of.get(key)
            stage = _operation(trace, fields)
            span = (request.t0_ns, request.t1_ns)
            if not timed:
                span = (request.t0_ns, None) if self._arrived(request, launch, errors[key]) else None
                self.api_broken["launch", launch].append(span)
            if stage is not None:
                if not timed:
                    self.api_broken[stage.key].append(span)
            elif fields.get("stage_id") is not None or request.start is None \
                    or fields.get("attribution") not in ("late", "unattributed"):
                self.unplaced[launch].append(span)
            previous = trace.requests.get(_key(fields.get("retry_of")))
            if previous is not None and (previous.key in self.broken or _outcome(previous) is None):
                self.backoff_broken |= {("launch", launch)} | ({stage.key} if stage is not None else set())

    def _arrived(self, request, launch, codes):
        """Whether the arrival of a request with unusable times can be relied on."""
        within, arrival = self.run.trace.launches.get(launch), _num(request.t0_ns)
        return arrival is not None and within is not None and launch not in self.launch_broken \
            and not any(code.startswith(("clock.", "pk.")) for code in codes) \
            and within.t0_ns <= arrival and (within.t1_ns is None or arrival <= within.t1_ns)

    def _find_stages(self):
        """Operations and phases whose parent is not there are missing from its figures, whichever it was: from the
        spans, and from the write and settle times, of the same moment. So is a phase with unusable times."""
        trace = self.run.trace
        for key, stage in trace.stages.items():
            level, parent = stage.fields.get("level"), _key(stage.fields.get("parent_id"))
            if level not in ("op", "phase") or (parent is None and level == "op"):
                continue
            if parent not in trace.stages or trace.stages[parent].start is None:
                self.loose[level][trace.launch_of.get(key)].append(
                    None if key in self.broken else (stage.t0_ns, stage.t1_ns))
            elif level == "phase" and key in self.broken:
                self.phase_broken.add(parent)

    def _try(self, key, measure, *args):
        if key in self.broken:
            return _blank("check_failed")
        if not self.indexed:
            return _blank("unreadable_detail")
        try:
            return measure(self.run, *args)
        except (ArithmeticError, KeyError, TypeError, ValueError, AttributeError):
            return _blank("unreadable_detail")

    def _phase(self, key, phase):
        """The write or settle time of a build, whose flag must be a real one: a string would count as true."""
        fields = self.run.trace.stages[key].fields
        if _damaged_flag(fields):
            return _blank("settle_flag_unreadable")
        return self._part(key, intervals.phase_occupancy, phase)

    def _part(self, key, measure, *args):
        """A stage, or the write or settle time of one."""
        trace, stage = self.run.trace, self.run.trace.stages[key]
        result = self._try(key, measure, key, *args)
        level, launch = stage.fields.get("level"), trace.launch_of.get(key)
        if args and result["status"] == "ok" and (
                key in self.phase_broken or _touches(self.loose["phase"][launch], [(stage.t0_ns, stage.t1_ns)])):
            return _blank("phase_times_unknown")
        if not result["windows"]:
            return result
        owner = None if level == "span" else intervals._op_of(self.run, stage)
        if owner is not None and (owner.start is None or owner.fields.get("level") != "op"):
            return _without_api(result, "operation_missing")
        owners = [s.key for s in trace.children(key)] if owner is None else [owner.key]
        if self.backoff_broken.intersection(owners):
            result = _without_backoff(result)
        if any(_touches(self.api_broken[o], result["windows"]) for o in owners if o in self.api_broken):
            return _without_api(result, "request_times_unknown")
        if level == "span" and _touches(self.loose["op"][launch], result["windows"]):
            return _without_api(result, "operation_without_span")
        if _touches(self.unplaced[launch], result["windows"]):
            return _without_api(result, "request_without_stage")
        return result

    def _launch(self, key):
        result = self._try(key, _launch_occupancy, key)
        if ("launch", key) in self.backoff_broken:
            result = _without_backoff(result)
        return _without_api(result, "request_times_unknown") if ("launch", key) in self.api_broken else result

    def of(self, stage_id):
        """A stage the row of a question names, or why it is not the one it should be (`_reference`)."""
        return _blank(stage_id.reason) if isinstance(stage_id, _Wrong) else self.stages[stage_id]


def _touches(spans, windows):
    """Whether one of the spans, (start, end or None when it has none) or None when nothing is known, meets a window."""
    return any(span is None or any(span[0] < end and (span[1] is None or span[1] > start) for start, end in windows)
               for span in spans)


def _launch_occupancy(run, key):
    """intervals.launch_occupancy, also with a request whose stage is not even a string: a launch counts every request
    that ran in it, whatever it belonged to."""
    bad = {request for kind, request, _ in run.trace.bad_references if kind == "request"}
    if not bad:
        return intervals.launch_occupancy(run, key)
    trace = copy(run.trace)
    trace.requests = {k: _unstaged(r) if k in bad else r for k, r in trace.requests.items()}
    return intervals.launch_occupancy(SimpleNamespace(manifest=run.manifest, trace=trace), key)


def _unstaged(request):
    request = copy(request)
    request.start = {**request.start, "stage_id": None} if request.start is not None else None
    request.end = {k: v for k, v in request.end.items() if k != "stage_id"} if request.end is not None else None
    return request


def _operation(trace, fields):
    """The operation a request names; None when that is no operation of the run."""
    stage = trace.stages.get(_key(fields.get("stage_id")))
    return stage if stage is not None and stage.start is not None and stage.fields.get("level") == "op" else None


def _outcome(request):
    """True or False when a request is known to have succeeded or failed, else None: intervals.request_ok, but a field
    of the wrong type decides nothing. One sign of failure is enough, whatever the other fields are."""
    end = request.end
    if end is None:
        return False
    error, complete, status = end.get("error_class"), end.get("complete"), end.get("status")
    number = isinstance(status, int) and not isinstance(status, bool)
    if isinstance(error, str) or complete is False or (number and status >= 400):
        return False
    return True if error is None and complete is True and (status is None or number) else None


class _Wrong:
    """A reference that does not lead to the stage it should."""

    def __init__(self, reason):
        self.reason = reason


def _reference(run, stage_id, kind, question):
    """The id when it names a stage of this kind and question, `_Wrong` when not, None when nothing is named."""
    if stage_id is None:
        return None
    stage = run.trace.stages.get(_key(stage_id))
    if stage is None or stage.start is None:
        return _Wrong("stage_missing")
    if stage.fields.get("kind") != kind or stage.fields.get("level") != ("span" if kind == "question_e2e" else "op"):
        return _Wrong("stage_kind_mismatch")
    return stage.key if stage.fields.get("question_id") == question else _Wrong("stage_question_mismatch")


# ---------------------------------------------------------------- tokens and money
def _tokens_of(request, field):
    """(count or None, None | "not_applicable" | "not_provided" | "not_collected")."""
    if intervals.model_class(request.fields.get("path")) == "service":
        return None, "not_provided"
    known = trace_check._tokens(request)
    if known is None:
        return None, "not_provided" if request.fields.get("usage_status") == "not_provided" else "not_collected"
    if request.end["usage"][field] is None:
        absent = request.end.get("usage_null")
        return None, "not_applicable" if isinstance(absent, dict) and absent.get(field) == "not_applicable" \
            else "not_collected"
    return known[field], None


def _sum_tokens(requests):
    """Per field (sum of the known counts, status, bound). Counts that do not apply take nothing away; unknown ones
    make the sum a lower bound, and leave it blank when no request reported the field."""
    totals = {}
    for field in TOKEN_FIELDS:
        found = [_tokens_of(r, field) for r in requests]
        known = [count for count, _ in found if count is not None]
        why = {reason for _, reason in found if reason}
        if known or not found:
            totals[field] = (sum(known), "ok", "lower" if why - {"not_applicable"} else "exact")
        else:
            status = next(w for w in ("not_provided", "not_collected", "not_applicable") if w in why)
            totals[field] = (None, status, None)
    return totals


def _rates_table(prices):
    """The usable entries of a price table; a model with a damaged one has no price."""
    table = {}
    for model, price in prices.items() if isinstance(prices, dict) else ():
        try:
            price = _canonical_price(price, model)
        except (ValueError, TypeError):
            continue
        if "input" in price and ("long_context" not in price or "threshold_prompt_tokens" in price["long_context"]):
            table[model] = price
    return table


def _priced_as(run, request, kind):
    """The model whose price a request has, as in telemetry: the configured one for reader and judge."""
    fields, model = request.fields, None
    if kind is not None and trace_check._bucket(kind) != "method":
        model = _key(_dict(_dict(_manifest(run).get("roles")).get(fields.get("role"))).get("model"))
    return model or _key(fields.get("model")) or _key(fields.get("response_model")) or "unknown"


def _doubts(tokens, absent, price, calls=1):
    """(tokens to price, the rates that may apply, {reason: sides}) of a use with a price. The counts that are
    `absent` are priced as ordinary input or as none, so the true cost may be "higher" or "lower", by the rates of the
    use's own tier. The tier is open when the input is not known, or known only as the sum of several calls."""
    doubts, special = {}, tokens["cached_tokens"] + tokens["cache_write_tokens"]
    if "prompt_tokens" in absent:  # what is known of it: the cached and written part
        tokens, doubts["input_not_reported"] = {**tokens, "prompt_tokens": special}, {"higher"}
    possible, long = [price], price.get("long_context")
    if long:
        possible = [{k: v for k, v in rates.items() if k != "long_context"}
                    for rates in (price, _merge_price(price, long))]
        over = tokens["prompt_tokens"] > long["threshold_prompt_tokens"]
        if calls > 1 and over:
            doubts["tier_unknown"] = {"higher"}
        elif over or "prompt_tokens" not in absent:
            possible = [possible[over]]
    if "completion_tokens" in absent:
        doubts["output_not_reported"] = {"higher"}
    elif tokens["completion_tokens"] and any("output" not in rates for rates in possible):
        doubts["no_output_price"] = {"higher"}
    if tokens["prompt_tokens"] > special:  # some input priced as ordinary may have been cached or written
        for field, rate, reason in (("cached_tokens", "cached_input", "cached_not_reported"),
                                    ("cache_write_tokens", "cache_write", "cache_write_not_reported")):
            steps = [rates.get(rate, rates["input"]) - rates["input"] for rates in possible]
            if field in absent and any(steps):
                doubts[reason] = {"higher" if step > 0 else "lower" for step in steps if step}
    return tokens, possible, doubts


def _cost(uses, prices):
    """USD of uses of a model, (model, known tokens or None, names of the counts not reported, calls), each priced in
    its own tier (telemetry.add_call): {usd, usd_complete, usd_bound, usd_reason, tiers}. The bound says on which side
    of the figure the true cost can be: a missing price, output or input makes it a lower bound, a missing cached count
    an upper one, both together "mixed". With an open tier the cheaper one counts, so that a lower bound is one."""
    usage, open_tier, reasons, sides, priced = empty_usage(), 0.0, set(), set(), not uses
    for model, tokens, absent, calls in uses:
        price = None if model is None else model_price(model, prices)
        if tokens is None or price is None:
            reasons.add("unknown_usage" if tokens is None else "role_unreadable" if model is None else "unpriced_model")
            sides.add("higher")
            continue
        priced = True
        tokens, possible, doubts = _doubts(tokens, absent, price, calls)
        if len(possible) > 1:
            open_tier += min(_priced(model, tokens, rates) for rates in possible)
        else:
            add_call(usage, model, tokens, prices)
        reasons.update(doubts)
        sides.update(*doubts.values())
    return {"usd": usage_cost(usage, prices)["total"] + open_tier if priced else None, "usd_complete": not reasons,
            "usd_bound": None if not priced else "exact" if not sides else "mixed" if len(sides) == 2
            else "lower" if "higher" in sides else "upper",
            "usd_reason": sorted(reasons), "tiers": sorted({t for e in usage["by_model"].values()
                                                            for t in e.get("tiers", ())})}


def _priced(model, tokens, rates):
    usage = empty_usage()
    add_call(usage, model, tokens, {model: rates})
    return usage_cost(usage, {model: rates})["total"]


def _money(run, requests, prices):
    """The cost of model requests of the trace."""
    uses = []
    for request in requests:
        stage, role = _operation(run.trace, request.fields), request.fields.get("role")
        model = _priced_as(run, request, _key(stage.fields.get("kind")) if stage is not None else None) \
            if role is None or isinstance(role, str) else None
        uses.append((model, trace_check._tokens(request),
                     {field for field in TOKEN_FIELDS if _tokens_of(request, field)[1] == "not_collected"}, 1))
    return _cost(uses, prices)


class _Usage:
    """The requests of a run with the work they belong to: `kind` is a stage kind, "late" or None (unattributed)."""

    def __init__(self, run, prices):
        self.run, self.prices, self.placed = run, prices, []
        self._timeout_unknown = _timeout_gap(run, _timeout_sums(run.trace.requests.values())[0]) == "unknown"
        for request in run.trace.requests.values():
            fields = request.fields
            stage = _operation(run.trace, fields)
            kind = scope = history = None
            if stage is not None:
                kind, history = _key(stage.fields.get("kind")), _key(stage.fields.get("history_id"))
                scope = self._scope(stage)
            elif fields.get("stage_id") is None and fields.get("attribution") == "late":
                kind, history = "late", _key(fields.get("history_id"))
                scope = ("history", history) if history in run.trace.histories else None
            self.placed.append((request, kind, stage, history, scope))

    def _scope(self, stage):
        """The history or question an operation's usage counts for; None when the run has no such one."""
        if stage.fields.get("kind") in MAINTENANCE:
            scope, key, known = "history", _key(stage.fields.get("history_id")), self.run.trace.histories
        else:
            scope, key, known = "question", _key(stage.fields.get("question_id")), self.run.trace.questions
        return (scope, key) if key in known else None

    def requests(self, *kinds, skip=()):
        """Model requests of these kinds, without those to a remote memory service and without those of the
        operations whose keys are in `skip`."""
        return [r for r, kind, stage, *_ in self.placed if kind in kinds
                and not (stage is not None and stage.key in skip)
                and intervals.model_class(r.fields.get("path")) != "service"]

    def rows(self, run_id):
        groups = defaultdict(list)
        for request, kind, _, _, scope in self.placed:
            fields = request.fields
            what = (kind, _key(fields.get("role")), intervals.model_class(fields.get("path")),
                    _key(fields.get("model")) or _key(fields.get("response_model")), _key(fields.get("attribution")))
            for key in filter(None, (("run", run_id), scope)):
                groups[(*key, *what)].append(request)
        rows = []
        for (scope, scope_id, kind, role, cls, model, attribution), requests in groups.items():
            row = {"run_id": run_id, "scope": scope, "scope_id": scope_id, "stage_kind": kind, "role": role,
                   "model_class": cls, "model": model, "attribution": attribution, "requests": len(requests),
                   **{f"{name}_requests": sum(1 for r in requests if _outcome(r) is ok)
                      for name, ok in (("ok", True), ("failed", False))}}
            row["unknown_usage_requests"] = sum(1 for r in requests if trace_check._tokens(r) is None)
            if self._timeout_unknown:
                row["timed_out_requests"] = row["timeout_wait_s"] = None
            else:
                row["timed_out_requests"], row["timeout_wait_s"], _ = _timeout_sums(requests)
            for field, (value, status, bound) in _sum_tokens(requests).items():
                row.update({field: value, f"{field}_status": status, f"{field}_bound": bound})
            money = {"usd": None, "usd_complete": False, "usd_bound": None, "usd_reason": ["not_provided"]} \
                if cls == "service" else _money(self.run, requests, self.prices)
            rows.append({**row, **{k: money[k] for k in ("usd", "usd_complete", "usd_bound", "usd_reason")}})
        return rows + self._credits(run_id)

    def _credits(self, run_id):
        """Credits belong to operations, not to requests: rows of their own, with no request count."""
        sums = defaultdict(list)
        for stage in self.run.trace.stages.values():
            fields = stage.fields
            if fields.get("level") == "op" and "credits" in fields:
                for key in filter(None, (("run", run_id), self._scope(stage))):
                    sums[(*key, _key(fields.get("kind")))].append(_num(fields["credits"]))
        return [{"run_id": run_id, "scope": scope, "scope_id": scope_id, "stage_kind": kind, "model_class": "credits",
                 "credits": None if None in values else sum(values)}
                for (scope, scope_id, kind), values in sums.items()]


# ---------------------------------------------------------------- rows
# Raw values: `_complete` names every string and empties whatever a column cannot hold.
def _utc(entry, side):
    return (getattr(entry, side) or {}).get("utc")


def _stage_rows(run, times, run_id):
    def row(entry, result, **fields):
        metrics, detail = result["metrics"], result["detail"]
        end = entry.end or {}
        return {"run_id": run_id, **fields, "status": end.get("status") if entry.ended else "interrupted",
                "error_class": end.get("error_class"), "seconds": end.get("seconds"),
                "reported_seconds": end.get("reported_seconds"), "start_utc": _utc(entry, "start"),
                "end_utc": _utc(entry, "end"), **_metric_cells(metrics),
                "complete": all(m["complete"] or m["status"] == "not_applicable" for m in metrics.values()),
                "basis": result["basis"], **{k: detail.get(k) for k in DETAIL}}

    for key, launch in run.trace.launches.items():
        if key in times.launches:
            yield row(launch, times.launches[key], launch_id=key, kind="launch", level="launch")
    for key, stage in run.trace.stages.items():
        f = stage.fields
        yield {**row(stage, times.stages[key], stage_id=key, launch_id=f.get("launch_id"),
                     parent_id=f.get("parent_id"), kind=f.get("kind"), level=f.get("level"),
                     phase=f.get("phase"), history_id=f.get("history_id"),
                     question_id=f.get("question_id"), attempt=f.get("attempt")),
               "credits": f.get("credits"), "settle_measured": f.get("settle_measured"),
               "build_run_id": f.get("build_run_id"), "build_stage_id": f.get("build_stage_id")}


TIMEOUT_STATUS, TIMEOUT_WHY = "请求超时", "接口超时，未返回用量"
TIMEOUT_PARTIAL = "接口超时，超时前已返回的用量已计入"


def _timed_out(request):
    return request.fields.get("timed_out") is True


def _timeout_wait(request):
    t = request.fields.get("t")
    waited = _num(t.get("end")) if isinstance(t, dict) else None
    return None if waited is None else waited / 1e9


def _timeout_sums(requests):
    """(how many requests the timeout stopped, the seconds they waited; None when one of them has no time,
    how many of them returned no usage)."""
    found = [r for r in requests if _timed_out(r)]
    waits = [_timeout_wait(r) for r in found]
    return (len(found), None if None in waits else sum(waits),
            sum(1 for r in found if trace_check._tokens(r) is None))


def _timeout_note(count):
    return f"{count} 次超时请求未计入 token（{TIMEOUT_WHY}）" if count else None


OLD_LAUNCHES = "旧记录未采集"
SOME_OLD_LAUNCHES = "部分启动为旧记录，未采集"
OLD_LAUNCHES_SEEN = "旧记录，可能未采全"


def _timeout_coverage(run):
    """"all" | "some" | "none": how many launches of the trace wrote down the request limit. Older code did not, and
    its trace cannot tell a run without timeouts from one that did not look."""
    launches = [launch for launch in run.trace.launches.values() if launch.start is not None]
    seen = sum(1 for launch in launches if "request_timeout_seconds" in launch.start)
    return "all" if launches and seen == len(launches) else "some" if seen else "none"


def _timeout_gap(run, found):
    """The note on what an older launch may have left out; "unknown" when a trace of older launches only has no
    timeout record at all (nothing says it had none). A timeout recorded in it is kept, as a lower bound."""
    coverage = _timeout_coverage(run)
    if coverage == "all":
        return None
    if coverage == "some":
        return SOME_OLD_LAUNCHES
    return OLD_LAUNCHES_SEEN if found else "unknown"


def _timeout_totals(run):
    """(count, seconds, requests without usage, note on what is not collected); count and seconds are None when the
    trace cannot tell."""
    count, seconds, missing = _timeout_sums(run.trace.requests.values())
    gap = _timeout_gap(run, count)
    if gap == "unknown":
        return None, None, 0, OLD_LAUNCHES
    return count, seconds, missing, gap


def _timeout_cells(run):
    if run.trace is None:
        return {}
    count, seconds, missing, gap = _timeout_totals(run)
    return {"timed_out_requests": count, "timeout_wait_s": seconds,
            "timeout_note": "；".join(filter(None, (_timeout_note(missing), gap))) or None}


def _request_rows(run, usage, times, run_id):
    for request, kind, stage, history, _ in usage.placed:
        f = request.fields
        t = f.get("t") if isinstance(f.get("t"), dict) else {}
        if request.key in times.broken:
            t = {}
        after = {k: _num(t.get(k)) for k in ("forward", "sent", "headers", "first_token", "end")}
        seconds = {k: None if v is None else v / 1e9 for k, v in after.items()}
        service = intervals.model_class(f.get("path")) == "service"
        money = {"usd": None, "usd_complete": False, "usd_bound": None, "usd_reason": ["not_provided"], "tiers": []} \
            if service else _money(run, [request], usage.prices)
        counts = {field: _tokens_of(request, field) for field in TOKEN_FIELDS}
        yield {"run_id": run_id, "request_id": request.key, "launch_id": f.get("launch_id"),
               "stage_id": f.get("stage_id"), "stage_kind": kind, "phase_id": f.get("phase_id"),
               "unit_id": f.get("unit_id"), "history_id": history,
               "question_id": stage.fields.get("question_id") if stage is not None else None,
               **{k: f.get(k) for k in ("attribution", "role", "transport", "path", "model", "response_model",
                                        "service_tier", "retry_of", "error_class", "error_code", "usage_status")},
               "model_class": intervals.model_class(f.get("path")), "stream": f.get("stream"),
               "retry_index": f.get("retry_index"), "retry_inferred": f.get("retry_inferred"),
               "start_utc": _utc(request, "start"), "duration_s": seconds["end"], "forward_s": seconds["forward"],
               "connect_wait_s": None if None in (after["sent"], after["forward"]) else
               (after["sent"] - after["forward"]) / 1e9,
               "headers_s": seconds["headers"], "first_token_s": seconds["first_token"],
               "http_status": f.get("status"), "complete": f.get("complete"), "ended": request.ended,
               "ok": _outcome(request), **{field: count for field, (count, _) in counts.items()},
               "tokens_missing": [f"{field}:{why}" for field, (_, why) in counts.items() if why],
               **{k: money[k] for k in ("usd", "usd_complete", "usd_bound", "usd_reason")},
               "price_tier": money["tiers"][0] if money["tiers"] and money["usd"] is not None else None,
               "timed_out": _timed_out(request) if request.ended else None,
               **({"timeout_status": TIMEOUT_STATUS, "timeout_kind": _key(f.get("timeout_kind")),
                   "timeout_wait_s": None if request.key in times.broken else _timeout_wait(request),
                   "timeout_limit_s": _num(f.get("timeout_seconds")),
                   "timeout_reason": TIMEOUT_WHY if trace_check._tokens(request) is None else TIMEOUT_PARTIAL}
                  if _timed_out(request) else {})}


def _local_rows(run, run_id):
    for key, record in run.trace.local_models.items():
        found = intervals.local_intervals(record)
        yield {"run_id": run_id, "local_id": key, "launch_id": run.trace.launch_of.get(key),
               **{k: record.get(k) for k in ("stage_id", "history_id", "question_id", "attribution", "phase", "kind",
                                             "model", "device", "clock", "merged", "held_by", "status", "error_class")},
               "start_utc": _dict(record.get("start")).get("utc"),
               "busy_s": intervals.union_ns(found) / 1e9 if found else None,
               "busy_s_status": "ok" if found else "not_collected",
               **{k: record.get(k) for k in ("seconds", "calls", "texts", "tokens")}}


def _ops(run):
    return [s for s in run.trace.stages.values() if s.start is not None and s.fields.get("level") == "op"
            and isinstance(s.fields.get("kind"), str)]


def _history_metrics(run, times, late):
    """{history: {"": metrics, "write": …, "settle": …, "ops": …}}. The sums are those of
    intervals.history_maintenance, over stages already measured; it looks at every request once per history."""
    ops = defaultdict(list)
    for stage in _ops(run):
        if stage.fields.get("kind") in MAINTENANCE:
            ops[_key(stage.fields.get("history_id"))].append(stage)
    found = {}
    for history in run.trace.histories:
        mine = ops[history]
        builds = [s for s in mine if s.fields.get("kind") == "build"]
        reasons = ["late_request"] if late[history] else ()
        parts = {"": [times.stages[s.key] for s in mine]}
        for phase in ("write", "settle"):
            parts[phase] = [times.phases.get((s.key, phase)) or _blank("stage_interrupted") for s in builds]
        found[history] = {name: intervals.add_up(p, extra_reasons=reasons) for name, p in parts.items()}
        if mine and not builds:  # restored from the cache: this run wrote nothing
            for phase in ("write", "settle"):
                found[history][phase] = _blank("restored", "not_applicable")["metrics"]
        found[history]["ops"], found[history]["builds"] = mine, builds
    return found


def _all_measured(builds):
    flags = [None if _damaged_flag(s.fields) else s.fields.get("settle_measured", False) for s in builds]
    return None if not flags else False if False in flags else None if None in flags else True


def _history_rows(run, times, histories, late, run_id):
    for key, record in run.trace.histories.items():
        found = histories[key]
        ops, builds = found["ops"], found["builds"]
        done = [s for s in ops if s.fields.get("status") == "ok"]
        last = done[-1] if done else None
        restored = last is not None and last.fields.get("kind") == "restore"
        ambiguous = [times.stages[s.key]["detail"].get("ambiguous") for s in ops]
        yield {"run_id": run_id, "history_id": key,
               **{k: record.get(k) for k in ("sessions", "messages", "raw_tokens")},
               "tokenizer": _dict(record.get("tokenizer")).get("name"),
               "cached": restored if last is not None else None,
               "build_stage_id": None if last is None else last.fields.get("build_stage_id") if restored else last.key,
               "maintenance_stage_ids": [s.key for s in ops], "build_attempts": len(builds),
               "settle_measured": _all_measured(builds),
               "settle_overlap": (run.rows["ingest"].get(key) or {}).get("settle_overlap"),
               "late_requests": late[key],
               "ambiguous_requests": None if None in ambiguous else sum(ambiguous),
               **_metric_cells(found[""], "maintenance_"), **_metric_cells(found["write"], "write_"),
               **_metric_cells(found["settle"], "settle_")}


def _judged(run, times, question, fields=("primary", "secondary", "native")):
    """The verdicts of a question as one piece of work: (stage ids, occupancy or None without any)."""
    row = run.rows["judgements"].get(question) or {}
    ids = [_reference(run, _dict(row.get(f)).get("stage_id"), f"judge_{f}", question) for f in fields]
    ids = [i for i in ids if i is not None]
    if not ids:
        return [], None
    parts = [times.of(i) for i in ids]
    ended = all(p["status"] == "ok" for p in parts)
    return [i for i in ids if not isinstance(i, _Wrong)], {
        "status": "ok" if ended else "interrupted", "metrics": intervals.add_up(parts), "detail": {},
        "stage_status": "ok" if all(p["stage_status"] == "ok" for p in parts) else "failed"}


def _span_of(run, question, answer, spans):
    """The span the answer was given in: a question answered again has several."""
    if isinstance(answer, _Wrong) and len(spans) > 1:
        return _Wrong("answer_stage_unknown")
    parent = None if answer is None or isinstance(answer, _Wrong) else run.trace.stages[answer].fields.get("parent_id")
    if parent is not None:
        return _reference(run, parent, "question_e2e", question)
    return spans[-1] if spans else None


def _question_rows(run, times, scores, run_id):
    spans = defaultdict(list)
    for stage in run.trace.stages.values():
        kind, level = stage.fields.get("kind"), stage.fields.get("level")
        if stage.start is not None and kind == "question_e2e" and level == "span":
            spans[_key(stage.fields.get("question_id"))].append(stage.key)
    for key, question in run.trace.questions.items():
        rows = {n: run.rows[n].get(key) or {} for n in ("recall", "answers", "judgements")}
        answer = _reference(run, rows["answers"].get("stage_id"), "answer", key)
        found = {"recall": _reference(run, rows["recall"].get("stage_id"), "recall", key), "answer": answer,
                 "native": _reference(run, rows["recall"].get("native_stage_id"), "native_answer", key),
                 "e2e": _span_of(run, key, answer, spans[key])}
        results = {n: _blank("no_operation", "not_applicable") if i is None else times.of(i) for n, i in found.items()}
        judged, judge = _judged(run, times, key)
        results["judge"] = judge or _blank("no_operation", "not_applicable")
        yield {"run_id": run_id, "question_id": key, "history_id": question.get("history_id"),
               "category": question.get("category"), "seq": question.get("seq"),
               "recall_status": rows["recall"].get("status"), "answer_status": rows["answers"].get("status"),
               "judge_status": rows["judgements"].get("status"), "e2e_stage_status": results["e2e"]["stage_status"],
               **{f"{n}_stage_id": None if isinstance(i, _Wrong) else i for n, i in found.items()},
               "judge_stage_ids": judged,
               **{k: v for n, r in results.items() for k, v in _metric_cells(r["metrics"], f"{n}_").items()},
               **scores.get(key, {})}


# ---------------------------------------------------------------- statistics
def _side(bounds):
    found = {b for b, n in bounds.items() if n and b not in ("exact", None)}
    return "exact" if not found else found.pop() if len(found) == 1 else "mixed"


def _statistics(run, times, histories):
    """{name: {metric: intervals.summarize(…)}} over every stage of a kind and level, as trace-check reports them, and
    over the maintenance of each history and the verdicts of each question. An operation or span goes by its kind
    alone, the levels below it by kind.phase and kind.unit; build.write and build.settle are the two parts of builds."""
    groups = defaultdict(list)
    for key, stage in run.trace.stages.items():
        kind, level = stage.fields.get("kind"), stage.fields.get("level")
        if stage.start is not None and stage.t0_ns is not None and level in LEVELS and kind in KINDS:
            groups[kind if level in ("op", "span") else f"{kind}.{level}"].append(times.stages[key])
    for (_, phase), result in times.phases.items():
        groups[f"build.{phase}"].append(result)
    groups["launch"] = list(times.launches.values())
    groups["maintenance"] = [
        {"status": "ok" if all(s.ended for s in h["ops"]) else "interrupted", "metrics": h[""],
         "stage_status": "ok" if h["ops"][-1].fields.get("status") == "ok" else "failed"}
        for h in histories.values() if h["ops"]]
    groups["judge"] = [j for j in (_judged(run, times, q)[1] for q in run.trace.questions) if j is not None]
    return {name: {m: intervals.summarize(found, m) for m in METRICS} for name, found in groups.items() if found}


def _metric_rows(run_id, statistics, run_metrics):
    for group, metrics in statistics.items():
        for metric, summary in metrics.items():
            side, bounds = _side(summary["bounds"]), summary["bounds"]
            known = {**{k: summary[k] for k in ("n", "excluded", "null", "incomplete")},
                     **{f"bound_{b}": bounds.get(b, 0) for b in ("lower", "upper", "mixed")}}
            source = "histories.csv" if group in ("maintenance", "build.write", "build.settle") else \
                "questions.csv" if group == "judge" else "stages.csv"
            common = {"run_id": run_id, "metric": f"{group}.{metric}", "segment": "all",
                      "denominator": summary["n"], "source": source,
                      "basis": "stages_ended_normally" if metric == "total_s" else "stages_with_a_value"}
            for stat, value in known.items():
                yield {**common, "stat": stat, "value": value, "unit": "count"}
            for stat in ("mean", "p50", "p95"):
                yield {**common, "stat": stat, "value": summary[stat], "unit": "s",
                       "bound": side if summary["n"] else None,
                       "complete": summary["n"] > 0 and not summary["incomplete"] and not summary["null"]}
    for metric, found in run_metrics.items():
        yield {"run_id": run_id, "metric": f"run.{metric}", "segment": "all", "stat": "value", "value": found["value"],
               "unit": "s", "bound": found["bound"], "complete": found["complete"], "basis": "sum_of_launches",
               "source": "stages.csv"}


# ---------------------------------------------------------------- the run itself
def _manifest(run):
    return run.manifest or {}


def _dict(value):
    return value if isinstance(value, dict) else {}


def _sample(run, name):
    dataset, histories = _dict(_manifest(run).get("dataset")), [name(h) for h in run.trace.histories]
    benchmark, tier = _key(_manifest(run).get("benchmark")), name(dataset.get("tier"))
    few = "+".join(histories) if 0 < len(histories) <= 3 else f"{len(histories)} 份"
    if benchmark == "longmemeval":
        size = {"s": "S", "m": "M"}.get(tier, tier or "未知档位")
        if dataset.get("chats"):
            return f"{size} · 指定 {len(histories)} 份"
        seed = dataset.get("seed")
        seed = seed if _checked("int", seed, name) is not None else name(seed) or "未知"
        return f"{size} · seed {seed}" if dataset.get("sample") else f"{size} · 全部"
    if benchmark == "beam":
        return f"{tier or '未知档位'} · " + few.replace(f"beam-{tier}-", "")
    return few


def _check_note(report):
    if report is None or report["ok"]:
        return ""
    return "自检未通过：" + "、".join(_codes(report))


def _votes_note(manifest):
    votes = manifest.get("judge_votes")  # only LoCoMo runs record a number
    return f"LoCoMo LLM 判分 {votes} 次" if type(votes) is int and votes > 0 else ""  # never the field as it is


def _codes(report):
    return sorted({e["code"] for e in report["errors"]})


def _planned(run):
    ids = _manifest(run).get("question_ids")
    return ids if isinstance(ids, list) else []


def _run_row(run, report, run_id, source_dir, name):
    """What is known about any directory, exported or not."""
    manifest = _manifest(run)
    dataset, roles = _dict(manifest.get("dataset")), _dict(manifest.get("roles"))
    reader, judge, planned = _dict(roles.get("reader")), _dict(roles.get("judge")), _planned(run)
    return {"run_id": run_id, "source_dir": source_dir, "included": False,
            "check_status": "not_run" if report is None else "passed" if report["ok"] else "failed",
            "check_errors": [] if report is None else _codes(report), "status_note": "；".join(filter(None, (_check_note(report), _votes_note(manifest)))),
            "format": run.format, "benchmark": manifest.get("benchmark"), "tier": dataset.get("tier"),
            "method": manifest.get("method"), "variant": manifest.get("variant"),
            "reader_model": reader.get("model"), "judge_model": judge.get("model"),
            "reasoning_effort": reader.get("reasoning_effort"), "questions_planned": len(planned) or None,
            "questions_done": sum(1 for q in planned if _key(q) in run.rows["judgements"]) if planned else None,
            "histories": len(run.trace.histories) if run.trace is not None else None,
            "launches": len(run.trace.launches) if run.trace is not None else None,
            "trace_unreadable": run.trace.unreadable if run.trace is not None else None,
            "method_upstream": intervals.upstream_text(manifest, name),
            "usage_gaps": [f"{g['scope']}:{g['kind']}:{g['reason']}" for g in intervals.usage_gaps(manifest)],
            **_timeout_cells(run)}


def _span_seconds(run):
    """Wall-clock time from the first to the last line, pauses between launches included."""
    try:
        found = [datetime.fromisoformat(r["utc"]) for _, r in run.trace.records if isinstance(r.get("utc"), str)]
        return (max(found) - min(found)).total_seconds() if found else None
    except (ValueError, TypeError):
        return None


def _preparation_seconds(run, times):
    """Time before the first operation of each launch, added up."""
    first = {}
    for stage in _ops(run):
        launch = run.trace.launch_of.get(stage.key)
        if stage.t0_ns is not None and stage.key not in times.broken:
            first[launch] = min(first.get(launch, stage.t0_ns), stage.t0_ns)
    found = [first[k] - run.trace.launches[k].t0_ns for k in times.launches if k in first and k not in times.broken]
    return sum(found) / 1e9 if found and min(found) >= 0 else None


def _run_id(run, name):
    return name(_manifest(run).get("run_id"))


def build(run, report, *, prices=None, source_dir=None, datasets=None, names=None):
    """{file name: rows with every column of the file} of one run; writes nothing. `report` is trace_check.check_run's.
    `prices` replaces the manifest's table. `datasets` (export_scores.Datasets) gives the data the evidence and the
    order of events are scored with; without it they are not collected. groups.csv is not of one run: it stays empty.
    `names`: _names_of(run) when it is known already."""
    name = _names_of(run) if names is None else names
    run_id = _run_id(run, name)
    prices = _rates_table(_dict(_manifest(run).get("prices")).get("models") if prices is None else prices)
    times, usage, scored = _Times(run, report), _Usage(run, prices), export_scores.score(run, datasets, run_id)
    late = Counter(history for _, kind, _, history, _ in usage.placed if kind == "late")
    histories = _history_metrics(run, times, late)
    statistics = _statistics(run, times, histories)
    unified = [j for j in (_judged(run, times, q, ("primary", "secondary"))[1] for q in run.trace.questions)
               if j is not None]
    unified = {m: intervals.summarize(unified, m) for m in METRICS} if unified else {}
    own = _own_native(run, times)
    run_metrics = intervals.add_up(list(times.launches.values()))
    row = {**_run_row(run, report, run_id, source_dir, name), "included": True, "sample": _sample(run, name),
           **_metric_cells(run_metrics, "run_"), "span_s": _span_seconds(run),
           "prep_s": _preparation_seconds(run, times), "group_id": export_scores.group_id(run)}
    tables = {
        "runs.csv": [row],
        "stages.csv": list(_stage_rows(run, times, run_id)),
        "requests.csv": list(_request_rows(run, usage, times, run_id)),
        "local_models.csv": list(_local_rows(run, run_id)),
        "histories.csv": list(_history_rows(run, times, histories, late, run_id)),
        "questions.csv": list(_question_rows(run, times, scored["questions"], run_id)),
        "usage.csv": usage.rows(run_id),
        "metrics.csv": list(_metric_rows(run_id, statistics, run_metrics)),
        "benchmark-costs.csv": [_costs_row(run, report, row, usage, statistics, histories, late, run_metrics, name,
                                                  unified, own)],
        "evidence.csv": scored["evidence"], "scores.csv": scored["scores"], "groups.csv": [],
    }
    return {file: [_complete(file, r, name) for r in rows] for file, rows in tables.items()}


def _complete(file, row, name):
    """The row with every column of its file, each cell of the type its column declares: the only way to a file."""
    if unknown := row.keys() - set(COLUMNS[file]):
        raise ValueError(f"{file}: no such column: {sorted(unknown)}")
    return {column: _checked(kind, row.get(column), name) for column, kind in TYPES[file].items()}


# ---------------------------------------------------------------- benchmark-costs.csv
class _Costs:
    """One row of the published table: cells are plain numbers, 不适用, 未提供 or empty; bounds go into the
    columns 下限列 and 上限列."""

    def __init__(self):
        self.row, self.lower, self.upper, self.mixed, self.partial = {}, [], [], [], []

    def put(self, column, value, status="ok", bound="exact"):
        if value is None:
            value = {"not_applicable": NOT_APPLICABLE, "not_provided": NOT_PROVIDED}.get(status, "")
        else:
            {"lower": self.lower, "upper": self.upper, "mixed": self.mixed}.get(bound, []).append(column)
        self.row[column] = value

    def tokens(self, part, run, requests, prices, visible, extra=(), gapped=False):
        """Request count, tokens and USD. Nothing requested where requests would have been seen is a true zero; where
        a gap is declared (`gapped`) it is not known."""
        names = {"prompt_tokens": "输入token", "completion_tokens": "输出token", "cached_tokens": "缓存命中token",
                 "reasoning_tokens": "推理token", "cache_write_tokens": "缓存写入token"}
        fields = [*list(names)[:3], *extra]
        if visible == "ok" and gapped and not requests:
            visible = "not_collected"
        if visible != "ok":
            for column in ("请求数", *(names[f] for f in fields), "费用USD"):
                self.put(part + column, None, visible)
            return
        self.put(part + "请求数", len(requests))
        totals = _sum_tokens(requests)
        for field in fields:
            self.put(part + names[field], *totals[field])
        money = _money(run, requests, prices)
        self.put(part + "费用USD", money["usd"], bound=money["usd_bound"])

    def widen(self, column, side):
        """A figure that is known only from one side more: what it was becomes `side`, or mixed when it was the other."""
        if self.row.get(column) in (None, "", NOT_APPLICABLE, NOT_PROVIDED):
            return
        found = next((s for s, found in (("lower", self.lower), ("upper", self.upper), ("mixed", self.mixed))
                      if column in found), "exact")
        for listed in (self.lower, self.upper, self.mixed):
            if column in listed:
                listed.remove(column)
        {"lower": self.lower, "upper": self.upper, "mixed": self.mixed}[side if found in ("exact", side) else "mixed"
                                                                       ].append(column)

    def statistics(self, prefix, summary, stats=("平均秒", "P50秒", "P95秒"), status="not_collected"):
        if summary and summary["n"] and summary["null"]:
            self.partial.append(f"{prefix}（缺 {summary['null']} 次）")
        for stat in stats:
            key = {"平均秒": "mean", "P50秒": "p50", "P95秒": "p95"}[stat]
            self.put(prefix + stat, (summary or {}).get(key), status, _side(summary["bounds"]) if summary else None)


def _own_native(run, times):
    """(keys of the native operations that gave no answer, {kind: the times of the others as summaries}). The runner
    makes an operation of every call of `native_answer`, also of one that returns None; summary.json leaves those out
    (trace_check._native_without_answer) and so do the columns of the method's own answer: a method without one has
    nothing to count. An answer that made no request, and an attempt that failed, are the method's own; the seconds of
    a failed verdict are left out."""
    empty = {key for key, stage in run.trace.stages.items() if trace_check._native_without_answer(run, stage)}
    found = defaultdict(list)
    for key, stage in run.trace.stages.items():
        kind, level = stage.fields.get("kind"), stage.fields.get("level")
        if kind in ("native_answer", "judge_native") and key not in empty and level in ("op", "span") \
                and stage.start is not None and stage.t0_ns is not None and key in times.stages:
            found[kind].append(times.stages[key])
    # A failed attempt at an answer took its time; a failed verdict is not timed, as with the unified judge.
    return empty, {kind: {m: intervals.summarize(parts, m, include_failed=kind == "native_answer") for m in METRICS}
                   for kind, parts in found.items()}


GAP_PARTS = {"write": ("维护",), "settle": ("维护",), "recall": ("召回",), "native_answer": ("原生作答",),
             "any": ("维护", "召回", "原生作答")}
GAP_WORDS = {"write": "维护写入", "settle": "维护等待", "recall": "召回", "native_answer": "原生作答", "any": "方法的各阶段"}
GAP_WHY = {"bypasses_proxy": "不经计数代理", "no_usage_in_response": "响应不带用量", "remote_service": "发给不受控的远端服务",
           "not_observable": "上游不暴露"}
# What a part's figures are, and the times that are the other side of them (what no request is seen for is not api time).
GAP_COLUMNS = {"维护": (("请求数", "输入token", "输出token", "缓存命中token", "费用USD", "推理token", "缓存写入token"),
                        ("维护剔除接口秒",)),
               "召回": (("请求数", "输入token", "输出token", "缓存命中token", "费用USD"),
                        ("召回剔除接口平均秒", "召回剔除接口P50秒", "召回剔除接口P95秒", "答题剔除接口P50秒",
                         "答题剔除接口P95秒")),
               "原生作答": (("请求数", "输入token", "输出token", "缓存命中token", "费用USD"), ())}


def _gapped_parts(manifest):
    return {part for gap in intervals.usage_gaps(manifest) for part in GAP_PARTS[gap["scope"]]}


def _apply_gaps(costs, manifest, notes):
    """Apply each gap before listing the resulting bounds."""
    for gap in intervals.usage_gaps(manifest):
        for part in GAP_PARTS[gap["scope"]]:
            figures, times = GAP_COLUMNS[part]
            for column in figures:
                costs.widen(part + column, "lower")
            for column in times:
                costs.widen(column, "upper")
        notes.append(f"{GAP_WORDS[gap['scope']]}：{gap['kind']} 请求{GAP_WHY[gap['reason']]}（{gap['reason']}）")


def _costs_row(run, report, row, usage, statistics, histories, late, run_metrics, name, unified=None, own=None):
    manifest, costs, notes = _manifest(run), _Costs(), []
    gapped = _gapped_parts(manifest)
    benchmark, method = _key(manifest.get("benchmark")), _key(manifest.get("method"))
    whole_context = method == "fullctx"
    visible = "not_applicable" if whole_context else intervals.method_visibility(manifest)[0]
    kinds = Counter(kind for _, kind, *_ in usage.placed)

    costs.row.update({"基准": BENCHMARK_NAMES.get(benchmark, name(benchmark)), "样本": row["sample"],
                      "方法": METHOD_NAMES.get(method, name(method)), "历史份数": len(run.trace.histories),
                      "题数": len(_planned(run)), "作答文本估算": "否", "运行ID": row["run_id"],
                      "备注": "按请求明细统计，请求数含重试和失败；运行秒数含评分和原生作答；答题为召回开始到作答解码完成"})
    total = run_metrics["total_s"]
    costs.put("运行秒数", total["value"], total["status"], total["bound"])

    maintenance = intervals.add_up([{"metrics": h[""]} for h in histories.values()])
    local = maintenance["local_s"]
    empty = {"value": None, "status": "not_applicable", "bound": None}
    if local["value"] == 0 and local["bound"] == "lower":
        notes.append("本地模型耗时只知道不小于 0，留空：" + "、".join(filter(None, map(name, local["reasons"]))))
        local = {**empty, "status": "not_collected"}
    for column, metric in (("维护总秒数", maintenance["total_s"]), ("维护剔除接口秒", maintenance["excl_api_s"]),
                           ("维护本地模型秒", local)):
        metric = empty if whole_context else metric
        costs.put(column, metric["value"], metric["status"], metric["bound"])
    costs.tokens("维护", run, usage.requests(*MAINTENANCE, "late"), usage.prices, visible,
                 ("reasoning_tokens", "cache_write_tokens"), "维护" in gapped)
    costs.tokens("召回", run, usage.requests("recall"), usage.prices, visible, gapped="召回" in gapped)
    costs.tokens("作答", run, usage.requests("answer"), usage.prices, "ok", ("reasoning_tokens",))
    costs.tokens("评分", run, usage.requests(*UNIFIED_JUDGE), usage.prices, "ok")
    empty, native = own if own is not None else (set(), {})
    for part, kind, shown in (("原生作答", "native_answer", visible), ("原生评分", "judge_native", "ok")):
        if kind in native:
            costs.tokens(part, run, usage.requests(kind, skip=empty), usage.prices, shown, gapped=part in gapped)
        else:  # the method has no answer of its own: nothing to count, which is not a zero
            for column in COSTS_NATIVE[:-1]:
                if column.startswith(part) and not column.endswith("秒"):
                    costs.put(column, None, "not_applicable")

    def summary(group, metric="total_s"):
        return statistics.get(group, {}).get(metric)

    hidden = visible if visible != "ok" else "not_collected"
    costs.statistics("召回", None if whole_context else summary("recall"),
                     status="not_applicable" if whole_context else "not_collected")
    costs.statistics("召回剔除接口", None if whole_context else summary("recall", "excl_api_s"), status=hidden)
    costs.statistics("作答", summary("answer"))
    costs.statistics("评分", (unified or {}).get("total_s") if unified is not None else summary("judge"))
    for prefix, kind in (("原生作答", "native_answer"), ("原生评分", "judge_native")):
        costs.statistics(prefix, native.get(kind, {}).get("total_s"),
                         status="not_collected" if kind in native else "not_applicable")
    costs.statistics("答题", summary("question_e2e"))
    costs.statistics("答题剔除接口", summary("question_e2e", "excl_api_s"), ("P50秒", "P95秒"),
                     status="not_provided" if hidden == "not_provided" else "not_collected")

    if note := _check_note(report):
        notes.insert(0, note)
    restored = sum(1 for h in histories.values() if h["ops"] and not h["builds"])
    if restored and not whole_context:
        notes.append(f"{restored} 份历史复用缓存，其维护秒数是恢复耗时")
    if late:
        notes.append(f"{sum(late.values())} 次迟到请求计入维护用量，维护剔除接口秒不完整")
    spoken = sum(1 for r, kind, stage, *_ in usage.placed if kind == "native_answer" and stage.key in empty)
    if spoken:
        notes.append(f"另有返回空的原生调用的请求 {spoken} 次，不在原生列内")
    gap_notes = []
    _apply_gaps(costs, manifest, gap_notes)  # before the notes on the direction of the figures are written
    for kind, text in (("source_lookup", "来源补查"), (None, "无法归属")):
        if kinds[kind]:
            notes.append(f"另有{text}请求 {kinds[kind]} 次，不在各列内，见 usage.csv")
    interrupted = sum(1 for r in run.trace.requests.values() if not r.ended)
    if interrupted:
        notes.append(f"{interrupted} 次请求中断，用量未知")
    timed_out, waited, no_usage, gap = _timeout_totals(run)
    if no_usage:
        notes.append(_timeout_note(no_usage))
    if gap:
        notes.append(gap)
    ambiguous = sum(1 for r in run.trace.requests.values() if r.fields.get("attribution") == "ambiguous")
    if ambiguous:
        notes.append(f"{ambiguous} 次请求归属不确定，按到达时的阶段计")
    for kind, text in (("recall", "召回"), ("answer", "作答")):
        found = summary(kind)
        if found and found["n"] > len(_planned(run)) > 0:
            notes.append(f"{text}统计含重做，共 {found['n']} 次")
    if costs.partial:
        notes.append("部分阶段没有测到、只统计有值的：" + "、".join(costs.partial))
    if costs.mixed:
        notes.append("方向不定的列：" + "、".join(costs.mixed))
    notes.extend(gap_notes)
    if described := method_names.note(method):
        notes.append(f"{METHOD_NAMES.get(method, method)}：{described}")
    if votes := _votes_note(manifest):
        notes.append(votes)
    notes.append("剔除接口是接口未占用的时间")
    return {**costs.row, "下限列": costs.lower, "上限列": costs.upper, "状态说明": "；".join(notes),
            "方法版本": intervals.upstream_text(manifest, name), "请求超时次数": timed_out, "请求超时占用秒": waited}


# ---------------------------------------------------------------- which runs
def eligibility(run, report=None, *, include_failed_check=False):
    """(included, reason). Without `report` only what the files show at once is looked at."""
    names = {word for part in (run.path.absolute().name, run.path.absolute().parent.name)
             for word in re.split(r"[-_.]", part.lower())}
    manifest = run.manifest
    if manifest is None:
        return False, "no_manifest"
    if manifest.get("task") == "event_summary":
        return False, "event_summary"
    if run.format != "trace" and manifest.get("method") != "pastdev":
        return False, "legacy_method"
    if run.format != "trace" and manifest.get("benchmark") not in ("locomo", "longmemeval"):
        return False, "legacy_format"  # BEAM: docs/external-results.md
    if run.format != "trace" and manifest.keys() & NEW_KEYS:
        return False, "trace_missing"  # no old run, but a new one whose detail was lost
    if names & SKIPPED_NAMES:
        return False, "directory_name"
    planned = _planned(run)
    unfinished = not planned or any(_key(q) not in run.rows["judgements"] for q in planned)
    if run.format != "trace":
        if _moment(manifest.get("ended_at")) is None:
            return False, "launch_not_finished"
        if not isinstance(_dict(run.summary).get("primary"), dict):
            return False, "no_summary"
        return (False, "questions_unfinished") if unfinished else (True, None)
    launches = [launch for launch in run.trace.launches.values() if launch.start is not None]
    last = max(launches, key=lambda l: _num(l.fields.get("seq")) or 0, default=None)
    if last is None or last.end is None or last.end.get("status") != "ok":
        return False, "launch_not_finished"
    if run.summary_state != "ok":
        return False, "no_summary"
    if unfinished:
        return False, "questions_unfinished"
    if report is not None:
        if any(w["code"] == "sum.legacy_results" for w in report["warnings"]):
            return False, "partly_untraced"
        if not report["ok"] and not include_failed_check:
            return False, "trace_check_failed"
    return True, None


# ---------------------------------------------------------------- files
def _is_money(row, column):
    """The long tables say in `metric` what their figures are, the others in the name of the column."""
    metric = row.get("metric")
    return column.lower().endswith("usd") or (isinstance(metric, str) and metric.startswith("usd."))


def _cell(value, money=False):
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple)):
        return ";".join(str(v) for v in value if v is not None)
    if isinstance(value, float):
        return f"{value:.10f}" if money else f"{value:.6f}"
    return str(value)


def _write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for row in rows:
            writer.writerow([_cell(row[c], _is_money(row, c)) for c in columns])


def _inputs(path):
    """Names, sizes and hashes of the run's files."""
    found = []
    for file in sorted(path.glob("*.json*")):
        if file.is_file():
            with file.open("rb") as stream:
                found.append({"name": label(file.name), "bytes": file.stat().st_size,
                              "sha256": hashlib.file_digest(stream, "sha256").hexdigest()})
    return found


def _data_files(manifest, names):
    """The data as the manifest has it, by hash; of a path only what lies in the data directory."""
    files = export_scores.recorded_files(manifest)
    return [{"path": _data_path(f.get("path"), manifest.get("benchmark"), names), "sha256": names(f.get("sha256")),
             "bytes": _num(f.get("bytes"))}
            for f in (files if isinstance(files, list) else ()) if isinstance(f, dict)] or None


def _data_path(path, benchmark, names):
    """The file's name, for BEAM from the tier on (100K/1/chat.json)."""
    if not isinstance(path, str):
        return None
    parts = PurePath(path).parts
    depth = 4 if parts[-2:-1] == ("probing_questions",) else 3
    inside = benchmark == "beam" and len(parts) >= depth and TIER.fullmatch(parts[-depth]) \
        and parts[1 - depth].isdigit()
    return "/".join(names(part) for part in (parts[-depth:] if inside else parts[-1:]))


def _expected(datasets, dirs):
    """Tell `datasets` the questions of every run, so that a file they share is parsed once."""
    for directory in dirs:
        try:
            datasets.expect(json.loads((Path(directory) / "manifest.json").read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue  # it will only be listed


def _commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _check_out(dirs, out):
    """`<out>.partial` when both are free and outside every run directory; raises ValueError otherwise."""
    partial = out.with_name(out.name + ".partial")
    for path in (out, partial):
        if path.exists() or path.is_symlink():
            raise ValueError(f"{path} exists; export does not overwrite")
    for directory in dirs:
        root = Path(directory).resolve()
        if root == out.resolve() or root in out.resolve().parents:
            raise ValueError("export writes nothing into a run directory; choose --out elsewhere")
    return partial


def _publish(partial, out):
    """Give the finished directory its name. A rename alone would replace an empty directory that has appeared since
    the start; `mkdir` takes the name only when nothing has it, and the rename then replaces that directory of ours."""
    os.mkdir(out)
    try:
        os.rename(partial, out)
    except BaseException:
        with suppress(OSError):  # ours, unless somebody has put something into it: then it stays
            os.rmdir(out)
        raise


def _order_key(run, position):
    """Where a run goes among the others: by the fixed order of the methods (method_names), then as given."""
    return method_names.rank(_key(_manifest(run).get("method"))), position


def export(dirs, out, *, prices=None, include_failed_check=False, data=None):
    """Export the runs into the new directory `out`: 0, or 1 when no run qualified (runs.csv then says why). `data`:
    {benchmark: where its data lies} instead of the paths in the manifests."""
    from . import export_legacy

    out = Path(out).expanduser()
    partial = _check_out(dirs, out)
    datasets = export_scores.Datasets(data or {})
    tables, about, seen, parts = {name: [] for name in COLUMNS}, [], set(), []
    environments = {}
    _expected(datasets, dirs)
    for directory in dirs:
        run, report, legacy = read_run(directory), None, False
        included, reason = eligibility(run)
        names = _names_of(run)
        run_id, own_id = _run_id(run, names), _key(_manifest(run).get("run_id"))
        if included:
            legacy = run.format != "trace"
            if legacy:
                run_id = own_id = export_legacy.run_id(run)
            if own_id in seen:
                included, reason = False, "duplicate_run_id"
            elif not legacy:
                report = trace_check.check_run(directory)
                included, reason = eligibility(run, report, include_failed_check=include_failed_check)
        if included:
            seen.update(filter(None, [own_id]))
            made = export_legacy.legacy_tables(run, datasets, prices, source_dir=str(directory), names=names) \
                if legacy else build(run, report, prices=prices, source_dir=str(directory), datasets=datasets,
                                     names=names)
            parts.append((_order_key(run, len(parts)), made))
        else:
            parts.append((_order_key(run, len(parts)), {"runs.csv": [_complete("runs.csv", {
                **_run_row(run, report, run_id, str(directory), names), "exclude_reason": reason}, names)]}))
            codes = f" ({', '.join(_codes(report))})" if reason == "trace_check_failed" else ""
            print(f"memory-bench: {directory} is only listed in runs.csv: {reason}{codes}", file=sys.stderr)
        manifest = _manifest(run)
        env_id = run_id or (export_legacy.run_id(run) if manifest and run.format == "legacy" else None)
        env_key = own_id or env_id
        if env_id and manifest.get("task") != "event_summary" and (env_key not in environments or included):
            environments[env_key] = (_order_key(run, len(parts)), export_environment.environment_row(run, env_id, names))
        recorded = _dict(manifest.get("prices"))
        about.append({
            "run_id": run_id, "source_dir": str(directory), "included": included, "exclude_reason": reason,
            "method_note": method_names.note(_key(manifest.get("method"))),
            "inputs": _inputs(Path(directory)),
            "data_files": _data_files(manifest, names),
            "dataset": datasets.used(_manifest(run)) if included else None,
            "prices": {"source": "command_line" if prices is not None else "default_table" if legacy else "manifest",
                       "manifest_snapshot": names(recorded.get("snapshot"))},
            "check": None if report is None else {k: report.get(k) for k in ("ok", "errors", "warnings", "reconcile",
                                                                             "coverage")}})
    for _, made in sorted(parts, key=lambda part: part[0]):  # the fixed order of the methods; the input order within
        for name, rows in made.items():
            tables[name].extend(rows)
    tables["groups.csv"] = [_complete("groups.csv", row, _Names()) for row in export_scores.group_rows(tables)]
    partial.mkdir(parents=True)
    try:
        for name, columns in COLUMNS.items():
            _write_csv(partial / name, columns, tables[name])
        env_rows = [row for _, row in sorted(environments.values(), key=lambda item: item[0])]
        _write_csv(partial / "environment.csv", environment.COLUMNS, env_rows)
        (partial / "environment.md").write_text(export_environment.markdown(env_rows), encoding="utf-8")
        described = {"schema": SCHEMA, "created_at": datetime.now(timezone.utc).isoformat(), "commit": _commit(),
                     "arguments": {"directories": [str(d) for d in dirs], "out": str(out), "prices": prices is not None,
                                   "include_failed_check": include_failed_check,
                                   "data": {name: str(path) for name, path in (data or {}).items()}},
                     "prices": None if prices is None else prices.manifest(),
                     "rows": {**{name: len(rows) for name, rows in tables.items()}, "environment.csv": len(env_rows)},
                     "runs": about}
        text = json.dumps(described, ensure_ascii=False, indent=1, allow_nan=False)
        (partial / "export.json").write_text(text + "\n", encoding="utf-8")
        _publish(partial, out)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)  # made above
        raise
    return 0 if any(entry["included"] for entry in about) else 1


def add_parser(commands):
    parser = commands.add_parser("export", help="write the times, tokens and costs of finished runs as CSV files")
    parser.add_argument("directories", nargs="+", metavar="DIR", help="run directories; they are only read")
    parser.add_argument("--out", required=True, help="a new directory outside the runs")
    parser.add_argument("--prices", help="price table for every run (as for `run`) instead of the one in its manifest")
    parser.add_argument("--data", action="append", default=[], metavar="BENCHMARK=PATH",
                        help="where the data of a benchmark lies now (as for `run --data`; repeatable); evidence and "
                             "BEAM's order of events are scored only with the very files the run read")
    parser.add_argument("--include-failed-check", action="store_true",
                        help="also export runs that trace-check finds faults in; the files say so, and what cannot be "
                             "attributed stays blank")
    return parser


def _data_paths(given):
    found = {}
    for entry in given:
        benchmark, _, path = entry.partition("=")
        if benchmark not in BENCHMARK_NAMES or not path or benchmark in found:
            raise ValueError(f"--data takes {'|'.join(BENCHMARK_NAMES)}=PATH, each benchmark once")
        found[benchmark] = Path(path).expanduser()
    return found


def main(args):
    try:
        prices = load_prices(args.prices) if args.prices is not None else None
        return export(args.directories, args.out, prices=prices, include_failed_check=args.include_failed_check,
                      data=_data_paths(args.data))
    except (ValueError, OSError) as error:
        print(f"memory-bench: {error}", file=sys.stderr)
        return 2
