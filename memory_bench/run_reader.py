"""Read-only access to a run directory, shared by `trace-check` and the export (docs/spec-hm1-metrics.md).

Nothing here writes: result files are parsed directly, not through `storage.Checkpoint`, whose constructor
repairs a cut-off last line.
"""

import json
from pathlib import Path
from types import SimpleNamespace

RESULT_FILES = {"ingest": "history_id", "recall": "question_id", "answers": "question_id",
                "judgements": "question_id"}
PAIRED = ("launch", "stage", "request")
INVALID_JSON = object()


def _json_lines(path):
    with Path(path).open("rb") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                row = INVALID_JSON
            yield number, row


def read_jsonl(path):
    """(objects, number of lines that are not a JSON object). Blank lines are ignored."""
    rows, bad = [], 0
    for _, row in _json_lines(path):
        if isinstance(row, dict):
            rows.append(row)
        else:
            bad += 1
    return rows, bad


def _json(path):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _summary(path):
    """(summary or None, "missing" | "unreadable" | "ok"): unreadable also when it has no telemetry object."""
    if not path.is_file():
        return None, "missing"
    value = _json(path)
    if value is None or not isinstance(value.get("telemetry"), dict):
        return value, "unreadable"
    return value, "ok"


class Paired:
    """The start and end line of one launch, stage or request."""

    def __init__(self, key):
        self.key = key
        self.start = self.end = None
        self.start_line = self.end_line = None
        self.start_pos = self.end_pos = None  # the launch whose start line last preceded the line

    @property
    def ended(self):
        return self.end is not None

    @property
    def fields(self):
        merged = {}
        for record in (self.start, self.end):
            if record is not None:
                merged.update({k: v for k, v in record.items() if k not in ("utc", "mono_ns", "event")})
        return merged

    @property
    def t0_ns(self):
        return _mono(self.start)

    @property
    def t1_ns(self):
        """For a request the transfer's end: its arrival plus `t.end`, else the end line's time."""
        if self.end is None:
            return None
        t = self.end.get("t")
        if isinstance(t, dict) and isinstance(t.get("end"), int) and self.t0_ns is not None:
            return self.t0_ns + t["end"]
        return _mono(self.end)


def _mono(record):
    value = (record or {}).get("mono_ns")
    return value if isinstance(value, int) and not isinstance(value, bool) else None


class TraceData:
    def __init__(self):
        self.records = []  # (line number, record) in file order
        self.launches, self.stages, self.requests = {}, {}, {}
        self.histories, self.questions, self.local_models = {}, {}, {}
        self.local_status = {}  # launch id -> its `local_models` line
        self.launch_of = {}  # stage, request and local model id -> the launch whose lines surround it
        self.local_line = {}  # local model id -> its line number
        self.last_ns = {}  # launch id -> mono_ns of its last line
        self.duplicates = []  # (type, id, event)
        self.unreadable = 0
        self.invalid_records = []  # well-formed JSON lines that are not objects
        self.unpaired = []  # (type, id): an end line without its start
        self._indexes = self._bad_references = None

    def _index(self):
        """(stages by parent, requests by stage, local models by stage), built once on first use; the reader fills
        the tables before anything asks. A reference that is not a string belongs nowhere: it is skipped and listed
        in `bad_references`, every other line is in the index."""
        if self._indexes is None:
            indexes, bad = ({}, {}, {}), []
            entries = (("stage", "parent_id", ((s.key, s.fields, s) for s in self.stages.values())),
                       ("request", "stage_id", ((r.key, r.fields, r) for r in self.requests.values())),
                       ("local_model", "stage_id", ((k, r, r) for k, r in self.local_models.items())))
            for index, (kind, field, found) in zip(indexes, entries):
                for key, fields, entry in found:
                    reference = fields.get(field)
                    if reference is None or isinstance(reference, str):
                        index.setdefault(reference, []).append(entry)
                    else:
                        bad.append((kind, key, field))
            self._indexes, self._bad_references = indexes, bad
        return self._indexes

    @property
    def bad_references(self):
        """(type, id, field) of every line whose stage or parent is not a string."""
        self._index()
        return self._bad_references

    def children(self, stage_id):
        by_parent, _, _ = self._index()
        return list(by_parent.get(stage_id, ()))

    def requests_of(self, stage_ids):
        _, by_stage, _ = self._index()
        return [r for stage_id in dict.fromkeys(stage_ids) for r in by_stage.get(stage_id, ())]

    def local_of(self, stage_ids):
        _, _, by_stage = self._index()
        return [m for stage_id in dict.fromkeys(stage_ids) for m in by_stage.get(stage_id, ())]


def read_trace(path):
    trace = TraceData()
    table = {"launch": trace.launches, "stage": trace.stages, "request": trace.requests}
    current = None
    single = {"history": ("history_id", trace.histories), "question": ("question_id", trace.questions),
              "local_model": ("local_id", trace.local_models), "local_models": ("launch_id", trace.local_status)}
    for number, record in _json_lines(path):
        if record is INVALID_JSON:
            trace.unreadable += 1
            continue
        if not isinstance(record, dict):
            trace.invalid_records.append(number)
            continue
        trace.records.append((number, record))
        kind, event = record.get("type"), record.get("event")
        if kind == "launch" and event == "start":
            launch_id = record.get("launch_id")
            current = launch_id if isinstance(launch_id, str) else None
        if current is not None and (mono := _mono(record)) is not None:
            trace.last_ns[current] = max(trace.last_ns.get(current, mono), mono)
        if not isinstance(kind, str):
            continue
        if kind in table and event in ("start", "end"):
            key = record.get(f"{kind}_id")
            if not isinstance(key, str):
                continue
            entry = table[kind].setdefault(key, Paired(key))
            if getattr(entry, event) is not None:
                trace.duplicates.append((kind, key, event))
                continue
            setattr(entry, event, record)
            setattr(entry, f"{event}_line", number)
            setattr(entry, f"{event}_pos", current)
            if kind != "launch":
                trace.launch_of.setdefault(key, current)
        elif kind in single:
            field, entries = single[kind]
            key = record.get(field)
            if not isinstance(key, str):
                continue
            if key in entries:
                trace.duplicates.append((kind, key, None))
                continue
            entries[key] = record
            if kind == "local_model":
                trace.launch_of[key] = current
                trace.local_line[key] = number
    for kind, entries in table.items():
        for key, entry in entries.items():
            if entry.start is None:
                trace.unpaired.append((kind, key))
    return trace


def read_run(path):
    """`format`: "trace" (has trace.jsonl), "legacy" (a manifest without a trace) or "none"."""
    path = Path(path)
    trace_path = path / "trace.jsonl"
    rows, unreadable, invalid_results = {}, {}, []
    for name, key in RESULT_FILES.items():
        rows[name], unreadable[name] = {}, 0
        file = path / f"{name}.jsonl"
        if not file.is_file():
            continue
        for line, row in _json_lines(file):
            if row is INVALID_JSON:
                unreadable[name] += 1
            elif not isinstance(row, dict) or not isinstance(row.get(key), str):
                invalid_results.append((name, line, key if isinstance(row, dict) else None))
            else:
                rows[name][row[key]] = row
    manifest = _json(path / "manifest.json") if (path / "manifest.json").is_file() else None
    trace = read_trace(trace_path) if trace_path.is_file() else None
    fmt = "trace" if trace is not None else "legacy" if manifest is not None else "none"
    summary, summary_state = _summary(path / "summary.json")
    return SimpleNamespace(path=path, format=fmt, manifest=manifest, summary=summary, summary_state=summary_state,
                           rows=rows, unreadable=unreadable, invalid_results=invalid_results, trace=trace)
