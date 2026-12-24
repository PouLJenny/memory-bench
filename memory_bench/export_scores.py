"""Scores, evidence and repeated runs for the export (docs/spec-hm1-metrics.md, "导出").

Averages come from `runner.summarize`, evidence from `scoring.retrieval`, the order of events from `scoring.ordering`;
here their inputs are put together and their results become rows. A question that failed scores 0 and stays in the
denominator, a skipped one is in none. What cannot be worked out is blank with a reason, never 0.
"""

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
from types import SimpleNamespace

from . import environment, intervals
from .benchmarks import beam, locomo, longmemeval
from .run_reader import read_jsonl
from .runner import summarize
from .scoring.ordering import replay_ordering
from .scoring.retrieval import KS, score_retrieval
from .sources import legacy_sources, session_refs, turn_refs, unavailable, validate_sources
from .storage import digest
from .trace_check import LEGACY_SOURCE_METHODS

FIELDS = {"unified": "primary", "native": "native"}
KINDS = (("session", "official"), ("session", "supplement"), ("turn", "official"))
RETRIEVAL = {"recall_any": "bound_recall", "recall_all": "bound_recall", "ndcg_any": "bound_ndcg"}
ORDERING = {"beam_tau_norm": "tau_norm", "beam_f1": "f1", "beam_final_score": "final_score"}
BOUNDS = {"exact": "exact", "lower_bound": "lower", "approximate": "approximate", None: None}
DAMAGED = (KeyError, TypeError, ValueError, AttributeError, IndexError)


def _dict(value):
    return value if isinstance(value, dict) else {}


def _key(value):
    """A reference that can be looked up, None when it is no string."""
    return value if isinstance(value, str) else None


def _mean(values):
    return sum(values) / len(values)


# ---------------------------------------------------------------- the data a run was made with
def recorded_files(manifest):
    """[{"path", "sha256", "bytes"}] of the data as the manifest has it; the old ones held only the hashes."""
    files = _dict(_dict(manifest).get("dataset")).get("files")
    return files if files else [{"path": path, "sha256": sha, "bytes": None}
                                for path, sha in _dict(_dict(manifest).get("data_hashes")).items()]


class Datasets:
    """The data of the runs, only ever the very files a run read: `paths` ({benchmark: path as for `run --data`}) or
    the paths in its manifest say where they lie, their hashes whether they are the same. Each file is parsed once
    when `expect` has seen every run first."""

    def __init__(self, paths):
        self.paths, self._wanted, self._found = dict(paths), defaultdict(set), {}

    def expect(self, manifest):
        """Note the questions of a run whose data will be asked for."""
        try:
            self._ask(manifest)
        except DAMAGED:
            pass  # `get` says so

    def get(self, manifest):
        """(data, None), or (None, why not). Data: `histories` by id, `labels`: LongMemEval's raw rows by question,
        `rubrics`: BEAM's by question; those of other runs of the same file may be among them."""
        try:
            key, ids, files, options = self._ask(manifest)
        except DAMAGED:
            return None, "dataset_missing"
        read, found = self._found.get(key, (None, None))
        if read is None or (found[0] is not None and not ids <= read):
            read = frozenset(self._wanted[key])
            self._found[key] = read, self._read(key[0], files, options, read)
        return self._found[key][1]

    def _ask(self, manifest):
        """(the key of the data, the questions wanted of it, its files, what the loader needs). LongMemEval's file is
        large: only the questions of the runs are kept."""
        benchmark = _key(_dict(manifest).get("benchmark"))
        files, options = self._files(manifest, benchmark)
        ids = manifest.get("question_ids") if benchmark == "longmemeval" else None
        key = (benchmark, tuple((path.resolve(), sha) for path, sha in files))
        ids = {i for i in ids if isinstance(i, str)} if isinstance(ids, list) else set()
        self._wanted[key] |= ids
        return key, ids, files, options

    def used(self, manifest):
        """What export.json says about the data of a run."""
        return {"status": self.get(manifest)[1] or "ok", "given": _key(manifest.get("benchmark")) in self.paths}

    def _files(self, manifest, benchmark):
        """([(path, recorded hash), …], what the loader needs)."""
        recorded = [(Path(f["path"]), f["sha256"]) for f in recorded_files(manifest)]
        given = self.paths.get(benchmark)
        if benchmark == "beam":
            chats = [path.parent for path, _ in recorded if path.parent.name != "probing_questions"]
            tier = chats[0].parent
            root = Path(given) if given is not None else tier.parent
            files = [(root / path.relative_to(tier.parent), sha) for path, sha in recorded]
            return files, {"path": root, "size": tier.name, "chats": [chat.name for chat in chats]}
        if benchmark not in ("locomo", "longmemeval"):
            raise ValueError(benchmark)
        (path, sha), = recorded
        return [(Path(given) if given is not None else path, sha)], {}

    def _read(self, benchmark, files, options, wanted):
        try:
            if benchmark == "beam" and beam.data_files(**options) != [path for path, _ in files]:
                return None, "dataset_mismatch"  # the loader would read another file of the directory
            for path, sha in files:
                with path.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
                        return None, "dataset_mismatch"
        except OSError:
            return None, "dataset_missing"
        try:
            if benchmark == "longmemeval":
                rows = [r for r in json.loads(files[0][0].read_text(encoding="utf-8")) if r["question_id"] in wanted]
                histories, questions = longmemeval.from_rows(rows)
                labels = {r["question_id"]: r for r in rows}
            else:
                histories, questions = beam.load(**options) if benchmark == "beam" else locomo.load(files[0][0])
                labels = {}
        except (OSError, *DAMAGED):
            return None, "dataset_unreadable"
        rubrics = {q.id: q.gold.get("rubric") for q in questions} if benchmark == "beam" else {}
        return SimpleNamespace(histories={h.id: h for h in histories}, labels=labels, rubrics=rubrics), None


# ---------------------------------------------------------------- the questions and their verdicts
def questions_of(run):
    """The planned questions in order, each with its category and history as far as the run says them."""
    planned, benchmark = _dict(run.manifest).get("question_ids"), _key(_dict(run.manifest).get("benchmark"))
    known = run.trace.questions if run.trace is not None else {}
    found = []
    for key in dict.fromkeys(q for q in planned if isinstance(q, str)) if isinstance(planned, list) else known:
        entry = known.get(key, {})
        asked = _dict(run.rows["recall"].get(key, {}).get("question"))
        found.append(SimpleNamespace(
            id=key, benchmark=benchmark,
            category=entry.get("category", run.rows["judgements"].get(key, {}).get("category")),
            history_id=_key(entry.get("history_id", asked.get("history_id")))))
    return found


def _skipped(run, question):
    return any(run.rows[name].get(question.id, {}).get("status") == "skipped"
               for name in ("recall", "answers", "judgements"))


def _readable(run, question, field):
    """Whether summarize can count this verdict: every status a string, the score a number from 0 to 1."""
    rows = [run.rows[name].get(question.id) for name in ("recall", "answers", "judgements")]
    if not isinstance(question.category, str) or any(
            r is not None and not isinstance(r.get("status"), str) for r in rows):
        return False
    verdict = _dict(rows[2]).get(field)
    return verdict is None or (isinstance(verdict, dict) and _score(verdict.get("score")))


def _score(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 1


def _failed(run, question, field):
    """No verdict, or one the framework gave a failure. (The status of the row also speaks of the native answer.)"""
    verdict = run.rows["judgements"].get(question.id, {}).get(field)
    return verdict is None or "error" in _dict(verdict)


def _row(run_id, metric, category, path, value=None, *, n=0, status="ok", reason=None, bound="exact", complete=True,
         basis="mean_of_questions", **more):
    known = value is not None
    return {"run_id": run_id, "metric": metric, "category": category, "answer_path": path, "value": value, "n": n,
            "status": status, "reason": reason, "bound": bound if known else None, "complete": complete and known,
            "basis": basis, "failed": 0, "skipped": 0, "undefined": 0, "unscored": 0, **more}


def _categories(questions):
    """("all", every question) and each category with its questions."""
    yield "all", questions
    for category in sorted({q.category for q in questions if isinstance(q.category, str)}):
        yield category, [q for q in questions if q.category == category]


def _verdict_rows(run, run_id, metric, questions, path, field):
    """The mean of one verdict, by summarize, which is given nothing but that verdict."""
    stages = {**run.rows, "judgements": {key: {**row, **{f: row.get(f) if f == field else None
                                                        for f in ("primary", "secondary", "native")}}
                                         for key, row in run.rows["judgements"].items()}}
    if field == "native":  # only the questions that have a native answer
        questions = [q for q in questions if run.rows["judgements"].get(q.id, {}).get("native") is not None]
        if not questions:
            return
    for category, chosen in _categories(questions):
        counted = [q for q in chosen if not _skipped(run, q)]
        counts = {"n": len(counted), "skipped": len(chosen) - len(counted),
                  "failed": sum(1 for q in counted if _failed(run, q, field))}
        if not all(_readable(run, q, field) for q in chosen):
            unscored = sum(1 for q in counted if not _readable(run, q, field))
            yield _row(run_id, metric, category, path, status="not_collected", reason="unreadable_result",
                       **{**counts, "n": len(counted) - unscored}, unscored=unscored)
        elif not counted:
            yield _row(run_id, metric, category, path, status="not_applicable",
                       reason="all_skipped" if chosen else "no_question", **counts)
        else:
            yield _row(run_id, metric, category, path, summarize(chosen, stages)[field]["overall"], **counts)


def _is_adversarial(question):
    return isinstance(question.category, str) and question.category.startswith("5-")


def _verdict_metrics(benchmark, questions):
    """(metric, field of the unified answer, field of the native one or None, its questions)."""
    if benchmark == "locomo":
        usual = [q for q in questions if not _is_adversarial(q)]
        yield "locomo_primary", "primary", "native", questions
        yield "locomo_f1", "primary", "native", usual
        yield "locomo_judge", "secondary", None, usual
        yield "locomo_adversarial", "primary", "native", [q for q in questions if _is_adversarial(q)]
    elif benchmark == "longmemeval":
        yield "lme_accuracy", "primary", "native", questions
        yield "lme_abstention", "primary", "native", [q for q in questions if "_abs" in q.id]
    elif benchmark == "beam":
        yield "beam_rubric", "primary", "native", questions


def score_rows(run, run_id, questions, evidence, ordering):
    benchmark = _key(_dict(run.manifest).get("benchmark"))
    rows = []
    for metric, unified, native, chosen in _verdict_metrics(benchmark, questions):
        rows += _verdict_rows(run, run_id, metric, chosen, "unified", unified)
        if native:
            rows += _verdict_rows(run, run_id, metric, chosen, "native", native)
    if benchmark == "longmemeval":
        rows += _retrieval_rows(run, run_id, questions, evidence)
    if benchmark == "beam":
        for path, field in FIELDS.items():
            if field == "primary" or any(
                    run.rows["judgements"].get(q.id, {}).get(field) is not None for q in questions):
                rows += _ordering_score_rows(run, run_id, questions, ordering, path)
                rows += _official_rows(run, run_id, questions, ordering, path)
    return rows


# ---------------------------------------------------------------- BEAM: the order of events
def ordering_rows(run, questions, data, reason):
    """{(question id, answer path): the replayed ordering} of the event-ordering questions."""
    found = {}
    for q in questions:
        if q.benchmark != "beam" or q.category != "event_ordering":
            continue
        for path, field in FIELDS.items():
            stored = run.rows["judgements"].get(q.id, {}).get(field)
            answer = run.rows["answers"].get(q.id, {}).get("answer" if path == "unified" else "native_answer")
            if data is None:
                found[q.id, path] = {"status": "not_collected", "reason": reason}
                continue
            try:
                found[q.id, path] = replay_ordering(data.rubrics[q.id], answer, stored)
            except DAMAGED:
                found[q.id, path] = {"status": "not_collected", "reason": "unreadable_result"}
    return found


def _ordering_value(run, question, ordering, path, field):
    """(value, None), a failed question counting 0, or (None, the status and reason why there is none)."""
    if not _readable(run, question, FIELDS[path]):
        return None, ("not_collected", "unreadable_result")
    if _failed(run, question, FIELDS[path]):
        return 0.0, None
    result = ordering[question.id, path]
    value = result.get(field)
    return (value, None) if value is not None else (None, (result["status"], result["reason"]))


def _average(found):
    """{value, status, reason, n, undefined, unscored} of [(value, why not)]: undefined ones are left out and counted;
    a single one that is not known leaves the mean blank."""
    values = [value for value, why in found if why is None]
    unknown = [why for _, why in found if why is not None and why[0] != "not_applicable"]
    undefined = [why for _, why in found if why is not None and why[0] == "not_applicable"]
    status, reason = unknown[0] if unknown else (None, None) if values else undefined[0] if undefined else \
        ("not_applicable", "no_question")
    return {"value": None if status else _mean(values), "status": status or "ok", "reason": reason, "n": len(values),
            "undefined": len(undefined), "unscored": len(unknown)}


ALL_SKIPPED = {"value": None, "status": "not_applicable", "reason": "all_skipped", "n": 0}


def _counted(run, questions, path):
    """(the questions of this answer path that were not skipped, the counts of a row)."""
    chosen = [q for q in questions
              if path == "unified" or run.rows["judgements"].get(q.id, {}).get("native") is not None]
    counted = [q for q in chosen if not _skipped(run, q)]
    return counted, {"skipped": len(chosen) - len(counted),
                     "failed": sum(1 for q in counted if _failed(run, q, FIELDS[path]))}


def _ordering_score_rows(run, run_id, questions, ordering, path):
    counted, counts = _counted(run, [q for q in questions if q.category == "event_ordering"], path)
    for metric, field in ORDERING.items():
        result = _average([_ordering_value(run, q, ordering, path, field) for q in counted]) \
            if counted or not counts["skipped"] else ALL_SKIPPED
        for category in ("all", "event_ordering") if counted or counts["skipped"] else ("all",):
            yield _row(run_id, metric, category, path, basis="mean_of_event_ordering", **result, **counts)


def _official_rows(run, run_id, questions, ordering, path):
    """BEAM's report: event ordering by tau_norm, any other category by its rubric mean, averaged within each
    conversation and then over the conversations. It has no total: "all" is the mean of the categories. One that was
    skipped as a whole has no part in it, but its row and its count stay and "all" is not complete."""
    rows = []
    for category, chosen in _categories(questions):
        if category == "all":
            continue
        counted, counts = _counted(run, chosen, path)
        if not counted:
            if counts["skipped"]:
                rows.append(_row(run_id, "beam_official", category, path, basis="mean_of_conversations",
                                 **ALL_SKIPPED, **counts))
            continue
        by_history, found = defaultdict(list), []
        for q in counted:
            if category == "event_ordering":
                value = _ordering_value(run, q, ordering, path, "tau_norm")
            elif not _readable(run, q, FIELDS[path]):
                value = None, ("not_collected", "unreadable_result")
            else:
                verdict = run.rows["judgements"].get(q.id, {}).get(FIELDS[path])
                value = (0.0 if verdict is None else verdict["score"]), None
            found.append(value)
            by_history[q.history_id].append(value)
        result = _average(found)
        if result["value"] is not None:
            means = [_average(values)["value"] for values in by_history.values()]
            result["value"] = _mean([m for m in means if m is not None])
        rows.append(_row(run_id, "beam_official", category, path, basis="mean_of_conversations", **result, **counts))
    scored = [r for r in rows if r["reason"] != "all_skipped"]
    blank = next((r for r in scored if r["value"] is None), None if scored or not rows else rows[0])
    known = scored and blank is None
    yield _row(run_id, "beam_official", "all", path, _mean([r["value"] for r in scored]) if known else None,
               status="ok" if known else blank["status"] if blank else "not_applicable",
               reason=None if known else blank["reason"] if blank else "no_question", basis="mean_of_categories",
               complete=len(scored) == len(rows),
               **{c: sum(r[c] for r in rows) for c in ("n", "failed", "skipped", "undefined", "unscored")})
    yield from rows


# ---------------------------------------------------------------- evidence
def _lookups(run):
    """{question id: its row} of the lookups that finished."""
    path = run.path / "source_lookup.jsonl"
    rows = read_jsonl(path)[0] if path.is_file() else []
    return {r["question_id"]: r for r in rows if isinstance(r.get("question_id"), str) and r.get("status") == "ok"}


def _looked_up(row, question, evidence):
    """{index of an item: sessions} of a lookup of this very recall; nothing of one that is not in order."""
    try:
        if row is None or row["history_id"] != question.history_id or row["evidence_digest"] != digest(evidence):
            return {}
        found = {}
        for item in row["items"]:
            index = item["index"]
            if type(index) is not int or not 0 <= index < len(evidence["items"]) or index in found:
                return {}
            found[index] = session_refs(item["sources"])
        return found
    except DAMAGED:
        return {}


class _Converter:
    """The neutral sources of recalled items. The conversions of old items hash or rebuild a history each time, and
    the same few sources come again and again: each is done once."""

    def __init__(self, method, data):
        self.method, self.data, self._done = method, data, {}

    def __call__(self, item, history_id):
        if "sources" in item:
            return validate_sources(item["sources"])
        if self.method not in LEGACY_SOURCE_METHODS:
            return unavailable("positions_unavailable")
        key = (history_id, json.dumps([item.get(k) for k in ("source_ids", "path", "start_line", "end_line")]))
        if key not in self._done:
            if self.data is None:
                raise LookupError
            self._done[key] = legacy_sources(self.method, item, self.data.histories[history_id])
        return self._done[key]


def _scorable(sources, extra, ranked, granularity):
    """An item for score_retrieval. Sessions found afterwards are only ever a part, and say nothing about turns."""
    level = {"message": "turn", "pair": "pair"}.get(sources["granularity"], "session")
    if granularity == "session":
        keys, level = sorted({*session_refs(sources), *extra}), "session"
    elif level == "turn":
        keys = turn_refs(sources)
    else:
        keys = [(r["session"], m) for r in sources["refs"] for m in r["messages"]] \
            if level == "pair" else session_refs(sources)
    return {"sources": keys or None, "complete": sources["complete"], "ranked": ranked, "level": level}


def _blank_evidence(status, reason, kinds=KINDS, **more):
    return [{"granularity": g, "label": kind, "status": status, "reason": reason, "complete": False, **more}
            for g, kind in kinds]


def _question_evidence(run, question, data, reason, convert, lookups):
    method, recall = run.manifest.get("method"), run.rows["recall"].get(question.id) or {}
    if method == "fullctx":
        return _blank_evidence("not_applicable", "whole_context", ((None, None),))
    lme = question.benchmark == "longmemeval"
    evidence = recall.get("evidence") if recall.get("status") == "ok" else None
    items = _dict(evidence).get("items")
    counts = {}
    if isinstance(items, list):
        try:
            own = [convert(item, question.history_id) for item in items]
        except LookupError:  # the data is not there, or not this history
            own = None
            if data is not None:
                reason = "history_missing"
        except DAMAGED:
            return _blank_evidence("not_collected", "sources_invalid", items=len(items)) if lme else \
                _blank_evidence("not_applicable", "no_evidence_metric", ((None, None),), items=len(items))
        counts = {"items": len(items), "lookup_items": 0}
        if own is not None:
            counts.update(with_sources=sum(1 for s in own if s["refs"]),
                          incomplete=sum(1 for s in own if s["refs"] and not s["complete"]))
    if not lme:
        return _blank_evidence("not_applicable", "no_evidence_metric", ((None, None),), **counts)
    label = data.labels.get(question.id) if data is not None else None
    if label is None:
        return _blank_evidence("not_collected", reason or "question_missing", **counts)
    if recall.get("status") != "ok":
        items, why = None, "recall_skipped" if recall.get("status") == "skipped" else "recall_failed"
    elif not isinstance(items, list):
        why = "unreadable_result"
        items = None
    elif own is None:
        return _blank_evidence("not_collected", reason, **counts)
    rows = []
    found = _looked_up(lookups.get(question.id), question, evidence) if items else {}
    used = {i: found[i] for i in found if found[i] and not own[i]["complete"]}
    for granularity in ("session", "turn"):
        extra = used if granularity == "session" else {}
        ranked = [method != "light" or item.get("layer") == "long_term" for item in items or ()]
        try:
            result = score_retrieval(label, None if items is None else [
                _scorable(s, extra.get(i, ()), ranked[i], granularity) for i, s in enumerate(own)],
                granularity=granularity)
        except DAMAGED:
            rows += _blank_evidence("not_collected", "source_outside_history",
                                    [k for k in KINDS if k[0] == granularity], **counts)
            continue
        for kind in ("official", "supplement"):
            if result[kind] is not None:
                rows += _k_rows(result, kind, why if items is None else None, len(extra), counts)
    return rows


def _k_rows(result, kind, why, looked_up, counts):
    block, cover, bound = result[kind], result["coverage"] or {}, result["bound"] or {}
    row = {"granularity": result["granularity"], "label": kind, "status": block["status"], "gold": block["gold"],
           **counts,
           "reason": why if why and block["status"] == "not_collected" else block["reason"], "complete": False}
    if cover:
        row.update({k: cover[k] for k in ("items", "with_sources", "incomplete")}, lookup_items=looked_up)
    if block["status"] != "ok":
        return [row]
    sides = {f"bound_{name}": BOUNDS[bound.get(name)] for name in ("recall", "ndcg")}
    return [{**row, **sides, "k": k, "short_k": k in result["short_k"], "complete": bound.get("recall") == "exact",
             **{name: block["metrics"][f"{name}@{k}"] for name in RETRIEVAL}} for k in KS]


def evidence_rows(run, run_id, questions, data, reason):
    convert, lookups = _Converter(run.manifest.get("method"), data), _lookups(run)
    return [{"run_id": run_id, "question_id": q.id, **row} for q in questions
            for row in _question_evidence(run, q, data, reason, convert, lookups)]


def _retrieval_rows(run, run_id, questions, evidence):
    """The mean over the questions that have a target and known sources; its bound is the weakest of theirs. Of the
    others `failed` and `skipped` are those whose recall was, `unscored` those whose sources or data are lacking."""
    rank = ("exact", "lower", "approximate")
    by_question = defaultdict(list)
    for row in evidence:
        by_question[row["question_id"], row["granularity"], row["label"]].append(row)
    recalls = {q.id: (run.rows["recall"].get(q.id) or {}).get("status") for q in questions}
    for granularity, label in KINDS:
        for category, chosen in _categories(questions):
            groups = [rows for q in chosen if (rows := by_question.get((q.id, granularity, label)))]
            if not groups:
                continue  # the whole context: no retrieval
            without = [rows[0] for rows in groups if rows[0]["status"] in ("not_collected", "not_provided")]
            ended = [recalls[r["question_id"]] for r in without]
            skipped, unscored = ended.count("skipped"), ended.count("ok")
            for index, k in enumerate(KS):
                scored = [rows[index] for rows in groups if rows[0]["status"] == "ok"]
                for metric, side in RETRIEVAL.items():
                    known = [r for r in scored if r[metric] is not None]
                    worst = max((r[side] for r in known), key=rank.index, default=None)
                    first = (without or [rows[0] for rows in groups])[0]
                    status, reason = ("ok", None) if known else ("not_provided", "no_ranking") if scored else \
                        (first["status"], first["reason"])
                    yield _row(run_id, f"{metric}@{k}", category, None,
                               _mean([r[metric] for r in known]) if known else None,
                               n=len(known), status=status, reason=reason, bound=worst,
                               complete=worst == "exact" and not without and len(known) == len(scored),
                               failed=len(without) - skipped - unscored, skipped=skipped,
                               undefined=len(scored) - len(known), unscored=unscored,
                               granularity=granularity, label=label, basis="mean_of_questions_with_a_target")


# ---------------------------------------------------------------- everything about one run
def _question_cells(run, question, ordering):
    readable = {f: _readable(run, question, f) for f in ("primary", "secondary", "native")}
    skipped, failed = _skipped(run, question), _failed(run, question, "primary")
    verdicts = run.rows["judgements"].get(question.id, {})

    def value(field, zero=True):
        if skipped or not readable[field]:
            return None
        verdict = verdicts.get(field)
        return verdict["score"] if verdict is not None else 0.0 if zero else None

    locomo_usual = question.benchmark == "locomo" and not _is_adversarial(question)
    primary, secondary = value("primary"), value("secondary") if locomo_usual else None
    order = ordering.get((question.id, "unified"), {"status": "not_applicable", "reason": "no_ordering"})
    return {"score_status": "skipped" if skipped else "unreadable" if not readable["primary"] else
            "failed" if failed else "ok",
            "score_primary": primary, "score_secondary": secondary, "score_native": value("native", zero=False),
            "locomo_f1": primary if locomo_usual else None, "locomo_judge": secondary,
            "adversarial": primary if question.benchmark == "locomo" and _is_adversarial(question) else None,
            "abstention": primary if question.benchmark == "longmemeval" and "_abs" in question.id else None,
            "beam_rubric_mean": primary if question.benchmark == "beam" else None,
            **{column: order.get(field) for column, field in ORDERING.items()},
            "ordering_status": order["status"], "ordering_reason": order["reason"]}


def score(run, datasets, run_id):
    """{"questions": {question id: its score cells}, "evidence": rows, "scores": rows} of one run."""
    data, reason = datasets.get(run.manifest) if datasets is not None else (None, "dataset_missing")
    questions = questions_of(run)
    ordering = ordering_rows(run, questions, data, reason)
    evidence = evidence_rows(run, run_id, questions, data, reason)
    return {"questions": {q.id: _question_cells(run, q, ordering) for q in questions}, "evidence": evidence,
            "scores": score_rows(run, run_id, questions, evidence, ordering)}


# ---------------------------------------------------------------- repeated runs
def group_id(run):
    """The same for runs of the same questions, data, method, models, configuration and code; when one of these is not
    recorded the run is a group of its own."""
    manifest = _dict(run.manifest)
    ids, codes = manifest.get("question_ids"), manifest.get("code_hashes")
    key = {"version": _dict(manifest.get("dataset")).get("version"),
           "questions": sorted(map(str, ids)) if isinstance(ids, list) and ids else None,
           **{k: manifest.get(k) for k in ("benchmark", "method", "method_config_hash", "llm_config_hash", "roles",
                                           "variant", "code_hashes")}}
    upstream = _dict(manifest.get("method_entry")).get("upstream")
    if intervals.upstream_valid(upstream):
        key["upstream"] = upstream
    if manifest.get("judge_votes") is not None:  # LoCoMo runs that record it; older ids stay as they were
        key["judge_votes"] = manifest["judge_votes"]
    if "environment" in manifest:
        key["environment"] = environment.group_environment(manifest)
    if None in key.values() or not isinstance(codes, dict) or not codes or None in codes.values():
        key = {"alone": manifest.get("run_id") or hashlib.sha256((run.path / "manifest.json").read_bytes()).hexdigest()}
    return hashlib.sha256(json.dumps(key, sort_keys=True, ensure_ascii=True).encode()).hexdigest()[:16]


TIMES = [f"{stage}.{metric}" for stage in ("maintenance", "recall", "answer", "judge", "question_e2e")
         for metric in ("total_s", "excl_api_s")]
USD = {"maintenance": ("维护费用USD", ("build", "restore", "late")), "recall": ("召回费用USD", ("recall",)),
       "answer": ("作答费用USD", ("answer",)),
       "judge": ("评分费用USD", ("judge_primary", "judge_secondary"))}  # the unified answer's: as the column


def _figures(tables, run_id):
    """{(metric, answer path, granularity, label): (value or None, bound, complete)} of one run."""
    found = {}
    for row in tables["scores.csv"]:
        if row["run_id"] == run_id and row["category"] == "all":
            found[row["metric"], row["answer_path"], row["granularity"], row["label"]] = (
                row["value"], row["bound"], row["complete"])
    for row in tables["metrics.csv"]:
        if row["run_id"] == run_id and (row["metric"], row["stat"]) in {
                *((name, "mean") for name in TIMES), ("run.total_s", "value")}:
            found[row["metric"], None, None, None] = (row["value"], row["bound"], row["complete"])
    cost = next(r for r in tables["benchmark-costs.csv"] if r["运行ID"] == run_id)
    for name, (column, kinds) in USD.items():
        value = cost[column] if isinstance(cost[column], (int, float)) else None
        # The costs table has no column for "mixed": the bound is that of the rows the figure is the sum of.
        parts = [r["usd_bound"] or "lower" for r in tables["usage.csv"]
                 if r["run_id"] == run_id and r["scope"] == "run" and r["stage_kind"] in kinds
                 and r["model_class"] not in ("service", "credits")]
        bound = intervals._bound(*parts)
        found[f"usd.{name}", None, None, None] = (value, bound, bound == "exact")
    return found


def _builds(tables, run_id):
    """{history: the build its memory comes from, None when that is not known}."""
    origin = {r["stage_id"]: (r["build_run_id"], r["build_stage_id"]) for r in tables["stages.csv"]
              if r["run_id"] == run_id and r["kind"] == "restore"}
    found = {}
    for row in tables["histories.csv"]:
        if row["run_id"] == run_id:
            build = (run_id, row["build_stage_id"])
            if row["cached"]:
                build = next((origin[s] for s in reversed(row["maintenance_stage_ids"] or ()) if s in origin),
                             (None, None))
            found[row["history_id"]] = None if row["cached"] is None or None in build else build
    return found


def _independent(builds):
    """How many times the memories were built on their own: for the history with the fewest builds."""
    histories = {h for found in builds for h in found}
    if not histories or any(found.get(h) is None for found in builds for h in histories):
        return None
    return min(len({found[h] for found in builds}) for h in histories)


def group_rows(tables):
    """Mean and sample deviation of every figure over the runs of a group. Reads the finished tables only."""
    groups = defaultdict(list)
    for row in tables["runs.csv"]:
        if row["included"]:
            groups[row["group_id"]].append(row["run_id"])
    for group, runs in groups.items():
        figures = [_figures(tables, run_id) for run_id in runs]
        independent = _independent([_builds(tables, run_id) for run_id in runs])
        for key in dict.fromkeys(k for found in figures for k in found):
            cells = [found.get(key, (None, None, False)) for found in figures]
            known = [c for c in cells if c[0] is not None]
            values, bounds = [c[0] for c in known], [c[1] for c in known]
            yield {"group_id": group, **dict(zip(("metric", "answer_path", "granularity", "label"), key)),
                   "runs": len(runs), "runs_with_value": len(values), "independent_builds": independent,
                   "mean": math.fsum(values) / len(values) if values else None,
                   "sd": statistics.stdev(values) if len(values) > 1 else None,
                   "min": min(values, default=None), "max": max(values, default=None),
                   "bound": None if not values else
                   "approximate" if "approximate" in bounds else intervals._bound(*bounds),
                   "complete": len(known) == len(runs) and all(c[2] for c in known)}
