"""past.dev's runs from before trace.jsonl, as the rows of the export (docs/spec-hm1-metrics.md, "past.dev 旧记录").

Their result rows hold seconds, usage and credits per question, or not even those: there are no stages, requests or
local model records to export. How long the remote service used models is `not_provided`; our own answers and verdicts
were simply not traced, `not_collected`.
"""

from collections import Counter, defaultdict
from datetime import datetime
import hashlib
from pathlib import Path
import re

from . import export, export_scores, intervals
from .export import JUDGE_KINDS, NOT_PROVIDED, _dict, _key, _num
from .telemetry import TOKEN_FIELDS, load_prices

SOURCES = {"maintenance": "histories.csv", "run": "runs.csv"}


def run_id(run):
    """These runs have no id of their own."""
    return "legacy-" + hashlib.sha256((run.path / "manifest.json").read_bytes()).hexdigest()[:16]


# ---------------------------------------------------------------- times
def _seconds(row):
    value = _num(_dict(_dict(row).get("timing")).get("seconds"))
    return value if value is not None and value >= 0 else None


def _part(seconds, *, remote, status="ok", reasons=(), bound="exact"):
    """The times of a piece of work of which at most the total is known, in the shape `intervals` gives."""
    result = intervals.blank(*(("remote_service", "not_provided") if remote else ("not_traced", "not_collected")))
    metrics = {**result["metrics"], "local_s": intervals.blank("not_traced")["metrics"]["local_s"]}
    metrics["total_s"] = {"value": seconds, "status": "ok", "bound": bound, "complete": bound == "exact",
                          "reasons": sorted(reasons)} if seconds is not None else \
        intervals.blank("not_recorded")["metrics"]["total_s"]
    return {**result, "status": "ok", "stage_status": "ok" if status == "ok" else "failed", "metrics": metrics}


def _question_times(run, question):
    """{part: its times}; None for work the question did not need."""
    rows = {n: run.rows[n].get(question.id) or {} for n in ("recall", "answers", "judgements")}
    found = {"recall": _part(_seconds(rows["recall"]), remote=True, status=rows["recall"].get("status")),
             "answer": _part(_seconds(rows["answers"]), remote=False, status=rows["answers"].get("status")),
             "native": None}
    verdicts = [rows["judgements"].get(f) for f in ("primary", "secondary", "native")]
    parts = [_part(_seconds(v), remote=False, status="failed" if "error" in v else "ok")
             for v in verdicts if isinstance(v, dict)]
    found["judge"] = {
        **parts[0], "metrics": intervals.add_up(parts),
        "stage_status": "ok" if all(p["stage_status"] == "ok" for p in parts) else "failed"} if parts else None
    seconds = [found[p]["metrics"]["total_s"]["value"] for p in ("recall", "answer")]
    # What happened between the two was not measured.
    found["e2e"] = _part(None if None in seconds else sum(seconds), remote=True, bound="lower",
                         reasons=["sum_of_parts"], status=rows["answers"].get("status"))
    return found


def _wall_clock(manifest):
    """Seconds from the start to the end of the run, as its manifest has them; a pause before a resume is in it."""
    try:
        start, end = (datetime.fromisoformat(manifest[k]) for k in ("started_at", "ended_at"))
        seconds = (end - start).total_seconds()
    except (KeyError, TypeError, ValueError):
        return None
    return seconds if seconds >= 0 else None


def _histories(run, data, late=()):
    """{history id: (its row of ingest.jsonl or None, its times, its history in the data or None)}."""
    asked = [q.history_id for q in export_scores.questions_of(run) if isinstance(q.history_id, str)]
    found = {}
    for key in dict.fromkeys((*run.rows["ingest"], *asked)):
        row = run.rows["ingest"].get(key)
        attempts = [] if row is None else [
            *(a for a in row.get("previous_attempts") or () if isinstance(a, dict)), row]
        seconds = [_seconds(a) for a in attempts]
        found[key] = (row, _part(None if not seconds or None in seconds else sum(seconds), remote=True,
                                 status=_dict(row).get("status")),
                      data.histories.get(key) if data is not None else None)
    return found


# ---------------------------------------------------------------- tokens and money
def _uses(row):
    """[(model, {field: count or None}, calls)] of a row's usage; None when it has none that can be read. A zero may
    have meant "not reported" then, for the cached and reasoning counts; the written ones were not looked at."""
    models = _dict(_dict(row).get("usage")).get("by_model")
    if not isinstance(models, dict) or not models:
        return None
    found = []
    for model, entry in models.items():
        counts = {k: _dict(entry).get(k) for k in ("calls", "unknown_usage_calls", *TOKEN_FIELDS)}
        if any(v is not None and (type(v) is not int or v < 0) for v in counts.values()) or not counts["calls"]:
            return None
        found.append((model, {f: counts[f] or None if f in ("prompt_tokens", "cached_tokens", "reasoning_tokens")
                              else counts[f] for f in TOKEN_FIELDS},
                      counts["calls"], counts["unknown_usage_calls"] or 0))
    return found


def _priced(uses, prices):
    """export._cost of [(model, counts, calls, calls of unknown usage)]; None stands for a use that is not known."""
    found = []
    for use in uses:
        if use is None:
            found.append(("unknown", None, set(), 1))
            continue
        model, counts, calls, unknown = use
        if calls > unknown:
            found.append((model, {f: counts[f] or 0 for f in TOKEN_FIELDS},
                          {f for f in TOKEN_FIELDS if counts[f] is None}, calls - unknown))
        found += [(model, None, set(), 1)] * bool(unknown)
    return export._cost(found, prices)


def _tokens(uses):
    """{field: (sum, status, bound)}; a count that may not have been reported makes the sum a lower bound, and when
    none is known there is no sum."""
    totals = {}
    for field in TOKEN_FIELDS:
        counts = [None if use is None or use[3] else use[1][field] for use in uses]
        known = [use[1][field] for use in uses if use is not None and use[1][field] is not None]
        totals[field] = (sum(known), "ok", "lower" if None in counts else "exact") if known else \
            (None, "not_collected", None)
    return totals


def _placed(run, questions):
    """[(stage kind, question id, uses or None)] of the answers and verdicts; nothing when no row has a usage."""
    found = []
    for q in questions:
        answer, verdicts = run.rows["answers"].get(q.id) or {}, run.rows["judgements"].get(q.id) or {}
        found.append(("answer", q.id, answer))
        found += [(f"judge_{f}", q.id, verdicts[f]) for f in ("primary", "secondary", "native")
                  if isinstance(verdicts.get(f), dict)]
    if not any("usage" in row for _, _, row in found):
        return []
    # LoCoMo's F1 asks no model: its verdict has no call, and an answer that was not given has none either.
    return [(kind, key, _uses(row)) for kind, key, row in found
            if not (row.get("status") in ("skipped", "blocked") or _dict(row.get("usage")).get("calls") == 0)]


def _usage_rows(run_id_, placed, credits, prices):
    groups = defaultdict(list)
    for kind, question, uses in placed:
        for use in uses or [None]:
            for scope in (("run", run_id_), ("question", question)):
                groups[(*scope, kind, use[0] if use is not None else None)].append(use)
    for (scope, scope_id, kind, model), uses in groups.items():
        row = {"run_id": run_id_, "scope": scope, "scope_id": scope_id, "stage_kind": kind, "model": model,
               "role": "reader" if kind == "answer" else "judge", "model_class": "chat", "attribution": "in_stage",
               "requests": None if None in uses else sum(use[2] for use in uses),
               "unknown_usage_requests": None if None in uses else sum(use[3] for use in uses)}
        for field, (value, status, bound) in _tokens(uses).items():
            row.update({field: value, f"{field}_status": status, f"{field}_bound": bound})
        money = _priced(uses, prices)
        yield {**row, **{k: money[k] for k in ("usd", "usd_complete", "usd_bound", "usd_reason")}}
    for (scope, scope_id, kind), values in credits.items():
        yield {"run_id": run_id_, "scope": scope, "scope_id": scope_id, "stage_kind": kind, "model_class": "credits",
               "credits": None if None in values else sum(values)}


def _credits(run, histories, questions, run_id_):
    found = defaultdict(list)
    for key, (row, _, _) in histories.items():
        for attempt in [] if row is None else [*(row.get("previous_attempts") or ()), row]:
            usage = _dict(_dict(attempt).get("usage"))
            if "credits" in usage:
                for scope in (("run", run_id_), ("history", key)):
                    found[(*scope, "restore" if attempt.get("cached") is True else "build")].append(
                        _num(usage["credits"]))
    for q in questions:
        usage = _dict((run.rows["recall"].get(q.id) or {}).get("usage"))
        if "credits" in usage:
            for scope in (("run", run_id_), ("question", q.id)):
                found[(*scope, "recall")].append(_num(usage["credits"]))
    return found


# ---------------------------------------------------------------- the tables
def _costs_row(run, row, times, histories, statistics, placed, credits, prices, name):
    costs = export._Costs()
    costs.row.update({"基准": export.BENCHMARK_NAMES[run.manifest["benchmark"]], "样本": row["sample"],
                      "方法": "past.dev", "历史份数": len(histories), "题数": row["questions_planned"],
                      "作答文本估算": "否", "运行ID": row["run_id"],
                      "备注": "旧记录，按结果行统计；运行秒数为开始到结束的墙钟；答题为召回加作答"})
    costs.put("运行秒数", times["total_s"]["value"])
    total = intervals.add_up([part for _, part, _ in histories.values()])["total_s"]
    costs.put("维护总秒数", total["value"], total["status"], total["bound"])
    costs.put("维护剔除接口秒", None, "not_provided")
    costs.put("维护本地模型秒", None, "not_collected")
    for part, extra in (("维护", ("推理token", "缓存写入token")), ("召回", ())):
        for column in ("请求数", "输入token", "输出token", "缓存命中token", "费用USD", *extra):
            costs.row[part + column] = NOT_PROVIDED
    for column in export.COSTS_NATIVE[:-1]:  # past.dev has no answer of its own
        costs.row[column] = export.NOT_APPLICABLE
    names = {"输入token": "prompt_tokens", "输出token": "completion_tokens", "缓存命中token": "cached_tokens"}
    for part, kinds, columns in (("作答", ("answer",), {**names, "推理token": "reasoning_tokens"}),
                                 ("评分", JUDGE_KINDS, names)):
        uses = [use for kind, _, found in placed if kind in kinds for use in found or [None]]
        known = [use for use in uses if use is not None]
        costs.put(part + "请求数", sum(use[2] for use in known) if known else None, "not_collected",
                  "exact" if len(known) == len(uses) else "lower")
        totals, money = _tokens(uses), _priced(uses, prices)
        for column, field in columns.items():
            costs.put(part + column, *(totals[field] if known else (None, "not_collected", None)))
        costs.put(part + "费用USD", money["usd"] if known else None, "not_collected", money["usd_bound"])

    def summary(group, metric="total_s"):
        return statistics.get(group, {}).get(metric)
    for prefix, group in (("召回", "recall"), ("作答", "answer"), ("评分", "judge"), ("答题", "question_e2e")):
        found = summary(group)
        if found and not found["n"]:  # never measured, which is no gap
            found = None
        costs.statistics(prefix, found)
    costs.statistics("召回剔除接口", None, status="not_provided")
    costs.statistics("答题剔除接口", None, ("P50秒", "P95秒"), status="not_provided")
    notes = ["旧记录没有请求明细，未经自检", "运行秒数是墙钟，若中途停过则含停顿", "召回和维护的用量由服务方承担，接口占用未提供"]
    if statistics.get("question_e2e", {}).get("total_s", {}).get("n"):
        notes.append("答题各列是召回加作答，不含两者之间的时间")
    spent = [v for (scope, _, _), values in credits.items() if scope == "run" for v in values]
    if spent:
        notes.append("past.dev 用去 credits " + ("不详" if None in spent else f"{sum(spent):g}") + "，不折算美元")
    if placed:
        notes.append("缓存命中和推理 token 记为 0 时可能是当时没有记录，按没有记录处理；请求数按逻辑调用计")
    restored = sum(1 for r, _, _ in histories.values() if _dict(r).get("cached") is True)
    if restored:
        notes.append(f"{restored} 份历史复用缓存，其维护秒数是恢复耗时")
    if costs.partial:
        notes.append("部分阶段没有测到、只统计有值的：" + "、".join(costs.partial))
    if costs.mixed:
        notes.append("方向不定的列：" + "、".join(costs.mixed))
    return {**costs.row, "下限列": costs.lower, "上限列": costs.upper, "状态说明": "；".join(notes)}


def _tier(manifest):
    found = [re.search(r"longmemeval_(s|m|oracle)", Path(p).name) for p in _dict(manifest.get("data_hashes"))]
    return found[0].group(1) if manifest["benchmark"] == "longmemeval" and found and found[0] else None


def legacy_tables(run, datasets, prices, *, source_dir=None, names=None):
    """What export.build gives for a traced run. Without `prices` the table of this repository is used: the manifest
    has none."""
    manifest, name = run.manifest, export._names_of(run) if names is None else names
    own_id = run_id(run)
    prices = export._rates_table(load_prices(None) if prices is None else prices)
    data, _ = datasets.get(manifest) if datasets is not None else (None, None)
    questions = export_scores.questions_of(run)
    scored = export_scores.score(run, datasets, own_id)
    histories, parts = _histories(run, data), {q.id: _question_times(run, q) for q in questions}
    placed, credits = _placed(run, questions), _credits(run, histories, questions, own_id)
    wall = _part(_wall_clock(manifest), remote=True)["metrics"]

    groups = {"maintenance": [part for row, part, _ in histories.values() if row is not None],
              **{{"e2e": "question_e2e"}.get(p, p): [found[p] for found in parts.values() if found[p] is not None]
                 for p in ("recall", "answer", "judge", "e2e")}}
    statistics = {g: {m: intervals.summarize(found, m) for m in intervals.METRICS}
                  for g, found in groups.items() if found}
    metrics = [{**row, "source": SOURCES.get(row["metric"].partition(".")[0], "questions.csv"),
                "basis": "wall_clock" if row["metric"].startswith("run.") else row["basis"]}
               for row in export._metric_rows(own_id, statistics, wall)]

    tier = _tier(manifest)
    few = "+".join(filter(None, map(name, histories))) if 0 < len(histories) <= 3 else f"{len(histories)} 份"
    row = {**export._run_row(run, None, own_id, source_dir, name), "included": True, "tier": tier,
           "status_note": "旧记录，没有明细", "histories": len(histories), "group_id": export_scores.group_id(run),
           "sample": (f"{(tier or '未知档位').upper()} · {len(questions)} 题"
                      if manifest["benchmark"] == "longmemeval" else few),
           **export._metric_cells(wall, "run_"), "span_s": wall["total_s"]["value"]}
    seq = Counter()
    question_rows = []
    for q in questions:
        seq["n"] += 1
        found, rows = parts[q.id], {n: run.rows[n].get(q.id) or {} for n in ("recall", "answers", "judgements")}
        question_rows.append({
            "run_id": own_id, "question_id": q.id, "history_id": q.history_id, "category": q.category, "seq": seq["n"],
            "recall_status": rows["recall"].get("status"), "answer_status": rows["answers"].get("status"),
            "judge_status": rows["judgements"].get("status"),
            **{k: v for part, result in found.items() for k, v in export._metric_cells(
                (result or intervals.blank("no_operation", "not_applicable"))["metrics"], f"{part}_").items()},
            **scored["questions"].get(q.id, {})})
    history_rows = [{
        "run_id": own_id, "history_id": key, "cached": _dict(kept).get("cached"),
        "sessions": len(history.sessions) if history is not None else None,
        "messages": sum(len(s.messages) for s in history.sessions) if history is not None else None,
        "raw_tokens": _dict(kept).get("raw_tokens"),
        **export._metric_cells(part["metrics"], "maintenance_"),
        **{k: v for p in ("write_", "settle_") for k, v in export._metric_cells(
            intervals.blank("settle_not_measured")["metrics"], p).items()}}
        for key, (kept, part, history) in histories.items()]
    tables = {**{file: [] for file in export.COLUMNS}, "runs.csv": [row], "histories.csv": history_rows,
              "questions.csv": question_rows, "usage.csv": list(_usage_rows(own_id, placed, credits, prices)),
              "metrics.csv": metrics, "evidence.csv": scored["evidence"], "scores.csv": scored["scores"],
              "benchmark-costs.csv": [_costs_row(run, row, wall, histories, statistics, placed, credits, prices, name)]}
    return {file: [export._complete(file, r, name) for r in rows] for file, rows in tables.items()}
