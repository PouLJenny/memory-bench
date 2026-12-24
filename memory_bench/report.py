"""Standalone, escaped HTML reports from durable run artifacts."""

from collections import Counter, defaultdict
from html import escape
import json
from pathlib import Path

from . import method_names
from .run_reader import read_jsonl, read_trace
from .storage import atomic_text
from .telemetry import add_usage, judge_results, tokens_status
from .trace import TIMEOUT_WHY


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _score(result):
    return "N/A" if result is None or result.get("overall") is None else f"{result['overall']:.4f}"


def _pre(value):
    if isinstance(value, dict):
        return "<dl>" + "".join(f"<dt>{escape(str(key))}</dt><dd>{_pre(child)}</dd>"
                                 for key, child in value.items()) + "</dl>"
    if isinstance(value, list):
        return "<ol>" + "".join(f"<li>{_pre(child)}</li>" for child in value) + "</ol>"
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, allow_nan=False)
    return "<pre>" + escape(text) + "</pre>"


def _num(value, digits=2, suffix=""):
    if value is None:
        return "N/A"
    if isinstance(value, float) and not value.is_integer():
        return f"{value:,.{digits}f}{suffix}"
    return f"{int(value):,}{suffix}"


def _tokens(usage):
    if not isinstance(usage, dict) or usage.get("prompt_tokens") is None or usage.get("completion_tokens") is None:
        return None
    return usage["prompt_tokens"] + usage["completion_tokens"]


def _usage_note(usage, reasons):
    status = tokens_status(usage)
    if usage is None:
        return ""
    calls, unknown = usage.get("calls"), usage.get("unknown_usage_calls")
    if calls is None:
        return "usage unavailable"
    if status == "none":
        note = f"no request returned usage ({calls} calls)"
    elif status == "lower":
        note = f"lower bound, {unknown} of {calls} calls returned no usage"
    else:
        return ""
    for reason, count in reasons.items():
        if missing := min(count, unknown):
            note += f"（{missing} 次{reason}）"
            unknown -= missing
    return note


def _token_cell(mean, total, name, notes, reasons):
    if note := _usage_note(total, reasons):
        notes.append(f"{name}: {note}.")
    value = _tokens(mean)
    if tokens_status(total) == "none" or (value is None and total and total.get("calls") is None):
        return ""
    return ("≥" if value is not None and tokens_status(total) == "lower" else "") + _num(value, 0)


def _stat(stats, field):
    return None if not isinstance(stats, dict) else stats.get(field)


def _money(cost):
    if cost is None:
        return "N/A"
    if isinstance(cost, dict):
        return ("" if cost.get("complete") else "≥") + f"{cost['total']:,.4f}"
    return f"{cost:,.4f}"


def _cost_tree(value, complete=True, money=False):
    """Display every monetary lower bound explicitly, including nested normalized metrics."""
    if isinstance(value, dict):
        own_cost = value.get("cost_usd")
        if isinstance(own_cost, dict):
            complete = own_cost.get("complete", complete)
        else:
            complete = value.get("complete", complete)
        return {key: _cost_tree(child, complete, key == "usd" or key.endswith("_usd")
                               or (money and key in {"mean", "p50", "p95", "total"}))
                for key, child in value.items()}
    if isinstance(value, list):
        return [_cost_tree(child, complete, money) for child in value]
    if money and type(value) in (float, int):
        return ("" if complete else "≥") + f"{value:.8g}"
    return value


def _per_question_view(per_question, breakdown, fallback):
    """Per-question USD with their own lower-bound flags (spec 1.6); old runs use the fallback flag."""
    if not isinstance(per_question, dict):
        return _cost_tree(per_question, fallback, True)
    recall_complete = ((breakdown.get("recall") or {}).get("cost_usd") or {}).get("complete", fallback)
    view = {}
    for key, entry in per_question.items():
        if not isinstance(entry, dict):
            view[key] = _cost_tree(entry, fallback, True)
            continue
        flags = {"recall_usd": recall_complete, "total_usd": entry.get("complete", fallback),
                 "amortized_total_usd": entry.get("amortized_complete", fallback)}
        view[key] = {name: _cost_tree(value, flags.get(name, fallback), name.endswith("_usd"))
                     for name, value in entry.items()}
    return view


def _breakdown_tokens(entry):
    status = entry.get("tokens_status")
    if status == "none" or (entry.get("tokens") is None and (entry.get("usage") or {}).get("calls") is None):
        return ""
    return ("≥" if status == "lower" and entry.get("tokens") is not None else "") + _num(entry.get("tokens"), 0)


def _cost_details(telemetry, reasons):
    breakdown = telemetry.get("cost_breakdown")
    if not isinstance(breakdown, dict):
        return ""
    parts = ["<h3>Detailed cost</h3><table><tr><th>Phase / role</th><th>Tokens</th><th>Calls</th>"
             "<th>Seconds</th><th>USD</th><th>Usage notes</th></tr>"]
    for name in ("write", "settle", "restore", "recall", "native", "reader", "judge"):
        entry = breakdown.get(name)
        cells = [name] + (["—"] * 4 + [""] if entry is None else
            [_breakdown_tokens(entry), _num(entry.get("calls"), 0), _num(entry.get("seconds"), 3),
             "—" if entry.get("usd") is None else _money(entry.get("cost_usd", entry.get("usd"))),
             _usage_note(entry.get("usage"), reasons.get(name, {}))])
        parts.append("<tr>" + "".join(f"<td>{escape(cell)}</td>" for cell in cells) + "</tr>")
    parts.append("</table>")
    complete = (telemetry.get("cost_usd") or {}).get("complete", True)
    cold = telemetry.get("cold_build") or {}
    build_complete = (cold.get("cost_usd") or {}).get("complete", complete)
    for field in ("per_history_usd", "per_unit_usd", "per_1k_raw_tokens_usd", "per_question",
                  "raw_tokens", "maintenance_ratio"):
        monetary = field.endswith("_usd")
        if field == "per_question":
            value = _per_question_view(breakdown.get(field), breakdown, build_complete)
        else:
            value = _cost_tree(breakdown.get(field), build_complete if monetary else complete, monetary)
        parts.append(f"<p>{escape(field)}</p>" + _pre(value))
    parts.append("<details><summary>Cold build</summary>" + _pre(_cost_tree(cold, complete)) + "</details>")
    parts.append("<details><summary>Cost coverage and prices</summary>" + _pre({
        "coverage": telemetry.get("coverage"), "cost_usd": _cost_tree(telemetry.get("cost_usd"), complete, True),
        "late_calls": telemetry.get("late_calls"), "prices": telemetry.get("prices")}) + "</details>")
    return "".join(parts)


def _latency_table(telemetry, question_totals=None, reasons=None):
    """Overview: latency / cost columns (docs/spec-p3-telemetry.md section 6)."""
    head = ("<h3>Latency / cost</h3><table><tr><th>Recall median (s)</th><th>Recall p95 (s)</th>"
            "<th>Ingest (s)</th><th>Method tokens / question</th><th>Reader tokens / question</th>"
            "<th>Judge tokens / question</th><th>past.dev credits</th><th>Cost (USD)</th></tr>")
    if not isinstance(telemetry, dict):
        return head + "<tr>" + "<td>N/A</td>" * 8 + "</tr></table><p>No latency / cost telemetry recorded for this run.</p>"
    per_question = telemetry.get("per_question") or {}
    recall = per_question.get("recall_seconds")
    ingest = telemetry.get("ingest") or {}
    notes = []
    totals = (telemetry.get("totals") or {}) if question_totals is None else question_totals
    reasons = reasons or {}
    token_cells = [_token_cell(per_question.get(f"{name}_usage_mean"), totals.get(name), name, notes,
                               reasons.get(f"{name}_mean", {}))
                   for name in ("method", "reader", "judge")]
    cells = [_num(_stat(recall, "median"), 3), _num(_stat(recall, "p95"), 3), _num(ingest.get("seconds"), 1),
             *token_cells, _num(telemetry.get("credits"), 2), _money(telemetry.get("cost_usd"))]
    coverage = telemetry.get("coverage") or {}
    if coverage and coverage.get("questions_with_timing") != coverage.get("questions"):
        notes.append(f"Timing recorded for {coverage.get('questions_with_timing')} of {coverage.get('questions')} "
                     "questions (older checkpoints carry none).")
    if ingest.get("cached"):
        notes.append(f"{ingest['cached']} of {ingest.get('histories')} histories restored from cache"
                     + (f"; original ingest {_num(ingest.get('original_seconds'), 1)} s." if ingest.get("original_seconds") is not None else "."))
    if telemetry.get("unpriced_models"):
        notes.append("Unpriced models (no USD): " + ", ".join(telemetry["unpriced_models"]) + ".")
    elif "cost_usd_by_bucket" not in telemetry:
        notes.append("No price table given (--prices): tokens only, cost N/A.")
    unattributed = (telemetry.get("totals") or {}).get("unattributed")
    if isinstance(unattributed, dict) and unattributed.get("calls"):
        notes.append(f"Method calls outside any operation: {unattributed['calls']} "
                     f"({_num(_tokens(unattributed), 0)} tokens).")
    return (head + "<tr>" + "".join(f"<td>{escape(c)}</td>" for c in cells) + "</tr></table>"
            + "".join(f"<p>{escape(n)}</p>" for n in notes) + _timeout_table(telemetry)
            + _cost_details(telemetry, reasons))


def _timeout_table(telemetry):
    """Requests stopped by the request timeout: how many, how long they held the run up, and what is missing."""
    found = telemetry.get("request_timeouts")
    if not isinstance(found, dict):
        return ""  # a run from before the limit existed
    seconds = found.get("seconds")
    kinds = ", ".join(f"{kind}: {count}" for kind, count in sorted((found.get("by_kind") or {}).items()))
    table = ("<h3>Request timeouts</h3><table><tr><th>Timed-out requests</th><th>Time waited (s)</th>"
             "<th>Without usage</th><th>Usage received before the timeout (counted)</th><th>By kind</th></tr><tr>"
             f"<td>{escape(_num(found.get('requests'), 0))}</td><td>{escape(_num(seconds, 1))}</td>"
             f"<td>{escape(_num(found.get('without_usage'), 0))}</td><td>{escape(_num(found.get('with_usage'), 0))}</td>"
             f"<td>{escape(kinds)}</td></tr></table>")
    return table + (f"<p>{escape(found['note'])}</p>" if found.get("note") else "")


def _question_telemetry(record, reasons):
    """One line per question: its timings and token usage."""
    parts = []
    recall, answers, judgement = (record.get(s) or {} for s in ("recall", "answers", "judgements"))
    for label, row, field in (("recall", recall, "timing"), ("native", recall, "native_timing"),
                              ("reader", answers, "timing")):
        seconds = (row.get(field) or {}).get("seconds") if isinstance(row.get(field), dict) else None
        if seconds is not None:
            parts.append(f"{label} {seconds} s")
    judge = judge_results(judgement)
    judge_seconds = [j["timing"]["seconds"] for j in judge if isinstance(j.get("timing"), dict)]
    if judge_seconds:
        parts.append(f"judge {sum(judge_seconds)} s")
    for label, entries in _question_usage(record).items():
        if not entries:
            continue
        usage = add_usage(*(value for value, _ in entries))
        status = tokens_status(usage)
        label = "method" if label == "recall" else label
        text = f"{label} tokens"
        if status != "none" and _tokens(usage) is not None:
            prefix = "≥" if status == "lower" else ""
            text += f" {prefix}{usage['prompt_tokens']} in / {prefix}{usage['completion_tokens']} out"
        missing = Counter()
        for _, stage_id in entries:
            missing.update(reasons[stage_id, None])
        if note := _usage_note(usage, missing):
            text += f" ({note})"
        if usage.get("credits") is not None:
            text += f", {usage['credits']} credits"
        parts.append(text)
    return f"<p>{escape(' · '.join(parts))}</p>" if parts else ""


def _question_usage(record):
    recall, answer = (record.get(name) or {} for name in ("recall", "answers"))
    return {name: [(row[prefix + "usage"], row.get(prefix + "stage_id")) for row in rows
                   if isinstance(row.get(prefix + "usage"), dict)]
            for name, rows, prefix in (("recall", [recall], ""), ("native", [recall], "native_"),
                                       ("reader", [answer], ""), ("judge", judge_results(record.get("judgements")), ""))}


def _missing_usage(path):
    counts = defaultdict(Counter)
    if not path.is_file():
        return counts
    trace = read_trace(path)
    superseded = {request.fields.get("retry_of") for request in trace.requests.values()}
    for request in trace.requests.values():
        end = request.end or {}
        stage_id = request.fields.get("stage_id")
        stage = trace.stages.get(stage_id)
        if stage is None:
            continue
        kind = stage.fields.get("kind") or ""
        if request.key in superseded and (kind == "answer" or kind.startswith("judge_")):
            continue  # these meters count the logical SDK invocation
        if end.get("timed_out") is True:
            if isinstance(end.get("usage"), dict):
                continue
            reason = TIMEOUT_WHY
        elif end.get("decode_error"):
            reason = "响应无法解析用量"
        elif not end or (end.get("error_class") and not isinstance(end.get("usage"), dict)):
            reason = "请求失败，未返回用量"
        else:
            continue
        counts[stage_id, None][reason] += 1
        if kind == "build":
            phase = trace.stages.get(request.fields.get("phase_id"))
            counts[stage_id, (phase.fields.get("phase") if phase else None) or "write"][reason] += 1
    return counts


def _report_usage(directory, records, reasons):
    question_usage = {name: [] for name in ("method", "reader", "judge")}
    missing = defaultdict(Counter)
    for record in records:
        entries = _question_usage(record)
        for name, usages in entries.items():
            for _, stage_id in usages:
                missing[name].update(reasons[stage_id, None])
        if entries["recall"]:
            for value, stage_id in entries["recall"] + entries["native"]:
                question_usage["method"].append(value)
                missing["method_mean"].update(reasons[stage_id, None])
        question_usage["reader"].extend(value for value, _ in entries["reader"])
        judges = entries["judge"]
        if len(judges) == len(judge_results(record.get("judgements"))):
            question_usage["judge"].extend(value for value, _ in judges)
            for _, stage_id in judges:
                missing["judge_mean"].update(reasons[stage_id, None])
    ingest = directory / "ingest.jsonl"
    if reasons and ingest.is_file():
        for row in read_jsonl(ingest)[0]:
            for attempt in [*row.get("previous_attempts", []), row]:
                stage_id = attempt.get("stage_id")
                if attempt.get("cached"):
                    missing["restore"].update(reasons[stage_id, None])
                else:
                    for phase in ("write", "settle"):
                        missing[phase].update(reasons[stage_id, phase])
    missing["reader_mean"] = missing["reader"]
    return {name: add_usage(*usages) for name, usages in question_usage.items()}, missing


def _fixed(value):
    return "N/A" if value is None else f"{value:.4f}"


def _table(headers, rows):
    return ("<table><tr>" + "".join(f"<th>{escape(h)}</th>" for h in headers) + "</tr>"
            + "".join("<tr>" + "".join(f"<td>{escape(str(c))}</td>" for c in row) + "</tr>" for row in rows) + "</table>")


def _event_summary_section(directory, manifest, summary):
    """Event summarization runs have their own section (docs/spec-es1-event-summary.md)."""
    counts, factscore, rouge = summary["counts"], summary["factscore"], summary["rouge"]
    failed = counts["recall_failed"] + counts["generation_failed"] + counts["scoring_failed"]
    parts = [f"<section><h2>{escape(manifest['benchmark'])} event summary / {escape(manifest['method'])}</h2>",
             f"<p>Window: {escape(manifest['window'])} · Generation: {escape(manifest['generation'])} · "
             f"Units (conversation × person × window): {summary['units']}</p>"]
    if not summary["complete"]:
        parts.append(f"<p><strong>INCOMPLETE: {failed} failed and {counts['skipped']} skipped of {summary['units']} units. "
                     "See below how they enter the scores.</strong></p>")
    parts.append(_table(
        ["Units", "Recall failed", "Generation failed", "Scoring failed",
         "of these: reference unreadable", "Skipped", "Empty on both sides",
         "Empty reference only", "Empty summary only"],
        [[summary["units"], *(counts[name] for name in ("recall_failed", "generation_failed", "scoring_failed",
                                                        "reference_unreadable", "skipped",
                                                        "empty_both", "empty_reference", "empty_prediction"))]]))
    macro, micro = factscore["macro"], factscore["micro"]
    parts.append("<h3>Atomic facts</h3>" + _table(["", "Precision", "Recall", "F1"], [
        ["Macro: mean over units (main score)", *(_fixed(macro[n]) for n in ("precision", "recall", "f1"))],
        [f"Micro: pooled facts of {micro['units']} units" + ("" if micro["complete"] else " (INCOMPLETE)"),
         *(_fixed(micro[n]) for n in ("precision", "recall", "f1"))]]))
    parts.append(f"<h3>ROUGE</h3><p>rouge 1.0.1 defaults, mean over {rouge['n']} units with a reference.</p>"
                 + _table(["", "F (main)", "Precision", "Recall"], [
                     [name.upper(), *(_fixed(rouge[name][s]) for s in "fpr")] for name in ("rouge-1", "rouge-2", "rouge-l")]))
    parts.append("<h3>How problems enter the scores</h3><ul>" + "".join(f"<li>{escape(line)}</li>" for line in (
        "Recall or generation failed: macro P, R and F1 count as zero, micro leaves the unit out, ROUGE counts as zero "
        "(left out when the reference is empty or unreadable).",
        "Scoring failed: macro P, R and F1 count as zero, micro leaves the unit out, ROUGE is kept because it needs no judge.",
        "Reference unreadable: a failure as above, but there is no ROUGE and the unit is left out of its mean.",
        "Skipped: left out of macro and micro, and there is no ROUGE.")) + "</ul>")
    parts.append("<h3>By conversation (macro)</h3>" + _table(
        ["Conversation", "Precision", "Recall", "F1", "ROUGE-1", "ROUGE-2", "ROUGE-L"],
        [[name, *(_fixed(v["factscore"]["macro"][n]) for n in ("precision", "recall", "f1")),
          *(_fixed(v["rouge"][n]["f"]) for n in ("rouge-1", "rouge-2", "rouge-l"))]
         for name, v in summary["by_conversation"].items()]))
    parts.append("<h3>Differences from the paper and limitations</h3><ul>"
                 + "".join(f"<li>{escape(note)}</li>" for note in summary["notes"]) + "</ul>")
    parts.append("<p>In the cost tables below, reader is summary generation, judge is scoring, and a question is a unit.</p>")
    parts.append(_latency_table(summary.get("telemetry")))
    parts.append("<h3>Units, evidence, summaries and full judge calls</h3>")
    rows = {}
    for stage in ("recall", "summaries", "judgements"):
        for line in (directory / f"{stage}.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            rows.setdefault(row["question_id"], {})[stage] = row
    for qid, record in rows.items():
        parts.append(f"<details><summary>{escape(qid)}</summary>{_pre(record)}</details>")
    parts.append(f"<details><summary>Manifest</summary>{_pre(manifest)}</details></section>")
    return "\n".join(parts)


def _judge_votes(manifest):
    """Judge calls per question of a LoCoMo run; three where the manifest is from before it was recorded."""
    return manifest.get("judge_votes", 3)


def generate(directories, output, *, compare=False):
    if compare:
        return generate_compare(directories, output)
    sections = []
    for directory in directories:
        directory = Path(directory)
        manifest = _read(directory / "manifest.json")
        summary = _read(directory / "summary.json")
        if manifest.get("task") == "event_summary":
            sections.append(_event_summary_section(directory, manifest, summary))
            continue
        label = escape(f"{manifest['benchmark']} / {manifest['method']} / {manifest['variant']}")
        rows = {}
        for stage in ("recall", "answers", "judgements"):
            for line in (directory / f"{stage}.jsonl").read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                rows.setdefault(row["question_id"], {})[stage] = row
        section = [f"<section><h2>{label}</h2>",
                   f"<p>Questions: {summary['questions']} · Failed: {summary['failed']['total']} · Skipped: {summary['skipped']}</p>",
                   "<table><tr><th>Primary</th><th>LLM comparison (secondary)</th><th>Native</th></tr>",
                   f"<tr><td>{_score(summary['primary'])}</td><td>{_score(summary['secondary'])}</td><td>{_score(summary.get('native'))}</td></tr></table>",
                   *([f"<p>LLM comparison: {escape(str(_judge_votes(manifest)))} judge call(s) per question</p>"]
                     if manifest["benchmark"] == "locomo" else []),
                   "<h3>Scores by category</h3><table><tr><th>Category</th><th>Questions</th><th>Failed</th><th>Skipped</th><th>Primary</th><th>LLM comparison</th><th>Native</th></tr>"]
        categories = sorted({r["recall"]["category"] for r in rows.values() if "recall" in r})
        for category in categories:
            cells = []
            records = [r for r in rows.values() if any(s["category"] == category for s in r.values())]
            failed = sum(any(s["status"] == "failed" or s.get("native_status") == "failed" for s in r.values()) for r in records)
            skipped = sum(any(s["status"] == "skipped" for s in r.values()) for r in records)
            cells.extend(map(str, (len(records), failed, skipped)))
            for field in ("primary", "secondary", "native"):
                value = (summary.get(field) or {}).get("by_category", {}).get(category)
                cells.append("N/A" if value is None else f"{value:.4f}")
            section.append("<tr><td>" + escape(category) + "</td>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
        section.append("</table>")
        reasons = _missing_usage(directory / "trace.jsonl")
        totals, missing = _report_usage(directory, rows.values(), reasons)
        section.append(_latency_table(summary.get("telemetry"), totals, missing))
        section.append("<h3>Questions, evidence, prompts and full judge calls</h3>")
        for qid, record in rows.items():
            section.append(f"<details><summary>{escape(qid)}</summary>"
                           f"{_question_telemetry(record, reasons)}{_pre(record)}</details>")
        section.append(f"<details><summary>Manifest</summary>{_pre(manifest)}</details></section>")
        sections.append("\n".join(section))
    html = ('<!doctype html><html lang="en"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>Memory benchmark report</title><style>'
            'body{font:16px system-ui,sans-serif;max-width:1100px;margin:3rem auto;padding:0 1rem;color:#182c35}'
            'table{border-collapse:collapse;width:100%;margin:1rem 0}td,th{border:1px solid #ccd7dd;padding:.6rem;text-align:left}'
            'section{margin:3rem 0}details{padding:.7rem;border-bottom:1px solid #ccd7dd}'
            'pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f2f5f7;padding:1rem}'
            '</style><body><h1>Memory benchmark report</h1>' + '\n'.join(sections) + '</body></html>')
    atomic_text(output, html)


def generate_compare(directories, output):
    runs = [(str(directory), _read(Path(directory) / "manifest.json"),
             _read(Path(directory) / "summary.json")) for directory in directories]
    if len({manifest.get("task") for _, manifest, _ in runs}) > 1:
        raise ValueError("Question answering and event summary runs cannot be compared with each other")
    warnings = []
    reference = runs[0][1]
    if reference.get("task") == "event_summary":
        for directory, manifest, summary in runs:
            if not summary["complete"]:
                warnings.append(f"{directory}: INCOMPLETE result, {json.dumps(summary['counts'])}")
            for field in ("window", "generation", "prompt_version"):
                if manifest[field] != reference[field]:
                    warnings.append(f"{directory}: {field} {manifest[field]} differs from {reference[field]}")
            if manifest["window"] != "all":
                warnings.extend(f"{directory}: {note}" for note in summary["notes"] if "outside the window" in note)
            for role in ("reader", "judge"):
                if manifest["roles"][role] != reference["roles"][role]:
                    warnings.append(f"{directory}: {role} model settings differ")
    for directory, manifest, _ in runs[1:]:
        if manifest.get("benchmark") != reference.get("benchmark"):
            warnings.append(f"{directory}: benchmark {manifest.get('benchmark')} differs from {reference.get('benchmark')}")
        elif (manifest.get("benchmark") == "locomo" and reference.get("task") != "event_summary"
              and _judge_votes(manifest) != _judge_votes(reference)):
            warnings.append(f"{directory}: LoCoMo LLM judge votes {_judge_votes(manifest)} differs from "
                            f"{_judge_votes(reference)}")
        for field in ("data_hashes", "dataset_version", "data_version"):
            left, right = reference.get(field), manifest.get(field)
            if field == "data_hashes":
                left, right = sorted((left or {}).values()), sorted((right or {}).values())
            if left != right:
                warnings.append(f"{directory}: dataset {field} differs: {left} / {right}")
        left, right = set(reference.get("question_ids") or []), set(manifest.get("question_ids") or [])
        if left != right:
            warnings.append(f"{directory}: question IDs differ; only in first: {sorted(left - right)}; "
                            f"only in this run: {sorted(right - left)}")
    headers = ["Method", "Primary score", "USD / question (planned)", "Cold build USD / history",
               "Build USD / 1k raw tokens", "maintenance_ratio", "Unit seconds p50", "Unit seconds p95",
               "Recall seconds p50", "Recall seconds p95", "Settle / build", "complete", "Credits"]
    parts = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>Memory benchmark comparison</title>',
             '<style>body{font:16px system-ui;margin:2rem}table{border-collapse:collapse}th,td{padding:.6rem;'
             'border:1px solid #ccc}th{cursor:pointer}.warning{border:3px solid #b20;padding:1rem;color:#910}</style>',
             '<body><h1>Memory benchmark comparison</h1>']
    if warnings:
        parts.append('<div class="warning"><strong>Warning: runs may not be comparable.</strong><ul>' +
                     ''.join(f'<li>{escape(warning)}</li>' for warning in warnings) + '</ul></div>')
    parts.append('<p>Click a column to sort. USD amounts are lower bounds when marked ≥; '
                 'judge is excluded from per-question method cost.</p><table id="comparison"><thead><tr>')
    parts.extend(f'<th scope="col" tabindex="0">{escape(header)}</th>' for header in headers)
    parts.append('</tr></thead><tbody>')
    for directory, manifest, summary in sorted(runs, key=lambda run: method_names.rank(run[1].get("method"))):
        telemetry = summary.get("telemetry") or {}
        breakdown = telemetry.get("cost_breakdown") or {}
        per_question = (breakdown.get("per_question") or {}).get("planned") or {}
        units = breakdown.get("per_unit_seconds") or {}
        recall = (telemetry.get("per_question") or {}).get("recall_seconds") or {}
        cold = telemetry.get("cold_build") or {}
        cost = telemetry.get("cost_usd")
        complete = cost.get("complete") if isinstance(cost, dict) else None
        cold_cost = cold.get("cost_usd") or {}
        cold_complete = cold_cost.get("complete")
        cold_usage = cold.get("usage")
        cold_unknown = isinstance(cold_usage, dict) and cold_usage.get("calls") is None and not cold_usage.get("by_model")
        build_seconds = sum((cold.get(name) or {}).get("seconds") or 0 for name in ("write", "settle"))
        settle_ratio = ((cold["settle"].get("seconds") or 0) / build_seconds
                        if cold.get("settle") is not None and build_seconds else None)
        values = [method_names.display(manifest.get("method", directory)), (summary.get("primary") or {}).get("overall"),
                  per_question.get("total_usd"), breakdown.get("per_history_usd"),
                  breakdown.get("per_1k_raw_tokens_usd"), breakdown.get("maintenance_ratio"),
                  units.get("p50"), units.get("p95"), recall.get("median"), recall.get("p95"),
                  settle_ratio, complete, telemetry.get("credits")]
        parts.append('<tr>')
        for index, value in enumerate(values):
            if index in (3, 4) and cold_unknown:
                value = None
            text = "—" if value is None else (f"{value:.8g}" if type(value) in (float, int) else str(value))
            cell_complete = (cold_complete if index in (3, 4)
                             else per_question.get("complete", complete) if index == 2 else complete)
            if index in (2, 3, 4) and value is not None and cell_complete is False:
                text = "≥" + text
            if index == 1 and summary.get("complete") is False:  # event summary runs only
                text += " (INCOMPLETE)"
            sort = "" if value is None else str(value)
            parts.append(f'<td data-sort="{escape(sort, quote=True)}">{escape(text)}</td>')
        parts.append('</tr>')
    parts.append("""</tbody></table><script>
const table = document.getElementById('comparison');
table.querySelectorAll('th').forEach((th, col) => {
  const sort = () => {
    const direction = th.dataset.direction === 'asc' ? -1 : 1;
    th.dataset.direction = direction === 1 ? 'asc' : 'desc';
    const rows = Array.from(table.tBodies[0].rows);
    rows.sort((a, b) => {
      const x = a.cells[col].dataset.sort, y = b.cells[col].dataset.sort;
      if (x === '' || y === '') return x === y ? 0 : x === '' ? 1 : -1;
      return direction * (Number.isFinite(Number(x)) && Number.isFinite(Number(y))
        ? Number(x) - Number(y) : x.localeCompare(y));
    });
    rows.forEach(row => table.tBodies[0].appendChild(row));
  };
  th.addEventListener('click', sort);
  th.addEventListener('keydown', event => { if (event.key === 'Enter') sort(); });
});
</script></body></html>""")
    atomic_text(output, ''.join(parts))
