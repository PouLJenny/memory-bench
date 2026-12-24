"""LoCoMo event summarization: generate every summary from the conversation, then score. Separate from QA runs.

Contract: docs/spec-es1-event-summary.md. The reference (`event_summary`) is loaded by the scoring module only after
all generation is finished and the memory method is closed.
"""

from contextlib import ExitStack, contextmanager
from datetime import date
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import time
import uuid

from . import telemetry
from .benchmarks import locomo
from .dates import parse_time
from .llm import build_role_client, load_config
from .methods.fullctx import ContextTooLong, FullContextMethod
from .methods.worker import SubprocessMethod
from .prompts import event_summary as prompts
from .runner import (
    DEFAULT_DATA, add_request_timeout_argument, ROOT, _base, _close_method, _method_identity, _now, _ok, _operations, _previous_unattributed,
    _start_method,
)
from .scoring import event_summary as scoring
from .scoring.common import JudgeRecorder
from .storage import Checkpoint, atomic_json, data_identity, digest, run_lock
from .telemetry import check_request_timeout
from .trace import TIMEOUT_WHY, Trace, timeout_totals
from .types import Evidence, Question

TASK = "event_summary"
STAGES = ("recall", "summaries", "judgements")
CONTEXT_TOKENS = 120000  # as fullctx: estimated at characters / 4, never truncated
# Published totals (668 events, 544 session-person pairs): the call estimate must not look at event_summary.
EVENTS_PER_SESSION = 668 / 544
FACTS_PER_EVENT = 2  # assumption, for the estimate only

DIFFERENCES = (
    "Scores must not be compared directly with Table 4 of the paper (arXiv 2402.17753).",
    "Data: the public release has 10 conversations with 66.8 reference events each on average; the paper reports 24.2.",
    "Not specified by the paper, chosen here: how time windows are drawn, the generation, fact-splitting and matching "
    "prompts, the in-context example, the judge model, which ROUGE value is reported (F here) and how scores are averaged.",
    "Reader and judge models are the configured ones, not the paper's.",
)
RETRIEVAL_NOTE = ("The paper did not evaluate retrieval for this task. This method is asked once per session date of the "
                  "window, and its retrieved evidence replaces the conversation.")
WINDOW_NOTE = ("Limitation: this method's memory was built from the complete conversation, so it also holds sessions "
               "outside the window, including later ones. Only the prompt asks the reader to ignore them.")


# ---------------------------------------------------------------- units
def _number(session):
    return int(session.id.rsplit("session_", 1)[1])


def _windows(history, window):
    """[(id, sessions)] of one conversation; sessions belong to a window by their conversation date."""
    sessions = history.sessions
    if window == "all":
        return [("all", sessions)] if sessions else []
    if match := re.fullmatch(r"sessions:([1-9]\d*)", window):
        size = int(match.group(1))
        parts = [sessions[i:i + size] for i in range(0, len(sessions), size)]
        return [(f"s{_number(part[0])}-{_number(part[-1])}", part) for part in parts]
    if match := re.fullmatch(r"dates:(\d{4}-\d{2}-\d{2})\.\.(\d{4}-\d{2}-\d{2})", window):
        first, last = (date.fromisoformat(value) for value in match.groups())
        if first > last:
            raise ValueError("--window dates: the start is after the end")
        part = [s for s in sessions if first <= parse_time(s.date).date() <= last]
        return [(f"{first}..{last}", part)] if part else []
    raise ValueError("--window must be all, sessions:N or dates:YYYY-MM-DD..YYYY-MM-DD")


def build_units(histories, window):
    """One unit per conversation, window and speaker."""
    units = []
    for history in histories:
        people = list(dict.fromkeys(m.speaker for s in history.sessions for m in s.messages))
        for window_id, sessions in _windows(history, window):
            described = {"id": window_id, "start": sessions[0].date, "end": sessions[-1].date,
                         "sessions": [_number(s) for s in sessions]}
            for person in people:
                units.append(Question(
                    f"locomo-events-{history.id}-{person}-{window_id}", "locomo", history.id, history.id,
                    f"Significant life events of {person}, {described['start']} to {described['end']}", None, {},
                    {"person": person, "window": described}))
    return units


def _row(unit, status, **fields):
    return {**_base(unit, status), "history_id": unit.history_id, **unit.reader_extra, **fields}


# ---------------------------------------------------------------- planned calls
def _has_summary_work(stages, unit):
    """Neither generated nor over the context budget (which a resume cannot change)."""
    return (stages["summaries"].get(unit.id) or {}).get("status") not in ("ok", "skipped")


def _needs_recall(stages, unit):
    return _has_summary_work(stages, unit) and not _ok(stages["recall"].get(unit.id))


def _scoring_estimate(stages, unit, sessions):
    """Judge calls left for a unit. The summary's side is counted once it exists; the reference's side is always
    estimated from published averages, never looked up."""
    judgement, summary = (stages[s].get(unit.id) or {} for s in ("judgements", "summaries"))
    if judgement.get("status") == "ok" or summary.get("status") == "skipped":
        return 0
    steps, partial = judgement.get("steps") or {}, judgement.get("partial") or {}
    events = math.ceil(sessions * EVENTS_PER_SESSION)
    generated = summary.get("status") == "ok"
    lines = len(summary["summary"]) if generated else events
    facts = len(steps["prediction_facts"]) if "prediction_facts" in steps else lines * FACTS_PER_EVENT
    items = {"reference_facts": events, "prediction_facts": lines, "precision": facts,
             "recall": events * FACTS_PER_EVENT if lines else 0}
    known = {"prediction_facts": generated, "precision": "prediction_facts" in steps}
    left = 0
    for name in scoring.STEPS:
        if name not in steps:
            batches = math.ceil(items[name] / scoring.BATCH)
            # An unfinished step of estimated size takes at least one more call.
            left += max(batches - len(partial.get(name, [])), 0 if known.get(name) else min(batches, 1))
    return left


def planned_calls(units, stages, generation, full_context):
    """Calls still to be made, without finished recall segments, generation steps and scoring batches."""
    recall = written = judged = 0
    for unit in units:
        sessions = len(unit.reader_extra["window"]["sessions"])
        if _needs_recall(stages, unit) and not full_context:
            recall += sessions - len((stages["recall"].get(unit.id) or {}).get("segments") or [])
        if _has_summary_work(stages, unit):
            steps = (stages["summaries"].get(unit.id) or {}).get("steps") or []
            written += (sessions if generation == "incremental" else 1) - len(steps)
        judged += _scoring_estimate(stages, unit, sessions)
    return {"units": len(units), "recall": recall, "generation": written, "scoring_estimate": judged}


def _print_plan(plan, histories):
    print(f"Event summary: {plan['units']} units in {histories} conversations. Calls still to be made:\n"
          f"  memory recall:       {plan['recall']}\n"
          f"  generation (reader): {plan['generation']}\n"
          f"  scoring (judge):     about {plan['scoring_estimate']}\n"
          "  The scoring number is an estimate, not a limit: it assumes the published average number of events and "
          "leaves out\n  repeated questions after invalid replies and savings from cached reference facts.\n"
          "  Calls a memory method makes itself (ingest, recall) are not included.", flush=True)


# ---------------------------------------------------------------- stages
@contextmanager
def _accounted(client, target, previous):
    """Add time and usage of the block to `target`, on top of earlier unfinished attempts. Yields a function that
    brings `target` up to date before the block ends."""
    previous = previous or {}
    start = time.monotonic()
    earlier = (previous.get("timing") or {}).get("seconds") or 0
    with client.metered() as usage:
        def book():
            target["timing"] = telemetry.timing(earlier + time.monotonic() - start)
            target["usage"] = telemetry.add_usage(previous.get("usage"), usage)

        try:
            yield book
        finally:
            book()


def _recall(unit, stage, method, sessions, operation, prepare):
    """One segment per session. Finished segments survive a failure or an interruption."""
    old = stage.get(unit.id) or {}
    segments = list(old.get("segments") or [])
    row = _row(unit, "failed", phase="ingest", error="interrupted", segments=segments)
    measured = None
    try:
        prepare(unit.history_id)
        row["phase"] = "recall"
        with operation(f"recall:{unit.id}") as measured:
            for session in sessions[len(segments):]:
                question = Question(f"{unit.id}-{_number(session)}", "locomo", unit.history_id, unit.category,
                                    prompts.recall_question(unit.reader_extra["person"], session.date), None, {})
                if isinstance(method, FullContextMethod):
                    evidence = method.recall_session(question, session.id)
                else:
                    evidence = method.recall(question)
                if not isinstance(evidence, Evidence):
                    raise TypeError("recall must return Evidence")
                segments.append({"session": _number(session), "date": session.date, "query": question.text,
                                 "evidence": evidence.to_dict()})
        row.update(status="ok")
        del row["phase"], row["error"]
    except Exception as error:
        row.update(error=str(error))
    finally:
        if measured is not None and measured.timing is not None:
            earlier = (old.get("timing") or {}).get("seconds") or 0
            row["timing"] = telemetry.timing(earlier + measured.timing["seconds"])
            row["usage"] = telemetry.add_usage(old.get("usage"), measured.usage)
        elif "usage" in old:
            row.update(timing=old["timing"], usage=old["usage"])
        stage.put(row)
    return row


def _generate(unit, stage, segments, reader, generation, budget):
    old = stage.get(unit.id) or {}
    person, window = unit.reader_extra["person"], unit.reader_extra["window"]
    texts = [segment["evidence"]["text"] for segment in segments]
    groups = [[text] for text in texts] if generation == "incremental" else [texts]
    steps = list(old.get("steps") or [])
    row = _row(unit, "failed", error="interrupted", steps=steps, summary=None)
    try:
        with _accounted(reader, row, old):
            for group in groups[len(steps):]:
                previous = (steps[-1]["summary"] if steps else []) if generation == "incremental" else None
                prompt = prompts.generation_prompt(person, window, group, previous)
                if len(prompt) / 4 > budget:
                    raise ContextTooLong(f"Full prompt estimates {len(prompt) / 4} tokens; budget {budget}")
                raw = reader.invoke(prompt)
                if not isinstance(raw, str):
                    raise TypeError("Reader response must be a string")
                steps.append({"prompt": prompt, "raw": raw, "summary": prompts.decode_summary(raw)})
        row.update(status="ok", summary=steps[-1]["summary"])
        del row["error"]
    except ContextTooLong as error:
        row.update(status="skipped", error=str(error))
    except Exception as error:
        row.update(error=str(error))
    finally:
        stage.put(row)
    return row


def _score(unit, stage, prediction, references, judge, cache_dir, judge_identity):
    """Finished steps stay in `steps`, checked batches of the current step in `partial`. The row is written after
    every batch, so that neither a failure nor a killed process repeats a paid call."""
    old = stage.get(unit.id) or {}
    old_primary = old.get("primary") or {}
    steps, partial = dict(old.get("steps") or {}), dict(old.get("partial") or {})
    recorder = JudgeRecorder(judge)
    primary = {**scoring.ZERO, "error": "interrupted"}
    row = _row(unit, "failed", error="interrupted", primary=primary, rouge=None, prediction=prediction,
               reference=None, steps=steps, partial=partial, reference_facts_cached=old.get("reference_facts_cached", False))

    def save():
        primary["judge_calls"] = [*old_primary.get("judge_calls", []), *recorder.calls]
        stage.put(row)

    try:
        with _accounted(judge, primary, old_primary) as book:
            def save_batch():
                book()
                save()

            events = scoring.reference_events(references, unit)
            row["reference"] = [event["text"] for event in events]
            row["rouge"] = scoring.rouge(prediction, row["reference"])
            for name in scoring.STEPS:
                if name not in steps:
                    before = len(recorder.calls)
                    steps[name] = scoring.run_step(name, steps, recorder, prediction, events, cache_dir, judge_identity,
                                                   partial.setdefault(name, []), save_batch)
                    del partial[name]
                    if name == "reference_facts":
                        row["reference_facts_cached"] = bool(events) and len(recorder.calls) == before
        primary.update(scoring.result(steps))
        row["status"] = "ok"
        del row["error"], row["partial"], primary["error"]
    except Exception as error:
        row["error"] = primary["error"] = str(error)
    finally:
        save()


def _blocked(unit, stage, status, error, references):
    """Units without a summary: skipped ones are left out of all scores, failed ones score zero. There is no ROUGE
    without a readable, non-empty reference."""
    if status == "skipped":
        stage.put(_row(unit, "skipped", error=error, primary=None, rouge=None))
        return
    try:
        reference = [event["text"] for event in scoring.reference_events(references, unit)]
    except ValueError:
        reference = None
    stage.put(_row(unit, "blocked", error=error, primary={**scoring.ZERO, "judge_calls": [], "error": error},
                   rouge=scoring.rouge([], reference), reference=reference))


# ---------------------------------------------------------------- summary
def notes(manifest, full_context):
    result = list(DIFFERENCES)
    if not full_context:
        result.append(RETRIEVAL_NOTE)
        if manifest["window"] != "all":
            result.append(WINDOW_NOTE)
    return result


def summarize(units, stages):
    rows = [stages["judgements"].get(u.id) for u in units]

    def status(stage, value):
        return sum((stages[stage].get(u.id) or {}).get("status") == value for u in units)

    facts = [row["primary"]["counts"] for row in rows if row["primary"] and row["primary"]["counts"]]
    empty = [(not c["prediction_facts"], not c["reference_facts"]) for c in facts]
    counts = {
        "recall_failed": status("recall", "failed"), "generation_failed": status("summaries", "failed"),
        "scoring_failed": status("judgements", "failed"),
        # Among the failed units: their event_summary is missing or malformed.
        "reference_unreadable": sum(row["status"] in ("failed", "blocked") and row["reference"] is None for row in rows),
        "skipped": status("judgements", "skipped"),
        "empty_both": empty.count((True, True)), "empty_reference": empty.count((False, True)),
        "empty_prediction": empty.count((True, False)),
    }
    factscore, rouge = scoring.aggregate(rows)
    by_conversation = {}
    for name in dict.fromkeys(u.category for u in units):
        part, overlap = scoring.aggregate([row for row in rows if row["category"] == name])
        by_conversation[name] = {"factscore": part, "rouge": overlap}
    return {
        "task": TASK, "units": len(units), "complete": all(_ok(row) for row in rows), "counts": counts,
        "primary": {"overall": factscore["macro"]["f1"],
                    "by_category": {n: v["factscore"]["macro"]["f1"] for n, v in by_conversation.items()}},
        "factscore": factscore, "rouge": rouge, "by_conversation": by_conversation,
        "reference_facts_cached": sum(bool(row.get("reference_facts_cached")) for row in rows),
    }


# ---------------------------------------------------------------- run
def _select(histories, wanted):
    if wanted is None:
        return histories
    known = [h.id for h in histories]
    if unknown := [name for name in wanted if name not in known]:
        raise ValueError(f"Unknown conversations: {', '.join(unknown)}. Available: {', '.join(known)}")
    return [h for h in histories if h.id in wanted]


def _close_own(method):
    """An in-process method created here is closed here (workers are closed with their process)."""
    close = getattr(method, "close", None)
    if not isinstance(method, SubprocessMethod) and callable(close):
        close()


RESUME_KEYS = ("task", "benchmark", "method", "method_entry", "window", "generation", "conversations", "question_ids",
               "prompt_version", "method_config_hash", "llm_config_hash", "roles", "data_hashes")


def _run(args, clients, method):
    with run_lock(args.cache_dir), ExitStack() as cleanup:
        config = load_config(args.llm_config)
        entry, method_config, method_env, method_entry, method_identity = _method_identity(args, config, method)
        roles = {name: build_role_client(name, config, client=(clients or {}).get(name),
                                         request_timeout=args.request_timeout_seconds) for name in config}
        for client in roles.values():
            client.prices = args.prices
        if "reader" not in roles or "judge" not in roles:
            raise ValueError("reader and judge roles are required")
        data_path = Path(args.data or DEFAULT_DATA["locomo"]).expanduser().resolve()
        # The loader's questions carry QA gold: drop them here.
        histories = _select(locomo.load(data_path)[0], args.conversations)
        units = build_units(histories, args.window)
        if not units:
            raise ValueError(f"No session falls into --window {args.window}")
        out = Path(args.out)
        manifest_path = out / "manifest.json"
        old = None
        if args.resume:
            if not manifest_path.is_file():
                raise ValueError("Cannot resume without manifest.json")
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            if old.get("task") != TASK:
                raise ValueError("Incompatible resume manifest: task")
        elif manifest_path.exists() or any((out / f"{s}.jsonl").exists() for s in (*STAGES, "answers")):
            raise ValueError("Output already contains a run; use --resume or a fresh directory")

        # Known without creating the method, which may be costly and is not always needed.
        if entry is None:
            full_context = isinstance(method, FullContextMethod)
            budget = method.config["max_context_tokens"] if full_context else CONTEXT_TOKENS
        else:
            full_context = entry["module"] == FullContextMethod.__module__ and "python" not in entry
            budget = FullContextMethod(method_config).config["max_context_tokens"] if full_context else CONTEXT_TOKENS
        manifest = {
            "task": TASK, "benchmark": "locomo", "method": method.name if entry is None else args.method,
            "method_entry": method_entry, "variant": "original", "window": args.window, "generation": args.generation,
            "conversations": [h.id for h in histories], "question_ids": [u.id for u in units],
            "prompt_version": prompts.VERSION,
            "method_config_hash": method_identity[1] if method_identity else digest(getattr(method, "config", {})),
            "llm_config_hash": digest(config),
            "roles": {r: {k: getattr(client, k) for k in ("model", "temperature", "reasoning_effort")}
                      for r, client in roles.items()},
            "data_hashes": {str(data_path): hashlib.sha256(data_path.read_bytes()).hexdigest()},
            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "started_at": _now(), "ended_at": None, "prices": args.prices.manifest(),
            "request_timeout_seconds": args.request_timeout_seconds,  # not in RESUME_KEYS: a resume may change it
        }
        if old is not None:
            for key in RESUME_KEYS:
                same = data_identity if key == "data_hashes" else (lambda value: value)
                if same(old.get(key)) != same(manifest[key]):
                    raise ValueError(f"Incompatible resume manifest: {key}")
            manifest["started_at"] = old["started_at"]
        out.mkdir(parents=True, exist_ok=True)
        # The requests alone are traced (no stages): what a timeout cost, and what it left out, is read from it.
        # It goes to its own file, and no run id enters the manifest: event-summary keeps its files and manifest as before.
        trace = cleanup.enter_context(Trace())
        trace.attach(out / "request-trace.jsonl", run_id=uuid.uuid4().hex, resumed=args.resume,
                     commit=manifest["commit"], code_hashes={})
        for client in roles.values():
            client.trace = trace
        previous_unattributed = _previous_unattributed(out) if args.resume else None
        stages = {s: Checkpoint(out / f"{s}.jsonl") for s in STAGES}
        ingest_log = Checkpoint(out / "ingest.jsonl", key="history_id")
        expected = {u.id for u in units}
        if any(qid not in expected for stage in stages.values() for qid in stage.rows):
            raise ValueError("Checkpoint does not match the unit set")
        plan = planned_calls(units, stages, args.generation, full_context)
        manifest["planned_calls"] = plan if old is None else old["planned_calls"]
        atomic_json(manifest_path, manifest)
        _print_plan(plan, len({u.history_id for u in units}))

        by_history = {h.id: h for h in histories}
        collector = None
        method_cleanup = cleanup.enter_context(ExitStack())
        try:
            try:
                if any(_needs_recall(stages, unit) for unit in units):
                    if entry is not None:
                        method, collector = _start_method(args, entry, method_config, method_env, method_cleanup, trace)
                    operation, prepare = _operations(args, method, collector, by_history, ingest_log, method_identity)
                for unit in units:
                    if not _has_summary_work(stages, unit):
                        continue
                    recall = stages["recall"].get(unit.id)
                    if not _ok(recall):
                        wanted = set(unit.reader_extra["window"]["sessions"])
                        sessions = [s for s in by_history[unit.history_id].sessions if _number(s) in wanted]
                        recall = _recall(unit, stages["recall"], method, sessions, operation, prepare)
                    if _ok(recall):
                        _generate(unit, stages["summaries"], recall["segments"], roles["reader"], args.generation, budget)
                    else:
                        stages["summaries"].put(_row(unit, "blocked", error=recall["error"], summary=None))
            finally:
                try:
                    _close_method(method, collector, ingest_log, method_cleanup, stages["recall"])
                finally:
                    if entry is not None:
                        _close_own(method)

            # Everything that can see a prompt is finished: only now is the reference read.
            references = scoring.load_references(data_path)
            judge_identity = {k: v for k, v in config["judge"].items()
                              if k not in ("api_key", "api_key_env", "organization", "timeout")}
            for unit in units:
                summary = stages["summaries"].get(unit.id)
                if not _ok(summary):
                    _blocked(unit, stages["judgements"], summary["status"], summary["error"], references)
                elif not _ok(stages["judgements"].get(unit.id)):
                    _score(unit, stages["judgements"], summary["summary"], references, roles["judge"],
                           args.cache_dir, judge_identity)
        finally:
            manifest["ended_at"] = _now()
            atomic_json(manifest_path, manifest)
        unattributed = telemetry.add_usage(
            previous_unattributed, collector.unattributed if collector is not None else telemetry.empty_usage())
        summary = {**summarize(units, stages), "notes": notes(manifest, full_context)}
        # Generation is booked as reader, scoring as judge, the memory method as method.
        summary["telemetry"] = telemetry.summarize(
            units, {"recall": stages["recall"], "answers": stages["summaries"], "judgements": stages["judgements"]},
            list(ingest_log.rows.values()), unattributed, args.prices)
        trace.check_written()
        timeouts = timeout_totals(out / "request-trace.jsonl")  # every launch of the run
        summary["telemetry"]["request_timeouts"] = {
            **timeouts, "note": f"{timeouts['without_usage']} 次超时请求未计入 token（{TIMEOUT_WHY}）"
            if timeouts["without_usage"] else None}
        atomic_json(out / "summary.json", summary)
        _print_result(summary, out)
    return 0


def _print_result(summary, out):
    def show(value):
        return "N/A" if value is None else f"{value:.4f}"

    macro, counts = summary["factscore"]["macro"], summary["counts"]
    state = "complete" if summary["complete"] else "INCOMPLETE: failed units count as zero here, skipped units are left out"
    print(f"Macro P {show(macro['precision'])}  R {show(macro['recall'])}  F1 {show(macro['f1'])} ({state})\n"
          + ", ".join(f"{name.replace('_', ' ')} {value}" for name, value in counts.items()) + f"\n{out / 'summary.json'}")


# ---------------------------------------------------------------- command line
def add_parser(commands):
    parser = commands.add_parser(
        "event-summary", help="LoCoMo event summarization (separate from `run`)",
        description="Generate per-person event summaries from LoCoMo conversations and score them against event_summary "
                    "with atomic-fact precision/recall/F1 and ROUGE-1/2/L.")
    parser.add_argument("--method", default="fullctx", help="registered memory method (default: fullctx)")
    parser.add_argument("--method_config", type=json.loads, default={})
    parser.add_argument("--llm_config", required=True, help="role file; reader generates, judge scores")
    parser.add_argument("--out", required=True)
    parser.add_argument("--data")
    parser.add_argument("--cache_dir", default=str(Path.home() / ".cache/memory-bench"))
    parser.add_argument("--window", default="all",
                        help="all (default), sessions:N (consecutive, non-overlapping) or "
                             "dates:YYYY-MM-DD..YYYY-MM-DD (inclusive, by conversation date)")
    parser.add_argument("--generation", choices=["incremental", "direct"], default="incremental",
                        help="update the summary session by session (default, as in the paper) or use one call")
    parser.add_argument("--conversations", nargs="+", metavar="ID", help="only these conversations, e.g. conv-26")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prices", help="as for `run`")
    parser.add_argument("--no-default-prices", action="store_true")
    parser.add_argument("--telemetry-timeout-seconds", type=float, default=60, help="as for `run`")
    add_request_timeout_argument(parser)


def main(args, clients, method):
    if not isinstance(args.method_config, dict):
        raise ValueError("method_config must be a JSON object")
    args.prices = telemetry.load_prices(args.prices, no_default=args.no_default_prices)
    if not 0 < args.telemetry_timeout_seconds < float("inf"):
        raise ValueError("telemetry timeout must be a positive finite number of seconds")
    check_request_timeout(args.request_timeout_seconds)
    return _run(args, clients, method)
