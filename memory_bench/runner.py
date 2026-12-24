"""Benchmark orchestration, public-question isolation, and stage-aware resumption."""

import argparse
from contextlib import ExitStack, contextmanager, nullcontext
from datetime import datetime, timezone
import hashlib
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid

from .llm import SDK_MAX_RETRIES, build_role_client, load_config
from .local_models import LocalCalls, LocalLog
from .methods.fullctx import ContextTooLong, FullContextMethod
from .methods.worker import SubprocessMethod
from .source_lookup import MAX_SECONDS as MAX_LOOKUP_SECONDS, SourceLookup
from .storage import Checkpoint, atomic_json, data_identity, digest, ingest_cached, run_lock
from . import environment, intervals, paths, telemetry
from .telemetry import (
    DEFAULT_REQUEST_TIMEOUT, CountingProxy, UsageCollector, check_request_timeout, empty_usage, load_prices, measure_op)
from .trace import (
    SCHEMA as TRACE_SCHEMA, TIMEOUT_WHY, StopRun, Trace, code_hash, origin, timeout_totals)
from .types import Evidence

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = {
    "beam": paths.BEAM_DATA,
    "longmemeval": Path.home() / ".cache/memeval-data/longmemeval/longmemeval_s_cleaned.json",
    "locomo": Path.home() / ".cache/memeval-data/locomo/locomo10.json",
}


def _now():
    return datetime.now(timezone.utc).isoformat()


def _base(question, status):
    return {"question_id": question.id, "category": question.category,
            "question_text": question.text, "status": status}


def _failure(error):
    return {"score": 0.0, "judge_calls": getattr(error, "judge_calls", []), "error": str(error)}


def _ok(row):
    return row is not None and row["status"] == "ok"


def _blocked_judgement(question, status, error, phase):
    result = None if status == "skipped" else {"score": 0.0, "judge_calls": [],
                                               "error": error, "phase": phase}
    secondary = result if question.benchmark == "locomo" and not question.category.startswith("5-") else None
    return {**_base(question, status), "error": error,
            "primary": result, "secondary": secondary, "native": None}


def _judge_primary(scoring, question, answer, judge):
    if question.benchmark == "locomo":
        return scoring.score(question, answer)
    return scoring.score(question, answer, judge)


@contextmanager
def _client_stage(trace, client, kind, question, parent=None):
    """The trace stage of one use of a role client (None without a trace)."""
    if trace is None:
        yield None
        return
    stage = trace.stage(kind, history_id=question.history_id, question_id=question.id, parent=parent).start()
    client.stage = stage
    try:
        yield stage
    except BaseException as error:
        stage.fail(error)
        raise
    finally:
        client.stage = None
        stage.finish()


def _judge(question, answer_row, scoring, judge, previous=None, trace=None, *, votes=1):
    """Every verdict of a question. When the run has to stop in between, the row holds the finished verdicts, is
    marked failed so that --resume completes it, and the caller stores it before it stops."""
    row = {**_base(question, "ok"), "primary": None, "secondary": None, "native": None}
    # Preserve every valid paid verdict before a stop can interrupt the update loop.
    for field in ("primary", "secondary", "native"):
        old = (previous or {}).get(field)
        if old is not None and "error" not in old and old.get("phase") != "answer":
            if field != "native" or (answer_row.get("native_status") != "failed"
                                      and answer_row.get("native_answer") is not None):
                row[field] = old
    errors = []
    for field in ("primary", "secondary", "native"):
        if field == "secondary" and (question.benchmark != "locomo" or question.category.startswith("5-")):
            continue
        if field == "native":
            if answer_row.get("native_status") == "failed":
                row[field] = {"score": 0.0, "judge_calls": [], "phase": "answer", "error": answer_row["native_error"]}
                continue
            if answer_row.get("native_answer") is None:
                continue
        if row[field] is not None:
            continue
        if trace is not None and (reason := trace.stop_reason()):
            errors.append(f"Not judged ({field}): {reason}")
            break
        with _client_stage(trace, judge, f"judge_{field}", question) as stage, _metered(judge) as usage:
            start = time.monotonic()
            try:
                if field == "secondary":
                    result = scoring.llm_judge(question, answer_row["answer"], judge, votes=votes)
                else:
                    answer = answer_row["answer"] if field == "primary" else answer_row["native_answer"]
                    result = _judge_primary(scoring, question, answer, judge)
            except Exception as error:
                errors.append(str(error))
                # A refused call is no verdict: the field stays open.
                result = _failure(error) if not isinstance(error, StopRun) else None
                if stage is not None:
                    stage.fail(error)
            seconds = time.monotonic() - start
            if stage is not None:
                stage.seconds = seconds
        if result is None:
            break
        row[field] = {**result, "timing": telemetry.timing(seconds), "usage": usage}
        if stage is not None:
            row[field]["stage_id"] = stage.id
    if errors:
        row.update(status="failed", error="; ".join(errors))
    return row


def _metered(client):
    """Usage of a role client inside a block (an unknown-usage record for clients that cannot meter)."""
    metered = getattr(client, "metered", None)
    if callable(metered):
        return metered()
    return nullcontext(None)


REQUEST_TIMEOUT_ENV = "MEMORY_BENCH_REQUEST_TIMEOUT_SECONDS"  # the proxy's limit, as the worker's environment tells it


def add_request_timeout_argument(parser):
    parser.add_argument("--request-timeout-seconds", type=float, default=DEFAULT_REQUEST_TIMEOUT,
                        help="stop a model request that gets no data for this long (default: 300). The counting proxy "
                             "answers 504 so that the method retries by its own rules, or breaks a response that had "
                             "begun; unified answer and judge clients use it unless roles.json sets a `timeout`. A "
                             "stream may run for longer as long as data keeps coming. Raise it for calls that "
                             "are silent for long (consolidation, reasoning models without streaming).")


def _proxied_config(method_config, proxy):
    """The worker's copy of the method config: every role's base_url points at the counting proxy."""
    roles = {role: {**settings, "base_url": proxy.base_url(role)}
             for role, settings in method_config.get("llm_roles", {}).items()}
    return {**method_config, "llm_roles": roles}


def _no_proxy_env(env):
    """Make sure the worker reaches the loopback proxy directly, even with HTTP(S)_PROXY set."""
    env = dict(env)
    for name in ("NO_PROXY", "no_proxy"):
        current = env.get(name, os.environ.get(name, ""))
        hosts = [h for h in current.split(",") if h.strip()]
        for host in ("127.0.0.1", "localhost"):
            if host not in [h.strip() for h in hosts]:
                hosts.append(host)
        env[name] = ",".join(hosts)
    return env


def _aggregate(values):
    if not values:
        return {"overall": None, "by_category": {}}
    categories = {}
    for category, value in values:
        categories.setdefault(category, []).append(value)
    return {"overall": sum(v for _, v in values) / len(values),
            "by_category": {c: sum(v) / len(v) for c, v in sorted(categories.items())}}


def summarize(questions, stages):
    failures = {"recall": 0, "answer": 0, "judge": 0, "total": 0}
    failed_ids = set()
    skipped = 0
    values = {field: [] for field in ("primary", "secondary", "native")}
    for q in questions:
        recall, answer, judgement = (stages[s].get(q.id) for s in ("recall", "answers", "judgements"))
        if any(row and row["status"] == "skipped" for row in (recall, answer, judgement)):
            skipped += 1
            continue
        for field, row in (("recall", recall), ("answer", answer), ("judge", judgement)):
            if row and (row["status"] == "failed" or (field == "answer" and row.get("native_status") == "failed")):
                failures[field] += 1
                failed_ids.add(q.id)
        for field in values:
            result = (judgement or {}).get(field)
            if result is not None:
                values[field].append((q.category, result["score"]))
            elif field == "primary":
                values[field].append((q.category, 0.0))
            elif field == "secondary" and q.benchmark == "locomo" and not q.category.startswith("5-"):
                values[field].append((q.category, 0.0))
    failures["total"] = len(failed_ids)
    return {"questions": len(questions), "skipped": skipped, "failed": failures,
            "primary": _aggregate(values["primary"]),
            "secondary": _aggregate(values["secondary"]) if values["secondary"] else None,
            "native": _aggregate(values["native"]) if values["native"] else None}


def _method_entry(name):
    path = Path(os.environ.get("MEMORY_BENCH_METHODS", ROOT / "methods.json")).expanduser()
    entries = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(entries, dict):
        raise ValueError("Method registry must be a JSON object")
    if name not in entries:
        raise ValueError(f"Unknown method: {name}")
    if name in {"", ".", ".."} or Path(name).name != name:
        raise ValueError("Method name must be a single directory name")
    entry = entries[name]
    if not isinstance(entry, dict) or not isinstance(entry.get("module"), str) or not entry["module"]:
        raise ValueError(f"Method {name} must specify a module")
    for field in ("python", "version"):
        if field in entry and (not isinstance(entry[field], str) or (field == "python" and not entry[field])):
            raise ValueError(f"Method {name} {field} must be a string")
    if "python" in entry:  # {data} is where this machine keeps the environments: the real path is what a run records
        entry = {**entry, "python": entry["python"].replace("{data}", str(paths.DATA_ROOT))}
    roles = entry.get("roles", [])
    if not isinstance(roles, list) or any(not isinstance(role, str) or not role for role in roles):
        raise ValueError(f"Method {name} roles must be a list of names")
    for field in ("config", "env"):
        if not isinstance(entry.get(field, {}), dict):
            raise ValueError(f"Method {name} {field} must be an object")
    if "usage_gaps" in entry and not intervals.gaps_valid(entry["usage_gaps"]):
        raise ValueError(f"Method {name} usage_gaps must be a list of distinct "
                         f"{{scope: {'|'.join(intervals.GAP_SCOPES)}, kind: {'|'.join(intervals.GAP_KINDS)}, "
                         f"reason: {'|'.join(intervals.GAP_REASONS)}}}")
    if "upstream" in entry and not intervals.upstream_valid(entry["upstream"]):
        raise ValueError(f"Method {name} upstream must be {{package, commit (40 hex digits), patches (optional)}}")
    grace = entry.get("close_grace_seconds", 120)
    if type(grace) not in (int, float) or not 0 <= grace < float("inf"):
        raise ValueError(f"Method {name} close_grace_seconds must be a non-negative number")
    return entry


def _reject_plaintext_keys(value):
    if isinstance(value, dict):
        for field, setting in value.items():
            if field.lower().endswith("key"):
                raise ValueError("Plaintext keys are forbidden in method LLM roles. Use api_key_env.")
            _reject_plaintext_keys(setting)
    elif isinstance(value, list):
        for setting in value:
            _reject_plaintext_keys(setting)


def _method_role(settings):
    if not isinstance(settings, dict):
        raise ValueError("Method LLM role settings must be an object")
    _reject_plaintext_keys(settings)
    settings = {"api_key_env": "OPENAI_API_KEY", **settings}
    if not isinstance(settings["api_key_env"], str) or not settings["api_key_env"]:
        raise ValueError("api_key_env must name an environment variable")
    return settings


def _method_settings(args, entry, roles):
    config = {**entry.get("config", {}), **args.method_config}
    if "roles" in entry:
        missing = [role for role in entry["roles"] if role not in roles]
        if missing:
            raise ValueError(f"Missing LLM role configuration: {', '.join(missing)}")
        config["llm_roles"] = {role: _method_role(roles[role]) for role in entry["roles"]}
    elif "llm_roles" in config:
        if not isinstance(config["llm_roles"], dict):
            raise ValueError("llm_roles must be an object")
        config["llm_roles"] = {role: _method_role(settings) for role, settings in config["llm_roles"].items()}
    key_envs = {settings["api_key_env"] for settings in config.get("llm_roles", {}).values()}
    env = entry.get("env", {})
    for name, value in env.items():
        normalized = name.upper()
        if (name in key_envs or normalized in {"KEY", "TOKEN", "SECRET"}
                or normalized.endswith(("_KEY", "_TOKEN", "_SECRET"))):
            raise ValueError("Method registry env may only contain non-secret settings")
        if not isinstance(value, str):
            raise ValueError("Method registry env values must be strings")
    config["store_root"] = str(Path(args.cache_dir).expanduser().resolve() / "stores" / args.method)
    return config, env


def _method_identity(args, config, method):
    """Registry entry, effective settings, manifest description and ingest-cache identity of the method."""
    if method is not None:
        return None, None, None, None, None
    entry = _method_entry(args.method)
    method_config, method_env = _method_settings(args, entry, config)
    method_config_hash = digest({k: v for k, v in method_config.items() if k != "store_root"})
    method_entry = {
        "module": entry["module"], "python": entry.get("python"),
        "version": entry.get("version"), "roles": entry.get("roles", []),
    }
    declared = {name: entry[name] for name in ("usage_gaps", "upstream") if name in entry}
    method_entry.update(declared)  # only when declared: the description of an older method stays as it was
    method_identity = (args.method, method_config_hash, entry["module"], entry.get("version"),
                       *([digest(entry["upstream"])] if "upstream" in entry else []))
    return entry, method_config, method_env, method_entry, method_identity


def _start_method(args, entry, method_config, method_env, cleanup, trace=None):
    """Create the method, in-process or as a worker behind the counting proxy: (method, collector)."""
    collector = None
    if "python" in entry:
        worker_config, worker_env = method_config, method_env
        if method_config.get("llm_roles"):
            # Count method-internal LLM usage. Hashes/keys above use the original config.
            collector = UsageCollector(args.prices, wait_timeout=args.telemetry_timeout_seconds, trace=trace)
            upstreams = {role: settings.get("base_url")
                         for role, settings in method_config["llm_roles"].items()}
            proxy = cleanup.enter_context(CountingProxy(collector, upstreams, args.request_timeout_seconds))
            worker_config = _proxied_config(method_config, proxy)
            # Neither the method config nor its hash: a method may keep its own client limits longer than the proxy's.
            worker_env = {**_no_proxy_env(method_env), REQUEST_TIMEOUT_ENV: f"{args.request_timeout_seconds:g}"}
        method = cleanup.enter_context(
            SubprocessMethod(entry["python"], entry["module"], worker_config, env=worker_env,
                             close_grace_seconds=entry.get("close_grace_seconds", 120)))
        if collector is not None:
            # Calls made while the method object is created are not part of any operation.
            collector.starting = trace is not None
            method.wait_ready()
            collector.starting = False
            collector.background = lambda: method.settle_overlap or method.background_requests or method.overlap_hint
    else:
        method = import_module(entry["module"]).create(method_config)
    return method, collector


def _previous_unattributed(out):
    try:
        previous = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        return previous["telemetry"]["totals"]["unattributed"]
    except (OSError, ValueError, KeyError, TypeError):
        return None


# Trace stage kinds of the operations named "<prefix>:<id>" ("ingest" is a build or a restore).
OPERATION_KINDS = {"recall": "recall", "native": "native_answer", "source_lookup": "source_lookup"}


def _operations(args, method, collector, by_history, ingest_log, method_identity, trace=None):
    """`operation(name)` meters a method call; `prepare(history_id)` ingests or restores a history once.
    With a trace, `operation(name, question=...)` is also recorded as a stage; the name's prefix is its kind."""
    ready = {}
    if trace is not None:
        local_log = trace.local_log = LocalLog(trace, method, collector.uncertain if collector is not None else None)
    credits = getattr(method, "credits_balance", None) if collector is None else None
    credits = credits if callable(credits) else None
    if collector is not None:
        default_usage = None
    elif credits is not None or (isinstance(getattr(method, "config", None), dict)
                                 and method.config.get("llm_roles")):
        # Remote credits and in-process SDK calls do not expose token usage.
        def default_usage():
            return {k: v for k, v in telemetry.unknown_usage().items() if k != "credits"}
    else:
        default_usage = empty_usage  # in-process methods without LLM roles make no LLM calls

    def operation(name, measure_credits=True, detail=None, *, question=None, parent=None, stage=None):
        if trace is not None and stage is None:
            stage = trace.stage(OPERATION_KINDS[name.partition(":")[0]], parent=parent,
                                history_id=question.history_id, question_id=question.id)
        measured = measure_op(collector, name, usage_default=default_usage,
                              credits=credits if measure_credits else None, detail=detail, stage=stage)
        return untraced(measured) if stage is None else traced(measured, stage, detail)

    @contextmanager
    def untraced(measured):
        try:
            with measured as m:
                yield m
        finally:
            getattr(method, "take_local_models", list)()  # nobody reads them

    @contextmanager
    def traced(measured, stage, detail):
        """Let the method report requests and local model work into the stage while the operation runs."""
        def request(**fields):
            phase_id, unit_id = detail.trace_ids() if detail is not None else (None, None)
            return trace.request(origin(stage, phase_id=phase_id, unit_id=unit_id), **fields)

        with measured as m, local_log.operation(stage):
            m.stage_id = stage.id
            in_process = not isinstance(method, SubprocessMethod)
            if in_process:
                method._trace_sink = request
            try:
                yield m
            finally:
                if in_process:
                    method._trace_sink = None

    def prepare(history_id):
        if history_id not in ready:
            measured = {}

            @contextmanager
            def measure(cached):
                measured["cached"] = cached
                detail = telemetry.IngestDetail(args.prices, default_usage)
                previous_sink = getattr(method, "_telemetry_sink", None)
                method._telemetry_sink = detail.event
                stage = None
                if trace is not None:
                    stage = trace.stage("restore" if cached else "build", history_id=history_id)
                try:
                    with operation(f"ingest:{history_id}", detail=detail, stage=stage) as m:
                        measured["m"] = m
                        if stage is not None and not cached:
                            m.build = {"build_run_id": trace.run_id, "build_stage_id": stage.id}
                        yield m
                        if stage is not None and cached:
                            built = m.original or {}  # receipts from before the trace do not name their build
                            stage.extra.update({k: built.get(k) for k in ("build_run_id", "build_stage_id")})
                        elif stage is not None:
                            stage.extra["settle_measured"] = detail.instrumented
                finally:
                    method._telemetry_sink = previous_sink

            history = by_history[history_id]
            row = {"history_id": history_id,
                   "raw_tokens": telemetry.history_raw_tokens(history) if trace is None
                   else trace.history(history, telemetry.history_raw_tokens), "units": []}
            try:
                result = ingest_cached(method, by_history[history_id], args.cache_dir,
                                       method_identity=method_identity, measure=measure, guard=trace)
                row.update(status="ok", **result)
                ready[history_id] = None
            except Exception as error:
                ready[history_id] = error
                row.update(status="failed", cached=measured.get("cached"), error=str(error))
                if "m" in measured:
                    row.update(timing=measured["m"].timing, usage=measured["m"].usage)
                    row.update(measured["m"].detail.as_dict())
            if trace is not None and "m" in measured:
                row["stage_id"] = measured["m"].stage_id
            row["settle_overlap"] = bool(getattr(method, "settle_overlap", False))
            old = ingest_log.get(history_id)
            if old is not None:
                row["previous_attempts"] = [*old.get("previous_attempts", []),
                                            {k: v for k, v in old.items() if k != "previous_attempts"}]
            ingest_log.put(row)
        if ready[history_id] is not None:
            raise ready[history_id]

    prepare.opened = lambda history_id: history_id in ready and ready[history_id] is None
    return operation, prepare


def _with_telemetry(row, measured, prefix=""):
    if measured is not None and measured.timing is not None:
        row = {**row, f"{prefix}timing": measured.timing, f"{prefix}usage": measured.usage}
        if hasattr(measured, "stage_id"):
            row[f"{prefix}stage_id"] = measured.stage_id
    return row


def _close_method(method, collector, ingest_log, method_cleanup, *checkpoints):
    """Stop a worker, wait for its last calls and book the late ones to their histories."""
    try:
        try:
            if isinstance(method, SubprocessMethod):
                method.close()
        finally:
            if collector is not None:  # the last calls are booked whether or not the worker stopped cleanly
                collector.wait_idle()
    finally:
        method_cleanup.close()
        if collector is not None:
            corrected = collector.reconcile()
            if corrected:
                for checkpoint in (ingest_log, *checkpoints):
                    changed = [row for row in checkpoint.rows.values() if _corrected_usage(row, corrected, collector.prices)]
                    if changed:
                        # Updating an existing row rewrites the whole checkpoint.
                        checkpoint.put(changed[0])
            for history_id, usage in collector.late.items():
                row = ingest_log.get(history_id)
                if row is not None:
                    ingest_log.put({**row, "late": telemetry.add_usage(row.get("late"), usage)})


def _corrected_usage(value, corrected, prices):
    if isinstance(value, list):
        return any([_corrected_usage(item, corrected, prices) for item in value])
    if not isinstance(value, dict):
        return False
    if id(value) in corrected:
        return True
    if id(value.get("usage")) in corrected and "cost_usd" in value:
        cost = telemetry.usage_cost(value["usage"], prices)
        value.update(cost_usd=cost, usd=telemetry.known_usage_usd(value["usage"], cost))
    return any([_corrected_usage(item, corrected, prices) for item in value.values()])


def _restore_hooks(method):
    """An adapter created in this process is not closed; only its timers around upstream functions are removed."""
    calls = getattr(method, "local_calls", None)
    if isinstance(calls, LocalCalls):
        calls.restore_hooks()


def _select_chats(args, histories, questions):
    """Only the conversations named by --chats (BEAM's loader selects its own)."""
    if args.chats is None or args.benchmark == "beam":
        return histories, questions
    known = {h.id for h in histories}
    if unknown := [name for name in args.chats if name not in known]:
        names = sorted(known)
        hint = (f" The sample holds {len(names)} histories; use --sample 0 to choose from all of them."
                if args.benchmark == "longmemeval" and args.sample else "")
        raise ValueError(f"Unknown --chats for {args.benchmark}: {', '.join(unknown)}. Available: "
                         f"{', '.join(names[:10])}{', ...' if len(names) > 10 else ''}.{hint}")
    return ([h for h in histories if h.id in args.chats], [q for q in questions if q.history_id in args.chats])


def _effective_config(args, method_config):
    """The configuration bm25 and fullctx complete with their defaults, as phase 1 manifests hash it."""
    config = dict(import_module(f"memory_bench.methods.{args.method}").create(method_config).config)
    if args.method == "fullctx":
        config["variant"] = args.variant
    return {k: v for k, v in config.items() if k != "store_root"}


def _describe_dataset(args, data_path, files, data_hashes):
    """What was read and how it was sampled. Informative only: the resume check uses data_hashes."""
    variant = re.search(r"longmemeval_(s|m|oracle)", data_path.name)
    tier = {"beam": args.size, "longmemeval": variant.group(1) if variant else None}.get(args.benchmark)
    sampled = args.benchmark == "longmemeval"
    return {"benchmark": args.benchmark, "name": data_path.name, "tier": tier,
            "version": digest(sorted(data_hashes.values())), "chats": args.chats,
            "sample": args.sample if sampled else None, "seed": args.seed if sampled else None, "limit": args.limit,
            "files": [{"path": str(f), "sha256": data_hashes[str(f.resolve())], "bytes": f.stat().st_size}
                      for f in files]}


def _retry_limits(roles, clients, method_config, method):
    """Automatic retries per caller, as configured; what really happened is in the trace."""
    try:
        sdk = version("openai")
    except PackageNotFoundError:
        sdk = None
    limits = {}
    for name in ("reader", "judge"):
        limits[name] = ({"max_retries": None, "basis": "injected_client"} if roles[name].client is not None else
                        {"max_retries": SDK_MAX_RETRIES, "basis": "openai_sdk_default", "sdk_version": sdk})
    for name in (method_config or {}).get("llm_roles", {}):
        limits.setdefault(name, {"max_retries": None, "basis": "set_by_method"})
    retries = getattr(method, "request_retries", None)
    if retries is not None:
        limits["method"] = {"max_retries": retries, "basis": "adapter"}
    return limits


def _run(args, clients, method):
    # The lock comes first: before configuration or data is read and before any client or method exists. The trace is
    # opened after the environment probe on purpose, so that the probe's seconds are in no launch or stage.
    with run_lock(args.cache_dir), ExitStack() as cleanup:
        started_at = _now()
        config = load_config(args.llm_config)
        entry, method_config, method_env, method_entry, method_identity = _method_identity(args, config, method)
        method_config_hash = method_identity[1] if method_identity else None
        roles = {name: build_role_client(name, config, client=(clients or {}).get(name),
                                         request_timeout=args.request_timeout_seconds) for name in config}
        role_parameters = {r: {k: getattr(client, k) for k in environment.ROLE_FIELDS} for r, client in roles.items()}
        probe_roles = {role: {**settings, **{k: v for k, v in (config[role].get("extra_body") or {}).items()
                                             if k in environment.ROLE_FIELDS}}
                       for role, settings in role_parameters.items() if role in ("reader", "judge")}
        snapshot = environment.collect_environment(
            entry, {**(method_config or {}), "benchmark": args.benchmark, "variant": args.variant},
            method_env, probe_roles)
        trace = cleanup.enter_context(Trace(stop_on_quota=args.stop_on_quota))
        snapshot.update(launch_id=trace.launch_id, framework=args.method if entry is not None else method.name,
                        started_at=started_at, ended_at=None)
        for client in roles.values():
            client.prices = args.prices
            client.trace = trace
        if "reader" not in roles or "judge" not in roles:
            raise ValueError("reader and judge roles are required")
        loader = import_module(f"memory_bench.benchmarks.{args.benchmark}")
        data_path = Path(args.data or DEFAULT_DATA[args.benchmark]).expanduser().resolve()
        opts = {}
        if args.benchmark == "beam":
            opts = {"size": args.size, "chats": args.chats}
        elif args.benchmark == "longmemeval":
            opts = {"sample": args.sample, "seed": args.seed}
        histories, questions = loader.load(data_path, **opts)
        # Taken before --chats: the manifest names the whole sample.
        sample_ids = [q.id for q in questions] if args.benchmark == "longmemeval" and args.sample else None
        histories, questions = _select_chats(args, histories, questions)
        if args.limit is not None:
            questions = questions[:args.limit]
        if isinstance(method, FullContextMethod):
            method.config["variant"] = args.variant
        if entry is None:
            method_config_hash = digest(getattr(method, "config", {}))
        files = loader.data_files(data_path, **opts) if args.benchmark == "beam" else [data_path]
        manifest = {
            "benchmark": args.benchmark, "method": method.name if entry is None else args.method,
            "method_entry": method_entry, "variant": args.variant,
            "sample_ids": sample_ids, "question_ids": [q.id for q in questions],
            "method_config_hash": method_config_hash,
            "llm_config_hash": digest(config),
            "roles": role_parameters,
            "data_hashes": {str(f.resolve()): hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "started_at": started_at, "ended_at": None,
            "prices": args.prices.manifest(),
            "judge_votes": args.judge_votes if args.benchmark == "locomo" else None,
        }
        code_hashes = {
            "prompts": code_hash(f"memory_bench.prompts.{args.benchmark}"),
            "scoring": code_hash(f"memory_bench.scoring.{args.benchmark}"),
            "adapter": code_hash(entry["module"] if entry is not None else type(method).__module__)}
        # Never part of the resume check below.
        manifest.update(
            run_id=uuid.uuid4().hex, trace_schema=TRACE_SCHEMA,
            dataset=_describe_dataset(args, data_path, files, manifest["data_hashes"]), code_hashes=code_hashes,
            retry_limits=_retry_limits(roles, clients, method_config, method),
            request_timeout_seconds=args.request_timeout_seconds)
        if args.source_lookup:
            manifest["source_lookup"] = {"timeout_seconds": args.source_lookup_timeout_seconds}
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        manifest_path = out / "manifest.json"
        old = {}
        if args.resume:
            if not manifest_path.is_file():
                raise ValueError("Cannot resume without manifest.json")
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            expected_manifest = manifest.copy()
            # Phase 1 manifests identify the built-in in-process methods by their effective config.
            if ("method_entry" not in old and entry is not None and args.method in {"bm25", "fullctx"}
                    and method_entry == {"module": f"memory_bench.methods.{args.method}",
                                         "python": None, "version": None, "roles": []}):
                expected_manifest["method_entry"] = None
                expected_manifest["method_config_hash"] = digest(_effective_config(args, method_config))
            for key in ("benchmark", "method", "method_entry", "variant", "sample_ids", "question_ids",
                        "method_config_hash", "llm_config_hash", "roles", "data_hashes"):
                # The data is the same where its file names and contents are, wherever it lies.
                same = data_identity if key == "data_hashes" else (lambda value: value)
                if same(old.get(key)) != same(expected_manifest[key]):
                    raise ValueError(f"Incompatible resume manifest: {key}")
            # LoCoMo runs from before the number was recorded judged three times.
            votes = old.get("judge_votes", 3 if args.benchmark == "locomo" else None)
            if votes != manifest["judge_votes"]:
                raise ValueError(f"Incompatible resume manifest: judge_votes (the run judges {votes} time(s); "
                                 f"resume it with --judge-votes {votes})")
            manifest["started_at"] = old["started_at"]
            manifest["run_id"] = old.get("run_id") or manifest["run_id"]
            if "stopped_unattributed" in old:
                manifest["stopped_unattributed"] = old["stopped_unattributed"]
        elif manifest_path.exists() or any((out / f"{s}.jsonl").exists()
                                           for s in ("recall", "answers", "judgements", "trace", "source_lookup")):
            raise ValueError("Output already contains a run; use --resume or a fresh directory")
        previous_unattributed = _previous_unattributed(out) if args.resume else None
        manifest["environment"] = environment.record_launch(
            old.get("environment"), snapshot, resumed=args.resume)
        if manifest["environment"]["mixed"]:
            print("memory-bench: 环境混用，续跑环境与先前记录不同", file=sys.stderr)
        for warning in snapshot["warnings"]:
            print(f"memory-bench: 环境信息 {warning}", file=sys.stderr)
        atomic_json(manifest_path, manifest)
        stages = {s: Checkpoint(out / f"{s}.jsonl") for s in ("recall", "answers", "judgements")}
        ingest_log = Checkpoint(out / "ingest.jsonl", key="history_id")
        expected = {q.id: q.category for q in questions}
        for stage in stages.values():
            for qid, row in stage.rows.items():
                if qid not in expected or row["category"] != expected[qid]:
                    raise ValueError("Checkpoint does not match question set")
        prompts = import_module(f"memory_bench.prompts.{args.benchmark}")
        scoring = import_module(f"memory_bench.scoring.{args.benchmark}")
        by_history = {h.id: h for h in histories}

        collector = None
        completed = False
        method_cleanup = cleanup.enter_context(ExitStack())
        try:
            # The detail file is open and on disk before anything exists that could send a request.
            trace.attach(out / "trace.jsonl", run_id=manifest["run_id"], resumed=args.resume,
                         commit=manifest["commit"], code_hashes=code_hashes,
                         request_timeout_seconds=args.request_timeout_seconds)
            for index, question in enumerate(questions, start=1):
                trace.question(question, index)
            trace.check()
            if entry is not None:
                method, collector = _start_method(args, entry, method_config, method_env, method_cleanup, trace)
                if isinstance(method, FullContextMethod):
                    method.config["variant"] = args.variant
                if getattr(method, "request_retries", None) is not None:
                    manifest["retry_limits"] = _retry_limits(roles, clients, method_config, method)
                    atomic_json(manifest_path, manifest)
            operation, prepare = _operations(args, method, collector, by_history, ingest_log, method_identity, trace)
            trace.local_log.announce(entry["module"] if entry is not None else type(method).__module__,
                                     method_config if entry is not None else getattr(method, "config", None))
            lookup = SourceLookup(out / "source_lookup.jsonl", method=method, operation=operation, opened=prepare.opened,
                                  trace=trace, collector=collector, timeout_seconds=args.source_lookup_timeout_seconds
                                  ).ask if args.source_lookup else lambda question, recall: None
            for question in questions:
                trace.check()
                public = question.public()
                span = None  # end to end: from the ready memory, before recall, to the decoded answer
                recall = stages["recall"].get(question.id)
                if recall is not None and not trace.knows_history(question.history_id):
                    trace.history(by_history[question.history_id], telemetry.history_raw_tokens)  # from an untraced launch
                if not _ok(recall) and not (recall and recall["status"] == "skipped"):
                    phase = "ingest"
                    measured = None
                    try:
                        prepare(question.history_id)
                        trace.check()  # its row is stored; do not start the next operation
                        phase = "recall"
                        span = trace.stage("question_e2e", level="span", history_id=question.history_id,
                                           question_id=question.id).start()
                        with operation(f"recall:{question.id}", question=question, parent=span) as measured:
                            evidence = method.recall(public)
                        if not isinstance(evidence, Evidence):
                            raise TypeError("recall must return Evidence")
                        recall = {**_base(question, "ok"), "question": public.to_dict(), "evidence": evidence.to_dict()}
                    except StopRun:
                        raise
                    except ContextTooLong as error:
                        recall = {**_base(question, "skipped"), "error": str(error)}
                    except Exception as error:
                        recall = {**_base(question, "failed"), "phase": phase, "error": str(error)}
                    stages["recall"].put(_with_telemetry(recall, measured))
                    recall = stages["recall"].get(question.id)
                    if span is not None and not _ok(recall):
                        span.finish(status=recall["status"])
                if not _ok(recall):
                    for stage in ("answers", "judgements"):
                        blocked = {**_base(question, "skipped" if recall["status"] == "skipped" else "blocked"),
                                   "error": recall["error"]}
                        if stage == "answers":
                            blocked.update(prompt=None, answer=None, native_answer=None)
                        else:
                            blocked = _blocked_judgement(question, blocked["status"], recall["error"], recall.get("phase", "recall"))
                        stages[stage].put(blocked)
                    lookup(question, recall)
                    continue
                answer = stages["answers"].get(question.id)
                if not _ok(answer):
                    trace.check()
                    prompt = None
                    reader_telemetry = {}
                    split = span is None  # recalled by an earlier launch: no end-to-end time can be measured
                    if split:
                        span = trace.stage("question_e2e", level="span", history_id=question.history_id,
                                           question_id=question.id).start()
                    try:
                        evidence = Evidence.from_dict(recall["evidence"])
                        kwargs = {"variant": args.variant} if args.benchmark == "beam" else {}
                        prompt = prompts.answer_prompt(public, evidence, **kwargs)
                        with _client_stage(trace, roles["reader"], "answer", question, span) as stage:
                            with roles["reader"].metered() as reader_usage:
                                start = time.monotonic()
                                try:
                                    raw = roles["reader"].invoke(prompt)
                                finally:
                                    stage.seconds = time.monotonic() - start
                                    reader_telemetry = {"timing": telemetry.timing(stage.seconds),
                                                        "usage": reader_usage, "stage_id": stage.id}
                            if not isinstance(raw, str):
                                raise TypeError("Reader response must be a string")
                            decoded = prompts.decode_answer(public, raw) if args.benchmark == "locomo" else raw
                            stage.stop()
                            span.stop()  # before the detail and the checkpoint are flushed to disk
                        span.finish(status="split_launch" if split else "ok")
                        answer = {**_base(question, "ok"), "prompt": prompt, "answer": decoded,
                                  "raw_answer": raw, "reader_extra": public.reader_extra,
                                  "native_answer": None, "native_status": "pending", **reader_telemetry}
                        # Persist the reader result before another external call.
                        stages["answers"].put(answer)
                    except Exception as error:
                        span.finish(status="split_launch" if split else "failed")
                        answer = {**_base(question, "failed"), "prompt": prompt, "answer": None,
                                  "native_answer": None, "error": str(error), **reader_telemetry}
                        stages["answers"].put(answer)
                if not _ok(answer):
                    stages["judgements"].put(_blocked_judgement(question, "blocked", answer["error"], "answer"))
                    lookup(question, recall)
                    continue
                trace.check()
                old_native_answer = answer.get("native_answer")
                if answer.get("native_status") != "ok":
                    native_measured = None
                    try:
                        prepare(question.history_id)
                        trace.check()
                        native_stage = trace.stage("native_answer", history_id=question.history_id,
                                                   question_id=question.id)
                        with operation(f"native:{question.id}", question=question, stage=native_stage) as native_measured:
                            raw_native = native = method.native_answer(public)
                            if native is not None and not isinstance(native, str):
                                raise TypeError("native_answer must return a string or null")
                            if native is not None and args.benchmark == "locomo":
                                native = prompts.decode_answer(public, native)
                            native_stage.extra["native_result"] = "none" if native is None else "answered"
                        answer = {**answer, "native_answer": native, "raw_native_answer": raw_native, "native_status": "ok"}
                        answer.pop("native_error", None)
                    except StopRun:
                        raise
                    except Exception as error:
                        answer = {**answer, "native_status": "failed", "native_error": str(error)}
                    if native_measured is not None and (answer.get("native_answer") is not None
                                                        or answer.get("native_status") == "failed"):
                        # Native answers are a method operation: their telemetry sits on the recall row.
                        stages["recall"].put(_with_telemetry(recall, native_measured, "native_"))
                        recall = stages["recall"].get(question.id)
                    stages["answers"].put(answer)
                judgement = stages["judgements"].get(question.id)
                if judgement and old_native_answer != answer.get("native_answer"):
                    judgement = {**judgement, "native": None}
                    stages["judgements"].put(judgement)  # also when the run stops before the new verdict
                previous_native = (judgement or {}).get("native")
                native_changed = (answer.get("native_answer") is not None and
                                  (previous_native is None or previous_native.get("phase") == "answer"))
                native_changed = native_changed or answer.get("native_status") == "failed" or (
                    previous_native is not None and previous_native.get("phase") == "answer")
                if not _ok(judgement) or native_changed:
                    trace.check()
                    judgement = _judge(question, answer, scoring, roles["judge"], judgement, trace,
                                       votes=args.judge_votes)
                    stages["judgements"].put(judgement)
                lookup(question, recall)
            trace.check()
            completed = True
        finally:
            try:
                _close_method(method, collector, ingest_log, method_cleanup, *stages.values())
            finally:
                if entry is not None and not isinstance(method, SubprocessMethod):
                    _restore_hooks(method)
                if trace.local_log is not None:
                    trace.local_log.close()
                manifest["ended_at"] = _now()
                snapshot["ended_at"] = manifest["ended_at"]
                # No summary is written for a stopped launch: keep what belongs to no row for the one that finishes.
                stopped = manifest.pop("stopped_unattributed", None)
                pending = telemetry.add_usage(stopped, collector.unattributed if collector is not None else None)
                if pending["calls"] and (not completed or trace.failure is not None):
                    manifest["stopped_unattributed"] = pending
                atomic_json(manifest_path, manifest)
        trace.check_written()
        unattributed = telemetry.add_usage(previous_unattributed, pending)
        summary = summarize(questions, stages)
        summary["telemetry"] = telemetry.summarize(
            questions, stages, list(ingest_log.rows.values()), unattributed, args.prices)
        timeouts = timeout_totals(out / "trace.jsonl")  # every launch of the run, this one and the resumed ones
        summary["telemetry"]["request_timeouts"] = {
            **timeouts, "note": f"{timeouts['without_usage']} 次超时请求未计入 token（{TIMEOUT_WHY}）"
            if timeouts["without_usage"] else None}
        atomic_json(out / "summary.json", summary)
    return 0


def _parser():
    parser = argparse.ArgumentParser(prog="memory-bench")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--benchmark", choices=list(DEFAULT_DATA), required=True)
    run.add_argument("--method", default="bm25")
    run.add_argument("--method_config", type=json.loads, default={})
    run.add_argument("--llm_config", required=True)
    run.add_argument("--out", required=True)
    run.add_argument("--data")
    run.add_argument("--cache_dir", default=str(Path.home() / ".cache/memory-bench"))
    run.add_argument("--limit", type=int)
    run.add_argument("--sample", type=int, default=100)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--size", default="100K")
    run.add_argument("--chats", nargs="+", metavar="ID",
                     help="only these conversations: BEAM chat numbers, LoCoMo sample ids (conv-26), LongMemEval "
                          "question ids; unknown ids are an error")
    run.add_argument("--variant", choices=["original", "explain"], default="original")
    run.add_argument("--resume", action="store_true")
    run.add_argument("--judge-votes", type=int, default=1,
                     help="LoCoMo only: judge calls per question in the LLM comparison, majority wins (positive odd)")
    run.add_argument("--prices", help="JSON file or inline JSON: {model: {prompt, cached?, completion}} USD per 1M tokens")
    run.add_argument("--no-default-prices", action="store_true")
    run.add_argument("--telemetry-timeout-seconds", type=float, default=60,
                     help="Maximum seconds to wait for in-flight calls when closing an operation's usage record "
                          "(default: 60); calls still running are counted as unknown usage. Upstream requests "
                          "are not interrupted by this limit (that is --request-timeout-seconds).")
    add_request_timeout_argument(run)
    run.add_argument("--stop-on-quota", action="store_true",
                     help="stop when a provider reports an exhausted quota (default: go on, the remaining questions "
                          "fail); continue later with --resume")
    run.add_argument("--source-lookup", action="store_true",
                     help="after each question is judged, ask the method where its recalled evidence comes from "
                          "(source_lookup.jsonl); scores and recalls stay the same")
    run.add_argument("--source-lookup-timeout-seconds", type=float, default=60.0,
                     help="longest time for one question (default: 60, at most 86400); no further lookups after one that "
                          "runs out")
    from . import event_summary
    event_summary.add_parser(commands)
    from . import source_check
    source_check.add_parser(commands, list(DEFAULT_DATA))
    from . import trace_check
    trace_check.add_parser(commands)
    from . import export
    export.add_parser(commands)
    report = commands.add_parser("report")
    report.add_argument("directories", nargs="+")
    report.add_argument("--out", required=True)
    report.add_argument("--compare", action="store_true")
    return parser


def main(argv=None, *, clients=None, method=None):
    args = _parser().parse_args(argv)
    try:
        if args.command == "report":
            from .report import generate
            generate(args.directories, args.out, compare=args.compare)
            return 0
        if args.command == "trace-check":
            from . import trace_check
            return trace_check.main(args)
        if args.command == "export":
            from . import export
            return export.main(args)
        if args.command == "event-summary":
            from . import event_summary
            return event_summary.main(args, clients, method)
        if args.command == "source-lookup-check":
            from . import source_check
            return source_check.main(args)
        if args.limit is not None and args.limit < 0:
            raise ValueError("limit must be nonnegative")
        if args.judge_votes < 1 or args.judge_votes % 2 == 0:
            raise ValueError("--judge-votes must be a positive odd number")
        if args.benchmark != "locomo" and args.judge_votes != 1:
            raise ValueError("--judge-votes only applies to locomo")
        if args.sample < 0:
            raise ValueError("sample must be nonnegative")
        if args.variant != "original" and args.benchmark != "beam":
            raise ValueError("The explain variant is defined only for BEAM")
        if not isinstance(args.method_config, dict):
            raise ValueError("method_config must be a JSON object")
        args.prices = load_prices(args.prices, no_default=args.no_default_prices)
        if not 0 < args.telemetry_timeout_seconds < float("inf"):
            raise ValueError("telemetry timeout must be a positive finite number of seconds")
        check_request_timeout(args.request_timeout_seconds)
        if not 0 < args.source_lookup_timeout_seconds <= MAX_LOOKUP_SECONDS:
            raise ValueError(f"source lookup timeout must be a positive number of seconds, {MAX_LOOKUP_SECONDS} at most")
        return _run(args, clients, method)
    except Exception as error:
        print(f"memory-bench: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
