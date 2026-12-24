"""Hindsight adapter (docs/spec-p2-adapters.md, "hindsight" + 补充 2).

Two layers:

* Pure logic (this module's top level, stdlib + memory_bench only): one retain
  unit per session, message timestamps, retain content, receipt, restore checks
  and evidence rendering.
* SDK layer (``HindsightBackend``): a local Hindsight ``MemoryEngine`` with an
  embedded PostgreSQL (pg0) whose data lives in ``store_root/<history.id>/``.
  ``hindsight_api`` is imported only inside that class, never at module level.

Backend interface (the fake used in tests implements the same methods):

* ``open(store_dir, bank_id, llm_role, embedder_path)``: start/attach the store.
* ``retain(bank_id, content, event_date)``: one retain item; ``content`` is a
  JSON string (top-level list of ``{role, content, timestamp}``), ``event_date``
  a timezone-aware UTC ``datetime``.
* ``wait_settled(bank_id)``: wait for (and re-run pending) consolidation; raise if it did not finish.
* ``count_documents(bank_id) -> int``.
* ``recall(bank_id, query, as_of) -> list[dict]``: dicts with ``text`` and
  optionally ``occurred_start`` / ``occurred_end`` / ``mentioned_at``.
* ``reflect(bank_id, query, as_of) -> str``.
* ``close()``.

Every store carries the stamp of the build that wrote it (``store_stamp``); a store of another
build is never opened, because Hindsight migrates its database when the engine starts.
"""

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil
import time

from ..dates import fmt_utc, parse_time
from ..local_models import Call, Hooks, first
from ..source_lookup import LookupEnd, inside, outcome, run_limited
from ..sources import from_positions, make_sources, unavailable
from ..telemetry import count_raw_tokens
from .. import paths
from ..types import Evidence
from . import store_stamp
from .base import MemoryMethod

ADAPTER_VERSION = "2"
UPSTREAM_PACKAGE = "hindsight-api-slim"
# A literal (memory_bench/environment.py reads it without importing this module): the probe resolves the same
# embedder and pg0 installation under the data root (memory_bench/paths.py) as the worker
ENVIRONMENT_PROBE_ENV = ("MEMORY_BENCH_HOME",)

DEFAULT_EMBEDDER_PATH = str(paths.BGE_SMALL)
# Where scripts/hindsight-setup.sh puts the reranker and the PostgreSQL that pg0 unpacks, so both are found offline.
DEFAULT_HF_HOME = str(paths.DATA_ROOT / "hindsight" / "hf")
DEFAULT_PG0_INSTALLATION_DIR = str(paths.DATA_ROOT / "hindsight" / "pg0" / "installation")
RERANKER_MODEL = "hindsight-ai/hs-rerank-1"
OPENAI_BASE_URL = "https://api.openai.com/v1"
CONTEXT_TOKEN_LIMIT = 29000
TIME_STEP = timedelta(seconds=1)
FALLBACK_TIME = datetime(2000, 1, 1)
RESULT_TIME_FIELDS = ("occurred_start", "occurred_end", "mentioned_at")


# ---------------------------------------------------------------------- pure logic
def _try_parse(text):
    if not isinstance(text, str):
        return None
    try:
        return parse_time(text)
    except ValueError:
        return None


def message_times(history, step=TIME_STEP):
    """Per session, a list of ``(naive UTC datetime, used_fallback)`` per message.

    Message timestamp first, else the session date. Messages sharing the same
    base time are spaced by ``step``. An unparseable time continues from the
    previous message plus ``step``; with no previous time it is 2000-01-01.
    """
    out = []
    prev_time = prev_base = None
    for session in history.sessions:
        times = []
        for message in session.messages:
            base = _try_parse(message.timestamp)
            if base is None:
                base = _try_parse(session.date)
            if base is not None:
                when = prev_time + step if base == prev_base and prev_time is not None else base
                prev_base, fallback = base, False
            else:
                when = prev_time + step if prev_time is not None else FALLBACK_TIME
                prev_base, fallback = None, True
            prev_time = when
            times.append((when, fallback))
        out.append(times)
    return out


def retain_units(history):
    """One retain unit per non-empty session: ``(content_json, event_date, fallbacks)``."""
    units = []
    for session, times in zip(history.sessions, message_times(history)):
        if not session.messages:
            continue
        entries = [{"role": m.role, "content": m.content, "timestamp": fmt_utc(when)}
                   for m, (when, _) in zip(session.messages, times)]
        valid = [when for when, fallback in times if not fallback]
        first = valid[0] if valid else times[0][0]
        units.append((json.dumps(entries, ensure_ascii=False), first.replace(tzinfo=timezone.utc),
                      sum(1 for _, fallback in times if fallback)))
    return units


def _result_time(result):
    for field in RESULT_TIME_FIELDS:
        value = result.get(field)
        if value:
            return value
    return None


def retained_sessions(history):
    """Session index of each retained document, in retain order (empty sessions are not retained)."""
    return [index for index, session in enumerate(history.sessions) if session.messages]


def result_sources(result, bank_id, documents):
    """Direct facts name their document ``<bank id>-s<n>``: the n-th retained session (1-based).

    Observations are derived from other facts; their sources need a separate lookup.
    """
    if result.get("fact_type") == "observation":
        return unavailable("observation")
    document_id = result.get("document_id")
    if not document_id:
        return unavailable("no_document_id")
    if documents is None:
        return unavailable("positions_unavailable")
    prefix = f"{bank_id}-s"
    rest = document_id[len(prefix):] if isinstance(document_id, str) and document_id.startswith(prefix) else ""
    if not rest.isdigit() or str(int(rest)) != rest or not 1 <= int(rest) <= len(documents):
        return unavailable("unknown_ref")
    return make_sources([{"session": documents[int(rest) - 1], "messages": None}], "session", True)


def render_evidence(results, bank_id=None, documents=None):
    """Lines ``[time] text`` (or bare text), as BEAM's ``_recall_context``.

    ``documents`` is ``retained_sessions(history)`` of the bank ``bank_id``.
    """
    context, items = "", []
    for result in results:
        text = result.get("text") or ""
        date = _result_time(result)
        line = f"[{date}] {text}" if date else text
        candidate = f"{context}\n{line}" if context else line
        if len(candidate) // 3.5 > CONTEXT_TOKEN_LIMIT:
            break
        context = candidate
        item = {"text": text}
        if date:
            item["timestamp"] = str(date)
        if result.get("score") is not None:
            item["score"] = result["score"]
        item["sources"] = result_sources(result, bank_id, documents)
        items.append(item)
    return Evidence(context, items)


async def observation_sources(rows, fetch, bank_id, documents):
    """Items for the observations among the recalled ``rows``: the sessions of the facts each was derived from.

    ``fetch(id)`` returns a memory unit in upstream's shape or ``None``. An observation may rest on others; each id is
    read once. Refs are a lower bound: the model that wrote an observation may have seen more than it names."""
    units = {}

    async def unit(id):
        if id not in units:
            units[id] = await fetch(id)
        return units[id]

    observations = [(index, row) for index, row in enumerate(rows) if row.get("fact_type") == "observation"]
    if any(not row.get("id") for _, row in observations):
        raise LookupEnd("unavailable", "no_item_id")
    for _, row in observations:
        found = await unit(row["id"])
        if found is None or (found.get("text") or "") != (row.get("text") or ""):
            raise LookupEnd("mismatch", "text_differs")
    items = []
    for index, row in observations:
        sessions, missing, seen, waiting = set(), False, {row["id"]}, [row["id"]]
        while waiting:
            found = await unit(waiting.pop())
            if found is not None and found.get("type") == "observation":
                origins = [str(id) for id in found.get("source_memory_ids") or []]
                missing = missing or not origins
                waiting += [id for id in dict.fromkeys(origins) if id not in seen]
                seen.update(origins)
                continue
            refs = [] if found is None else result_sources(
                {"fact_type": found.get("type"), "document_id": found.get("document_id")}, bank_id, documents)["refs"]
            missing = missing or not refs
            sessions.update(ref["session"] for ref in refs)
        reason = "unknown_ref" if missing else "observation"
        items.append({"index": index, "sources": from_positions([(s, None) for s in sessions], "session", False, reason)
                      if sessions else unavailable(reason)})
    return items


class HindsightMethod(MemoryMethod):
    name = "hindsight"
    settle_overlap = True

    def __init__(self, config=None, backend=None):
        self.config = dict(config or {})
        self._backend = backend if backend is not None else self.config.pop("_backend", None)
        self.config.pop("_backend", None)
        upstream = self.config.pop("_upstream", None)  # tests name the build
        self._upstream = dict(upstream) if upstream is not None else None
        if "store_root" not in self.config:
            raise ValueError("hindsight requires config['store_root']")
        self.store_root = Path(self.config["store_root"])
        roles = self.config.get("llm_roles") or {}
        if not isinstance(roles.get("memory"), dict):
            raise ValueError("hindsight requires the 'memory' LLM role")
        self.llm_role = roles["memory"]
        self.embedder_path = str(self.config.get("embedder_path") or DEFAULT_EMBEDDER_PATH)
        self._open_key = None
        self._documents = {}  # history id -> retained_sessions, set by ingest and restore
        self._asked = None  # (history id, question text, rows behind the items) of the last recall

    # ------------------------------------------------------------ store handling
    def _backend_obj(self):
        if self._backend is None:
            self._backend = HindsightBackend(self.config)
            self._backend.local_calls = self.local_calls
        return self._backend

    def _store_dir(self, key):
        return self.store_root / key

    def _stamp(self):
        if self._upstream is None:
            self._upstream = store_stamp.installed(UPSTREAM_PACKAGE)
        return store_stamp.stamp(ADAPTER_VERSION, self._upstream)

    def _close_open(self):
        if self._open_key is not None:
            self._open_key = None
            self._backend_obj().close()

    def _ensure_open(self, key):
        if self._open_key == key:
            return
        store_dir = self._store_dir(key)
        if not store_dir.is_dir():
            raise FileNotFoundError(f"hindsight store for {key} does not exist: {store_dir}")
        store_stamp.check(store_dir, self._stamp(), "hindsight")  # before pg0 starts: the engine would migrate it
        self._close_open()
        self._backend_obj().open(str(store_dir), key, self.llm_role, self.embedder_path)
        self._open_key = key

    # ------------------------------------------------------------ MemoryMethod
    def ingest(self, history):
        key = history.id
        self._close_open()
        store_dir = self._store_dir(key)
        if store_dir.exists():
            # A leftover store is an unfinished ingest (cache hits go through restore).
            shutil.rmtree(store_dir)
        store_dir.mkdir(parents=True, exist_ok=True)
        store_stamp.write(store_dir, self._stamp())
        self._ensure_open(key)
        backend = self._backend_obj()
        units = retain_units(history)
        sessions = [session for session in history.sessions if session.messages]
        for session, (content, event_date, _) in zip(sessions, units):
            with self.unit("session", session.id,
                           raw_tokens=count_raw_tokens("\n".join(m.content for m in session.messages))):
                backend.retain(key, content, event_date)
        with self.phase("settle"):
            backend.wait_settled(key)
            documents = backend.count_documents(key)
            if type(documents) is not int:
                raise TypeError("hindsight document count is not an integer")
        self._documents[key] = retained_sessions(history)
        return {
            "sessions": len(units),
            "messages": sum(len(s.messages) for s in history.sessions),
            "documents": documents,
            "fallback_timestamps": sum(f for _, _, f in units),
            "adapter_version": ADAPTER_VERSION,
        }

    def restore(self, history, receipt):
        key = history.id
        if not self._store_dir(key).is_dir():
            raise FileNotFoundError(f"hindsight store for {key} does not exist")
        if (receipt or {}).get("adapter_version") != ADAPTER_VERSION:
            raise ValueError(f"hindsight receipt for {key} is of adapter version "
                             f"{(receipt or {}).get('adapter_version')!r}, this is {ADAPTER_VERSION}")
        self._ensure_open(key)
        documents = self._backend_obj().count_documents(key)
        if documents != receipt.get("documents"):
            raise RuntimeError(
                f"hindsight bank {key} holds {documents} documents, receipt says {receipt.get('documents')}")
        self._documents[key] = retained_sessions(history)

    def recall(self, question):
        key = question.history_id
        self._ensure_open(key)
        results = self._backend_obj().recall(key, question.text, question.as_of)
        evidence = render_evidence(results, key, self._documents.get(key))
        self._asked = key, question.text, results[:len(evidence.items)]
        return evidence

    def source_lookup(self, question, evidence, timeout_seconds=60.0):
        """The sessions behind recalled observations, read from the open bank by the ids of the last recall."""
        key = question.history_id
        if self._open_key != key or self._asked is None or self._asked[:2] != (key, question.text):
            return outcome("unavailable", "no_recall_in_process")
        rows = self._asked[2]
        if [item.get("text") for item in evidence.items] != [row.get("text") or "" for row in rows]:
            return outcome("mismatch", "text_differs")
        backend = self._backend_obj()
        try:
            return outcome("ok", items=backend.limited(
                observation_sources(rows, lambda id: backend.memory_unit(key, id), key, self._documents.get(key)),
                timeout_seconds))
        except LookupEnd as end:
            return end.result()

    def native_answer(self, question):
        key = question.history_id
        self._ensure_open(key)
        answer = self._backend_obj().reflect(key, question.text, question.as_of)
        if not isinstance(answer, str):
            raise TypeError("hindsight reflect did not return text")
        return answer

    def close(self):
        self._close_open()

    # ------------------------------------------------------------ source-lookup-check (a copy of the store)
    def relocate_store(self, history_id, original_root, apply=True):
        """Make a copied store open its own database: pg0 keeps the absolute data directory of the original.
        Raises OutsideCopy before any change; with apply=False it only looks. A copy of another build is refused
        (StoreVersionMismatch) before anything in it is read or written."""
        store, original, changes = self._store_dir(history_id), Path(original_root) / history_id, []
        store_stamp.check(store, self._stamp(), "hindsight")
        for path in self._instances(history_id):
            instance = json.loads(path.read_text(encoding="utf-8"))
            recorded = inside(instance.pop("data_dir"), original, "the recorded data directory")
            data = inside(store.resolve() / recorded.relative_to(original.resolve()), store, "the data directory")
            instance.pop("pid", None)
            changes.append((path, {**instance, "data_dir": str(data)},
                            inside(data / "postmaster.opts", store, "postmaster.opts")))
        if apply:
            for path, instance, options in changes:
                path.write_text(json.dumps(instance), encoding="utf-8")
                options.unlink(missing_ok=True)

    def _instances(self, history_id):
        store = self._store_dir(history_id)
        found = sorted((store / "pg0" / "instances").glob("*/instance.json"))
        if not found:
            raise FileNotFoundError(f"hindsight store for {history_id} has no pg0 instance")
        return [inside(path, store, "instance.json") for path in found]

    def planned_locations(self, history_id):
        """Where opening the store would go, read without starting anything."""
        return {f"pg0 {path.parent.name}": json.loads(path.read_text(encoding="utf-8"))["data_dir"]
                for path in self._instances(history_id)}

    def store_locations(self, history_id):
        """What the open database itself says."""
        self._ensure_open(history_id)
        return {"data_directory": self._backend_obj().query("SHOW data_directory")[0][0]}

    def store_state(self, history_id):
        self._ensure_open(history_id)
        query = self._backend_obj().query
        state = {}
        for schema, table in query("SELECT table_schema, table_name FROM information_schema.tables WHERE table_type = "
                                   "'BASE TABLE' AND table_schema NOT IN ('pg_catalog', 'information_schema')"):
            name = ".".join('"' + part.replace('"', '""') + '"' for part in (schema, table))
            count, content = query(f"SELECT count(*), md5(coalesce(string_agg(md5(t::text), '' ORDER BY md5(t::text)), '')) "
                                   f"FROM {name} t")[0]
            state[f"{schema}.{table}"] = [count, content]
        return state


def create(config=None):
    return HindsightMethod(config)


# ---------------------------------------------------------------------- SDK layer
def _endpoint_address(base_url):
    from urllib.parse import urlsplit

    url = urlsplit(base_url)
    if url.scheme in ("https", "http") and url.hostname:
        port = url.port if url.port is not None else (443 if url.scheme == "https" else 80)
        return url.scheme, url.hostname, port, url.path.rstrip("/")
    return None


def _check_client_endpoint(client, expected_url):
    actual = _endpoint_address(str(getattr(client, "base_url", "")))
    if actual:
        hostname = actual[1].rstrip(".")
        if hostname == "openrouter.ai" or hostname.endswith(".openrouter.ai"):
            raise ValueError("The memory role cannot use OpenRouter")
    if actual is None or actual != _endpoint_address(expected_url):
        raise ValueError("The memory client did not resolve to the expected endpoint")


def _clear_endpoint_env():
    for key in tuple(os.environ):
        if key in ("OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENAI_PROXY") or key.startswith(
                ("LANGSMITH_GATEWAY", "LANGCHAIN_GATEWAY")):
            del os.environ[key]


def _disable_tracing():
    for key in ("LANGCHAIN_TRACING_V2", "LANGCHAIN_TRACING", "LANGSMITH_TRACING", "LANGSMITH_TRACING_V2"):
        os.environ[key] = "false"
    for key in ("LANGCHAIN_ENDPOINT", "LANGSMITH_ENDPOINT", "LANGCHAIN_API_KEY", "LANGSMITH_API_KEY",
                "LANGCHAIN_PROJECT", "LANGSMITH_PROJECT", "LANGSMITH_RUNS_ENDPOINTS",
                "LANGCHAIN_CALLBACKS_BACKGROUND"):
        os.environ.pop(key, None)


def _consolidation_complete(status):
    return all(type(count) is int and count == 0
               for count in (status.get("pending_consolidation"), status.get("failed_consolidation")))


class HindsightBackend:
    """Real backend: Hindsight ``MemoryEngine`` as a library, as BEAM's hindsight_runner."""

    local_calls = None  # the method's recorder of local model calls
    BANK_STATUS_APIS = ("get_bank_freshness", "get_bank_stats")

    def __init__(self, config):
        self.budget = config.get("budget", "mid")              # recall budget (BEAM recall default)
        self.reflect_budget = config.get("reflect_budget")     # None: Hindsight's own default
        self.max_tokens = int(config.get("max_tokens", 4096))
        self.consolidation_timeout = float(config.get("consolidation_timeout_seconds", 1800))
        self.hf_home = str(config.get("hf_home") or DEFAULT_HF_HOME)
        self.pg0_installation_dir = str(config.get("pg0_installation_dir") or DEFAULT_PG0_INSTALLATION_DIR)
        self._loop = None
        self._engine = None
        self._context = None
        self._documents_retained = 0
        self._hooks = None

    def _install_hooks(self, engine, embedder_path):
        """Time the two in-process models where they run: on their own threads, so waiting for one is not counted.
        A load includes the wait for Hindsight's build lock and its one-text self-test."""
        hooks = self._hooks = Hooks(self.local_calls)
        reranker = getattr(getattr(engine, "_cross_encoder_reranker", None), "cross_encoder", None)
        for model, kind, function, name in ((getattr(engine, "embeddings", None), "embed", "_encode_local", str(embedder_path)),
                                            (reranker, "rerank", "_predict_sync", RERANKER_MODEL)):
            def device(model=model):
                return getattr(model, "_device_type", None)

            def loading(original, model=model, kind=kind, name=name, device=device):
                async def initialize(*args, **kwargs):
                    if getattr(model, "_model", None) is not None:
                        return await original(*args, **kwargs)  # already loaded
                    with Call(self.local_calls, kind, phase="load", model=name, device=device):
                        return await original(*args, **kwargs)
                return initialize

            hooks.replace(model, "initialize", loading, kind, name)
            hooks.wrap(model, function, kind, model=name, texts=first, device=device)

    def _settings(self, store_dir, bank_id, role, embedder_path):
        if not role.get("model"):
            raise ValueError("LLM role 'memory' requires a model")
        key_env = role.get("api_key_env") or "OPENAI_API_KEY"
        api_key = os.getenv(key_env)
        if not api_key:
            raise ValueError(f"No API key for the memory role (set {key_env})")
        base_url = role.get("base_url") or OPENAI_BASE_URL
        extra_body = dict(role.get("extra_body") or {})
        reasoning_effort = role.get("reasoning_effort", extra_body.get("reasoning_effort"))
        settings = {
            "HINDSIGHT_API_LLM_PROVIDER": "openai",
            "HINDSIGHT_API_LLM_MODEL": role["model"],
            "HINDSIGHT_API_LLM_API_KEY": api_key,
            "HINDSIGHT_API_LLM_BASE_URL": base_url,
        }
        if reasoning_effort is not None:
            settings["HINDSIGHT_API_LLM_REASONING_EFFORT"] = reasoning_effort
        temperature = role.get("temperature")
        if temperature is not None:
            settings["HINDSIGHT_API_LLM_TEMPERATURE"] = str(temperature)
            # Hindsight drops temperature for gpt-5/gpt-6 names; the extra body still carries it.
            extra_body["temperature"] = temperature
        pg0_home = Path(store_dir) / "pg0"
        settings.update({
            "HINDSIGHT_API_LLM_EXTRA_BODY": json.dumps(extra_body),
            "HINDSIGHT_API_RETAIN_BATCH_ENABLED": "false",
            "HINDSIGHT_API_SKIP_LLM_VERIFICATION": "true",
            "HINDSIGHT_API_OTEL_TRACES_ENABLED": "false",
            "HINDSIGHT_API_LLM_TRACE_ENABLED": "false",
            "HINDSIGHT_API_ENABLE_OBSERVATIONS": "true",
            "HINDSIGHT_API_EMBEDDINGS_PROVIDER": "local",
            "HINDSIGHT_API_EMBEDDINGS_LOCAL_MODEL": str(embedder_path),
            "HINDSIGHT_API_RERANKER_PROVIDER": "local",
            "HINDSIGHT_API_RERANKER_LOCAL_MODEL": RERANKER_MODEL,
            "HINDSIGHT_API_DATABASE_URL": f"pg0://mb-{bank_id}",
            "HF_HOME": self.hf_home,
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PG0_HOME": str(pg0_home),
            "PG0_INSTALLATION_DIR": self.pg0_installation_dir,
        })
        return settings, base_url

    def _run(self, coro):
        return self._loop.run_until_complete(coro)

    def limited(self, coro, seconds):
        return run_limited(self._loop, coro, seconds)

    async def memory_unit(self, bank_id, id):
        return await self._engine.get_memory_unit(bank_id, id, request_context=self._context)

    def query(self, sql):
        """Rows of a read-only statement (source-lookup-check)."""
        from hindsight_api.engine.db_utils import acquire_with_retry

        async def fetch():
            async with acquire_with_retry(await self._engine._get_backend()) as conn:
                return [tuple(row) for row in await conn.fetch(sql)]
        return self._run(fetch())

    def open(self, store_dir, bank_id, llm_role, embedder_path):
        import asyncio

        if self._engine is not None:
            self.close()
        model_dir = Path(embedder_path).expanduser().resolve()
        if not model_dir.is_dir():
            raise FileNotFoundError(f"Local embedder directory not found: {model_dir}")
        settings, base_url = self._settings(store_dir, bank_id, llm_role, model_dir)
        _disable_tracing()
        _clear_endpoint_env()
        for key in [k for k in os.environ if k.startswith(("HINDSIGHT_API_", "PG0_"))]:
            del os.environ[key]
        os.environ.update(settings)
        Path(settings["PG0_HOME"]).mkdir(parents=True, exist_ok=True)

        from hindsight_api import MemoryEngine, RequestContext
        from hindsight_api.config import clear_config_cache
        from hindsight_api.engine.task_backend import SyncTaskBackend

        missing = [name for name in self.BANK_STATUS_APIS if not hasattr(MemoryEngine, name)]
        if missing:
            raise RuntimeError(f"hindsight-api lacks {', '.join(missing)}; cannot verify consolidation")
        clear_config_cache()
        engine = MemoryEngine(task_backend=SyncTaskBackend(), skip_llm_verification=True)
        for llm in (engine._llm_config, engine._retain_llm_config, engine._reflect_llm_config,
                    engine._consolidation_llm_config, engine._mental_model_refresh_llm_config,
                    engine._vlm_config):
            _check_client_endpoint(llm._client, base_url)
        self._loop = asyncio.new_event_loop()
        self._engine, self._context = engine, RequestContext()
        self._install_hooks(engine, model_dir)
        try:
            self._run(engine.initialize())
        except BaseException:
            self.close()
            raise
        self._documents_retained = 0

    def retain(self, bank_id, content, event_date):
        self._documents_retained += 1
        item = {"content": content, "document_id": f"{bank_id}-s{self._documents_retained}",
                "event_date": event_date}
        self._run(self._engine.retain_batch_async(bank_id, [item], request_context=self._context))

    def wait_settled(self, bank_id):
        import asyncio

        started = time.monotonic()
        self._run(self._engine.wait_for_background_tasks())
        def consolidate(error):
            remaining = self.consolidation_timeout - (time.monotonic() - started)
            timed_out = f"{error}: timed out after {self.consolidation_timeout:g} s"
            if remaining <= 0:
                raise RuntimeError(timed_out)
            try:
                self._run(asyncio.wait_for(
                    self._engine.run_consolidation(bank_id, request_context=self._context), remaining))
            except asyncio.TimeoutError as exc:
                raise RuntimeError(timed_out) from exc

        # The last retain's consolidation can be stranded as pending, so always run it once by hand.
        consolidate(f"Consolidation of bank {bank_id} did not complete")
        best, stalled = None, 0
        while True:
            freshness = self._run(self._engine.get_bank_freshness(bank_id, request_context=self._context)) or {}
            if _consolidation_complete(freshness):
                return
            pending = freshness.get("pending_consolidation")
            failed = freshness.get("failed_consolidation")
            error = (f"Consolidation of bank {bank_id} did not complete "
                     f"(pending={pending!r}, failed={failed!r})")
            if type(pending) is not int or type(failed) is not int or failed > 0:
                raise RuntimeError(error)
            if best is not None:
                stalled = 0 if pending < best else stalled + 1
            best = pending if best is None else min(best, pending)
            if stalled >= 3:
                raise RuntimeError(f"{error}: no progress in 3 rounds")
            consolidate(error)

    def count_documents(self, bank_id):
        engine, context = self._engine, self._context
        if self._run(engine.get_bank_profile(bank_id, request_context=context)) is None:
            return 0
        stats = self._run(engine.get_bank_stats(bank_id, request_context=context, force_refresh=True))
        if stats is None:
            return 0
        if not _consolidation_complete(stats):
            raise RuntimeError(f"Bank {bank_id} has pending or failed consolidation")
        return int(stats.get("total_documents", 0))

    def recall(self, bank_id, query, as_of):
        # BEAM's hindsight-recall passes no question date; as_of is not forwarded either.
        result = self._run(self._engine.recall_async(
            bank_id, query, budget=self.budget, max_tokens=self.max_tokens, request_context=self._context))
        out = []
        for item in result.results:
            row = {"text": item.text}
            for field in RESULT_TIME_FIELDS:
                value = getattr(item, field, None)
                if value:
                    row[field] = str(value)
            # Kept for evidence sources only; render_evidence does not show them.
            for field in ("id", "fact_type", "document_id"):
                value = getattr(item, field, None)
                if value is not None:
                    row[field] = str(value)
            out.append(row)
        return out

    def reflect(self, bank_id, query, as_of):
        options = {"budget": self.reflect_budget} if self.reflect_budget else {}
        result = self._run(self._engine.reflect_async(
            bank_id, query, max_tokens=self.max_tokens, request_context=self._context, **options))
        return result.text

    def close(self):
        engine, loop = self._engine, self._loop
        self._engine = self._context = None
        self._loop = None
        try:
            if engine is not None and loop is not None:
                loop.run_until_complete(engine.close())
        finally:
            if self._hooks is not None:
                self._hooks.restore()
            if loop is not None:
                loop.close()


def environment_probe(config, deadline):
    from ..environment import local_model, role_model

    pg0 = config.get("pg0_installation_dir") or DEFAULT_PG0_INSTALLATION_DIR
    memory = role_model(config, "memory", parameters=lambda s: {
        "reasoning_effort": s.get("reasoning_effort", (s.get("extra_body") or {}).get("reasoning_effort"))})
    upstream = store_stamp.installed(UPSTREAM_PACKAGE)
    software = {"package": UPSTREAM_PACKAGE, "source": "deployment_record", "version": upstream["version"],
                "commit": upstream["commit"]}
    if upstream["commit"] is not None:  # the record of exactly this install lists its patches
        software["patches"] = list(store_stamp.install_record().get("patches") or [])
    return {"software": [software],
            "storage": [{"name": "pg0", "kind": "distribution", "distributions": ["pg0-embedded"]},
                        {"name": "PostgreSQL", "kind": "pg0_postgres", "directory": pg0},
                        {"name": "pgvector", "kind": "pg0_vector", "directory": pg0}],
            "models": {"memory": memory, "native_reader": memory,
                       "embedding": local_model(config.get("embedder_path") or DEFAULT_EMBEDDER_PATH),
                       "reranker": local_model(RERANKER_MODEL)},
            "options": {"observations": True}}
