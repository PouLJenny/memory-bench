"""EverOS adapter (docs/spec-p2-adapters.md, "everos").

Ported from BEAM ``src/answer_probing_questions/everos_runner.py`` (read only, never
imported). Two layers:

- pure logic (stdlib + memory_bench only): per-session message plans, timestamps,
  receipts, restore checks, evidence rendering with EverOS's LongMemEval template;
- SDK layer (``EverosBackend``): embedded EverOS application. ``everos`` and its heavy
  dependencies are imported only inside that class.

Backend interface (a fake backend in ``config["_backend"]`` implements the same):
``open(root, user_id, llm_role, embedder_path, source_dir)``, ``add(session_id, messages)``,
``flush(session_id)``, ``wait_settled()``, ``count_episodes()``,
``retrieve(query, as_of) -> list[dict]`` (episode dicts), ``close()``.
"""

import ast
from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil

from .. import paths
from ..dates import parse_time
from ..local_models import Call
from ..sources import make_sources, unavailable
from ..telemetry import count_raw_tokens
from ..types import Evidence, History, Question
from .base import MemoryMethod


ADAPTER_VERSION = "1"
DEFAULT_EMBEDDER_PATH = str(paths.BGE_SMALL)
# everos_runner.py: $EVEROS_SOURCE_DIR, else the EverOS checkout in the default data root.
DEFAULT_SOURCE_DIR = os.path.expanduser("~/.local/share/memory-bench/upstreams/EverOS")
STEP = timedelta(seconds=30)  # adapters/longmemeval.py: base + j * 30_000 ms
FALLBACK_TIME = datetime(2000, 1, 1)
BATCH_SIZE = 50  # benchmarks/configs/longmemeval.toml batch_size


# --------------------------------------------------------------------------- pure logic


def _own_time(message, session):
    """message.timestamp, else session.date; None when neither parses."""
    for value in (message.timestamp, session.date):
        if value:
            try:
                return parse_time(value)
            except ValueError:
                continue
    return None


def assign_times(history: History):
    """Per-message naive-UTC times (spec addendum 4) and the fallback count.

    Each message takes its own time; if that is not later than the previous assigned
    time in the same session, previous + 30 s. Without any own time it continues from
    the previous assigned time (any session) + 30 s, or 2000-01-01 when there is none;
    only those count as fallback. Sessions are not required to be monotonic.
    """
    times, fallback, last = [], 0, None
    for session in history.sessions:
        session_times, previous = [], None
        for message in session.messages:
            own = _own_time(message, session)
            if own is None:
                fallback += 1
                own = last + STEP if last is not None else FALLBACK_TIME
            if previous is not None and own <= previous:
                own = previous + STEP
            session_times.append(own)
            previous = last = own
        times.append(session_times)
    return times, fallback


def epoch_ms(dt: datetime) -> int:
    return int(dt.replace(tzinfo=timezone.utc).timestamp()) * 1000


def plan_sessions(history: History):
    """[(everos session id, [add message])] in history order, plus the fallback count.

    LongMemEval layout (everos_runner.py::_sessions): every message is role=user from
    the owner, the original speaker survives as sender_name; empty bodies are skipped
    but keep their time slot. Sessions with nothing to send are omitted.
    """
    times, fallback = assign_times(history)
    plans = []
    for session, session_times in zip(history.sessions, times):
        messages = []
        for message, dt in zip(session.messages, session_times):
            text = message.content or ""
            if not text:
                continue
            messages.append({
                "sender_id": history.id,
                "sender_name": "assistant" if message.role == "assistant" else "user",
                "role": "user",
                "timestamp": epoch_ms(dt),
                "content": [{"type": "text", "text": text}],
            })
        if messages:
            plans.append((f"{history.id}-{session.id}", messages))
    return plans, fallback


def batches(messages, size=BATCH_SIZE):
    return [messages[start:start + size] for start in range(0, len(messages), size)]


def read_benchmark_constants(source_dir):
    """String constants of benchmarks/adapters/longmemeval.py (parsed, never executed)."""
    path = Path(source_dir).expanduser() / "benchmarks/adapters/longmemeval.py"
    if not path.is_file():
        raise FileNotFoundError(f"EverOS benchmark adapter missing: {path}")
    constants = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                constants[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                continue
    if not isinstance(constants.get("CONTEXT_TEMPLATE"), str):
        raise ValueError(f"CONTEXT_TEMPLATE missing in {path}")
    return constants


def episode_line(episode):
    """everos_runner.py Reader.prompt line for one episode."""
    body = episode.get("episode") or episode.get("summary") or episode.get("content") or "N/A"
    return f"{episode.get('subject') or 'N/A'}: {body}\n---"


def episode_sources(episode, user_id, sessions=None):
    """The session an episode came from: plan_sessions names it ``<history id>-s<index>``.

    EverOS leaves ``session_id`` empty for merged (Reflection) episodes. ``sessions``
    is the history's session count, when known.
    """
    if "session_id" not in episode:
        return unavailable("positions_unavailable")
    session_id = episode["session_id"]
    if session_id is None:
        return unavailable("merged_episode")
    prefix = f"{user_id}-s"
    rest = session_id[len(prefix):] if isinstance(session_id, str) and session_id.startswith(prefix) else ""
    if not rest.isdigit() or str(int(rest)) != rest or (sessions is not None and int(rest) >= sessions):
        return unavailable("unknown_ref")
    return make_sources([{"session": int(rest), "messages": None}], "session", True)


def render_evidence(episodes, template, user_id, sessions=None) -> Evidence:
    context = template.format(speaker_a=f"user_{user_id}", speaker_b=f"assistant_{user_id}",
                              episodes="\n\n".join(episode_line(ep) for ep in episodes))
    items = []
    for episode in episodes:
        item = {"text": episode_line(episode)[:-len("\n---")], "subject": episode.get("subject") or "N/A"}
        if episode.get("timestamp") is not None:
            item["timestamp"] = str(episode["timestamp"])
        if isinstance(episode.get("score"), (int, float)) and not isinstance(episode.get("score"), bool):
            item["score"] = float(episode["score"])
        item["sources"] = episode_sources(episode, user_id, sessions)
        items.append(item)
    return Evidence(text=context, items=items)


# --------------------------------------------------------------------------- method


class EverosMethod(MemoryMethod):
    name = "everos"
    settle_overlap = True

    def __init__(self, config, backend=None):
        config = dict(config or {})
        self.store_root = Path(config["store_root"])
        roles = config.get("llm_roles") or {}
        if not isinstance(roles.get("memory"), dict) or not roles["memory"].get("model"):
            raise ValueError("everos requires the 'memory' LLM role")
        self.memory_role = dict(roles["memory"])
        self.embedder_path = str(config.get("embedder_path") or DEFAULT_EMBEDDER_PATH)
        self.source_dir = str(config.get("everos_source_dir") or os.environ.get("EVEROS_SOURCE_DIR")
                              or DEFAULT_SOURCE_DIR)
        self.backend = backend if backend is not None else config.get("_backend") or EverosBackend()
        if isinstance(self.backend, EverosBackend):
            self.backend.local_calls = self.local_calls
        self._known = set()  # history ids ingested or restored by this instance
        self._sessions = {}  # history id -> session count, for evidence sources
        self._open_id = None
        self._template = None

    def _store_dir(self, history_id):
        return self.store_root / history_id

    def _open(self, history_id):
        if self._open_id == history_id:
            return
        if self._open_id is not None:
            self.backend.close()
            self._open_id = None
        self.backend.open(str(self._store_dir(history_id)), history_id, dict(self.memory_role),
                          self.embedder_path, self.source_dir)
        self._open_id = history_id

    def ingest(self, history: History) -> dict:
        plans, fallback = plan_sessions(history)
        if self._open_id is not None:
            self.backend.close()
            self._open_id = None
        store = self._store_dir(history.id)
        # everos_runner.py clear_store(): a fresh ingest never builds on a stale store.
        if store.exists():
            shutil.rmtree(store)
        store.mkdir(parents=True)
        self._open(history.id)
        raw_sessions = {f"{history.id}-{session.id}": "\n".join(m.content for m in session.messages)
                        for session in history.sessions}
        for session_id, messages in plans:
            with self.unit("session", session_id, raw_tokens=count_raw_tokens(raw_sessions[session_id])):
                for batch in batches(messages):
                    self.backend.add(session_id, batch)
                self.backend.flush(session_id)
        with self.phase("settle"):
            self.backend.wait_settled()
        episodes = self.backend.count_episodes()
        if episodes <= 0:
            raise RuntimeError(f"EverOS stored no episodes for {history.id}")
        self._known.add(history.id)
        self._sessions[history.id] = len(history.sessions)
        return {"adapter_version": ADAPTER_VERSION, "sessions": len(plans),
                "messages": sum(len(m) for _, m in plans), "episodes": episodes,
                "batch_size": BATCH_SIZE, "fallback_timestamps": fallback}

    def restore(self, history: History, receipt: dict) -> None:
        store = self._store_dir(history.id)
        if not store.is_dir():
            raise FileNotFoundError(f"everos store missing for history {history.id}")
        expected = (receipt or {}).get("episodes")
        if type(expected) is not int or expected <= 0:
            raise ValueError(f"everos receipt for {history.id} has no episode count")
        self._open(history.id)
        count = self.backend.count_episodes()
        if count != expected:
            raise ValueError(f"everos store for {history.id} has {count} episodes, receipt says {expected}")
        self._known.add(history.id)
        self._sessions[history.id] = len(history.sessions)

    def recall(self, question: Question) -> Evidence:
        if question.history_id not in self._known:
            raise KeyError(f"everos history not ingested or restored: {question.history_id}")
        if self._template is None:
            self._template = read_benchmark_constants(self.source_dir)["CONTEXT_TEMPLATE"]
        self._open(question.history_id)
        episodes = self.backend.retrieve(question.text, question.as_of)
        return render_evidence(list(episodes), self._template, question.history_id,
                               self._sessions.get(question.history_id))

    def native_answer(self, question: Question):
        return None

    def close(self):
        if self._open_id is not None:
            self.backend.close()
            self._open_id = None


def create(config) -> MemoryMethod:
    return EverosMethod(config)


# --------------------------------------------------------------------------- SDK layer

_API_DEFAULT_ENDPOINT = "https://api.openai.com/v1"
EMBEDDING_DIMS = 384


def _limit_key(model):
    """everos_runner.py _COMPLETION_TOKENS_MODELS: o<digit>… and gpt-5+ use max_completion_tokens."""
    import re

    return ("max_completion_tokens" if re.match(r"^(o\d|gpt-(?:[5-9]|\d{2,}))", model, re.IGNORECASE)
            else "max_tokens")


def _role(role):
    """everos_runner.py::_role over a memory-bench role (key from its env variable)."""
    from ..environment import reasoning_parameters

    if not isinstance(role, dict) or not role.get("model"):
        raise ValueError("LLM role 'memory' requires a model")
    key_env = role.get("api_key_env") or "OPENAI_API_KEY"
    api_key = os.getenv(key_env)
    if not isinstance(api_key, str) or not api_key.strip():
        raise ValueError(f"Missing API key for memory: set {key_env}")
    extra_body = dict(role.get("extra_body") or {})
    effective = reasoning_parameters(role)
    extra_body["reasoning_effort"] = effective["reasoning_effort"]
    return {
        "model": role["model"],
        "base_url": role.get("base_url") or _API_DEFAULT_ENDPOINT,
        "api_key": api_key,
        "temperature": effective["temperature"],
        "extra_body": extra_body,
        "limit_key": _limit_key(role["model"]),
    }


class _BenchmarkConfig:
    """benchmarks/configs/longmemeval.toml settings (everos_runner.py NativeBenchmark)."""

    def __init__(self, source):
        import tomllib

        self.source = Path(source).expanduser().resolve()
        path = self.source / "benchmarks/configs/longmemeval.toml"
        if not path.is_file():
            raise FileNotFoundError(f"EverOS benchmark config missing: {path}")
        cfg = tomllib.loads(path.read_text(encoding="utf-8"))
        self.app_id = cfg.get("app_id", "default")
        self.project_id = cfg.get("project_id", "default")
        self.batch_size = cfg.get("batch_size", 25)
        self.cascade_timeout = float(cfg.get("cascade_timeout", 7200))
        self.method = cfg.get("methods", "agentic")
        self.top_k = cfg.get("top_k", 10)
        self.include_profile = bool(cfg.get("include_profile") or False)
        self.trace = cfg.get("trace", True)
        self.retrieval_env = {str(k): str(v) for k, v in (cfg.get("retrieval_env") or {}).items()}
        self.ome_strategies = dict(cfg.get("ome_strategies") or {})


def _write_ome_strategies(root, strategies):
    """benchmarks/run.py:write_ome_strategies, over the `everos init` template."""
    from importlib.resources import files

    target = Path(root) / "ome.toml"
    if not target.exists():
        target.write_bytes(files("everos.config").joinpath("default_ome.toml").read_bytes())
    if not strategies:
        return

    def scalar(value):
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, int | float):
            return str(value)
        if isinstance(value, str):
            return json.dumps(value)
        raise TypeError(f"ome.toml takes scalars and gate tables, got {value!r}")

    lines = ["# Written by benchmarks/run.py from the config's [ome_strategies]."]
    for name, fields in strategies.items():
        lines.append(f"\n[strategies.{name}]")
        tables = {k: v for k, v in fields.items() if isinstance(v, dict)}
        lines += [f"{key} = {scalar(value)}" for key, value in fields.items() if key not in tables]
        for key, table in tables.items():
            lines.append(f"\n[strategies.{name}.{key}]")
            lines += [f"{k} = {scalar(v)}" for k, v in table.items()]
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")


class _UnifiedLLMClient:
    """everos_runner.py UnifiedLLMClient: every EverOS component call uses the role's
    temperature and extra_body; the output cap moves to the model family's field."""

    def __init__(self, inner, role):
        self._inner = inner
        self._role = role
        self._default_cap = None
        if role["limit_key"] != "max_tokens":
            if not hasattr(inner, "_beam_default_cap"):
                inner._beam_default_cap = getattr(inner, "_max_tokens", None)
                inner._max_tokens = None
            self._default_cap = inner._beam_default_cap

    async def achat(self, messages, *, response_format, temperature=None, max_tokens=None, **extra):
        role = self._role
        extra["extra_body"] = {**dict(extra.get("extra_body") or {}), **role["extra_body"]}
        if role["limit_key"] != "max_tokens":
            cap = max_tokens if max_tokens is not None else self._default_cap
            if cap is not None:
                extra[role["limit_key"]] = cap
            max_tokens = None
        return await self._inner.achat(messages, response_format=response_format,
                                       temperature=role["temperature"], max_tokens=max_tokens, **extra)

    def __getattr__(self, name):
        return getattr(self._inner, name)


class _LocalEmbeddingProvider:
    """everos_runner.py LocalEmbeddingProvider: offline bge-small SentenceTransformer."""

    def __init__(self, path, local_calls=None):
        from sentence_transformers import SentenceTransformer

        self.path = os.path.abspath(os.path.expanduser(str(path)))
        if not Path(self.path).is_dir():
            raise FileNotFoundError(f"Local embedder directory not found: {self.path}")
        self._local_calls = local_calls
        with Call(local_calls, "embed", phase="load", model=self.path, device="cpu"):
            self.encoder = SentenceTransformer(self.path, device="cpu", local_files_only=True)
        if self.encoder.get_sentence_embedding_dimension() != EMBEDDING_DIMS:
            raise ValueError("The local bge-small embedder must produce 384 dimensions")
        self.dim = EMBEDDING_DIMS

    def _encode(self, texts):
        with Call(self._local_calls, "embed", model=self.path, texts=lambda: len(texts), device="cpu"):
            vectors = self.encoder.encode(texts, normalize_embeddings=True)
        rows = [[float(x) for x in row] for row in vectors]
        if len(rows) != len(texts) or any(len(row) != EMBEDDING_DIMS for row in rows):
            raise ValueError("Invalid local embedding dimensions or batch length")
        return rows

    async def embed(self, text):
        import asyncio

        return (await asyncio.to_thread(self._encode, [text]))[0]

    async def embed_batch(self, texts):
        import asyncio

        texts = list(texts)
        return await asyncio.to_thread(self._encode, texts) if texts else []

    async def embed_query(self, text):
        return await self.embed(text)


def _ome_state(ome_db):
    """everos_runner.py::_ome_state: (rows, chains running, chains lost)."""
    import sqlite3

    if not ome_db.exists():
        return 0, 0, []
    with closing(sqlite3.connect(f"{ome_db.as_uri()}?mode=ro", uri=True)) as connection:
        rows = connection.execute(
            "SELECT event_id, strategy_name, status, attempt, max_retries_snapshot, started_at, error "
            "FROM run_record").fetchall()
    newest = {}
    for event_id, strategy, status, attempt, max_retries, started, error in rows:
        key = (event_id, strategy)
        if key not in newest or (started or "", attempt) > (newest[key][3] or "", newest[key][1]):
            newest[key] = (status, attempt, max_retries, started, error)
    running, lost = 0, []
    for (event_id, strategy), (status, attempt, max_retries, _, error) in newest.items():
        if status == "running" or (status == "failed" and attempt < max_retries):
            running += 1
        elif status != "success":
            lost.append(f"{strategy}/{event_id}: {status}: {error}")
    return len(rows), running, lost


def _memcell_state(system_db, session_ids):
    """everos_runner.py::_memcell_state."""
    import sqlite3

    if not system_db.exists() or not session_ids:
        return {}, 0
    marks = ",".join("?" * len(session_ids))
    with closing(sqlite3.connect(f"{system_db.as_uri()}?mode=ro", uri=True)) as connection:
        states = dict(connection.execute(
            f"SELECT COALESCE(delivery_state, 'pending'), COUNT(*) FROM memcell "
            f"WHERE session_id IN ({marks}) GROUP BY 1", tuple(session_ids)).fetchall())
        buffered = connection.execute(
            f"SELECT COUNT(*) FROM unprocessed_buffer WHERE session_id IN ({marks})",
            tuple(session_ids)).fetchone()[0]
    return states, buffered


class EverosBackend:
    """Embedded EverOS application (no HTTP server), one memory root at a time.

    Mirrors everos_runner.py::_run_chat: environment-driven settings, BEAM memory role
    for every EverOS LLM component, local bge-small embeddings, LongMemEval ingestion
    (inline add + flush per session), wait_for_ingest, episode count, and
    ``memory.search`` with the benchmark's method/top_k.
    """

    local_calls = None  # the method's recorder of local model calls

    def __init__(self):
        self._loop = None
        self._app = None
        self._saved_env = None
        self._embedder = None
        self._embedder_path = None
        self._user_id = None
        self._bench = None
        self._session_ids = []

    def _run(self, coroutine):
        return self._loop.run_until_complete(coroutine)

    def open(self, root, user_id, llm_role, embedder_path, source_dir):
        import asyncio

        if self._app is not None:
            self.close()
        self._bench = bench = _BenchmarkConfig(source_dir)
        memory = _role(llm_role)
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        _write_ome_strategies(root, bench.ome_strategies)
        environment = {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "EVEROS_ROOT": str(root),
            "EVEROS_LLM__MODEL": memory["model"],
            "EVEROS_LLM__BASE_URL": memory["base_url"],
            "EVEROS_LLM__API_KEY": memory["api_key"],
            "EVEROS_LLM__TEMPERATURE": json.dumps(memory["temperature"]),
            "EVEROS_LLM__EXTRA": json.dumps({"extra_body": memory["extra_body"]}),
            "EVEROS_EMBEDDING__MODEL": "BAAI/bge-small-en-v1.5",
            "EVEROS_EMBEDDING__DIM": str(EMBEDDING_DIMS),
            "EVEROS_MEMORIZE__MODE": "chat",
            **bench.retrieval_env,
        }
        if bench.trace:
            environment["EVEROS_LLMMR_TRACE_DUMP"] = str(root / "llmmr_trace.jsonl")
        self._saved_env = {key: os.environ.get(key) for key in environment}
        os.environ.update(environment)
        self._loop = asyncio.new_event_loop()
        try:
            import everos.service
            from everos.config.settings import load_settings

            load_settings.cache_clear()
            settings = load_settings()
            base = everos.service.build_providers(settings)
            llms = type(base.llms)(**{
                name: _UnifiedLLMClient(getattr(base.llms, name), memory)
                for name in base.llms.__dataclass_fields__
            })
            if self._embedder is None or self._embedder_path != str(embedder_path):
                self._embedder = _LocalEmbeddingProvider(embedder_path, self.local_calls)
                self._embedder_path = str(embedder_path)
            providers = everos.service.Providers(llms=llms, multimodal_llm=None, embedding=self._embedder,
                                                 rerank=None)
            app = everos.service.build_application(settings, providers=providers)
            try:
                self._run(app.start())
            except BaseException:
                self._run(app.aclose())
                raise
            self._app = app
        except BaseException:
            self._teardown()
            raise
        self._user_id = user_id
        self._session_ids = []

    def add(self, session_id, messages):
        from uuid import uuid4

        from everos.service import Queued

        bench = self._bench
        payload = {"session_id": session_id, "app_id": bench.app_id, "project_id": bench.project_id,
                   "messages": list(messages)}
        result = self._run(self._app.memory.add(payload, request_id=uuid4().hex, async_mode=False,
                                                defer_extraction=False))
        if isinstance(result, Queued):
            raise RuntimeError(f"EverOS queued an inline add for {session_id}")
        if session_id not in self._session_ids:
            self._session_ids.append(session_id)

    def flush(self, session_id):
        from uuid import uuid4

        from everos.service import Queued

        bench = self._bench
        result = self._run(self._app.memory.flush(session_id=session_id, request_id=uuid4().hex,
                                                  app_id=bench.app_id, project_id=bench.project_id))
        if isinstance(result, Queued):
            raise RuntimeError(f"EverOS queued an inline flush for {session_id}")

    def wait_settled(self):
        self._run(self._wait_for_ingest(poll_seconds=1.0))

    async def _wait_for_ingest(self, poll_seconds):
        """everos_runner.py::wait_for_ingest: session tails, OME runs and the cascade
        index have all settled; any terminal failure raises."""
        import asyncio
        import time

        from everos.config.settings import resolve_root
        from everos.infra.persistence import MemoryRoot

        app, user_id, session_ids = self._app, self._user_id, list(self._session_ids)
        root = MemoryRoot(resolve_root())
        timeout = self._bench.cascade_timeout
        deadline = time.monotonic() + timeout
        engine = getattr(app, "_engine", None)
        previous, stable = None, 0
        while True:
            remaining = max(deadline - time.monotonic(), 0.0)
            engine_idle = True
            if engine is not None and hasattr(engine, "wait_idle"):
                engine_idle = await engine.wait_idle(timeout=min(remaining, 60.0))
            states, buffered = _memcell_state(root.system_db, session_ids)
            failed_cells = {state: count for state, count in states.items() if state not in {"done", "pending"}}
            if failed_cells:
                raise RuntimeError(f"EverOS memcell extraction failed for {user_id}: {failed_cells}")
            await app.ops.cascade_sync()
            summary = (await app.ops.cascade_status()).summary
            if summary.failed_permanent:
                raise RuntimeError(f"EverOS cascade indexing failed permanently: {summary.failed_permanent} file(s)")
            ome_rows, ome_running, ome_lost = _ome_state(root.ome_db)
            if ome_lost:
                raise RuntimeError("EverOS OME task(s) failed: " + "; ".join(ome_lost[:5]))
            busy = (not engine_idle or states.get("pending", 0) or buffered or summary.pending
                    or summary.failed_retryable or ome_running)
            signature = (tuple(sorted(states.items())), ome_rows, summary.done)
            if not busy and signature == previous:
                stable += 1
                if stable >= 2:
                    if not states.get("done"):
                        raise RuntimeError(f"EverOS produced no memcells for {user_id}")
                    return
            else:
                stable = 0
            previous = signature
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timeout after {timeout}s waiting for EverOS ingestion of {user_id} "
                    f"(memcells={states}, buffered={buffered}, cascade_pending={summary.pending}, "
                    f"ome_running={ome_running})")
            await asyncio.sleep(poll_seconds)

    def count_episodes(self):
        from everos.service import GetRequest

        bench = self._bench
        response = self._run(self._app.memory.get(GetRequest(
            user_id=self._user_id, app_id=bench.app_id, project_id=bench.project_id,
            memory_type="episode", page=1, page_size=1)))
        return response.data.total_count

    def retrieve(self, query, as_of):
        # The reference search takes no as_of: EverOS's LongMemEval path searches the
        # whole store (as_of is accepted for the interface and not used).
        from everos.service import SearchRequest

        bench = self._bench
        response = self._run(self._app.memory.search(SearchRequest(
            query=query, method=bench.method, top_k=bench.top_k, user_id=self._user_id,
            app_id=bench.app_id, project_id=bench.project_id, include_profile=bench.include_profile)))
        data = response.data
        episodes = data.episodes if hasattr(data, "episodes") else data.get("episodes", [])
        return [ep.model_dump(mode="json") if hasattr(ep, "model_dump") else dict(ep) for ep in episodes]

    def _teardown(self):
        try:
            if self._app is not None:
                self._run(self._app.aclose())
        finally:
            self._app = None
            try:
                from everos.config.settings import load_settings

                load_settings.cache_clear()
            except ImportError:
                pass
            if self._loop is not None:
                self._loop.close()
                self._loop = None
            if self._saved_env is not None:
                for key, value in self._saved_env.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value
                self._saved_env = None

    def close(self):
        self._teardown()
        self._user_id = None
        self._session_ids = []


def environment_probe(config, deadline):
    from ..environment import NOT_APPLICABLE, local_model, reasoning_parameters, role_model, safe_label

    source = config.get("everos_source_dir") or os.environ.get("EVEROS_SOURCE_DIR") or DEFAULT_SOURCE_DIR
    options = {}
    backend = os.environ.get("EVEROS_INDEX__BACKEND", "lancedb")
    try:
        bench = _BenchmarkConfig(source)
    except (OSError, ValueError):
        options["benchmark_config"] = "unreadable"
    else:
        options = {"retrieval_method": safe_label(bench.method), "top_k": bench.top_k,
                   "include_profile": bench.include_profile}
        backend = bench.retrieval_env.get("EVEROS_INDEX__BACKEND", backend)
    vector = {"name": "LanceDB", "kind": "distribution", "distributions": ["lancedb"]} if backend == "lancedb" else {
        "name": safe_label(backend), "kind": "probe_unavailable"}
    return {"software": [{"package": "everos", "module": "everos"}],
            "storage": [{"name": "SQLite", "kind": "sqlite"}, vector],
            "models": {"memory": role_model(config, "memory", parameters=reasoning_parameters),
                       "embedding": local_model(config.get("embedder_path") or DEFAULT_EMBEDDER_PATH, EMBEDDING_DIMS),
                       "reranker": {"reason": NOT_APPLICABLE}, "native_reader": {"reason": NOT_APPLICABLE}},
            "options": options}
