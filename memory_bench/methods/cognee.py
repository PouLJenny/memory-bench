"""Cognee adapter (docs/spec-p2-adapters.md, "cognee").

Ported from BEAM ``src/answer_probing_questions/cognee_runner.py`` (read only, never
imported). Two layers:

- pure logic (stdlib + memory_bench only): one dated document per session, timestamps,
  receipts, restore checks, evidence;
- SDK layer (``CogneeBackend``): cognee with local LanceDB / Ladybug / SQLite stores and
  the offline bge-small embedder. ``cognee`` and its dependencies are imported only
  inside that layer.

Every store carries the stamp of the build that wrote it (``store_stamp``); a store of another
build is never opened, because cognee migrates its relational database in place.

Backend interface (a fake backend in ``config["_backend"]`` implements the same):
``open(store_dir, dataset, memory_role, reader_role, embedder_path)``,
``add(dataset, text)``, ``cognify(dataset)``,
``counts(dataset) -> {"documents", "graph_nodes", "graph_edges"}``,
``context(dataset, query) -> str``, ``answer(dataset, query) -> str``, ``close()``.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timedelta
import hashlib
import os
from pathlib import Path
import re
import shutil
import sqlite3

from ..dates import parse_time
from ..local_models import Call
from ..source_lookup import Limit, LookupEnd, inside, outcome, run_limited
from ..sources import from_positions, unavailable
from ..telemetry import count_raw_tokens
from .. import paths
from ..types import Evidence, History, Question
from . import store_stamp
from .base import MemoryMethod


ADAPTER_VERSION = "2"
UPSTREAM_PACKAGE = "cognee"
# A literal (memory_bench/environment.py reads it without importing this module): the probe resolves the same
# embedder under the data root (memory_bench/paths.py) as the worker
ENVIRONMENT_PROBE_ENV = ("MEMORY_BENCH_HOME",)
DEFAULT_EMBEDDER_PATH = str(paths.BGE_SMALL)
DEFAULT_HF_HOME = str(paths.DATA_ROOT / "cognee" / "hf")
STEP = timedelta(seconds=1)
FALLBACK_TIME = datetime(2000, 1, 1)
COUNT_FIELDS = ("documents", "graph_nodes", "graph_edges")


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


def assign_times(history: History, tick=lambda: None):
    """Per-message naive-UTC times (1 s step) and the fallback count.

    Each message takes its own time (message.timestamp, else session.date); if that is
    not later than the previous time in the same session it becomes previous + 1 s.
    Without an own time it continues from the previous assigned time + 1 s, or
    2000-01-01 when there is none; only those count as fallback. ``tick`` is called for
    every message and may raise to stop.
    """
    times, fallback, last = [], 0, None
    for session in history.sessions:
        session_times, previous = [], None
        for message in session.messages:
            tick()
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


def build_documents(history: History, tick=lambda: None):
    """One document per non-empty session (cognee_runner.py::_documents):
    ``<ISO date>\\n<role>: <content>`` lines; the date is the session's first message time."""
    times, fallback = assign_times(history, tick)
    documents = []
    for session, session_times in zip(history.sessions, times):
        tick()
        if not session.messages:
            continue
        lines = [f"{m.role}: {m.content}" for m in session.messages]
        documents.append(f"{session_times[0].date().isoformat()}\n" + "\n".join(lines))
    return documents, fallback


def check_counts(history_id, counts, receipt):
    for field in COUNT_FIELDS:
        expected = (receipt or {}).get(field)
        if type(expected) is not int:
            raise ValueError(f"cognee receipt for {history_id} lacks {field}")
        if counts.get(field) != expected:
            raise ValueError(f"cognee store for {history_id}: {field}={counts.get(field)}, receipt says {expected}")


def context_sources(history, hashes, tick=lambda: None):
    """Sources of the recalled context from the content hashes of the documents behind its graph edges (``None``: a
    document the store does not list). The context also holds text that no edge vouches for: always a lower bound."""
    documents, _ = build_documents(history, tick)
    sessions = [index for index, session in enumerate(history.sessions) if session.messages]
    places = {}
    for index, document in zip(sessions, documents):
        tick()
        places.setdefault(hashlib.md5(document.encode("utf-8")).hexdigest(), []).append(index)
    known = [places[value] for value in hashes if value in places]
    reason = ("unknown_ref" if len(known) < len(hashes) else
              "duplicate_session" if any(len(found) > 1 for found in known) else "graph_context")
    if not known:
        return unavailable(reason)
    return from_positions([(s, None) for found in known for s in found], "session", False, reason)


# --------------------------------------------------------------------------- method


class CogneeMethod(MemoryMethod):
    name = "cognee"
    # The reused event loop may resume SDK tasks left pending by an earlier operation.
    background_requests = True

    def __init__(self, config, backend=None):
        config = dict(config or {})
        self.store_root = Path(config["store_root"])
        roles = config.get("llm_roles") or {}
        for role in ("memory", "reader"):
            if not isinstance(roles.get(role), dict) or not roles[role].get("model"):
                raise ValueError(f"cognee requires the '{role}' LLM role")
        self.memory_role = dict(roles["memory"])
        self.reader_role = dict(roles["reader"])
        self.embedder_path = str(config.get("embedder_path") or DEFAULT_EMBEDDER_PATH)
        self.backend = backend if backend is not None else config.get("_backend") or CogneeBackend()
        if isinstance(self.backend, CogneeBackend):
            self.backend.local_calls = self.local_calls
        self._known = set()
        self._open_id = None
        self._history = None  # the one ingested or restored last
        self._upstream = dict(config["_upstream"]) if "_upstream" in config else None  # tests name the build

    def _stamp(self):
        if self._upstream is None:
            self._upstream = store_stamp.installed(UPSTREAM_PACKAGE)
        return store_stamp.stamp(ADAPTER_VERSION, self._upstream)

    def _check_build(self, history_id):
        """Raise StoreVersionMismatch before anything of cognee touches a store another build wrote: the stamp, then
        the version cognee itself recorded beside each dataset, read without cognee."""
        store = self._store_dir(history_id)
        store_stamp.check(store, self._stamp(), "cognee")
        database = store / "system" / "databases" / "cognee_db"
        if not database.is_file():
            return
        version = self._stamp()["version"]
        # immutable: a read-only open of a WAL database would still create its -shm and -wal files in the store
        with _sqlite(inside(database, store, "the relational database"), "ro", immutable=True) as db:
            if "cognee_version" not in _tables(db).get("dataset_database", []):
                return
            recorded = {value for value, in db.execute("SELECT cognee_version FROM dataset_database")} - {None}
        other = sorted(v for v in recorded if not (v == version or str(v).startswith(f"{version}-")))
        if other:
            raise store_stamp.StoreVersionMismatch(
                f"{store_stamp.MISMATCH}: the cognee store {history_id} holds datasets of cognee {other}, "
                f"this is {version}; it is not opened (opening would migrate it)")

    def _store_dir(self, history_id):
        return self.store_root / history_id

    def _open(self, history_id):
        if self._open_id == history_id:
            return
        if self._open_id is not None:
            self.backend.close()
            self._open_id = None
        self._check_build(history_id)
        self.backend.open(str(self._store_dir(history_id)), history_id, dict(self.memory_role),
                          dict(self.reader_role), self.embedder_path)
        self._open_id = history_id

    def ingest(self, history: History) -> dict:
        documents, fallback = build_documents(history)
        if self._open_id is not None:
            self.backend.close()
            self._open_id = None
        store = self._store_dir(history.id)
        # cognee_runner.py: an invalid store is removed before re-import.
        if store.exists():
            shutil.rmtree(store)
        store.mkdir(parents=True)
        store_stamp.write(store, self._stamp())
        self._open(history.id)
        sessions = [session for session in history.sessions if session.messages]
        for session, document in zip(sessions, documents):
            with self.unit("session", session.id,
                           raw_tokens=count_raw_tokens("\n".join(m.content for m in session.messages))):
                self.backend.add(history.id, document)
        if documents:
            with self.phase("settle"):
                self.backend.cognify(history.id)
        counts = self.backend.counts(history.id)
        self._known.add(history.id)
        self._history = history
        receipt = {"adapter_version": ADAPTER_VERSION, "documents_added": len(documents),
                   "fallback_timestamps": fallback}
        receipt.update({field: int(counts[field]) for field in COUNT_FIELDS})
        return receipt

    def restore(self, history: History, receipt: dict) -> None:
        store = self._store_dir(history.id)
        if not store.is_dir():
            raise FileNotFoundError(f"cognee store missing for history {history.id}")
        if (receipt or {}).get("adapter_version") != ADAPTER_VERSION:
            raise ValueError(f"cognee receipt for {history.id} is of adapter version "
                             f"{(receipt or {}).get('adapter_version')!r}, this is {ADAPTER_VERSION}")
        self._open(history.id)
        check_counts(history.id, self.backend.counts(history.id), receipt)
        self._known.add(history.id)
        self._history = history

    def _ready(self, question):
        if question.history_id not in self._known:
            raise KeyError(f"cognee history not ingested or restored: {question.history_id}")
        self._open(question.history_id)

    def recall(self, question: Question) -> Evidence:
        self._ready(question)
        context = self.backend.context(question.history_id, question.text)
        return Evidence(text=context, items=[{"text": context}])

    def native_answer(self, question: Question):
        self._ready(question)
        return self.backend.answer(question.history_id, question.text)

    def source_lookup(self, question: Question, evidence: Evidence, timeout_seconds: float = 60.0):
        """The sessions behind the graph edges of the recalled context: the same search again, with its provenance."""
        key = question.history_id
        if self._open_id != key or self._history is None or self._history.id != key:
            return outcome("unavailable", "store_not_open")
        try:
            limit = Limit(timeout_seconds)
            hashes = self.backend.edge_documents(key, question.text, evidence.text, limit.left())
            sources = context_sources(self._history, hashes, limit.check)
            limit.check()
        except LookupEnd as end:
            return end.result()
        return outcome("ok", items=[{"index": 0, "sources": sources}])

    def close(self):
        if self._open_id is not None:
            self.backend.close()
            self._open_id = None

    # ----------------------------------------------------------- source-lookup-check (a copy of the store)
    def _database(self, history_id):
        path = self._store_dir(history_id) / "system" / "databases" / "cognee_db"
        if not path.is_file():
            raise FileNotFoundError(f"cognee store for {history_id} has no relational database")
        return inside(path, self._store_dir(history_id), "the relational database")

    def relocate_store(self, history_id, original_root, apply=True):
        """Make a copied store use its own files: cognee keeps absolute paths of the original in its tables.
        Raises OutsideCopy before any change; with apply=False it only looks. A copy of another build is refused
        (StoreVersionMismatch) before even a read-only open of its database."""
        self._check_build(history_id)
        old, new = f"{original_root}/", f"{self.store_root}/"
        database, store = self._database(history_id), self._store_dir(history_id)
        for suffix in ("-wal", "-shm", "-journal"):  # sqlite writes and removes these beside it
            inside(f"{database}{suffix}", store, "the relational database")
        changes = []
        with _sqlite(database, "ro") as db:
            for table, columns in _tables(db).items():
                for column in columns:
                    where = f"typeof({_quoted(column)}) = 'text' AND instr({_quoted(column)}, ?) > 0"
                    changes.append((f"UPDATE {_quoted(table)} SET {_quoted(column)} = replace({_quoted(column)}, ?, ?) "
                                    f"WHERE {where}", (old, new, old)))
                    for value, in db.execute(f"SELECT {_quoted(column)} FROM {_quoted(table)} WHERE {where}", (old,)):
                        for path in _paths(value, old):
                            inside(new + path.removeprefix(old), store, "a recorded path")
        for name, path in self.planned_locations(history_id).items():
            inside(path.replace(old, new), store, name)
        if apply:
            with _sqlite(database) as db:
                for statement, values in changes:
                    db.execute(statement, values)
                db.commit()

    def planned_locations(self, history_id):
        """Where opening the store would go, read without cognee."""
        with _sqlite(self._database(history_id), "ro") as db:
            rows = db.execute("SELECT vector_database_url, graph_database_url, graph_database_name FROM dataset_database").fetchall()
        found = {"relational": str(self._database(history_id))}
        for index, (vector, graph_url, graph_name) in enumerate(rows):
            # The graph file is joined to the system directory: an absolute name would replace it.
            found[f"vector {index}"], found[f"graph {index}"] = vector, str(self._database(history_id).parent / graph_name)
            if graph_url:
                found[f"graph url {index}"] = graph_url
        return found

    def store_locations(self, history_id):
        """What the connected engines themselves say."""
        self._open(history_id)
        return self.backend.locations(history_id)

    def store_state(self, history_id):
        self._open(history_id)
        state = {}
        with _sqlite(self._database(history_id), "ro") as db:
            for table in _tables(db):
                rows = sorted(repr(row) for row in db.execute(f"SELECT * FROM {_quoted(table)}"))
                state[table] = [len(rows), hashlib.md5("\n".join(rows).encode("utf-8", "surrogatepass")).hexdigest()]
        state["graph"] = self.backend.counts(history_id)
        files = [(str(p.relative_to(self.store_root)), p.stat().st_size)
                 for p in (self._store_dir(history_id) / "system").rglob("*.lance/**/*") if p.is_file()]
        state["vector files"] = [len(files), hashlib.md5(repr(sorted(files)).encode("utf-8")).hexdigest()]
        return state


def _paths(value, root):
    """The paths under ``root/`` in a text: all of it when it is one path or file URL, else each up to a quote or blank."""
    whole = value.removeprefix("file://")
    return [whole] if whole.startswith(root) else re.findall(re.escape(root) + r"""[^\s"']*""", value)


@contextmanager
def _sqlite(path, mode="rw", immutable=False):
    db = sqlite3.connect(f"{Path(path).as_uri()}?mode={mode}{'&immutable=1' if immutable else ''}", uri=True)
    try:
        yield db
    finally:
        db.close()


def _quoted(name):
    return '"' + name.replace('"', '""') + '"'


def _tables(db):
    names = [name for name, in db.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'")]
    return {name: [row[1] for row in db.execute(f"PRAGMA table_info({_quoted(name)})")] for name in names}


def create(config) -> MemoryMethod:
    return CogneeMethod(config)


# --------------------------------------------------------------------------- SDK layer

EMBEDDING_DIMS = 384
_LOCAL_ENGINES = {}
_SDK_ENV = {
    "TELEMETRY_DISABLED": "1",
    "HF_HOME": DEFAULT_HF_HOME,
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "LITELLM_LOCAL_MODEL_COST_MAP": "True",
    "COGNEE_TRACING_ENABLED": "false",
    "CACHING": "false",
    "AUTO_FEEDBACK": "false",
}


class _LocalTokenizer:
    """cognee_runner.py LocalTokenizer."""

    def __init__(self, tokenizer, lock):
        self.tokenizer = tokenizer
        self._lock = lock

    def extract_tokens(self, text):
        with self._lock:
            return self.tokenizer.encode(text, add_special_tokens=False, truncation=False)

    def count_tokens(self, text):
        return len(self.extract_tokens(text))

    def decode_single_token(self, token):
        with self._lock:
            return self.tokenizer.decode([token])


class _LocalEmbeddingEngine:
    """cognee_runner.py LocalEmbeddingEngine: Cognee EmbeddingEngine protocol over the
    offline SentenceTransformer."""

    input_limit_source = "local SentenceTransformer max_seq_length"

    def __init__(self, path, local_calls=None):
        import threading

        from sentence_transformers import SentenceTransformer
        from cognee.infrastructure.databases.vector.embeddings.input_limit import init_input_limit

        self.model = str(Path(path).expanduser().resolve())
        if not Path(self.model).is_dir():
            raise FileNotFoundError(f"Local embedder directory not found: {self.model}")
        self._local_calls = local_calls
        with Call(local_calls, "embed", phase="load", model=self.model, device="cpu"):
            self.encoder = SentenceTransformer(self.model, device="cpu", local_files_only=True)
        self._lock = threading.Lock()
        with self._lock:
            self.tokenizer = _LocalTokenizer(self.encoder.tokenizer, self._lock)
            if self.encoder.get_sentence_embedding_dimension() != EMBEDDING_DIMS:
                raise ValueError("The local bge-small embedder must produce 384 dimensions")
        init_input_limit(self, None)

    def _encode_and_count(self, text):
        with self._lock:
            # Inside the lock: waiting for it is not work of the model.
            with Call(self._local_calls, "embed", model=self.model, texts=lambda: len(text), device="cpu") as call:
                vectors = self.encoder.encode(text, normalize_embeddings=True)
                call.stop()
                tokenizer = self.encoder.tokenizer
                call.tokens = tokens = sum(
                    len(tokenizer.encode(t, truncation=True, max_length=self.encoder.max_seq_length)) for t in text)
        return vectors, tokens

    async def embed_text(self, text):
        import asyncio

        from cognee.infrastructure.databases.vector.embeddings.EmbeddingEngine import EmbeddingResult

        vectors, tokens = await asyncio.to_thread(self._encode_and_count, text)
        vectors = vectors.tolist()
        if len(vectors) != len(text) or any(len(v) != EMBEDDING_DIMS for v in vectors):
            raise ValueError("Invalid local embedding dimensions or batch length")
        return EmbeddingResult(vectors, tokens=tokens)

    def get_vector_size(self):
        return EMBEDDING_DIMS

    def get_batch_size(self):
        return 32

    async def input_limit(self):
        import asyncio

        return await asyncio.to_thread(self._get_max_seq_length)

    def _get_max_seq_length(self):
        with self._lock:
            return self.encoder.get_max_seq_length()


def _register_embedding_engine(engine):
    """cognee_runner.py::_register_embedding_engine: serve provider
    ``beam_sentence_transformers`` from the local engine."""
    import importlib

    module = importlib.import_module("cognee.infrastructure.databases.vector.embeddings.get_embedding_engine")
    _LOCAL_ENGINES[engine.model] = engine
    if getattr(module.create_embedding_engine, "_beam_local_provider", False):
        return
    original = module.create_embedding_engine

    def create_engine(provider, model, *args, **kwargs):
        if provider == "beam_sentence_transformers":
            if model not in _LOCAL_ENGINES:
                _LOCAL_ENGINES[model] = _LocalEmbeddingEngine(model, engine._local_calls)
            return _LOCAL_ENGINES[model]
        return original(provider, model, *args, **kwargs)

    create_engine._beam_local_provider = True
    module.create_embedding_engine = create_engine


@contextmanager
def _offline_graph_extensions():
    """cognee_runner.py::_offline_graph_extensions: Ladybug's bundled JSON extension,
    fail instead of installing online."""
    from cognee_db_workers import _kuzu_helpers as helpers

    original_load = helpers.load_json_extension
    original_install = helpers.install_json_extension_local

    def load(execute):
        try:
            execute("LOAD EXTENSION JSON;")
            return
        except Exception as error:
            if "not been installed" not in str(error):
                raise
        path = helpers.bundled_json_extension_path(execute)
        if path is None:
            raise RuntimeError("Ladybug's bundled JSON extension is missing; run scripts/cognee-setup.sh --check")
        escaped = path.replace("\\", "/").replace("'", "''")
        execute(f"LOAD EXTENSION '{escaped}';")

    helpers.load_json_extension = load
    helpers.install_json_extension_local = lambda *args, **kwargs: None
    try:
        yield
    finally:
        helpers.load_json_extension = original_load
        helpers.install_json_extension_local = original_install


def _role_config(role, role_name):
    """cognee_runner.py::_role_config; the key comes only from the role's env variable."""
    if not isinstance(role, dict) or not role.get("model"):
        raise ValueError("Each LLM role requires a model")
    key_env = role.get("api_key_env") or "OPENAI_API_KEY"
    api_key = os.getenv(key_env)
    if not isinstance(api_key, str) or not api_key.strip():
        raise ValueError(f"Missing API key for {role_name}: set {key_env}")
    from cognee.infrastructure.llm.config import LLMConfig
    from ..environment import reasoning_parameters

    extra = dict(role.get("extra_body") or {})
    extra.update(reasoning_parameters(role))
    return LLMConfig(
        llm_provider="openai", llm_model=role["model"],
        llm_endpoint=role.get("base_url") or "https://api.openai.com/v1",
        llm_api_key=api_key,
        structured_output_framework="litellm_native",
        fallback_model="", fallback_api_key="", fallback_endpoint="",
        llm_extraction_model="", llm_extraction_provider="", llm_extraction_endpoint="", llm_extraction_api_key=None,
        llm_summarization_model="", llm_summarization_provider="", llm_summarization_endpoint="",
        llm_summarization_api_key=None,
        llm_query_model="", llm_query_provider="", llm_query_endpoint="", llm_query_api_key=None,
        llm_args={"custom_llm_provider": "openai", "extra_body": extra},
    )


def _configure_store(cognee, root, engine, memory):
    """cognee_runner.py::_configure_store with system/data/cache/logs under ``root``."""
    from cognee.base_config import get_base_config

    cognee.config.set_vector_db_provider("lancedb")
    cognee.config.set_vector_db_subprocess_enabled(False)
    cognee.config.set_graph_database_provider("ladybug")
    cognee.config.set_graph_database_subprocess_enabled(False)
    cognee.config.system_root_directory(str(root / "system"))
    cognee.config.data_root_directory(str(root / "data"))
    base = get_base_config()
    base.cache_root_directory = str(root / "cache")
    base.logs_root_directory = str(root / "logs")
    cognee.config.set_relational_db_config({"db_provider": "sqlite", "db_name": "cognee_db"})
    cognee.config.set_embedding_config({
        "embedding_provider": "beam_sentence_transformers", "embedding_model": engine.model,
        "embedding_dimensions": EMBEDDING_DIMS,
    })
    cognee.config.set_llm_config(memory.model_dump(exclude_none=True))


async def _close_engines():
    """cognee_runner.py::_close_engines: release native file locks."""
    from cognee.infrastructure.databases.graph.get_graph_engine import _create_graph_engine
    from cognee.infrastructure.databases.vector.create_vector_engine import _create_vector_engine
    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.infrastructure.databases.relational.create_relational_engine import create_relational_engine

    for factory in (_create_graph_engine, _create_vector_engine):
        factory.cache_clear()
        await factory.cache_await_closed()
    await get_relational_engine().engine.dispose()
    create_relational_engine.cache_clear()


async def _disable_sessions():
    """cognee_runner.py::_disable_sessions."""
    from cognee.infrastructure.databases.cache.config import get_cache_config
    from cognee.infrastructure.databases.cache.get_cache_engine import close_cache_engine

    await close_cache_engine()
    config = get_cache_config()
    config.caching = False
    config.auto_feedback = False


def _search_text(result):
    """cognee_runner.py::_answer_text, also accepting a list of context strings."""
    while isinstance(result, list) and len(result) == 1:
        result = result[0]
    if isinstance(result, dict):
        if result.get("error"):
            raise RuntimeError(f"Cognee search failed for the dataset: {result['error']}")
        return _search_text(result.get("search_result"))
    if isinstance(result, list) and all(isinstance(item, str) for item in result):
        return "\n".join(result)
    if not isinstance(result, str):
        raise TypeError(f"Cognee search returned non-text content: {type(result).__name__}")
    return result


_IN_LOOKUP = ContextVar("memory_bench_source_lookup", default=False)
_HISTORY_ENV = "COGNEE_LOG_SEARCH_HISTORY"


@contextmanager
def _unrecorded():
    """A search inside a source lookup leaves no row behind. Cognee records every search twice: in its operation
    ledger, which has no switch, and in its search history. The ledger's writer is replaced for the time of the
    lookup; only a call made by the lookup itself is dropped (`_IN_LOOKUP` belongs to its task and what that starts),
    work left over from an earlier operation still writes its rows. If the writer cannot be put back, LookupEnd
    ("failed", "restore_failed")."""
    import importlib

    # By module name: the package exports a function under the same name.
    record = importlib.import_module("cognee.modules.operations.record_operation")
    original = getattr(record, "_write_operation_row", None)
    if not callable(original):
        raise LookupEnd("unavailable", "ledger_writer_missing")

    async def write(*args, **kwargs):
        if not _IN_LOOKUP.get():
            return await original(*args, **kwargs)

    previous = os.environ.get(_HISTORY_ENV)

    def put_back():
        """Whether everything is as it was. A writer that someone else replaced or removed is left alone."""
        try:
            if previous is None:
                os.environ.pop(_HISTORY_ENV, None)
            else:
                os.environ[_HISTORY_ENV] = previous
            if getattr(record, "_write_operation_row", None) is write:
                record._write_operation_row = original
            return (getattr(record, "_write_operation_row", None) is original
                    and os.environ.get(_HISTORY_ENV) == previous)
        except Exception:
            return False

    try:
        record._write_operation_row = write
        os.environ[_HISTORY_ENV] = "false"
        yield
    except BaseException as error:
        if not put_back() and isinstance(error, Exception):
            raise LookupEnd("failed", "restore_failed") from error
        raise
    if not put_back():
        raise LookupEnd("failed", "restore_failed")


class CogneeBackend:
    """Cognee SDK over one store directory at a time (mirrors cognee_runner.py::_run_chat)."""

    local_calls = None  # the method's recorder of local model calls

    def __init__(self):
        self._loop = None
        self._cognee = None
        self._dataset = None
        self._memory = None
        self._reader = None
        self._engine = None
        self._extensions = None
        self._saved_env = None

    def _run(self, coroutine):
        return self._loop.run_until_complete(coroutine)

    def open(self, store_dir, dataset, memory_role, reader_role, embedder_path):
        import asyncio

        if self._cognee is not None:
            self.close()
        root = Path(store_dir)
        root.mkdir(parents=True, exist_ok=True)
        environment = dict(_SDK_ENV, COGNEE_LOGS_DIR=str(root / "logs"))
        self._saved_env = {key: os.environ.get(key) for key in environment}
        os.environ.update(environment)
        self._loop = asyncio.new_event_loop()
        try:
            resolved = str(Path(embedder_path).expanduser().resolve())
            if self._engine is None or self._engine.model != resolved:
                self._engine = _LocalEmbeddingEngine(embedder_path, self.local_calls)
            import cognee

            _register_embedding_engine(self._engine)
            self._extensions = _offline_graph_extensions()
            self._extensions.__enter__()
            self._memory = _role_config(memory_role, "memory")
            self._reader = _role_config(reader_role, "reader")
            self._run(_disable_sessions())
            _configure_store(cognee, root, self._engine, self._memory)
            self._cognee = cognee
        except BaseException:
            self._teardown()
            raise
        self._dataset = dataset

    def _check(self, dataset):
        if self._cognee is None or dataset != self._dataset:
            raise RuntimeError(f"cognee dataset {dataset!r} is not open")
        return self._cognee

    def add(self, dataset, text):
        cognee = self._check(dataset)
        self._run(cognee.add(text, dataset_name=dataset))

    def cognify(self, dataset):
        cognee = self._check(dataset)
        self._run(cognee.cognify(datasets=[dataset], llm_config=self._memory, extractor="llm"))

    def counts(self, dataset):
        cognee = self._check(dataset)
        return self._run(self._counts(cognee, dataset))

    @staticmethod
    async def _counts(cognee, dataset):
        """cognee_runner.py::_snapshot: dataset present, every document's cognify
        pipeline complete, and the graph cardinality."""
        from cognee.context_global_variables import set_database_global_context_variables
        from cognee.infrastructure.databases.graph import get_graph_engine
        from cognee.modules.pipelines.models.DataItemStatus import is_item_stamped
        from cognee.modules.users.methods import get_default_user
        from cognee.shared.pipeline_names import COGNIFY_PIPELINE_NAME

        found = [d for d in await cognee.datasets.list_datasets() if d.name == dataset]
        if len(found) != 1:
            raise ValueError("Missing history dataset")
        [item] = found
        rows = await cognee.datasets.list_data(item.id)
        for row in rows:
            if not is_item_stamped(row, COGNIFY_PIPELINE_NAME, item.id):
                raise ValueError("Document cognify pipeline is incomplete")
        async with set_database_global_context_variables(item.id, (await get_default_user()).id):
            nodes, edges = await (await get_graph_engine()).get_graph_counts()
        return {"documents": len(rows), "graph_nodes": int(nodes), "graph_edges": int(edges)}

    def _search(self, dataset, query, **options):
        cognee = self._check(dataset)
        return _search_text(self._run(cognee.search(
            query_text=query, datasets=[dataset], llm_config=self._reader, **options)))

    def context(self, dataset, query):
        from cognee.modules.search.types import SearchType

        return self._search(dataset, query, query_type=SearchType.GRAPH_COMPLETION, only_context=True)

    def edge_documents(self, dataset, query, expected, seconds):
        """Content hash of every document behind the graph edges that `context` used for `query`."""
        cognee = self._check(dataset)
        try:
            with _unrecorded():
                return run_limited(self._loop, self._edge_documents(cognee, dataset, query, expected), seconds)
        except Exception:
            # Cancelling does not stop an encoding that has begun on its thread; the next recall needs the model.
            with self._engine._lock:
                pass
            raise

    async def _edge_documents(self, cognee, dataset, query, expected):
        from uuid import UUID

        from cognee.modules.provenance.edge_evidence.lookup import get_edge_sources
        from cognee.modules.search.types import SearchType

        _IN_LOOKUP.set(True)
        [found] = await cognee.search(
            query_text=query, datasets=[dataset], llm_config=self._reader, query_type=SearchType.GRAPH_COMPLETION,
            only_context=True, verbose=True, include_references=True)
        # Without `verbose`, only_context returns the prompt around the context when there is one.
        text = found.get("user_prompt_result")
        if text is None:
            text = found.get("context_result")
        if _search_text({"error": found.get("error"), "search_result": text}) != expected:
            raise LookupEnd("mismatch", "text_differs")
        edges = sorted({str(e["artifact_id"]) for e in found.get("evidence") or [] if e.get("kind") == "graph_edge"})
        if not edges:
            return []
        dataset_id = UUID(str(found["dataset_id"]))
        behind = {str(row.data_id) for row in await get_edge_sources(dataset_id, [UUID(edge) for edge in edges])}
        documents = {str(row.id): row.content_hash for row in await cognee.datasets.list_data(dataset_id)}
        return [documents.get(id) for id in sorted(behind)]

    def locations(self, dataset):
        cognee = self._check(dataset)
        return self._run(self._locations(cognee, dataset))

    @staticmethod
    async def _locations(cognee, dataset):
        from cognee.context_global_variables import set_database_global_context_variables
        from cognee.infrastructure.databases.graph import get_graph_engine
        from cognee.infrastructure.databases.relational import get_relational_engine
        from cognee.infrastructure.databases.vector import get_vector_engine
        from cognee.modules.users.methods import get_default_user

        [item] = [d for d in await cognee.datasets.list_datasets() if d.name == dataset]
        async with set_database_global_context_variables(item.id, (await get_default_user()).id):
            graph, vector = await get_graph_engine(), get_vector_engine()
            return {"relational": str(get_relational_engine().engine.url.database),
                    "vector": str(getattr(vector, "url", None)), "graph": str(getattr(graph, "db_path", None))}

    def answer(self, dataset, query):
        # cognee_runner.py native answering: no query_type, cognee's default applies.
        return self._search(dataset, query)

    def _teardown(self):
        try:
            if self._loop is not None and self._cognee is not None:
                self._run(_close_engines())
        finally:
            self._cognee = None
            self._dataset = None
            if self._extensions is not None:
                self._extensions.__exit__(None, None, None)
                self._extensions = None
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


def environment_probe(config, deadline):
    from ..environment import NOT_APPLICABLE, local_model, reasoning_parameters, role_model

    upstream = store_stamp.installed(UPSTREAM_PACKAGE)
    software = {"package": UPSTREAM_PACKAGE, "source": "deployment_record", "version": upstream["version"],
                "commit": upstream["commit"]}
    if upstream["commit"] is not None:  # the record of exactly this install lists its patches
        software["patches"] = list(store_stamp.install_record().get("patches") or [])
    return {"software": [software],
            "storage": [{"name": "LanceDB", "kind": "distribution", "distributions": ["lancedb"]},
                        {"name": "Ladybug", "kind": "distribution", "distributions": ["ladybug"]},
                        {"name": "SQLite", "kind": "sqlite"}],
            "models": {"memory": role_model(config, "memory", parameters=reasoning_parameters),
                       "native_reader": role_model(config, "reader", parameters=reasoning_parameters),
                       "embedding": local_model(config.get("embedder_path") or DEFAULT_EMBEDDER_PATH, EMBEDDING_DIMS),
                       "reranker": {"reason": NOT_APPLICABLE}},
            "options": {"search_type": "GRAPH_COMPLETION", "native_search_type": "HYBRID_COMPLETION"}}
