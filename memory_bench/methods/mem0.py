"""mem0 adapter (docs/spec-p2-adapters.md, "mem0" + 补充 2).

Two layers:

* Pure logic (this module's top level, stdlib + memory_bench only): pairing
  messages into add units within each session, timestamps, add metadata,
  receipt, restore checks and evidence rendering.
* SDK layer (``Mem0Backend``): a local mem0 ``Memory`` with an on-disk Qdrant
  collection and a SQLite history under ``store_root/<history.id>/``. ``mem0``
  is imported only inside that class, never at module level.

Backend interface (the fake used in tests implements the same methods):

* ``open(store_dir, run_id, llm_role, embedder_path)``.
* ``add(messages, run_id, metadata)``: ``messages`` is a list of
  ``{role, content}``; one ``Memory.add(infer=True)`` call.
* ``count(run_id) -> int``: memories the framework holds for the run; raises if
  the collection does not exist.
* ``search(query, run_id, limit) -> list[dict]``: dicts with ``memory`` and
  optionally ``score``, ``created_at`` and ``metadata`` (the add metadata).
* ``close()``.

One difference from stock mem0 (docs/spec-p2-adapters.md, "补充 7"): the extraction prompt of each add is dated with
the conversation, not with the day of the run.
"""

from contextlib import contextmanager
from datetime import datetime, timedelta
import importlib
import inspect
import os
from pathlib import Path
import shutil
import threading

from .. import paths
from ..dates import fmt_utc, parse_time
from ..local_models import Call, Hooks, device_of, first, size, timed_iter
from ..sources import make_sources, unavailable
from ..telemetry import count_raw_tokens
from ..types import Evidence
from .base import MemoryMethod

ADAPTER_VERSION = "2"

DEFAULT_EMBEDDER_PATH = str(paths.BGE_SMALL)
DEFAULT_TOP_K = 100
EMBEDDING_DIMS = 384
SPACY_MODEL, BM25_MODEL = "en_core_web_sm", "Qdrant/bm25"  # fixed in mem0's source
COLLECTION_NAME = "beam"
OPENAI_BASE_URL = "https://api.openai.com/v1"
CONTEXT_TOKEN_LIMIT = 29000
TIME_STEP = timedelta(seconds=1)
FALLBACK_TIME = datetime(2000, 1, 1)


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


def add_units(history):
    """Add units in order: ``(messages, metadata, is_pair)``.

    Within one session, a user message directly followed by an assistant
    message forms a pair; every other message is added alone. Pairs never
    cross sessions.
    """
    units = []
    for session_index, (session, times) in enumerate(zip(history.sessions, message_times(history))):
        msgs, i, number = session.messages, 0, 0
        while i < len(msgs):
            pair = msgs[i].role == "user" and i + 1 < len(msgs) and msgs[i + 1].role == "assistant"
            group = msgs[i:i + 2] if pair else msgs[i:i + 1]
            number += 1
            units.append((
                [{"role": m.role, "content": m.content} for m in group],
                {"session_index": session_index, "pair_number": number, "timestamp": fmt_utc(times[i][0])},
                pair,
            ))
            i += len(group)
    return units


def pair_positions(history):
    """``{(session_index, pair_number): [message offsets]}`` of the add units, in add order,
    as ``add_units`` builds them (the first key is the history's first add)."""
    positions = {}
    for session_index, session in enumerate(history.sessions):
        msgs, i, number = session.messages, 0, 0
        while i < len(msgs):
            pair = msgs[i].role == "user" and i + 1 < len(msgs) and msgs[i + 1].role == "assistant"
            size = 2 if pair else 1
            number += 1
            positions[(session_index, number)] = list(range(i, i + size))
            i += size
    return positions


def result_sources(result, pairs):
    """Sources of one search result: the add pair recorded in its metadata.

    mem0 2.2.1 only adds memories while ingesting: ``main.py:1031-1037`` copies the
    add's metadata and sets ``updated_at`` to ``created_at``; ``_update_memory``
    (``:2052``) runs only for an explicit ``update()`` (``:1879``). A differing or
    missing ``updated_at`` is ``updated_memory``.

    Each extraction prompt also holds up to 10 earlier messages of the run
    (``main.py:921-922``, ``storage.py:298-313``; every add stores its messages,
    ``main.py:990,1044,1073,1207``) and up to 10 of its existing memories
    (``main.py:926-940``), passed to ``generate_additive_extraction_prompt``
    (``main.py:950-955``, ``configs/prompts.py:1036-1039``). Only the history's
    first add (a fresh store) sees neither; any later add is ``prior_context``.
    """
    metadata = result.get("metadata")
    if pairs is None or not isinstance(metadata, dict):
        return unavailable("positions_unavailable")
    key = (metadata.get("session_index"), metadata.get("pair_number"))
    if not all(type(value) is int for value in key):
        return unavailable("positions_unavailable")
    if key not in pairs:
        return unavailable("unknown_ref")
    refs = [{"session": key[0], "messages": pairs[key]}]
    created, updated = result.get("created_at"), result.get("updated_at")
    if updated is None or updated != created:
        return make_sources(refs, "pair", False, "updated_memory")
    if key != next(iter(pairs)):
        return make_sources(refs, "pair", False, "prior_context")
    return make_sources(refs, "pair", True)


def _result_time(result):
    metadata = result.get("metadata")
    if isinstance(metadata, dict) and metadata.get("timestamp"):
        return metadata["timestamp"]
    return result.get("created_at") or None


def render_evidence(results, pairs=None):
    """BEAM's mem0 context (memories joined by newlines), each prefixed with ``[time]`` when known.

    ``pairs`` is ``pair_positions(history)``; without it items have no positions.
    """
    context, items = "", []
    for index, result in enumerate(results):
        text = result.get("memory") or ""
        date = _result_time(result)
        if index:
            context += "\n"
        context += f"[{date}] {text}" if date else text
        item = {"text": text}
        if date:
            item["timestamp"] = str(date)
        if result.get("score") is not None:
            item["score"] = result["score"]
        item["sources"] = result_sources(result, pairs)
        items.append(item)
        if len(context) // 3.5 >= CONTEXT_TOKEN_LIMIT:
            break
    return Evidence(context, items)


class Mem0Method(MemoryMethod):
    name = "mem0"

    def __init__(self, config=None, backend=None):
        self.config = dict(config or {})
        self._backend = backend if backend is not None else self.config.pop("_backend", None)
        self.config.pop("_backend", None)
        if "store_root" not in self.config:
            raise ValueError("mem0 requires config['store_root']")
        self.store_root = Path(self.config["store_root"])
        roles = self.config.get("llm_roles") or {}
        if not isinstance(roles.get("memory"), dict):
            raise ValueError("mem0 requires the 'memory' LLM role")
        self.llm_role = roles["memory"]
        self.embedder_path = str(self.config.get("embedder_path") or DEFAULT_EMBEDDER_PATH)
        self.top_k = int(self.config.get("top_k", DEFAULT_TOP_K))
        self._open_key = None
        self._pairs = {}  # history id -> pair_positions, set by ingest and restore

    # ------------------------------------------------------------ store handling
    def _backend_obj(self):
        if self._backend is None:
            self._backend = Mem0Backend(self.config)
            self._backend.local_calls = self.local_calls
        return self._backend

    def _store_dir(self, key):
        return self.store_root / key

    def _close_open(self):
        if self._open_key is not None:
            self._open_key = None
            self._backend_obj().close()

    def _ensure_open(self, key):
        if self._open_key == key:
            return
        store_dir = self._store_dir(key)
        if not store_dir.is_dir():
            raise FileNotFoundError(f"mem0 store for {key} does not exist: {store_dir}")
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
        self._ensure_open(key)
        backend = self._backend_obj()
        units = add_units(history)
        for index, (messages, metadata, _) in enumerate(units):
            with self.unit("pair", str(index),
                           raw_tokens=count_raw_tokens("\n".join(m["content"] for m in messages))):
                backend.add(messages, key, metadata)
        memories = backend.count(key)
        if type(memories) is not int:
            raise TypeError("mem0 memory count is not an integer")
        fallbacks = sum(1 for times in message_times(history) for _, fallback in times if fallback)
        self._pairs[key] = pair_positions(history)
        return {
            "pairs": sum(1 for _, _, pair in units if pair),
            "adds": len(units),
            "memories": memories,
            "fallback_timestamps": fallbacks,
            "adapter_version": ADAPTER_VERSION,
        }

    def restore(self, history, receipt):
        key = history.id
        if receipt.get("adapter_version") != ADAPTER_VERSION:
            raise RuntimeError(f"mem0 run {key} was built by adapter {receipt.get('adapter_version')!r}, "
                               f"this is {ADAPTER_VERSION}; build it again in a fresh cache")
        if not self._store_dir(key).is_dir():
            raise FileNotFoundError(f"mem0 store for {key} does not exist")
        self._ensure_open(key)
        memories = self._backend_obj().count(key)
        if memories != receipt.get("memories"):
            raise RuntimeError(f"mem0 run {key} holds {memories} memories, receipt says {receipt.get('memories')}")
        self._pairs[key] = pair_positions(history)

    def recall(self, question):
        key = question.history_id
        self._ensure_open(key)
        return render_evidence(self._backend_obj().search(question.text, key, self.top_k), self._pairs.get(key))

    def native_answer(self, question):
        return None

    def close(self):
        self._close_open()


def create(config=None):
    return Mem0Method(config)


# ---------------------------------------------------------------------- observation date
# Memory.add builds its extraction prompt without ``timestamp`` (memory/main.py:950-955), so mem0 2.2.1 takes the
# system date as the Observation Date (configs/prompts.py, _resolve_dates) and resolves "yesterday" against the day of
# the run. The name memory/main.py calls is wrapped while an add is under way; the date is that of the calling thread.
_PROMPT_FUNCTION = "generate_additive_extraction_prompt"
_prompt_lock = threading.Lock()
_prompt_scope = threading.local()
_prompt_patch = None  # [original, wrapper, adds under way]


def _dated_wrapper(original):
    def wrapper(*args, **kwargs):
        timestamp = getattr(_prompt_scope, "timestamp", None)
        if timestamp is None:  # not one of our adds
            return original(*args, **kwargs)
        if args or "timestamp" in kwargs or "current_date" in kwargs:
            raise RuntimeError(f"mem0 changed how it calls {_PROMPT_FUNCTION}: expected keywords without dates")
        # The history is replayed as if each add were made on the day of the conversation: that day is also today.
        prompt = original(timestamp=timestamp, current_date=timestamp[:10], **kwargs)
        if f"## Observation Date\n{timestamp}\n" not in prompt:
            raise RuntimeError(f"mem0's {_PROMPT_FUNCTION} did not put the conversation date into the prompt")
        _prompt_scope.built = True
        return prompt
    return wrapper


def _install_prompt_wrapper():
    """Called with the lock held. Raises unless upstream is what the wrapper was written for."""
    global _prompt_patch
    upstream = importlib.import_module("mem0.memory.main")
    found = getattr(upstream, _PROMPT_FUNCTION, None)
    if _prompt_patch is None:
        original = getattr(importlib.import_module("mem0.configs.prompts"), _PROMPT_FUNCTION, None)
        if found is None or found is not original:
            raise RuntimeError(f"mem0.memory.main.{_PROMPT_FUNCTION} is not the function of mem0.configs.prompts")
        parameters = inspect.signature(original).parameters
        keywords = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        if any(name not in parameters or parameters[name].kind not in keywords
               for name in ("timestamp", "current_date")):
            raise RuntimeError(f"mem0's {_PROMPT_FUNCTION} does not take timestamp and current_date")
        wrapper = _dated_wrapper(original)
        setattr(upstream, _PROMPT_FUNCTION, wrapper)
        _prompt_patch = [original, wrapper, 0]
    elif found is not _prompt_patch[1]:
        raise RuntimeError(f"mem0.memory.main.{_PROMPT_FUNCTION} was replaced during an add")
    _prompt_patch[2] += 1
    return upstream


@contextmanager
def _observed_at(timestamp):
    """Date the extraction prompt of the add made inside with ``timestamp``; an add that returns without having
    built the prompt is an error. Every sync ``add(infer=True)`` of mem0 2.2.1 builds it, also without any text."""
    global _prompt_patch
    with _prompt_lock:
        upstream = _install_prompt_wrapper()
    _prompt_scope.timestamp, _prompt_scope.built = timestamp, False
    try:
        yield
        if not _prompt_scope.built:
            raise RuntimeError(f"mem0 added without calling {_PROMPT_FUNCTION}; "
                               "the conversation date did not reach the extraction prompt")
    finally:
        _prompt_scope.timestamp = None
        with _prompt_lock:
            _prompt_patch[2] -= 1
            if not _prompt_patch[2]:
                original, wrapper, _ = _prompt_patch
                _prompt_patch = None
                if getattr(upstream, _PROMPT_FUNCTION, None) is wrapper:
                    setattr(upstream, _PROMPT_FUNCTION, original)


# ---------------------------------------------------------------------- SDK layer
class _TimedNlp:
    """A spaCy pipeline whose calls are timed; everything else is the pipeline itself."""

    def __init__(self, nlp, calls):
        self._nlp, self._calls = nlp, calls

    def __call__(self, *args, **kwargs):
        with Call(self._calls, "nlp", model=SPACY_MODEL, texts=1, device="cpu"):
            return self._nlp(*args, **kwargs)

    def pipe(self, texts, *args, **kwargs):
        return timed_iter(self._calls, self._nlp.pipe(texts, *args, **kwargs), "nlp", model=SPACY_MODEL,
                          texts=lambda: size(texts), device="cpu")

    def __getattr__(self, name):
        return getattr(self._nlp, name)


class _TimedSparse:
    """fastembed's BM25 encoder, likewise."""

    def __init__(self, encoder, calls):
        self._encoder, self._calls = encoder, calls

    def embed(self, documents, *args, **kwargs):
        return timed_iter(self._calls, self._encoder.embed(documents, *args, **kwargs), "sparse_embed", model=BM25_MODEL,
                          texts=lambda: size(documents), device="cpu")

    def __getattr__(self, name):
        return getattr(self._encoder, name)


class Mem0Backend:
    """Real backend: local mem0 ``Memory`` as in BEAM's mem0_runner."""

    local_calls = None  # the method's recorder of local model calls

    def __init__(self, config):
        self.mem0_home = config.get("mem0_home")
        self._memory = None
        self._hooks = None

    @contextmanager
    def _timed_loading(self, embedder_path):
        """Time the embedder that mem0 loads while its Memory is created."""
        def loading(original):
            def load(*args, **kwargs):
                with Call(self.local_calls, "embed", phase="load", model=embedder_path) as call:
                    model = original(*args, **kwargs)
                    call.stop()
                    call.device = lambda: device_of(model)
                return model
            return load

        hooks = Hooks(self.local_calls)
        try:
            module = importlib.import_module("mem0.embeddings.huggingface")
        except Exception:
            module = None  # a gap; mem0 itself reports what is wrong
        hooks.replace(module, "SentenceTransformer", loading, "embed", embedder_path)
        try:
            yield
        finally:
            hooks.restore()

    def _install_hooks(self, memory, embedder_path):
        """Time the embedder, both spaCy pipelines and the BM25 encoder. The latter two load on first use and are
        reached through functions, which close() puts back."""
        calls, hooks = self.local_calls, Hooks(self.local_calls)
        self._hooks = hooks
        embedder = getattr(getattr(memory, "embedding_model", None), "model", None)
        hooks.wrap(embedder, "encode", "embed", model=embedder_path, texts=first, device=lambda: device_of(embedder))
        try:
            spacy_models = importlib.import_module("mem0.utils.spacy_models")
        except Exception:
            spacy_models = None

        def loaded_by(original, kind, model, wrapper):
            def get(*args, load, **kwargs):
                if load:
                    with Call(calls, kind, phase="load", model=model, device="cpu") as call:
                        found = original(*args, **kwargs)
                        call.failed = found is None  # mem0 logs the reason and goes on without the model
                else:
                    found = original(*args, **kwargs)
                return None if found is None else wrapper(found, calls)
            return get

        for name, cache, gave_up in (("get_nlp_full", "_nlp_full", "_load_failed_full"),
                                     ("get_nlp_lemma", "_nlp_lemma", "_load_failed_lemma")):
            def pipeline(original, cache=cache, gave_up=gave_up):
                get, seen = loaded_by(original, "nlp", SPACY_MODEL, _TimedNlp), False

                def getter(*args, **kwargs):
                    nonlocal seen
                    load = not (seen or getattr(spacy_models, gave_up, False)) and getattr(spacy_models, cache, None) is None
                    seen = True
                    return get(*args, load=load, **kwargs)
                return getter
            hooks.replace(spacy_models, name, pipeline, "nlp", SPACY_MODEL)

        def sparse(original):
            get = loaded_by(original, "sparse_embed", BM25_MODEL, _TimedSparse)
            return lambda store: get(store, load=getattr(store, "_bm25_encoder", False) is None)

        # On the class: mem0 opens a second store for entities later.
        store = getattr(memory, "vector_store", None)
        hooks.replace(type(store) if store is not None else None, "_get_bm25_encoder", sparse, "sparse_embed", BM25_MODEL)

    def _configure_environment(self, store_dir):
        # mem0 captures these at import time; keep its home out of the BEAM repo.
        home = Path(self.mem0_home) if self.mem0_home else Path(store_dir).parent / ".mem0-home"
        os.environ["MEM0_TELEMETRY"] = "false"
        os.environ.setdefault("MEM0_DIR", str(home))
        os.environ.setdefault("FASTEMBED_CACHE_PATH", str(home / "fastembed"))

    def _build_llm(self, role):
        from urllib.parse import urlsplit

        from mem0.configs.llms.openai import OpenAIConfig
        from mem0.llms.base import LLMBase
        from mem0.llms.openai import OpenAILLM
        from openai import OpenAI

        if not role.get("model"):
            raise ValueError("LLM role 'memory' requires a model")
        key_env = role.get("api_key_env") or "OPENAI_API_KEY"
        api_key = os.getenv(key_env)
        if not api_key:
            raise ValueError(f"No API key for the memory role (set {key_env})")
        base_url = role.get("base_url") or OPENAI_BASE_URL
        hostname = urlsplit(base_url).hostname or ""
        if hostname == "openrouter.ai" or hostname.endswith(".openrouter.ai"):
            raise ValueError("The memory role requires a direct OpenAI-compatible endpoint")
        reasoning_effort = role.get("reasoning_effort", (role.get("extra_body") or {}).get("reasoning_effort"))
        temperature_option = {"temperature": role["temperature"]} if role.get("temperature") is not None else {}

        class DirectOpenAILLM(OpenAILLM):
            def __init__(self):
                # OpenAILLM.__init__ switches endpoints when OPENROUTER_API_KEY is set.
                LLMBase.__init__(self, OpenAIConfig(
                    model=role["model"], api_key=api_key, openai_base_url=base_url,
                    reasoning_effort=reasoning_effort, **temperature_option))
                self.client = OpenAI(api_key=api_key, base_url=base_url, max_retries=8)

            def _get_supported_params(self, **kwargs):
                params = super()._get_supported_params(**kwargs)
                # mem0 filters parameters by model name and may supply a default temperature.
                params.pop("temperature", None)
                params.pop("reasoning_effort", None)
                params.update(temperature_option)
                if reasoning_effort is not None:
                    params["reasoning_effort"] = reasoning_effort
                return params

        return DirectOpenAILLM()

    def open(self, store_dir, run_id, llm_role, embedder_path):
        if self._memory is not None:
            self.close()
        model_dir = Path(embedder_path).expanduser().resolve()
        if not model_dir.is_dir():
            raise FileNotFoundError(f"Local embedder directory not found: {model_dir}")
        store_dir = Path(store_dir)
        store_dir.mkdir(parents=True, exist_ok=True)
        self._configure_environment(store_dir)
        from mem0 import Memory

        llm = self._build_llm(llm_role)
        base_url = llm.config.openai_base_url

        class LocalMemory(Memory):
            def close(self):
                try:
                    super().close()
                finally:
                    self.vector_store.client.close()
                    self.llm.client.close()
                    if hasattr(self, "_telemetry_vector_store"):
                        self._telemetry_vector_store.client.close()

        try:
            with self._timed_loading(str(model_dir)):
                memory = LocalMemory.from_config({
                    "vector_store": {"provider": "qdrant", "config": {
                        "collection_name": COLLECTION_NAME, "path": str(store_dir),
                        "embedding_model_dims": EMBEDDING_DIMS, "on_disk": True}},
                    "embedder": {"provider": "huggingface", "config": {
                        "model": str(model_dir), "embedding_dims": EMBEDDING_DIMS,
                        "model_kwargs": {"local_files_only": True}}},
                    "llm": {"provider": "openai", "config": {
                        "model": llm.config.model, "api_key": llm.config.api_key,
                        "openai_base_url": base_url, "openrouter_base_url": base_url}},
                    "history_db_path": str(store_dir / "history.db"),
                })
        except Exception:
            llm.client.close()
            raise
        # The stock factory builds its own client; all requests use the replacement,
        # which honours the reasoning and temperature settings.
        memory.llm.client.close()
        memory.llm = llm
        self._install_hooks(memory, str(model_dir))
        self._memory = memory

    def add(self, messages, run_id, metadata):
        with _observed_at(metadata["timestamp"]):
            self._memory.add(messages, run_id=run_id, infer=True, metadata=dict(metadata))

    def count(self, run_id):
        client = self._memory.vector_store.client
        if not client.collection_exists(COLLECTION_NAME):
            raise RuntimeError(f"mem0 collection {COLLECTION_NAME!r} does not exist")
        from qdrant_client import models

        run_filter = models.Filter(must=[models.FieldCondition(key="run_id", match=models.MatchValue(value=run_id))])
        return int(client.count(COLLECTION_NAME, count_filter=run_filter, exact=True).count)

    def search(self, query, run_id, limit):
        results = self._memory.search(query, filters={"run_id": run_id}, top_k=limit)
        out = []
        for result in results["results"]:
            row = {"memory": result["memory"]}
            for field in ("score", "created_at", "updated_at", "metadata"):
                if result.get(field) is not None:
                    row[field] = result[field]
            out.append(row)
        return out

    def close(self):
        memory, self._memory = self._memory, None
        try:
            if memory is not None:
                memory.close()
        finally:
            if self._hooks is not None:
                self._hooks.restore()


def environment_probe(config, deadline):
    from ..environment import NOT_APPLICABLE, local_model, role_model

    return {"software": [{"package": "mem0ai", "module": "mem0"}],
            "storage": [{"name": "Qdrant", "kind": "distribution", "distributions": ["qdrant-client"]},
                        {"name": "SQLite", "kind": "sqlite"}],
            "models": {"memory": role_model(config, "memory", parameters=lambda s: {
                "reasoning_effort": s.get("reasoning_effort", (s.get("extra_body") or {}).get("reasoning_effort"))}),
                       "embedding": local_model(config.get("embedder_path") or DEFAULT_EMBEDDER_PATH, EMBEDDING_DIMS),
                       "reranker": {"reason": NOT_APPLICABLE}, "native_reader": {"reason": NOT_APPLICABLE}},
            "options": {"top_k": config.get("top_k", DEFAULT_TOP_K), "sparse_embedding": BM25_MODEL,
                        "observation_date": "conversation"}}
