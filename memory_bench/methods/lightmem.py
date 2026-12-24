"""LightMem flat-memory adapter for the pinned 8021186 API (P6)."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from datetime import datetime, timedelta
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import shutil
import threading

from ..dates import parse_time
from ..local_models import Call, Hooks, first
from ..sources import make_sources, unavailable
from ..telemetry import count_raw_tokens
from ..types import Evidence
from .base import MemoryMethod
from .worker import configure_worker_environment


ADAPTER_VERSION = "1"
LIGHTMEM_COMMIT = "8021186"
LIGHTMEM_PATCHES = (
    "8021186-force-extract-drain.patch",
    "8021186-max-completion-tokens.patch",
    "8021186-reasoning-effort.patch",
)
LLMLINGUA_MODEL = "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank"
_executor_check_lock = threading.RLock()
BOOL_OPTIONS = {"compress", "topic_segment", "offline_update"}
NUMBER_OPTIONS = {"compress_rate", "offline_top_k", "offline_keep_top_n", "offline_score_threshold", "top_k"}
COUNT_OPTIONS = {"offline_top_k", "offline_keep_top_n", "top_k"}


def _checked_update(operation, **kwargs):
    # Observe the real submission boundary, including executors imported under
    # aliases. Limit collection to this caller and always restore the method.
    # Upstream waits for pool shutdown but discards its map results.
    owner = threading.get_ident()
    futures = []
    with _executor_check_lock:
        original = ThreadPoolExecutor.submit

        def submit(executor, *args, **kw):
            future = original(executor, *args, **kw)
            if threading.get_ident() == owner:
                futures.append(future)
            return future

        ThreadPoolExecutor.submit = submit
        try:
            result = operation(**kwargs)
            for future in futures:
                future.result()
            return result
        finally:
            ThreadPoolExecutor.submit = original


def _session_times(history):
    dates = [parse_time(s.date) if s.date else None for s in history.sessions]
    missing = [date is None for date in dates]
    anchors = [index for index, date in enumerate(dates) if date is not None]
    day = timedelta(days=1)
    if not anchors:
        dates = [datetime(2000, 1, 1) + index * day for index in range(len(dates))]
    else:
        first, last = anchors[0], anchors[-1]
        for index in range(first):
            dates[index] = dates[first] - (first - index) * day
        for left, right in zip(anchors, anchors[1:]):
            for index in range(left + 1, right):
                dates[index] = dates[left] + (dates[right] - dates[left]) * (index - left) / (right - left)
        for index in range(last + 1, len(dates)):
            dates[index] = dates[last] + (index - last) * day
    spans = []
    for session in history.sessions:
        size = sum(len(pair) for pair in _pairs(session, "", history.benchmark.lower() == "locomo", {}))
        spans.append(timedelta(milliseconds=500 * max(0, size - 1)))
    for index in range(len(dates) - 1):
        if missing[index] or missing[index + 1]:
            if dates[index + 1] - dates[index] <= max(spans[index], spans[index + 1]):
                raise ValueError(
                    "lightmem synthetic session time interval is too short for the 500ms message offsets "
                    f"between sessions {index} and {index + 1}")
    return dates, any(missing)


def _pair_groups(session, locomo):
    """Offsets of the real messages of each add pair, in add order."""
    if locomo:
        return [[index] for index in range(len(session.messages))]
    groups, pending = [], None
    for index, source in enumerate(session.messages):
        if source.role == "user":
            if pending is not None:
                groups.append([pending])
            pending = index
        else:
            groups.append([index] if pending is None else [pending, index])
            pending = None
    if pending is not None:
        groups.append([pending])
    return groups


def _pairs(session, timestamp, locomo, speakers):
    """Add pairs. Upstream anchors a fact on the first element of its pair
    (``anchor_dia_id``, utils.py), so that element carries the ``dia_id`` of the
    pair's first real message. Only the stored anchor reads it."""
    def message(role, content, **extra):
        return {"role": role, "content": content, "time_stamp": timestamp, **extra}

    if locomo:
        for source in session.messages:
            speaker_id = speakers.setdefault(source.speaker, f"speaker_{len(speakers) + 1}")
            fields = {"speaker_name": source.speaker, "speaker_id": speaker_id}
            yield [message("user", source.content, dia_id=source.id, **fields),
                   message("assistant", "", **fields)]
        return
    for group in _pair_groups(session, locomo):
        first = session.messages[group[0]]
        if first.role == "user":
            second = session.messages[group[1]] if len(group) == 2 else None
            yield [message("user", first.content, dia_id=first.id),
                   message("assistant", second.content if second is not None else "")]
        else:
            yield [message("user", "", dia_id=first.id), message(first.role, first.content)]


def _anchor_map(history):
    """``{dia_id: (session index, message offsets)}`` for every add pair."""
    locomo = history.benchmark.lower() == "locomo"
    anchors = {}
    for session_index, session in enumerate(history.sessions):
        for group in _pair_groups(session, locomo):
            anchors[session.messages[group[0]].id] = (session_index, group)
    return anchors


def _entry_sources(payload, anchored, anchors, locomo):
    """Upstream keeps one anchor per entry (the pair the model named), and the
    offline update may merge other entries into it: the pair is a lower bound."""
    if not anchored:
        return unavailable("store_without_anchors")
    anchor = payload.get("anchor_dia_id")
    if anchor is None:
        return unavailable("no_anchor")
    if anchor not in anchors:
        return unavailable("unknown_ref")
    session, group = anchors[anchor]
    return make_sources([{"session": session, "messages": group}], "message" if locomo else "pair",
                        False, "single_anchor")


def _raw_tokens(session):
    counts = [count_raw_tokens(message.content) for message in session.messages]
    return None if None in counts else sum(counts)


class LightMemMethod(MemoryMethod):
    name = "lightmem"
    settle_overlap = False

    def __init__(self, config):
        if not isinstance(config, dict):
            raise ValueError("lightmem config must be an object")
        self.config = dict(config)
        unknown = self.config.keys() - BOOL_OPTIONS - NUMBER_OPTIONS - {"store_root", "llm_roles"}
        if unknown:
            raise ValueError(f"unknown lightmem method_config keys: {', '.join(sorted(unknown))}")
        for option in BOOL_OPTIONS & self.config.keys():
            if type(self.config[option]) is not bool:
                raise ValueError(f"lightmem {option} must be bool")
        for option in NUMBER_OPTIONS & self.config.keys():
            value = self.config[option]
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"lightmem {option} must be a finite number")
            if option in COUNT_OPTIONS:
                if int(value) != value:
                    raise ValueError(f"lightmem {option} must be an integer")
                self.config[option] = int(value)
        if "store_root" not in self.config:
            raise ValueError("lightmem requires store_root")
        self.store_root = Path(self.config["store_root"]).expanduser()
        self.roles = self.config.get("llm_roles", {})
        for role in ("memory", "embedding"):
            if not isinstance(self.roles.get(role), dict) or not self.roles[role].get("model"):
                raise ValueError(f"lightmem requires the {role} role and model")
            url = self.roles[role].get("base_url")
            if not isinstance(url, str) or not url.strip():
                raise ValueError(f"lightmem {role} role requires base_url for the counting proxy")
        if not self.config.get("compress", True) and self.config.get("topic_segment", True):
            raise ValueError("compress=false conflicts with topic_segment=true: segmentation shares the compressor")
        options = {key: value for key, value in self.config.items() if key not in {"llm_roles", "store_root"}}
        identity = {"method_config": options,
                    "models": {role: self.roles[role]["model"] for role in ("memory", "embedding")}}
        self.fingerprint = hashlib.sha256(json.dumps(
            identity, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()[:16]
        self.top_k = int(self.config.get("top_k", 20))
        self._memory = None
        self._hooks = None
        self._open_key = None
        self._stores = {}
        self._sources = {}  # history id -> (anchored store, anchor map, locomo)
        configure_worker_environment(__name__, os.environ)

    def _key(self, history_id):
        if not history_id or Path(history_id).name != history_id or history_id in {".", ".."}:
            raise ValueError("lightmem history id must be a nonempty path component")
        return f"{history_id}-{self.fingerprint}"

    def _role_config(self, role):
        settings = self.roles[role]
        key_env = settings.get("api_key_env") or "OPENAI_API_KEY"
        key = os.environ.get(key_env)
        if not key:
            raise ValueError(f"lightmem {role} role requires environment variable {key_env}")
        return {"model": settings["model"], "api_key": key,
                "openai_base_url": settings["base_url"]}

    def _build_config(self, key, benchmark):
        locomo = benchmark.lower() == "locomo"
        memory = self._role_config("memory")
        memory["max_tokens"] = 16000
        settings = self.roles["memory"]
        memory["temperature"] = settings.get("temperature") if settings.get("temperature") is not None else 0
        extra_body = settings.get("extra_body")
        reasoning_effort = (extra_body or {}).get("reasoning_effort", settings.get("reasoning_effort"))
        if reasoning_effort is not None:
            memory["reasoning_effort"] = reasoning_effort
        if extra_body is not None:
            memory["extra_body"] = dict(extra_body)
        return {
            "extraction_mode": "flat", "update": "offline",
            "index_strategy": "embedding", "retrieve_strategy": "embedding",
            "messages_use": "user_only" if benchmark.lower() in {"longmemeval", "locomo"} else "hybrid",
            "pre_compress": self.config.get("compress", True),
            "pre_compressor": {"model_name": "llmlingua-2", "configs": {
                "llmlingua_config": {"model_name": LLMLINGUA_MODEL, "device_map": "cpu", "use_llmlingua2": True},
                "compress_config": {"instruction": "", "rate": self.config.get("compress_rate", 0.6 if locomo else 0.8),
                                    "target_token": -1}}},
            "topic_segment": self.config.get("topic_segment", True),
            "precomp_topic_shared": True,
            "topic_segmenter": {"model_name": "llmlingua-2", "configs": {}},
            "memory_manager": {"model_name": "openai", "configs": memory},
            "text_embedder": {"model_name": "openai", "configs": {
                **self._role_config("embedding"), "embedding_dims": 1536}},
            "embedding_retriever": {"model_name": "qdrant", "configs": {
                "collection_name": "lightmem", "embedding_model_dims": 1536,
                "on_disk": True, "path": str(self.store_root / key)}},
            "logging": {"file_enabled": False},
        }

    def _open(self, key, benchmark):
        if self._open_key == key:
            return
        self.close()
        from lightmem.memory.lightmem import LightMemory

        timed = self.config.get("compress", True)
        with self._timed_loading() if timed else nullcontext():
            self._memory = LightMemory.from_config(self._build_config(key, benchmark))
        self._open_key = key
        if timed:
            # One model does both; the token counts of compress_prompt are those of another tokenizer.
            compressor = getattr(getattr(self._memory, "compressor", None), "_compressor", None)
            segmenter = getattr(self._memory, "segmenter", None)
            hooks = self._hooks = Hooks(self.local_calls)
            hooks.wrap(compressor, "compress_prompt", "compress", model=LLMLINGUA_MODEL, texts=first, device="cpu")
            if self.config.get("topic_segment", True):
                hooks.wrap(segmenter, "propose_cut", "segment", model=LLMLINGUA_MODEL, texts=first, device="cpu")
        extract = self._memory.manager.meta_text_extract

        def checked_extract(*args, **kwargs):
            results = extract(*args, **kwargs)
            if results is None:
                raise RuntimeError("LightMem extraction API call index 0 failed: no results")
            for index, result in enumerate(results):
                if result is None or (result.get("usage") is None and not result.get("cleaned_result")):
                    raise RuntimeError(f"LightMem extraction API call index {index} failed: upstream returned no usage or facts")
            return results

        self._memory.manager.meta_text_extract = checked_extract
        # The pinned compressor exposes its tokenizer only through the shared
        # inner model. add_memory needs this entry point when segmentation is off.
        if self.config.get("compress", True) and not self.config.get("topic_segment", True):
            compressor = self._memory.compressor
            inner = getattr(compressor, "inner_compressor", None)
            if inner is not None:
                compressor.tokenizer = inner.tokenizer

    @contextmanager
    def _timed_loading(self):
        hooks = Hooks(self.local_calls)
        try:
            compressor = importlib.import_module("llmlingua").PromptCompressor
        except Exception:
            compressor = None  # a gap; LightMem itself reports what is wrong

        def loading(original):
            def __init__(*args, **kwargs):
                with Call(self.local_calls, "compress", phase="load", model=LLMLINGUA_MODEL, device="cpu"):
                    return original(*args, **kwargs)
            return __init__

        hooks.replace(compressor, "__init__", loading, "compress", LLMLINGUA_MODEL)
        try:
            yield
        finally:
            hooks.restore()

    def _count(self):
        retriever = self._memory.embedding_retriever
        count = retriever.client.count(collection_name=retriever.collection_name, exact=True).count
        if type(count) is not int or count < 0:
            raise TypeError("lightmem entry count must be a nonnegative integer")
        return count

    def _check_flushed(self):
        # An empty sensory buffer can make upstream add_memory return before
        # draining short-term memory, even with force_extract=True. Fail visibly
        # rather than publishing a receipt for an incomplete history.
        for name in ("senmem_buffer_manager", "shortmem_buffer_manager"):
            manager = getattr(self._memory, name, None)
            if getattr(manager, "buffer", None) or getattr(manager, "big_buffer", None):
                raise RuntimeError(
                    f"LightMem {LIGHTMEM_COMMIT} empty-list final flush left {name} pending; "
                    "an upstream flush fix is required (no placeholder messages were added)")

    def ingest(self, history):
        dates, synthetic = _session_times(history)
        key = self._key(history.id)
        self.close()
        self._stores.pop(history.id, None)
        path = self.store_root / key
        if path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True, exist_ok=True)
        self._open(key, history.benchmark)
        try:
            speakers = {}
            for session, date in zip(history.sessions, dates):
                with self.unit("session", session.id, raw_tokens=_raw_tokens(session)):
                    for pair in _pairs(session, date.isoformat(), history.benchmark.lower() == "locomo", speakers):
                        self._memory.add_memory(pair, force_segment=False, force_extract=False)
            before_flush = self._count()
            self._memory.add_memory([], force_segment=True, force_extract=True)
            before_settle = self._count()
            if before_settle < before_flush:
                raise RuntimeError("lightmem final flush lost persisted entries")
            self._check_flushed()
            with self.phase("settle"):
                if self.config.get("offline_update", True):
                    _checked_update(self._memory.construct_update_queue_all_entries,
                                    top_k=self.config.get("offline_top_k", 20),
                                    keep_top_n=self.config.get("offline_keep_top_n", 10))
                    _checked_update(self._memory.offline_update_all_entries,
                                    score_threshold=self.config.get("offline_score_threshold",
                                                                    0.9 if history.benchmark.lower() == "locomo" else 0.8))
                after_settle = self._count()
        except BaseException:
            self.close()
            raise
        receipt = {"store_key": key, "config_fingerprint": self.fingerprint,
                   "lightmem_commit": LIGHTMEM_COMMIT, "adapter_version": ADAPTER_VERSION,
                   "lightmem_patches": list(LIGHTMEM_PATCHES),
                   "sessions": len(history.sessions), "synthetic_time": synthetic,
                   "entries_before_settle": before_settle, "entries_after_settle": after_settle,
                   "entries": after_settle, "source_anchors": True}
        self._stores[history.id] = (key, history.benchmark, after_settle)
        self._remember_sources(history, True)
        return receipt

    def restore(self, history, receipt):
        key = receipt["store_key"]
        if key != self._key(history.id) or receipt["config_fingerprint"] != self.fingerprint:
            raise ValueError("lightmem receipt history/config fingerprint mismatch")
        if not (self.store_root / key).is_dir():
            raise FileNotFoundError(f"lightmem store does not exist: {key}")
        self._open(key, history.benchmark)
        try:
            actual = self._count()
            if actual != receipt["entries_after_settle"]:
                raise RuntimeError(f"lightmem entry count {actual} differs from receipt {receipt['entries_after_settle']}")
        except BaseException:
            self.close()
            raise
        self._stores[history.id] = (key, history.benchmark, actual)
        # LoCoMo pairs carried dia_id from the start; other stores only since source_anchors.
        self._remember_sources(history, receipt.get("source_anchors") is True)

    def _remember_sources(self, history, anchored):
        locomo = history.benchmark.lower() == "locomo"
        self._sources[history.id] = (anchored or locomo, _anchor_map(history), locomo)

    def recall(self, question):
        if question.history_id not in self._stores:
            raise ValueError("lightmem question has no ingested or restored history")
        key, benchmark, _ = self._stores[question.history_id]
        self._open(key, benchmark)
        vector = self._memory.text_embedder.embed(question.text)
        results = self._memory.embedding_retriever.search(query_vector=vector, limit=self.top_k, return_full=True)
        anchored, anchors, locomo = self._sources.get(question.history_id, (False, {}, False))
        items, lines = [], []
        for result in results:
            payload = result["payload"]
            item = {"id": result["id"], "score": result["score"],
                    "time_stamp": payload.get("time_stamp", ""), "weekday": payload.get("weekday", ""),
                    "memory": payload.get("memory", ""),
                    "sources": _entry_sources(payload, anchored, anchors, locomo)}
            items.append(item)
            lines.append(f"{item['time_stamp']} {item['weekday']} {item['memory']}")
        return Evidence("\n".join(lines), items)

    def native_answer(self, question):
        return None

    def close(self):
        memory, self._memory = self._memory, None
        self._open_key = None
        if self._hooks is not None:
            self._hooks.restore()  # also lets the model go at once: a hook and its target refer to each other
        if memory is None:
            return
        try:
            memory.embedding_retriever.client.close()
        finally:
            try:
                client = getattr(memory.text_embedder, "client", None)
                if client is not None:
                    client.close()
            finally:
                client = getattr(memory.manager, "client", None)
                if client is not None:
                    client.close()


def create(config):
    return LightMemMethod(config)


def environment_probe(config, deadline):
    from ..environment import NOT_APPLICABLE, role_model

    locomo = config.get("benchmark") == "locomo"
    options = {"compress": True, "topic_segment": True, "compress_rate": 0.6 if locomo else 0.8,
               "offline_update": True, "offline_top_k": 20, "offline_keep_top_n": 10,
               "offline_score_threshold": 0.9 if locomo else 0.8, "top_k": 20}
    def memory_parameters(settings):
        extra = settings.get("extra_body") or {}
        temperature = settings.get("temperature")
        return {"temperature": extra.get("temperature", 0 if temperature is None else temperature),
                "reasoning_effort": extra.get("reasoning_effort", settings.get("reasoning_effort"))}

    return {"software": [{"package": "lightmem", "module": "lightmem", "patch_set": "lightmem"}],
            "storage": [{"name": "Qdrant", "kind": "distribution", "distributions": ["qdrant-client"]}],
            "models": {"memory": role_model(config, "memory", parameters=memory_parameters),
                       "embedding": role_model(config, "embedding", dimensions=1536),
                       "reranker": {"reason": NOT_APPLICABLE}, "native_reader": {"reason": NOT_APPLICABLE}},
            "options": {key: config.get(key, default) for key, default in options.items()}}
