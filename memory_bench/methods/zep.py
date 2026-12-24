"""Zep adapter: the open-source Graphiti library on a local Neo4j, not Zep's cloud service (docs/spec-zep.md).

Two layers:

- pure logic (stdlib + memory_bench only): one episode per message, times, receipts, restore checks, sources and
  the context for the reader;
- SDK layer (``GraphitiBackend``): graphiti-core at the pinned commit, a local embedder and reranker, Neo4j.
  ``graphiti_core`` and its dependencies are imported only inside that layer.

Every history lives in one Neo4j database under its own group name, new for every build. The database is a separate
service (scripts/zep-neo4j.sh): ``store_root`` only holds the marker of a build that has not finished. Whether a
group is finished, and of which history, is recorded in the database itself: a marker may be an old copy.

Backend interface (a fake backend in ``config["_backend"]`` implements the same):
``open(role, options) -> {"neo4j_version", "packages"}`` (writes nothing), ``create_indexes()``, ``check_indexes()``,
``begin(group, history)``, ``build(group) -> {"history", "state"} | None``,
``move(group, history, before, after) -> bool`` (from one of the states `before`, in one step),
``add(group, name, body, time) -> {class: number of unreadable dates}``,
``snapshot(group) -> {"episodes", "entities", "facts", "mentions"}`` (rows, see ``GraphitiBackend.snapshot``),
``search(group, query, top_k) -> {"facts", "entities"}``, ``clear(group)`` (its record too), ``close()``.
"""

from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import threading
import uuid

from .. import method_paths, paths
from ..dates import parse_time
from ..local_models import Call, Hooks
from ..sources import from_positions, unavailable
from ..storage import atomic_json
from ..telemetry import count_raw_tokens
from ..types import Evidence, History, Question
from .base import MemoryMethod


ADAPTER_VERSION = "1"
GRAPHITI_COMMIT = "946db6bd543ae45aa657bf855afd8d8a64ef1e16"
DEFAULT_EMBEDDER_PATH = str(paths.BGE_SMALL)
DEFAULT_HF_HOME = str(method_paths.ZEP_HF)
DEFAULT_NEO4J_URI = "bolt://127.0.0.1:17687"
NEO4J_URI_ENV = "ZEP_NEO4J_URI"
NEO4J_SECRET_ENV = "ZEP_NEO4J_SECRET"  # the worker masks values of *_SECRET in its error messages
ENVIRONMENT_PROBE_ENV = ("ZEP_NEO4J_URI", "ZEP_NEO4J_SECRET")  # a literal: read without importing this module
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"  # fixed inside graphiti_core's BGERerankerClient
EMBEDDING_DIMS = 384
STEP = timedelta(seconds=1)
FALLBACK_TIME = datetime(2000, 1, 1)
MADE_UP_YEARS = ("1999-", "2000-")  # what a model can derive from the fallback dates: "last week", "next month"
TEXT_OPTIONS = ("embedder_path", "hf_home", "neo4j_uri", "neo4j_user")
OPTIONS = {"store_root", "llm_roles", "_backend", "episode", "top_k", *TEXT_OPTIONS}
COUNTS = ("episodes", "entities", "facts", "mentions")
_GROUP = re.compile(r"mb[0-9a-f]{32}")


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


def build_episodes(history: History, mode="message"):
    """(episodes, number of messages without a time of their own, whether any date is counted from 2000-01-01).

    Messages of a session share its time; Graphiti orders equal times by insertion. A message without a time
    continues one second after the message before it. Empty messages are left out but keep their number."""
    episodes, fallback, invented, last, counting = [], 0, False, None, False
    for s, session in enumerate(history.sessions):
        lines = []
        for m, message in enumerate(session.messages):
            when = _own_time(message, session)
            if when is None:
                fallback += 1
                counting = counting or last is None
                invented = invented or counting
                when = last + STEP if last is not None else FALLBACK_TIME
            else:
                counting = False
            last = when
            if message.content.strip():
                lines.append((m, f"{message.speaker}: {message.content}", when.replace(tzinfo=timezone.utc)))
        if mode == "session" and lines:
            episodes.append({"name": f"s{s}", "body": "\n".join(body for _, body, _ in lines), "time": lines[0][2],
                             "session": s, "message": None})
        elif mode == "message":
            episodes += [{"name": f"s{s}-m{m}", "body": body, "time": when, "session": s, "message": m}
                         for m, body, when in lines]
    return episodes, fallback, invented


_CONTEXT_HEAD = (
    "FACTS and ENTITIES represent relevant context to the current conversation.\n"
    "These are the most relevant facts and their valid date ranges. "
    "If the fact is about an event, the event took place during this time.\n"
    "format: FACT (Date range: from - to)\n"
    "<FACTS>\n"
)
_CONTEXT_MIDDLE = (
    "</FACTS>\n"
    "These are the most relevant entities\n"
    "ENTITY_NAME: entity summary\n"
    "<ENTITIES>\n"
)
_CONTEXT_TAIL = "</ENTITIES>"


def fact_line(fact, invented=False):
    def shown(value, missing):
        if not value:
            return missing
        return "date unknown" if invented and value.startswith(MADE_UP_YEARS) else value

    return f"{fact['fact']} (Date range: {shown(fact['valid_at'], 'date unknown')} - {shown(fact['invalid_at'], 'Present')})"


def entity_line(entity):
    return f"{entity['name']}: {entity['summary']}"


def render_context(facts, entities, invented=False):
    """The context template of the Zep paper. Facts that have ended stay, with their end date."""
    return (_CONTEXT_HEAD + "".join(f"  - {fact_line(fact, invented)}\n" for fact in facts)
            + _CONTEXT_MIDDLE + "".join(f"  - {entity_line(entity)}\n" for entity in entities) + _CONTEXT_TAIL)


def _sources(episodes, places, reason):
    known = [places[uuid] for uuid in episodes if uuid in places]
    if not known:
        return None
    if known[0][1] is None:
        return from_positions([(s, None) for s, _ in known], "session", False, reason)
    return from_positions([(s, [m]) for s, m in known], "message", False, reason)


def fact_sources(episodes, places):
    """The episodes a fact was extracted from. The model also saw the ten episodes before each: a lower bound."""
    reason = "prior_context" if all(uuid in places for uuid in episodes) else "unknown_ref"
    return _sources(episodes, places, reason) or unavailable("unknown_ref")


def entity_sources(summary, facts, places):
    """Graphiti appends facts to a summary line by line until a model rewrites it. Only facts that still stand there
    as whole lines say where the summary comes from; every message that mentions the entity would be too many."""
    text = f"\n{summary}\n"
    standing = [uuid for fact, episodes in facts if fact and f"\n{fact}\n" in text for uuid in episodes]
    return _sources(standing, places, "updated_memory") or unavailable("updated_memory")


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8", "surrogatepass")).hexdigest()


def summarize(rows):
    """Counts and a digest of everything recall depends on; the rows hold a digest of each vector."""
    return {**{kind: len(rows[kind]) for kind in COUNTS},
            "digest": _digest({kind: sorted(rows[kind], key=lambda row: row["uuid"]) for kind in COUNTS})}


def vector_digest(vector):
    """Neo4j keeps the vectors as 32-bit numbers and always returns the same ones."""
    return hashlib.sha256(struct.pack(f"<{len(vector)}d", *vector)).hexdigest()


def history_digest(history):
    """Which history a memory belongs to: all of its content, whatever its name."""
    return _digest([history.benchmark, [[session.date, [[m.speaker, m.role, m.content, m.timestamp] for m in session.messages]]
                                        for session in history.sessions]])


def drop_unreadable_dates(schema, reply):
    """Set the dates of a model's reply that upstream cannot read to None and count them by schema and field.

    Upstream leaves such a date out with a log line, too, but fails on one that is only out of range in UTC. What a
    model answers is the method's performance: it is counted in the receipt and the build goes on."""
    counts = Counter()
    for row in (reply, *(reply.get("edges") or ())) if schema in ("ExtractedEdges", "EdgeTimestamps") else ():
        for field in ("valid_at", "invalid_at"):
            if row.get(field):
                try:
                    when = datetime.fromisoformat(row[field].replace("Z", "+00:00"))
                    if when.tzinfo is not None:
                        when.astimezone(timezone.utc)
                except (ValueError, OverflowError):
                    row[field] = None
                    counts[f"{schema}.{field}"] += 1
    return dict(counts)


def check_built(rows, episodes):
    """Raise unless the store holds exactly the written episodes and every entity and fact can be searched."""
    stored = sorted(row["name"] for row in rows["episodes"])
    if stored != sorted(episode["name"] for episode in episodes):
        raise RuntimeError(f"Graphiti keeps {len(stored)} episodes of the {len(episodes)} episodes written")
    for kind in ("entities", "facts"):
        missing = sum(row["dims"] != EMBEDDING_DIMS for row in rows[kind])
        if missing:
            raise RuntimeError(f"{missing} of {len(rows[kind])} Graphiti {kind} have no {EMBEDDING_DIMS}-dimensional vector")


def check_group(group):
    """Graphiti takes an empty group for "all groups", also when it deletes."""
    if not isinstance(group, str) or not _GROUP.fullmatch(group):
        raise ValueError(f"not a group name of this adapter: {group!r}")
    return group


def check_receipt(history, receipt, mode):
    receipt, history_id = receipt or {}, history.id
    check_group(receipt.get("group"))
    for field, expected in (("history", history_digest(history)), ("episode", mode), ("graphiti_commit", GRAPHITI_COMMIT)):
        if receipt.get(field) != expected:
            raise ValueError(f"zep receipt for {history_id}: {field}={receipt.get(field)!r}, expected {expected!r}")
    for field in (*COUNTS, "digest"):
        if field not in receipt:
            raise ValueError(f"zep receipt for {history_id} lacks {field}")


def request_settings(role):
    """The memory role in the terms of the Responses API. None: not configured."""
    extra = dict(role.get("extra_body") or {})
    effort = extra.pop("reasoning_effort", role.get("reasoning_effort"))
    limit = extra.pop("max_completion_tokens", role.get("max_completion_tokens"))
    taken = sorted({"model", "input", "text"} & extra.keys())
    if effort is not None and "reasoning" in extra:
        taken.append("reasoning")
    if taken:
        raise ValueError(f"extra_body of the zep memory role may not set {', '.join(taken)}")
    return {"model": role["model"], "base_url": role["base_url"], "temperature": role.get("temperature"),
            "effort": effort, "max_tokens": limit, "extra_body": extra}


# --------------------------------------------------------------------------- method
class ZepMethod(MemoryMethod):
    """add_episode returns when everything about the episode is stored, so nothing runs in the background."""

    name = "zep"

    def __init__(self, config, backend=None):
        config = dict(config or {})
        unknown = sorted(config.keys() - OPTIONS)
        if unknown:
            raise ValueError(f"unknown zep method_config keys: {', '.join(unknown)}")
        self.store_root = Path(config["store_root"]).expanduser()
        self.role = dict((config.get("llm_roles") or {}).get("memory") or {})
        if not self.role.get("model"):
            raise ValueError("zep requires the 'memory' LLM role with a model")
        if not self.role.get("base_url"):
            raise ValueError("the zep memory role requires a base_url; its requests must pass the counting proxy")
        request_settings(self.role)
        self.episode = config.get("episode", "message")
        if self.episode not in ("message", "session"):
            raise ValueError("zep episode must be 'message' or 'session'")
        self.top_k = config.get("top_k", 20)
        if type(self.top_k) is not int or self.top_k < 1:
            raise ValueError("zep top_k must be a positive integer")
        self.options = {"embedder_path": DEFAULT_EMBEDDER_PATH, "hf_home": DEFAULT_HF_HOME,
                        "neo4j_uri": os.environ.get(NEO4J_URI_ENV) or DEFAULT_NEO4J_URI, "neo4j_user": "neo4j",
                        **{name: config[name] for name in TEXT_OPTIONS if name in config}}
        for name, value in self.options.items():
            if not isinstance(value, str) or not value:
                raise ValueError(f"zep {name} must be a nonempty string")
        self.backend = backend or config.get("_backend") or GraphitiBackend()
        if isinstance(self.backend, GraphitiBackend):
            self.backend.local_calls = self.local_calls
        self._engine = None  # what open() said about the service and the packages
        self._indexed = False  # whether this process has seen to the indexes for writing
        self._open_histories = {}

    def _open(self):
        """One connection and one pair of local models serve all histories."""
        if self._engine is None:
            self._engine = self.backend.open(dict(self.role), dict(self.options))

    def _marker(self, history_id):
        return self.store_root / history_id / "building.json"

    def _leftover(self, history_id):
        """The group named by the marker of a build that did not finish here, or None."""
        marker = self._marker(history_id)
        if not marker.exists():
            return None
        try:
            return check_group(json.loads(marker.read_text(encoding="utf-8"))["group"])
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError(f"{marker} does not name a group; look at it before removing it") from error

    def _clear_leftover(self, history_id, group, digest):
        """The marker may be an old copy, so the database decides: only what it records as an unfinished build of
        this history is deleted. Finished groups were paid for, and another run may hold their receipt."""
        if self.backend.move(group, digest, ("building", "clearing"), "clearing"):
            self.backend.clear(group)
        else:
            print(f"zep: {group} is not an unfinished build of history {history_id}; leaving it alone", file=sys.stderr)
        self._marker(history_id).unlink()

    def _remember(self, history_id, group, rows, episodes, invented):
        position = {episode["name"]: (episode["session"], episode["message"]) for episode in episodes}
        facts_of = {row["uuid"]: [] for row in rows["entities"]}
        for fact in rows["facts"]:
            for end in {fact["source"], fact["target"]}:
                facts_of.setdefault(end, []).append((fact["fact"], fact["episodes"]))
        self._open_histories[history_id] = {
            "group": group, "invented": invented, "facts_of": facts_of, "facts": {row["uuid"] for row in rows["facts"]},
            "places": {row["uuid"]: position[row["name"]] for row in rows["episodes"] if row["name"] in position}}

    def ingest(self, history: History) -> dict:
        self._open_histories.pop(history.id, None)
        episodes, fallback, invented = build_episodes(history, self.episode)
        leftover, digest = self._leftover(history.id), history_digest(history)
        self._open()
        if not self._indexed:
            self.backend.create_indexes()
            self._indexed = True
        if leftover is not None:
            self._clear_leftover(history.id, leftover, digest)
        group, marker, unreadable = f"mb{uuid.uuid4().hex}", self._marker(history.id), Counter()
        marker.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(marker, {"group": group})
        self.backend.begin(group, digest)
        for index, session in enumerate(history.sessions):
            mine = [episode for episode in episodes if episode["session"] == index]
            if not mine:
                continue
            with self.unit("session", session.id,
                           raw_tokens=count_raw_tokens("\n".join(m.content for m in session.messages))):
                for episode in mine:
                    unreadable.update(self.backend.add(group, episode["name"], episode["body"], episode["time"]))
        with self.phase("settle"):
            rows = self.backend.snapshot(group)
            check_built(rows, episodes)
            receipt = {"adapter_version": ADAPTER_VERSION, "group": group, "history": digest, "episode": self.episode,
                       **summarize(rows), "fallback_timestamps": fallback, "unreadable_dates": dict(sorted(unreadable.items())),
                       "graphiti_commit": GRAPHITI_COMMIT, "model": self.role["model"],
                       "embedding_model": Path(self.options["embedder_path"]).name, "reranker_model": RERANKER_MODEL,
                       **self._engine}
        if not self.backend.move(group, digest, ("building",), "complete"):
            raise RuntimeError(f"{group} is no longer an unfinished build of history {history.id}: another run cleared it")
        marker.unlink()
        self._remember(history.id, group, rows, episodes, invented)
        return receipt

    def restore(self, history: History, receipt: dict) -> None:
        """Only reads. What is missing or different is an error, never repaired."""
        self._open_histories.pop(history.id, None)
        check_receipt(history, receipt, self.episode)
        episodes, _, invented = build_episodes(history, self.episode)
        self._open()
        self.backend.check_indexes()
        build = self.backend.build(receipt["group"])
        if build != {"history": receipt["history"], "state": "complete"}:
            raise ValueError(f"zep store for {history.id}: {receipt['group']} is not recorded as a finished build of it")
        rows = self.backend.snapshot(receipt["group"])
        for field, found in summarize(rows).items():
            if receipt[field] != found:
                raise ValueError(f"zep store for {history.id}: {field}={found}, receipt says {receipt[field]}")
        self._remember(history.id, receipt["group"], rows, episodes, invented)

    def recall(self, question: Question) -> Evidence:
        known = self._open_histories.get(question.history_id)
        if known is None:
            raise KeyError(f"zep history not ingested or restored: {question.history_id}")
        found = self.backend.search(known["group"], question.text, self.top_k)
        items = []
        for fact in found["facts"]:
            if fact["uuid"] not in known["facts"]:
                raise RuntimeError(f"Graphiti returned a fact that is not part of history {question.history_id}")
            items.append({"kind": "fact", "id": fact["uuid"], "text": fact_line(fact, known["invented"]),
                          "sources": fact_sources(fact["episodes"], known["places"])})
        for entity in found["entities"]:
            if entity["uuid"] not in known["facts_of"]:
                raise RuntimeError(f"Graphiti returned an entity that is not part of history {question.history_id}")
            items.append({"kind": "entity", "id": entity["uuid"], "text": entity_line(entity), "sources": entity_sources(
                entity["summary"], known["facts_of"][entity["uuid"]], known["places"])})
        return Evidence(text=render_context(found["facts"], found["entities"], known["invented"]), items=items)

    def close(self):
        self._open_histories.clear()
        if self._engine is not None:
            self._engine, self._indexed = None, False
            self.backend.close()


def create(config) -> MemoryMethod:
    return ZepMethod(config)


# --------------------------------------------------------------------------- SDK layer
_SDK_ENV = {  # read by the packages when they are imported
    "GRAPHITI_TELEMETRY_ENABLED": "false",
    "EMBEDDING_DIM": str(EMBEDDING_DIMS),
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
}
_PACKAGES = ("graphiti-core", "neo4j", "openai", "sentence-transformers", "torch")


def check_graphiti():
    """The package that would be imported is the pinned commit without local changes. Reads only."""
    spec = importlib.util.find_spec("graphiti_core")
    if spec is None or not spec.origin:
        raise RuntimeError("graphiti_core is not installed in this interpreter")
    checkout = Path(spec.origin).resolve().parents[1]

    def git(*arguments):
        done = subprocess.run(["git", "-C", str(checkout), *arguments], capture_output=True, text=True, timeout=30,
                              env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"})
        if done.returncode:
            raise RuntimeError(f"cannot read the version of {checkout}: {done.stderr.strip()}")
        return done.stdout.strip()

    head, changed = git("rev-parse", "HEAD"), git("status", "--porcelain", "--", "graphiti_core")
    if head != GRAPHITI_COMMIT or changed:
        raise RuntimeError(f"{checkout} is at {head}{' with local changes' if changed else ''}, "
                           f"this adapter needs {GRAPHITI_COMMIT}")


def make_llm(role, api_key, failures, unreadable):
    """Graphiti's OpenAI client, sending what the role configures. Upstream drops the temperature of newer models and
    adds text.verbosity=low; retries, prompts and parsing stay upstream's. The final failure of every call is also
    kept in `failures`: upstream goes on after some of them with no more than a log line. Dates in a reply that upstream
    could not read are counted in `unreadable`."""
    from graphiti_core.llm_client.config import LLMConfig
    from graphiti_core.llm_client.openai_client import OpenAIClient
    from openai import AsyncOpenAI

    settings = request_settings(role)

    def common(client, model, reasoning):
        effort = settings["effort"]
        if effort is None and client._is_reasoning_model(model):
            effort = client._resolve_reasoning_effort(model, reasoning)
        options = client._prompt_cache_options(model)
        extra = {**({"prompt_cache_options": options} if options is not None else {}), **settings["extra_body"]}
        request = {"model": model, **({"extra_body": extra} if extra else {})}
        if settings["temperature"] is not None:
            request["temperature"] = settings["temperature"]
        return request, effort if "reasoning" not in settings["extra_body"] else None

    class MemoryClient(OpenAIClient):
        async def _create_structured_completion(self, model, messages, temperature, max_tokens, response_model,
                                                reasoning=None, verbosity=None):
            request, effort = common(self, model, reasoning)
            if effort:
                request["reasoning"] = {"effort": effort}
            return await self.client.responses.parse(
                input=messages, text_format=response_model, max_output_tokens=settings["max_tokens"] or max_tokens, **request)

        async def _create_completion(self, model, messages, temperature, max_tokens):
            request, effort = common(self, model, self.reasoning)
            if effort:
                request["reasoning_effort"] = effort
            return await self.client.chat.completions.create(
                messages=messages, response_format={"type": "json_object"},
                max_completion_tokens=settings["max_tokens"] or max_tokens, **request)

        async def generate_response(self, *args, **kwargs):
            try:
                reply = await super().generate_response(*args, **kwargs)
            except Exception as error:
                failures.append(f"model call: {type(error).__name__}: {error}"[:500])
                raise
            unreadable.update(drop_unreadable_dates(getattr(kwargs.get("response_model"), "__name__", None), reply))
            return reply

    config = LLMConfig(api_key=api_key, model=settings["model"], small_model=settings["model"], base_url=settings["base_url"])
    return MemoryClient(config=config, verbosity=None,
                        client=AsyncOpenAI(api_key=api_key, base_url=settings["base_url"], max_retries=8))


def make_driver(uri, user, password, failures):
    """Graphiti's Neo4j driver; failed queries are also kept in `failures`."""
    from graphiti_core.driver.neo4j_driver import Neo4jDriver

    class CheckedDriver(Neo4jDriver):
        async def execute_query(self, cypher_query_, **kwargs):
            try:
                return await super().execute_query(cypher_query_, **kwargs)
            except Exception as error:
                failures.append(f"database query: {type(error).__name__}: {error}"[:500])
                raise

    return CheckedDriver(uri, user, password)


def make_embedder(path, local_calls):
    import asyncio

    from graphiti_core.embedder.client import EmbedderClient
    from sentence_transformers import SentenceTransformer

    model = str(Path(path).expanduser().resolve())
    if not Path(model).is_dir():
        raise FileNotFoundError(f"Local embedder directory not found: {model}")
    with Call(local_calls, "embed", phase="load", model=model, device="cpu"):
        encoder = SentenceTransformer(model, device="cpu", local_files_only=True)
    lock = threading.Lock()

    def encode(texts):
        with lock:  # waiting for it is not work of the model
            with Call(local_calls, "embed", model=model, texts=len(texts), device="cpu") as call:
                vectors = encoder.encode(texts, normalize_embeddings=True)
                call.stop()
                call.tokens = lambda: sum(len(encoder.tokenizer.encode(text, truncation=True, max_length=encoder.max_seq_length))
                                          for text in texts)
        vectors = [[float(value) for value in vector] for vector in vectors]
        if len(vectors) != len(texts) or any(len(vector) != EMBEDDING_DIMS for vector in vectors):
            raise ValueError(f"the local embedder must give {EMBEDDING_DIMS} dimensions per text")
        return vectors

    class LocalEmbedder(EmbedderClient):
        async def create(self, input_data):
            texts = [input_data] if isinstance(input_data, str) else list(input_data)
            return (await asyncio.to_thread(encode, texts[:1]))[0]  # as upstream: the vector of the first text

        async def create_batch(self, input_data_list):
            return await asyncio.to_thread(encode, list(input_data_list)) if input_data_list else []

    return LocalEmbedder()


def make_reranker(local_calls, hooks):
    from graphiti_core.cross_encoder.bge_reranker_client import BGERerankerClient

    with Call(local_calls, "rerank", phase="load", model=RERANKER_MODEL) as call:
        client = BGERerankerClient()
        device = call.device = str(client.model.device)
    lock = threading.Lock()  # facts and entities are ranked at the same time

    def make(predict):
        def timed(pairs, *args, **kwargs):
            with lock, Call(local_calls, "rerank", model=RERANKER_MODEL, texts=len(pairs), device=device) as call:
                scores = predict(pairs, *args, **kwargs)
                call.stop()
                call.tokens = lambda: sum(map(len, client.model.tokenizer(
                    [list(pair) for pair in pairs], truncation=True, max_length=client.model.max_length)["input_ids"]))
            return scores
        return timed

    hooks.replace(client.model, "predict", make, "rerank", RERANKER_MODEL)
    return client


def wanted_indexes():
    """Names of the indexes that upstream creates."""
    from graphiti_core.driver.driver import GraphProvider
    from graphiti_core.graph_queries import get_fulltext_indices, get_range_indices

    queries = [*get_range_indices(GraphProvider.NEO4J), *get_fulltext_indices(GraphProvider.NEO4J)]
    return {re.search(r"INDEX (\w+) IF NOT EXISTS", query)[1] for query in queries}


class GraphitiBackend:
    """Graphiti over one Neo4j connection, one operation at a time."""

    local_calls = None  # the method's recorder of local model calls

    def __init__(self):
        self._loop = self._graphiti = self._driver = self._llm = self._hooks = None
        self._failures, self._unreadable = [], Counter()

    def _run(self, coroutine):
        """Run to the end; an operation that fails leaves no task behind that could still send a request."""
        import asyncio

        self._failures.clear()
        try:
            result = self._loop.run_until_complete(coroutine)
        finally:
            left = asyncio.all_tasks(self._loop)
            for task in left:
                task.cancel()
            if left:
                self._loop.run_until_complete(asyncio.gather(*left, return_exceptions=True))
        if self._failures:
            raise RuntimeError("Graphiti went on after a failure: " + "; ".join(self._failures[:3]))
        return result

    def open(self, role, options):
        """Connect and load the local models. Nothing is written to the database."""
        key_env = role.get("api_key_env") or "OPENAI_API_KEY"
        api_key = os.environ.get(key_env)
        if not api_key:
            raise ValueError(f"No API key for the zep memory role: set {key_env}")
        if not os.environ.get(NEO4J_SECRET_ENV):
            raise ValueError(f"No Neo4j password: set {NEO4J_SECRET_ENV} (scripts/zep-neo4j.sh up says how)")
        check_graphiti()
        os.environ.update(_SDK_ENV, HF_HOME=options["hf_home"])
        self._hooks = Hooks(self.local_calls)
        try:
            # The service first: it is what is most often missing, and it answers at once.
            version = self.connect(options)
            from graphiti_core import Graphiti
            from graphiti_core.llm_client import LLMRuntime, LLMTransport

            self._llm = make_llm(role, api_key, self._failures, self._unreadable)
            runtime = LLMRuntime(model=LLMTransport(self._llm).model(role["model"]))  # one model for every prompt
            self._graphiti = Graphiti(self._driver, llm_runtime=runtime,
                                      embedder=make_embedder(options["embedder_path"], self.local_calls),
                                      cross_encoder=make_reranker(self.local_calls, self._hooks))
        except BaseException:
            self.close()
            raise
        from importlib.metadata import version as package_version

        return {"neo4j_version": version, "packages": {name: package_version(name) for name in _PACKAGES}}

    def connect(self, options):
        """The version of the service. Only reads."""
        import asyncio

        self._loop = asyncio.new_event_loop()
        # Outside the running loop on purpose: inside one, upstream's driver begins to create indexes when it is made.
        self._driver = make_driver(options["neo4j_uri"], options["neo4j_user"], os.environ[NEO4J_SECRET_ENV], self._failures)
        return self._run(self._greet())

    async def _greet(self):
        await self._driver.client.verify_connectivity()
        rows = await self._query("CALL dbms.components() YIELD name, versions, edition "
                                 "RETURN versions[0] + ' ' + edition AS version", routing_="r")
        return rows[0]["version"] if rows else None

    async def _query(self, query, **parameters):
        """Rows as dicts. With routing_="r" the server refuses to write."""
        records, _, _ = await self._driver.execute_query(query, **parameters)
        return [dict(record) for record in records]

    def create_indexes(self):
        self._run(self._create_indexes())
        self.check_indexes()

    async def _create_indexes(self):
        await self._driver.build_indices_and_constraints()
        self._failures.clear()  # two creations of one index may collide, which upstream rightly ignores

    def check_indexes(self):
        """Every index upstream wants is there and ready. Only reads."""
        self._run(self._check_indexes())

    async def _check_indexes(self):
        await self._query("CALL db.awaitIndexes(300)", routing_="r")
        ready = {row["name"] for row in await self._query("SHOW INDEXES YIELD name, state RETURN name, state", routing_="r")
                 if row["state"] == "ONLINE"}
        missing = sorted(wanted_indexes() - ready)
        if missing:
            raise RuntimeError(f"the database lacks {len(missing)} indexes of Graphiti or they are not ready: {', '.join(missing)}")

    def begin(self, group, history):
        self._run(self._query("CREATE (:MemoryBenchBuild {group: $group, history: $history, state: 'building', begun: datetime()})",
                              group=check_group(group), history=history))

    def build(self, group):
        rows = self._run(self._query("MATCH (b:MemoryBenchBuild {group: $group}) RETURN b.history AS history, b.state AS state",
                                     group=check_group(group), routing_="r"))
        return rows[0] if len(rows) == 1 else None

    def move(self, group, history, before, after):
        # The first SET takes the lock, so that the state is read after any other run has let go of the record.
        (row,) = self._run(self._query(
            "MATCH (b:MemoryBenchBuild {group: $group, history: $history}) SET b.moved = datetime() "
            "WITH b WHERE b.state IN $before SET b.state = $after RETURN count(b) AS moved",
            group=check_group(group), history=history, before=list(before), after=after))
        return row["moved"] == 1

    def add(self, group, name, body, time):
        check_group(group)
        from graphiti_core.nodes import EpisodeType

        self._unreadable.clear()
        self._run(self._graphiti.add_episode(
            name=name, episode_body=body, source=EpisodeType.message, source_description="conversation message",
            reference_time=time, group_id=group))
        return dict(self._unreadable)

    def snapshot(self, group):
        """All rows of the group, once every index has caught up. Times are text; of a vector the row
        has the length and a digest."""
        return self._run(self._snapshot(check_group(group)))

    async def _snapshot(self, group):
        async def digested(result):  # one by one: the vectors of a long history would take much memory
            rows = []
            async for record in result:
                row = dict(record)
                if "vector" in row:
                    vector = row["vector"]
                    row.update(dims=len(vector or ()), vector=vector and vector_digest(vector))
                rows.append(row)
            return rows

        await self._query("CALL db.awaitIndexes(300)", routing_="r")
        return {kind: await self._driver.execute_query(query, group=group, routing_="r", result_transformer_=digested)
                for kind, query in _SNAPSHOT.items()}

    def search(self, group, query, top_k):
        check_group(group)
        # Named one by one: by default 1.0 looks for facts only, without the graph route, and orders by fused rank.
        found = self._run(self._graphiti.search(
            query, group_ids=[group], scope=["edges", "nodes"], reranker="cross_encoder", limit=top_k,
            search_methods=["bm25", "cosine_similarity", "breadth_first_search"]))

        def text(value):
            return None if value is None else value.isoformat()

        return {"facts": [{"uuid": edge.uuid, "fact": edge.fact, "valid_at": text(edge.valid_at),
                           "invalid_at": text(edge.invalid_at), "episodes": list(edge.episodes)} for edge in found.edges],
                "entities": [{"uuid": node.uuid, "name": node.name, "summary": node.summary} for node in found.nodes]}

    def clear(self, group):
        check_group(group)
        from graphiti_core.utils.maintenance.graph_data_operations import clear_data

        self._run(clear_data(self._driver, group_ids=[group]))
        self._run(self._query("MATCH (b:MemoryBenchBuild {group: $group}) DELETE b", group=group))  # last: it says what is left

    def close(self):
        loop, self._loop = self._loop, None
        if loop is None:
            return
        try:
            for part in (self._llm and self._llm.client, self._driver):
                if part:
                    loop.run_until_complete(part.close())
            loop.run_until_complete(loop.shutdown_default_executor())
        finally:
            self._graphiti = self._driver = self._llm = None
            if self._hooks is not None:
                self._hooks.restore()
            loop.close()


_SNAPSHOT = {
    "episodes": "MATCH (e:Episodic) WHERE e.group_id = $group "
                "RETURN e.uuid AS uuid, e.name AS name, e.content AS content, toString(e.valid_at) AS valid_at",
    "entities": "MATCH (n:Entity) WHERE n.group_id = $group "
                "RETURN n.uuid AS uuid, n.name AS name, n.summary AS summary, n.name_embedding AS vector",
    "facts": "MATCH (a:Entity)-[r:RELATES_TO]->(b:Entity) WHERE r.group_id = $group "
             "RETURN r.uuid AS uuid, a.uuid AS source, b.uuid AS target, r.name AS name, r.fact AS fact, "
             "toString(r.valid_at) AS valid_at, toString(r.invalid_at) AS invalid_at, "
             "toString(r.expired_at) AS expired_at, r.episodes AS episodes, r.fact_embedding AS vector",
    "mentions": "MATCH (e:Episodic)-[m:MENTIONS]->(n:Entity) WHERE m.group_id = $group "
                "RETURN m.uuid AS uuid, e.uuid AS episode, n.uuid AS entity",
}


def environment_probe(config, deadline):
    """Reads only: the service is asked for its version, nothing of the SDK is imported and no index is made."""
    from ..environment import NOT_APPLICABLE, local_model, role_model

    uri = config["neo4j_uri"] if "neo4j_uri" in config else os.environ.get(NEO4J_URI_ENV) or DEFAULT_NEO4J_URI
    memory = role_model(config, "memory", parameters=lambda s: {  # as request_settings sends them
        "reasoning_effort": (s.get("extra_body") or {}).get("reasoning_effort", s.get("reasoning_effort"))})
    return {"software": [{"package": "graphiti-core", "module": "graphiti_core"}],
            "storage": [{"name": "Neo4j", "kind": "neo4j", "uri": uri, "user": config.get("neo4j_user", "neo4j"),
                         "password_env": NEO4J_SECRET_ENV}],
            "models": {"memory": memory, "native_reader": {"reason": NOT_APPLICABLE},
                       "embedding": local_model(config.get("embedder_path") or DEFAULT_EMBEDDER_PATH, EMBEDDING_DIMS),
                       "reranker": local_model(RERANKER_MODEL)},
            "options": {"top_k": config.get("top_k", 20)}}
