"""MIRIX adapter (docs/spec-mirix.md).

MIRIX runs as a long-lived service (scripts/mirix-service.sh, a container built from
the pinned commit plus third_party/mirix/*.patch). The adapter only connects to it.

- Pure logic (standard library only): write units in the format of MIRIX's own
  evaluations, the role parameters of a model request, how a write's report is
  judged, the official retrieval context, sources, digests, receipts.
- ``Relay``: a loopback HTTP server inside the worker. The MIRIX server sends its
  model requests here with a per-launch token; the relay sets the role's model
  parameters, puts the role's real key in and forwards to the role's ``base_url``
  (the runner's counting proxy). Embeddings are computed here by the local model
  and timed as local model calls.
- ``MirixBackend``: the SDK layer (``mirix`` and the upstream evals), imported only
  inside its methods. Tests replace it with ``config["_backend"]``.
"""

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import sys
import threading
import time

from .. import method_paths, paths
from ..dates import parse_time
from ..telemetry import count_raw_tokens
from ..types import Evidence, History, Question
from .base import MemoryMethod

ADAPTER_VERSION = "1"
MIRIX_PACKAGE = "mirix==0.1.0"
MIRIX_COMMIT = "df4dacd7f8f5f27404da806c9aadbb5bd3514454"
PATCH_DIR = Path(__file__).resolve().parents[2] / "third_party" / "mirix"
DEFAULT_SERVICE_HOME = str(method_paths.home("mirix"))
DEFAULT_EMBEDDER_PATH = str(paths.BGE_SMALL)
DEFAULT_EVALS_DIR = str(method_paths.MIRIX_EVALS)
EMBEDDING_MODEL = "bge-small-en-v1.5"
EMBEDDING_DIM = 384
CONTEXT_WINDOW = 128000
RETRIEVE_LIMIT = 10  # mirix_memory_system.wrap_user_prompt: the SDK default of retrieve_with_conversation
CHUNK_TOKENS = 4096  # evals/_chunking.py DEFAULT_CHUNK_TOKENS (MAB LongMemEval)
LIST_LIMIT = 1000  # MAX_MEMORY_LIMIT of GET /memory/components
FILTER_TAGS = {"scope": "read_write", "kind": "conversation_session"}  # mirix_memory_system.add_chunk
MEMORY_TYPES = ("episodic", "semantic", "procedural", "resource", "knowledge_vault", "core")
# The tools that change a memory (mirix/functions/function_sets/memory_tools.py). A triggered agent that ran none of
# them successfully wrote nothing, whatever its stop reason.
WRITE_TOOLS = {"core_memory_append", "core_memory_rewrite", "episodic_memory_insert", "episodic_memory_merge",
               "episodic_memory_replace", "resource_memory_insert", "resource_memory_update", "semantic_memory_insert",
               "semantic_memory_update", "knowledge_vault_insert", "knowledge_vault_update", "skill_create",
               "skill_edit", "skill_delete"}
CONTEXT_PREFIX = "These are the high-level memories retrieved automatically according to the user's query:\n"
OPTIONS = {"store_root", "llm_roles", "_backend", "service_home", "embedder_path", "embedder_device",
           "evals_dir", "quiet_seconds"}

# evals/main_eval.py ``instructions`` (format_session_chunk), verbatim.
LOCOMO_INSTRUCTIONS = """Instructions:

1. Carefully analyze all utterances from both speakers.
2. The conversation has a timestamp, but the events mentioned in the conversation may have different timestamps. You have to extract the exact date of the mentioned events. Remember that "mentioned at" is not the same as "occurred at" so this has to be noted in the memories.
3. If there is a question about time references (like "last year", "two months ago", etc.), calculate the actual date based on the memory timestamp. For example, if a memory from 4 May 2022 mentions "went to India last year," then the trip occurred in 2021.
4. Always convert relative time references to specific dates, months, or years. For example, convert "last year" to "2022" or "two months ago" to "March 2023" based on the conversation timestamp.
5. Focus only on the content of the memories from both speakers. Do not confuse character names mentioned in memories with the actual users who created those memories.
6. You are supposed to extract the event/fact/semantic knowledge from the conversation. For example, if the conversation happens at 2023 and the conversation says that "John went to India last year", then you should save the fact that "John went to India in 2022". Similarly for all other kinds of memories.
7. Make sure to extract the facts about the characters, such as their name, age, gender, occupation, hometown, etc."""
CAPTION_SUFFIX = '"\n and shared '  # memory_bench/benchmarks/locomo.py appends a BLIP caption like this


def patches():
    return sorted(path.name for path in PATCH_DIR.glob("*.patch"))


def patch_digest():
    """First 12 hex digits of sha256 over the patch files in name order (scripts/mirix-setup.sh: the image tag and
    the org.memory-bench.mirix.patch_digest label). A patch keeps its name when its content changes."""
    digest = hashlib.sha256()
    for name in patches():
        digest.update((PATCH_DIR / name).read_bytes())
    return digest.hexdigest()[:12]


def history_digest(history: History):
    """sha256 of what a build writes from: the benchmark and every session's id, date and messages."""
    content = [history.benchmark, [[s.id, s.date, [[m.speaker, m.role, m.content] for m in s.messages]]
                                   for s in history.sessions]]
    return hashlib.sha256(json.dumps(content, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- write units
def _locomo_turn(message):
    text, caption = message.content, None
    if CAPTION_SUFFIX in text:
        text, _, caption = text.rpartition(CAPTION_SUFFIX)
        caption = caption.strip()
        caption = caption[:-1] if caption.endswith(".") else caption
    lines = [f"{message.speaker.strip()}: {text.strip()}"]
    if caption:
        lines.append(f"[Visual evidence; BLIP caption]: {caption}")
    return lines


def locomo_text(session, number):
    """evals/main_eval.py format_session_chunk (v720=False) for one LoCoMo session. A session without a date gets
    no time sentence (upstream would write "timestamped at None")."""
    opening = "You have access to the conversation between two speakers."
    if session.date:
        opening += f" The conversation is timestamped at {session.date}."
    lines = [opening + "\n", LOCOMO_INSTRUCTIONS]
    header = f"Session {number}"
    if session.date:
        header += f" ({session.date})"
    lines.append(header)
    for message in session.messages:
        lines.extend(_locomo_turn(message))
    return "\n".join(lines)


def session_text(session):
    """evals/mab/longmem_eval.py parse_sessions: "Chat Time" header, then "role: content" lines."""
    body = [f"{str(m.role).strip()}: {str(m.content).strip()}" for m in session.messages]
    if not session.date:
        return "\n".join(body)
    header = f"Chat Time: {session.date}"
    return header + "\n" + "\n".join(body) if body else header


def occurred_at(date):
    """The session time as MIRIX's MAB LongMemEval script passes it (naive ISO), None without one."""
    if not date:
        return None
    try:
        return parse_time(date).isoformat()
    except (TypeError, ValueError):
        return None


def build_chunks(history: History, chunk):
    """The writes of a history: [{"session", "ref", "text", "occurred_at"}], plus the number of undated sessions.
    LoCoMo: one write per session (main_eval.py). Other benchmarks: each session cut by ``chunk(text, 4096)``,
    the official sentence chunker (evals/_chunking.py), every piece with the session's time."""
    chunks, undated = [], 0
    locomo = history.benchmark.lower() == "locomo"
    for index, session in enumerate(history.sessions):
        if not session.messages:
            continue
        when = None if locomo else occurred_at(session.date)
        if (not session.date) if locomo else when is None:
            undated += 1
        pieces = [locomo_text(session, index + 1)] if locomo else (chunk(session_text(session), CHUNK_TOKENS) or [])
        for part, text in enumerate(pieces):
            chunks.append({"session": index, "ref": f"{session.id}#{part}", "text": text, "occurred_at": when})
    return chunks, undated


# --------------------------------------------------------------------------- model requests
LIMIT_FIELDS = ("max_tokens", "max_completion_tokens")


def chat_request(body, role):
    """The request the counting proxy receives: the role's model and parameters over what MIRIX sent."""
    out = dict(body)
    out["model"] = role["model"]
    out["temperature"] = role.get("temperature") if role.get("temperature") is not None else 0
    limits = [field for field in LIMIT_FIELDS if field in role]
    if limits:
        for field in LIMIT_FIELDS:
            out.pop(field, None)
    for setting in (*LIMIT_FIELDS, "reasoning_effort"):
        if setting in role:
            out[setting] = role[setting]
    out.update(role.get("extra_body") or {})
    return out


def unresolved_failures(events):
    """Attempts that failed and were never sent again with the same body (the client gave up)."""
    last = {}
    for event in events:
        if event["kind"] == "chat":
            last[event["key"]] = event
    failed = [e for e in last.values() if not e["ok"]]
    failed += [e for e in events if e["kind"] in ("embed", "rejected") and not e["ok"]]
    return failed


def describe(events):
    return ", ".join(f"{e['kind']} {e.get('role') or ''} status {e['status']}".replace("  ", " ") for e in events)


# --------------------------------------------------------------------------- write report
def classify_report(report):
    """What one write's memory_update_report says (classification by MIRIX itself, tool_failures.argument_error):
    {"infra": [failures that fail the build], "outdated": the report lacks what this patch adds, "mistakes": failed
    tool calls that were the model's mistake, "unwritten": triggered agents that ran no write tool successfully,
    "triggered": agents triggered, "stop_reasons": {reason: agents}, "topic_unusable": topic answers without a topic}.
    """
    if not isinstance(report, dict) or "agents" not in report:
        raise RuntimeError("MIRIX add_sync returned no memory_update_report: the server lacks "
                           f"third_party/mirix patches {patches()}")
    out = {"infra": [], "outdated": False, "mistakes": 0, "unwritten": 0, "triggered": 0, "stop_reasons": {},
           "topic_unusable": 0}

    def usage_failures(owner, usage):
        if not usage:
            return
        for failure in usage.get("tool_failures") or []:
            count = int(failure.get("count") or 0)
            if failure.get("argument_error") is True:
                out["mistakes"] += count
            else:
                out["infra"].append(f"{owner}: {failure.get('tool')} {failure.get('stage')} "
                                    f"{failure.get('exception') or 'error result'} x{count}")
        if usage.get("tool_failures_omitted"):
            out["infra"].append(f"{owner}: {usage['tool_failures_omitted']} unclassified failed tool calls")

    meta = report.get("meta")
    usage_failures("meta agent", meta)
    if isinstance(meta, dict) and "succeeded_tools" not in meta:
        out["outdated"] = True
    agents = report.get("agents") or []
    out["triggered"] = len(agents)
    for agent in agents:
        owner = f"{agent.get('memory_type')} agent"
        if agent.get("error"):
            out["infra"].append(f"{owner} raised {agent['error']}")
            continue
        usage = agent.get("usage") or {}
        usage_failures(owner, usage)
        reason = str(usage.get("stop_reason"))
        out["stop_reasons"][reason] = out["stop_reasons"].get(reason, 0) + 1
        succeeded = agent.get("succeeded_tools")
        if not isinstance(succeeded, dict):
            out["outdated"] = True
            continue
        if not any(count for tool, count in succeeded.items() if tool in WRITE_TOOLS):
            out["unwritten"] += 1
    topics = report.get("topic_extraction")
    if not isinstance(topics, dict):
        out["outdated"] = True
    else:
        for error, count in sorted((topics.get("errors") or {}).items()):
            out["infra"].append(f"topic extraction: {error} x{count} (MIRIX went on without topics)")
        out["topic_unusable"] = int(topics.get("unusable") or 0)
    for where, count in sorted((report.get("swallowed") or {}).items()):
        out["infra"].append(f"{where} x{count} (a model request failed for good and MIRIX went on)")
    return out


# --------------------------------------------------------------------------- memories
def summarize_components(response):
    """({type: total_count}, {type: sha256 of its items, or None}, {type: {"listed", "total"}}, {id: (created, updated)}).

    GET /memory/components lists at most LIST_LIMIT items per type and cannot page. Which items a cut-off listing
    holds is not stable (episodic items are ordered by occurred_at, shared by every write of one session), so a type
    with more items than were listed gets no digest: it is checked by its count only and named in ``count_only``."""
    memories = (response or {}).get("memories")
    if not isinstance(memories, dict):
        raise RuntimeError("MIRIX listed no memories")
    counts, digests, count_only, times = {}, {}, {}, {}
    for kind in MEMORY_TYPES:
        data = memories.get(kind) or {}
        if kind == "core":
            items = [item for scope in sorted((data.get("scopes") or {}))
                     for item in (data["scopes"][scope].get("items") or [])]
        else:
            items = list(data.get("items") or [])
        counts[kind] = int(data.get("total_count") or 0)
        if len(items) < counts[kind]:
            digests[kind] = None
            count_only[kind] = {"listed": len(items), "total": counts[kind]}
        else:
            listed = sorted(json.dumps(item, sort_keys=True, ensure_ascii=False) for item in items)
            digests[kind] = hashlib.sha256(json.dumps(listed).encode("utf-8")).hexdigest()
        for item in items:
            if item.get("id") is not None and kind != "core":
                times[str(item["id"])] = (item.get("created_at"), item.get("updated_at"))
    return counts, digests, count_only, times


def memory_differences(expected_counts, expected_digests, counts, digests):
    """What differs between two summaries, per type; a type without a digest on either side is compared by count."""
    found = []
    for kind in MEMORY_TYPES:
        before, after = (expected_counts or {}).get(kind, 0), counts.get(kind, 0)
        if before != after:
            found.append(f"{kind} count {before} -> {after}")
            continue
        old, new = (expected_digests or {}).get(kind), digests.get(kind)
        if old is None or new is None:
            continue
        if old != new:
            found.append(f"{kind} content differs")
    return found


def coverage_note(count_only):
    if not count_only:
        return ""
    parts = ", ".join(f"{kind} {v['listed']} of {v['total']}" for kind, v in sorted(count_only.items()))
    return f" (checked by count only, the service lists at most {LIST_LIMIT} per type: {parts})"


def _epoch(value):
    if not value:
        return None
    try:
        moment = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.timestamp()


def _write_of(moment, adds):
    """The write ([session, start ms, end ms]) that was running at ``moment`` (epoch seconds), or None."""
    if moment is None:
        return None
    for add in adds:
        if add[1] / 1000 <= moment <= add[2] / 1000:
            return add
    return None


def item_sources(item_id, times, adds):
    """Session-granularity lower bound: the write during which MIRIX created the item. MIRIX stores updated_at to
    the second, so an edit counts as a later write's only when that time is past the end of the creating write."""
    created, updated = times.get(str(item_id), (None, None))
    add = _write_of(_epoch(created), adds)
    if add is None:
        return {"v": 1, "granularity": None, "refs": [], "complete": False, "reason": "no_anchor"}
    later = _epoch(updated)
    edited = later is not None and later > add[2] / 1000
    return {"v": 1, "granularity": "session", "refs": [{"session": add[0], "messages": None}],
            "complete": False, "reason": "updated_memory" if edited else "prior_context"}


def official_context(response):
    """evals/mirix_memory_system.py wrap_user_prompt: (system text, [(type, item, line)])."""
    lines, entries = ["<episodic_memory>"], []
    for kind, data in ((response or {}).get("memories") or {}).items():
        if not data or kind == "graph" or data.get("total_count", 0) == 0:
            continue
        items = data.get("items", [])
        if kind == "episodic" and not items:
            seen, items = set(), []
            for item in data.get("recent", []) + data.get("relevant", []):
                if item.get("id") in seen:
                    continue
                seen.add(item.get("id"))
                items.append(item)
        if not items and "recent" in data:
            items = data.get("recent", [])
        for item in items or []:
            if kind == "core":
                content = f"{item.get('label', '')}: {item.get('value', '')}".strip(": ").strip()
                content = content or item.get("summary", "") or str(item)
            else:
                content = (item.get("summary") or item.get("caption") or item.get("name") or item.get("title")
                           or item.get("description") or item.get("value", "")) or str(item)
                if item.get("timestamp"):
                    content = f"[{item.get('timestamp')}] {content}"
            lines.append(content)
            entries.append((kind, item, content))
    if not entries:
        lines.append("None")
    lines.append("</episodic_memory>")
    return CONTEXT_PREFIX + "\n".join(lines), entries


# --------------------------------------------------------------------------- relay
UPSTREAM_ERROR_CODES = {"server_error", "rate_limit_exceeded", "insufficient_quota", "invalid_api_key",
                        "invalid_request_error", "context_length_exceeded", "model_not_found",
                        "content_filter"}


def upstream_error(status, content):
    """Return a controlled provider error without exposing provider text or arbitrary codes."""
    code = "upstream_error"
    try:
        body = json.loads(content)
    except (ValueError, UnicodeError):
        body = None
    error = body.get("error") if isinstance(body, dict) else None
    candidate = error.get("code") if isinstance(error, dict) else None
    if isinstance(candidate, str) and candidate in UPSTREAM_ERROR_CODES:
        code = candidate
    return {"error": {"message": f"upstream returned HTTP {status}", "type": "upstream_error", "code": code}}


def readable_completion(content):
    try:
        body = json.loads(content)
    except (ValueError, UnicodeError):
        return False
    choices = body.get("choices") if isinstance(body, dict) else None
    if not isinstance(choices, list):
        return False
    for choice in choices:
        message = choice.get("message") if isinstance(choice, dict) else None
        if isinstance(message, dict):
            text, calls = message.get("content"), message.get("tool_calls")
            if (isinstance(text, str) and text.strip()) or (isinstance(calls, list) and calls):
                return True
    return False


class Relay:
    """Loopback endpoint for the MIRIX server and the TaskAgent (see module docstring).

    Every request counts from its arrival: it belongs to the operation running when it arrived (or to none) and is
    in flight until its answer is about to be sent. An operation that ends with a request in flight fails."""

    def __init__(self, roles, backend, local_model, token):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import httpx

        self.roles, self.token, self.backend, self.local_model = roles, token, backend, local_model
        self.lock = threading.Lock()
        self.embed_lock = threading.Lock()  # one local model, one encode at a time; the wait is not timed
        self.window = None  # the events of the operation running now
        self.stray = []  # requests that arrived while no operation ran
        self.in_flight = 0
        self.last_arrival = 0.0
        self.http = httpx.Client(trust_env=False, timeout=httpx.Timeout(1800.0, connect=30.0))
        relay = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass  # never print request details

            def handle_error(self, request, client_address):
                pass

            def do_POST(self):
                relay._serve(self)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, name="mb-mirix-relay", daemon=True)
        self.thread.start()

    @contextmanager
    def operation(self):
        with self.lock:
            stray, self.stray = self.stray, []
            running = self.in_flight
            events = []
            if not stray and not running:
                self.window = events
        if stray or running:
            raise RuntimeError(f"MIRIX sent {len(stray) + running} model or embedding requests outside any "
                               f"operation ({describe(stray) or f'{running} in flight'}): a background task may "
                               "have changed the memory")
        try:
            yield events
        finally:
            with self.lock:
                self.window = None
                running = self.in_flight
        if running:
            raise RuntimeError(f"MIRIX had {running} model or embedding requests still in flight when the operation "
                               "returned: they would change the memory or count towards the next one")

    def _serve(self, handler):
        with self.lock:
            self.last_arrival = time.monotonic()
            self.in_flight += 1
            target = self.window if self.window is not None else self.stray
        event = {"kind": "rejected", "role": None, "status": 500, "ok": False}  # the relay itself failed
        reply = (500, {"error": {"message": "relay error", "type": "relay_error"}}, ())
        try:
            event, reply = self._handle(handler)
        finally:
            with self.lock:
                target.append(event)
                self.in_flight -= 1
        self._reply(handler, *reply)

    def _reply(self, handler, status, body, headers=()):
        data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        handler.send_response(status)
        sent = set()
        for name, value in headers:
            handler.send_header(name, value)
            sent.add(name.lower())
        if "content-type" not in sent:
            handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(data)))
        handler.end_headers()
        handler.wfile.write(data)

    def _authorized(self, handler):
        return hmac.compare_digest(handler.headers.get("Authorization", ""), f"Bearer {self.token}")

    def _handle(self, handler):
        """(event or None, (status, body, headers)) for one request."""
        path = handler.path.split("?", 1)[0]
        raw = handler.rfile.read(int(handler.headers.get("Content-Length") or 0))
        if path in ("/v1/embeddings", "/embeddings"):
            if not self._authorized(handler):
                return ({"kind": "rejected", "role": "embed", "status": 401, "ok": False},
                        (401, {"error": {"message": "invalid relay token"}}, ()))
            return self._embeddings(raw)
        role = next((name for name in self.roles if path == f"/{name}/v1/chat/completions"), None)
        if role is None:
            return ({"kind": "rejected", "role": None, "status": 404, "ok": False},
                    (404, {"error": {"message": "unknown endpoint"}}, ()))
        if not self._authorized(handler):
            return ({"kind": "rejected", "role": role, "status": 401, "ok": False},
                    (401, {"error": {"message": "invalid relay token"}}, ()))
        key = hashlib.sha256(raw).hexdigest()
        try:
            body = json.loads(raw)
            if not isinstance(body, dict):
                raise ValueError("JSON object required")
        except ValueError:
            return ({"kind": "chat", "role": role, "key": key, "status": 400, "ok": False},
                    (400, {"error": {"message": "invalid JSON body"}}, ()))
        settings = self.roles[role]
        secret = os.environ.get(settings.get("api_key_env") or "OPENAI_API_KEY") or "EMPTY"
        headers = {name: value for name, value in handler.headers.items()
                   if name.lower() not in {"host", "content-length", "authorization", "connection",
                                           "transfer-encoding", "keep-alive", "accept-encoding"}}
        headers["Authorization"] = f"Bearer {secret}"
        headers["Content-Type"] = "application/json"
        try:
            response = self.http.post(settings["base_url"].rstrip("/") + "/chat/completions", headers=headers,
                                      content=json.dumps(chat_request(body, settings)).encode("utf-8"))
        except Exception as error:
            return ({"kind": "chat", "role": role, "key": key, "status": None, "ok": False},
                    (502, {"error": {"message": f"relay could not reach the {role} endpoint: "
                                                f"{type(error).__name__}", "type": "upstream_error"}}, ()))
        status = response.status_code
        passed = [(name, value) for name, value in response.headers.items()
                  if name.lower() in {"x-request-id", "retry-after"}]
        if not 200 <= status < 300:
            return ({"kind": "chat", "role": role, "key": key, "status": status, "ok": False},
                    (status, upstream_error(status, response.content), passed))
        if not body.get("stream") and not readable_completion(response.content):
            return ({"kind": "chat", "role": role, "key": key, "status": status, "ok": False, "unreadable": True},
                    (502, {"error": {"message": f"upstream returned HTTP {status} without a readable completion",
                                     "type": "upstream_error", "code": "unreadable_response"}}, passed))
        content_type = [(name, value) for name, value in response.headers.items() if name.lower() == "content-type"]
        return ({"kind": "chat", "role": role, "key": key, "status": status, "ok": True},
                (status, response.content, passed + content_type))

    def _embeddings(self, raw):
        try:
            payload = json.loads(raw)
            texts = payload.get("input")
            texts = [texts] if isinstance(texts, str) else texts
            if not isinstance(texts, list) or not texts or not all(isinstance(t, str) for t in texts):
                raise ValueError("input must be a string or a non-empty list of strings")
            with self.embed_lock:
                device = getattr(self.backend, "device", None)
                if not self.backend.embedder_ready():
                    with self.local_model("embed", model=EMBEDDING_MODEL, device=device, phase="load"):
                        self.backend.load_embedder()
                with self.local_model("embed", model=EMBEDDING_MODEL, device=device, texts=len(texts)):
                    vectors = self.backend.encode(texts)
            if hasattr(vectors, "tolist"):
                vectors = vectors.tolist()
            if len(vectors) != len(texts) or any(len(v) != EMBEDDING_DIM for v in vectors):
                raise ValueError(f"expected {EMBEDDING_DIM} dimensions per embedding")
        except Exception as error:
            return ({"kind": "embed", "status": 400, "ok": False},
                    (400, {"error": {"message": f"embedding failed: {type(error).__name__}"}}, ()))
        return ({"kind": "embed", "status": 200, "ok": True},
                (200, {"object": "list", "model": payload.get("model") or EMBEDDING_MODEL,
                       "data": [{"object": "embedding", "index": i, "embedding": list(v)} for i, v in enumerate(vectors)],
                       "usage": {"prompt_tokens": 0, "total_tokens": 0}}, ()))

    @contextmanager
    def finish_build(self, since):
        """Exclude relay arrivals between the final check and marking the build complete."""
        with self.lock:
            if self.last_arrival > since or self.in_flight or self.stray:
                raise RuntimeError("MIRIX sent requests after the last write returned (or they were still in flight)")
            yield

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.http.close()


# --------------------------------------------------------------------------- method
def _fingerprint(options, memory_model, embedder_path, evals_dir):
    def tree(path):
        path = Path(path)
        if not path.is_dir():
            return None
        return sorted((str(p.relative_to(path)), p.stat().st_size) for p in path.rglob("*") if p.is_file())

    prompts = Path(evals_dir) / "prompts" / "0201a"
    prompt_hash = hashlib.sha256()
    for path in sorted(p for p in prompts.rglob("*") if p.is_file()) if prompts.is_dir() else ():
        prompt_hash.update(str(path.relative_to(prompts)).encode() + b"\0" + path.read_bytes() + b"\0")
    identity = {"options": options, "memory_model": memory_model, "embedder": [EMBEDDING_MODEL, tree(embedder_path)],
                "prompts": prompt_hash.hexdigest(), "commit": MIRIX_COMMIT, "patches": patches(),
                "patch_digest": patch_digest()}
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()[:16]


class MirixMethod(MemoryMethod):
    name = "mirix"
    settle_overlap = False
    background_requests = False

    def __init__(self, config, backend=None):
        config = dict(config or {})
        unknown = set(config) - OPTIONS
        if unknown:
            raise ValueError(f"unknown mirix method_config keys: {', '.join(sorted(unknown))}")
        if "store_root" not in config:
            raise ValueError("mirix requires store_root")
        roles = config.get("llm_roles") or {}
        for role in ("memory", "reader"):
            settings = roles.get(role)
            if not isinstance(settings, dict) or not settings.get("model"):
                raise ValueError(f"mirix requires the '{role}' LLM role with a model")
            url = settings.get("base_url")
            if not isinstance(url, str) or not url.strip():
                raise ValueError(f"mirix {role} role requires base_url (the counting proxy)")
        self.roles = {role: dict(roles[role]) for role in ("memory", "reader")}
        self.store_root = Path(config["store_root"]).expanduser()
        self.service_home = str(Path(config.get("service_home") or DEFAULT_SERVICE_HOME).expanduser())
        self.evals_dir = str(config.get("evals_dir") or DEFAULT_EVALS_DIR)
        self.embedder_path = str(config.get("embedder_path") or DEFAULT_EMBEDDER_PATH)
        self.quiet_seconds = float(config.get("quiet_seconds", 2.0))
        options = {k: v for k, v in config.items()
                   if k not in {"store_root", "llm_roles", "_backend", "service_home", "evals_dir", "embedder_path",
                               "quiet_seconds"}}
        self.fingerprint = _fingerprint(options, self.roles["memory"]["model"], self.embedder_path, self.evals_dir)
        self.backend = backend if backend is not None else config.get("_backend") or MirixBackend(
            self.embedder_path, config.get("embedder_device") or "cpu", self)
        self._state = {}  # history id -> what was built or checked: user, counts, digest, item times, writes
        self._token = secrets.token_hex(24)
        self.relay = Relay(self.roles, self.backend, self.local_model, self._token)
        try:
            opened = self.backend.open(
                service_home=self.service_home, evals_dir=self.evals_dir,
                llm_config={"model": self.roles["memory"]["model"], "model_endpoint_type": "openai",
                            "model_endpoint": f"{self.relay.url}/memory/v1", "api_key": self._token,
                            "context_window": CONTEXT_WINDOW,
                            "temperature": self.roles["memory"].get("temperature") or 0},
                # "openrouter": MIRIX's OpenAI-style embedding client, the only one that sends a key
                # (mirix/embeddings.py OpenRouterEmbedding); the relay computes the vectors locally.
                embedding_config={"embedding_endpoint_type": "openrouter",
                                  "embedding_endpoint": f"{self.relay.url}/v1", "api_key": self._token,
                                  "embedding_model": EMBEDDING_MODEL, "embedding_dim": EMBEDDING_DIM})
            self.client_id = str(opened["client_id"])
        except BaseException:
            self.relay.close()
            raise
        self._closed = False

    # ----------------------------------------------------------- helpers
    def _dir(self, history_id):
        if not history_id or Path(history_id).name != history_id or history_id in {".", ".."}:
            raise ValueError("mirix history id must be a nonempty path component")
        return self.store_root / history_id

    def _markers(self, history_id, user_id):
        """Where a detected change is recorded: next to the receipt, and in the service home, which every cache_dir
        that refers to this user shares."""
        return [self._dir(history_id) / f"changed-{user_id}.json",
                Path(self.service_home) / "changed" / f"{user_id}.json"]

    def _mark_changed(self, history_id, user_id, what, differences):
        record = json.dumps({"user_id": user_id, "history_id": history_id, "detected_in": what,
                             "differences": differences, "at": datetime.now(timezone.utc).isoformat()})
        for marker in self._markers(history_id, user_id):
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(record, encoding="utf-8")

    def _check_unchanged(self, history_id, state, what):
        counts, digests, count_only, _ = self._snapshot(state["user_id"])
        differences = memory_differences(state["counts"], state["digests"], counts, digests)
        if differences:
            self._mark_changed(history_id, state["user_id"], what, differences)
        return differences, count_only

    def _snapshot(self, user_id):
        return summarize_components(self.backend.components(user_id, LIST_LIMIT))

    def _check_events(self, events, what):
        failed = unresolved_failures(events)
        if failed:
            raise RuntimeError(f"MIRIX {what}: a request failed and was not retried successfully ({describe(failed)})")

    # ----------------------------------------------------------- build registry
    def _registry(self):
        """Which build each MIRIX user of this method belongs to and whether it completed. It sits in the service home,
        which every cache_dir that uses this service shares."""
        return Path(self.service_home) / "builds"

    def _register(self, user_id, **fields):
        path = self._registry() / f"{user_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        entry = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"user_id": user_id}
        entry.update(fields)
        temp = path.with_suffix(f".{os.getpid()}.tmp")
        temp.write_text(json.dumps(entry, sort_keys=True), encoding="utf-8")
        temp.replace(path)

    def _registered(self, user_id):
        path = self._registry() / f"{user_id}.json"
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def _clean_unfinished(self, history_id, building):
        """Delete the memories of this history's builds that never completed: the user building.json names and every
        build the registry has as still building. Only the registry decides: a user it has as complete, or does not
        know, is never touched."""
        candidates = set()
        if building.exists():
            try:
                left = json.loads(building.read_text(encoding="utf-8")).get("user_id")
            except ValueError:
                left = None
            if isinstance(left, str) and left:
                candidates.add(left)
        if self._registry().is_dir():
            for path in self._registry().glob("*.json"):
                try:
                    entry = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if entry.get("history_id") == history_id and entry.get("state") == "building":
                    candidates.add(str(entry.get("user_id")))
        for user_id in sorted(candidates):
            entry = self._registered(user_id)
            if entry and entry.get("state") == "building" and entry.get("history_id") == history_id:
                self.backend.delete_memories(user_id)
                self._register(user_id, state="cleaned", cleaned=time.time())
        if building.exists():
            building.unlink()

    # ----------------------------------------------------------- write
    def ingest(self, history: History) -> dict:
        with self.relay.operation():
            pass  # requests that arrived since the last operation fail this one
        folder = self._dir(history.id)
        folder.mkdir(parents=True, exist_ok=True)
        building = folder / "building.json"
        self._clean_unfinished(history.id, building)
        chunks, undated = build_chunks(history, self.backend.chunk)
        user_id = f"mb-{history.id}-{self.fingerprint[:8]}-{secrets.token_hex(4)}"
        self._register(user_id, history_id=history.id, store_root=str(self.store_root), fingerprint=self.fingerprint,
                       started=time.time(), state="building")
        temp = building.with_suffix(".tmp")
        temp.write_text(json.dumps({"user_id": user_id}), encoding="utf-8")
        temp.replace(building)
        self.backend.create_user(user_id)
        adds, mistakes, unwritten, idle, unusable, stops = [], 0, 0, 0, 0, {}
        last = time.monotonic()
        for chunk in chunks:
            with self.unit("chunk", chunk["ref"], raw_tokens=count_raw_tokens(chunk["text"])):
                with self.relay.operation() as events:
                    start = time.time()
                    response = self.backend.add(user_id, chunk["text"], chunk["occurred_at"])
                    end = time.time()
                    last = time.monotonic()
                if not isinstance(response, dict) or response.get("success") is not True:
                    raise RuntimeError(f"MIRIX write of {chunk['ref']} did not succeed")
                self._check_events(events, f"write of {chunk['ref']}")
                report = classify_report(response.get("memory_update_report"))
                if report["infra"]:
                    raise RuntimeError(f"MIRIX write of {chunk['ref']} failed: {'; '.join(report['infra'])}")
                if report["outdated"]:
                    raise RuntimeError("MIRIX add_sync returned a memory_update_report without the tools that ran or "
                                       "the topic extractions: the server runs an older third_party/mirix patch")
                mistakes, unwritten = mistakes + report["mistakes"], unwritten + report["unwritten"]
                unusable += report["topic_unusable"]
                for reason, count in report["stop_reasons"].items():
                    stops[reason] = stops.get(reason, 0) + count
                idle += report["triggered"] == 0
                adds.append([chunk["session"], int(start * 1000), int(end * 1000) + 1])
        with self.phase("settle"):
            time.sleep(self.quiet_seconds)
            counts, digests, count_only, times = self._snapshot(user_id)
        receipt = {"adapter_version": ADAPTER_VERSION, "mirix_commit": MIRIX_COMMIT, "mirix_patches": patches(),
                   "patch_digest": patch_digest(), "fingerprint": self.fingerprint, "client_id": self.client_id,
                   "history_id": history.id, "history_digest": history_digest(history), "user_id": user_id,
                   "sessions": len({c["session"] for c in chunks}), "chunks": len(chunks),
                   "undated_sessions": undated, "counts": counts, "digest": digests, "digest_complete": not count_only,
                   "count_only": count_only,
                   "failed_tool_calls": mistakes, "unwritten_agents": unwritten, "stop_reasons": stops,
                   "topic_extraction_unusable": unusable, "adds_without_update": idle, "adds": adds}
        with self.relay.finish_build(last):
            self._register(user_id, state="complete", finished=time.time())
        building.unlink()
        self._state[history.id] = {"user_id": user_id, "counts": counts, "digests": digests, "times": times,
                                   "adds": adds}
        return receipt

    def restore(self, history: History, receipt: dict) -> None:
        with self.relay.operation():
            pass
        receipt = receipt or {}
        if not receipt.get("history_digest"):
            raise ValueError(f"mirix receipt for {history.id} has no history digest (made by an older adapter); "
                             "build it again")
        if receipt.get("history_id") != history.id:
            raise ValueError(f"mirix receipt for {history.id} was built from another history or has no history_id")
        if receipt.get("history_digest") != history_digest(history):
            raise ValueError(f"mirix receipt for {history.id} was built from another history (or another version of "
                             "its content): history_digest differs")
        expected = {"adapter_version": ADAPTER_VERSION, "mirix_commit": MIRIX_COMMIT, "mirix_patches": patches(),
                    "patch_digest": patch_digest(), "fingerprint": self.fingerprint, "client_id": self.client_id}
        for field, value in expected.items():
            if receipt.get(field) != value:
                raise ValueError(f"mirix receipt for {history.id}: {field} is {receipt.get(field)!r}, "
                                 f"this setup has {value!r}")
        user_id = receipt.get("user_id")
        if not isinstance(user_id, str) or not user_id:
            raise ValueError(f"mirix receipt for {history.id} names no user")
        for marker in self._markers(history.id, user_id):
            if marker.exists():
                raise RuntimeError(f"MIRIX memory of {history.id} changed after it was built (see {marker}); "
                                   "build it again")
        if not isinstance(receipt.get("digest"), dict):
            raise ValueError(f"mirix receipt for {history.id} has no per-type digest")
        try:
            counts, digests, count_only, times = self._snapshot(user_id)
        except LookupError:
            raise RuntimeError(f"MIRIX user {user_id} of the receipt for {history.id} does not exist in the service; "
                               "build it again") from None
        differences = memory_differences(receipt.get("counts"), receipt["digest"], counts, digests)
        if differences:
            raise RuntimeError(f"MIRIX memory of {history.id} does not match its receipt: {'; '.join(differences)}"
                               f"{coverage_note(count_only or receipt.get('count_only'))}")
        self._state[history.id] = {"user_id": user_id, "counts": counts, "digests": receipt["digest"],
                                   "times": times, "adds": [list(a) for a in receipt.get("adds") or []]}

    # ----------------------------------------------------------- questions
    def _user(self, question):
        state = self._state.get(question.history_id)
        if state is None:
            raise KeyError(f"mirix history not ingested or restored: {question.history_id}")
        return state

    def _retrieve(self, state, text, events):
        response = self.backend.retrieve(state["user_id"], text, RETRIEVE_LIMIT)
        if not isinstance(response, dict) or response.get("success") is False:
            raise RuntimeError("MIRIX retrieval did not succeed")
        if response.get("errors"):
            raise RuntimeError(f"MIRIX retrieval failed for {', '.join(sorted(response['errors']))}")
        self._check_events(events, "retrieval")
        if response.get("extraction_status") == "fallback":
            error = response.get("extraction_error")
            answered = any(e["kind"] == "chat" and e.get("role") == "memory" and e["ok"] for e in events)
            if error != "TopicExtractionError" or not answered:
                # Only a model answer without a usable topic is tolerated (MIRIX retrieves with the question's text);
                # a failed request, a MIRIX error or a missing configuration fails the question.
                raise RuntimeError(f"MIRIX topic extraction for this retrieval failed ({error or 'no error class'}); "
                                   "MIRIX went on with the question's text")
        return response

    def recall(self, question: Question) -> Evidence:
        state = self._user(question)
        with self.relay.operation() as events:
            response = self._retrieve(state, question.text, events)
        text, entries = official_context(response)
        items = []
        for kind, item, line in entries:
            entry = {"text": line, "memory_type": kind}
            if item.get("id") is not None:
                entry["id"] = str(item["id"])
            if item.get("timestamp"):
                entry["timestamp"] = str(item["timestamp"])
            entry["sources"] = item_sources(item.get("id"), state["times"], state["adds"])
            items.append(entry)
        return Evidence(text=text, items=items)

    def native_answer(self, question: Question):
        state = self._user(question)
        with self.relay.operation() as events:
            response = self._retrieve(state, question.text, events)
            context, _ = official_context(response)
            messages = [{"role": "system", "content": context}]
            if question.as_of:
                messages.append({"role": "system", "content": f"Current date: {question.as_of}"})
            messages.append({"role": "user", "content": question.text})
            result = self.backend.answer(state["user_id"], messages, base_url=f"{self.relay.url}/reader/v1",
                                         api_key=self._token, model=self.roles["reader"]["model"])
        self._check_events(events, "native answer")
        counts = summarize_components(self.backend.components(state["user_id"], 1))[0]
        differences = memory_differences(state["counts"], {}, counts, {})
        if differences:
            self._mark_changed(question.history_id, state["user_id"], "native_answer", differences)
            raise RuntimeError(f"MIRIX memory changed during or before this native answer: {'; '.join(differences)}"
                               " (marked so that restoring it fails)")
        if not isinstance(result, dict):
            raise RuntimeError("MIRIX TaskAgent returned no result")
        answer = result.get("answer")
        if result.get("error") or not isinstance(answer, str) or not answer.strip() or answer.startswith("Error in"):
            raise RuntimeError(f"MIRIX TaskAgent gave no answer ({result.get('error') or 'empty or error text'})")
        return answer

    # ----------------------------------------------------------- close
    def close(self):
        if self._closed:
            return
        self._closed = True
        changed = []
        try:
            with self.relay.operation():
                pass
            for history_id, state in self._state.items():
                differences, count_only = self._check_unchanged(history_id, state, "close")
                if differences:
                    changed.append(f"{history_id}: {'; '.join(differences)}{coverage_note(count_only)}")
        finally:
            try:
                self.backend.close()
            finally:
                self.relay.close()
        if changed:
            message = (f"MIRIX memory changed while this run used it ({', '.join(changed)}); "
                       "marked so that restoring it fails")
            print(f"memory-bench: {message}", file=sys.stderr, flush=True)
            raise RuntimeError(message)


def create(config) -> MemoryMethod:
    return MirixMethod(config)


def environment_probe(config, deadline):
    """Read the deployment record without opening the SDK, model or service."""
    from ..environment import NOT_APPLICABLE

    home = Path(config.get("service_home") or DEFAULT_SERVICE_HOME).expanduser()
    record, reason = {}, "timeout"
    if time.monotonic() < deadline:
        reason = "record_unreadable"
        try:
            loaded = json.loads((home / "service.json").read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                record, reason = loaded, "record_field_missing"
        except (OSError, ValueError):
            pass

    def field(key, pattern):
        value = record.get(key)
        return value if isinstance(value, str) and re.fullmatch(pattern, value) else None

    version_pattern = r"[0-9]+(?:\.[0-9]+){1,3}"
    software = {"package": "mirix", "source": "deployment_record", "missing": {}}
    for name, pattern in (("version", version_pattern), ("commit", r"[0-9a-f]{40}"),
                          ("patch_digest", r"[0-9a-f]{12}")):
        value = field(name, pattern)
        if value:
            software[name] = value
        else:
            software["missing"][name] = reason
    names = record.get("patches")
    if isinstance(names, list) and all(isinstance(name, str) and re.fullmatch(r"[\w.-]+\.patch", name, re.ASCII)
                                       for name in names):
        software["patches"] = names
    else:
        software["missing"]["patches"] = reason

    storage = []
    for name, kind, key in (("PostgreSQL", "postgres", "postgres_version"),
                            ("pgvector", "pgvector", "pgvector_version")):
        version = field(key, version_pattern)
        storage.append({"name": name, "kind": kind, "source": "deployment_record",
                        **({"version": version} if version else {"reason": reason})})

    roles = config.get("llm_roles") or {}
    models = {}
    for name, role in (("memory", "memory"), ("native_reader", "reader")):
        settings = roles.get(role) or {}
        effective = chat_request({}, settings) if settings.get("model") else {}
        models[name] = ({"model": effective["model"], "source": "role_config",
                         "temperature": effective.get("temperature"),
                         "reasoning_effort": effective.get("reasoning_effort")}
                        if effective else {"reason": "model_not_configured"})
    embedder = config.get("embedder_path") or EMBEDDING_MODEL
    models["reranker"] = {"reason": NOT_APPLICABLE}
    models["embedding"] = {"model": Path(embedder).name, "source": "adapter_config",
                           "dimensions": EMBEDDING_DIM, "dimensions_source": "adapter_config"}
    return {"software": [software], "storage": storage, "models": models,
            "options": {"graph_memory": False, "autodream": False}}


# --------------------------------------------------------------------------- SDK layer
class MirixBackend:
    """The MIRIX SDK and upstream evals (<data root>/mirix). Everything is imported inside the methods."""

    def __init__(self, embedder_path, device, method):
        self.embedder_path, self.device, self.method = embedder_path, device, method
        self._model = None
        self._loop = None
        self._client = None
        self._lock_file = None
        self._task_agent = None
        self._chunker = None

    # ----------------------------------------------------------- service
    def open(self, *, service_home, llm_config, embedding_config, evals_dir):
        import asyncio
        import fcntl

        home = Path(service_home)
        service = json.loads((home / "service.json").read_text(encoding="utf-8"))
        if (service.get("commit") != MIRIX_COMMIT or service.get("patches") != patches()
                or service.get("patch_digest") != patch_digest()):
            raise RuntimeError(f"MIRIX service in {home} runs commit {service.get('commit')} with patches "
                               f"{service.get('patches')} (content {service.get('patch_digest')}); this adapter needs "
                               f"{MIRIX_COMMIT} with {patches()} (content {patch_digest()}) "
                               "(rebuild with scripts/mirix-setup.sh and restart scripts/mirix-service.sh)")
        self._lock_file = open(home / "mirix.lock", "a+")
        try:
            fcntl.flock(self._lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self._lock_file.close()
            self._lock_file = None
            raise RuntimeError(f"another run is using the MIRIX service in {home}") from None
        key = os.environ.get("MIRIX_API_KEY") or (home / "api-key").read_text(encoding="utf-8").strip()
        os.environ["MIRIX_API_KEY"] = key  # the TaskAgent builds its own client from the environment
        os.environ["MIRIX_API_URL"] = service["api_url"]
        os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(Path.home() / ".cache/memory-bench/tiktoken"))
        from mirix import MirixClient
        import yaml

        self._loop = asyncio.Runner()
        self._client = MirixClient(base_url=service["api_url"], api_key=key, write_scope="read_write",
                                   timeout=1800, max_retries=0)
        config = yaml.safe_load((Path(evals_dir) / "configs" / "0201c.yaml").read_text(encoding="utf-8"))
        config.pop("topic_extraction_llm_config", None)  # read by no MIRIX code; carries a key placeholder
        config["llm_config"], config["embedding_config"] = llm_config, embedding_config
        config["meta_agent_config"]["system_prompts_folder"] = str(Path(evals_dir) / "prompts" / "0201a")
        meta = self._loop.run(self._client.initialize_meta_agent(config=config, update_agents=True))
        if meta is None:
            raise RuntimeError("MIRIX client has no write-enabled meta agent")
        self.evals_dir = evals_dir
        return {"client_id": meta.created_by_id}

    def create_user(self, user_id):
        self._loop.run(self._client.create_or_get_user(user_id=user_id, user_name=user_id))

    def delete_memories(self, user_id):
        import httpx

        async def wipe():
            try:
                await self._client._request("DELETE", f"/users/{user_id}/memories")
            except httpx.HTTPStatusError as error:
                if error.response.status_code != 404:
                    raise
                try:
                    await self._check_user(user_id)
                except LookupError:
                    self._client._known_users.discard(user_id)
                    return
                raise

        self._loop.run(wipe())

    def add(self, user_id, text, occurred_at):
        return self._loop.run(self._client.add(
            user_id, [{"role": "user", "content": text}], chaining=False, async_add=False,
            filter_tags=dict(FILTER_TAGS), occurred_at=occurred_at))

    async def _check_user(self, user_id):
        import httpx

        try:
            await self._client._request("GET", f"/users/{user_id}")
        except httpx.HTTPStatusError as error:
            if error.response.status_code == 404:
                raise LookupError(f"MIRIX user {user_id} does not exist") from None
            raise

    def _existing(self, user_id):
        """Mark the checked user as known so list and retrieve cannot auto-create it."""
        if user_id not in self._client._known_users:
            self._loop.run(self._check_user(user_id))
            self._client._known_users.add(user_id)

    def components(self, user_id, limit):
        self._existing(user_id)
        return self._loop.run(self._client.list_memory_components(user_id, memory_type="all", limit=limit))

    def retrieve(self, user_id, text, limit):
        self._existing(user_id)
        return self._loop.run(self._client.retrieve_with_conversation(
            user_id, [{"role": "user", "content": [{"type": "text", "text": text}]}], limit=limit))

    # ----------------------------------------------------------- native answer
    def _load_task_agent(self, base_url):
        import importlib.util

        import dotenv
        import httpx
        from openai import OpenAI

        evals = Path(self.evals_dir)
        spec = importlib.util.spec_from_file_location("mb_mirix_task_agent", evals / "task_agent.py")
        module = importlib.util.module_from_spec(spec)
        saved_path, saved_load = sys.path[:], dotenv.load_dotenv
        dotenv.load_dotenv = lambda *args, **kwargs: False  # the evals would read a .env from the working directory
        try:
            sys.path.insert(0, str(evals))
            spec.loader.exec_module(module)
        finally:
            sys.path[:] = saved_path
            dotenv.load_dotenv = saved_load
        module.asyncio = self._loop  # TaskAgent calls asyncio.run; one loop keeps the SDK connections usable

        def reader(**kwargs):
            return OpenAI(**kwargs, base_url=base_url, timeout=1800,
                          http_client=httpx.Client(trust_env=False, timeout=1800))

        module.OpenAI = reader
        return module.TaskAgent

    def answer(self, user_id, messages, *, base_url, api_key, model):
        if self._task_agent is None:
            self._task_agent = self._load_task_agent(base_url)
        agent = self._task_agent(mirix_config_path="", api_key=api_key, model=model, user_id=user_id, read_only=True)
        agent.mirix_client._known_users.add(user_id)  # its read-only guard would refuse the create-or-get POST
        return agent.answer(messages, user_id=user_id)

    # ----------------------------------------------------------- local work
    def chunk(self, text, tokens):
        if self._chunker is None:
            import importlib.util

            os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(Path.home() / ".cache/memory-bench/tiktoken"))
            spec = importlib.util.spec_from_file_location("mb_mirix_chunking", Path(self.evals_dir) / "_chunking.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self._chunker = module.chunk_text_into_sentences
        return self._chunker(text, chunk_size=tokens)

    # The relay serializes these and times loading and inference apart (Relay._embeddings).
    def embedder_ready(self):
        return self._model is not None

    def load_embedder(self):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(self.embedder_path, device=self.device, local_files_only=True)

    def encode(self, texts):
        return self._model.encode(list(texts), show_progress_bar=False)

    def close(self):
        try:
            if self._client is not None:
                self._loop.run(self._client.close())
        finally:
            if self._loop is not None:
                self._loop.close()
            if self._lock_file is not None:
                self._lock_file.close()
