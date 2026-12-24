"""OpenClaw memory adapter (docs/spec-p4-openclaw.md).

Two layers:

- pure logic (stdlib + memory_bench only): one markdown note per session, openclaw.json,
  CLI argv, JSON parsing, receipts, restore checks, evidence;
- backend (``DockerBackend``): one long-lived container, one ``docker exec`` per command.

Backend interface (a fake backend in ``config["_backend"]`` implements the same):
``start(store_root, image)``,
``exec(state_dir, argv, env_names, timeout) -> (returncode, stdout, stderr)``, ``close()``.
"""

import atexit
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading
from uuid import uuid4

from ..dates import fmt_utc, parse_time
from ..telemetry import count_raw_tokens
from ..types import Evidence, History, Question
from .base import MemoryMethod


ADAPTER_VERSION = "1"
DEFAULT_IMAGE = "memory-bench/openclaw:8182c6b67"
DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
AGENT_ID = "main"
EMBED_KEY = "BENCH_EMBED_KEY"
CHAT_KEY = "BENCH_CHAT_KEY"
KEY_NAMES = (EMBED_KEY, CHAT_KEY)
# Container variable -> the LLM role whose api_key_env supplies its value.
KEY_ROLES = {EMBED_KEY: "memory", CHAT_KEY: "reader"}
STEP = timedelta(seconds=1)
FALLBACK_TIME = datetime(2000, 1, 1)
STDERR_TAIL = 2000
NOTE_PATH = re.compile(r"memory/(\d{4}-\d{2}-\d{2})-[^/]+\.md")

NATIVE_DATE_LINE = "The current date is {as_of}.\n"
NATIVE_INSTRUCTION = (
    "Before answering, search your memory with the memory_search tool "
    "(use memory_get to read more of a note when needed). "
    "Then answer the question below.\n\nQuestion: "
)


class OpenClawError(RuntimeError):
    pass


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
    """Per-message naive-UTC times (1 s step) and the fallback count."""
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


def _empty_session_time(session):
    try:
        return parse_time(session.date)
    except ValueError:
        return FALLBACK_TIME


def build_notes(history: History):
    """``[(file name, session time, content)]`` per session, and the fallback count."""
    times, fallback = assign_times(history)
    notes = []
    for session, session_times in zip(history.sessions, times):
        start = session_times[0] if session_times else _empty_session_time(session)
        lines = [f"# Session {session.id} — {fmt_utc(start)}"]
        lines += [f"[{fmt_utc(time)}] {m.speaker}({m.role}): {m.content}"
                  for m, time in zip(session.messages, session_times)]
        name = f"{start.date().isoformat()}-{session.id}.md"
        notes.append((name, fmt_utc(start), "\n".join(lines) + "\n"))
    return notes, fallback


def reader_request_params(reader_role):
    """Reader settings as OpenClaw ``params.extra_body``, which is merged into the request.

    Mirrors memory_bench.llm: same temperature (default 0), reasoning_effort and extra_body.
    """
    body = {"temperature": reader_role.get("temperature")}
    if body["temperature"] is None:
        body["temperature"] = 0
    if reader_role.get("reasoning_effort") is not None:
        body["reasoning_effort"] = reader_role["reasoning_effort"]
    body.update(reader_role.get("extra_body") or {})
    return {"extra_body": body}


def build_config(workspace, memory_role, reader_role, embedding_model):
    """openclaw.json for one history; keys appear only as ``${NAME}`` references."""
    model = reader_role["model"]
    return {
        "agents": {"defaults": {
            "workspace": str(workspace),
            # No BOOTSTRAP.md onboarding persona in the single-turn native answer.
            "skipBootstrap": True,
            "startupContext": {"enabled": False},
            "model": {"primary": f"bench/{model}"},
            "params": reader_request_params(reader_role),
        }},
        "channels": {},
        "cron": {"enabled": False},
        "update": {"checkOnStart": False},
        "plugins": {
            "allow": ["memory-core"],
            "slots": {"memory": "memory-core"},
            "entries": {"memory-core": {"enabled": True,
                                        "config": {"dreaming": {"enabled": False}}}},
        },
        "tools": {"allow": ["memory_search", "memory_get"]},
        "memory": {"search": {
            "provider": "openai-compatible",
            "model": embedding_model,
            "fallback": "none",
            "sources": ["memory"],
            # Default-on, and would add "sessions" to the index: answers would leak across questions.
            "rememberAcrossConversations": False,
            "experimental": {"sessionMemory": False},
            "remote": {"baseUrl": memory_role.get("base_url") or DEFAULT_BASE_URL,
                       "apiKey": "${" + EMBED_KEY + "}"},
        }},
        "models": {
            "catalogRefresh": {"enabled": False},
            "providers": {"bench": {
                "baseUrl": reader_role.get("base_url") or DEFAULT_BASE_URL,
                "apiKey": "${" + CHAT_KEY + "}",
                "api": "openai-completions",
                # reasoning False: OpenClaw adds no reasoning_effort of its own (else "high").
                "models": [{"id": model, "name": model, "reasoning": False}],
            }},
        },
    }


def redact(text, secrets):
    for secret in sorted((s for s in secrets if s), key=len, reverse=True):
        text = text.replace(secret, "***")
    return text


def stderr_tail(stderr, secrets):
    """Decoded, redacted, then truncated (so no partial secret survives the cut)."""
    if isinstance(stderr, bytes):
        stderr = stderr.decode("utf-8", errors="replace")
    return redact(stderr or "", secrets)[-STDERR_TAIL:]


def parse_json(stdout, what):
    """The CLI's JSON document, tolerating plain log lines printed before it."""
    for match in re.finditer(r"^[\[{]", stdout or "", re.M):
        try:
            return json.loads(stdout[match.start():])
        except ValueError:
            continue
    raise OpenClawError(f"openclaw {what} returned no JSON document")


def parse_status(payload):
    """The main agent's memory-source counts from ``memory status --json``.

    Returns ``{"files", "chunks", "session_files", "sources"}``.
    """
    if isinstance(payload, list):
        for entry in payload:
            if isinstance(entry, dict) and entry.get("agentId") == AGENT_ID:
                status = entry.get("status")
                if not isinstance(status, dict):
                    continue
                counts, session_files = status, 0
                if isinstance(status.get("sourceCounts"), list):
                    by_source = {row.get("source"): row for row in status["sourceCounts"]
                                 if isinstance(row, dict)}
                    counts = by_source.get("memory", {})
                    session_files = by_source.get("sessions", {}).get("files", 0)
                files, chunks = counts.get("files"), counts.get("chunks")
                if type(files) is int and type(chunks) is int:
                    return {"files": files, "chunks": chunks, "session_files": session_files,
                            "sources": status.get("sources") or []}
    raise OpenClawError("openclaw memory status reported no file/chunk counts for agent main")


def parse_search(payload, secrets=()):
    """``results`` from ``memory search --json``; degraded outcomes are errors, not empty."""
    if not isinstance(payload, dict):
        raise OpenClawError("openclaw memory search returned an unexpected document")
    problems = {key: payload[key] for key in ("stale", "warning", "status", "error")
                if payload.get(key)}
    if problems or payload.get("ok") is False or not isinstance(payload.get("results"), list):
        detail = redact(json.dumps(problems, ensure_ascii=False), secrets)[:STDERR_TAIL]
        raise OpenClawError(f"openclaw memory search is unusable: {detail}")
    return payload["results"]


def render_evidence(results, session_times):
    """``session_times`` maps note file names to the session's ISO time."""
    lines, items = [], []
    for row in results:
        path, snippet = row["path"], row["snippet"]
        match = NOTE_PATH.fullmatch(path)
        lines.append(f"[{match[1]}] {snippet}" if match else snippet)
        items.append({
            "text": snippet,
            "score": row.get("score"),
            "timestamp": session_times.get(path.removeprefix("memory/")) if match else None,
            "path": path,
            "start_line": row.get("startLine"),
            "end_line": row.get("endLine"),
        })
    return Evidence(text="\n".join(lines), items=items)


def native_prompt(question: Question):
    date = NATIVE_DATE_LINE.format(as_of=question.as_of) if question.as_of else ""
    return f"{date}{NATIVE_INSTRUCTION}{question.text}"


def parse_answer(payload, secrets=()):
    """Reply text and tool-call count (or None) from ``agent --local --json``."""
    if not isinstance(payload, dict):
        raise OpenClawError("openclaw agent returned an unexpected document")
    meta = payload.get("meta") if isinstance(payload.get("meta"), dict) else {}
    payloads = payload.get("payloads") if isinstance(payload.get("payloads"), list) else []
    replies = [p for p in payloads if isinstance(p, dict)
               and isinstance(p.get("text"), str) and p["text"].strip()]
    texts = [p["text"] for p in replies if not p.get("isError") and not p.get("isReasoning")]
    error = meta.get("error")
    if error or not texts:
        details = []
        if isinstance(error, dict):
            details += [error.get("kind"), error.get("message")]
        elif error:
            details.append(str(error))
        details += [p["text"] for p in replies if p.get("isError")]
        summary = "; ".join(dict.fromkeys(str(d) for d in details if d))
        summary = redact(summary, secrets)[:STDERR_TAIL] or "no text payload and no error detail"
        raise OpenClawError(f"openclaw agent produced no usable answer: {summary}")
    summary = meta.get("toolSummary")
    calls = summary.get("calls") if isinstance(summary, dict) else None
    return "\n\n".join(texts), calls


# --------------------------------------------------------------------------- method


class OpenClawMethod(MemoryMethod):
    name = "openclaw"

    def __init__(self, config, backend=None):
        config = dict(config or {})
        self.store_root = Path(os.path.abspath(config["store_root"]))
        roles = config.get("llm_roles") or {}
        for role in ("memory", "reader"):
            if not isinstance(roles.get(role), dict) or not roles[role].get("model"):
                raise ValueError(f"openclaw requires the '{role}' LLM role")
        self.memory_role = dict(roles["memory"])
        self.reader_role = dict(roles["reader"])
        self.key_envs = {name: roles[role].get("api_key_env") or "OPENAI_API_KEY"
                         for name, role in KEY_ROLES.items()}
        self.image = str(config.get("image") or DEFAULT_IMAGE)
        self.top_k = int(config.get("top_k", 20))
        self.min_score = config.get("min_score", 0)
        self.embedding_model = str(config.get("embedding_model") or DEFAULT_EMBEDDING_MODEL)
        self.command_timeout = config.get("command_timeout", 1800)
        self.native = bool(config.get("native", True))
        self._session_times = {}  # history id -> {note name: ISO time}; ingested or restored
        self.store_root.mkdir(parents=True, exist_ok=True)  # else docker creates it as root
        self.backend = (backend if backend is not None
                        else config.get("_backend") or DockerBackend(self.key_envs))
        self.backend.start(str(self.store_root), self.image)

    def _state_dir(self, history_id):
        return self.store_root / history_id / "state"

    def _config_for(self, history_id):
        return build_config(self.store_root / history_id / "workspace", self.memory_role,
                            self.reader_role, self.embedding_model)

    def _write_config(self, history_id):
        text = json.dumps(self._config_for(history_id), indent=2, ensure_ascii=False)
        (self._state_dir(history_id) / "openclaw.json").write_text(text + "\n", encoding="utf-8")

    def _secrets(self):
        return [os.environ.get(name) for name in self.key_envs.values()]

    def _run(self, history_id, argv):
        what = " ".join(argv[:2] if argv[0] == "memory" else argv[:1])
        code, stdout, stderr = self.backend.exec(
            str(self._state_dir(history_id)), argv, KEY_NAMES, self.command_timeout)
        if code != 0:
            detail = stderr_tail(stderr if (stderr or "").strip() else stdout, self._secrets())
            raise OpenClawError(f"openclaw {what} exited with {code}: {detail}")
        return stdout

    def _status(self, history_id):
        stdout = self._run(history_id, ["memory", "status", "--agent", AGENT_ID, "--json"])
        return parse_status(parse_json(stdout, "memory status"))

    def ingest(self, history: History) -> dict:
        notes, fallback = build_notes(history)
        self._session_times.pop(history.id, None)
        store = self.store_root / history.id
        if store.exists():
            shutil.rmtree(store)
        memory_dir = store / "workspace" / "memory"
        memory_dir.mkdir(parents=True)
        self._state_dir(history.id).mkdir()
        self._write_config(history.id)
        for session, (name, _, content) in zip(history.sessions, notes):
            with self.unit("session", session.id,
                           raw_tokens=count_raw_tokens("\n".join(m.content for m in session.messages))):
                (memory_dir / name).write_text(content, encoding="utf-8")
        with self.phase("settle"):
            self._run(history.id, ["memory", "index", "--agent", AGENT_ID, "--force"])
            status = self._status(history.id)
        self._session_times[history.id] = {name: time for name, time, _ in notes}
        return {"sessions": len(history.sessions), "files": status["files"],
                "chunks": status["chunks"], "session_source_files": status["session_files"],
                "fallback_timestamps": fallback, "image": self.image,
                "adapter_version": ADAPTER_VERSION}

    def restore(self, history: History, receipt: dict) -> None:
        receipt = receipt or {}
        state = self._state_dir(history.id)
        memory_dir = self.store_root / history.id / "workspace" / "memory"
        if not state.is_dir() or not (state / "openclaw.json").is_file():
            raise FileNotFoundError(f"openclaw store missing for history {history.id}")
        if not memory_dir.is_dir():
            raise FileNotFoundError(f"openclaw notes missing for history {history.id}")
        notes, _ = build_notes(history)
        expected = sorted(name for name, _, _ in notes)
        found = sorted(p.relative_to(memory_dir).as_posix()
                       for p in memory_dir.rglob("*") if p.is_file())
        if found != expected or receipt.get("files") != len(found):
            raise ValueError(f"openclaw notes for {history.id} do not match the receipt: "
                             f"found {found}, expected {expected}, "
                             f"receipt files={receipt.get('files')}")
        # The index identity includes endpoints that change per run (counting proxy port),
        # so rewrite the config for the current roles and rebuild the index from the notes.
        self._write_config(history.id)
        with self.phase("settle"):
            self._run(history.id, ["memory", "index", "--agent", AGENT_ID, "--force"])
            status = self._status(history.id)
        for field in ("files", "chunks"):
            if receipt.get(field) != status[field]:
                raise ValueError(f"openclaw store for {history.id}: {field}={status[field]}, "
                                 f"receipt says {receipt.get(field)}")
        self._session_times[history.id] = {name: time for name, time, _ in notes}

    def _ready(self, history_id):
        if history_id not in self._session_times:
            raise KeyError(f"openclaw history not ingested or restored: {history_id}")

    def recall(self, question: Question) -> Evidence:
        self._ready(question.history_id)
        if "sessions" in self._status(question.history_id)["sources"]:
            raise OpenClawError("openclaw is indexing sessions into memory; "
                                "answers could leak across questions")
        stdout = self._run(question.history_id, [
            "memory", "search", "--query", question.text, "--agent", AGENT_ID,
            "--max-results", str(self.top_k), "--min-score", str(self.min_score), "--json"])
        results = parse_search(parse_json(stdout, "memory search"), self._secrets())
        return render_evidence(results, self._session_times[question.history_id])

    def native_answer(self, question: Question):
        if not self.native:
            return None
        self._ready(question.history_id)
        stdout = self._run(question.history_id, [
            "agent", "--local", "--agent", AGENT_ID, "--session-id", str(uuid4()),
            "--message", native_prompt(question), "--json"])
        answer, tool_calls = parse_answer(parse_json(stdout, "agent"), self._secrets())
        if tool_calls is not None:
            print(f"openclaw native answer for {question.history_id}: tool calls={tool_calls}",
                  file=sys.stderr, flush=True)
        return answer

    def close(self):
        self.backend.close()


def create(config) -> MemoryMethod:
    return OpenClawMethod(config)


# --------------------------------------------------------------------------- backend

_CONTAINER_ENV = {
    "HOME": "/tmp/openclaw-home",  # private to the container; the host HOME is not mounted
    "NO_PROXY": "127.0.0.1,localhost",
    "no_proxy": "127.0.0.1,localhost",
    "HTTP_PROXY": "", "HTTPS_PROXY": "", "ALL_PROXY": "",
    "http_proxy": "", "https_proxy": "", "all_proxy": "",
}


def _exit_on_sigterm(signum, frame):
    sys.exit(128 + signum)  # unwinds normally, so atexit removes the container


class DockerBackend:
    def __init__(self, key_envs):
        """``key_envs``: container variable name -> host variable holding its value."""
        self.key_envs = dict(key_envs)
        self.container = None
        self._launch = None
        self._restart = False
        self._handles_sigterm = False

    def _secrets(self):
        return [os.environ.get(name) for name in self.key_envs.values()]

    def _docker(self, command, timeout, what, env=None):
        try:
            return subprocess.run(command, env=env, capture_output=True, text=True,
                                  encoding="utf-8", errors="replace", timeout=timeout)
        except subprocess.TimeoutExpired as error:
            tail = stderr_tail(error.stderr, self._secrets())
            raise OpenClawError(f"{what} timed out after {timeout} s: {tail}") from None

    def start(self, store_root, image):
        self.container = f"mb-openclaw-{os.getpid()}-{uuid4().hex[:8]}"
        env = [part for name, value in _CONTAINER_ENV.items() for part in ("-e", f"{name}={value}")]
        self._launch = ["docker", "run", "-d", "--rm", "--name", self.container,
                        "--network", "host", "--user", "1000:1000", "--no-healthcheck", *env,
                        "-v", f"{store_root}:{store_root}", "--entrypoint", "sleep",
                        image, "infinity"]
        atexit.register(self.close)
        if (threading.current_thread() is threading.main_thread()
                and signal.getsignal(signal.SIGTERM) == signal.SIG_DFL):
            signal.signal(signal.SIGTERM, _exit_on_sigterm)
            self._handles_sigterm = True
        self._run_container()

    def _run_container(self):
        result = self._docker(self._launch, 600, "docker run")
        if result.returncode != 0:
            raise OpenClawError(f"docker run exited with {result.returncode}: "
                                f"{stderr_tail(result.stderr, self._secrets())}")

    def _remove(self):
        try:
            self._docker(["docker", "rm", "-f", self.container], 120, "docker rm")
        except (OSError, OpenClawError) as error:
            print(f"openclaw: could not remove container {self.container}: {error}",
                  file=sys.stderr, flush=True)

    def exec(self, state_dir, argv, env_names, timeout):
        if self.container is None:
            raise OpenClawError("openclaw container is closed")
        if self._restart:
            self._remove()
            self._run_container()
            self._restart = False
        env = dict(os.environ)
        for name in env_names:
            source = self.key_envs[name]
            if not os.environ.get(source):
                raise OpenClawError(f"environment variable {source} is not set")
            env[name] = os.environ[source]
        command = ["docker", "exec", "-e", f"OPENCLAW_STATE_DIR={state_dir}"]
        for name in env_names:
            command += ["-e", name]  # name only: the value never appears in argv
        command += [self.container, "openclaw", *argv]
        # Killing the docker client leaves the process running inside the container,
        # so after a timeout (or interruption) the next command gets a fresh container.
        self._restart = True
        result = self._docker(command, timeout, f"openclaw {argv[0]}", env=env)
        self._restart = False
        return result.returncode, result.stdout, result.stderr

    def close(self):
        if self.container is None:
            return
        self._remove()
        self.container = None
        atexit.unregister(self.close)
        if self._handles_sigterm:
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            self._handles_sigterm = False


def environment_probe(config, deadline):
    from ..environment import NOT_APPLICABLE, UNAVAILABLE, role_model, safe_label

    native = config.get("native", True)
    return {"storage": [{"name": "local-files", "kind": NOT_APPLICABLE},
                        {"name": "memory-index", "kind": UNAVAILABLE}],
            "models": {"memory": {"reason": NOT_APPLICABLE}, "reranker": {"reason": NOT_APPLICABLE},
                       "embedding": {"model": safe_label(config.get("embedding_model") or DEFAULT_EMBEDDING_MODEL),
                                     "source": "adapter_config"},
                       "native_reader": role_model(config, "reader", parameters=lambda s: reader_request_params(s)["extra_body"])
                       if native else {"reason": NOT_APPLICABLE}},
            "options": {"image": safe_label(config.get("image") or DEFAULT_IMAGE), "native": native,
                        "top_k": config.get("top_k", 20), "min_score": config.get("min_score", 0)}}
