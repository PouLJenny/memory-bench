"""Process, PostgreSQL, and counted HTTP connections for the MemGPT worker."""

from contextlib import contextmanager, closing
import fcntl
from getpass import getuser
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from queue import Queue, Empty
import re
import select
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import time
from urllib.parse import urlsplit
from uuid import uuid4

from memory_bench import paths
from memory_bench.methods.memgpt import digest
from memory_bench.storage import atomic_json


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EMBEDDING = "BAAI/bge-small-en-v1.5"
DIM = 384
DB_NAME = re.compile(r"mb_memgpt_[a-f0-9]{32}")
MODEL_OPERATIONS = ("write", "answer")  # the Letta operations that make model requests
DEFAULT_DSN = "host=127.0.0.1 port=25435 dbname=postgres user=memgpt"
# gpt-6 models: Chat Completions with tools accept only reasoning_effort "none", and temperature needs an effort.
# Letta 0.16.8 does not know them (not reasoners), so it never sends one; the gateway adds it. Only verified variants.
GPT6 = re.compile(r"gpt-6(?:\.\d+)?-(?:luna|sol)(?:-\d{4}-\d{2}-\d{2})?")


def pg_settings(raw=None):
    """The checked connection fields of MEMGPT_PG_DSN (or of `raw`, when given)."""
    from psycopg2.extensions import parse_dsn

    try:
        dsn = parse_dsn(os.environ.get("MEMGPT_PG_DSN", DEFAULT_DSN) if raw is None else raw)
    except Exception:
        raise ValueError("Invalid MEMGPT_PG_DSN") from None
    if (dsn.get("host") != "127.0.0.1" or dsn.get("dbname") != "postgres"
            or dsn.get("hostaddr", "127.0.0.1") != "127.0.0.1" or not dsn.get("port", "").isdigit()
            or not 1 <= int(dsn["port"]) <= 65535
            or dsn.keys() - {"host", "hostaddr", "port", "dbname", "user", "sslmode"}):
        raise ValueError("MEMGPT_PG_DSN must name the dedicated loopback maintenance database; use MEMGPT_PG_SECRET")
    return dsn


class Gateway:
    def __init__(self, method, role, model_path):
        import httpx

        proxy = urlsplit(role.get("base_url", ""))
        if (proxy.scheme != "http" or proxy.hostname != "127.0.0.1" or not proxy.port
                or proxy.netloc != f"127.0.0.1:{proxy.port}" or proxy.path != "/u/memory"
                or proxy.query or proxy.fragment):
            raise ValueError("MemGPT requires the runner's loopback memory counting proxy")
        self.method = method
        self.role = role
        self.model_path = model_path
        self.encoder = None
        self.proxy = proxy.geturl()
        self.client = httpx.Client(trust_env=False, timeout=method.options.gateway_timeout())
        gateway = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                try:
                    size = int(self.headers["Content-Length"])
                    if not 0 < size <= 64 * 1024 * 1024:
                        raise ValueError("Invalid request size")
                    payload = json.loads(self.rfile.read(size))
                    if self.path == "/v1/embeddings":
                        result = gateway.embeddings(payload)
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.end_headers()
                        self.wfile.write(json.dumps(result).encode())
                    elif self.path in ("/v1/responses", "/v1/chat/completions"):
                        gateway.forward(self, self.path.removeprefix("/v1"), payload)
                    else:
                        self.send_error(404)
                except (BrokenPipeError, ConnectionResetError):
                    return
                except Exception:
                    if not getattr(self, "response_started", False):
                        self.send_error(502, "MemGPT gateway request failed")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.server_port

    def forward(self, handler, route, payload):
        model = self.role["model"]
        if payload.get("model") != model:
            raise ValueError("Unexpected model on the MemGPT gateway")
        none = self.role.get("reasoning_effort") == "none"
        if route == "/responses" and none and (
                model.startswith(("gpt-5.1", "gpt-5.2", "gpt-5.3", "gpt-5.4")) or GPT6.fullmatch(model)):
            payload.setdefault("reasoning", {})["effort"] = "none"
        elif route == "/chat/completions" and none and GPT6.fullmatch(model):
            payload["reasoning_effort"] = "none"
        headers = {"Accept-Encoding": "identity"}
        if token := os.environ.get(self.role.get("api_key_env", "OPENAI_API_KEY")):
            headers["Authorization"] = f"Bearer {token}"
        with self.client.stream("POST", self.proxy + route, json=payload, headers=headers) as response:
            handler.send_response(response.status_code)
            handler.response_started = True
            for name in ("Content-Type", "Content-Encoding", "Content-Length", "Retry-After", "x-request-id"):
                if name in response.headers:
                    handler.send_header(name, response.headers[name])
            handler.end_headers()
            for block in response.iter_raw():
                handler.wfile.write(block)
                handler.wfile.flush()

    def embeddings(self, payload):
        if payload.get("model") != EMBEDDING:
            raise ValueError("Unexpected MemGPT embedding model")
        texts = payload["input"]
        if isinstance(texts, str):
            texts = [texts]
        if not isinstance(texts, list) or not texts or any(not isinstance(item, str) for item in texts):
            raise ValueError("MemGPT embeddings require nonempty text input")
        if self.encoder is None:
            with self.method.local_model("embed", model=EMBEDDING, device="cpu", phase="load"):
                from sentence_transformers import SentenceTransformer

                self.encoder = SentenceTransformer(str(self.model_path), device="cpu", local_files_only=True)
        with self.method.local_model("embed", model=EMBEDDING, texts=len(texts), device="cpu") as call:
            if self.encoder.tokenizer is not None:
                call.tokens = sum(len(ids) for ids in self.encoder.tokenizer(
                    texts, truncation=True, max_length=self.encoder.max_seq_length)["input_ids"])
            vectors = self.encoder.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()
            if any(len(vector) != DIM for vector in vectors):
                raise ValueError("Unexpected MemGPT embedding dimension")
        tokens = call.tokens
        return {"object": "list", "model": EMBEDDING,
                "usage": {"prompt_tokens": tokens, "total_tokens": tokens} if tokens is not None else None, "data": [
            {"object": "embedding", "index": index, "embedding": vector} for index, vector in enumerate(vectors)
        ]}

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.client.close()


class Server:
    def __init__(self, directory, env, timeout):
        self.timeout = timeout
        self.directory = TemporaryDirectory(prefix="server-", dir=directory)
        env["HOME"] = self.directory.name
        env["LETTA_DIR"] = str(Path(self.directory.name) / "letta")
        read_fd, write_fd = os.pipe()
        try:
            self.process = subprocess.Popen(
                [sys.executable, "-I", "-B", str(HERE / "runtime.py"), str(write_fd)],
                cwd=self.directory.name, env=env, pass_fds=(write_fd,),
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        except BaseException:
            os.close(read_fd)
            self.directory.cleanup()
            raise
        finally:
            os.close(write_fd)
        os.set_blocking(self.process.stdin.fileno(), False)
        self.replies = Queue()
        self.reader = Thread(target=self._read, args=(read_fd,), daemon=True)
        self.reader.start()

    def _read(self, fd):
        with os.fdopen(fd, encoding="utf-8") as pipe:
            for line in pipe:
                self.replies.put(line)
        self.replies.put(None)

    def call(self, operation, timeout=None, **params):
        reply = None
        deadline = time.monotonic() + (self.timeout if timeout is None else timeout)
        request = memoryview((json.dumps({"operation": operation, **params}) + "\n").encode())
        fd = self.process.stdin.fileno()
        try:
            while request:
                _, ready, _ = select.select([], [fd], [], max(0, deadline - time.monotonic()))
                if not ready:
                    raise Empty
                request = request[os.write(fd, request):]
            reply = self.replies.get(timeout=max(0, deadline - time.monotonic()))
        except Empty:
            self.close()
            raise TimeoutError(f"Letta V1 service timed out during {operation}") from None
        except BrokenPipeError:
            pass
        except BaseException:
            # Without the full reply the pipe is out of step: a late reply would answer the next request.
            self.close()
            raise
        if not reply:
            raise RuntimeError(f"Letta V1 service exited during {operation}")
        result = json.loads(reply)
        if "error" in result:
            raise RuntimeError(f"Letta V1 {operation} failed ({result['error']})")
        return result["value"]

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process.stdin.close()
        self.reader.join(timeout=2)
        self.directory.cleanup()


class PostgresBackend:
    def __init__(self, method):
        self.method = method
        self.role = method.config.get("llm_roles", {}).get("memory", {})
        if not self.role.get("model"):
            raise ValueError("MemGPT requires an explicit memory role model")
        self.root = Path(method.config["store_root"]).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.source = Path(os.environ.get(
            "MEMGPT_SOURCE", Path(sys.prefix).parent / "source"
        )).resolve()
        stamp = self.source / ".memgpt-install.json"
        if not stamp.is_file():
            raise RuntimeError("Run scripts/memgpt-setup.sh to prepare the pinned Letta source")
        self.model_path = Path(method.config.get("embedding_path") or os.environ.get(
            "MEMGPT_EMBEDDING_PATH", paths.BGE_SMALL
        )).expanduser().resolve()
        self.dsn = pg_settings()
        self.model = self._model_settings()
        self.identity = {
            "model": self.model, "pg_port": self.dsn["port"], "embedder": self._embedding_identity(),
            "source": hashlib.sha256(stamp.read_bytes()).hexdigest(),
            "adapter": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in (Path(__file__), HERE / "runtime.py")},
        }
        self.gateway = Gateway(method, {**self.role, "reasoning_effort": self.model["reasoning_effort"]}, self.model_path)
        self.server = None
        self.database = None
        self.allocated = set()
        self.lease = (self.root / ".memgpt.lock").open("a")
        try:
            fcntl.flock(self.lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._recover()
        except BaseException:
            self.close()
            raise

    def _embedding_identity(self):
        if not self.model_path.is_dir():
            raise ValueError("Set MEMGPT_EMBEDDING_PATH to the local BAAI/bge-small-en-v1.5 directory")
        names = ("config.json", "tokenizer.json", "model.safetensors", "modules.json")
        hashes = {}
        for name in names:
            with (self.model_path / name).open("rb") as stream:
                hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
        return hashes

    def _model_settings(self):
        allowed = {"model", "base_url", "api_key_env", "context_window", "max_tokens",
                   "max_completion_tokens", "temperature", "reasoning_effort", "extra_body", "max_retries"}
        if self.role.keys() - allowed or self.role.get("max_retries", 2) != 2:
            raise ValueError("Unsupported MemGPT model role setting")
        model = self.role["model"]
        if model.endswith("-fast"):
            raise ValueError("Use an explicit MemGPT wire model name")
        limit = self.role.get("max_completion_tokens", self.role.get("max_tokens", 4096))
        if "max_tokens" in self.role and self.role["max_tokens"] != limit:
            raise ValueError("Conflicting MemGPT output token limits")
        if type(limit) is not int or not 1 <= limit < self.method.options.context_window:
            raise ValueError("Invalid MemGPT completion token limit")
        known = self.role.get("context_window")
        if known is not None and self.method.options.context_window > int(known):
            raise ValueError("MemGPT context exceeds the memory model window")
        extra = self.role.get("extra_body")
        if extra is None:
            extra = {}
        if not isinstance(extra, dict) or extra.keys() - {"reasoning_effort"}:
            raise ValueError("MemGPT extra_body only supports reasoning_effort")
        effort = extra.get("reasoning_effort", self.role.get("reasoning_effort"))
        reasoner = model.startswith(("gpt-5", "o1", "o3", "o4"))
        if GPT6.fullmatch(model):
            if effort != "none":
                raise ValueError("MemGPT with gpt-6 models needs reasoning_effort=none")
        elif model.startswith("gpt-6"):
            raise ValueError("Unverified gpt-6 variant for MemGPT (supported: gpt-6-luna, gpt-6-sol)")
        elif effort not in (None, "none", "minimal", "low", "medium", "high", "xhigh") or (
            effort is not None and not reasoner
        ):
            raise ValueError("Unsupported MemGPT reasoning_effort for this model")
        if effort == "none" and not model.startswith(("gpt-5.1", "gpt-5.2", "gpt-5.3", "gpt-5.4")) \
                and not GPT6.fullmatch(model):
            raise ValueError("This MemGPT model does not support reasoning_effort=none")
        temperature = self.role.get("temperature")
        if temperature is not None and (type(temperature) not in (float, int) or not 0 <= temperature <= 2
                                        or reasoner):
            raise ValueError("Unsupported MemGPT temperature for this model")
        return {"model": model, "model_endpoint_type": "openai",
                "context_window": self.method.options.context_window, "max_tokens": limit,
                "temperature": temperature if temperature is not None else 0.0,
                "reasoning_effort": effort, "parallel_tool_calls": False,
                "put_inner_thoughts_in_kwargs": False}

    @contextmanager
    def _connection(self, database):
        import psycopg2

        with closing(psycopg2.connect(**{**self.dsn, "dbname": database}, connect_timeout=5,
                                     password=os.environ.get("MEMGPT_PG_SECRET", ""),
                                     passfile="/dev/null")) as connection:
            connection.autocommit = True
            with connection.cursor() as cursor:
                cursor.execute("SELECT set_config('statement_timeout', %s, false)",
                               (f"{self.method.options.timeout_seconds}s",))
            yield connection

    def _env(self, database):
        from sqlalchemy.engine import URL

        url = URL.create("postgresql", username=self.dsn.get("user", getuser()),
                         host="127.0.0.1", port=int(self.dsn["port"]),
                         database=database, query={"sslmode": self.dsn.get("sslmode", "prefer")})
        return {"PATH": os.defpath, "LANG": "C.UTF-8", "LETTA_PG_URI": url.render_as_string(hide_password=False),
                "PGPASSWORD": os.environ.get("MEMGPT_PG_SECRET", ""), "PGPASSFILE": "/dev/null",
                "MEMGPT_PROBE_DIAGNOSTICS": os.environ.get("MEMGPT_PROBE_DIAGNOSTICS", ""),
                "MEMGPT_SOURCE": str(self.source), "MEMGPT_GATEWAY_PORT": str(self.gateway.port),
                "MEMGPT_PG_PORT": self.dsn["port"], "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                "TIKTOKEN_CACHE_DIR": os.environ.get("TIKTOKEN_CACHE_DIR", str(Path.home() / ".cache/memory-bench/tiktoken")),
                "OTEL_SDK_DISABLED": "true", "LETTA_TELEMETRY_ENABLE_DATADOG": "false",
                "LETTA_EMBED_TOOLS": "false", "LETTA_TRACK_AGENT_RUN": "false"}

    def _ddl(self, query, *names):
        from psycopg2 import sql

        if not all(DB_NAME.fullmatch(name) for name in names):
            raise ValueError("Invalid MemGPT database name")
        with self._connection("postgres") as connection, connection.cursor() as cursor:
            cursor.execute(sql.SQL(query).format(*(sql.Identifier(name) for name in names)))

    def _new(self, template=None):
        database = f"mb_memgpt_{uuid4().hex}"
        marker = self.root / f"{database}.json"
        if marker.exists() or self._database_owned(database) is not None:
            raise RuntimeError("MemGPT database name already exists")
        atomic_json(marker, {"database": database, "temporary": bool(template), "sealed": False, "managed": True})
        if template:
            self._ddl("CREATE DATABASE {} TEMPLATE {}", database, template)
        else:
            self._ddl("CREATE DATABASE {}", database)
        self.allocated.add(database)
        return database

    def _database_owned(self, database):
        with self._connection("postgres") as connection, connection.cursor() as cursor:
            cursor.execute("SELECT pg_get_userbyid(datdba) = current_user FROM pg_database WHERE datname = %s",
                           (database,))
            row = cursor.fetchone()
        return row[0] if row is not None else None

    def _recover(self):
        """Remove what a crashed run left half made: databases whose marker says outright that they were never sealed.
        Receipts are not read. A sealed database may be the only copy of a finished build, and whether a receipt still
        names it is not worth guessing at (the cache is shared with methods whose receipts look different); a sealed or
        unclear marker is left for a person (docs/spec-memgpt.md, "崩溃清理")."""
        for marker in self.root.glob("mb_memgpt_*.json"):
            database = marker.stem
            if not DB_NAME.fullmatch(database):
                continue
            row = json.loads(marker.read_text())
            if (row.get("database") != database or row.get("managed") is not True
                    or row.get("sealed") is not False):
                continue
            owned = self._database_owned(database)
            if owned is False:
                continue
            if owned:
                self._ddl("DROP DATABASE {}", database)
            marker.unlink()

    def allocate(self):
        return self._new()

    def create(self, database):
        with self._connection(database) as connection, connection.cursor() as cursor:
            cursor.execute("CREATE EXTENSION IF NOT EXISTS vector")
        with TemporaryDirectory(prefix="migration-", dir=self.root) as home:
            env = {**self._env(database), "HOME": home, "LETTA_DIR": home,
                   "PYTHONPATH": str(self.source)}
            # The pinned Alembic engine uses pg8000, which does not accept sslmode.
            env["LETTA_PG_URI"] = env["LETTA_PG_URI"].partition("?")[0]
            command = [sys.executable, "-B", str(HERE / "runtime.py"), "--migrate"]
            migration = subprocess.run(command, cwd=self.source, env=env, capture_output=True, text=True,
                                       timeout=self.method.options.timeout_seconds)
            if migration.returncode:
                error = migration.stderr
                if env["PGPASSWORD"]:
                    error = error.replace(env["PGPASSWORD"], "[redacted]")
                raise RuntimeError("Letta migration failed: " + "\n".join(error.splitlines()[-8:]))
        return self._call(database, "create", model=self.model)

    def _call(self, database, operation, **kwargs):
        if not DB_NAME.fullmatch(database) or not (self.root / f"{database}.json").is_file():
            raise RuntimeError("MemGPT database is outside the current cache directory")
        if self.database != database:
            self._check_schema(database)
        if self.server is None:
            self.server = Server(self.root, self._env(database), self.method.options.timeout_seconds)
        self.database = database
        # Only what calls the model gets the long backstop (memory_bench.methods.memgpt.Options.model_operation_timeout).
        limit = (self.method.options.model_operation_timeout(kwargs["max_steps"])
                 if operation in MODEL_OPERATIONS else None)
        try:
            return self.server.call(operation, timeout=limit, database=database, **kwargs)
        except BaseException:
            if self.server.process.poll() is not None:
                self._stop_server()
            raise

    def _check_schema(self, database):
        with self._connection(database) as connection, connection.cursor() as cursor:
            cursor.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            if cursor.fetchone() is None:
                raise RuntimeError("MemGPT PostgreSQL database has no vector extension")

    def verify(self, database, agent):
        return self._call(database, "verify", agent=agent)

    def write(self, database, agent, text, max_steps):
        return self._call(database, "write", agent=agent, text=text, max_steps=max_steps)

    def snapshot(self, database, agent):
        return self._call(database, "snapshot", agent=agent)

    def evidence(self, database, agent, question, queries, limit):
        return self._call(database, "evidence", agent=agent, question=question, queries=queries, limit=limit)

    def answer(self, database, agent, text, max_steps):
        return self._call(database, "answer", agent=agent, text=text, max_steps=max_steps)

    def record_native(self, database, question, reason, tool_errors, cause=None):
        atomic_json(self.root / "native-stops" / f"{uuid4().hex}.json", {
            "database": database, "question_id": question.id, "stop_reason": reason,
            "tool_errors": tool_errors, **({"empty_cause": cause} if cause else {}),
        })

    def seal(self, database):
        atomic_json(self.root / f"{database}.json", {
            "database": database, "temporary": False, "sealed": True, "managed": True,
        })

    @contextmanager
    def clone(self, database):
        marker = self.root / f"{database}.json"
        if not DB_NAME.fullmatch(database) or json.loads(marker.read_text()).get("sealed") is not True:
            raise RuntimeError("MemGPT requires a sealed database to make a question copy")
        self._release()
        copy = self._new(template=database)
        try:
            yield copy
        finally:
            self.discard(copy)

    def _release(self):
        if self.server and self.database is not None:
            try:
                self.server.call("release")
            except BaseException:
                self._stop_server()
                raise
            self.database = None

    def _stop_server(self):
        if self.server:
            self.server.close()
            self.server = self.database = None

    def discard(self, database):
        if database not in self.allocated:
            raise RuntimeError("Refusing to remove a database created by a different MemGPT worker")
        released = None
        if database == self.database:
            try:
                self._release()
            except BaseException as error:
                # _release stopped the process, so its connections are gone and the copy can still be dropped.
                released = error
        try:
            self._ddl("DROP DATABASE {}", database)
        except BaseException:
            if released is None:
                raise
            released.add_note(f"Could not remove MemGPT database {database} after the release failed")
            raise released from None
        self.allocated.remove(database)
        (self.root / f"{database}.json").unlink(missing_ok=True)
        if released is not None:
            raise released

    def close(self):
        self._stop_server()
        self.gateway.close()
        self.lease.close()
