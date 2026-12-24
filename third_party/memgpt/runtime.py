"""Internal JSON pipe around the pinned Letta server. Each process owns one DB pool."""

import asyncio
from collections import Counter
from contextvars import ContextVar
from datetime import datetime
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import sys
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from memory_bench.methods.memgpt import AGENT_TYPE, COMMIT, INSTRUCTION, LOOP, PACKAGE, PATCHES, TOOLS, TRANSCRIPT, digest
from third_party.memgpt.backend import DB_NAME, DIM, EMBEDDING


STORED_ENDPOINT = "http://127.0.0.1:1/v1"
TOOL_EVENTS = ContextVar("memgpt_tool_events", default=None)
CORE_RESULT = ContextVar("memgpt_core_result", default=None)
REPLIES = ContextVar("memgpt_replies", default=None)
FAILURES = ContextVar("memgpt_failures", default=None)
TRUNCATED = "max_tokens_exceeded"
TURN_ID = re.compile(r"^Historical transcript s\d+:m\d+\n")
TOOL_REQUIRED = {
    "conversation_search": (),
    "archival_memory_search": ("query",),
    "archival_memory_insert": ("content",),
    "memory_insert": ("label", "new_string"),
    "memory_replace": ("label", "old_string", "new_string"),
}
TOOL_OPTIONAL = {
    "conversation_search": ("query", "roles", "limit", "start_date", "end_date"),
    "archival_memory_search": ("tags", "tag_match_mode", "top_k", "start_datetime", "end_datetime"),
    "archival_memory_insert": ("tags",),
    "memory_insert": ("insert_line",),
    "memory_replace": (),
}


def _text(value):
    """A string PostgreSQL can store: no NUL byte and encodable as UTF-8 (no lone surrogates)."""
    if not isinstance(value, str) or "\x00" in value:
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def tool_arguments(name, args):
    """Arguments sent upstream. An explicit null optional argument takes the upstream default."""
    optional = TOOL_OPTIONAL[name]
    return {key: value for key, value in args.items() if not (value is None and key in optional)}


def tool_argument_error(name, args):
    required = TOOL_REQUIRED.get(name)
    if required is None or not isinstance(args, dict):
        return "unknown tool or arguments are not an object"
    if set(required) - args.keys():
        return "missing required argument"
    if args.keys() - set(required + TOOL_OPTIONAL[name]):
        return "unexpected argument"
    for key, value in tool_arguments(name, args).items():
        if key in ("limit", "top_k", "insert_line"):
            minimum = -1 if key == "insert_line" else 1
            if type(value) is not int or not minimum <= value < 2**63:
                return f"{key} must be a signed 64-bit integer of at least {minimum}"
        elif key in ("tags", "roles"):
            if not isinstance(value, list) or not all(_text(item) for item in value):
                return f"{key} must be a list of UTF-8 strings without NUL bytes"
            if key == "roles" and any(role not in ("user", "assistant", "tool") for role in value):
                return "roles contain an unsupported role"
        elif key == "tag_match_mode":
            if value not in ("any", "all"):
                return "tag_match_mode must be any or all"
        elif not _text(value):
            return f"{key} must be a UTF-8 string without NUL bytes"
        elif key in ("start_date", "end_date", "start_datetime", "end_datetime"):
            try:
                datetime.fromisoformat(value)
            except ValueError:
                return f"{key} must be an ISO date or datetime"
    return None


def rank_history(groups, limit):
    by_id = {}
    remaining = [iter(group) for group in groups]
    while remaining:
        next_round = []
        for group in remaining:
            for row in group:
                if row["id"] not in by_id:
                    by_id[row["id"]] = row
                    if len(by_id) == limit:
                        return list(by_id.values())
                    next_round.append(group)
                    break
        remaining = next_round
    return list(by_id.values())


def rejected_memory_edit(name, error):
    if name not in ("memory_insert", "memory_replace"):
        return False
    if isinstance(error, KeyError):
        # str(KeyError) quotes with repr(), which switches to double quotes for labels with an apostrophe.
        return (len(error.args) == 1 and isinstance(error.args[0], str)
                and error.args[0].startswith("Block field "))
    return isinstance(error, ValueError) and str(error).startswith((
        "Error This block is read-only", "new_string contains", "old_string contains",
        "No replacement was performed", "Invalid `insert_line` parameter",
        "Edit failed: Exceeds",
    ))


def observe_reply(response):
    """Whether a model reply has neither body text nor a tool call.

    Letta 0.16.8 ends the turn on such a reply and persists the turn's input (letta_agent_v3.py:1620-1645), except
    for Chat Completions with a null content, which openai_client.py:957-972 raises as LLMEmptyResponseError before
    the input is persisted. A null content is rewritten to "" so that both routes take the same no-op path.
    """
    if not isinstance(response, dict):
        return False
    if response.get("object") == "response":
        outputs = [out for out in response.get("output") or [] if isinstance(out, dict)]
        text = "".join(part.get("text") or "" for out in outputs if out.get("type") == "message"
                       for part in out.get("content") or [] if isinstance(part, dict)
                       and part.get("type") == "output_text")
        return not text.strip() and not any(out.get("type") == "function_call" for out in outputs)
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return False
    message = choices[0].get("message")
    if not isinstance(message, dict) or message.get("tool_calls"):
        return False
    if message.get("content") is None:
        message["content"] = ""
    return isinstance(message["content"], str) and not message["content"].strip()


def reject_failed_response(response):
    """A model reply that says it failed is a failed request, whatever the HTTP status was: Responses ends such a reply
    with status "failed" and an error object (openai_client.py:779-780 hands it on, 892-896 only blanks the finish
    reason), and an error body may carry no choices at all. None of it may pass for an empty reply."""
    if not isinstance(response, dict):
        return
    error = response.get("error")
    if response.get("status") == "failed" or error:
        raise RuntimeError("The model request failed" + (" with an error body" if error else " with status failed"))


def truncated(response):
    """Whether the body of a reply says the output limit cut it: Responses `incomplete_details.reason`, Chat
    Completions `finish_reason`."""
    if not isinstance(response, dict):
        return False
    if response.get("object") == "response":
        details = response.get("incomplete_details")
        return isinstance(details, dict) and details.get("reason") == "max_output_tokens"
    choices = response.get("choices")
    return (isinstance(choices, list) and bool(choices) and isinstance(choices[0], dict)
            and choices[0].get("finish_reason") == "length")


def refuse_after_failure(failures):
    """Letta swallows the error of a failed summary request and asks again (services/summarizer/compact.py:330), so
    once a reply of this turn has failed no further request may reach the model."""
    if failures:
        raise RuntimeError("An earlier model request of this turn failed; no further request is sent")


def note_reply(request_data, response, replies, failures=None):
    """Called with every model reply. A failed one is remembered for the turn, where the step fails whatever upstream
    does with the exception, and stops the request. A reply to an agent step (one that carries tools) is noted as empty
    or not (with what cut it off, when the body says so); its null content is rewritten to "". Compaction summaries
    carry no tools and keep the upstream behaviour."""
    try:
        reject_failed_response(response)
    except RuntimeError:
        if failures is not None:
            failures.append(True)
        raise
    if replies is not None and request_data.get("tools") and observe_reply(response):
        replies.append(TRUNCATED if truncated(response) else True)
    elif replies is not None and request_data.get("tools"):
        replies.append(False)


class StopReason(str):
    """A stop reason; `cause` is what an empty reply was cut off by, when that is not the plain end of the turn."""
    cause = None


def final_stop(stop, replies):
    """The reason a turn is recorded with. A turn whose last model reply had neither text nor a tool call is one
    empty reply, ended by `end_turn` or, when reasoning used the whole output limit, by `max_tokens_exceeded`
    (letta_agent_v3.py:1649-1658). What cut it off is kept as the cause: that stop, or the body's own account when
    Letta ended the turn normally."""
    result = StopReason(stop)
    if stop in ("end_turn", "max_tokens_exceeded") and replies and replies[-1]:
        result = StopReason("empty_response")
        reported = replies[-1] if isinstance(replies[-1], str) else None
        result.cause = TRUNCATED if stop == "max_tokens_exceeded" else reported
    return result


def provenance(source):
    stamp = json.loads((source / ".memgpt-install.json").read_text())
    if stamp["commit"] != COMMIT or stamp["patches"] != PATCHES or f"letta=={version('letta')}" != PACKAGE:
        raise RuntimeError("Install the pinned MemGPT source and package")
    import letta

    if Path(letta.__file__).resolve() != source / "letta" / "__init__.py":
        raise RuntimeError("Letta was imported from a different installation")
    files = {path.relative_to(source).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
             for path in sorted((source / "letta").rglob("*"))
             if path.is_file() and "__pycache__" not in path.parts and path.suffix not in (".pyc", ".pyo")}
    if files != stamp["files"]:
        raise RuntimeError("Installed Letta tree differs from its verified source")
    return {"package": PACKAGE, "commit": COMMIT, "patches": PATCHES}


def restrict_network(ports):
    def check(event, args):
        if event == "socket.connect":
            address = args[1]
            if not isinstance(address, tuple) or address[0] != "127.0.0.1" or address[1] not in ports:
                raise PermissionError("Letta attempted a connection outside its local endpoints")
        elif event in ("socket.getaddrinfo", "socket.gethostbyname") and args[0] != "127.0.0.1":
            raise PermissionError("Letta attempted nonlocal DNS resolution")

    sys.addaudithook(check)


def configure_clients(port):
    from letta.config import LettaConfig
    from letta.errors import ContextWindowExceededError
    from letta.llm_api.openai_client import OpenAIClient
    from letta.schemas.tool_execution_result import ToolExecutionResult
    from letta.services.tool_executor.core_tool_executor import LettaCoreToolExecutor
    from letta.services.tool_executor.tool_execution_manager import ToolExecutionManager

    endpoint = f"http://127.0.0.1:{port}/v1"
    # SyncServer copies the connection URI (including any password) into this config.
    LettaConfig.save = lambda self: None

    def rebind(settings):
        if settings != STORED_ENDPOINT:
            raise RuntimeError("Unrecognized Letta model endpoint")
        if any(status == "error" and not rejected for _, status, rejected in TOOL_EVENTS.get() or ()):
            raise RuntimeError("A previous MemGPT tool failed")
        return {"base_url": endpoint, "api_key": "local", "max_retries": 2}

    def sync(self, config):
        return rebind(config.model_endpoint)

    async def async_client(self, config):
        return rebind(config.model_endpoint)

    def embeddings(self, config):
        return rebind(config.embedding_endpoint)

    OpenAIClient._prepare_client_kwargs = sync
    OpenAIClient._prepare_client_kwargs_async = async_client
    OpenAIClient._prepare_client_kwargs_embedding = embeddings
    agent_request = OpenAIClient.request_async_with_telemetry

    async def request(self, request_data, llm_config):
        failures = FAILURES.get()
        refuse_after_failure(failures)
        try:
            response = await agent_request(self, request_data, llm_config)
        except ContextWindowExceededError:
            raise
        except Exception as error:
            # The SDK has finished retrying. Preserve the original exception for Letta's
            # mapping and its context-window compaction or summary clamping retries.
            if failures is not None and not isinstance(
                self.handle_llm_error(error, llm_config=llm_config), ContextWindowExceededError
            ):
                failures.append(True)
            raise
        note_reply(request_data, response, REPLIES.get(), failures)
        return response

    OpenAIClient.request_async_with_telemetry = request

    original = LettaCoreToolExecutor.execute

    async def execute(self, function_name, *args, **kwargs):
        result = await original(self, function_name, *args, **kwargs)
        observed = CORE_RESULT.get()
        if observed is not None:
            error = result.func_return if result.status == "error" else None
            rejected = rejected_memory_edit(function_name, error)
            observed.append(rejected)
            if error is not None and not rejected:
                result.func_return = "MemGPT local service failed"
        return result

    LettaCoreToolExecutor.execute = execute
    managed_execute = ToolExecutionManager.execute_tool_async

    async def execute_managed(self, function_name, function_args, *args, **kwargs):
        events = TOOL_EVENTS.get()
        if events is None:
            return await managed_execute(self, function_name, function_args, *args, **kwargs)
        if error := tool_argument_error(function_name, function_args):
            events.append((function_name, "error", True))
            return ToolExecutionResult(status="error", func_return=f"Invalid tool arguments: {error}")
        observed = []
        token = CORE_RESULT.set(observed)
        try:
            result = await managed_execute(self, function_name, tool_arguments(function_name, function_args),
                                           *args, **kwargs)
            rejected = bool(observed and observed[0])
            events.append((function_name, result.status, rejected))
            if result.status == "error" and not rejected:
                result.func_return = "MemGPT local service failed"
            return result
        finally:
            CORE_RESULT.reset(token)

    ToolExecutionManager.execute_tool_async = execute_managed


def message_text(message):
    return "".join(part.text for part in message.content or [] if getattr(part, "type", None) == "text")


def _cause(stop):
    cause = getattr(stop, "cause", None)
    return {"empty_cause": cause} if cause else {}


class Service:
    def __init__(self, upstream):
        from letta.server.server import SyncServer

        self.upstream = upstream
        self.server = SyncServer()
        self.server._enabled_providers.clear()

    async def actor(self):
        return await self.server.user_manager.get_default_actor_async()

    async def create(self, model):
        from letta.schemas.agent import CreateAgent

        await self.server.init_async(init_with_default_org_and_user=False)
        actor = await self.actor()
        tools = [await self.server.tool_manager.get_tool_by_name_async(name, actor) for name in TOOLS]
        if any(tool is None for tool in tools):
            raise RuntimeError("Letta did not install the required built-in tools")
        request = CreateAgent(
            name=f"memgpt-{uuid4().hex}", agent_type=AGENT_TYPE, system=INSTRUCTION,
            tool_ids=[tool.id for tool in tools], include_base_tools=False, include_base_tool_rules=False,
            include_multi_agent_tools=False, enable_sleeptime=False, initial_message_sequence=[],
            memory_blocks=[
                {"label": "human", "value": "", "limit": 2000},
                {"label": "persona", "value": "", "limit": 2000},
            ],
            llm_config={**model, "provider_name": "memory-bench-local", "model_endpoint": STORED_ENDPOINT},
            embedding_config={"embedding_endpoint_type": "openai", "embedding_endpoint": STORED_ENDPOINT,
                              "embedding_model": EMBEDDING, "embedding_dim": DIM, "embedding_chunk_size": 300},
        )
        state = await self.server.create_agent_async(request, actor)
        await self.state(state.id, actor)
        return state.id

    async def state(self, agent, actor):
        state = await self.server.agent_manager.get_agent_by_id_async(
            agent, actor, include_relationships=["memory", "multi_agent_group", "tools", "sources"]
        )
        tool_types = {
            name: ("letta_sleeptime_core" if name in {"memory_insert", "memory_replace"} else "letta_core")
            for name in TOOLS
        }
        if (state.agent_type != AGENT_TYPE or state.enable_sleeptime or state.multi_agent_group is not None
                or state.tool_rules or {tool.name: tool.tool_type for tool in state.tools} != tool_types
                or state.llm_config.model_endpoint != STORED_ENDPOINT
                or state.llm_config.provider_name != "memory-bench-local"):
            raise RuntimeError("Persisted Letta agent configuration changed")
        config = state.embedding_config
        if (config is None or config.embedding_endpoint != STORED_ENDPOINT or config.embedding_dim != DIM
                or config.embedding_model != EMBEDDING or config.embedding_endpoint_type != "openai"):
            raise RuntimeError("Invalid Letta embedding configuration")
        return state

    @staticmethod
    def loop(state, actor):
        from letta.agents.agent_loop import AgentLoop
        from letta.agents.letta_agent_v3 import LettaAgentV3

        loop = AgentLoop.load(state, actor)
        if type(loop) is not LettaAgentV3:
            raise RuntimeError("Letta did not dispatch to LettaAgentV3")
        return loop

    async def verify(self, agent):
        actor = await self.actor()
        state = await self.state(agent, actor)
        loop = self.loop(state, actor)
        return {**self.upstream, "agent_type": state.agent_type, "loop_class": type(loop).__name__}

    async def step(self, agent, text, max_steps):
        from letta.schemas.message import MessageCreate
        from letta.schemas.enums import RunStatus
        from letta.schemas.run import Run, RunUpdate

        actor = await self.actor()
        state = await self.state(agent, actor)
        loop = self.loop(state, actor)
        run = await self.server.run_manager.create_run(Run(agent_id=agent, background=False), actor)
        status, reason = RunStatus.failed, None
        events, replies, failures = [], [], []
        token, reply_token, failure_token = TOOL_EVENTS.set(events), REPLIES.set(replies), FAILURES.set(failures)
        try:
            try:
                result = await loop.step(
                    [MessageCreate(role="user", content=text)], max_steps=max_steps,
                    run_id=run.id, include_compaction_messages=True,
                )
            except Exception as error:
                if failures:
                    raise RuntimeError("A model request failed in this turn") from error
                raise
            if failures:  # upstream may have gone on after it (a summary falls back to another request)
                raise RuntimeError("A model request failed in this turn")
            reason = result.stop_reason.stop_reason
            if not any(status == "error" and not rejected for _, status, rejected in events):
                status = reason.run_status
        finally:
            FAILURES.reset(failure_token)
            REPLIES.reset(reply_token)
            TOOL_EVENTS.reset(token)
            await self.server.run_manager.update_run_by_id_async(
                run_id=run.id, update=RunUpdate(status=status, stop_reason=reason), actor=actor
            )
        stop = reason.value
        if any(status == "error" and not rejected for _, status, rejected in events):
            raise RuntimeError("Letta tool failed while contacting the database or model")
        if stop not in {"end_turn", "max_steps", "invalid_tool_call", "max_tokens_exceeded"}:
            raise RuntimeError(f"Letta stopped with {stop}")
        # The model answered without text or a tool call, e.g. reasoning used the whole output limit.
        stop = final_stop(stop, replies)
        errors = Counter(name for name, status, _ in events if status == "error")
        reported = sum(message.status == "error" for message in result.messages
                       if message.message_type == "tool_return_message")
        if reported > sum(errors.values()) or (stop == "invalid_tool_call" and not errors):
            errors["invalid_arguments"] = max(1, reported - sum(errors.values()))
        return result, stop, dict(errors), events

    async def write(self, agent, text, max_steps):
        from letta.schemas.enums import MessageRole

        _, stop, errors, events = await self.step(agent, text, max_steps)
        actor = await self.actor()
        messages = await self.server.message_manager.list_messages(
            actor, agent_id=agent, roles=[MessageRole.user], limit=1, ascending=False
        )
        if len(messages) != 1 or message_text(messages[0]) != text:
            raise RuntimeError("Letta did not persist the original history turn")
        return {"id": messages[0].id, "stop_reason": str(stop), "tool_errors": errors, "tools": events,
                **_cause(stop)}

    async def answer(self, agent, text, max_steps):
        result, stop, tool_errors, _ = await self.step(agent, text, max_steps)
        tool_steps = {msg.step_id for msg in result.messages
                      if msg.message_type in ("tool_call_message", "tool_return_message") and msg.step_id is not None}
        answer = ""
        for msg in reversed(result.messages if stop != "empty_response" else []):
            if msg.step_id is None and msg.message_type in ("tool_call_message", "tool_return_message"):
                break
            if (msg.message_type == "assistant_message" and msg.step_id not in tool_steps
                    and isinstance(msg.content, str) and msg.content.strip()):
                answer = msg.content
                break
        return {"answer": answer, "stop_reason": str(stop), "tool_errors": tool_errors, **_cause(stop)}

    async def snapshot(self, agent):
        actor = await self.actor()
        state = await self.state(agent, actor)
        manager = self.server.message_manager
        history, message_hashes = [], []
        after = None
        while True:
            messages = await manager.list_messages(actor, agent_id=agent, limit=200, after=after)
            if not messages:
                break
            for message in messages:
                text = message_text(message)
                if message.role == "user" and TURN_ID.match(text):
                    history.append([message.id, digest(text)])
                message_hashes.append(digest(message.model_dump(mode="json")))
            after = messages[-1].id
        archive = await self.server.agent_manager.query_agent_passages_async(actor, agent_id=agent, limit=None)
        archive_ids = await self.server.agent_manager.get_agent_archive_ids_async(agent, actor)
        for archive_id in archive_ids:
            target = await self.server.archive_manager.get_archive_by_id_async(archive_id=archive_id, actor=actor)
            if target.vector_db_provider != "native":
                raise RuntimeError("MemGPT archival passages must use the local PostgreSQL vector provider")
        archive_data = []
        for passage, _, _ in archive:
            if not passage.embedding or not any(passage.embedding):
                raise RuntimeError("MemGPT archival passage is missing its vector")
            archive_data.append([passage.id, digest(passage.model_dump(mode="json"))])
        blocks = [[block.id, block.label, block.value] for block in state.memory.blocks]
        runs = await self.server.run_manager.list_runs(actor, agent_id=agent, limit=None)
        if any(run.status.value not in {"failed", "completed"} for run in runs):
            raise RuntimeError("MemGPT has unfinished Letta runs")
        fingerprint = digest({
            "messages": message_hashes, "context": state.message_ids, "archive": sorted(archive_data),
            "blocks": sorted(blocks), "model": state.llm_config.model_dump(mode="json"),
            "embedding": state.embedding_config.model_dump(mode="json"), "tools": sorted(tool.id for tool in state.tools),
            "runs": sorted([run.id, run.status.value, run.stop_reason] for run in runs),
        })
        return {"history": history, "fingerprint": fingerprint, "messages": len(message_hashes),
                "archive": len(archive_data), "blocks": blocks, "context": state.message_ids}

    async def evidence(self, agent, question, queries, limit):
        from letta.schemas.enums import MessageRole

        actor = await self.actor()
        state = await self.state(agent, actor)
        core = [{"text": f"[{block.label}]\n{block.value}"} for block in state.memory.blocks]
        archive = await self.server.agent_manager.search_agent_archival_memory_async(agent, actor, question, top_k=limit)
        groups = []
        for query in queries:
            query = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            if not query.strip():
                continue
            matches = await self.server.message_manager.search_messages_async(
                agent, actor, query_text=query, roles=[MessageRole.user], limit=limit
            )
            groups.append([{"id": message.id, "text": text} for message, _ in matches
                           if TURN_ID.match(text := message_text(message))])
        return {"core": core, "archive": [{"id": row["id"], "text": row["content"]} for row in archive],
                "history": rank_history(groups, limit)}


async def main(pipe):
    from alembic.script import ScriptDirectory
    from sqlalchemy import event, text
    from letta.settings import DatabaseChoice, settings

    source = Path(os.environ["MEMGPT_SOURCE"]).resolve()
    gateway = int(os.environ["MEMGPT_GATEWAY_PORT"])
    if settings.database_engine is not DatabaseChoice.POSTGRES:
        raise RuntimeError("MemGPT requires PostgreSQL")
    upstream = provenance(source)
    configure_clients(gateway)
    from letta.server.db import engine

    expected = set(ScriptDirectory(str(source / "alembic")).get_heads())
    current_database = None

    @event.listens_for(engine.sync_engine, "do_connect")
    def select_database(_dialect, _record, _args, params):
        if current_database is None:
            raise RuntimeError("No MemGPT database selected")
        params["database"] = current_database

    service = Service(upstream)
    commands = {name: getattr(service, name) for name in ("create", "verify", "write", "snapshot", "evidence", "answer")}
    for line in sys.stdin:
        request = json.loads(line)
        try:
            operation = request.pop("operation")
            if operation == "release":
                await engine.dispose()
                current_database = None
                result = {"value": None}
            else:
                database = request.pop("database")
                if not DB_NAME.fullmatch(database):
                    raise ValueError("Invalid MemGPT database selection")
                if current_database != database:
                    await engine.dispose()
                    current_database = database
                    try:
                        async with engine.connect() as connection:
                            active = await connection.scalar(text("SELECT current_database()"))
                            revisions = await connection.execute(text("SELECT version_num FROM alembic_version"))
                            if active != database or set(revisions.scalars()) != expected:
                                raise RuntimeError("MemGPT database or migration revision differs from the request")
                    except BaseException:
                        await engine.dispose()
                        current_database = None
                        raise
                result = {"value": await commands[operation](**request)}
        except Exception as error:
            result = error_reply(error)
        pipe.write(json.dumps(result) + "\n")
        pipe.flush()


def migrate(source):
    from alembic.config import main as alembic
    from sqlalchemy import event
    from sqlalchemy.engine import Engine

    @event.listens_for(Engine, "do_connect")
    def postgres_password(dialect, _record, _args, params):
        if dialect.driver == "pg8000":
            params["password"] = os.environ.get("PGPASSWORD", "")

    alembic(argv=["-c", str(source / "alembic.ini"), "upgrade", "head"])


def error_reply(error):
    label = type(error).__name__
    if os.environ.get("MEMGPT_PROBE_DIAGNOSTICS") == "1":
        import traceback

        detail = "".join(traceback.format_exception(error))
        if secret := os.environ.get("PGPASSWORD"):
            detail = detail.replace(secret, "[redacted]")
        label += "\n" + detail
    return {"error": label}


if __name__ == "__main__":
    source = Path(os.environ["MEMGPT_SOURCE"]).resolve()
    sys.path.insert(0, str(source))
    restrict_network({int(os.environ["MEMGPT_PG_PORT"]), int(os.environ["MEMGPT_GATEWAY_PORT"])})
    if sys.argv[1] == "--migrate":
        migrate(source)
    else:
        with os.fdopen(int(sys.argv[1]), "w", encoding="utf-8") as pipe:
            try:
                asyncio.run(main(pipe))
            except Exception as error:
                pipe.write(json.dumps(error_reply(error)) + "\n")
