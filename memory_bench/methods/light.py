"""LIGHT over neutral histories, with a lazy SDK backend."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timedelta
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pickle
import re
from tempfile import TemporaryDirectory

from .. import paths
from ..dates import fmt_utc, parse_time
from ..local_models import Call, device_of
from ..sources import make_sources, unavailable
from ..types import Evidence, History, Question
from .base import MemoryMethod


ADAPTER_VERSION = "1"
_EMBEDDERS = paths.MODELS
_EPOCH = datetime(2000, 1, 1)
_SECOND = timedelta(seconds=1)
_SCRATCHPAD_FILE = "scrach_pad_new.txt"  # BEAM's on-disk spelling
_CHUNKS_FILE = "long_term_chunks.pkl"


def _history_pairs(history):
    groups = []
    for session in history.sessions:
        pairs = []
        pending_user = None
        for message in session.messages:
            part = {"role": message.role, "content": message.content}
            if message.role == "user":
                if pending_user is not None:
                    pairs.append([pending_user, {"role": "assistant", "content": ""}])
                pending_user = part
            else:
                user = {"role": "user", "content": ""} if pending_user is None else pending_user
                pairs.append([user, part])
                pending_user = None
        if pending_user is not None:
            pairs.append([pending_user, {"role": "assistant", "content": ""}])
        groups.append(pairs)
    return groups


def _pair_offsets(history):
    """Per session, the offsets of the real messages of each pair ``_history_pairs`` builds."""
    groups = []
    for session in history.sessions:
        offsets, pending_user = [], None
        for index, message in enumerate(session.messages):
            if message.role == "user":
                if pending_user is not None:
                    offsets.append([pending_user])
                pending_user = index
            else:
                offsets.append([index] if pending_user is None else [pending_user, index])
                pending_user = None
        if pending_user is not None:
            offsets.append([pending_user])
        groups.append(offsets)
    return groups


_PAIR_ID = re.compile(r"(\d+), 0, (\d+)")


def _position_sources(position, offsets):
    """A long-term chunk id ``"batch, 0, index"`` or a short-term ``[batch, index]``: one pair.

    The batch is the session; long- and short-term texts are that pair's own text.
    """
    if offsets is None or position is None:
        return unavailable("positions_unavailable")
    if isinstance(position, str):
        match = _PAIR_ID.fullmatch(position)
        position = (int(match[1]), int(match[2])) if match else None
    if (not isinstance(position, (list, tuple)) or len(position) != 2
            or not all(type(value) is int and value >= 0 for value in position)):
        return unavailable("unknown_ref")
    batch, index = position
    if batch >= len(offsets) or index >= len(offsets[batch]):
        return unavailable("unknown_ref")
    return make_sources([{"session": batch, "messages": offsets[batch][index]}], "pair", True)


def _timestamp_receipt(history):
    # LIGHT indexes by position. Keep wall-clock normalization in the receipt.
    repeats = {}
    previous = None
    fallback_count = 0
    for session in history.sessions:
        for message in session.messages:
            try:
                timestamp = parse_time(message.timestamp or session.date).replace(microsecond=0)
            except ValueError:
                previous = _EPOCH if previous is None else previous + _SECOND
                fallback_count += 1
            else:
                repeats[timestamp] = repeats.get(timestamp, -1) + 1
                previous = timestamp + repeats[timestamp] * _SECOND
    return {
        "fallback_timestamps": fallback_count,
        "last_timestamp": fmt_utc(previous) if previous is not None else None,
    }


def _reject_plaintext_keys(value):
    if isinstance(value, dict):
        for name, setting in value.items():
            if name.lower().endswith("key"):
                raise ValueError("Plaintext keys are forbidden in LIGHT roles. Use api_key_env.")
            _reject_plaintext_keys(setting)
    elif isinstance(value, list):
        for setting in value:
            _reject_plaintext_keys(setting)


def _render_evidence(layers, offsets=None):
    """``offsets`` is ``_pair_offsets(history)``; layers may carry ``long_term_ids`` and
    ``short_term_positions`` aligned with their texts."""
    parts, items = [], []
    chars = 0
    for layer, key in (("long_term", "long_term_ids"), ("short_term", "short_term_positions")):
        positions = layers.get(key)
        if not isinstance(positions, list) or len(positions) != len(layers[layer]):
            positions = [None] * len(layers[layer])
        for text, position in zip(layers[layer], positions):
            if text and (chars + len(text)) // 3.5 < 14000:
                parts.append(text + "\n\n")
                chars += len(text) + 2
                items.append({"text": text, "layer": layer,
                              "sources": _position_sources(position, offsets)})
    scratchpad = layers["scratchpad"]
    parts.append(f"\n\n\n SCRATCH PAD: {scratchpad}")
    if scratchpad:
        # The scratch pad merges notes from many pairs; no position survives.
        items.append({"text": scratchpad, "layer": "scratchpad", "sources": unavailable("scratchpad")})
    return Evidence("".join(parts), items)


class LightMethod(MemoryMethod):
    name = "light"

    def __init__(self, config):
        self._root = Path(config["store_root"]).expanduser()
        roles = config["llm_roles"]
        self._roles = deepcopy({name: roles[name] for name in ("memory", "summarizer")})
        _reject_plaintext_keys(self._roles)
        self._embedder_paths = {
            "small": os.fspath(config.get("embedder_path", _EMBEDDERS / "bge-small-en-v1.5")),
            "large": os.fspath(config.get("embedder_large_path", _EMBEDDERS / "bge-large-en-v1.5")),
        }
        self._workers = config.get("workers", 8)
        if type(self._workers) is not int or self._workers < 1:
            raise ValueError("LIGHT workers must be a positive integer")
        backend = config.get("_backend")
        if backend is None:
            backend = _LightBackend()
        elif isinstance(backend, type) or (callable(backend) and not hasattr(backend, "build")):
            backend = backend()
        self._backend = backend
        if isinstance(backend, _LightBackend):
            backend.local_calls = self.local_calls
        self._ready = set()
        self._offsets = {}  # history id -> _pair_offsets, set by ingest and restore

    def ingest(self, history: History) -> dict:
        self._ready.discard(history.id)
        groups = _history_pairs(history)
        timestamps = _timestamp_receipt(history)
        counts = self._backend.build(
            groups, self._root / history.id, self._roles, self._embedder_paths, self._workers,
        )
        receipt = {
            "pairs": sum(map(len, groups)),
            "chunks": counts["chunks"],
            "scratchpad_chars": counts["scratchpad_chars"],
            **timestamps,
            "adapter_version": ADAPTER_VERSION,
        }
        self._offsets[history.id] = _pair_offsets(history)
        self._ready.add(history.id)
        return receipt

    def restore(self, history: History, receipt: dict) -> None:
        self._ready.discard(history.id)
        directory = self._root / history.id
        if not directory.is_dir():
            raise FileNotFoundError(f"LIGHT store does not exist: {directory}")
        groups = _history_pairs(history)
        if receipt["pairs"] != sum(map(len, groups)):
            raise ValueError("LIGHT receipt mismatch for pairs")
        for field, value in _timestamp_receipt(history).items():
            if field in receipt and receipt[field] != value:
                raise ValueError(f"LIGHT receipt mismatch for {field}")
        counts = self._backend.load(directory, groups, self._roles, self._embedder_paths)
        for field in ("chunks", "scratchpad_chars"):
            if counts[field] != receipt[field]:
                raise ValueError(f"LIGHT store count mismatch for {field}")
        self._offsets[history.id] = _pair_offsets(history)
        self._ready.add(history.id)

    def recall(self, question: Question) -> Evidence:
        if question.history_id not in self._ready:
            raise ValueError("No ingested or restored LIGHT history for this question")
        layers = self._backend.retrieve(self._root / question.history_id, question.text)
        return _render_evidence(layers, self._offsets.get(question.history_id))

    def close(self):
        self._ready.clear()
        self._backend.close()


def create(config) -> MemoryMethod:
    return LightMethod(config)


# BEAM memory generation and SDK integration.


def _pair_text(pair, assistant, *, episodic=False):
    indent = " " * (28 if episodic else 24)
    label = "ASSISTAN" if episodic else "ASSISTANT"
    return f"\n{indent}USER: {pair[0]['content']} \n\n\n{indent}{label}: {assistant}\n{indent}"


def _previous_context(groups, batch, index, text_for_budget):
    remaining = 27000 - len(text_for_budget) // 3.7
    if remaining <= 0:
        return ""
    if index == 0 and batch > 0:
        batch -= 1
        index = len(groups[batch])
    # Only a suffix can fit. Walk backward so large batches do not repeatedly
    # format their full prefix for each pair.
    lines = []
    size = 0
    for prior in range(index - 1, -1, -1):
        for part in reversed(groups[batch][prior]):
            line = f"{part['role'].upper()}: {part['content']} \n"
            lines.append(line)
            size += len(line)
        if size // 3.7 > remaining:
            limit = int((remaining - 2000) * 3.7)
            return "".join(reversed(lines))[-limit:] if limit > 0 else ""
    return "".join(reversed(lines))


def _assistant_excerpt(pair):
    assistant = pair[1]["content"]
    return assistant[:70000] if len(assistant) // 3.7 > 24000 else assistant


def _coordinates(groups):
    for batch, pairs in enumerate(groups):
        for index in range(len(pairs)):
            yield batch, index


def _pair_id(position):
    batch, index = position
    return f"{batch}, 0, {index}"


def _generate_scratchpad(groups, executor, memory, summarizer):
    def extract(position):
        batch, index = position
        pair = groups[batch][index]
        assistant = _assistant_excerpt(pair)
        context = _previous_context(groups, batch, index, assistant)
        prompt = (
            _SCRATCHPAD_PROMPT.replace("<history>", context)
            .replace("<latest_user_message>", pair[0]["content"])
            .replace("<latest_assistant_message>", assistant)
        )
        return memory(prompt)

    # BEAM merges parallel scratchpads by their textual position IDs.
    positions = sorted(_coordinates(groups), key=_pair_id)
    scratchpad = ""
    for response in executor.map(extract, positions):
        scratchpad += response + "\n\n"
        if len(scratchpad) // 3.7 > 28000:
            prompt = _SUMMARIZE_PROMPT.replace("<content>", scratchpad).replace("<tokens_limit>", "14000")
            scratchpad = summarizer(prompt)
    return scratchpad


def _generate_episodes(groups, executor, memory):
    def extract(position):
        batch, index = position
        pair = groups[batch][index]
        text = _pair_text(pair, _assistant_excerpt(pair), episodic=True)
        history = _previous_context(groups, batch, index, text)
        pair_id = _pair_id(position)
        return {
            "text": memory(_EPISODE_PROMPT.format(history=history, text=text)),
            "original_text": {"text": text, "id": pair_id},
            "metadata": {"id": pair_id, "batch_number": batch + 1, "turn_number": 1, "pair_number": index + 1},
        }

    return list(executor.map(extract, _coordinates(groups)))


def _working_positions(groups):
    """``(batch, index)`` of the last 100 pairs, oldest first (the short-term memory)."""
    recent = []
    for batch in range(len(groups) - 1, -1, -1):
        pairs = groups[batch]
        start = max(0, len(pairs) - (100 - len(recent)))
        recent.extend((batch, index) for index in range(len(pairs) - 1, start - 1, -1))
        if len(recent) == 100:
            break
    return list(reversed(recent))


def _working_memory(groups):
    return [_pair_text(groups[b][i], groups[b][i][1]["content"]) for b, i in _working_positions(groups)]


class _ChunkUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError("LIGHT chunk files may contain only data")


def _read_memory(directory):
    scratchpad = (directory / _SCRATCHPAD_FILE).read_text(encoding="utf-8")
    with (directory / _CHUNKS_FILE).open("rb") as stream:
        chunks = _ChunkUnpickler(stream).load()
    if not isinstance(chunks, list):
        raise ValueError("LIGHT chunk file must contain a list")
    for chunk in chunks:
        if not {"original_text", "text", "metadata"}.issubset(chunk):
            raise ValueError("LIGHT chunk is missing its original text, summary or metadata")
    return scratchpad, chunks


@dataclass
class _OpenMemory:
    retriever: object
    originals: dict[str, str]
    working: list[str]
    scratchpad: str
    memory_role: dict
    large_embedder: str
    working_positions: list | None = None


class _LightBackend:
    local_calls = None  # the method's recorder of local model calls

    def __init__(self):
        self._stores = {}
        self._embeddings = {}
        self._clients = {}
        self._api_keys = set()
        self._transport = ExitStack()

    @staticmethod
    def _storage_path(store_dir, roles, embedder_paths):
        # Distinct framework cache keys can share the same root and history ID.
        settings = json.dumps([ADAPTER_VERSION, roles, embedder_paths], sort_keys=True)
        return store_dir / hashlib.sha256(settings.encode("utf-8")).hexdigest()

    def _role_client(self, role, settings):
        from langchain_openai import ChatOpenAI
        from openai import DefaultHttpxClient
        from pydantic import SecretStr

        cache_key = (role, json.dumps(settings, sort_keys=True))
        if cache_key not in self._clients:
            api_key = os.environ.get(settings.get("api_key_env", "OPENAI_API_KEY"))
            if api_key:
                self._api_keys.add(api_key)
            kwargs = {name: settings[name] for name in (
                "extra_body", "reasoning_effort", "timeout",
            ) if name in settings}
            max_tokens = settings.get("max_completion_tokens", settings.get("max_tokens"))
            temperature = settings.get("temperature")
            with ExitStack() as cleanup:
                http = DefaultHttpxClient(timeout=settings.get("timeout", 600))
                cleanup.callback(http.close)
                client = ChatOpenAI(
                    model=settings["model"], base_url=settings.get("base_url") or None,
                    api_key=SecretStr(api_key or "EMPTY"), temperature=0 if temperature is None else temperature,
                    http_client=http, max_tokens=max_tokens, **kwargs,
                )
                self._transport.enter_context(cleanup.pop_all())
            self._clients[cache_key] = client
        return self._clients[cache_key]

    def _invoke(self, client, prompt):
        response = client.invoke(prompt).content
        if not isinstance(response, str):
            raise TypeError("LIGHT expected a text response from the model")
        for key in sorted(self._api_keys, key=len, reverse=True):
            response = response.replace(key, "***")
        return response

    def _embedding(self, path):
        from langchain_core.embeddings import Embeddings
        from sentence_transformers import SentenceTransformer
        import torch

        if path not in self._embeddings:
            local_path = Path(path).expanduser().resolve()
            if not local_path.is_dir():
                raise FileNotFoundError(f"LIGHT local embedder does not exist: {local_path}")
            device = "cuda" if torch.cuda.is_available() else "cpu"
            calls, name = self.local_calls, str(local_path)
            with Call(calls, "embed", phase="load", model=name, device=device):
                model = SentenceTransformer(str(local_path), device=device, local_files_only=True)

            class BGEEmbeddings(Embeddings):
                def embed_documents(self, texts):
                    # encode() returns host memory, so a GPU has finished its work by then.
                    with Call(calls, "embed", model=name, device=lambda: device_of(model), texts=lambda: len(texts)):
                        return model.encode(texts, normalize_embeddings=True).tolist()

                def embed_query(self, text):
                    return self.embed_documents([text])[0]

            self._embeddings[path] = BGEEmbeddings()
        return self._embeddings[path]

    def build(self, history_pairs, store_dir, roles, embedder_paths, workers):
        directory = self._storage_path(store_dir, roles, embedder_paths)
        store_dir.mkdir(parents=True, exist_ok=True)
        with (store_dir / ".light_memory.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not directory.exists():
                memory = self._role_client("memory", roles["memory"])
                summarizer = self._role_client("summarizer", roles["summarizer"])
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    scratchpad = _generate_scratchpad(
                        history_pairs, executor, lambda prompt: self._invoke(memory, prompt),
                        lambda prompt: self._invoke(summarizer, prompt),
                    )
                    chunks = _generate_episodes(history_pairs, executor, lambda prompt: self._invoke(memory, prompt))
                # Publish both files together after all the write tasks finish.
                with TemporaryDirectory(dir=store_dir) as staging:
                    staging = Path(staging)
                    (staging / _SCRATCHPAD_FILE).write_text(scratchpad, encoding="utf-8")
                    with (staging / _CHUNKS_FILE).open("wb") as stream:
                        pickle.dump(chunks, stream)
                    staging.rename(directory)
        return self.load(store_dir, history_pairs, roles, embedder_paths)

    def load(self, store_dir, history_pairs, roles, embedder_paths):
        from langchain_community.vectorstores import FAISS

        directory = self._storage_path(store_dir, roles, embedder_paths)
        scratchpad, chunks = _read_memory(directory)
        retriever = None
        if chunks:
            index = FAISS.from_texts(
                [chunk["text"] for chunk in chunks], self._embedding(embedder_paths["small"]),
                metadatas=[chunk["metadata"] for chunk in chunks],
            )
            retriever = index.as_retriever(search_type="similarity", search_kwargs={"k": 5})
        self._stores[store_dir] = _OpenMemory(
            retriever=retriever,
            originals={chunk["metadata"]["id"]: chunk["original_text"]["text"] for chunk in chunks},
            working=_working_memory(history_pairs), scratchpad=scratchpad,
            memory_role=roles["memory"], large_embedder=embedder_paths["large"],
            working_positions=_working_positions(history_pairs),
        )
        return {"chunks": len(chunks), "scratchpad_chars": len(scratchpad)}

    def retrieve(self, store_dir, query):
        from langchain_experimental.text_splitter import SemanticChunker

        store = self._stores[store_dir]
        matches = store.retriever.invoke(query) if store.retriever is not None else []
        selected = []
        if store.scratchpad:
            memory = self._role_client("memory", store.memory_role)
            splitter = SemanticChunker(
                embeddings=self._embedding(store.large_embedder), buffer_size=1,
                breakpoint_threshold_type="percentile", breakpoint_threshold_amount=80.0,
            )
            for doc in splitter.create_documents([store.scratchpad]):
                prompt = _FILTER_PROMPT.replace("<query>", query).replace("<doc_text>", doc.page_content)
                if self._invoke(memory, prompt).strip().lower() == "yes":
                    selected.append(doc.page_content)
        layers = {
            "long_term": [store.originals[match.metadata["id"]] for match in matches],
            "long_term_ids": [match.metadata["id"] for match in matches],
            "short_term": store.working,
            "scratchpad": "\n\n".join(selected),
        }
        if store.working_positions is not None:
            layers["short_term_positions"] = [list(position) for position in store.working_positions]
        return layers

    def close(self):
        self._stores.clear()
        self._embeddings.clear()
        self._clients.clear()
        self._api_keys.clear()
        self._transport.close()


# Templates from BEAM's src/prompts.py and answer_probing_questions/light.py.
# Copyright (c) 2025 Mohammad Tavakoli (MIT, see _vendor/licenses/BEAM-LICENSE.txt).

_SCRATCHPAD_PROMPT = """
You are a highly analytical AI assistant. Your task is to analyze the latest conversation exchange and produce a structured summary of key information and insights.

**Your Internal Process:**
To ensure maximum accuracy, you must first think step-by-step.
1.  **Analyze:** Break down the user's latest message.
2.  **Identify:** Pinpoint all facts, instructions, and updates.
3.  **Deduce:** Reason about the implications of the new information in the context of the conversation history. What is the user's underlying goal or state?
4.  **Format:** After completing your internal analysis, format the conclusions into the `Extracted Facts` structure.

**Crucial Instruction:** Your final output must **ONLY** be the `Extracted Facts` block. **DO NOT** include your step-by-step reasoning or any other text in your response. Strictly follow the format shown in the example's output.

---
**EXAMPLE**

**Conversation Context:**
* **Recent Conversation History:**
   USER: Hey, I need some help with the "Project Phoenix" launch plan.
   ASSISTANT: Of course. What do you need?
   USER: The launch date is set for September 15th, 2025. I'm responsible for the marketing materials.
* **Latest Exchange to Analyze:**
   USER: Okay, the final budget for the social media campaign is $7,500. The client, Innovate Corp, just approved it. Please find me three case studies of successful B2B SaaS launches by tomorrow, August 28th. And don't include any of our direct competitors in the examples.
   ASSISTANT: Understood. I will find three case studies of successful B2B SaaS launches, excluding competitors, and have them for you by tomorrow, August 28th. The approved budget of $7,500 for the social media campaign has been noted.

**Example of Correct Final Output:**
   * The client's name is "Innovate Corp".
   * The project is related to a "B2B SaaS launch".
   * The final budget for the social media campaign is $7,500.
   * A deadline is set for "tomorrow, August 28th".
   * User intends to review three case studies for the project.
   * Instruction: Find three case studies.
   * Constraint: Do not include direct competitors in the examples.
   * The budget for the social media campaign has been approved by the client.
   * The user is under a deadline and needs the case studies urgently to inform their work on the marketing materials.

---
**ACTUAL TASK**

**Recent Conversation History:**
<history>

**Latest Exchange to Analyze:**
USER: <latest_user_message>
ASSISTANT: <latest_assistant_message>

**Extracted Facts:**
"""

_SUMMARIZE_PROMPT = """
You are tasked with summarizing and compressing scratch pad content to fit within a specific token limit.
**Input Content:**
<content>

**Target Length:** <tokens_limit> tokens

**Your Task:**
Compress this content by clustering related information, removing redundancy, and prioritizing the most important details.

**Process:**
1. **Cluster**: Group related information by topic, entity, or theme
2. **Deduplicate**: Remove redundant or repetitive information
3. **Prioritize**: Keep the most important and contextually relevant details
4. **Compress**: Condense while maintaining essential meaning and context

**Output Format:**
Return ONLY the compressed content organized as:

**KEY ENTITIES & RELATIONSHIPS:**
- [Most important people, organizations, systems mentioned]

**CORE DECISIONS & PREFERENCES:**
- [Critical decision points, requirements, constraints]

**PROCESSES & WORKFLOWS:**
- [Essential procedural information and methodologies]

**USER PREFERENCES:**
- [User's stated likes, dislikes, preferred methods, settings, choices]

**USER INSTRUCTIONS:**
- [Specific directions, commands, or guidance provided by the user]

**IMPORTANT DATES:**
- [Deadlines, milestones, scheduled events, time-sensitive information]

**CRITICAL CONTEXT:**
- [Background information necessary for understanding]

**ACTIONABLE ITEMS:**
- [Next steps, pending actions, deadlines]

**IMPORTANT DEVELOPMENTS:**
- [Significant events, changes, milestones]

**Requirements:**
- Stay within <tokens_limit> tokens
- Eliminate redundancy while preserving essential information
- Eliminate older values when there is newer and updated value for a thing
- Maintain chronological context where important
- Prioritize information with ongoing relevance"

**CRITICAL LENGTH REQUIREMENT:**
- Your response should be approximately <tokens_limit> tokens
- If your draft is significantly shorter than <tokens_limit> tokens, ADD MORE DETAIL
"""

_FILTER_PROMPT = """
I provide you with a user query and a text chunk.
You need to decide if the text chunk is nesseccery for answering user question.
If we need the text chunk to answer the user question, or if the text chunk is part of the answer to user question return 'yes'
If the text chunk is noise and not relevant to user question, return 'no'.
Output format: Return only 'yes' or 'no', without any explantion before or after that.

User query: <query>\x20


Text chunk: <doc_text>
"""

_EPISODE_PROMPT = """ I provide you with a text. Your task it to identify all the details stated in the text,
                        and output that in key: value format.
                        E.g.:
                        Key 1: Value 1,
                        Key 2: Value 2,
                        Key 3: Value 3,
                        ....

                        Also at the end, I want to provide a brieft summary of what this text was about in this format: Summary: 'summarized text'

                        Note: only ouput key-values and the summary. DO NOT provide any explanation before or after that.
                        Note: Do not ouput Key 1, Key 2, ...

                        **Previous Context:**
                        {history}

                        text: {text}
\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20"""


def environment_probe(config, deadline):
    from ..environment import NOT_APPLICABLE, local_model, role_model

    return {"software": [{"package": None, "module": __name__, "builtin": True}],
            "storage": [{"name": "FAISS", "kind": "distribution", "distributions": ["faiss-cpu", "faiss-gpu", "faiss"]},
                        {"name": "local-files", "kind": NOT_APPLICABLE}],
            "models": {"memory": [role_model(config, "memory"), role_model(config, "summarizer")],
                       "embedding": [local_model(config.get("embedder_path", _EMBEDDERS / "bge-small-en-v1.5")),
                                     local_model(config.get("embedder_large_path", _EMBEDDERS / "bge-large-en-v1.5"))],
                       "reranker": {"reason": NOT_APPLICABLE}, "native_reader": {"reason": NOT_APPLICABLE}},
            "options": {"workers": config.get("workers", 8)}}
