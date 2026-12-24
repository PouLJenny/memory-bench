"""Neutral evidence sources of recall items (HM1B).

Every recall item may carry ``item["sources"]``::

    {"v": 1, "granularity": "session" | "pair" | "message" | None,
     "refs": [{"session": int, "messages": [int, ...] | None}, ...],
     "complete": bool, "reason": None | <code in REASONS>}

``session`` is the 0-based position of the session in the history (the worker's
neutral ``s{i}``); ``messages`` are 0-based positions inside that session,
ascending, and ``None`` at session granularity. A pair lists only its real
messages (one, or two adjacent ones). Refs are sorted by session, one per
session. ``complete`` is true only when the refs list every origin of the item;
otherwise the refs are a lower bound and ``reason`` says why. Without any ref,
``granularity`` is ``None``, ``complete`` is false and ``reason`` is required.

A memory counts as complete only if the model that wrote it saw no conversation
content beyond its refs. ``prior_context`` marks refs that name the add which
produced the memory while the model also saw earlier messages or memories
(mem0 extraction); text copied verbatim from its refs is unaffected.

Sources hold integers and fixed codes only: no original ids, question data or
text. ``history.sessions[s].messages[m].id`` maps a ref back to the original
message on the runner side.

Scoring: turn-level metrics use message granularity only (``turn_refs``);
session-level metrics may use all three (``session_refs``).
"""

import re

VERSION = 1
GRANULARITIES = ("session", "pair", "message")
REASONS = frozenset({
    "merged_episode", "updated_memory", "prior_context", "single_anchor", "no_anchor", "store_without_anchors",
    "scratchpad", "observation", "no_document_id", "positions_unavailable", "unknown_ref",
    "non_session_file", "graph_context", "duplicate_session",
})
_KEYS = {"v", "granularity", "refs", "complete", "reason"}


def _index(value, what):
    if type(value) is not int or value < 0:
        raise ValueError(f"{what} must be a nonnegative integer, got {value!r}")
    return value


def _ref(value, granularity):
    if not isinstance(value, dict) or set(value) != {"session", "messages"}:
        raise ValueError(f"source ref must have exactly session and messages: {value!r}")
    session = _index(value["session"], "source session")
    messages = value["messages"]
    if granularity == "session":
        if messages is not None:
            raise ValueError("session granularity refs list no messages")
        return {"session": session, "messages": None}
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"{granularity} granularity refs need a nonempty message list")
    messages = [_index(m, "source message") for m in messages]
    if any(b <= a for a, b in zip(messages, messages[1:])):
        raise ValueError("source messages must be strictly ascending")
    if granularity == "pair" and (len(messages) > 2 or (len(messages) == 2 and messages[1] != messages[0] + 1)):
        raise ValueError("a pair lists one message or two adjacent messages")
    return {"session": session, "messages": messages}


def make_sources(refs, granularity, complete, reason=None):
    """Validated sources; raises ValueError for anything outside the fixed shape."""
    if not isinstance(refs, list):
        raise ValueError("source refs must be a list")
    if type(complete) is not bool:
        raise ValueError("complete must be a bool")
    if reason is not None and reason not in REASONS:
        raise ValueError(f"unknown source reason: {reason!r}")
    if not refs:
        if granularity is not None:
            raise ValueError("sources without refs have no granularity")
        if complete or reason is None:
            raise ValueError("sources without refs are incomplete and need a reason")
        return {"v": VERSION, "granularity": None, "refs": [], "complete": False, "reason": reason}
    if granularity not in GRANULARITIES:
        raise ValueError(f"unknown source granularity: {granularity!r}")
    if complete != (reason is None):
        raise ValueError("complete sources carry no reason; partial sources need one")
    checked = [_ref(r, granularity) for r in refs]
    sessions = [r["session"] for r in checked]
    if any(b <= a for a, b in zip(sessions, sessions[1:])):
        raise ValueError("source refs must be sorted by session, one per session")
    return {"v": VERSION, "granularity": granularity, "refs": checked, "complete": complete, "reason": reason}


def unavailable(reason):
    return make_sources([], None, False, reason)


def validate_sources(value):
    if not isinstance(value, dict) or set(value) != _KEYS or value["v"] != VERSION:
        raise ValueError(f"not a version {VERSION} sources object: {value!r}")
    made = make_sources(value["refs"], value["granularity"], value["complete"], value["reason"])
    if made != value:
        raise ValueError("sources object is not in canonical form")
    return value


def from_positions(positions, granularity, complete=True, reason=None):
    """Sources from ``(session, [messages] | None)`` positions, merging refs per session."""
    if granularity == "session":
        return make_sources([{"session": s, "messages": None} for s in sorted({s for s, _ in positions})],
                            granularity, complete, reason)
    merged = {}
    for session, messages in positions:
        merged.setdefault(session, set()).update(messages)
    return make_sources([{"session": s, "messages": sorted(merged[s])} for s in sorted(merged)],
                        granularity, complete, reason)


def turn_refs(sources):
    """``[(session, message)]`` for message granularity; ``None`` otherwise (pairs are not turns)."""
    validate_sources(sources)
    if sources["granularity"] != "message":
        return None
    return [(r["session"], m) for r in sources["refs"] for m in r["messages"]]


def session_refs(sources):
    validate_sources(sources)
    return [r["session"] for r in sources["refs"]]


# ------------------------------------------------------------------ legacy fields
def _message_positions(history):
    return [(s, m) for s, session in enumerate(history.sessions) for m in range(len(session.messages))]


def _bm25(item, history):
    where = {message.id: (s, m) for s, session in enumerate(history.sessions)
             for m, message in enumerate(session.messages)}
    return _partial([where.get(i) for i in item.get("source_ids") or []])


def _pastdev(item, history):
    from .neutral import history_key

    pattern = re.compile(rf"mb-{re.escape(history_key(history))}-(\d{{6}})")
    positions = _message_positions(history)
    found = []
    for value in item.get("source_ids") or []:
        match = pattern.fullmatch(value) if isinstance(value, str) else None
        index = int(match[1]) if match else None
        found.append(positions[index] if index is not None and index < len(positions) else None)
    return _partial(found)


def _partial(found):
    """Message sources from per-id positions, ``None`` for an id that maps to nothing."""
    known = [(s, [m]) for s, m in (p for p in found if p is not None)]
    if not known:
        return unavailable("unknown_ref")
    if len(known) < len(found):
        return from_positions(known, "message", False, "unknown_ref")
    return from_positions(known, "message")


def _openclaw(item, history):
    from .methods.openclaw import build_notes
    from .neutral import neutral_history, rebuild_history

    neutral = rebuild_history(neutral_history(history))
    notes, _ = build_notes(neutral)
    path = item.get("path")
    if not isinstance(path, str) or not re.fullmatch(r"memory/\d{4}-\d{2}-\d{2}-s\d+\.md", path):
        return unavailable("non_session_file")
    names = [name for name, _, _ in notes]
    name = path.removeprefix("memory/")
    if name not in names:
        return unavailable("unknown_ref")
    s = names.index(name)
    session = neutral.sessions[s]
    start, end = item.get("start_line"), item.get("end_line")
    if start is None and end is None:
        return from_positions([(s, None)], "session")
    if type(start) is not int or type(end) is not int or start < 1 or end < start:
        return unavailable("unknown_ref")
    # Line 1 is the session header; each message then takes 1 + its newline count lines.
    spans, line = [], 2
    for message in session.messages:
        size = 1 + f"{message.speaker}({message.role}): {message.content}".count("\n")
        spans.append((line, line + size - 1))
        line += size
    if line - 1 != notes[s][2].count("\n"):
        return unavailable("unknown_ref")
    hit = [m for m, (first, last) in enumerate(spans) if first <= end and start <= last]
    if hit:
        return from_positions([(s, hit)], "message")
    if start == 1:
        return from_positions([(s, None)], "session")
    return unavailable("unknown_ref")


_LEGACY = {"bm25": _bm25, "pastdev": _pastdev, "openclaw": _openclaw}


def legacy_sources(method, item, history):
    """Sources of a recall item, converted from the method's existing fields when needed.

    ``history`` is the original history the run used. bm25 items name original
    message ids, past.dev items its ``mb-<history key>-<6-digit message index>``
    ids, OpenClaw items the session note and its line range. Items of other
    methods must already carry ``sources``.
    """
    if "sources" in item:
        return validate_sources(item["sources"])
    if method not in _LEGACY:
        raise ValueError(f"{method} recall items carry no sources")
    return _LEGACY[method](item, history)
