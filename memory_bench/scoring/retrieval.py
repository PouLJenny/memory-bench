"""Per-question LongMemEval evidence retrieval metrics: recall_any@K, recall_all@K, ndcg_any@K.

Adapted from src/retrieval/eval_utils.py::{dcg, ndcg, evaluate_retrieval} and the label and
exclusion rules of src/retrieval/run_retrieval.py, LongMemEval commit
9e0b455f4ef0e2ab8f2e582289761153549043fc (MIT, Copyright (c) 2024 Di Wu; see
_vendor/licenses/LongMemEval-LICENSE.txt). Changes: rewritten without NumPy (upstream uses
np.asfarray, removed in NumPy 2); ranks the sources of retrieved items instead of a full corpus
ranking; sessions are deduplicated before ranking (unlike upstream turn2session).

An item is {"sources": [key, ...] | None, "complete": True, "ranked": True, "level": None}.
`ranked=False` items count for recall but not for NDCG.

A key is positional, matching the history order: a session ordinal (0-based index into
haystack_session_ids, equal to the index into History.sessions), or (session ordinal, 0-based
turn index within that session). level ("turn", "pair", "session") says what a tuple key
locates (a tuple is a turn unless marked); turn metrics accept nothing coarser than a turn.
Session ids are not keys because LongMemEval S repeats them inside one history. A caller that
only knows an id may use any of its positions if their contents are identical; otherwise it
cannot name the session and must report the item as incomplete.

Repeated session ids: occurrences with identical turns (dates may differ) are one unit of
evidence; different turns are different units. Upstream instead ranks every occurrence as its
own corpus document under the shared id, so a repeated gold session counts twice in its NDCG
ideal. official labels are judged per occurrence, as upstream does; answer_session_ids cannot
say which of two different occurrences it means, so supplement is then not_applicable
(ambiguous_session_id).

`bound` = {"recall": ..., "ndcg": ...} says how to read each family of numbers:
"exact" (all sources known in that ranking), "lower_bound" (no completion of the missing
sources can lower a score: every known unit precedes the first item with missing sources),
or "approximate" (a unit first appears in or after an item with missing sources, which may
belong before it, so no bound is claimed). Missing sources of an incomplete item may precede
its known ones.
"""

import math


KS = (1, 3, 5, 10, 30, 50)
_LEVELS = (None, "turn", "pair", "session")


def _dcg(relevances):
    # Upstream form: ranks 1 and 2 both weigh 1; rank i >= 2 is divided by log2(i).
    return sum(value if rank == 1 else value / math.log2(rank)
               for rank, value in enumerate(relevances, 1))


def _metrics(ranked, ndcg_ranked, gold, ks):
    out = {}
    for k in ks:
        top = set(ranked[:k])
        out[f"recall_any@{k}"] = float(bool(gold & top))
        out[f"recall_all@{k}"] = float(gold <= top)
        out[f"ndcg_any@{k}"] = None if ndcg_ranked is None else (
            _dcg([int(unit in gold) for unit in ndcg_ranked[:k]]) / _dcg([1] * min(len(gold), k)))
    return out


def _split(key):
    """(session ordinal, turn index or None)."""
    if type(key) is int:
        return key, None
    if isinstance(key, (tuple, list)) and len(key) == 2 and all(type(part) is int for part in key):
        return key[0], key[1]
    raise ValueError(f"Malformed source key: {key!r}")


def _unit(key, level, granularity, sessions, canonical):
    """The ranked unit for a source key; None if it is not in the corpus (non-user turn)."""
    session, index = _split(key)
    if not 0 <= session < len(sessions):
        raise ValueError(f"Source session is not in this question's history: {key!r}")
    if granularity == "session":
        return canonical[session]
    if index is None or level not in (None, "turn"):
        return None  # Coarser than a turn: the whole question is reported as not_provided.
    if not 0 <= index < len(sessions[session]):
        raise ValueError(f"Source turn is not in this question's history: {key!r}")
    return (canonical[session], index) if sessions[session][index]["role"] == "user" else None


class _Ranking:
    """Deduplicated units in rank order, with a never-hit slot for every unknown part."""

    def __init__(self):
        self.order = {}  # insertion-ordered set
        self.unknown = self.approximate = False

    def add(self, units, uncertain):
        # Missing sources may come before the known ones of the same item.
        self.unknown = self.unknown or uncertain
        for unit in units:
            if unit not in self.order:
                self.approximate = self.approximate or self.unknown
                self.order[unit] = None
        if uncertain:
            # The placeholder takes one rank, so later items do not move up.
            self.order[object()] = None

    def real(self):
        return sum(type(unit) is not object for unit in self.order)

    def bound(self):
        return "approximate" if self.approximate else "lower_bound" if self.unknown else "exact"


def score_retrieval(label, items, *, granularity="session", ks=KS):
    """label: a raw dataset row; items: retrieved items in recall order, or None if not collected."""
    if granularity not in ("session", "turn"):
        raise ValueError(f"Unknown granularity: {granularity!r}")
    ids, sessions = label["haystack_session_ids"], label["haystack_sessions"]
    first, canonical = {}, []
    for position, (sid, turns) in enumerate(zip(ids, sessions, strict=True)):
        content = tuple((turn["role"], turn["content"], bool(turn.get("has_answer"))) for turn in turns)
        canonical.append(first.setdefault((sid, content), position))

    # Official labels: user turns with has_answer inside sessions named as answer sessions.
    evidence = {(canonical[n], i) for n, (sid, turns) in enumerate(zip(ids, sessions)) if "answer" in sid
                for i, turn in enumerate(turns) if turn["role"] == "user" and turn.get("has_answer")}
    golds = {"official": {session for session, _ in evidence} if granularity == "session" else evidence}
    ambiguous = False
    if granularity == "session":
        golds["supplement"] = set()
        for sid in set(label["answer_session_ids"]):
            units = {canonical[n] for n, other in enumerate(ids) if other == sid}
            ambiguous = ambiguous or len(units) > 1
            golds["supplement"] |= units or {sid}  # an id missing from the history can never be hit

    recall, ndcg = _Ranking(), _Ranking()
    any_ranked = False
    coarse = None
    with_sources = incomplete = 0
    for item in items or ():
        sources, level = item.get("sources"), item.get("level")
        complete, in_ndcg = item.get("complete", True), item.get("ranked", True)
        if level not in _LEVELS:
            raise ValueError(f"Unknown source level: {level!r}")
        units = []
        for key in sources or ():
            unit = _unit(key, level, granularity, sessions, canonical)
            if granularity == "turn":
                if level == "pair":
                    coarse = "pair_level_source"
                elif level == "session" or type(key) is int:
                    coarse = coarse or "session_level_source"
            if unit is not None:
                units.append(unit)
        if sources:
            with_sources += 1
            incomplete += not complete
        uncertain = not sources or not complete
        recall.add(units, uncertain)
        if in_ndcg:
            any_ranked = True
            ndcg.add(units, uncertain)

    blocks = {}
    for name, gold in golds.items():
        status, reason = "ok", None
        if "_abs" in label["question_id"]:
            status, reason = "not_applicable", "abstention"
        elif not gold:
            status, reason = "not_applicable", "no_target"
        elif name == "supplement" and ambiguous:
            status, reason = "not_applicable", "ambiguous_session_id"
        elif items is None:
            status, reason = "not_collected", "no_items"
        elif items and not with_sources:
            status, reason = "not_provided", "no_sources"
        elif coarse:
            status, reason = "not_provided", coarse
        metrics = None
        if status == "ok":
            # NDCG is undefined, not zero, when something was returned but none of it is a ranking.
            order = None if items and not any_ranked else list(ndcg.order)
            metrics = _metrics(list(recall.order), order, gold, ks)
        blocks[name] = {"status": status, "reason": reason, "gold": len(gold), "metrics": metrics}

    scored = any(block["status"] == "ok" for block in blocks.values())
    bound = None
    if scored:
        bound = {"recall": recall.bound(), "ndcg": None if items and not any_ranked else ndcg.bound()}
    return {"granularity": granularity, "official": blocks["official"], "supplement": blocks.get("supplement"),
            "coverage": None if items is None else {
                "items": len(items), "with_sources": with_sources, "incomplete": incomplete,
                "unique": recall.real(), "ndcg_unique": ndcg.real()},
            "short_k": [k for k in ks if recall.real() < k] if scored else [],
            "bound": bound}
