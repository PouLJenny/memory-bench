"""LongMemEval histories and deterministic stratified sampling (spec supplement 3)."""

from collections import defaultdict
import json
from pathlib import Path
import random

from ..types import History, Message, Question, Session


def _select(rows, sample, seed):
    rows = sorted(rows, key=lambda r: r["question_id"])
    if sample is None or sample == 0:
        return rows
    if sample < 0:
        raise ValueError("sample must be nonnegative")
    groups = defaultdict(list)
    for row in rows:
        groups[row["question_type"]].append(row)
    if not groups:
        return []
    base, remainder = divmod(sample, len(groups))
    selected = []
    for index, (category, group) in enumerate(sorted(groups.items())):
        quota = base + (index < remainder)
        regular = [r for r in group if "_abs" not in r["question_id"]]
        abstain = [r for r in group if "_abs" in r["question_id"]]
        aq = round(quota * len(abstain) / len(group))
        rng = random.Random(f"{seed}:{category}")
        selected.extend(rng.sample(regular, min(quota - aq, len(regular))))
        selected.extend(rng.sample(abstain, min(aq, len(abstain))))
    return sorted(selected, key=lambda r: r["question_id"])


def sample_ids(path, sample=100, seed=42):
    return [r["question_id"] for r in _select(json.loads(Path(path).read_text(encoding="utf-8")), sample, seed)]


def load(path, sample=100, seed=42):
    return from_rows(_select(json.loads(Path(path).read_text(encoding="utf-8")), sample, seed))


def from_rows(rows):
    """(histories, questions) of these rows of the file, in their order."""
    histories, questions = [], []
    for row in rows:
        hid = row["question_id"]
        sessions = []
        for sid, date, turns in zip(row["haystack_session_ids"], row["haystack_dates"], row["haystack_sessions"], strict=True):
            messages = [Message(f"{sid}-{i}", sid, m["role"], m["role"], m["content"], date)
                        for i, m in enumerate(turns)]
            sessions.append(Session(sid, date, messages))
        histories.append(History(hid, "longmemeval", sessions))
        gold = {k: v for k, v in row.items() if not k.startswith("haystack_")}
        # Preserve per-turn annotations for auditing, exclusively in gold.
        gold["annotations"] = [[{k: v for k, v in m.items() if k not in {"role", "content"}}
                                for m in turns] for turns in row["haystack_sessions"]]
        questions.append(Question(hid, "longmemeval", hid, row["question_type"], row["question"],
                                  row["question_date"], gold, {}))
    return histories, questions
