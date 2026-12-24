"""Dependency-free message-level BM25 with stable ties and no score filtering."""

from collections import Counter
import math
import re

from .base import MemoryMethod
from ..types import Evidence


def _tokens(text):
    return re.findall(r"\w+", text.lower())


class BM25Method(MemoryMethod):
    name = "bm25"

    def __init__(self, config=None):
        self.config = {"top_k": 10, **(config or {})}
        if not isinstance(self.config["top_k"], int) or self.config["top_k"] < 0:
            raise ValueError("top_k must be a nonnegative integer")
        self.histories = {}

    def ingest(self, history):
        chunks = []
        for session in history.sessions:
            for message in session.messages:
                date = message.timestamp or session.date
                text = f"{date + ' ' if date else ''}{message.speaker}: {message.content}"
                chunks.append((text, message.id, date, Counter(_tokens(text))))
        frequencies = Counter()
        for _, _, _, counts in chunks:
            frequencies.update(counts.keys())
        average = sum(sum(c.values()) for _, _, _, c in chunks) / len(chunks) if chunks else 0
        self.histories[history.id] = (chunks, frequencies, average)
        return {"history_id": history.id, "messages": len(chunks)}

    def recall(self, question):
        chunks, frequencies, average = self.histories[question.history_id]
        n = len(chunks)
        scored = []
        for index, (text, mid, date, counts) in enumerate(chunks):
            value = 0.0
            length = sum(counts.values())
            for token in _tokens(question.text):
                tf = counts[token]
                if tf:
                    df = frequencies[token]
                    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
                    value += idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * length / (average or 1)))
            scored.append((value, index, text, mid, date))
        selected = sorted(scored, key=lambda item: (-item[0], item[1]))[:self.config["top_k"]]
        return Evidence("\n".join(item[2] for item in selected), [
            {"source_ids": [mid], "timestamp": date, "score": value}
            for value, _, _, mid, date in selected])


def create(config=None):
    return BM25Method(config)


def environment_probe(config, deadline):
    from ..environment import NOT_APPLICABLE

    return {"availability": NOT_APPLICABLE, "software": [{"package": None, "module": __name__, "builtin": True}],
            "options": {"top_k": config.get("top_k", 10)}}
