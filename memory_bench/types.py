"""Serializable records; gold is isolated at the question boundary."""

from copy import deepcopy
from dataclasses import asdict, dataclass, field


class Record:
    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        return cls(**deepcopy(data))


@dataclass
class Message(Record):
    id: str
    session_id: str
    speaker: str
    role: str
    content: str
    timestamp: str | None

    def __post_init__(self):
        if self.role not in {"user", "assistant"}:
            raise ValueError(f"Unsupported message role: {self.role}")


@dataclass
class Session(Record):
    id: str
    date: str | None
    messages: list[Message]

    @classmethod
    def from_dict(cls, data):
        return cls(data["id"], data["date"], [Message.from_dict(m) for m in data["messages"]])


@dataclass
class History(Record):
    id: str
    benchmark: str
    sessions: list[Session]

    @classmethod
    def from_dict(cls, data):
        return cls(data["id"], data["benchmark"], [Session.from_dict(s) for s in data["sessions"]])


@dataclass
class Question(Record):
    id: str
    benchmark: str
    history_id: str
    category: str
    text: str
    as_of: str | None
    gold: dict
    reader_extra: dict = field(default_factory=dict)

    def public(self):
        data = self.to_dict()
        data["gold"] = {}
        return type(self).from_dict(data)


@dataclass
class Evidence(Record):
    text: str
    items: list[dict]
