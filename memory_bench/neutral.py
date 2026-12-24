"""History and question representations for the worker boundary."""

import hashlib
import json

from .types import History, Message, Question, Session


def history_key(history: History) -> str:
    data = history.to_dict()
    del data["id"]
    canon = json.dumps(data, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(f"{history.benchmark}\n{canon}".encode("utf-8")).hexdigest()[:16]


def neutral_history(history: History) -> dict:
    return {
        "key": history_key(history),
        "benchmark": history.benchmark,
        "sessions": [
            {
                "date": session.date,
                "messages": [
                    {"speaker": message.speaker, "role": message.role,
                     "content": message.content, "timestamp": message.timestamp}
                    for message in session.messages
                ],
            }
            for session in history.sessions
        ],
    }


def rebuild_history(nh: dict) -> History:
    key = nh["key"]
    sessions = []
    message_index = 0
    for session_index, data in enumerate(nh["sessions"]):
        session_id = f"s{session_index}"
        messages = []
        for message in data["messages"]:
            messages.append(Message(id=f"{key}-m{message_index}", session_id=session_id, **message))
            message_index += 1
        sessions.append(Session(id=session_id, date=data["date"], messages=messages))
    return History(id=key, benchmark=nh["benchmark"], sessions=sessions)


def rebuild_question(key, text, as_of, benchmark) -> Question:
    return Question(id=f"{key}-q", benchmark=benchmark, history_id=key, category="",
                    text=text, as_of=as_of, gold={}, reader_extra={})
