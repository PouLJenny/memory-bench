"""BEAM data adapter. Date rules: graphiti_runner.py::_batch_date,
commit 3909f1eb97c2d2bf043d66f9d91b8b2f9a2c0b95.
"""

import json
from pathlib import Path

from .._vendor.beam_history import _batch_date, _iter_batches
from ..types import History, Message, Question, Session


def data_files(path, size="100K", chats=None):
    directory = Path(path) / size
    names = chats if chats is not None else sorted(
        (p.name for p in directory.iterdir() if p.is_dir() and p.name.isdigit()), key=int)
    files = []
    for name in names:
        unit = directory / str(name)
        chat = unit / "chat_trunecated.json"
        files.extend([chat if chat.is_file() else unit / "chat.json",
                      unit / "probing_questions/probing_questions.json"])
    return files


def load(path, size="100K", chats=None):
    histories, questions = [], []
    files = data_files(path, size, chats)
    for chat_path, qa_path in zip(files[::2], files[1::2]):
        name = chat_path.parent.name
        hid = f"beam-{size}-{name}"
        raw = json.loads(chat_path.read_text(encoding="utf-8"))
        sessions = []
        for plan, batch_no, batch in _iter_batches(raw, size):
            sid = f"{hid}-p{plan}-b{batch_no}"
            date = _batch_date(batch)
            date = date.strftime("%Y-%m-%d") if date else None
            messages = []
            for turn in batch["turns"]:
                for m in turn:
                    messages.append(Message(f"{sid}-m{len(messages)}", sid, m["role"],
                                            m["role"], m["content"], date))
            sessions.append(Session(sid, date, messages))
        histories.append(History(hid, "beam", sessions))
        for category, rows in json.loads(qa_path.read_text(encoding="utf-8")).items():
            for i, row in enumerate(rows):
                questions.append(Question(f"{hid}-{category}-{i}", "beam", hid, category,
                                          row["question"], row.get("question_date"), dict(row), {}))
    return histories, questions
