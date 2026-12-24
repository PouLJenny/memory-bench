"""LoCoMo adapter. Caption/choices from task_eval/gpt_utils.py::get_input_context,
get_gpt_answers at commit 3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376.
Caption suffix preserves the exact whole-conversation rendering.
"""

import json
from pathlib import Path
import random
import re

from ..types import History, Message, Question, Session

CATEGORY_NAMES = {1: "multi_hop", 2: "temporal", 3: "open_domain", 4: "single_hop", 5: "adversarial"}


def load(path):
    histories, questions = [], []
    for row in json.loads(Path(path).read_text(encoding="utf-8")):
        hid = row["sample_id"]
        conv = row["conversation"]
        keys = sorted((k for k in conv if re.fullmatch(r"session_\d+", k)), key=lambda k: int(k.split("_")[1]))
        speakers = {}
        sessions = []
        for key in keys:
            date = conv.get(key + "_date_time")
            sid = f"{hid}-{key}"
            messages = []
            for m in conv[key]:
                speaker = m["speaker"]
                if speaker not in speakers:
                    speakers[speaker] = "user" if not speakers else "assistant"
                content = m["text"]
                if "blip_caption" in m:
                    # The renderer wraps content in quotes. This suffix moves the
                    # closing quote before the caption, as get_input_context does.
                    content += '"\n and shared %s.' % m["blip_caption"]
                messages.append(Message(m["dia_id"], sid, speaker, speakers[speaker], content, date))
            sessions.append(Session(sid, date, messages))
        histories.append(History(hid, "locomo", sessions))
        for index, qa in enumerate(row["qa"]):
            number = int(qa["category"])
            qid = f"locomo-{hid}-{index}"
            extra = {}
            if number == 5:
                distractor = qa.get("adversarial_answer", qa.get("answer"))
                if distractor is None:
                    raise ValueError(f"Missing adversarial option: {qid}")
                absent = "Not mentioned in the conversation"
                if random.Random(f"42:{qid}").random() < 0.5:
                    extra["choices"] = {"a": absent, "b": distractor}
                else:
                    extra["choices"] = {"b": absent, "a": distractor}
            questions.append(Question(qid, "locomo", hid, f"{number}-{CATEGORY_NAMES[number]}",
                                      qa["question"], None, dict(qa), extra))
    return histories, questions
