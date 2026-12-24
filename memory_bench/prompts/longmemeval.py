"""Direct/JSON/both-role branch of src/generation/run_generation.py::prepare_prompt,
commit 9e0b455f4ef0e2ab8f2e582289761153549043fc. No history truncation.
"""

import json

from .._vendor.longmemeval_prompts import ANSWER_TEMPLATE


def answer_prompt(question, evidence):
    return ANSWER_TEMPLATE.format(evidence.text, question.as_of, question.text)


def render_history(history, as_of=None):
    history_string = ""
    for i, session in enumerate(sorted(history.sessions, key=lambda s: s.date or "")):
        chunk_entry = [{"role": m.role, "content": m.content} for m in session.messages]
        sess_string = '\n' + json.dumps(chunk_entry)
        history_string += '\n### Session {}:\nSession Date: {}\nSession Content:\n{}\n'.format(i+1, session.date, sess_string)
    return history_string
