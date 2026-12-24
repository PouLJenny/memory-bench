"""BEAM reader and full history adapters.
Sources: src/prompts.py::answer_generation_for_rag;
src/answer_probing_questions/fullctx_runner.py::_render_context and
graphiti_runner.py::_batch_date, commit 3909f1eb97c2d2bf043d66f9d91b8b2f9a2c0b95.
"""

from .._vendor.beam_prompts import answer_generation_for_rag


def answer_prompt(question, evidence, variant="original"):
    template = answer_generation_for_rag
    if variant == "explain":
        template = "\n".join(
            "Provide the answer with a brief explanation citing the supplied context."
            if "without any explanation" in line else line for line in template.split("\n"))
    elif variant != "original":
        raise ValueError(f"Unsupported BEAM variant: {variant}")
    prefix, suffix = template.split("<context>", 1)
    return prefix + evidence.text + suffix.replace("<question>", question.text)


def render_history(history, as_of=None):
    current_date = next((s.date for s in history.sessions if s.date is not None), "2000-01-01")
    lines = []
    for session in history.sessions:
        current_date = session.date or current_date
        lines.append(f"Date: {current_date}")
        lines.extend(f"{m.role}: {m.content}" for m in session.messages)
    return "\n".join(lines)
