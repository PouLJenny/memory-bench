"""Complete-history baseline with a full-prompt character budget; never truncates."""

from importlib import import_module

from .base import MemoryMethod
from ..types import Evidence


class ContextTooLong(Exception):
    pass


class FullContextMethod(MemoryMethod):
    name = "fullctx"

    def __init__(self, config=None):
        self.config = {"max_context_tokens": 120000, "variant": "original", **(config or {})}
        if self.config["max_context_tokens"] < 0:
            raise ValueError("max_context_tokens must be nonnegative")
        self.histories = {}

    def ingest(self, history):
        self.histories[history.id] = history
        return {"history_id": history.id}

    def recall(self, question):
        prompts = import_module(f"memory_bench.prompts.{question.benchmark}")
        history = self.histories[question.history_id]
        evidence = Evidence(prompts.render_history(history, question.as_of), [
            {"source_ids": [m.id for m in session.messages], "timestamp": session.date}
            for session in history.sessions])
        kwargs = {"variant": self.config["variant"]} if question.benchmark == "beam" else {}
        prompt = prompts.answer_prompt(question.public(), evidence, **kwargs)
        estimate = len(prompt) / 4
        if estimate > self.config["max_context_tokens"]:
            raise ContextTooLong(f"Full prompt estimates {estimate} tokens; budget {self.config['max_context_tokens']}")
        return evidence

    def recall_session(self, question, session_id):
        """One session only (event summarization); the caller checks the budget of the prompt it builds."""
        from ..prompts.event_summary import render_session

        (session,) = [s for s in self.histories[question.history_id].sessions if s.id == session_id]
        return Evidence(render_session(session), [
            {"source_ids": [m.id for m in session.messages], "timestamp": session.date}])


def create(config=None):
    return FullContextMethod(config)


def environment_probe(config, deadline):
    from ..environment import NOT_APPLICABLE

    return {"availability": NOT_APPLICABLE, "software": [{"package": None, "module": __name__, "builtin": True}],
            "options": {"max_context_tokens": config.get("max_context_tokens", 120000),
                        "variant": config.get("variant", "original")}}
