"""Vendored from src/answer_probing_questions/graphiti_runner.py at 3909f1eb97c2d2bf043d66f9d91b8b2f9a2c0b95.
Symbols: _iter_batches, _batch_date. Pure functions and literal strings retained verbatim.
"""
from datetime import datetime, timezone

def _iter_batches(chat, chat_size):
    """Yield ``(plan_number or None, batch_number, batch)`` in conversation order."""
    plans = (next(iter(plan.values())) for plan in chat) if chat_size == "10M" else (chat,)
    for plan_number, batches in enumerate(plans, start=1):
        for batch_number, batch in enumerate(batches, start=1):
            yield (plan_number if chat_size == "10M" else None), batch_number, batch


def _batch_date(batch):
    """UTC midnight of the batch's first user message ``time_anchor``; None if unusable."""
    for turn in batch["turns"]:
        for message in turn:
            if message.get("role") == "user":
                anchor = message.get("time_anchor")
                if not isinstance(anchor, str):
                    return None
                try:
                    return datetime.strptime(anchor.strip(), "%B-%d-%Y").replace(tzinfo=timezone.utc)
                except ValueError:
                    return None
    return None
