"""Offline replay of stored BEAM event-ordering judge replies.

The computation is the vendored evaluate_event_ordering (BEAM commit
3909f1eb97c2d2bf043d66f9d91b8b2f9a2c0b95, see _vendor/licenses/BEAM-LICENSE.txt);
this module only feeds it the recorded replies and checks them against the stored scores.
The official report aggregates tau_norm (src/evaluation/report_results.py).

`checked` lists what was verified: "prompts" (every replayed prompt equals the stored one),
"call_count" (all stored calls used, none missing), "final_score" (against ordering_score;
for an undefined ranking, that it was stored as null) and "rubric_mean" (against score).
It is empty unless all passed. Known limit: stored replies edited so that the prompts, call
count, final_score and rubric mean stay the same are not detected, and tau_norm, f1,
precision and recall are not stored, so they are not checked separately.
"""

import math
from types import SimpleNamespace

from .._vendor import beam_metrics


_NUMBERS = ("tau_norm", "f1", "final_score", "precision", "recall", "rubric_mean")
_CHECKS = ("prompts", "call_count", "final_score", "rubric_mean")


class _PromptMismatch(Exception):
    pass


class _Replay:
    """Returns recorded replies in call order, only for byte-identical prompts."""

    def __init__(self, calls):
        self.calls = calls
        self.used = 0

    def invoke(self, prompt):
        if self.used >= len(self.calls) or self.calls[self.used].get("prompt") != prompt:
            raise _PromptMismatch
        self.used += 1
        return SimpleNamespace(content=self.calls[self.used - 1]["response"])


def _result(status, reason, checked=(), **values):
    return {"status": status, "reason": reason, **{name: values.get(name) for name in _NUMBERS},
            "checked": list(checked)}


def _same(stored, value):
    return isinstance(stored, (int, float)) and math.isclose(stored, value, rel_tol=0, abs_tol=1e-9)


def replay_ordering(rubric, answer, stored):
    """stored: the primary or native dict of an event_ordering row in judgements.jsonl."""
    if not rubric:
        return _result("not_applicable", "empty_rubric")
    stored = stored or {}
    calls = stored.get("judge_calls")
    if not calls:
        return _result("not_collected", "no_judge_calls")
    if "error" in stored or any("error" in call or not isinstance(call.get("response"), str) for call in calls):
        return _result("not_collected", "judge_failed")
    judge = _Replay(calls)
    try:
        replayed = beam_metrics.evaluate_event_ordering(rubric, answer, "", judge)
        if judge.used != len(calls):
            raise _PromptMismatch
        values = {name: float(replayed[name]) for name in ("tau_norm", "f1", "final_score", "precision", "recall")}
        values["rubric_mean"] = float(replayed["llm_judge_score"])
    except _PromptMismatch:
        return _result("not_collected", "prompt_mismatch")
    except (ValueError, KeyError, TypeError):
        return _result("not_collected", "response_unparsed")

    defined = math.isfinite(values["final_score"])
    # The scorer stores an undefined (non-finite) ordering score as null.
    ordering_matches = "ordering_score" in stored and (
        _same(stored["ordering_score"], values["final_score"]) if defined else stored["ordering_score"] is None)
    if not ordering_matches or not _same(stored.get("score"), values["rubric_mean"]):
        return _result("not_collected", "score_mismatch")
    if not defined:
        values.update(tau_norm=None, final_score=None)
        return _result("not_applicable", "ranking_undefined", _CHECKS, **values)
    return _result("ok", None, _CHECKS, **values)
