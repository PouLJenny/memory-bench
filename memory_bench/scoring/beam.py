"""BEAM scoring wrapper; src/evaluation/compute_metrics.py::evaluate_* (vendored),
commit 3909f1eb97c2d2bf043d66f9d91b8b2f9a2c0b95. Primary is rubric average.
"""

import math

from .._vendor import beam_metrics
from .common import JudgeRecorder, with_calls


def score(question, answer, judge):
    recorder = JudgeRecorder(judge)
    evaluate = getattr(beam_metrics, "evaluate_" + question.category)
    result = with_calls(recorder, lambda: evaluate(question.gold["rubric"], answer, question.text, recorder))
    ordering = result.get("final_score")
    # Upstream Kendall tau is undefined for degenerate rankings. Preserve this
    # explicitly as null (strict JSON), rather than inventing a numeric score.
    if ordering is not None:
        ordering = float(ordering)
        if not math.isfinite(ordering):
            ordering = None
    value = float(result["llm_judge_score"])
    if not math.isfinite(value) or not 0 <= value <= 1:
        error = ValueError(f"Rubric average outside [0, 1]: {value}")
        error.judge_calls = recorder.calls
        raise error
    return {"score": value, "judge_calls": recorder.calls,
            "ordering_score": ordering}
