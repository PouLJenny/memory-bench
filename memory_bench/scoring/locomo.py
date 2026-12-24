"""Official task_eval/evaluation.py F1, commit 3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376.
LLM comparison: EverOS benchmarks/adapters/locomo.py prompts and
benchmarks/run.py::_judge_single label parsing, commit fd5f13582587d1a7816d69f9edca7e609286d955.
Category 5 excluded.
One verdict per question by default, where EverOS takes the majority of three independent ones: the judge runs at
temperature 0. `run --judge-votes 3` reproduces the EverOS way; prompts and label parsing are unchanged.
"""

from contextlib import redirect_stdout
import io
import json
import re

from .._vendor import locomo_metrics
from .._vendor.locomo_judge import JUDGE_SYSTEM_PROMPT, JUDGE_USER_PROMPT
from .common import JudgeRecorder, with_calls


def f1_score(prediction, ground_truth):
    return float(locomo_metrics.f1_score(prediction, ground_truth))


def score(question, answer):
    number = int(question.category.split("-", 1)[0])
    row = {**question.gold, "category": number, "prediction": answer}
    if number == 5:
        row.setdefault("answer", row.get("adversarial_answer"))
    with redirect_stdout(io.StringIO()):
        values, _, _ = locomo_metrics.eval_question_answering([row])
    return {"score": float(values[0]), "judge_calls": []}


def llm_judge(question, answer, judge, votes=1):
    if question.category.startswith("5-"):
        return None
    recorder = JudgeRecorder(judge)
    prompt = [{"role": "system", "content": JUDGE_SYSTEM_PROMPT},
              {"role": "user", "content": JUDGE_USER_PROMPT.format(
                  question=question.text, golden_answer=question.gold["answer"], generated_answer=answer)}]

    def vote():
        reply = recorder.invoke(prompt).content
        match = re.search(r"\{.*\}", reply, re.DOTALL)
        if not match:
            raise ValueError("Empty JSON from judge response")
        label = json.loads(match.group())["label"].strip().upper()
        if label not in {"CORRECT", "WRONG"}:
            raise ValueError(f"Unknown judge label: {label!r}")
        return label == "CORRECT"

    verdicts = [with_calls(recorder, vote) for _ in range(votes)]
    return {"score": float(sum(verdicts) * 2 > votes), "judge_calls": recorder.calls}
