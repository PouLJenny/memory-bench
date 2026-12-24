"""Official get_anscheck_prompt and lowercase 'yes' parsing, from
src/evaluation/evaluate_qa.py, commit 9e0b455f4ef0e2ab8f2e582289761153549043fc.
"""

from .._vendor.longmemeval_metrics import get_anscheck_prompt
from .common import JudgeRecorder


def score(question, answer, judge):
    recorder = JudgeRecorder(judge)
    prompt = get_anscheck_prompt(question.category, question.text, question.gold["answer"], answer,
                                 abstention="_abs" in question.id)
    reply = recorder.invoke(prompt).content
    return {"score": float("yes" in reply.lower()), "judge_calls": recorder.calls}
