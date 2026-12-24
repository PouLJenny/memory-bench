"""Record every judge request, including failures; adapt the upstream .content API."""

from copy import deepcopy
from types import SimpleNamespace


class JudgeRecorder:
    def __init__(self, judge):
        self.judge = judge
        self.calls = []

    def invoke(self, prompt):
        call = {"prompt": deepcopy(prompt), "response": None}
        self.calls.append(call)
        try:
            response = self.judge.invoke(prompt)
            if not isinstance(response, str):
                raise TypeError("Judge response must be a string")
            call["response"] = response
            return SimpleNamespace(content=response)
        except Exception as error:
            call["error"] = str(error)
            error.judge_calls = self.calls
            raise


def with_calls(recorder, operation):
    try:
        return operation()
    except Exception as error:
        error.judge_calls = recorder.calls
        raise
