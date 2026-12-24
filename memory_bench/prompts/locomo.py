"""LoCoMo single-question RAG and whole-conversation renderers.
Source: task_eval/gpt_utils.py::get_gpt_answers/get_input_context,
commit 3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376.
"""

from .._vendor.locomo_prompts import CONV_START_PROMPT, QA_PROMPT, QA_PROMPT_CAT_5, get_cat_5_answer


def answer_prompt(question, evidence):
    number = int(question.category.split("-", 1)[0])
    text = question.text
    if number == 2:
        text += ' Use DATE of CONVERSATION to answer with an approximate date.'
    elif number == 5:
        choices = question.reader_extra["choices"]
        text += " Select the correct answer: (a) {} (b) {}. ".format(choices["a"], choices["b"])
    template = QA_PROMPT_CAT_5 if number == 5 else QA_PROMPT
    return evidence.text + "\n\n" + template.format(text)


def render_history(history, as_of=None):
    speakers = list(dict.fromkeys(m.speaker for s in history.sessions for m in s.messages))
    if not speakers:
        return ""
    intro = CONV_START_PROMPT.format(speakers[0], speakers[1] if len(speakers) > 1 else speakers[0])
    query_conv = ''
    for session in history.sessions:
        query_conv += "\n\n"
        for message in reversed(session.messages):
            content = message.content
            if '\n and shared ' in content:
                turn = message.speaker + ' said, "' + content + '\n'
            else:
                turn = message.speaker + ' said, "' + content + '"\n\n'
            query_conv = turn + query_conv
        query_conv = 'DATE: ' + str(session.date) + '\nCONVERSATION:\n' + query_conv
    return intro + query_conv


def decode_answer(question, raw_answer):
    if question.category.startswith("5-"):
        return get_cat_5_answer(raw_answer, question.reader_extra["choices"])
    return raw_answer
