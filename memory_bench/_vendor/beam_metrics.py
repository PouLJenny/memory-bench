"""Vendored from src/evaluation/compute_metrics.py at 3909f1eb97c2d2bf043d66f9d91b8b2f9a2c0b95.
Symbols: llm_equivalence, align_with_llm, event_ordering_score, parse_json_response, evaluate_abstention, evaluate_contradiction_resolution, evaluate_event_ordering, evaluate_information_extraction, evaluate_instruction_following, evaluate_knowledge_update, evaluate_multi_session_reasoning, evaluate_preference_following, evaluate_summarization, evaluate_temporal_reasoning. Pure functions and literal strings retained verbatim.
"""
import re
import json
from typing import List, Tuple
from scipy.stats import kendalltau
from json_repair import repair_json
from .beam_prompts import unified_llm_judge_base_prompt

def llm_equivalence(first_paragraph: str,
                    second_paragraph: str,
                    llm) -> bool:

    system_msg = {
        "role": "system",
        "content": """
            You are a binary classifier.
            If the TWO snippets describe the SAME event/fact, reply **YES**
            Otherwise reply **NO**. No extra words.
            DO NOT provide any exaplanation.
        """
    }
    user_msg = {
        "role": "user",
        "content": f"""First snippet: {first_paragraph} \n
                       Second snippet: {second_paragraph}
                    """
    }

    messages = [system_msg, user_msg]
    response = llm.invoke(messages).content.lower()

    if "yes" in response:
        result = True
    else:
        result = False

    return result


def align_with_llm(reference: List[str],
        system: List[str],
        llm) -> Tuple[List[str], List[str]]:

    used = set()
    system_out = []

    for s in system:
        matched_index = None
        for index, r in enumerate(reference):
            if index in used:
                continue

            if llm_equivalence(first_paragraph=r,
                               second_paragraph=s,
                               llm=llm):

                matched_index = index
                break

        if matched_index is not None:
            system_out.append(reference[matched_index])
            used.add(matched_index)
        else:
            system_out.append(s)

    return reference, system_out


def event_ordering_score(reference_list: List[str],
                         system_list: List[str],
                         align_type: str,
                         llm,
                         thr: float = 0.65) -> dict:

    # -------- Canonicalise system list semantically --------
    if align_type == "semantic":
        reference_canon, system_canon = semantic_align(reference=reference_list,
                                                       system=system_list,
                                                       thr=thr)
    elif align_type == "llm":
        reference_canon, system_canon = align_with_llm(reference=reference_list,
                                                       system=system_list,
                                                       llm=llm)

    tp = len(set(reference_canon) & set(system_canon))
    fp = len([x for x in system_canon if x not in reference_canon])
    fn = len([x for x in reference_canon if x not in system_canon])

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2*precision*recall/(precision+recall) if precision+recall else 0

    union = list(dict.fromkeys(reference_canon + system_canon))
    tie_rank = len(union) + 1

    def to_rank(seq):
        r = {item: i+1 for i, item in enumerate(seq)}
        return [r.get(u, tie_rank) for u in union]

    tau_b, p_value = kendalltau(to_rank(reference_canon),
                                to_rank(system_canon),
                                variant="b", method="auto")
    tau_b_norm = (tau_b + 1) / 2 if tau_b is not None else 0

    final_score = tau_b_norm * f1
    return dict(precision=precision, recall=recall, f1=f1,
                tau_norm=tau_b_norm, final_score=final_score)


def parse_json_response(response: str):
    response = response.strip()

    if response.startswith("```"):
        match = re.search(
            r"```(?:json)?\s*(\[.*\]|\{.*\})\s*```", response, re.DOTALL)
        if match:
            response = match.group(1).strip()

    try:
        return json.loads(response)
    except json.JSONDecodeError:
        pass

    match = re.search(r'(\{.*?\}|\[.*?\])', response, re.DOTALL)
    if match:
        json_part = match.group(1)
        try:
            return json.loads(json_part)
        except Exception as e:
            raise ValueError(
                f"Found possible JSON but failed to parse it: {e}")

    raise ValueError("No valid JSON found in response.")


def evaluate_abstention(rubric: list,
                        llm_response: str,
                        probing_question: str,
                        model):

    llm_judge_responses = []
    score = 0
    for item in rubric:
        prompt = unified_llm_judge_base_prompt.\
            replace("<rubric_item>", item).\
            replace("<llm_response>", llm_response)

        response = model.invoke(prompt).content.strip()
        try:
            response = parse_json_response(response=response)
        except:
            response = json.loads(repair_json(response))

        score += float(response['score'])
        llm_judge_responses.append(response)

    llm_judge_score = score / len(rubric)

    return dict(
        llm_judge_score=llm_judge_score,
        llm_judge_responses=llm_judge_responses
    )


def evaluate_contradiction_resolution(rubric: list,
                                      llm_response: str,
                                      probing_question: str,
                                      model):
    llm_judge_responses = []
    score = 0
    for item in rubric:
        prompt = unified_llm_judge_base_prompt.\
            replace("<rubric_item>", item).\
            replace("<llm_response>", llm_response)

        response = model.invoke(prompt).content.strip()
        try:
            response = parse_json_response(response=response)
        except:
            response = json.loads(repair_json(response))

        score += float(response['score'])
        llm_judge_responses.append(response)

    llm_judge_score = score / len(rubric)

    return dict(
        llm_judge_score=llm_judge_score,
        llm_judge_responses=llm_judge_responses
    )


def evaluate_event_ordering(rubric: list,
                            llm_response: str,
                            probing_question: str,
                            model):

    # system_list = extract_facts(paragraph=llm_response,
    #                             question=probing_question,
    #                             model=model)

    system_list = llm_response.split("\n")

    score = event_ordering_score(reference_list=rubric,
                                 system_list=system_list,
                                 align_type="llm",
                                 llm=model)

    llm_judge_responses = []
    llm_judge_score = 0
    for item in rubric:
        prompt = unified_llm_judge_base_prompt.\
            replace("<rubric_item>", item).\
            replace("<llm_response>", llm_response)

        response = model.invoke(prompt).content.strip()
        try:
            response = parse_json_response(response=response)
        except:
            response = json.loads(repair_json(response))

        llm_judge_score += float(response['score'])
        llm_judge_responses.append(response)

    llm_judge_score = llm_judge_score / len(rubric)

    score["llm_judge_score"] = llm_judge_score
    score["llm_judge_responses"] = llm_judge_responses

    return score


def evaluate_information_extraction(rubric: list,
                                    llm_response: str,
                                    probing_question: str,
                                    model):

    llm_judge_responses = []
    score = 0
    for item in rubric:
        prompt = unified_llm_judge_base_prompt.\
            replace("<rubric_item>", item).\
            replace("<llm_response>", llm_response)

        response = model.invoke(prompt).content.strip()
        try:
            response = parse_json_response(response=response)
        except:
            response = json.loads(repair_json(response))

        score += float(response['score'])
        llm_judge_responses.append(response)

    llm_judge_score = score / len(rubric)

    return dict(
        llm_judge_score=llm_judge_score,
        llm_judge_responses=llm_judge_responses
    )


def evaluate_instruction_following(rubric: list,
                                   llm_response: str,
                                   probing_question: str,
                                   model):
    
    llm_judge_responses = []
    score = 0
    for item in rubric:
        prompt = unified_llm_judge_base_prompt.\
            replace("<rubric_item>", item).\
            replace("<llm_response>", llm_response)

        response = model.invoke(prompt).content.strip()
        try:
            response = parse_json_response(response=response)
        except:
            response = json.loads(repair_json(response))

        score += float(response['score'])
        llm_judge_responses.append(response)

    llm_judge_score = score / len(rubric)

    return dict(
        llm_judge_score=llm_judge_score,
        llm_judge_responses=llm_judge_responses
    )


def evaluate_knowledge_update(rubric: list,
                              llm_response: str,
                              probing_question: str,
                              model):
    
    llm_judge_responses = []
    score = 0
    for item in rubric:
        prompt = unified_llm_judge_base_prompt.\
            replace("<rubric_item>", item).\
            replace("<llm_response>", llm_response)

        response = model.invoke(prompt).content.strip()
        try:
            response = parse_json_response(response=response)
        except:
            response = json.loads(repair_json(response))

        score += float(response['score'])
        llm_judge_responses.append(response)

    llm_judge_score = score / len(rubric)

    return dict(
        llm_judge_score=llm_judge_score,
        llm_judge_responses=llm_judge_responses
    )


def evaluate_multi_session_reasoning(rubric: list,
                                     llm_response: str,
                                     probing_question: str,
                                     model):

    llm_judge_responses = []
    score = 0
    for item in rubric:
        prompt = unified_llm_judge_base_prompt.\
            replace("<rubric_item>", item).\
            replace("<llm_response>", llm_response)

        response = model.invoke(prompt).content.strip()
        try:
            response = parse_json_response(response=response)
        except:
            response = json.loads(repair_json(response))

        score += float(response['score'])
        llm_judge_responses.append(response)

    llm_judge_score = score / len(rubric)

    return dict(
        llm_judge_score=llm_judge_score,
        llm_judge_responses=llm_judge_responses
    )


def evaluate_preference_following(rubric: list,
                                  llm_response: str,
                                  probing_question: str,
                                  model):
    
    llm_judge_responses = []
    score = 0
    for item in rubric:
        prompt = unified_llm_judge_base_prompt.\
            replace("<rubric_item>", item).\
            replace("<llm_response>", llm_response)

        response = model.invoke(prompt).content.strip()
        try:
            response = parse_json_response(response=response)
        except:
            response = json.loads(repair_json(response))

        score += float(response['score'])
        llm_judge_responses.append(response)

    llm_judge_score = score / len(rubric)

    return dict(
        llm_judge_score=llm_judge_score,
        llm_judge_responses=llm_judge_responses
    )


def evaluate_summarization(rubric: list,
                           llm_response: str,
                           probing_question: str,
                           model):
    
    llm_judge_responses = []
    score = 0
    for item in rubric:
        prompt = unified_llm_judge_base_prompt.\
            replace("<rubric_item>", item).\
            replace("<llm_response>", llm_response)

        response = model.invoke(prompt).content.strip()
        try:
            response = parse_json_response(response=response)
        except:
            response = json.loads(repair_json(response))

        score += float(response['score'])
        llm_judge_responses.append(response)

    llm_judge_score = score / len(rubric)

    return dict(
        llm_judge_score=llm_judge_score,
        llm_judge_responses=llm_judge_responses
    )


def evaluate_temporal_reasoning(rubric: list,
                                llm_response: str,
                                probing_question: str,
                                model):

    llm_judge_responses = []
    score = 0
    for item in rubric:
        prompt = unified_llm_judge_base_prompt.\
            replace("<rubric_item>", item).\
            replace("<llm_response>", llm_response)

        response = model.invoke(prompt).content.strip()
        try:
            response = parse_json_response(response=response)
        except:
            response = json.loads(repair_json(response))

        score += float(response['score'])
        llm_judge_responses.append(response)

    llm_judge_score = score / len(rubric)

    return dict(
        llm_judge_score=llm_judge_score,
        llm_judge_responses=llm_judge_responses
    )
