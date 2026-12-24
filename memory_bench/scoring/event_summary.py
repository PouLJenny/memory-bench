"""Event summary scoring: atomic-fact precision/recall/F1 after the paper's FactScore adaptation (arXiv 2402.17753,
section 4.2) and ROUGE-1/2/L. The only module that reads `event_summary`. See docs/spec-es1-event-summary.md.
"""

import json
from pathlib import Path

from .._vendor import rouge_score
from ..prompts import event_summary as prompts
from ..storage import atomic_json, digest

BATCH = 20
CORRECTIONS = 2
STEPS = ("reference_facts", "prediction_facts", "precision", "recall")


# ---------------------------------------------------------------- reference
def load_references(path):
    """{sample_id: event_summary or None}. Call only after every summary has been generated."""
    return {row["sample_id"]: row.get("event_summary") for row in json.loads(Path(path).read_text(encoding="utf-8"))}


def reference_events(references, unit):
    """The person's annotated events of the window's sessions, in session order, blanks removed."""
    sessions = references.get(unit.history_id)
    if not isinstance(sessions, dict):
        raise ValueError(f"No readable event_summary for {unit.history_id}")
    person, events = unit.reader_extra["person"], []
    for number in unit.reader_extra["window"]["sessions"]:
        entry = sessions.get(f"events_session_{number}")
        texts = entry.get(person) if isinstance(entry, dict) else None
        if not isinstance(texts, list) or not all(isinstance(text, str) for text in texts):
            raise ValueError(f"No readable event_summary for {unit.history_id}, session {number}, {person}")
        events += [{"text": text.strip(), "date": entry.get("date")} for text in texts if text.strip()]
    return events


# ---------------------------------------------------------------- ROUGE
def rouge(prediction, reference):
    """rouge 1.0.1 defaults (no stemming or lower-casing, distinct n-grams) over lines; None without a reference."""
    if not reference:
        return None
    if not prediction:
        return {name: {"r": 0.0, "p": 0.0, "f": 0.0} for name in ("rouge-1", "rouge-2", "rouge-l")}
    sides = []
    for lines in (prediction, reference):
        text = "\n".join(line if line.endswith(".") else line + "." for line in lines)
        # As Rouge.get_scores does: sentences end at full stops.
        sides.append([" ".join(part.split()) for part in text.split(".") if len(part) > 0])
    if not all(sides):
        return {name: {"r": 0.0, "p": 0.0, "f": 0.0} for name in ("rouge-1", "rouge-2", "rouge-l")}
    return {"rouge-1": rouge_score.rouge_n(*sides, 1), "rouge-2": rouge_score.rouge_n(*sides, 2),
            "rouge-l": rouge_score.rouge_l_summary_level(*sides)}


# ---------------------------------------------------------------- judge calls
def _parse(reply, field, count):
    start, end = reply.find("{"), reply.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object")
    data = json.loads(reply[start:end + 1])
    entries = data.get(field)
    if not isinstance(entries, list) or not all(isinstance(entry, dict) for entry in entries):
        raise ValueError(f"'{field}' must be a list of objects")
    ids = [entry.get("id") for entry in entries]
    if any(type(i) is not int for i in ids) or sorted(ids) != list(range(1, count + 1)):
        raise ValueError(f"'{field}' must contain every id from 1 to {count} exactly once")
    return sorted(entries, key=lambda entry: entry["id"])


def _parse_facts(reply, count):
    result = []
    for entry in _parse(reply, "items", count):
        facts = entry.get("facts")
        if not isinstance(facts, list) or not facts or not all(isinstance(f, str) and f.strip() for f in facts):
            raise ValueError(f"item {entry['id']} needs at least one non-empty fact")
        result.append([" ".join(fact.split()) for fact in facts])
    return result


def _parse_verdicts(reply, count, sources):
    result = []
    for entry in _parse(reply, "verdicts", count):
        supported, evidence = entry.get("supported"), entry.get("evidence")
        if type(supported) is not bool:
            raise ValueError(f"verdict {entry['id']} needs a boolean 'supported'")
        if supported and (not isinstance(evidence, list) or not evidence
                          or any(type(i) is not int or not 1 <= i <= sources for i in evidence)):
            raise ValueError(f"verdict {entry['id']} needs the ids of existing source facts")
        if not supported and evidence != []:
            raise ValueError(f"verdict {entry['id']} is not supported, so its 'evidence' must be an empty list")
        result.append({"supported": supported, "evidence": evidence})
    return result


def _ask(recorder, prompt, parse):
    """Ask, and ask again at most CORRECTIONS times when the reply has the wrong form. API errors propagate."""
    messages = [{"role": "user", "content": prompt}]
    for attempt in range(CORRECTIONS + 1):
        reply = recorder.invoke(messages).content
        try:
            return parse(reply)
        except (ValueError, TypeError, AttributeError) as error:
            if attempt == CORRECTIONS:
                raise ValueError(f"Invalid judge reply after {attempt + 1} attempts: {error}") from error
            messages = [messages[0], {"role": "assistant", "content": reply},
                        {"role": "user", "content": prompts.CORRECTION.format(error=error)}]


def _batches(items):
    return [items[i:i + BATCH] for i in range(0, len(items), BATCH)]


def split_facts(recorder, events, done, save):
    """Atomic facts of `events` ({"text", "date"}); exact repeats (same date and wording) are kept once.

    `done` holds the checked replies of finished batches; it is extended, and `save` called, after every batch.
    Repeats are removed over all batches at the end, so a resumed split equals an uninterrupted one."""
    for batch in _batches(events)[len(done):]:
        texts = [event["text"] for event in batch]
        done.append(_ask(recorder, prompts.split_prompt(texts), lambda reply, n=len(texts): _parse_facts(reply, n)))
        save()
    facts, seen = [], set()
    for event, values in zip(events, (values for batch in done for values in batch), strict=True):
        for text in values:
            key = (event["date"], text.rstrip(".").casefold())
            if key not in seen:
                seen.add(key)
                facts.append({"text": text, "date": event["date"]})
    return facts


def _line(fact):
    return f"[{fact['date']}] {fact['text']}" if fact["date"] else fact["text"]


def match_facts(recorder, claims, sources, done, save):
    """One verdict per claim, each batch against all sources. Without sources nothing is supported, and nothing is
    asked. `done` and `save` as in split_facts."""
    if not sources:
        return [{"supported": False, "evidence": []} for _ in claims]
    lines = [_line(fact) for fact in sources]
    for batch in _batches(claims)[len(done):]:
        done.append(_ask(recorder, prompts.match_prompt([_line(fact) for fact in batch], lines),
                         lambda reply, n=len(batch): _parse_verdicts(reply, n, len(lines))))
        save()
    return [verdict for batch in done for verdict in batch]


def _valid_facts(value):
    return isinstance(value, list) and all(
        isinstance(f, dict) and isinstance(f.get("text"), str) and "date" in f for f in value)


def reference_facts(recorder, events, cache_dir, judge_identity, done, save):
    """Split the reference once per judge, prompt version and event list, so that methods share the denominator."""
    key = digest([judge_identity, prompts.VERSION, BATCH, events])
    path = Path(cache_dir).expanduser() / "event_summary" / "reference_facts" / f"{key}.json"
    try:
        cached = json.loads(path.read_text(encoding="utf-8"))["facts"]
        if _valid_facts(cached):
            return cached
    except (OSError, ValueError, KeyError, TypeError):
        pass
    facts = split_facts(recorder, events, done, save)
    if events:
        atomic_json(path, {"facts": facts})
    return facts


def run_step(name, steps, recorder, prediction, events, cache_dir, judge_identity, done, save):
    if name == "reference_facts":
        return reference_facts(recorder, events, cache_dir, judge_identity, done, save)
    if name == "prediction_facts":
        return split_facts(recorder, [{"text": line, "date": None} for line in prediction], done, save)
    sides = (steps["prediction_facts"], steps["reference_facts"])
    return match_facts(recorder, *(sides if name == "precision" else reversed(sides)), done, save)


# ---------------------------------------------------------------- numbers
def prf(supported, predicted, covered, referenced):
    """Precision or recall without a denominator is None. F1 is None only when both sides are empty."""
    precision = supported / predicted if predicted else None
    recall = covered / referenced if referenced else None
    if precision is None and recall is None:
        f1 = None
    elif not precision or not recall:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


def result(steps):
    supported = sum(v["supported"] for v in steps["precision"])
    covered = sum(v["supported"] for v in steps["recall"])
    counts = {"prediction_facts": len(steps["prediction_facts"]), "supported": supported,
              "reference_facts": len(steps["reference_facts"]), "covered": covered}
    scores = prf(supported, counts["prediction_facts"], covered, counts["reference_facts"])
    return {"score": scores["f1"], **scores, "counts": counts}


ZERO = {"score": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "counts": None}


def _mean(values):
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def aggregate(rows):
    """Macro (mean over units, the main score), micro (pooled fact counts) and ROUGE over judgement rows.

    Failed units are zeros in the macro scores. They have no trustworthy counts, so the pooled scores leave them
    out and say so in `complete`. Skipped units are in neither."""
    scored = [row for row in rows if row.get("primary") is not None]
    macro = {name: _mean(row["primary"][name] for row in scored) for name in ("precision", "recall", "f1")}
    macro.update({f"n_{name}": sum(row["primary"][name] is not None for row in scored)
                  for name in ("precision", "recall", "f1")})
    counted = [row["primary"]["counts"] for row in scored if row["primary"]["counts"] is not None]
    totals = {name: sum(c[name] for c in counted)
              for name in ("prediction_facts", "supported", "reference_facts", "covered")}
    micro = {**prf(totals["supported"], totals["prediction_facts"], totals["covered"], totals["reference_facts"]),
             **totals, "units": len(counted), "complete": len(counted) == len(rows)}
    overlaps = [row["rouge"] for row in scored if row.get("rouge") is not None]
    return {"macro": macro, "micro": micro}, {
        **{name: {s: _mean(o[name][s] for o in overlaps) for s in "fpr"} for name in ("rouge-1", "rouge-2", "rouge-l")},
        "n": len(overlaps)}
