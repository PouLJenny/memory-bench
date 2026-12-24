"""LoCoMo event summarization prompts. All wording here is ours: the paper (arXiv 2402.17753, section 4.2 and
appendix C) publishes neither its prompts nor its in-context example. See docs/spec-es1-event-summary.md.

Nothing in the generation half may take reference data; the scoring half is used by the judge only.
"""

import re

from ..types import History

VERSION = "es1-2"  # part of the resume check and of the reference-fact cache key; bump when wording changes
NONE = "NONE"

# Invented for this repository; not taken from LoCoMo.
EXAMPLE = """Example (unrelated people, only to show what counts as significant):
DATE: 3:10 pm on 2 February, 2019
Ingrid said, "Morning! Traffic was awful. I finally signed the lease for my pottery studio last Friday."
Tobias said, "Congratulations! I had soup for lunch. Oh, and I failed my driving test, so I booked lessons."
Summary for Ingrid:
Ingrid signs the lease for a pottery studio.
Summary for Tobias:
Tobias fails his driving test and books driving lessons."""

GENERATE = """You summarize the significant life events of one person, using only the conversation material below.

Rules:
- Report events in the life of the person named in <person>, not of the other speaker.
- Only use what is said in conversations dated within <window>. Ignore material from any other date.
- Keep significant life events and leave out greetings, small talk and generic opinions.
- State temporal and causal connections between events when the conversation gives them.
- Write one event per line, in chronological order, as a complete sentence that names the person.
- No headings, bullets or comments. If there is no significant event, reply with exactly NONE.
{update}
{example}

<person>
{person}
</person>
<window>
{start} to {end}
</window>
<previous_summary>
{previous}
</previous_summary>
<conversation>
{conversation}
</conversation>

Summary for {person}:"""

UPDATE = """- <previous_summary> covers earlier conversations of the window. Return the complete updated summary: keep its
  events, correct or connect them where the new conversation requires it, and add the new events.
"""


def recall_question(person, date):
    return f"What significant events in {person}'s life were shared in the conversation on {date}?"


def render_session(session):
    """One session exactly as in the whole-conversation rendering, without its introductory sentence."""
    from .locomo import render_history

    text = render_history(History("", "locomo", [session]))
    return text[text.index("DATE: "):] if text else f"DATE: {session.date}\nCONVERSATION:\n"


def generation_prompt(person, window, segments, previous=None):
    """`segments` are evidence texts; `previous` is None for one-shot generation, else the lines so far."""
    return GENERATE.format(
        update=UPDATE if previous is not None else "", example=EXAMPLE, person=person,
        start=window["start"], end=window["end"], previous="\n".join(previous or []) or NONE,
        conversation="\n\n".join(segment.strip() for segment in segments))


def decode_summary(raw):
    if not raw.strip():
        raise ValueError("Empty summary reply")
    lines = [re.sub(r"^\s*(?:[-*•]\s+|\d+[.)]\s+)", "", line).strip() for line in raw.splitlines()]
    return [line for line in lines if line and line.strip(" .").upper() != NONE]


# ---------------------------------------------------------------- scoring (judge only)
SPLIT = """Break every numbered event into atomic facts.

Rules:
- An atomic fact is one short, self-contained sentence stating a single piece of information.
- Name the person or thing in every fact; resolve pronouns.
- Use only the event's own text. Do not add, infer or drop information.
- Keep a date or time inside the fact it belongs to; do not make a separate fact out of a date alone.
- Every event yields at least one fact.

Reply with JSON only: {{"items": [{{"id": 1, "facts": ["...", "..."]}}]}}, one item per event id.

<events>
{events}
</events>"""

MATCH = """Decide for every numbered claim whether the numbered source facts support it.

Rules:
- A claim is supported when the sources, taken together, state the same information about the same person.
  Different wording is fine. Related but different information is not support.
- Use only the sources, not your own knowledge.
- A date in square brackets is the date of the conversation, not necessarily of the event. A date present on one
  side only does not make a claim unsupported; contradictory dates do.
- For a supported claim, "evidence" lists the ids of the source facts that support it. Otherwise it is an empty list.

Reply with JSON only, one verdict per claim id:
{{"verdicts": [{{"id": 1, "supported": true, "evidence": [2]}}, {{"id": 2, "supported": false, "evidence": []}}]}}

<sources>
{sources}
</sources>
<claims>
{claims}
</claims>"""

CORRECTION = "Your reply could not be used: {error}. Reply again with the complete JSON object only."


def _numbered(lines):
    return "\n".join(f"{number}. {' '.join(line.split())}" for number, line in enumerate(lines, 1))


def split_prompt(events):
    return SPLIT.format(events=_numbered(events))


def match_prompt(claims, sources):
    return MATCH.format(claims=_numbered(claims), sources=_numbered(sources))
