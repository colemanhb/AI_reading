"""The language-practice agent: conversation, English feedback, and mastery checks.

Its instructions are in practice_agent.md.

Role in the project: the SPEC's "Discussing" mode. While reading, every word
or grammar point the learner asks about is saved as a *study item* in the
per-language vocabulary database. In practice mode the learner chats with this
agent in the target language; the agent works those items into conversation,
gives brief English feedback on each message, and proposes *mastery checks*
for any study item the learner used. An independent reviewer
(``reviewer.verify_mastery``) must confirm each one before the item is marked
learned, so the chat model cannot grade its own conversation.

``ebook_reader.py`` calls ``practice_reply`` once per learner message.

Per-turn flow (``practice_reply``):

1. Build instructions = ``practice_agent.md`` + target language + study-item
   list + known grammar labels.
2. Call the chat model with strict JSON output (``PRACTICE_CHAT_OUTPUT_SCHEMA``).
3. Verify each proposed mastery check with the reviewer, in parallel.
4. Mark confirmed items learned; wrap the reply with confirmation / retry
   sentences.
5. Apply an optional ``defer`` (move an item to the end of the queue) and save
   any new mistakes the model found (``concepts_to_save``).
"""
from __future__ import annotations

import contextvars
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from vocabulary_database import VocabularyDatabase, database_path_for_language
from reviewer import verify_mastery
from openai_client import (CHAT_MODEL, StructuredOutputError, nullable_schema, salvage_string_field,
                           structured_format, structured_response_json)
from study import (CONCEPT_SAVE_ITEM_SCHEMA, active_language_concepts, grammar_labels_context,
                   save_concepts_from_output, vocabulary_in_message)


# Study items are named by ID: two items can share a word when they are
# different meanings of it.
STUDY_ITEM_REFERENCE_SCHEMA = {"type": "object", "properties": {
    "item_id": {"type": "integer"},
}, "required": ["item_id"], "additionalProperties": False}

# JSON Schema the chat model's reply must follow (strict structured output):
#   reply            -- the conversational message, in the target language
#   evaluation       -- short English feedback on the learner's message
#   mastery_checks   -- one entry per study item the learner used/explained,
#                       with a target-language "confirmation" (shown if the
#                       reviewer confirms) and "retry" (shown if it doesn't)
#   defer            -- {"item_id": N} to move an item to the end of the
#                       queue, or null
#   concepts_to_save -- new mistakes to add to the study list (same item shape
#                       the reader agent uses; defined in study.py)
# Strict mode requires every property to be listed in "required"; optional
# values are expressed as nullable instead.
PRACTICE_CHAT_OUTPUT_SCHEMA = {
    "type": "object", "properties": {
        "reply": {"type": "string"},
        "evaluation": {"type": "string"},
        "mastery_checks": {"type": "array", "items": {"type": "object", "properties": {
            "item_id": {"type": "integer"},
            "confirmation": {"type": "string"},
            "retry": {"type": "string"},
        }, "required": ["item_id", "confirmation", "retry"], "additionalProperties": False}},
        "defer": nullable_schema(STUDY_ITEM_REFERENCE_SCHEMA),
        "concepts_to_save": {"type": "array", "items": CONCEPT_SAVE_ITEM_SCHEMA},
    },
    "required": ["reply", "evaluation", "mastery_checks", "defer", "concepts_to_save"],
    "additionalProperties": False,
}

# Top-level keys the decoded output must have exactly (checked by
# openai_client.response_output_json).
OUTPUT_KEYS = {"reply", "evaluation", "mastery_checks", "defer", "concepts_to_save"}

# How many of the oldest active study items the agent sees in full each turn.
# Vocabulary found in the learner's message (across the whole list) is also
# shown in full, and the rest of the list is shown briefly, so the agent can
# recognize a use of any active item.
PRACTICE_STUDY_ITEM_LIMIT = 8

# Most other active items listed briefly, and most mastery checks per turn.
# (Both bound prompt size / reviewer calls if the study list grows large.)
PRACTICE_OTHER_ITEM_LIMIT = 200
MAX_MASTERY_CHECKS = 6


def _describe(entry: dict, brief: bool = False) -> str:
    """One study item as the practice agent sees it (``brief``: ID, name, and meaning only).

    Args:
        entry: A study item from ``study.active_language_concepts`` (keys used:
            ``id``, ``concept_type``, ``display``, ``concept``, ``meanings``,
            ``questions``, optional ``part_of_speech``).
        brief: If True, return only the short form used for the long tail of
            the study list.

    Returns:
        A single ``key=value; ...`` line, e.g.
        ``item_id=3; type=vocabulary; name='banco'; part of speech=noun;
        meaning to practice: 'bank (financial institution) ...'``.
    """
    details = f"item_id={entry['id']}; type={entry['concept_type']}; name={entry['display']!r}"
    if brief:
        # Only the first meaning, truncated to 80 chars, to keep the long list cheap.
        if entry["concept_type"] == "vocabulary" and entry["meanings"]:
            details += f"; meaning: {entry['meanings'][0][:80]!r}"
        return details
    if entry["concept_type"] == "vocabulary":
        details += f"; part of speech={entry.get('part_of_speech') or 'unknown'}"
        # When the display name (dictionary form) differs from what was first
        # saved (e.g. an inflected form), show both so the agent recognizes either.
        if entry["concept"].casefold() != entry["display"].casefold():
            details += f"; first saved as {entry['concept']!r}"
        # The specific sense(s) being studied matter: a correct use of a
        # different sense does not count (see practice_agent.md).
        if entry["meanings"]:
            details += "; meaning to practice: " + " | ".join(repr(m) for m in entry["meanings"][:3])
        elif entry["questions"]:
            # No saved meaning: give the learner's latest question so the
            # agent can infer which sense they were confused by.
            details += f"; meaning unknown, learner's last question: {entry['questions'][-1]['question'][:200]!r}"
    return details


def _study_items_context(language: str, question: str, active: list[dict]) -> tuple[str, dict[int, dict]]:
    """Describe the study items for this turn; return the text and the items the agent may check, by ID.

    Items are listed in three tiers so the prompt stays bounded:

    1. *focus* -- the oldest ``PRACTICE_STUDY_ITEM_LIMIT`` items, in full (the
       first is the current study focus the agent steers toward);
    2. *in_message* -- other vocabulary items whose word appears in the
       learner's message, in full;
    3. *others* -- up to ``PRACTICE_OTHER_ITEM_LIMIT`` remaining items, brief.

    Args:
        language: Target language.
        question: The learner's latest message.
        active: Active study items, oldest first.

    Returns:
        ``(text, checkable)``: instruction text to append, and a mapping from
        item ID to entry for every item listed (only these may be checked or
        deferred).
    """
    if not active:
        return "The learner has no active study items in this language right now.", {}
    focus = active[:PRACTICE_STUDY_ITEM_LIMIT]
    # ``listed`` tracks IDs already shown so no item appears in two tiers.
    listed = {entry["id"] for entry in focus}
    in_message = [entry for entry in vocabulary_in_message(language, question, active) if entry["id"] not in listed]
    listed |= {entry["id"] for entry in in_message}
    others = [entry for entry in active if entry["id"] not in listed][:PRACTICE_OTHER_ITEM_LIMIT]
    lines = ["The learner's active study items, oldest first (the first is the current study focus):"]
    lines += [f"- {_describe(entry)}" for entry in focus]
    if in_message:
        lines.append("Other study items whose word appears in the learner's latest message:")
        lines += [f"- {_describe(entry)}" for entry in in_message]
    if others:
        lines.append("Everything else the learner is studying (brief; a word may appear in another form):")
        lines += [f"- {_describe(entry, brief=True)}" for entry in others]
    checkable = {entry["id"]: entry for entry in focus + in_message + others}
    return "\n".join(lines), checkable


def _valid_checks(checks: object) -> list[dict]:
    """Validate the model's ``mastery_checks`` and drop duplicates.

    Args:
        checks: The raw ``mastery_checks`` value from the model output.

    Returns:
        At most ``MAX_MASTERY_CHECKS`` checks, keeping the first entry for
        each ``item_id`` in the model's order.

    Raises:
        RuntimeError: If the value is not a list of well-formed check objects.
    """
    # Every entry must have exactly the three schema keys with the right
    # types (bool is rejected explicitly because it is a subclass of int).
    if not isinstance(checks, list) or not all(
            isinstance(check, dict) and set(check) == {"item_id", "confirmation", "retry"}
            and isinstance(check["item_id"], int) and not isinstance(check["item_id"], bool)
            and isinstance(check["confirmation"], str) and isinstance(check["retry"], str)
            for check in checks):
        raise RuntimeError("The chat model returned invalid mastery checks.")
    # setdefault keeps the first check per item; dicts preserve insertion order.
    unique = {}
    for check in checks:
        unique.setdefault(check["item_id"], check)
    return list(unique.values())[:MAX_MASTERY_CHECKS]


def practice_reply(language: str, question: str, history: list[dict], api_key: str) -> dict:
    """Run one practice-chat turn and apply its study-database changes.

    The chat model replies, writes English feedback, and lists every active
    study item the learner tried to use or explain in this message. An
    independent reviewer call checks each one (in parallel); each confirmed
    item is marked learned right away (one demonstration is enough), with the
    message kept as evidence. The reply is the model's reply with a short
    confirmation for each confirmed item before it and a short invitation to
    try again for each item the reviewer judged not yet shown. The model can also defer
    an item or save new mistakes from the learner's message.

    Args:
        language: Target language (selects the vocabulary database).
        question: The learner's latest message.
        history: Prior chat turns as ``{"role": "user"|"assistant",
            "content": str}`` dicts, oldest first; malformed entries are ignored.
        api_key: OpenAI API key.

    Returns:
        A dict with:

        * ``answer`` -- the text to show (confirmations + reply + retries);
        * ``evaluation`` -- English feedback;
        * ``mastered`` -- ``[{"id", "concept_type", "concept"}]`` items just
          marked learned;
        * ``deferred`` -- ``{"concept_type", "concept"}`` or None;
        * ``saved`` -- ``[{"concept_type", "concept", "meaning",
          "reactivated"}]`` newly saved study items.

    Raises:
        RuntimeError: If the model's output is unusable and no reply can be
            salvaged, or the output is empty or malformed.

    Side effects:
        Calls the OpenAI API (chat model plus one reviewer call per check),
        writes to the language's vocabulary database, and logs to stderr.
    """
    # Load the agent's instructions; fall back to a minimal prompt so the chat
    # still works if the .md file is missing.
    instruction_path = Path(__file__).resolve().with_name("practice_agent.md")
    try:
        instructions = instruction_path.read_text(encoding="utf-8")
    except OSError:
        instructions = ("You are a friendly language conversation partner. Reply in the target language "
                        "and give brief feedback on the learner's message in English.")
    active = active_language_concepts(language)
    items_text, checkable = _study_items_context(language, question, active)
    instructions += f"\n\nTarget language: {language}\n" + items_text + grammar_labels_context(language)

    # Keep only the last 12 well-formed turns, each capped at 3000 characters,
    # to bound prompt size and cost.
    messages = []
    for item in history[-12:]:
        if isinstance(item, dict) and item.get("role") in {"user", "assistant"} and isinstance(item.get("content"), str):
            messages.append({"role": item["role"], "content": item["content"][:3000]})
    # Snapshot before adding the new message: the reviewer receives the
    # current message separately from the earlier context.
    prior_messages = list(messages)
    messages.append({"role": "user", "content": question[:3000]})
    # Responses API request: system-style "instructions", the chat as
    # "input", and strict JSON output via the "text.format" parameter.
    payload = {
        "model": CHAT_MODEL,
        "instructions": instructions,
        "input": messages,
        "text": structured_format("language_practice_response", PRACTICE_CHAT_OUTPUT_SCHEMA),
        "max_output_tokens": 2000,
    }
    try:
        output = structured_response_json(payload, api_key, OUTPUT_KEYS, action="practice: reply")
    except StructuredOutputError as exc:
        # Still unusable after a retry: show whatever reply came through and
        # skip this turn's study-list changes rather than failing the chat.
        print(f"Practice agent output unusable: {exc}", file=sys.stderr)
        reply = salvage_string_field(exc.text, "reply")
        if not reply:
            raise RuntimeError("The reply didn't come through properly. Please send your message again.") from exc
        return {"answer": reply,
                "evaluation": "Feedback isn't available for this message because the response was cut off.",
                "mastered": [], "deferred": None, "saved": []}
    answer = output["reply"].strip() if isinstance(output["reply"], str) else ""
    evaluation = output["evaluation"].strip() if isinstance(output["evaluation"], str) else ""
    if not answer:
        raise RuntimeError("The chat model returned an empty response.")
    checks = _valid_checks(output["mastery_checks"])
    defer = output["defer"]
    if defer is not None and (not isinstance(defer, dict) or set(defer) != {"item_id"}):
        raise RuntimeError("The chat model returned an invalid defer request.")

    # Keep only checks that name an item actually shown to the model this
    # turn; anything else is a hallucinated ID and is logged and ignored.
    known = []
    for check in checks:
        entry = checkable.get(check["item_id"])
        if entry is None:
            print(f"Practice agent named an unknown study item for a mastery check: {check['item_id']!r}",
                  file=sys.stderr)
        else:
            known.append((check, entry))

    def verify(pair):
        """Ask the independent reviewer about one (check, entry) pair.

        Returns ``(verified, detail, judged)`` from ``reviewer.verify_mastery``:
        whether mastery is confirmed, the reviewer's explanation or error, and
        whether the reviewer actually judged (False if it was unavailable).
        """
        check, entry = pair
        # Pass up to 3 saved meanings and the learner's last 3 questions so the
        # reviewer judges the specific sense being studied.
        return verify_mastery(
            language, entry["concept_type"], entry["display"], question, prior_messages,
            meanings=entry["meanings"][:3],
            learner_questions=[q["question"] for q in entry["questions"][-3:]])

    # Reviewer calls are independent network requests, so run them all at once
    # (one thread per check, at most MAX_MASTERY_CHECKS) to keep latency low.
    # pool.map preserves order, so verdicts line up with ``known``.
    verdicts = []
    if known:
        # Each worker runs in a copy of this thread's context, so its charges
        # are labeled with this practice message (see charges.charge_context).
        contexts = [contextvars.copy_context() for _ in known]
        with ThreadPoolExecutor(max_workers=len(known)) as pool:
            verdicts = list(pool.map(lambda context, pair: context.run(verify, pair), contexts, known))

    mastered, confirmations, retries = [], [], []
    for (check, entry), (verified, detail, judged) in zip(known, verdicts):
        if verified:
            # Store the learner's message as evidence of mastery.
            with VocabularyDatabase(database_path_for_language(language)) as database:
                database.mark_learned(entry["id"], evidence=question[:3000])
            mastered.append({"id": entry["id"], "concept_type": entry["concept_type"], "concept": entry["display"]})
            confirmations.append(check["confirmation"].strip())
        else:
            print(f"Reviewer did not confirm mastery of {entry['concept']!r}: {detail}", file=sys.stderr)
            if judged:  # no nudge when the reviewer was unavailable
                retries.append(check["retry"].strip())
    # Final message: confirmations first, then the reply, then retry nudges
    # (empty strings skipped).
    answer = " ".join(part for part in [*confirmations, answer, *retries] if part)

    # Apply a defer request only for a known item that was not just mastered
    # (deferring a learned item would be meaningless).
    deferred = None
    if defer is not None:
        entry = checkable.get(defer["item_id"]) if isinstance(defer["item_id"], int) else None
        if entry is not None and entry["id"] not in {item["id"] for item in mastered}:
            with VocabularyDatabase(database_path_for_language(language)) as database:
                database.defer_concept(entry["id"])
            deferred = {"concept_type": entry["concept_type"], "concept": entry["display"]}

    # Save new mistakes; the learner's message is stored as their context.
    saved = save_concepts_from_output(output["concepts_to_save"], language, question)
    return {"answer": answer, "evaluation": evaluation, "mastered": mastered, "deferred": deferred,
            "saved": [{"concept_type": item["concept_type"], "concept": item["concept"],
                       "meaning": item["meaning"], "reactivated": item["reactivated"]} for item in saved]}
