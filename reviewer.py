"""Independent review calls made with the OpenAI API: mastery checks and part-of-speech labels.

The mastery reviewer is a separate model call from the practice agent, which
only nominates items, so the conversation partner never grades itself.

How this fits into the project:

* ``practice_agent.py`` calls :func:`verify_mastery` when the practice agent
  flags that a learner's message attempts one of their study items. Only a
  ``True`` verdict from this reviewer moves the item to the learned table
  (see SPEC.md: "the item is marked mastered only if the reviewer confirms
  it").
* ``study.py`` calls :func:`identify_part_of_speech` as a fallback when a
  vocabulary item is saved in a language that has no installed spaCy model
  (``standard_forms.spacy_part_of_speech`` returned None).

Both calls use the OpenAI Responses API with strict JSON-schema structured
output, so the model's answer is machine-checkable. Both fail safe: a
failed mastery review never marks an item learned, and a failed
part-of-speech classification yields ``"unknown"``.
"""
from __future__ import annotations

import json
import os
import sys

from openai_client import (CHAT_MODEL, OPENAI_RESPONSES_URL, openai_json, response_output_json,
                           structured_format)

# The model for review calls; defaults to the chat model. It can be pointed
# at a different (e.g. stronger) model via the OPENAI_REVIEW_MODEL environment
# variable. Read once at import time, so changing the variable later has no
# effect on a running server.
REVIEW_MODEL = os.getenv("OPENAI_REVIEW_MODEL", CHAT_MODEL)

# The allowed part-of-speech labels for a saved vocabulary item. These match
# the labels the study database stores (and the values of
# standard_forms.PART_OF_SPEECH_LABELS, plus "phrase", "other" and "unknown").
# "phrase" is for multi-word expressions learned as a unit, "other" for a
# real part of speech not listed here, and "unknown" when the model cannot
# tell. The tuple is used as the enum in PART_OF_SPEECH_SCHEMA and to
# re-check the model's answer.
VOCABULARY_PARTS_OF_SPEECH = (
    "noun", "verb", "adjective", "adverb", "pronoun", "determiner",
    "preposition", "conjunction", "interjection", "numeral", "phrase",
    "other", "unknown",
)

# System instructions for the mastery reviewer. The rules mirror SPEC.md's
# definition of mastery: one correct, meaningful, original use (or correct
# explanation) of the *specific* meaning being studied is enough; repetition
# or claims of knowledge are not. The reviewer judges only the target item,
# ignores unrelated mistakes, and is told to be conservative when unsure.
# Asking for `explanation` before `demonstrates_mastery` makes the model
# reason briefly before committing to a verdict (schema property order is
# the order the model generates them in).
MASTERY_INSTRUCTIONS = """You review a language learner's chat message for one study item.

Decide whether the learner's latest message gives clear evidence that they understand the exact target-language item named in the input (`concept`). Judge the latest message in the context of the preceding exchange.

- Vocabulary: count a correct explanation of the meaning, or a correct use in a meaningful, original sentence. Words can have several meanings; the learner must show the specific meaning they are studying. If `meanings_being_studied` is non-empty, the use or explanation must match one of those meanings; if it is empty, infer the meaning from `learner_original_questions`. A correct use or explanation of a different meaning of the same word (for example *banco* as bench when the studied meaning is bank) does not count. If the message does not make clear which meaning is intended, answer no.
- Grammar: count a correct explanation, or an example in which the construction itself is used correctly.

Judge ONLY the target item. Mistakes elsewhere in the message (other words, spelling, accents, punctuation, agreement or tense of other words, awkward phrasing) do not matter, as long as the target itself is used correctly and the message is understandable. For vocabulary, a small spelling, accent or agreement slip on the target word itself still counts when the intended word and its meaning are clear and correct.

Do not count merely repeating the item, claiming to know it, asking to move on, or a use too vague to show understanding. A self-corrected answer counts only if the latest message itself clearly gives the correct form and meaning. Be conservative about the target item: when the evidence about the target itself is incomplete or uncertain, answer no.

Write a one-sentence `explanation` first, then `demonstrates_mastery`."""

# Strict structured-output schema for the mastery review: a short rationale
# (stored as mastery evidence and shown to the learner) and a boolean verdict.
MASTERY_SCHEMA = {"type": "object", "properties": {
    "explanation": {"type": "string"},
    "demonstrates_mastery": {"type": "boolean"},
}, "required": ["explanation", "demonstrates_mastery"], "additionalProperties": False}

# System instructions for the part-of-speech classifier, used only when no
# spaCy model is available for the language.
PART_OF_SPEECH_INSTRUCTIONS = (
    "Classify the target-language vocabulary item by its grammatical part of speech, using the word, "
    "proposed standard form, learner question, and sentence context. Choose phrase for a multiword lexical "
    "expression learned as a unit. Choose other only for a clear part of speech outside the listed categories. "
    "Choose unknown when the evidence is insufficient or the item cannot be classified reliably.")

# Strict structured-output schema for the classifier: exactly one label from
# VOCABULARY_PARTS_OF_SPEECH (enforced by the enum).
PART_OF_SPEECH_SCHEMA = {"type": "object", "properties": {
    "part_of_speech": {"type": "string", "enum": list(VOCABULARY_PARTS_OF_SPEECH)},
}, "required": ["part_of_speech"], "additionalProperties": False}


def _review(instructions: str, state: dict, name: str, schema: dict, max_tokens: int,
            action: str = "", details: str = "") -> dict:
    """Run one structured review call; raises RuntimeError if it cannot be made.

    The ``state`` dict is serialized to JSON and sent as the single user
    message, so the reviewer sees named fields rather than free text.

    Args:
        instructions: System instructions for the reviewer model.
        state: JSON-serializable description of what to review.
        name: Name for the structured-output format (required by the API).
        schema: Strict JSON schema the response must follow.
        max_tokens: ``max_output_tokens`` for the call. The answers are
            short, but reasoning models count hidden reasoning tokens
            against this limit too, so leave headroom.
        action: What the call does, for the charges report.
        details: Extra context for the charges report row.

    Returns:
        The parsed structured output, guaranteed to contain every key in
        ``schema["required"]``.

    Raises:
        RuntimeError: If ``OPENAI_API_KEY`` is not set. Network/API errors
            from ``openai_json`` and ``StructuredOutputError`` (a
            RuntimeError subclass) from ``response_output_json`` propagate.
    """
    # The key is read on every call (not at import) so a key set after the
    # server starts still works.
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not configured.")
    result = openai_json(OPENAI_RESPONSES_URL, {
        "model": REVIEW_MODEL,
        "instructions": instructions,
        # ensure_ascii=False keeps accented target-language text readable
        # (and cheaper in tokens) instead of \u escapes.
        "input": [{"role": "user", "content": json.dumps(state, ensure_ascii=False)}],
        "text": structured_format(name, schema),
        "max_output_tokens": max_tokens,
    }, api_key, action, details)
    return response_output_json(result, set(schema["required"]))


def identify_part_of_speech(language: str, word: str, standard_form: str | None,
                            question: str, sentence_context: str = "") -> str:
    """Classify a vocabulary item, returning "unknown" if the reviewer is unsure or unavailable.

    Used by ``study.save_concepts_from_output`` for languages without a
    spaCy model. Never raises: any failure (no API key, network error,
    malformed output) is logged to stderr and reported as ``"unknown"``,
    so saving a study item is never blocked by this optional label.

    Args:
        language: The target language name (e.g. "Japanese").
        word: The word or phrase as the learner/agent saved it.
        standard_form: The proposed dictionary form, if any.
        question: The learner's question that led to the save.
        sentence_context: The sentence the word appeared in, if known.

    Returns:
        One of ``VOCABULARY_PARTS_OF_SPEECH``.
    """
    # Inputs are truncated to keep the request small and bounded.
    state = {"target_language": language, "word_or_phrase": word, "proposed_standard_form": standard_form,
             "learner_question": question[:1500], "sentence_context": sentence_context[:2000]}
    try:
        # The answer is one JSON field, but the limit also covers any hidden
        # reasoning tokens a reasoning model spends first.
        choice = _review(PART_OF_SPEECH_INSTRUCTIONS, state, "part_of_speech",
                         PART_OF_SPEECH_SCHEMA, 500, "review: identify part of speech",
                         f"{language} word {word!r}")["part_of_speech"]
    except Exception as exc:
        print(f"Part-of-speech classification failed: {exc}", file=sys.stderr)
        return "unknown"
    # Defensive re-check: strict mode should already enforce the enum.
    return choice if choice in VOCABULARY_PARTS_OF_SPEECH else "unknown"


def verify_mastery(language: str, concept_type: str, concept: str,
                   current_input: str, recent_history: list[dict], *,
                   meanings: list[str] | None = None,
                   learner_questions: list[str] | None = None) -> tuple[bool, str, bool]:
    """Ask the independent reviewer whether a message demonstrates a study item. Fails closed.

    ``meanings`` are the specific senses of the word the learner is studying
    (a correct use in a different sense does not count); ``learner_questions``
    are their original questions, used to infer the sense when none is saved.

    Args:
        language: The target language name.
        concept_type: ``"vocabulary"`` or ``"grammar"``.
        concept: The study item's name as the learner sees it.
        current_input: The learner's latest message (the one being judged).
        recent_history: The practice chat so far, as ``{"role", "content"}``
            dicts; only the last few user/assistant turns are sent.
        meanings: Saved senses of the word being studied.
        learner_questions: The learner's original questions about the item.

    Returns:
        ``(verified, explanation, judged)``: whether mastery is verified, the
        reviewer's explanation (or the error), and whether the reviewer
        actually judged the message (False when it could not be reached or
        answered invalidly). "Fails closed" means every error path returns
        ``verified=False``, so an outage can never mark an item learned.
    """
    # Keep only the last 6 well-formed chat turns (about three exchanges),
    # each truncated, as context for the latest message. Malformed history
    # entries from the client are skipped rather than trusted.
    context = []
    for item in recent_history[-6:]:
        if isinstance(item, dict) and item.get("role") in {"user", "assistant"}:
            content = item.get("content")
            if isinstance(content, str):
                context.append({"role": item["role"], "content": content[:1500]})
    # Field names here are the ones MASTERY_INSTRUCTIONS refers to
    # (`concept`, `meanings_being_studied`, `learner_original_questions`).
    state = {
        "target_language": language,
        "concept_type": concept_type,
        "concept": concept,
        "meanings_being_studied": [meaning[:300] for meaning in (meanings or [])],
        "learner_original_questions": [question[:500] for question in (learner_questions or [])],
        "recent_chat_context": context,
        "latest_user_input": current_input[:3000],
    }
    try:
        # Room for the one-sentence explanation plus any hidden reasoning tokens.
        answer = _review(MASTERY_INSTRUCTIONS, state, "mastery_review", MASTERY_SCHEMA, 1000,
                         "review: check mastery", f"{language} {concept_type} {concept!r}")
    except Exception as exc:
        return False, str(exc), False
    verdict, explanation = answer["demonstrates_mastery"], answer["explanation"]
    # Only a genuine boolean counts; anything else is treated as "not judged".
    if not isinstance(verdict, bool):
        return False, "The reviewer returned an invalid verdict.", False
    return verdict, explanation if isinstance(explanation, str) else "", True
