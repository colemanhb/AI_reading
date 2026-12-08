"""The learner's study items: languages, lookups, and saving concepts the agents identify.

A "study item" (or concept) is a vocabulary word or grammar construction the
learner asked about while reading. Items live in one SQLite database per
language (see ``vocabulary_database.py``), with separate tables for active
items (still being practiced) and learned items (mastered).

This module is the layer between the agents and that database:

* Both agents (``reader_agent.py`` and ``practice_agent.py``) return a
  structured ``concepts_to_save`` list following
  :data:`CONCEPT_SAVE_ITEM_SCHEMA`; :func:`save_concepts_from_output`
  validates and saves it, filling in a standard (dictionary) form and part
  of speech with spaCy (``standard_forms.py``) or the reviewer model
  (``reviewer.py``), and deciding whether a new save is the same *sense*
  of an existing word (:func:`same_sense_items`) or a separate item.
* The web pages (``pages.py`` / ``ebook_reader.py``) use
  :data:`PRACTICE_LANGUAGES`, :func:`study_language_for_book` and
  :func:`study_items` to list items.
* The practice agent uses :func:`active_language_concepts` for its queue and
  :func:`vocabulary_in_message` to spot study words in the learner's
  messages.
* :func:`grammar_labels_context` gives both agents the existing grammar
  labels so the same construction is not saved twice under different names.
"""
from __future__ import annotations

import json
import os
import re
import sys

from vocabulary_database import LANGUAGE_CODES, VocabularyDatabase, database_path_for_language
from reviewer import identify_part_of_speech
from standard_forms import _pipeline, find_standard_form, installed_pipeline, language_code, spacy_part_of_speech
from openai_client import (CHAT_MODEL, OPENAI_RESPONSES_URL, nullable_schema, openai_json,
                           response_output_json, structured_format)

# Languages offered by the practice chat and the study list, with their
# database codes (see vocabulary_database.LANGUAGE_CODES).
# The keys are the display names used in the UI's language picker and in
# API requests; dict order is the order shown in the picker.
PRACTICE_LANGUAGES = {"Spanish": "es", "French": "fr", "German": "de", "Italian": "it", "Portuguese": "pt",
                      "Japanese": "ja", "Mandarin Chinese": "zh", "Korean": "ko", "English": "en"}


def study_language_for_book(language: object) -> str | None:
    """Map a book's metadata language ("es", "Spanish", ...) to a study-list language name.

    Args:
        language: The ``language`` field from a book's metadata record; may
            be any type since it comes from user-supplied JSONL.

    Returns:
        The matching key of ``PRACTICE_LANGUAGES`` (e.g. "Spanish"), or None
        if the value is not a string or the language is not offered.
    """
    if not isinstance(language, str):
        return None
    # Normalize names/codes to a code, then reverse-look-up the display name.
    code = LANGUAGE_CODES.get(language.strip().casefold())
    return next((name for name, value in PRACTICE_LANGUAGES.items() if value == code), None)


def display_name(entry: dict) -> str:
    """The name the learner sees for a study item.

    Vocabulary is shown by its dictionary form (``tal``, not ``tales``) when
    one is known; otherwise, and for grammar, by its saved name.

    Args:
        entry: A study item dict with at least ``concept`` and optionally
            ``concept_type`` and ``standard_form``.

    Returns:
        The display name (stripped standard form, or ``entry["concept"]``).
    """
    if entry.get("concept_type") == "vocabulary":
        standard_form = entry.get("standard_form")
        if isinstance(standard_form, str) and standard_form.strip():
            return standard_form.strip()
    return entry["concept"]


def item_meanings(entry: dict) -> list[str]:
    """The distinct senses a study item was saved for, most recent first.

    Each saved question records the meaning the learner was confused by
    (for example *banco* = "bank"). An item that merged several saves can
    have several questions with the same or different meanings.

    Args:
        entry: A study item with an optional ``questions`` list of dicts,
            stored oldest first, each with an optional ``meaning``.

    Returns:
        Unique, stripped, non-empty meanings, newest first. Exact-string
        de-duplication only (case-sensitive).
    """
    meanings = []
    # Questions are stored oldest first; reverse to put newest meanings first.
    for question in reversed(entry.get("questions") or []):
        meaning = question.get("meaning")
        if isinstance(meaning, str) and meaning.strip() and meaning.strip() not in meanings:
            meanings.append(meaning.strip())
    return meanings


def study_items(language: str) -> dict:
    """Return a language's active and learned study items for display.

    Args:
        language: The study language name (e.g. "Spanish").

    Returns:
        ``{"active": [...], "learned": [...]}``. Active items keep the
        database's queue order; learned items are sorted most recently
        learned first. Each item has the fields in ``keep`` that exist, plus
        ``written_form``, a display-name ``concept``, trimmed ``questions``
        and ``meanings``. If the language has no database file yet, both
        lists are empty (the file is not created by just viewing).

    Raises:
        ValueError: From ``database_path_for_language`` if ``language`` is
            empty or has no letters/digits (callers catch it).
    """
    db_path = database_path_for_language(language)
    if not db_path.exists():
        return {"active": [], "learned": []}
    with VocabularyDatabase(db_path) as database:
        active, learned = database.list_concepts(), database.list_concepts(learned=True)
    # Fields passed through to the UI unchanged (when present). Learned-only
    # fields (learned_at, mastery_*) are simply absent on active items.
    keep = ("concept_type", "concept", "standard_form", "part_of_speech", "created_at",
            "last_reviewed_at", "learned_at", "mastery_evidence", "mastery_score")

    def clean(entry: dict) -> dict:
        """Convert one database row dict into the display shape described above."""
        item = {key: entry.get(key) for key in keep if key in entry}
        # ``concept`` is the display name; ``written_form`` is the spelling first saved.
        item["written_form"], item["concept"] = entry["concept"], display_name(entry)
        item["questions"] = [{"question": q["question"], "asked_at": q["asked_at"], "meaning": q.get("meaning")}
                             for q in entry["questions"]]
        item["meanings"] = item_meanings(entry)
        return item
    # ISO-8601 timestamps sort chronologically as strings; a missing
    # learned_at sorts as "" (last when reversed).
    return {"active": [clean(entry) for entry in active],
            "learned": sorted((clean(entry) for entry in learned),
                              key=lambda item: item.get("learned_at") or "", reverse=True)}


def save_learning_concept(language: str, concept_type: str, concept: str, question: str,
                          part_of_speech: str | None = None,
                          standard_form: str | None = None,
                          meaning: str | None = None,
                          same_as: list[int] | None = None) -> dict:
    """Save a vocabulary or grammar question for later practice.

    ``same_as`` is passed to ``VocabularyDatabase.add_concept``: None merges
    with every item whose form matches, [] makes a new item, and a list of
    IDs adds the question to (and combines) those items.

    Side effects: creates the language's database file if needed, and may
    move a learned item back to the active table (handled inside
    ``add_concept``) when the learner asks about it again.

    Args:
        language: The study language name.
        concept_type: ``"vocabulary"`` or ``"grammar"``.
        concept: The word/phrase as written, or the grammar label.
        question: The learner's question (stored as the reason for saving).
        part_of_speech: Label for a new vocabulary item, if known.
        standard_form: Dictionary form for vocabulary, if known.
        meaning: The specific sense the learner was confused by.
        same_as: Merge target IDs (see above).

    Returns:
        A summary dict: ``saved``, ``id``, ``language``, ``concept_type``,
        ``concept`` (display name of the stored item, which may differ from
        what was passed if it merged into an existing item),
        ``written_form`` (as passed), ``part_of_speech``,
        ``standard_form`` (as stored) and ``meaning``.
    """
    with VocabularyDatabase(database_path_for_language(language)) as database:
        concept_id = database.add_concept(concept_type, concept, question,
                                          part_of_speech=part_of_speech,
                                          standard_form=standard_form,
                                          meaning=meaning, same_as=same_as)
        # The item this was merged into may have another spelling or dictionary form.
        stored = database.concept_by_id(concept_id) or {"concept": concept, "standard_form": standard_form}
    # concept_type is set explicitly so display_name works on the fallback dict too.
    stored = dict(stored, concept_type=concept_type)
    return {"saved": True, "id": concept_id, "language": language, "concept_type": concept_type,
            "concept": display_name(stored), "written_form": concept,
            "part_of_speech": part_of_speech, "standard_form": stored.get("standard_form"),
            "meaning": meaning}


def active_language_concepts(language: str) -> list[dict]:
    """Return a language's active study items, oldest in the queue first.

    Each entry also has ``display``, the name the learner sees (see ``display_name``),
    and ``meanings``, the senses it was saved for (see ``item_meanings``).

    Args:
        language: The study language name.

    Returns:
        The database's active-item dicts (mutated in place with the two
        extra keys), or [] if the language has no database yet.
    """
    db_path = database_path_for_language(language)
    if not db_path.exists():
        return []
    with VocabularyDatabase(db_path) as database:
        entries = database.list_concepts()
    for entry in entries:
        entry["display"] = display_name(entry)
        entry["meanings"] = item_meanings(entry)
    return entries


def _word_sequence(text: str) -> str:
    """Lower-cased words of a text joined by single spaces, padded for whole-word matching.

    ``\\w+`` keeps runs of Unicode letters/digits/underscore (so accented
    letters are kept) and drops punctuation. The leading and trailing space
    let a caller test ``" word " in sequence`` so "mar" does not match
    inside "amar", while multi-word phrases still match across words.

    Example: ``"¡Corrí, rápido!"`` -> ``" corrí rápido "``.
    """
    return " " + " ".join(re.findall(r"\w+", text.casefold())) + " "


def vocabulary_in_message(language: str, message: str, entries: list[dict]) -> list[dict]:
    """Return the active vocabulary entries whose word appears in a learner's message.

    A word or phrase matches as written, by its saved spelling or dictionary
    form, or, where a spaCy model is installed, through the dictionary forms
    of the message's words (so *corrí* finds *correr*). Matching is a cheap
    first pass: the practice agent and the reviewer still judge whether it is a use.

    Args:
        language: The study language name.
        message: The learner's practice-chat message.
        entries: Active study items (from ``active_language_concepts``).

    Returns:
        The vocabulary entries found, in ``entries`` order. Grammar items
        are never matched here.
    """
    # Candidate texts to search: the message's own words, and (if spaCy is
    # available) the sequence of their lemmas.
    texts = [_word_sequence(message)]
    code = language_code(language)
    if code and installed_pipeline(code):
        try:
            # Lemmatize at most 3000 characters to bound spaCy's cost.
            texts.append(" " + " ".join(token.lemma_.casefold() for token in _pipeline(code)(message[:3000])
                                        if not token.is_punct and not token.is_space) + " ")
        except Exception as exc:  # spaCy failures should not break the chat
            print(f"Could not lemmatize the practice message: {exc}", file=sys.stderr)
    found = []
    for entry in entries:
        if entry["concept_type"] != "vocabulary":
            continue
        # Both the saved spelling and the dictionary form, normalized the same
        # way as the message so whole-word substring tests work.
        names = {_word_sequence(name) for name in (entry["concept"], entry.get("standard_form"))
                 if isinstance(name, str) and name.strip()}
        # name.strip() skips names with no word characters (which normalize to
        # just "  " and would match any text).
        if any(name.strip() and name in text for name in names for text in texts):
            found.append(entry)
    return found


def grammar_labels(language: str) -> list[str]:
    """Every grammar label saved in this language (active and learned), for the agents to reuse.

    Returns [] if the language has no database yet. Labels are unique and
    sorted alphabetically (case-insensitively) by ``VocabularyDatabase.labels``.
    """
    db_path = database_path_for_language(language)
    if not db_path.exists():
        return []
    with VocabularyDatabase(db_path) as database:
        return database.labels("grammar")


def grammar_labels_context(language: str, limit: int = 150) -> str:
    """Instruction text listing saved grammar labels, so a saving agent reuses one that fits.

    Grammar concepts are matched by exact label in the database, so if the
    model invented a new wording for a construction already saved, it
    would create a duplicate item. This text is appended to an agent's
    instructions to prevent that.

    Args:
        language: The study language name.
        limit: Maximum number of labels to include, to bound prompt size.

    Returns:
        A string starting with two newlines, or "" if there are no labels.
    """
    labels = grammar_labels(language)[:limit]
    if not labels:
        return ""
    return ("\n\nGrammar labels already saved in this language. When you save a grammar concept that is "
            "the same construction as one of these, set `concept` to that label exactly, so it is not saved twice:\n"
            + "\n".join(f"- {label}" for label in labels))


# JSON schema for one item in an agent's structured ``concepts_to_save``
# output. Shared by the reader and practice agents (the reader extends it
# with ``confusion_source``). In OpenAI strict mode every property must be
# required, so optional fields are nullable instead:
#   concept_type:  "vocabulary" or "grammar"
#   concept:       the word/phrase as written, or the grammar label
#   standard_form: dictionary form for vocabulary; must be null for grammar
#   meaning:       the specific sense the learner was confused by, or null
#   question:      the learner's question, recorded as why it was saved
CONCEPT_SAVE_ITEM_SCHEMA = {"type": "object", "properties": {
    "concept_type": {"type": "string", "enum": ["vocabulary", "grammar"]},
    "concept": {"type": "string"},
    "standard_form": nullable_schema({"type": "string"}),
    "meaning": nullable_schema({"type": "string"}),
    "question": {"type": "string"},
}, "required": ["concept_type", "concept", "standard_form", "meaning", "question"], "additionalProperties": False}


def validate_concepts(concepts_to_save: object) -> list[tuple[str, str, str | None, str, str | None]]:
    """Check a model's list of concepts to save and return them as normalized tuples.

    Raises RuntimeError on any malformed item, so callers can validate a whole
    list before saving any of it.

    Structured output should already match ``CONCEPT_SAVE_ITEM_SCHEMA``, but
    this re-checks types and also enforces rules the schema cannot express
    (non-blank strings, no standard form for grammar).

    Args:
        concepts_to_save: The model's ``concepts_to_save`` value.

    Returns:
        A list of ``(concept_type, concept, standard_form, question,
        meaning)`` tuples. ``concept`` is stripped and capped at 500 chars,
        ``question`` at 1000, ``meaning`` at 300 (blank meanings become
        None). ``standard_form`` is passed through as given.

    Raises:
        RuntimeError: If the list or any item is malformed.
    """
    if not isinstance(concepts_to_save, list):
        raise RuntimeError("The chat model returned an invalid concept-save list.")
    items = []
    for item in concepts_to_save:
        # Exactly the five schema keys; extra keys (e.g. the reader's
        # confusion_source) must be removed by the caller first.
        if not isinstance(item, dict) or set(item) != {"concept_type", "concept", "standard_form", "meaning", "question"}:
            raise RuntimeError("The chat model returned an invalid concept-save item.")
        concept_type, concept = item["concept_type"], item["concept"]
        standard_form, concept_question = item["standard_form"], item["question"]
        meaning = item["meaning"]
        if meaning is not None and not isinstance(meaning, str):
            raise RuntimeError("The chat model returned an invalid concept-save item.")
        meaning = meaning.strip()[:300] if isinstance(meaning, str) and meaning.strip() else None
        # concept and question must be non-blank strings; standard_form must
        # be null or a non-blank string.
        if (concept_type not in {"vocabulary", "grammar"} or not isinstance(concept, str) or not concept.strip()
                or (standard_form is not None and (not isinstance(standard_form, str) or not standard_form.strip()))
                or not isinstance(concept_question, str) or not concept_question.strip()):
            raise RuntimeError("The chat model returned an invalid concept-save item.")
        if concept_type == "grammar" and standard_form is not None:
            raise RuntimeError("Grammar concepts must not have a vocabulary standard form.")
        items.append((concept_type, concept.strip()[:500], standard_form, concept_question.strip()[:1000], meaning))
    return items


# Structured-output schema for the same-sense comparison: the IDs of saved
# items that share the new save's meaning (empty list = a new sense).
SAME_SENSE_SCHEMA = {"type": "object", "properties": {
    "same_sense_ids": {"type": "array", "items": {"type": "integer"}},
}, "required": ["same_sense_ids"], "additionalProperties": False}


def _model_same_sense(language: str, concept: str, meaning: str, question: str,
                      candidates: list[dict]) -> list[int] | None:
    """Ask the chat model which saved items are the same sense of the word as a new save.

    Returns the matching IDs, or None if the model could not be asked.

    Args:
        language: The study language name.
        concept: The word being saved.
        meaning: The new save's meaning (non-None).
        question: The learner's question for the new save.
        candidates: Saved items with the same spelling or dictionary form
            (dicts from ``matching_concepts``) whose meanings did not match
            exactly.

    Returns:
        Sorted IDs, restricted to the candidates' IDs (so a hallucinated ID
        can never cause a merge into an unrelated item), or None when there
        is no API key or the call fails.
    """
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None
    # Only the five most recent meanings per item are sent, to bound size.
    described = [{"id": entry["id"], "word": entry["concept"], "dictionary_form": entry["standard_form"],
                  "saved_meanings": entry["meanings"][:5], "learner_questions": entry["questions"]}
                 for entry in candidates]
    instructions = (
        "A language learner's study list keeps one item per word *meaning*: the same word in two different "
        "senses (Spanish 'banco' as bank and as bench) is two items, but different wordings of one sense "
        "(\"such\" and \"such, these kinds of\") are one item. A new save of a word is described below, with "
        "saved items that have the same spelling or dictionary form. Return the IDs of the saved items that are "
        "the same sense as the new save; return an empty list if it is a new sense. A saved item with no saved "
        "meanings: infer its sense from its learner questions, and if they do not show which sense it is, treat "
        "it as the same sense.")
    try:
        result = openai_json(OPENAI_RESPONSES_URL, {
            "model": CHAT_MODEL,
            "instructions": instructions,
            "input": [{"role": "user", "content": json.dumps({
                "language": language, "new_save": {"word": concept, "meaning": meaning, "learner_question": question},
                "saved_items": described}, ensure_ascii=False)}],
            "text": structured_format("same_sense", SAME_SENSE_SCHEMA),
            # The answer is a short list of integers; the extra room covers
            # hidden reasoning tokens if the chat model is a reasoning model.
            "max_output_tokens": 500,
        }, api_key, "study: compare word meanings", f"{language} word {concept!r}")
        ids = response_output_json(result, {"same_sense_ids"})["same_sense_ids"]
    except Exception as exc:  # a failed comparison falls back to exact matches
        print(f"Could not compare meanings of {concept!r}: {exc}", file=sys.stderr)
        return None
    allowed = {entry["id"] for entry in candidates}
    if not isinstance(ids, list):
        return None
    # bool is a subclass of int in Python, so True/False are rejected explicitly.
    return sorted({item for item in ids if isinstance(item, int) and not isinstance(item, bool) and item in allowed})


def same_sense_items(language: str, concept: str, meaning: str | None, question: str,
                     candidates: list[dict]) -> list[int]:
    """Choose which saved vocabulary items (same spelling or dictionary form) a new save belongs to.

    A word saved for a different meaning is a separate item, so this compares
    meanings: identical meanings match directly, and the chat model judges
    differently worded ones. Saved items with no recorded meaning (saved
    before meanings were kept) count as the same sense unless the model can
    tell otherwise. Returns [] for a new item.

    Args:
        language: The study language name.
        concept: The word being saved.
        meaning: The new save's meaning, or None if the agent gave none.
        question: The learner's question for the new save.
        candidates: Saved items with a matching form, each with ``id`` and
            ``meanings`` (and the fields ``_model_same_sense`` sends).

    Returns:
        The IDs to merge into (passed on as ``same_as``); [] means create a
        new item. May trigger one chat-model call.
    """
    if not candidates:
        return []
    # Items saved before meanings were recorded.
    unknown = [entry for entry in candidates if not entry["meanings"]]
    if meaning is None:
        # No meaning to compare: join items whose sense is also unknown, or else the first match.
        return [entry["id"] for entry in unknown] or [candidates[0]["id"]]
    # Case-insensitive exact meaning matches need no model call.
    key = meaning.casefold()
    exact = [entry["id"] for entry in candidates if key in {m.casefold() for m in entry["meanings"]}]
    others = [entry for entry in candidates if entry["id"] not in exact]
    if not others:
        return exact
    judged = _model_same_sense(language, concept, meaning, question, others)
    if judged is None:
        # Model unavailable: fall back to the rule in the docstring, treating
        # meaning-less items as the same sense and differently worded
        # meanings as different senses.
        judged = [entry["id"] for entry in unknown]
    return sorted(set(exact) | set(judged))


def _spacy_standard_form(language: str, concept: str, context: str) -> str | None:
    """spaCy's dictionary form for a word, used when the agent gave none; None unless confident.

    Args:
        language: The study language name.
        concept: The word as written.
        context: The sentence it came from, for better tagging.

    Returns:
        The stripped standard form when ``find_standard_form`` reports
        ``confident``; otherwise None (including on any exception, which is
        logged).
    """
    try:
        result = find_standard_form(language, concept, context)
    except Exception as exc:
        print(f"Could not find a standard form for {concept!r}: {exc}", file=sys.stderr)
        return None
    form = result.get("standard_form")
    return form.strip() if result.get("confident") and isinstance(form, str) and form.strip() else None


def save_concepts_from_output(concepts_to_save: object, language: str, context: str) -> list[dict]:
    """Validate a model's ``concepts_to_save`` list, then save every item.

    All items are validated before any is saved, so a malformed item never
    leaves a partial save. A vocabulary item without a standard form gets
    spaCy's when it is confident. A vocabulary item joins the saved items with
    the same form *and* meaning (see ``same_sense_items``), combining them if
    there are several; a different meaning becomes its own item. Vocabulary
    items get a part-of-speech label from spaCy, analyzed in ``context``; for a
    language without a spaCy model, the reviewer model classifies it instead.

    Args:
        concepts_to_save: The model's list (see ``CONCEPT_SAVE_ITEM_SCHEMA``).
        language: The study language name (truncated to 100 characters).
        context: The sentence or message the items came from ("" if none).

    Returns:
        One ``save_learning_concept`` summary per input item, in order, each
        with an extra ``reactivated`` flag: True if the save merged into a
        learned item, moving it back to active practice.

    Raises:
        RuntimeError: From ``validate_concepts`` if the list is malformed
            (before anything is saved).
    """
    items = validate_concepts(concepts_to_save)
    saved = []
    language = language[:100]
    db_path = database_path_for_language(language)
    for concept_type, concept, standard_form, concept_question, meaning in items:
        if concept_type == "vocabulary" and standard_form is None:
            standard_form = _spacy_standard_form(language, concept, context)
        # Existing items (active or learned) with the same spelling or
        # dictionary form; none if the database does not exist yet.
        candidates = []
        if db_path.exists():
            with VocabularyDatabase(db_path) as database:
                candidates = database.matching_concepts(concept_type, concept, standard_form)
        # Grammar keeps same_as=None (merge with every matching label);
        # vocabulary picks merge targets by meaning.
        same_as = None
        if concept_type == "vocabulary":
            same_as = same_sense_items(language, concept, meaning, concept_question, candidates)
            targets = [entry for entry in candidates if entry["id"] in same_as]
        else:
            targets = candidates
        # A saved item that already has a part of speech keeps it, so only
        # new items (or ones still labeled unknown) need labeling.
        needs_pos = concept_type == "vocabulary" and all(
            entry.get("part_of_speech") in (None, "unknown") for entry in targets)
        pos = None
        if needs_pos:
            pos = spacy_part_of_speech(language, concept, context)
            if pos is None:  # no spaCy model for this language
                pos = identify_part_of_speech(language, concept, standard_form,
                                              concept_question, context)
        result = save_learning_concept(language, concept_type, concept, concept_question,
                                       part_of_speech=pos, standard_form=standard_form,
                                       meaning=meaning, same_as=same_as)
        result["reactivated"] = any(entry["learned"] for entry in targets)
        saved.append(result)
    return saved
