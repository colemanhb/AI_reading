"""The ebook reader agent: answers questions about a book and saves language concepts.

Its instructions are in ebook_reader_agent.md.

How this fits into the project:

The ebook reader web app (``ebook_reader.py``) shows a book a sentence at a
time. When the learner asks a question in the reader's chat panel, the
server calls :func:`chat_reply`, which:

1. Builds the agent's instructions from ``ebook_reader_agent.md`` plus
   per-turn context: book metadata, the learner's saved items, existing
   grammar labels, whether the spaCy ``find_standard_form`` tool is
   available, any pending clarifying question, and the selected sentence.
2. Calls the OpenAI Responses API with two possible tools (``search_book``
   and ``find_standard_form``), running up to :data:`MAX_TOOL_ROUNDS` rounds
   of tool calls.
3. Parses the strict structured output (:data:`BOOK_CHAT_OUTPUT_SCHEMA`):
   the reply text, the concepts to save as study items, and optionally a
   clarifying question when it is unclear whether the learner was confused
   by a word or by grammar.
4. Saves concepts via ``study.save_concepts_from_output`` and logs every
   saving decision to ``reader_decisions.jsonl`` for later evaluation.

Clarifying questions are a two-step flow: the agent proposes 2-3 options,
each with the concepts it would save, plus a best-guess default. The
question is held in module state until the learner clicks an option
(``ebook_reader.py`` calls :func:`resolve_clarification`), types an answer
in their next message, or moves on (the default is saved on the next turn,
or when the server shuts down).
"""
from __future__ import annotations

import json
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from sentence_reader import SentenceReader
from book_search import search_book
from standard_forms import STANDARD_FORM_TOOL, find_standard_form, standard_form_tool_available
from openai_client import (CHAT_MODEL, OPENAI_RESPONSES_URL, StructuredOutputError, nullable_schema, openai_json,
                           salvage_string_field, structured_format, structured_response_json)
from study import (CONCEPT_SAVE_ITEM_SCHEMA, grammar_labels_context, save_concepts_from_output, study_items,
                   validate_concepts)

# Where the confusion in the reader's question lies. The model fills this in
# before it chooses concept_type, so it decides what to save after naming
# what the reader was missing.
CONFUSION_SOURCES = ("word_meaning", "grammar_form", "both_or_unclear")

# One item of the reader agent's concepts_to_save: the shared study schema
# with confusion_source added *first*. Strict structured output generates
# properties in schema order, so placing it first makes the model commit to
# a diagnosis before choosing concept_type. confusion_source is only logged;
# it is stripped before the item is validated and saved.
READER_CONCEPT_ITEM_SCHEMA = {"type": "object", "properties": {
    "confusion_source": {"type": "string", "enum": list(CONFUSION_SOURCES)},
    **CONCEPT_SAVE_ITEM_SCHEMA["properties"],
}, "required": ["confusion_source", *CONCEPT_SAVE_ITEM_SCHEMA["required"]], "additionalProperties": False}

# A clarifying question the agent can ask instead of guessing what to save.
# Each option has a button label and the exact concepts saved if the reader
# picks it; default_option is the agent's 1-based best guess, saved if the
# reader never answers. (Option count is checked in code, against
# CLARIFICATION_OPTION_RANGE, since strict mode does not support minItems.)
CLARIFICATION_SCHEMA = {"type": "object", "properties": {
    "question": {"type": "string"},
    "options": {"type": "array", "items": {"type": "object", "properties": {
        "label": {"type": "string"},
        "concepts": {"type": "array", "items": CONCEPT_SAVE_ITEM_SCHEMA},
    }, "required": ["label", "concepts"], "additionalProperties": False}},
    "default_option": {"type": "integer"},
}, "required": ["question", "options", "default_option"], "additionalProperties": False}

# The reader agent's full structured response for one turn:
#   reply:                the answer shown in the chat
#   clarification_answer: 1-based option the reader's message chose for a
#                         pending clarifying question, or null
#   concepts_to_save:     items to save now (possibly empty)
#   clarification:        a new clarifying question, or null
# All four keys are required (strict mode); "optional" ones are nullable.
BOOK_CHAT_OUTPUT_SCHEMA = {
    "type": "object", "properties": {
        "reply": {"type": "string"},
        "clarification_answer": nullable_schema({"type": "integer"}),
        "concepts_to_save": {"type": "array", "items": READER_CONCEPT_ITEM_SCHEMA},
        "clarification": nullable_schema(CLARIFICATION_SCHEMA),
    },
    "required": ["reply", "clarification_answer", "concepts_to_save", "clarification"],
    "additionalProperties": False,
}

# Rounds of tool calls (book searches, standard-form lookups) the reader agent may run
# before it must answer.
MAX_TOOL_ROUNDS = 4

# A clarifying question offers this many choices.
# (inclusive min, inclusive max)
CLARIFICATION_OPTION_RANGE = (2, 3)

# Every saving decision the reader agent makes, one JSON object per line, so
# how often it asks and how often its best guess matches the reader's choice
# can be measured.
# Stored next to this file. Events: "saved", "clarification_asked",
# "clarification_resolved".
DECISION_LOG_PATH = Path(__file__).resolve().with_name("reader_decisions.jsonl")

# The one clarifying question waiting for the reader's answer (this is a
# single-reader local app), and a lock because the server is threaded.
# When set, the dict is the validated clarification (question, options,
# default_option) plus "id" (a uuid hex shown to the client), "language" and
# "context" (the selected sentence), which are needed to save later.
_pending_clarification: dict | None = None
_CLARIFICATION_LOCK = threading.Lock()


def log_decision(event: str, **details) -> None:
    """Append one reader-agent saving decision to the decision log.

    Writes one JSON line to ``DECISION_LOG_PATH`` with a UTC timestamp, the
    event name and any keyword details. Logging is best-effort: an
    ``OSError`` is reported to stderr and otherwise ignored, so a read-only
    disk never breaks the chat.

    Args:
        event: The event name (e.g. ``"saved"``).
        **details: JSON-serializable fields to record.
    """
    record = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "event": event, **details}
    try:
        # Append mode: the log accumulates across server runs.
        with DECISION_LOG_PATH.open("a", encoding="utf-8") as log:
            log.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as exc:
        print(f"Could not write the reader decision log: {exc}", file=sys.stderr)


def _saved_summary(saved: list[dict]) -> list[dict]:
    """Reduce ``save_concepts_from_output`` results to what the client and log need.

    Args:
        saved: Result dicts from ``study.save_concepts_from_output``.

    Returns:
        Dicts with ``concept_type``, ``concept`` (display name), ``meaning``
        and ``reactivated`` (whether a learned item returned to practice).
    """
    return [{"concept_type": item["concept_type"], "concept": item["concept"], "meaning": item["meaning"],
             "reactivated": item["reactivated"]} for item in saved]


def resolve_clarification(option: int | None = None, *, clarification_id: str | None = None,
                          how: str = "default") -> dict | None:
    """Save the items for the reader's answer to the pending clarifying question.

    ``option`` is 1-based; None saves the agent's best guess (its default
    option). When ``clarification_id`` is given it must match the pending
    question. Returns {"how", "option", "label", "saved"}, or None if there is
    no matching pending question.

    Called by ``ebook_reader.py`` when a button is clicked (``how="clicked"``)
    or when the server shuts down (no arguments, saving the default),
    and by :func:`chat_reply` when the next message answers or ignores the
    question.

    Args:
        option: The chosen 1-based option, or None for the default. An
            out-of-range option also falls back to the default.
        clarification_id: The id the client was given, to guard against
            answering a stale question.
        how: How the answer was given ("clicked", "typed", "default"); it is
            logged and returned, and forced to "default" on fallback.

    Returns:
        The resolution summary, or None if nothing matched.

    Side effects:
        Clears the pending question, saves the chosen option's concepts to
        the study database, and appends a "clarification_resolved" log line.

    Raises:
        RuntimeError: From ``save_concepts_from_output`` if the saved option
            turns out to be invalid (it was validated when asked, so this
            should not happen). The pending question is already cleared.
    """
    global _pending_clarification
    # Take and clear the pending question atomically, so a click and a typed
    # answer arriving together cannot both save it. The (possibly slow)
    # saving happens outside the lock.
    with _CLARIFICATION_LOCK:
        pending = _pending_clarification
        if pending is None or (clarification_id is not None and clarification_id != pending["id"]):
            return None
        _pending_clarification = None
    options = pending["options"]
    if option is None or not 1 <= option <= len(options):
        option, how = pending["default_option"], "default"
    chosen = options[option - 1]
    saved = save_concepts_from_output(chosen["concepts"], pending["language"], pending["context"])
    # matched_default records whether the agent's best guess was what the
    # reader actually wanted (the metric the decision log exists for).
    log_decision("clarification_resolved", id=pending["id"], how=how, option=option,
                 default_option=pending["default_option"], matched_default=option == pending["default_option"],
                 label=chosen["label"], saved=_saved_summary(saved))
    return {"how": how, "option": option, "label": chosen["label"], "saved": _saved_summary(saved)}


def _validated_clarification(clarification: object) -> dict | None:
    """Check the model's clarifying question; return it normalized, or None if unusable.

    A clarifying question is optional, so an invalid one is dropped (with a
    stderr note) instead of failing the turn.

    Args:
        clarification: The ``clarification`` value from the model output.

    Returns:
        ``{"question", "options", "default_option"}`` with the question
        stripped and capped at 300 chars, labels stripped and capped at 120,
        and every option's concepts validated; or None if it is null or
        breaks a rule (blank text, wrong option count, an option with no
        concepts, invalid concepts, default out of range).
    """
    if clarification is None:
        return None
    try:
        question, options = clarification["question"].strip(), clarification["options"]
        default_option = clarification["default_option"]
        if not question or not CLARIFICATION_OPTION_RANGE[0] <= len(options) <= CLARIFICATION_OPTION_RANGE[1]:
            raise ValueError("wrong number of options")
        cleaned = []
        for option in options:
            label = option["label"].strip()
            if not label or not option["concepts"]:
                raise ValueError("empty option")
            # Validate now so that resolving the question later cannot fail.
            # The result is discarded; the raw concepts are kept and
            # re-validated when saved.
            validate_concepts(option["concepts"])
            cleaned.append({"label": label[:120], "concepts": option["concepts"]})
        if not isinstance(default_option, int) or not 1 <= default_option <= len(cleaned):
            raise ValueError("default option out of range")
    # KeyError/TypeError/AttributeError cover malformed shapes; RuntimeError
    # comes from validate_concepts.
    except (KeyError, TypeError, AttributeError, ValueError, RuntimeError) as exc:
        print(f"Ignoring an invalid clarifying question from the reader agent: {exc}", file=sys.stderr)
        return None
    return {"question": question[:300], "options": cleaned, "default_option": default_option}


def chat_reply(reader: SentenceReader, question: str, selected_sentence: str,
               history: list[dict], api_key: str) -> dict:
    """Run one reader-chat turn.

    Returns {"answer", "saved", "clarification", "earlier_clarification"}:
    the reply, the study items saved this turn, an optional clarifying
    question with button labels, and how an earlier clarifying question was
    resolved (from the reader's typed reply, or by saving the agent's best
    guess when the reader moved on).

    Args:
        reader: The open book (metadata and passages for ``search_book``).
        question: The reader's message.
        selected_sentence: The sentence the reader selected, or "".
        history: Earlier chat messages as ``{"role", "content"}`` dicts
            (from the client, so entries are type-checked).
        api_key: The OpenAI API key.

    Returns:
        ``{"answer": str, "saved": list, "clarification": dict | None,
        "earlier_clarification": dict | None}``. ``clarification`` is
        ``{"id", "question", "options": [label, ...]}`` for the client.

    Side effects:
        Network calls to OpenAI (chat, plus embeddings via search_book),
        study-database writes, decision-log lines, and setting/clearing the
        module's pending clarifying question.

    Raises:
        RuntimeError: If the model's reply is empty or unusable, its concept
            list is invalid, or concepts must be saved but the book has no
            language. Errors from ``openai_json`` also propagate.
    """
    global _pending_clarification
    # --- Build the per-turn instructions -------------------------------
    # The .md file is re-read every turn, so prompt edits apply without a
    # server restart. A minimal fallback keeps the chat working without it.
    instruction_path = Path(__file__).resolve().with_name("ebook_reader_agent.md")
    try:
        instructions = instruction_path.read_text(encoding="utf-8")
    except OSError:
        instructions = "Help the reader understand the book. Answer in English by default."
    metadata = reader.metadata or {}
    instructions += ("\n\nBook metadata: " + json.dumps({
        "title": metadata.get("title"), "author": metadata.get("author"),
        "language": metadata.get("language"),
        "language_variety": metadata.get("language_variety"),
    }, ensure_ascii=False))
    # The book's language decides which study database items are saved to.
    language = str(metadata.get("language") or "").strip()
    instructions += learner_items_context(language)
    instructions += grammar_labels_context(language) if language else ""
    use_standard_forms = standard_form_tool_available(language)
    instructions += ("\n\nThe find_standard_form tool is available for this book's language."
                     if use_standard_forms else
                     "\n\nThe find_standard_form tool is not available for this book's language; "
                     "determine standard forms yourself.")
    # Snapshot the pending question under the lock. It is resolved after the
    # model answers (below), using this snapshot's id so a question that was
    # clicked in the meantime is not resolved twice.
    with _CLARIFICATION_LOCK:
        pending = _pending_clarification
    if pending is not None:
        options = "\n".join(f"{number}. {option['label']}" for number, option in enumerate(pending["options"], 1))
        instructions += (f"\n\nPending clarifying question (asked in your previous reply): {pending['question']}\n"
                         f"Options:\n{options}\nSet clarification_answer as described above.")
    else:
        instructions += "\n\nNo clarifying question is pending; set clarification_answer to null."
    if selected_sentence:
        instructions += ("\n\nSelected sentence (the question context):\n" + selected_sentence +
                         "\nUse only this sentence unless the user asks about a different part of the book.")
    else:
        instructions += "\n\nNo sentence is selected. Use search_book for book-specific questions."
    # --- Tools ------------------------------------------------------------
    # Strict function tool: arguments must match the schema exactly.
    tools = [
        {"type": "function", "name": "search_book",
         "description": "Search the current book by semantic similarity over paragraph passages.",
         "parameters": {"type": "object", "properties": {"query": {"type": "string"}},
                        "required": ["query"], "additionalProperties": False}, "strict": True},
    ]
    if use_standard_forms:
        tools.append(STANDARD_FORM_TOOL)
    # Confident find_standard_form results this turn, by word.
    # Keyed by casefolded word; used after the model answers to override the
    # standard forms it wrote (see apply_tool_standard_forms).
    tool_forms: dict[str, dict] = {}
    # --- Conversation input -----------------------------------------------
    # Only the last 12 client-supplied messages, text-only and capped at 5000
    # characters each, to bound prompt size and ignore malformed entries.
    messages = []
    for item in history[-12:]:
        if isinstance(item, dict) and item.get("role") in {"user", "assistant"}:
            text_value = item.get("content")
            if isinstance(text_value, str):
                messages.append({"role": item["role"], "content": text_value[:5000]})
    messages.append({"role": "user", "content": question[:5000]})
    payload = {"model": CHAT_MODEL, "instructions": instructions, "input": messages,
               "tools": tools, "text": structured_format("ebook_chat_response", BOOK_CHAT_OUTPUT_SCHEMA),
               "max_output_tokens": 2500}
    result = openai_json(OPENAI_RESPONSES_URL, payload, api_key, "reader: answer question")
    # --- Tool-call loop ---------------------------------------------------
    # Each round: if the model requested function calls, run them, append
    # the calls and their outputs to the conversation, and call the model
    # again. The loop ends when a response has no calls (the final answer)
    # or after MAX_TOOL_ROUNDS rounds.
    for tool_round in range(1, MAX_TOOL_ROUNDS + 1):
        calls = [item for item in result.get("output", []) if item.get("type") == "function_call"]
        if not calls:
            break
        # The Responses API (without server-side state) needs the model's own
        # output items, including the function_call items, echoed back before
        # the matching function_call_output items.
        messages.extend(result.get("output", []))
        # Describes this round's tool calls for the charges report.
        tool_summary = []
        for call in calls:
            # Arguments arrive as a JSON string.
            arguments = json.loads(call.get("arguments", "{}"))
            tool_summary.append(f"{call.get('name')}({', '.join(str(value) for value in arguments.values())})")
            if call.get("name") == "search_book":
                query = str(arguments.get("query", ""))[:1000]
                tool_result = search_book(reader, query, api_key) if query else {
                    "found": False, "message": "No search query was provided."}
            elif call.get("name") == "find_standard_form" and use_standard_forms:
                tool_result = find_standard_form(language, str(arguments.get("word", "")),
                                                 str(arguments.get("sentence", "")))
                if tool_result.get("confident"):
                    tool_forms[tool_result["word"].casefold()] = tool_result
            else:
                # Unknown tool name, or find_standard_form when it was not offered.
                tool_result = {"error": "Unknown tool."}
            messages.append({"type": "function_call_output", "call_id": call["call_id"],
                             "output": json.dumps(tool_result, ensure_ascii=False)})
        # payload["input"] is already this same list object; reassigning just
        # makes the dependency explicit.
        payload["input"] = messages
        if tool_round == MAX_TOOL_ROUNDS:
            # Out of tool rounds: the model must answer from what it has found.
            payload["tool_choice"] = "none"
        result = openai_json(OPENAI_RESPONSES_URL, payload, api_key,
                             f"reader: answer after tool round {tool_round}", "; ".join(tool_summary))
    # --- Parse the structured answer --------------------------------------
    # structured_response_json retries once (with a larger token limit) if
    # the output is cut off or malformed.
    try:
        output = structured_response_json(
            payload, api_key, {"reply", "clarification_answer", "concepts_to_save", "clarification"}, result,
            "reader: answer question")
    except StructuredOutputError as exc:
        # Still unusable after a retry: show whatever reply came through. Nothing
        # is saved this turn, and a pending clarifying question stays pending.
        print(f"Reader agent output unusable: {exc}", file=sys.stderr)
        reply = salvage_string_field(exc.text, "reply")
        if not reply:
            raise RuntimeError("The answer didn't come through properly. Please ask again.") from exc
        return {"answer": reply, "saved": [], "clarification": None, "earlier_clarification": None}
    answer = output["reply"].strip() if isinstance(output["reply"], str) else ""
    if not answer:
        raise RuntimeError("The chat model returned an empty response.")

    # An earlier clarifying question is settled now: by the reader's typed
    # answer if this message gave one, otherwise with the agent's best guess.
    earlier = None
    if pending is not None:
        typed = output["clarification_answer"]
        # bool is a subclass of int, so true/false are rejected explicitly.
        # An out-of-range number falls back to the default inside
        # resolve_clarification.
        typed = typed if isinstance(typed, int) and not isinstance(typed, bool) else None
        earlier = resolve_clarification(typed, clarification_id=pending["id"],
                                        how="typed" if typed is not None else "default")

    # --- Save this turn's concepts ----------------------------------------
    raw_items = output["concepts_to_save"]
    if not isinstance(raw_items, list) or not all(
            isinstance(item, dict) and item.get("confusion_source") in CONFUSION_SOURCES for item in raw_items):
        raise RuntimeError("The chat model returned an invalid concept-save list.")
    # Split off confusion_source (kept for the log) so the remaining items
    # match the shared CONCEPT_SAVE_ITEM_SCHEMA that validate_concepts expects.
    confusion_sources = [item["confusion_source"] for item in raw_items]
    concepts_to_save = [{key: value for key, value in item.items() if key != "confusion_source"}
                        for item in raw_items]
    clarification = _validated_clarification(output["clarification"])
    # spaCy's confident forms override the model's, both for items saved now
    # and for items that would be saved when the clarification is resolved.
    apply_tool_standard_forms(concepts_to_save, tool_forms)
    if clarification:
        for option in clarification["options"]:
            apply_tool_standard_forms(option["concepts"], tool_forms)
    if (concepts_to_save or clarification) and not language:
        raise RuntimeError("Cannot save a learning concept because the book language is missing.")
    saved = save_concepts_from_output(concepts_to_save, language, selected_sentence)
    # save_concepts_from_output returns one result per item, in order, so
    # zip pairs each result with its confusion_source.
    for source, item in zip(confusion_sources, saved):
        log_decision("saved", question=question[:500], confusion_source=source,
                     concept_type=item["concept_type"], concept=item["concept"],
                     standard_form=item["standard_form"])

    # --- Store a new clarifying question ----------------------------------
    # The full question (with concepts) stays server-side; the client only
    # gets the id, question text and button labels.
    shown_clarification = None
    if clarification:
        clarification_id = uuid.uuid4().hex
        with _CLARIFICATION_LOCK:
            _pending_clarification = dict(clarification, id=clarification_id, language=language,
                                          context=selected_sentence)
        log_decision("clarification_asked", id=clarification_id, question=question[:500],
                     clarifying_question=clarification["question"],
                     options=[option["label"] for option in clarification["options"]],
                     default_option=clarification["default_option"])
        shown_clarification = {"id": clarification_id, "question": clarification["question"],
                               "options": [option["label"] for option in clarification["options"]]}
    return {"answer": answer, "saved": _saved_summary(saved), "clarification": shown_clarification,
            "earlier_clarification": earlier}


def apply_tool_standard_forms(concepts_to_save: object, tool_forms: dict[str, dict]) -> None:
    """Apply confident find_standard_form results to the vocabulary items being saved.

    spaCy's standard form takes precedence over one the model wrote itself for
    the same word.

    Args:
        concepts_to_save: A list of concept-save dicts (anything else is
            ignored). Modified in place.
        tool_forms: Confident ``find_standard_form`` results from this turn,
            keyed by casefolded word.

    Side effects:
        Sets ``standard_form`` on matching vocabulary items, and notes on
        stderr when it replaces a different form the model gave.
    """
    if not tool_forms or not isinstance(concepts_to_save, list):
        return
    for item in concepts_to_save:
        # Grammar items never have a standard form.
        if not isinstance(item, dict) or item.get("concept_type") != "vocabulary":
            continue
        concept = item.get("concept")
        # Match the saved word to a lookup the model made this turn.
        found = tool_forms.get(concept.strip().casefold()) if isinstance(concept, str) else None
        if not found:
            continue
        standard_form = found["standard_form"]
        if item.get("standard_form") != standard_form:
            if item.get("standard_form"):
                print(f"Using spaCy's standard form {standard_form!r} for {concept!r} "
                      f"instead of the model's {item['standard_form']!r}.", file=sys.stderr)
            item["standard_form"] = standard_form


# How many studying and learned items the reader agent sees, most recent first.
# Caps each of the two lists to keep the instructions a reasonable size.
READER_CONTEXT_ITEM_LIMIT = 40


def learner_items_context(language: str) -> str:
    """Describe the learner's saved items in this book's language for the reader agent.

    Lets the agent connect a question to things the learner already studied
    (and notice a learned item coming back). Failures to load are logged and
    yield "" so the chat still works.

    Args:
        language: The book's language; "" yields "".

    Returns:
        Instruction text starting with two newlines: up to
        ``READER_CONTEXT_ITEM_LIMIT`` active items (most recently asked
        about first, with the last question asked) and up to that many
        learned items (most recently learned first), or a "none yet" line.
    """
    if not language:
        return ""
    try:
        items = study_items(language)
    except (ValueError, OSError) as exc:
        print(f"Could not load study items for the reader agent: {exc}", file=sys.stderr)
        return ""

    def name(item: dict) -> str:
        """One-line description: type, display name, original spelling if different, up to 3 meanings."""
        text = f"{item['concept_type']} {item['concept']!r}"
        if item["written_form"].casefold() != item["concept"].casefold():
            text += f" (first saved as {item['written_form']!r})"
        if item.get("meanings"):
            text += "; meaning: " + " | ".join(repr(m) for m in item["meanings"][:3])
        return text
    # Sort active items by their most recent question time (ISO strings sort
    # chronologically); items with no questions sort last via default="".
    active = sorted(items["active"], key=lambda item: max((q["asked_at"] for q in item["questions"]), default=""),
                    reverse=True)[:READER_CONTEXT_ITEM_LIMIT]
    # study_items already sorts learned items most recent first.
    learned = items["learned"][:READER_CONTEXT_ITEM_LIMIT]
    if not active and not learned:
        return "\n\nLearner's saved items: none yet in this language."
    lines = ["\n\nLearner's saved items in this language (most recent first; use as background only):"]
    if active:
        lines.append("Still studying:")
        for item in active:
            # Questions are stored oldest first, so [-1] is the latest.
            last_question = item["questions"][-1]["question"][:150] if item["questions"] else ""
            lines.append(f"- {name(item)}" + (f"; last asked: {last_question!r}" if last_question else ""))
    if learned:
        lines.append("Already learned:")
        lines.extend(f"- {name(item)}" for item in learned)
    return "\n".join(lines)
