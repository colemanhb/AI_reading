"""The reader agent's ``find_standard_form`` tool: a word's dictionary form, found with spaCy.

For a conjugated verb this is the infinitive; for a plural or inflected noun,
adjective, or determiner it is the singular dictionary form (``tales`` ->
``tal``). The tool is offered only for languages whose trained spaCy pipeline
is installed. For any other language, or when spaCy's answer fails the checks
below, the agent determines the standard form itself.

How this fits into the project:

* ``reader_agent.py`` offers :data:`STANDARD_FORM_TOOL` to the reader chat
  model (when :func:`standard_form_tool_available` says so) and dispatches
  its calls to :func:`find_standard_form`. Confident results override the
  standard form the model writes into its saved vocabulary items.
* ``study.py`` uses :func:`find_standard_form` to fill in a missing standard
  form when saving, :func:`spacy_part_of_speech` to label saved words, and
  :func:`_pipeline` / :func:`installed_pipeline` to lemmatize practice
  messages so an inflected use of a study word can be recognized.

The functions here return JSON-ready dicts meant to be shown to the model,
so error and doubt messages are phrased as instructions to the agent
("determine the standard form yourself"). spaCy is an optional dependency:
it is imported lazily, and its absence just disables the tool.
"""
from __future__ import annotations

import re
import sys
import threading

from vocabulary_database import LANGUAGE_CODES

# Trained spaCy pipelines to try for each language code, smallest first.
# The first one that is installed is used (see installed_pipeline). These are
# the package names installed with e.g. `python -m spacy download es_core_news_sm`.
# The keys also define which languages support spaCy standard forms at all.
SPACY_PIPELINES = {
    "es": ("es_core_news_sm", "es_core_news_md", "es_core_news_lg"),
    "pt": ("pt_core_news_sm", "pt_core_news_md", "pt_core_news_lg"),
    "fr": ("fr_core_news_sm", "fr_core_news_md", "fr_core_news_lg"),
    "de": ("de_core_news_sm", "de_core_news_md", "de_core_news_lg"),
    "it": ("it_core_news_sm", "it_core_news_md", "it_core_news_lg"),
    "en": ("en_core_web_sm", "en_core_web_md", "en_core_web_lg"),
}

# What an infinitive looks like in each language. A verb lemma that does not
# match is treated as unreliable (for example, a lookup miss that returns the
# conjugated form unchanged). Each regex is matched against the end of the
# casefolded lemma:
#   es: -ar/-er/-ir, plus accented -ír (reír, oír)
#   pt: -ar/-er/-ir, plus -or/-ôr for pôr and its compounds (compor, dispor)
#   fr: -er/-ir/-re, plus -ïr (haïr)
#   de: German infinitives end in -n (-en, or -ern/-eln as in wandern, sammeln)
#   it: -are/-ere/-ire, plus contracted -rre (porre, tradurre, condurre)
#   en: English infinitives have no distinctive ending, so any non-empty
#       lemma passes ("." matches any character).
INFINITIVE_PATTERNS = {
    "es": re.compile(r"(?:ar|er|ir|ír)$"),
    "pt": re.compile(r"(?:ar|er|ir|or|ôr)$"),
    "fr": re.compile(r"(?:er|ir|re|ïr)$"),
    "de": re.compile(r"n$"),
    "it": re.compile(r"(?:are|ere|ire|rre)$"),
    "en": re.compile(r"."),
}

# Languages whose spaCy adjective lemma is already the masculine citation form
# (Portuguese "boas" -> "bom"). Elsewhere spaCy can keep the feminine
# (Spanish "buenas" -> "buena"), so a feminine adjective's lemma is not trusted.
MASCULINE_ADJECTIVE_LEMMAS = {"pt"}

# spaCy's universal part-of-speech tags mapped to the study database's labels.
# Proper nouns count as nouns and auxiliaries as verbs. Tags not listed here
# (PUNCT, SYM, X, PART, ...) become "other" in spacy_part_of_speech.
PART_OF_SPEECH_LABELS = {
    "NOUN": "noun", "PROPN": "noun", "VERB": "verb", "AUX": "verb", "ADJ": "adjective",
    "ADV": "adverb", "PRON": "pronoun", "DET": "determiner", "ADP": "preposition",
    "CCONJ": "conjunction", "SCONJ": "conjunction", "INTJ": "interjection", "NUM": "numeral",
}

# Morphological features reported to the agent, keyed by spaCy feature name
# (Universal Dependencies feature names, as in token.morph). Values are the
# snake_case keys used in the tool's JSON output; other features are dropped
# to keep the tool result short.
MORPH_FEATURES = {"Tense": "tense", "Mood": "mood", "Person": "person", "Number": "number",
                  "Gender": "gender", "VerbForm": "verb_form", "Aspect": "aspect"}

# The function-tool definition sent to the OpenAI Responses API. "strict":
# True makes the model's arguments follow the parameter schema exactly, which
# requires every property to be listed in "required" (hence "sentence" is
# required but may be an empty string). The description doubles as the
# model's usage instructions, including what to do when confident is false.
STANDARD_FORM_TOOL = {
    "type": "function", "name": "find_standard_form",
    "description": (
        "Find the dictionary form of a target-language word as used in a sentence, using a "
        "spaCy language model: the infinitive of a conjugated verb, or the singular dictionary "
        "form of a noun, adjective, or determiner (for example, 'tales' -> 'tal'). Pass the "
        "word exactly as written and the sentence it appears in (or an empty string). Returns "
        "the standard form, the part of speech, and inflection details such as tense, mood, "
        "person, number, and gender. If confident is false, determine the standard form yourself."),
    "parameters": {"type": "object", "properties": {
        "word": {"type": "string", "description": "The word or short phrase exactly as written."},
        "sentence": {"type": "string",
                     "description": "The sentence containing the word, or an empty string."},
    }, "required": ["word", "sentence"], "additionalProperties": False},
    "strict": True,
}

# Cache of loaded spaCy pipelines by language code. Loading a pipeline takes
# seconds and a lot of memory, so each is loaded at most once per process.
# The lock serializes loading because the web server handles requests on
# multiple threads; without it two requests could load the same model twice.
_PIPELINES: dict[str, object] = {}
_PIPELINE_LOCK = threading.Lock()


def language_code(language: str) -> str | None:
    """Return the ISO code for a book language if spaCy standard forms are supported for it.

    Args:
        language: A language name or code as found in book metadata
            ("Spanish", "es", ...). Non-strings and None are tolerated.

    Returns:
        The two-letter code (a key of ``SPACY_PIPELINES``), or None if the
        language is unknown or has no spaCy pipeline configured. This does
        not check whether the pipeline is actually installed.
    """
    code = LANGUAGE_CODES.get(str(language or "").strip().casefold())
    return code if code in SPACY_PIPELINES else None


def installed_pipeline(code: str) -> str | None:
    """Return the name of an installed trained spaCy pipeline for a language code.

    Args:
        code: A two-letter language code.

    Returns:
        The first package name in ``SPACY_PIPELINES[code]`` that is installed
        (smallest model preferred), or None if spaCy itself is not installed,
        the code is unsupported, or no trained pipeline is installed.
    """
    # Imported lazily so the rest of the app works without spaCy installed.
    try:
        import spacy.util
    except ImportError:
        return None
    return next((name for name in SPACY_PIPELINES.get(code, ()) if spacy.util.is_package(name)), None)


def standard_form_tool_available(language: str) -> bool:
    """Whether the find_standard_form tool can be offered for this book language.

    True only when the language is supported *and* a trained pipeline for it
    is installed; the reader agent uses this to decide whether to include
    ``STANDARD_FORM_TOOL`` in its tool list.
    """
    code = language_code(language)
    return bool(code and installed_pipeline(code))


def _pipeline(code: str):
    """Load (once) and return the trained spaCy pipeline for a language code.

    The pipeline is cached in ``_PIPELINES``. Named-entity recognition and
    the dependency parser are disabled because only tokenization, POS tags,
    morphology and lemmas are needed; this makes loading and analysis faster.

    Raises:
        RuntimeError: If no trained pipeline is installed for ``code``.
        ImportError: If spaCy is not installed.
    """
    with _PIPELINE_LOCK:
        if code not in _PIPELINES:
            import spacy
            name = installed_pipeline(code)
            if name is None:
                raise RuntimeError(f"No trained spaCy pipeline is installed for {code!r}.")
            _PIPELINES[code] = spacy.load(name, disable=["ner", "parser"])
        return _PIPELINES[code]


def _find_tokens(doc, word_tokens: list[str]):
    """Return the tokens of ``doc`` that spell out ``word_tokens``, or None.

    Finds the first contiguous run of tokens in the analyzed sentence whose
    texts equal ``word_tokens`` (case-insensitively), so the word can be
    analyzed with its sentence context. Matching on tokens rather than on
    character offsets means the word must be tokenized the same way alone
    as in the sentence.

    Args:
        doc: A spaCy ``Doc`` for the sentence.
        word_tokens: The word's token texts, from the same tokenizer.

    Returns:
        A list of ``Token`` objects from ``doc``, or None if not found.
    """
    target = [text.casefold() for text in word_tokens]
    # Slide a window the length of the target over the sentence.
    for start in range(len(doc) - len(target) + 1):
        if [token.text.casefold() for token in doc[start:start + len(target)]] == target:
            return list(doc[start:start + len(target)])
    return None


def _features(token) -> dict:
    """Return the token's reported morphological features (see ``MORPH_FEATURES``).

    Args:
        token: A spaCy ``Token``.

    Returns:
        A dict like ``{"tense": "Past", "person": "3", "number": "Sing"}``
        containing only the features spaCy assigned to this token. Values
        are spaCy's UD feature values as strings (comma-joined if several).
    """
    morph = token.morph.to_dict()
    return {label: morph[feature] for feature, label in MORPH_FEATURES.items() if feature in morph}


def _known_lemma(nlp, pos: str, lemma: str) -> bool | None:
    """Whether a rule-based lemmatizer's index lists the lemma (None if it has no index).

    spaCy's rule-based lemmatizers (used by e.g. the Spanish and French
    pipelines) ship a ``lemma_index`` table: for each POS ("verb", "noun",
    ...) the set of known dictionary words. A lemma produced by suffix rules
    that is not in that set is probably a wrong guess. Pipelines with other
    lemmatizers (lookup or trainable) have no such table, so the check is
    skipped by returning None.

    Args:
        nlp: The loaded spaCy pipeline.
        pos: The token's universal POS tag (e.g. "VERB"); lowercased for
            the table lookup.
        lemma: The casefolded lemma to look up.

    Returns:
        True if listed, False if the index exists for this POS but lacks the
        lemma, None if there is no index (or anything goes wrong).
    """
    try:
        lookups = nlp.get_pipe("lemmatizer").lookups
        if "lemma_index" not in lookups.tables:
            return None
        index = lookups.get_table("lemma_index")
        known = index.get(pos.lower())
        return None if known is None else lemma in known
    except Exception:
        # No lemmatizer pipe, or an unexpected table format: no opinion.
        return None


def _is_clitic_pronoun(token) -> bool:
    """Whether a token is an unstressed object or reflexive pronoun (se, me, lo, nos...).

    Uses spaCy's morphology rather than a word list so it works across the
    Romance languages: a pronoun counts if it is reflexive (``Reflex=Yes``),
    is the non-prepositional form (``PrepCase=Npr``, used by Spanish/
    Portuguese models for clitics), or is accusative/dative. Pronouns that
    can be nominative (subjects) are excluded.

    Args:
        token: A spaCy ``Token``.

    Returns:
        True for a clitic object/reflexive pronoun, otherwise False.
    """
    if token.pos_ != "PRON":
        return False
    morph = token.morph
    # morph.get returns a list of values (a feature can have several).
    cases = set(morph.get("Case"))
    if "Nom" in cases:  # a subject pronoun ("ella" is tagged Case=Acc,Nom)
        return False
    return "Yes" in morph.get("Reflex") or "Npr" in morph.get("PrepCase") or bool({"Acc", "Dat"} & cases)


def _clitic_pronouns(tokens) -> list[str]:
    """Clitic pronouns attached to the verb in ``tokens`` or right before it in the sentence.

    These are reported to the agent because a learner asking about e.g.
    "se esperaría" may be confused by the *se* (a grammar point) rather than
    the verb, and the agent should not silently save only the verb.

    Args:
        tokens: The analyzed tokens for the word or phrase the agent passed
            (all from the same ``Doc``).

    Returns:
        Pronoun texts in sentence order, without duplicates.
    """
    # Pronouns that are part of what was passed in ("se levantó").
    found = [token for token in tokens if _is_clitic_pronoun(token)]
    verbs = [token for token in tokens if token.pos_ in {"VERB", "AUX"}]
    if verbs:
        # A word analyzed in context: look just before the verb ("se esperaría"
        # when only "esperaría" was passed).
        # Walks backwards from the token just before the passed-in span,
        # collecting consecutive clitics ("se lo dijo"). The cap of 3 total
        # pronouns guards against runaway scans on mis-tagged text. When the
        # word was analyzed out of context, the Doc is just the word itself,
        # so index starts at -1 and nothing is added.
        doc, index = verbs[0].doc, tokens[0].i - 1
        while index >= 0 and _is_clitic_pronoun(doc[index]) and len(found) < 3:
            found.insert(0, doc[index])
            index -= 1
    # De-duplicate by token position (token.i), keeping order.
    seen, words = set(), []
    for token in found:
        if token.i not in seen:
            seen.add(token.i)
            words.append(token.text)
    return words


# Note added to a find_standard_form result when a verb comes with clitic
# pronouns; {words} is filled with the quoted pronouns. It nudges the agent to
# consider saving a grammar concept (or asking a clarifying question) instead
# of saving only the verb's infinitive.
GRAMMAR_NOTE = (
    "In this sentence the verb is used with the pronoun(s) {words}. The reader's confusion may be "
    "about the pronoun's role (reflexive, passive or impersonal se, or an object pronoun) rather than "
    "the verb's meaning. Do not drop the pronoun from what the reader asked about; consider whether "
    "this is a grammar concept, or ask the reader which part was new.")


def _doubt(nlp, code: str, token, lemma: str) -> str | None:
    """Return why spaCy's lemma for ``token`` should not be trusted, or None.

    spaCy's lemmas are often wrong for rare or ambiguous words, so a series
    of sanity checks decides whether the result is reported as confident.
    The first failing check's reason is returned; it is shown to the agent.

    Args:
        nlp: The loaded spaCy pipeline (for the lemma index check).
        code: The language code (selects the infinitive pattern, etc.).
        token: The head ``Token`` being lemmatized.
        lemma: The normalized lemma to check.

    Returns:
        A human-readable reason for doubt, or None if the lemma looks right.
    """
    pos = token.pos_
    # Empty or multi-word lemmas are never a usable single dictionary entry.
    if not lemma or " " in lemma:
        return f"spaCy returned {lemma!r}, which is not a single dictionary word."
    # Pronoun "lemmas" collapse person/number, which is useless as a
    # dictionary form for learners.
    if pos == "PRON":
        return "spaCy maps pronouns to a base pronoun (for example 'nosotros' -> 'yo')."
    if pos in {"VERB", "AUX"} and not INFINITIVE_PATTERNS[code].search(lemma.casefold()):
        return f"spaCy returned {lemma!r}, which does not look like an infinitive."
    # Only an explicit False (index exists and lacks the word) counts as doubt;
    # None (no index available) is not evidence either way.
    if pos in {"VERB", "AUX", "NOUN", "ADJ", "ADV"} and _known_lemma(nlp, pos, lemma.casefold()) is False:
        return f"spaCy guessed {lemma!r}, which is not in its dictionary of known words."
    if (pos == "ADJ" and code not in MASCULINE_ADJECTIVE_LEMMAS
            and "Fem" in token.morph.get("Gender")):
        return (f"spaCy's lemma {lemma!r} may keep the feminine form; "
                "use the masculine singular citation form.")
    # A plural word whose lemma equals its surface form means lemmatization
    # silently failed (e.g. "tales" -> "tales").
    if (pos in {"NOUN", "ADJ", "DET"} and "Plur" in token.morph.get("Number")
            and lemma.casefold() == token.text.casefold()):
        return "spaCy returned the plural form unchanged."
    return None


def find_standard_form(language: str, word: str, sentence: str = "") -> dict:
    """Analyze a word and return its dictionary form and inflection.

    Returns a JSON-ready dict for the agent. ``confident`` is False when
    spaCy's answer fails a sanity check; the agent should then decide itself.

    The word is analyzed inside ``sentence`` when it can be found there
    (context improves tagging, e.g. noun vs. verb), otherwise on its own.

    Args:
        language: The book language name or code.
        word: The word or short phrase exactly as written (truncated to 100
            characters).
        sentence: The sentence containing it, or "" (truncated to 2000).

    Returns:
        One of these shapes (all include ``word`` except the first):

        * ``{"error"}`` if no word was given.
        * ``{"word", "available": False, "message"}`` if no spaCy model.
        * ``{"word", "error"}`` if spaCy failed or found no non-punctuation
          token.
        * Multi-word phrase: ``{"word", "analyzed_in_context",
          "confident": False, "words": [...], "message"}`` and optionally
          ``attached_pronouns`` / ``grammar_note``.
        * Single word or compound verb: ``{"word", "analyzed_in_context",
          "standard_form", "confident", "part_of_speech", <morph features>}``
          plus optional ``auxiliaries``, ``message`` (the doubt) and
          ``attached_pronouns`` / ``grammar_note``.

        Never raises for spaCy errors; they are logged to stderr.
    """
    # Bound input sizes: the arguments come from the model.
    word = (word or "").strip()[:100]
    sentence = (sentence or "").strip()[:2000]
    code = language_code(language)
    if not word:
        return {"error": "No word was provided."}
    if code is None or installed_pipeline(code) is None:
        return {"word": word, "available": False,
                "message": f"No spaCy model is available for {language!r}; determine the standard form yourself."}
    try:
        nlp = _pipeline(code)
        # Tokenize the word alone (tokenizer only, no tagging) to get the
        # token texts to search for in the sentence.
        word_tokens = [token.text for token in nlp.tokenizer(word)]
        tokens, in_context = None, False
        if sentence:
            tokens = _find_tokens(nlp(sentence), word_tokens)
            in_context = tokens is not None
        if tokens is None:
            # Out of context, a capital letter (sentence start) can make a verb
            # look like a noun or name. German nouns keep their capitals.
            tokens = list(nlp(word if code == "de" else word.casefold()))
    except Exception as exc:  # spaCy failures should not break the chat
        print(f"find_standard_form failed for {word!r}: {exc}", file=sys.stderr)
        return {"word": word, "error": "The language model could not analyze this word; "
                                       "determine the standard form yourself."}
    # Ignore punctuation the agent may have included ("¿Qué?").
    tokens = [token for token in tokens if not token.is_punct]
    if not tokens:
        return {"word": word, "error": "No word was found to analyze."}

    verbs = [token for token in tokens if token.pos_ == "VERB"]
    # A multi-token span made only of verbs/auxiliaries is one compound verb
    # form ("ha dicho", "había sido") and gets a single standard form.
    compound_verb = len(tokens) > 1 and all(token.pos_ in {"VERB", "AUX"} for token in tokens)
    if len(tokens) > 1 and not compound_verb:
        # A phrase ("sin embargo", "se levantó"): report each word, but leave the
        # phrase's conventional dictionary form to the agent.
        result = {"word": word, "analyzed_in_context": in_context, "confident": False,
                  "words": [dict({"word": token.text, "lemma": token.lemma_, "part_of_speech": token.pos_},
                                 **_features(token)) for token in tokens],
                  "message": "This is a multi-word phrase; give its conventional dictionary form yourself."}
        # Flag verb + clitic combinations ("se levantó") as a possible grammar
        # point. Unlike the single-word case below, this does not require the
        # phrase to have been found in context, since the pronoun is inside
        # the phrase itself.
        pronouns = _clitic_pronouns(tokens)
        if pronouns and any(token.pos_ in {"VERB", "AUX"} for token in tokens):
            result["attached_pronouns"] = pronouns
            result["grammar_note"] = GRAMMAR_NOTE.format(words=", ".join(repr(word) for word in pronouns))
        return result

    # A single word, or a compound verb form ("ha dicho"), whose main verb
    # carries the meaning and whose auxiliary carries the tense.
    # The head is the first VERB token (the main verb, skipping AUX), or the
    # only token for a single word.
    head = (verbs or tokens)[0]
    lemma = head.lemma_.strip()
    # Proper nouns keep their written form (and capitalization). Other lemmas
    # are lowercased, except in German where nouns are capitalized.
    if head.pos_ == "PROPN":
        lemma = head.text
    elif code != "de":
        lemma = lemma.casefold()
    doubt = _doubt(nlp, code, head, lemma)
    result = {"word": word, "analyzed_in_context": in_context, "standard_form": lemma,
              "confident": doubt is None, "part_of_speech": head.pos_}
    result.update(_features(head))
    # For a compound verb, the non-head tokens are auxiliaries; their
    # features (tense, person...) are what the learner may need explained.
    auxiliaries = [token for token in tokens if token is not head]
    if auxiliaries:
        result["auxiliaries"] = [dict({"word": token.text, "infinitive": token.lemma_}, **_features(token))
                                 for token in auxiliaries]
    if doubt:
        result["message"] = doubt + " Determine the standard form yourself."
    # Clitics just before a verb can only be seen when the verb was found in
    # its sentence.
    if head.pos_ in {"VERB", "AUX"} and in_context:
        pronouns = _clitic_pronouns(tokens)
        if pronouns:
            result["attached_pronouns"] = pronouns
            result["grammar_note"] = GRAMMAR_NOTE.format(words=", ".join(repr(word) for word in pronouns))
    return result


def spacy_part_of_speech(language: str, concept: str, context: str = "") -> str | None:
    """Return the study database's part-of-speech label for a saved word, using spaCy.

    The word is analyzed in ``context`` when it appears there. A multi-word
    phrase is labeled ``phrase`` (a compound verb form such as "ha dicho" is a
    ``verb``). Returns None when no spaCy model is available for the language
    or spaCy fails, so the caller can fall back to another method.

    Args:
        language: The book/study language name or code.
        concept: The saved word or phrase.
        context: The sentence the word came from, or "".

    Returns:
        A label from ``PART_OF_SPEECH_LABELS`` values, ``"phrase"``,
        ``"other"`` (an unmapped spaCy tag), or None.
    """
    result = find_standard_form(language, concept, context)
    # Only the multi-word-phrase result shape has a "words" key.
    if "words" in result:
        return "phrase"
    # Unavailable model, or an error result (which has no part_of_speech).
    if result.get("available") is False or "part_of_speech" not in result:
        return None
    return PART_OF_SPEECH_LABELS.get(result["part_of_speech"], "other")
