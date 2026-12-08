#!/usr/bin/env python3
"""Convert a book PDF in any language into sentence-level JSONL for the reading app.

Supported languages: Spanish, Portuguese, French, German, Italian, and English.
Dependencies: PyMuPDF and spaCy (pip install pymupdf spacy). The matching trained
spaCy model (for example, python -m spacy download es_core_news_sm) gives the best
sentence boundaries; without it, spaCy's rule-based splitter is used.
Optional OCR: OCR_SPACE_API_KEY (OCR.space free API key)
AI difficulty estimate: OPENAI_API_KEY (uses the OpenAI Responses API)

The PDF is processed locally when it contains selectable text. OCR.space is used
only when the PDF as a whole yields fewer than 35 non-whitespace text characters.
"""
# Note: the module docstring above doubles as the ``--help`` description (see
# ``main``), so the longer developer notes live in this comment block instead.
#
# Role in the project
# -------------------
# The reading app shows a novel one sentence at a time. This module turns a
# PDF into the JSONL "book" format the rest of the app reads:
#
#   * line 1: one ``{"record_type": "book", ...}`` metadata record (title,
#     author, language, optional variety, easy/medium/hard difficulty, etc.);
#   * every following line: one ``{"record_type": "sentence", ...}`` record
#     with a running ``sentence_index``, ``paragraph_index``, ``chapter``
#     label, 1-based PDF ``page`` and the sentence ``text``.
#
# It is used two ways:
#   * from the command line (``main``), which prompts for each detected field
#     and for missing API keys; and
#   * from the web reader (``ebook_reader.py`` imports ``convert_pdf``), which
#     uses the non-interactive defaults so a server request never blocks.
#
# Pipeline (see ``_convert_document``): extract page text with PyMuPDF (or
# OCR.space for scanned PDFs) -> guess title/author locally -> refine
# title/author/language with a small OpenAI model -> estimate difficulty ->
# walk the lines page by page, detecting chapter headings, dropping running
# page numbers and front matter, rebuilding paragraphs from wrapped lines ->
# split paragraphs into sentences with spaCy (plus local repairs) -> write
# the JSONL atomically.
from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

from charges import charge_context, record_charge

pymupdf: Any = None  # Loaded after argparse so --help works without installed dependencies.

# OCR.space endpoint; despite the "image" in the path it also accepts PDFs.
OCR_URL = "https://api.ocr.space/parse/image"
# OpenAI Responses API endpoint, called directly with urllib so the converter
# does not depend on the OpenAI SDK.
OPENAI_URL = "https://api.openai.com/v1/responses"


def request_json(url: str, data: bytes, headers: dict[str, str], timeout: int = 180) -> dict[str, Any]:
    """POST a request body and decode the JSON response.

    Args:
        url: Endpoint to POST to.
        data: Already-encoded request body (JSON or multipart bytes).
        headers: HTTP headers, including auth and Content-Type.
        timeout: Socket timeout in seconds. The generous 180 s default allows
            for slow OCR of multi-page uploads.

    Returns:
        The parsed JSON response as a dict.

    Raises:
        RuntimeError: On an HTTP error status (with up to 1000 characters of
            the response body for diagnosis) or when the host is unreachable.
            Callers catch ``RuntimeError`` uniformly, so transport errors are
            normalized here.
    """
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        # HTTPError is a subclass of URLError, so it must be handled first. Its
        # body usually holds the service's own error message.
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from service: {body[:1000]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach service: {exc.reason}") from exc


def multipart(fields: dict[str, str], file_field: str, filename: str, content: bytes,
              content_type: str = "application/pdf") -> tuple[bytes, str]:
    """Encode form fields plus one file as a ``multipart/form-data`` body.

    Hand-rolled so the script needs no third-party HTTP library.

    Args:
        fields: Plain text form fields (name -> value).
        file_field: Form field name for the uploaded file.
        filename: File name reported to the server.
        content: Raw file bytes.
        content_type: MIME type of the file part.

    Returns:
        ``(body, boundary)``; the caller must put the boundary in the
        ``Content-Type: multipart/form-data; boundary=...`` header.
    """
    # A fixed boundary is fine in practice: it only has to not occur inside
    # the payload, and this long random-looking string is vanishingly
    # unlikely to appear in PDF bytes.
    boundary = "----BookConverterBoundary7MA4YWxkTrZu0gW"
    chunks: list[bytes] = []
    for key, value in fields.items():
        # Each part: "--boundary", headers, blank line, value, CRLF.
        chunks.extend([
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{key}\"\r\n\r\n".encode(),
            value.encode("utf-8"), b"\r\n",
        ])
    # The file part adds a filename and Content-Type; the body ends with the
    # closing delimiter "--boundary--".
    chunks.extend([
        (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{file_field}\"; "
         f"filename=\"{filename}\"\r\nContent-Type: {content_type}\r\n\r\n").encode(),
        content, b"\r\n", f"--{boundary}--\r\n".encode(),
    ])
    return b"".join(chunks), boundary


def ocr_pages(doc: Any, page_numbers: list[int], api_key: str, ocr_language: str) -> dict[int, str]:
    """OCR selected pages of a PDF with the OCR.space API.

    Pages are copied into small temporary PDFs (three pages each) and uploaded.

    Args:
        doc: Open PyMuPDF document.
        page_numbers: 0-based page indexes to OCR.
        api_key: OCR.space API key.
        ocr_language: OCR.space language code, e.g. ``"eng"`` or ``"por"``.

    Returns:
        Mapping of 0-based page index -> cleaned page text. A page missing
        from the service's response maps to ``""``.

    Raises:
        RuntimeError: If a request fails or OCR.space reports a processing error.

    Side effects:
        Network calls; prints progress (1-based page numbers) to stderr.
    """
    results: dict[int, str] = {}
    # OCR.space's free API accepts up to three PDF pages per request.
    for start in range(0, len(page_numbers), 3):
        batch = page_numbers[start:start + 3]
        # Build an in-memory PDF holding only this batch's pages.
        upload = pymupdf.open()
        for page_no in batch:
            upload.insert_pdf(doc, from_page=page_no, to_page=page_no)
        pdf_bytes = upload.tobytes()
        upload.close()
        # OCREngine 2 is OCR.space's newer engine (better on mixed layouts and
        # accented text); the overlay (word coordinates) is not needed.
        body, boundary = multipart({"language": ocr_language, "OCREngine": "2", "isOverlayRequired": "false"},
                                   "file", "book_pages.pdf", pdf_bytes)
        payload = request_json(OCR_URL, body, {
            "apikey": api_key,
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        })
        if payload.get("IsErroredOnProcessing"):
            raise RuntimeError("OCR.space: " + str(payload.get("ErrorMessage", "processing failed")))
        # ParsedResults holds one entry per uploaded page, in order; pair them
        # back with the original page indexes positionally.
        parsed = payload.get("ParsedResults") or []
        for offset, page_no in enumerate(batch):
            text = parsed[offset].get("ParsedText", "") if offset < len(parsed) else ""
            results[page_no] = clean_page_text(text)
        print(f"OCR processed PDF pages {batch[0] + 1}–{batch[-1] + 1}", file=sys.stderr)
    return results


def clean_page_text(text: str) -> str:
    """Normalize whitespace in a page of extracted or OCR'd text.

    Form feeds and carriage returns become newlines, runs of spaces/tabs
    collapse to one space, and 3+ consecutive newlines collapse to one blank
    line. Single and double newlines are preserved because later stages use
    blank lines as paragraph breaks.

    Args:
        text: Raw page text.

    Returns:
        The cleaned text, stripped of leading/trailing whitespace.
    """
    text = text.replace("\x0c", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def guess_title_author(doc: Any, full_text: str, pdf_path: Path) -> tuple[str, str]:
    """Make a local, offline guess at the book's title and author.

    PDF metadata is preferred unless it is empty or a placeholder (e.g. the
    title is just the file name). Otherwise the title is the first plausible
    short line of text, and the author is taken from a "by/por/autor: ..."
    line. These guesses are the fallback when the AI metadata call fails or
    is unsure.

    Args:
        doc: Open PyMuPDF document (for ``doc.metadata``).
        full_text: Whole book text, pages joined by blank lines.
        pdf_path: Path of the PDF; its stem is the last-resort title.

    Returns:
        ``(title, author)``; author is ``"Unknown"`` when nothing is found.
    """
    metadata = doc.metadata or {}
    title = (metadata.get("title") or "").strip()
    author = (metadata.get("author") or "").strip()
    # Authoring tools often fill the title with "Untitled" or the file name;
    # treat those as missing.
    if title.lower() in {"", "untitled", pdf_path.name.lower(), pdf_path.stem.lower()}:
        title = ""
    if author.lower() in {"", "unknown", ""}:
        author = ""
    # Collapse whitespace and strip bullet/decoration characters, then keep
    # only title-sized lines (2-100 chars) that are not bare page numbers.
    lines = [re.sub(r"\s+", " ", line).strip(" \t•*-_") for line in full_text.splitlines()]
    lines = [line for line in lines if 2 <= len(line) <= 100 and not re.fullmatch(r"\d+", line)]
    if not title:
        # First candidate line within the opening ~35 lines that is not an
        # author byline ("Por: ...", "By - ...", "Autora: ..."); fall back to
        # the file name.
        title = next((line for line in lines[:35] if not re.match(r"(?i)^(por|by|autor(?:a)?|author)\s*[:\-]", line)), pdf_path.stem)
    if not author:
        for line in lines[:50]:
            # Byline keyword, optional ":" or "-", then a 2-80 char name that
            # runs to the end of the line.
            match = re.match(r"(?i)^(?:por|by|autor(?:a)?|author)\s*[:\-]?\s+(.{2,80})$", line)
            if match:
                author = match.group(1).strip()
                break
    return title, author or "Unknown"


def response_text(result: dict[str, Any]) -> str:
    """Extract the generated text from an OpenAI Responses API result.

    Some responses include the convenience field ``output_text``; when it is
    absent, the text is concatenated from every ``output_text`` content part
    of every output item.

    Args:
        result: Decoded JSON response.

    Returns:
        The model's text output (possibly empty).
    """
    out = result.get("output_text", "")
    if not out:
        for item in result.get("output", []):
            for part in item.get("content", []):
                if part.get("type") == "output_text":
                    out += part.get("text", "")
    return out


def infer_book_metadata(doc: Any, text: str, pdf_path: Path, model: str,
                        api_key: str) -> tuple[str | None, str | None, str | None]:
    """Ask a small model to identify metadata from the opening pages.

    Args:
        doc: Open PyMuPDF document (its metadata is passed as a clue).
        text: Whole book text; only the first 10,000 characters are sent.
        pdf_path: PDF path; the file name is passed as a clue.
        model: OpenAI model name.
        api_key: OpenAI API key.

    Returns:
        ``(title, author, language)``. Each value is ``None`` when the model
        returned nothing or rated its confidence below 0.5.

    Raises:
        RuntimeError: If the API request fails.
        ValueError: If the reply is not valid JSON (``json.JSONDecodeError``).
        AttributeError: If the reply is JSON but not an object (not caught by
            the caller's except clause).
    """
    metadata = doc.metadata or {}
    # Opening pages usually contain title-page and copyright information. Keep
    # the request bounded to limit cost and reduce irrelevant book content.
    sample = text[:10000]
    prompt = (
        "Identify the book represented by this PDF text. Use the filename and PDF metadata as clues, "
        "but prefer evidence in the text. Do not mistake a translator, editor, or foreword author "
        "for the book's author. Return null for any field you cannot identify with reasonable "
        "confidence. Return only JSON with keys title, author, language, and confidence (an object "
        "with title, author, and language values from 0 to 1). Language should be the language of "
        "the book's main text, in a readable name such as Portuguese or French.\n\n"
        f"PDF filename: {pdf_path.name}\n"
        f"PDF metadata title: {metadata.get('title') or ''}\n"
        f"PDF metadata author: {metadata.get('author') or ''}\n\n"
        "OPENING TEXT:\n" + sample
    )
    # JSON mode forces a parseable object; 220 output tokens is ample for
    # three short strings plus a confidence object.
    payload = {"model": model, "input": prompt, "max_output_tokens": 220,
               "text": {"format": {"type": "json_object"}}}
    result = request_json(OPENAI_URL, json.dumps(payload).encode(), {
        "Authorization": f"Bearer {api_key}", "Content-Type": "application/json",
    })
    record_charge(result, model, "PDF import: identify title, author, language", pdf_path.name)
    parsed = json.loads(response_text(result))
    guesses: list[str | None] = []
    confidence = parsed.get("confidence") or {}
    for field in ("title", "author", "language"):
        value = parsed.get(field)
        # Be defensive about the model's output shape: a missing or
        # non-numeric confidence counts as 0, i.e. not trusted.
        score = confidence.get(field, 0) if isinstance(confidence, dict) else 0
        try:
            score = float(score)
        except (TypeError, ValueError):
            score = 0
        value = value.strip() if isinstance(value, str) else ""
        # Only accept guesses the model is at least moderately sure about;
        # otherwise the local guess (or "Unknown") is kept.
        guesses.append(value if value and score >= 0.5 else None)
    return guesses[0], guesses[1], guesses[2]


def prompt_value(label: str, guess: str) -> str:
    """Prompt on the terminal, showing ``guess`` as the default.

    Args:
        label: Field name shown to the user.
        guess: Value returned when the user just presses Enter.

    Returns:
        The entered text (stripped), or ``guess`` if nothing was entered.
    """
    entered = input(f"{label} [{guess}]: ").strip()
    return entered if entered else guess


def infer_difficulty(text: str, language: str, model: str, api_key: str,
                     action: str = "PDF import: rate difficulty") -> tuple[str, str]:
    """Ask the model to rate the book easy, medium, or hard for a learner.

    Args:
        text: Whole book text; three ~6,000-character samples are sent.
        language: Language name used in the prompt.
        model: OpenAI model name.
        api_key: OpenAI API key.
        action: What the call did, as recorded in ``charges.csv``.

    Returns:
        ``(difficulty, rationale)`` where difficulty is ``"easy"``,
        ``"medium"`` or ``"hard"`` and rationale is a one-sentence reason.

    Raises:
        RuntimeError: If no API key is given, the request fails, or the model
            returns a difficulty outside the three allowed values.
        json.JSONDecodeError: If the reply is not valid JSON.
    """
    if not api_key:
        raise RuntimeError("An OPENAI_API_KEY is required to estimate difficulty.")
    # Sample beginning, middle, and end so the estimate reflects the book as a whole.
    size = len(text)
    # Middle sample: 3,000 characters on either side of the midpoint (clamped
    # at 0 for short books, where the samples simply overlap).
    sample = text[:6000] + "\n\n[Middle sample]\n" + text[max(0, size // 2 - 3000):size // 2 + 3000]
    sample += "\n\n[Ending sample]\n" + text[max(0, size - 6000):]
    prompt = (
        f"Estimate how difficult this {language} book would be for a learner of {language}. "
        "Return only JSON with keys difficulty (exactly easy, medium, or hard) and rationale "
        "(one concise sentence). Consider vocabulary, sentence structure, and literary style. "
        "Do not judge by length alone.\n\nTEXT SAMPLE:\n" + sample[:16000]
    )
    # Cap of 16,000 characters above keeps the request size predictable even
    # with the sample labels; 160 tokens covers a label and one sentence.
    payload = {"model": model, "input": prompt, "max_output_tokens": 160,
               "text": {"format": {"type": "json_object"}}}
    result = request_json(OPENAI_URL, json.dumps(payload).encode(), {
        "Authorization": f"Bearer {api_key}", "Content-Type": "application/json",
    })
    record_charge(result, model, action, language)
    parsed = json.loads(response_text(result))
    difficulty = str(parsed.get("difficulty", "")).lower()
    if difficulty not in {"easy", "medium", "hard"}:
        raise RuntimeError(f"AI returned invalid difficulty: {difficulty!r}")
    return difficulty, str(parsed.get("rationale", "AI estimate"))


# Languages the converter can split into sentences: ISO code -> (trained spaCy
# model, names that identify the language). If the trained model is not
# installed, spaCy's rule-based splitter for the same language is used.
# The first name in each tuple is also used (title-cased) in error messages.
SENTENCE_LANGUAGES = {
    "es": ("es_core_news_sm", ("spanish", "español", "espanol", "castellano")),
    "pt": ("pt_core_news_sm", ("portuguese", "português", "portugues")),
    "fr": ("fr_core_news_sm", ("french", "français", "francais")),
    "de": ("de_core_news_sm", ("german", "deutsch")),
    "it": ("it_core_news_sm", ("italian", "italiano")),
    "en": ("en_core_web_sm", ("english",)),
}


def sentence_language_code(language: str) -> str | None:
    """Return the SENTENCE_LANGUAGES code for a language name or code, if supported.

    Matching is case-insensitive and accepts a bare code (``"pt"``), a
    region-tagged code (``"pt-BR"``), or any string containing a known name
    (``"Brazilian Portuguese"``).

    Args:
        language: Language name or code, as entered by the user or the AI.

    Returns:
        The two-letter code, or ``None`` if the language is unsupported.
    """
    normalized = language.strip().casefold()
    for code, (_, names) in SENTENCE_LANGUAGES.items():
        # Substring match on names lets descriptive values such as
        # "European Portuguese" or "español (México)" resolve.
        if normalized == code or normalized.startswith(code + "-") or any(name in normalized for name in names):
            return code
    return None


def load_sentence_model(language: str) -> Any:
    """Load a spaCy pipeline that can split text in ``language`` into sentences.

    Prefers the trained ``*_core_*_sm`` model (dependency-parse-based
    boundaries). If it is not installed, falls back to a blank pipeline with
    spaCy's punctuation-based ``sentencizer`` and prints a hint to stderr.

    Args:
        language: Language name or code (see ``sentence_language_code``).

    Returns:
        A spaCy ``Language`` object whose docs have ``.sents``.

    Raises:
        RuntimeError: If the language is unsupported or spaCy is not installed.
    """
    code = sentence_language_code(language)
    if code is None:
        supported = ", ".join(names[0].title() for _, names in SENTENCE_LANGUAGES.values())
        raise RuntimeError(f"Sentence segmentation supports {supported}; got {language!r}.")
    try:
        import spacy
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency: spaCy. Install it with: python -m pip install spacy"
        ) from exc
    model = SENTENCE_LANGUAGES[code][0]
    try:
        # Named-entity recognition is irrelevant to sentence splitting, so it
        # is disabled to save time on long books.
        return spacy.load(model, disable=["ner"])
    except OSError:
        # spacy.load raises OSError when the model package is not installed.
        print(f"spaCy model {model} is not installed, so sentences are split with spaCy's "
              f"rule-based splitter instead. For better sentence boundaries, run: "
              f"python -m spacy download {model}", file=sys.stderr)
        nlp = spacy.blank(code)
        nlp.add_pipe("sentencizer")
        return nlp


# Abbreviations that end with a period but rarely end a sentence ("Sr.", "Dr.").
# The abbreviation must be preceded by start-of-text, whitespace, or opening
# punctuation/dash (so "estudiantes." does not match "es."), and the period
# must be the last character of the text being tested. Covers Spanish,
# Portuguese, French, English and German titles plus "pág."/"p." page and
# "nº"/"n°" number abbreviations.
ABBREVIATION_END_RE = re.compile(
    r"(?i)(?:^|[\s(«“\"—–-])(?:sr|sra|srta|sres|srs|dr|dra|drs|mr|mrs|ms|mme|mlle|st|sto|sta|"
    r"prof|profa|ud|uds|vd|vds|hr|fr|nr|vs|av|p[áa]g|n[ºo°])\.$")
# Opening punctuation that belongs to the following sentence.
# (Spanish inverted ¿ and ¡, and opening guillemet/curly quote.)
OPENING_MARKS = "¿¡«“"


def split_sentences(text: str, nlp: Any, page_offsets: list[tuple[int, int]]) -> list[tuple[str, int]]:
    """Return sentence text and the PDF page where each sentence begins.

    spaCy's boundaries are repaired in two ways: opening marks such as "¿" that
    were left at the end of a sentence move to the next one, and a break is
    undone when it follows a common abbreviation or when the next part starts
    with a lowercase letter ("¿Quién está ahí? preguntó él.").

    Args:
        text: One paragraph of text (wrapped lines already joined).
        nlp: spaCy pipeline from ``load_sentence_model``.
        page_offsets: ``(char_offset, page_no)`` pairs from
            ``join_wrapped_lines``, sorted by offset; each marks where a
            visual line from ``page_no`` begins inside ``text``.

    Returns:
        ``(sentence_text, page_no)`` tuples in reading order. Empty sentences
        are skipped. ``page_no`` is 1 if no offsets were given.
    """
    # Work with mutable [start, end) character spans so boundaries can be moved.
    spans = [[sentence.start_char, sentence.end_char] for sentence in nlp(text).sents]
    # Pass 1: move trailing opening marks forward. spaCy sometimes ends a
    # sentence with "... dijo. ¿" and starts the next with "Quién ...".
    for index in range(len(spans) - 1):
        start, end = spans[index]
        # Position just after the last non-whitespace character of the span.
        cut = start + len(text[start:end].rstrip())
        # Walk back over any opening marks at the end.
        while cut > start and text[cut - 1] in OPENING_MARKS:
            cut -= 1
        if cut < end:
            # Shift the boundary: the marks (and the trailing whitespace)
            # become the start of the next span.
            spans[index][1] = cut
            spans[index + 1][0] = cut
    # Pass 2: merge spans that should not have been split.
    merged: list[list[int]] = []
    for start, end in spans:
        if merged:
            previous = text[merged[-1][0]:merged[-1][1]].rstrip()
            following = text[start:end].lstrip()
            # First alphabetic character, skipping quotes, dashes and the like.
            first_letter = next((char for char in following if char.isalpha()), "")
            # A previous span ending in "Sr." or a next span beginning in
            # lowercase (dialogue tags after ?/!) means one sentence.
            if previous and (ABBREVIATION_END_RE.search(previous) or first_letter.islower()):
                merged[-1][1] = end
                continue
        merged.append([start, end])

    # Pass 3: attach a page number to each sentence. Sentences and
    # page_offsets are both in text order, so a single forward-moving pointer
    # finds the last visual line starting at or before each sentence start.
    result: list[tuple[str, int]] = []
    line_index = 0
    for start, end in merged:
        sentence_text = text[start:end].strip()
        if not sentence_text:
            continue
        while (line_index + 1 < len(page_offsets) and
               page_offsets[line_index + 1][0] <= start):
            line_index += 1
        page_no = page_offsets[line_index][1] if page_offsets else 1
        result.append((sentence_text, page_no))
    return result


def join_wrapped_lines(lines: list[tuple[str, int]]) -> tuple[str, list[tuple[int, int]]]:
    """Rebuild a paragraph and retain page positions for its visual lines.

    Visual lines are joined with single spaces, except that a line ending in
    a letter followed by "-" is joined directly to the next line (dropping
    the hyphen) when that line starts with a letter, undoing layout
    hyphenation.

    Args:
        lines: ``(raw_line, page_no)`` pairs for one paragraph, in order. A
            paragraph may span a page break, so page numbers can differ.

    Returns:
        ``(paragraph_text, page_offsets)`` where ``page_offsets`` lists
        ``(char_offset, page_no)`` for the start of each non-empty line in
        the joined text, in increasing offset order.
    """
    result = ""
    page_offsets: list[tuple[int, int]] = []
    for raw_line, page_no in lines:
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line:
            continue
        # [\w\u00c0-\u024f] = word characters plus Latin-1 Supplement and
        # Latin Extended-A/B letters (accented letters), so "coraçã-" counts.
        if result and re.search(r"[\w\u00c0-\u024f]-$", result) and re.match(r"^[\w\u00c0-\u024f]", line):
            # A hyphen at a visual line end usually marks a word split by layout.
            # The line's text starts where the hyphen was (len(result) - 1).
            page_offsets.append((len(result) - 1, page_no))
            result = result[:-1] + line
        else:
            if result:
                result += " "
            page_offsets.append((len(result), page_no))
            result += line
    return result, page_offsets


# Publication details that mark a paragraph as front matter (copyright page,
# ISBN, edition/publisher/translator credits, legal deposit, URLs) in English,
# Spanish and Portuguese. Any paragraph matching this anywhere in the book is
# dropped (see is_front_matter_paragraph).
FRONT_MATTER_RE = re.compile(
    r"(?i)(?:\bcopyright\b|\bcopy\s*right\b|\ball rights reserved\b|"
    r"\btodos? os direitos reservados\b|\bdireitos autorais\b|"
    r"\bisbn\b|\b(?:first|second|third) edition\b|\bedici[oó]n\b|"
    r"\bedi[cç][aã]o\b|\bpublisher\b|\beditora\b|\btraducci[oó]n\b|"
    r"\btradu[cç][aã]o\b|\btranslated by\b|\btranslated from\b|"
    r"\bt[ií]tulo original\b|\bprinted in\b|\bimpresso\b|"
    r"\bcatalog(?:ing|ação|acion)\b|\bdep[oó]sito legal\b|https?://|www\.)"
)
# Stronger signals that page 1 as a whole is a title/copyright/contents page.
# When page 1 matches, every paragraph on it before the first chapter
# heading is skipped.
FRONT_MATTER_PAGE_RE = re.compile(
    r"(?i)\b(?:copyright|all rights reserved|todos os direitos reservados|"
    r"direitos autorais|isbn|t[ií]tulo original|translated by|tradu[cç][aã]o|"
    r"traducci[oó]n|sum[aá]rio|contents|table of contents|[íi]ndice)\b"
)


def is_front_matter_paragraph(paragraph: str, page_no: int, front_matter_page: bool,
                              story_started_on_page: bool) -> bool:
    """Skip publication details and pre-story text on a clearly identified title page.

    Args:
        paragraph: The joined paragraph text.
        page_no: 1-based page where the paragraph starts.
        front_matter_page: Whether that page matched ``FRONT_MATTER_PAGE_RE``
            (only ever true for page 1).
        story_started_on_page: Whether a chapter heading had already appeared
            on that page before the paragraph began.

    Returns:
        True if the paragraph should be omitted from the output.
    """
    return bool(FRONT_MATTER_RE.search(paragraph) or
                (page_no == 1 and front_matter_page and not story_started_on_page))


# Heading words for "chapter", "part" and "book" in the supported languages
# (Portuguese, Spanish, Italian, French, English, German).
CHAPTER_KEYWORD = (r"(?:cap[ií]tulo|capitolo|chapitre|chapter|kapitel|parte|partie|part|teil|"
                   r"livro|libro|livre|buch|book)")
# A heading keyword must be followed by a number ("Capítulo 3", "PARTE II",
# "CAPÍTULO UM", "Chapter Twenty-One") so that sentences which merely start
# with "Parte" or "Livro" are not mistaken for headings. Roman numerals must be
# uppercase so that words such as "di" or "mil" do not count.
# Spelled-out cardinal and ordinal numbers accepted after a heading keyword.
# Words shared between languages (e.g. "tres", "seis", "cinco") are listed
# once, under the first language that uses them.
_NUMBER_WORDS = (
    # Portuguese
    "um uma dois duas três tres quatro cinco seis sete oito nove dez onze doze treze catorze quatorze "
    "quinze dezesseis dezasseis dezessete dezassete dezoito dezenove dezanove vinte trinta quarenta "
    "cinquenta sessenta setenta oitenta noventa cem primeiro primeira segundo segunda terceiro terceira "
    # Spanish
    "uno dos cuatro siete ocho nueve diez once doce trece catorce quince dieciséis dieciseis diecisiete "
    "dieciocho diecinueve veinte veintiuno veintidós veintidos veintitrés veintitres veinticuatro "
    "veinticinco veintiséis veintiseis veintisiete veintiocho veintinueve treinta cuarenta cincuenta "
    "sesenta ochenta cien primero tercero "
    # English
    "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred first "
    "second third "
    # French
    "un une deux trois cinq huit neuf dix douze treize seize vingt trente quarante cinquante soixante "
    "premier première "
    # German
    "eins zwei drei vier fünf sechs sieben acht neun zehn elf zwölf "
    # Italian
    "due tre quattro sei sette otto dieci undici dodici"
).split()
# Regex alternation of all number words. Sorted longest first so that, e.g.,
# "dezesseis" is tried before "dez" and "seis"; re.escape guards against any
# special characters.
_NUMBER_WORD = "(?:" + "|".join(sorted(map(re.escape, set(_NUMBER_WORDS)), key=len, reverse=True)) + ")"
# A chapter number: 1-4 digits, an uppercase Roman numeral ((?-i:...) turns
# off case-insensitivity locally), or one or more number words joined by
# spaces/hyphens and an optional conjunction ("vinte e um", "twenty-one", "vingt et un"). Compound German forms such
# as "einundzwanzig" are not covered.
CHAPTER_NUMBER = (rf"(?:\d{{1,4}}|(?-i:[IVXLCDM]+)|{_NUMBER_WORD}"
                  rf"(?:[\s-]+(?:e|y|and|et|und)?[\s-]*{_NUMBER_WORD})*)")
# A whole line that is a chapter heading. Either:
#   * keyword + number, an optional trailing period, then optionally a
#     separator (. : — – -) and a short title of up to 80 characters
#     ("Capítulo 3: A Viagem"); or
#   * a standalone section word: prologue, epilogue, preface, introduction,
#     foreword/afterword in the supported languages.
CHAPTER_RE = re.compile(
    rf"(?i)^\s*(?:{CHAPTER_KEYWORD}\s+{CHAPTER_NUMBER}\b\.?(?:\s*[.:—–-]\s*.{{1,80}})?"
    r"|(?:pr[oó]logo|ep[ií]logo|pref[aá]cio|prefacio|introdu[cç][aã]o|introducci[oó]n|prologue|"
    r"epilogue|pr[ée]face|introduction|vorwort|nachwort))\s*$"
)
# Keyword + number with nothing else on the line ("CAPÍTULO UM"). Used with
# fullmatch, so no anchors are needed. Such labels are often followed by the
# chapter title on the next line.
STANDALONE_CHAPTER_RE = re.compile(rf"(?i)\s*{CHAPTER_KEYWORD}\s+{CHAPTER_NUMBER}\.?\s*")


def looks_like_chapter_number(line: str) -> bool:
    """Recognize standalone chapter labels whose title is printed on the next line.

    Args:
        line: One stripped line of page text.

    Returns:
        True if the whole line is just a heading keyword plus number.
    """
    return bool(STANDALONE_CHAPTER_RE.fullmatch(line))


def looks_like_chapter_title(line: str) -> bool:
    """Whether the line after a chapter label is a title rather than the opening text.

    Titles are short, start with a capital (or a digit/quote), and do not end
    like a sentence. Body text such as "Era una noche oscura." is rejected.

    Args:
        line: The candidate line, whitespace already collapsed.

    Returns:
        True if the line should be appended to the chapter label.
    """
    # Over 80 characters or ending in sentence/clause punctuation -> body text.
    if len(line) > 80 or re.search(r"[.!?…;:,]$", line):
        return False
    first_letter = next((char for char in line if char.isalpha()), "")
    # A line with no letters at all (e.g. a date) is accepted as a title.
    return not first_letter or first_letter.isupper()


def load_pymupdf() -> Any:
    """Import PyMuPDF on first use so --help works without it installed.

    Side effects:
        Sets the module-level ``pymupdf`` global, which other functions use.

    Returns:
        The ``pymupdf`` module.

    Raises:
        RuntimeError: If PyMuPDF is not installed.
    """
    global pymupdf
    if pymupdf is None:
        try:
            import pymupdf as module
        except ImportError as exc:
            raise RuntimeError(
                "Missing dependency: PyMuPDF. Install it with: python -m pip install pymupdf") from exc
        pymupdf = module
    return pymupdf


def accept_guess(field: str, guess: str, extra: str = "") -> str:
    """Non-interactive choice: keep each detected value as-is.

    Default ``choose`` callback for ``convert_pdf``; matches the
    ``(field, guess, extra) -> str`` signature of ``prompt_choice``.

    Args:
        field: Field name (unused).
        guess: Detected value.
        extra: Extra context such as the difficulty rationale (unused).

    Returns:
        ``guess`` unchanged.
    """
    return guess


def env_key(name: str) -> str:
    """Return an API key from the environment, or ``""`` if unset.

    Default ``get_key`` callback for ``convert_pdf``; never prompts.

    Args:
        name: Environment variable name, e.g. ``"OPENAI_API_KEY"``.

    Returns:
        The stripped value, or an empty string.
    """
    return os.getenv(name, "").strip()


def convert_pdf(pdf_path: Path, out_path: Path, *, model: str = "gpt-4o-mini",
                ocr_language: str = "eng",
                choose: Callable[[str, str, str], str] = accept_guess,
                get_key: Callable[[str], str] = env_key) -> dict[str, Any]:
    """Convert a PDF to reader JSONL and return the book metadata record.

    ``choose(field, guess, extra)`` decides the final value of each book field
    (title, author, language, variety, difficulty); ``extra`` carries the AI's
    difficulty rationale. ``get_key(name)`` supplies OPENAI_API_KEY and, only
    for scanned PDFs, OCR_SPACE_API_KEY. The defaults never prompt, so this is
    safe to call from a server.

    Args:
        pdf_path: Input PDF.
        out_path: Destination ``.jsonl`` file (parent dirs are created).
        model: OpenAI model for metadata and difficulty estimates.
        ocr_language: OCR.space language code, used only for scanned PDFs.
        choose: Callback that finalizes each field (see above).
        get_key: Callback that returns an API key by name, or ``""``.

    Returns:
        The metadata dict written as the file's first record.

    Raises:
        RuntimeError: For missing dependencies or keys, unsupported language,
            failed API calls, or when no sentences could be extracted.

    Side effects:
        Network calls to OpenAI (and possibly OCR.space); writes ``out_path``;
        prints progress to stderr. The document is always closed.
    """
    load_pymupdf()
    doc = pymupdf.open(pdf_path)
    try:
        with charge_context(f"PDF import: {pdf_path.name}"):
            return _convert_document(doc, pdf_path, out_path, model, ocr_language, choose, get_key)
    finally:
        doc.close()


def _convert_document(doc: Any, pdf_path: Path, out_path: Path, model: str, ocr_language: str,
                      choose: Callable[[str, str, str], str],
                      get_key: Callable[[str], str]) -> dict[str, Any]:
    """Do the work of ``convert_pdf`` on an already-open document.

    Steps: extract (or OCR) page text; determine title, author and language
    (local guesses refined by AI, then confirmed via ``choose``); load the
    sentence splitter; estimate difficulty; walk every line of every page to
    build paragraphs, chapter labels and sentence records; write the JSONL.

    Args:
        doc: Open PyMuPDF document (the caller closes it).
        pdf_path, out_path, model, ocr_language, choose, get_key: As in
            ``convert_pdf``.

    Returns:
        The book metadata record.

    Raises:
        RuntimeError: See ``convert_pdf``.
    """
    page_texts = [clean_page_text(page.get_text("text")) for page in doc]
    extracted_char_count = sum(len(re.sub(r"\s", "", text)) for text in page_texts)
    # Treat the PDF as text-based once extraction finds meaningful text anywhere.
    # This avoids uploading even isolated short/blank pages from a parsable PDF.
    # 35 non-whitespace characters is roughly a short title page: below that,
    # the PDF is almost certainly a scan with no text layer.
    has_parsable_text = extracted_char_count >= 35
    if not has_parsable_text:
        pages_to_ocr = list(range(len(page_texts)))
        api_key = get_key("OCR_SPACE_API_KEY")
        if not api_key:
            raise RuntimeError("This PDF has no meaningful extractable text and needs OCR, but no OCR.space API key was provided.")
        page_texts_by_number = ocr_pages(doc, pages_to_ocr, api_key, ocr_language)
        for page_no, text in page_texts_by_number.items():
            page_texts[page_no] = text
    # Pages joined with a blank line, matching the paragraph-break convention.
    book_text = "\n\n".join(page_texts)
    title_guess, author_guess = guess_title_author(doc, book_text, pdf_path)
    api_key = get_key("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("An OPENAI_API_KEY is required for metadata and difficulty estimates.")
    try:
        ai_title, ai_author, ai_language = infer_book_metadata(doc, book_text, pdf_path, model, api_key)
        # AI answers override local guesses only when confident (non-None).
        if ai_title:
            title_guess = ai_title
        if ai_author:
            author_guess = ai_author
        language_guess = ai_language or "Unknown"
    except (RuntimeError, ValueError, TypeError, KeyError) as exc:
        # The metadata call is best-effort: fall back to local guesses. (The
        # difficulty call below is not wrapped and will still fail hard.)
        print(f"Metadata AI guess unavailable; using PDF/text guesses: {exc}", file=sys.stderr)
        language_guess = "Unknown"
    title = choose("title", title_guess, "")
    author = choose("author", author_guess, "")
    language = choose("language", language_guess, "")
    # Load the splitter right after the language is chosen so an unsupported
    # language fails before the (paid) difficulty request.
    nlp = load_sentence_model(language)
    variety = choose("variety", "", "")
    difficulty, rationale = infer_difficulty(book_text, language or "the target language", model, api_key)
    chosen_difficulty = choose("difficulty", difficulty, rationale).strip().lower()
    # Ignore an invalid override and keep the AI's value.
    if chosen_difficulty in {"easy", "medium", "hard"}:
        difficulty = chosen_difficulty

    # First JSONL record. Empty values and the "Unknown" author placeholder
    # are stored as null. Rights status is unknown for user-supplied PDFs.
    metadata = {
        "record_type": "book",
        "title": title or None,
        "author": author if author != "Unknown" else None,
        "language": language or None,
        "language_variety": variety or None,
        "difficulty": difficulty,
        "difficulty_rationale": rationale,
        "rights_status": "unknown",
        "source_pdf": pdf_path.name,
        "page_count": len(doc),
    }
    records: list[dict[str, Any]] = [metadata]
    # State for the line walk below. Indexes are 1-based and run across the
    # whole book. The chapter label is "Unlabeled" until a heading is seen.
    sentence_index = 0
    paragraph_index = 0
    current_chapter = "Unlabeled"
    # Lines collected for the paragraph in progress, with their page numbers.
    paragraph_lines: list[tuple[str, int]] = []
    # Facts about the page where the paragraph in progress began; they decide
    # whether it is front matter when it is flushed.
    paragraph_page_no: int | None = None
    paragraph_front_matter_page = False
    paragraph_story_started = False

    def flush_paragraph() -> None:
        """Emit sentence records for the paragraph in progress and reset it.

        Joins ``paragraph_lines``, drops the paragraph if it is front matter,
        otherwise splits it into sentences and appends one record per
        sentence to ``records`` with the current chapter label. Always clears
        the pending paragraph state. Safe to call when nothing is pending.
        """
        nonlocal sentence_index, paragraph_index, paragraph_page_no, paragraph_front_matter_page, paragraph_story_started
        paragraph, page_offsets = join_wrapped_lines(paragraph_lines)
        paragraph_lines.clear()
        if not paragraph:
            paragraph_page_no = None
            paragraph_front_matter_page = False
            paragraph_story_started = False
            return
        page_no_for_paragraph = paragraph_page_no or 1
        paragraph_page_no = None
        if is_front_matter_paragraph(
                paragraph, page_no_for_paragraph,
                paragraph_front_matter_page, paragraph_story_started):
            paragraph_front_matter_page = False
            paragraph_story_started = False
            return
        paragraph_front_matter_page = False
        paragraph_story_started = False
        # Only paragraphs that are kept get a paragraph index.
        paragraph_index += 1
        for sentence, sentence_page in split_sentences(paragraph, nlp, page_offsets):
            sentence_index += 1
            records.append({
                "record_type": "sentence",
                "sentence_index": sentence_index,
                "paragraph_index": paragraph_index,
                "chapter": current_chapter,
                "page": sentence_page,
                "text": sentence,
            })

    # Walk the book line by line. A blank line ends a paragraph; a page break
    # by itself does not, so paragraphs can continue across pages.
    for page_no, page_text in enumerate(page_texts, start=1):
        lines = page_text.splitlines()
        # Only page 1 can be treated wholesale as a title/copyright page.
        front_matter_page = page_no == 1 and bool(FRONT_MATTER_PAGE_RE.search(page_text))
        # Becomes True once a chapter heading appears on this page.
        story_started_on_page = False
        # Becomes True at the first real content line on this page; until
        # then, blank lines (e.g. after a running header) do not end a
        # paragraph carried over from the previous page.
        seen_page_content = False
        # Indexes of lines consumed as a chapter title by the look-ahead below.
        title_line_indexes: set[int] = set()
        for line_index, raw_line in enumerate(lines):
            if line_index in title_line_indexes:
                # Already used as the chapter title; don't repeat it as text.
                continue
            line = raw_line.strip()
            if not line:
                # Ignore the whitespace between a running page number and the
                # text at the top of the page. A pending paragraph from the
                # previous page may continue immediately after that header.
                if seen_page_content:
                    flush_paragraph()
                continue
            if CHAPTER_RE.match(line) or looks_like_chapter_number(line):
                # A heading always ends the previous paragraph, which keeps the
                # old chapter label because it is flushed before the update.
                flush_paragraph()
                seen_page_content = True
                story_started_on_page = True
                current_chapter = re.sub(r"\s+", " ", line)
                # Many editions put the chapter title on the line immediately
                # after a standalone label (for example, "CAPÍTULO UM" followed
                # by "O Menino Que Sobreviveu"). Keep the useful title with it.
                if looks_like_chapter_number(line):
                    # Look at most three lines ahead on the same page.
                    for offset, following in enumerate(lines[line_index + 1:line_index + 4], start=line_index + 1):
                        candidate = re.sub(r"\s+", " ", following).strip()
                        if not candidate:
                            continue
                        # Another heading: no title for this label.
                        if CHAPTER_RE.match(candidate) or looks_like_chapter_number(candidate):
                            break
                        # Skip a page number such as "12" or "[12]".
                        if re.fullmatch(r"[\[({]?\d{1,4}[\])}]?", candidate):
                            continue
                        if looks_like_chapter_title(candidate):
                            current_chapter += " — " + candidate
                            title_line_indexes.add(offset)
                        # The first real line decides; stop either way.
                        break
                continue
            # Drop common running page-number lines, but retain page position in records.
            # Matches 1-4 digits, optionally in (), [] or {}.
            if re.fullmatch(r"[\[({]?\d{1,4}[\])}]?", line):
                continue
            seen_page_content = True
            # First line of a new paragraph: remember where it started.
            if paragraph_page_no is None:
                paragraph_page_no = page_no
                paragraph_front_matter_page = front_matter_page
                paragraph_story_started = story_started_on_page
            paragraph_lines.append((line, page_no))
    # Flush the final paragraph, which has no following page or blank line.
    flush_paragraph()
    if sentence_index == 0:
        raise RuntimeError("No sentences were extracted. Check OCR output and PDF quality.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Write to a temporary file first so a failed conversion never leaves a
    # partial book where the library would pick it up.
    tmp_path = out_path.with_name(out_path.name + ".part")
    with tmp_path.open("w", encoding="utf-8") as f:
        for record in records:
            # ensure_ascii=False keeps accented text readable in the file.
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    # Path.replace is an atomic rename on the same filesystem.
    tmp_path.replace(out_path)
    print(f"Wrote {sentence_index} sentences to {out_path}", file=sys.stderr)
    return metadata


def prompt_choice(field: str, guess: str, extra: str) -> str:
    """Interactive choice used by the command line.

    The ``choose`` callback passed to ``convert_pdf`` by ``main``. Prints a
    one-time instruction before the first field (title).

    Args:
        field: One of ``title``, ``author``, ``language``, ``variety``,
            ``difficulty``.
        guess: Detected value offered as the default.
        extra: For ``difficulty``, the AI's rationale (shown to the user).

    Returns:
        The user's entry, or ``guess`` when they press Enter. ``variety``
        has no default and returns ``""`` when skipped.
    """
    if field == "title":
        print("Enter book details; press Enter to accept a guess or leave a field unspecified.")
    if field in {"title", "author", "language"}:
        labels = {"title": "Title", "author": "Author", "language": "Book language"}
        return prompt_value(labels[field], guess)
    if field == "variety":
        return input("Language variety or dialect (optional): ").strip()
    if field == "difficulty":
        print(f"AI difficulty estimate: {guess} ({extra})")
        entered = input("Override difficulty? [easy/medium/hard, Enter to accept]: ").strip().lower()
        return entered or guess
    return guess


def prompt_key(name: str) -> str:
    """Return an API key from the environment, or prompt for it (hidden input).

    The ``get_key`` callback used by the command line.

    Args:
        name: Environment variable name of the key.

    Returns:
        The key, or ``""`` if the user enters nothing.
    """
    prompts = {"OCR_SPACE_API_KEY": "OCR.space API key (needed for scanned pages): ",
               "OPENAI_API_KEY": "OpenAI API key for metadata and difficulty estimates: "}
    return env_key(name) or getpass.getpass(prompts.get(name, f"{name}: ")).strip()


def main() -> int:
    """Command-line entry point.

    Parses arguments, checks that PyMuPDF is importable, and converts the PDF
    with interactive prompts. Output defaults to ``<pdf>.jsonl`` beside the PDF.

    Returns:
        Process exit status: 0 on success, 2 if PyMuPDF is missing.
        (argparse exits with status 2 itself for a missing PDF.)

    Raises:
        RuntimeError, json.JSONDecodeError: From the conversion; reported by
            the ``__main__`` block below.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path, help="Path to the book PDF")
    parser.add_argument("-o", "--output", type=Path, help="JSONL output path (default: beside the PDF)")
    parser.add_argument("--model", default="gpt-4o-mini", help="OpenAI model for difficulty estimation")
    parser.add_argument("--ocr-language", default="eng", help="OCR.space language code (default: eng); used only for scanned PDFs")
    args = parser.parse_args()
    # Import PyMuPDF only after parsing so --help works without it.
    try:
        load_pymupdf()
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 2
    pdf_path = args.pdf.expanduser().resolve()
    if not pdf_path.is_file():
        parser.error(f"PDF not found: {pdf_path}")
    out_path = args.output.expanduser().resolve() if args.output else pdf_path.with_suffix(".jsonl")
    convert_pdf(pdf_path, out_path, model=args.model, ocr_language=args.ocr_language,
                choose=prompt_choice, get_key=prompt_key)
    return 0


if __name__ == "__main__":
    # Turn expected failures into a one-line error and exit status 1 rather
    # than a traceback.
    try:
        raise SystemExit(main())
    except (RuntimeError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
