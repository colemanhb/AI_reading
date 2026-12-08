#!/usr/bin/env python3
"""Download a Project Gutenberg plain-text ebook and convert it to reader JSONL.

Usage: python gutenberg_to_jsonl.py BOOK_ID [--output path/to/book.jsonl]

The importer uses a simple punctuation-based sentence splitter so it works
for Gutenberg books in any language without language-specific NLP packages.
Like the PDF importer, it asks an OpenAI model to rate the book easy, medium,
or hard (``pdf_to_book_jsonl.infer_difficulty``), so OPENAI_API_KEY must be set.

Role in the project: this is the Gutenberg counterpart of
``pdf_to_book_jsonl.py``. ``ebook_reader.py`` calls ``convert`` when a learner
picks a book from the catalog (see ``gutenberg_catalog.py``), and the result
is read by ``sentence_reader.SentenceReader``. By default the file is written
to ``library/gutenberg_<ID>.jsonl``.

Output format (one JSON object per line)::

    {"record_type": "book", "title": ..., "author": ..., "language": "pt", ...}
    {"record_type": "sentence", "sentence_index": 1, "paragraph_index": 1,
     "chapter": "Chapter I", "text": "..."}
    ...

``sentence_index`` and ``paragraph_index`` are 1-based and count only body
text (headings are not counted).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from charges import charge_context
from gutenberg_catalog import LANGUAGE_NAMES
from pdf_to_book_jsonl import infer_difficulty

# OpenAI model for the difficulty estimate (the PDF importer's default).
DIFFICULTY_MODEL = "gpt-4o-mini"

# Identifies this client to gutenberg.org, which may block requests that send
# the default Python User-Agent.
USER_AGENT = "LanguageReadingProject/1.0 (personal ebook reader)"
# Namespace prefixes used in Gutenberg's per-book RDF/XML metadata, for
# ElementTree's find()/findall() path syntax (e.g. "dcterms:title").
RDF_NS = {
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "dc": "http://purl.org/dc/elements/1.1/",
    "dcterms": "http://purl.org/dc/terms/",
    "pgterms": "http://www.gutenberg.org/2009/pgterms/",
}
# A paragraph that is entirely a heading (case-insensitive), either:
#   * "chapter|book|part|volume|act" + a numeral (digits or Roman letters
#     i/v/x/l/c/d/m) or a short word/title of up to ~31 characters
#     (e.g. "Chapter 12", "Part III", "Book One"), or
#   * "prologue|epilogue|preface|introduction|appendix", optionally followed
#     by up to 50 more characters (e.g. "Appendix A: Notes").
# The keywords are English, so non-English headings are mostly caught by the
# all-caps rule in ``convert`` instead.
CHAPTER_RE = re.compile(
    r"(?i)^(?:(?:chapter|book|part|volume|act)\s+(?:[\divxlcdm]+|[a-z][\w -]{0,30})|"
    r"(?:prologue|epilogue|preface|introduction|appendix)(?:\s+.{1,50})?)$"
)
# A sentence end: one or more terminal marks (Latin . ! ?, CJK full-width
# 。！？, Arabic ؟), then any closing quotes/brackets (" ' ’ ” » ） ) ]) so they
# stay with their sentence, then whitespace or end of text. Requiring trailing
# whitespace avoids splitting inside "3.14" or "e.g.x"; abbreviations such as
# "Mr. Smith" are still split (an accepted limitation).
SENTENCE_RE = re.compile(r"[.!?。！？؟]+[\"'’”»）)\]]*(?:\s+|$)")


def fetch(url: str, timeout: int = 60) -> bytes:
    """GET a URL from Project Gutenberg and return the raw response body.

    Args:
        url: URL to fetch.
        timeout: Socket timeout in seconds.

    Returns:
        The response bytes.

    Raises:
        RuntimeError: On an HTTP error status or network failure.
    """
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Project Gutenberg returned HTTP {exc.code} for {url}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach Project Gutenberg: {exc.reason}") from exc


def download_text(book_id: int) -> tuple[str, str]:
    """Fetch the standard UTF-8 text edition, with a legacy URL fallback.

    Args:
        book_id: Numeric Gutenberg ebook ID.

    Returns:
        ``(text, url)``: the decoded book text and the URL it came from.

    Raises:
        RuntimeError: If every candidate URL fails (message lists each error).
    """
    # Tried in order: the current cache URL, the "ebooks" redirect, and two
    # older /files/ layouts ("-0" was the UTF-8 file, the bare name often an
    # older 8-bit encoding) still used by some books.
    urls = [
        f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt",
        f"https://www.gutenberg.org/ebooks/{book_id}.txt.utf-8",
        f"https://www.gutenberg.org/files/{book_id}/{book_id}-0.txt",
        f"https://www.gutenberg.org/files/{book_id}/{book_id}.txt",
    ]
    errors = []
    for url in urls:
        try:
            content = fetch(url)
            # "utf-8-sig" drops a leading BOM; old non-UTF-8 files are
            # assumed to be Windows-1252, the most common legacy encoding.
            try:
                return content.decode("utf-8-sig"), url
            except UnicodeDecodeError:
                return content.decode("cp1252"), url
        except RuntimeError as exc:
            errors.append(str(exc))
    raise RuntimeError("Could not download the plain-text edition. " + " ".join(errors))


def metadata_from_rdf(book_id: int) -> dict[str, Any]:
    """Read title, creator, and language from Gutenberg's per-book RDF.

    Metadata is best-effort: any download or parse failure yields ``{}`` and
    ``convert`` falls back to a generic title.

    Args:
        book_id: Numeric Gutenberg ebook ID.

    Returns:
        ``{"title", "author", "language"}`` (values may be None), or ``{}``.
    """
    try:
        root = ET.fromstring(fetch(f"https://www.gutenberg.org/ebooks/{book_id}.rdf"))
    except (RuntimeError, ET.ParseError):
        return {}
    # Locate the element describing the ebook. Modern RDF uses
    # <pgterms:ebook>; fall back to an rdf:Description about "ebooks/<id>",
    # and finally to the first rdf:Description of any kind.
    ebook = root.find(".//pgterms:ebook", RDF_NS)
    if ebook is None:
        ebook = root.find(".//rdf:Description[@rdf:about='ebooks/" + str(book_id) + "']", RDF_NS)
    if ebook is None:
        ebook = next(iter(root.findall(".//rdf:Description", RDF_NS)), None)
    if ebook is None:
        return {}

    def first_text(path: str) -> str | None:
        """Return the whitespace-normalized text of the first match of ``path`` under the ebook, or None."""
        node = ebook.find(path, RDF_NS)
        if node is None:
            return None
        # itertext() includes text of nested children; split/join collapses
        # newlines and indentation from the XML into single spaces.
        value = " ".join("".join(node.itertext()).split())
        return value or None

    # Try a plain-text creator first; otherwise dig into the structured agent
    # record (<dcterms:creator><pgterms:agent><pgterms:name>...).
    author = first_text("dcterms:creator") or first_text("dc:creator")
    if not author:
        creator = ebook.find("dcterms:creator/pgterms:agent", RDF_NS)
        if creator is None:
            creator = ebook.find("dcterms:creator/rdf:Description", RDF_NS)
        if creator is not None:
            author_node = creator.find("pgterms:name", RDF_NS)
            if author_node is None:
                author_node = creator.find("dcterms:name", RDF_NS)
            if author_node is not None:
                author = " ".join("".join(author_node.itertext()).split()) or None
    # Language is usually <dcterms:language><rdf:Description><rdf:value>en
    # (sometimes given as an rdf:resource URI instead of text).
    language_node = ebook.find("dcterms:language/rdf:Description/rdf:value", RDF_NS)
    language = None
    if language_node is not None:
        language = (language_node.get("{http://www.w3.org/1999/02/22-rdf-syntax-ns#}resource")
                    or " ".join("".join(language_node.itertext()).split()))
    # Keep only the last path segment, so a URI like ".../iso639-1/pt" -> "pt".
    language = (language.rsplit("/", 1)[-1] if language else first_text("dc:language"))
    return {"title": first_text("dcterms:title") or first_text("dc:title"),
            "author": author, "language": language}


def extract_body(text: str) -> str:
    """Remove Gutenberg's standard catalog/license wrapper around the book.

    Gutenberg texts wrap the book between marker lines such as
    ``*** START OF THE PROJECT GUTENBERG EBOOK ... ***`` and
    ``*** END OF THE PROJECT GUTENBERG EBOOK ... ***``. Everything before the
    start marker and from the end marker onward is dropped. If no marker is
    found, that side of the text is left as is.

    Args:
        text: The full downloaded text file.

    Returns:
        The book body, stripped of surrounding whitespace.
    """
    # (?im): case-insensitive, and ^/$ match at each line. The pattern is a
    # whole line of the form "*** start of [the] [project] gutenberg ... ***".
    start = re.search(r"(?im)^\s*\*{3}\s*start of (?:the )?(?:project )?gutenberg.*?\*{3}\s*$", text)
    if start:
        text = text[start.end():]
    else:
        # Some editions use a slightly different marker; avoid including catalog
        # material when a recognizable start marker is present.
        start = re.search(r"(?im)^\s*\*{3}\s*start of .+?\*{3}\s*$", text)
        if start:
            text = text[start.end():]
    # Same two-step approach for the end marker and license that follows it.
    end = re.search(r"(?im)^\s*\*{3}\s*end of (?:the )?(?:project )?gutenberg.*?\*{3}\s*$", text)
    if end:
        text = text[:end.start()]
    else:
        end = re.search(r"(?im)^\s*\*{3}\s*end of .+?\*{3}\s*$", text)
        if end:
            text = text[:end.start()]
    return text.strip()


def normalize_paragraph(raw: str) -> str:
    """Join a hard-wrapped paragraph into a single line of text.

    Args:
        raw: One paragraph as it appears in the text file (may span lines).

    Returns:
        The paragraph on one line with whitespace collapsed, or ``""`` if it
        is blank.
    """
    lines = [re.sub(r"\s+", " ", line).strip() for line in raw.splitlines()]
    lines = [line for line in lines if line]
    if not lines:
        return ""
    # Gutenberg text files wrap prose at a fixed column. Join wrapped lines,
    # while retaining a hyphen where the source may contain a real compound.
    # (A trailing "-" before a lowercase line is joined with no space, so
    # "well-" + "known" becomes "well-known".)
    result = lines[0]
    for line in lines[1:]:
        if result.endswith("-") and line[:1].islower():
            result += line
        else:
            result += " " + line
    return result


def split_sentences(paragraph: str) -> list[str]:
    """Split prose at sentence punctuation, preserving punctuation and quotes.

    Args:
        paragraph: A single normalized paragraph.

    Returns:
        The sentences in order; trailing text without terminal punctuation is
        kept as a final sentence.
    """
    result = []
    start = 0
    # Each match ends a sentence; the sentence runs from the previous end to
    # this match's end (including the punctuation and closing quotes).
    for match in SENTENCE_RE.finditer(paragraph):
        end = match.end()
        sentence = paragraph[start:end].strip()
        if sentence:
            result.append(sentence)
        start = end
    remainder = paragraph[start:].strip()
    if remainder:
        result.append(remainder)
    return result


def rate_difficulty(text: str, language_code: str | None, model: str = DIFFICULTY_MODEL,
                    api_key: str | None = None) -> tuple[str, str]:
    """Rate a Gutenberg book easy, medium, or hard, as the PDF importer does.

    Args:
        text: The book's body text (samples are taken by ``infer_difficulty``).
        language_code: Gutenberg language code such as "de"; shown to the
            model by name ("German") when known.
        model: OpenAI model name.
        api_key: OpenAI API key; defaults to the OPENAI_API_KEY variable.

    Returns:
        ``(difficulty, rationale)`` from ``infer_difficulty``.

    Raises:
        RuntimeError: If no API key is available or the request fails.
    """
    key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "").strip()
    language = LANGUAGE_NAMES.get(language_code or "", language_code or "the target language")
    return infer_difficulty(text, language, model, key, action="Gutenberg import: rate difficulty")


def convert(book_id: int, output: Path) -> int:
    """Download a Gutenberg book and write it as reader JSONL.

    Args:
        book_id: Numeric Gutenberg ebook ID.
        output: Destination JSONL path (parent directories are created).

    Returns:
        The number of sentence records written.

    Raises:
        RuntimeError: If the download fails, no body text/sentences are
            found, or the difficulty estimate fails (e.g. no OPENAI_API_KEY).
        ValueError: If the model's difficulty reply is not valid JSON.
        OSError: If the output file cannot be written.
    """
    text, source_url = download_text(book_id)
    metadata = metadata_from_rdf(book_id)
    body = extract_body(text)
    if not body:
        raise RuntimeError("No book text found between Project Gutenberg text markers.")

    # Rated before parsing so a missing key or failed request fails fast and
    # never leaves a book file behind. Charges are grouped under this import.
    with charge_context(f"Gutenberg import: {metadata.get('title') or book_id}"):
        difficulty, rationale = rate_difficulty(body, metadata.get("language"))

    # Book metadata record. Language variety is unknown for Gutenberg books.
    records: list[dict[str, Any]] = [{
        "record_type": "book",
        "title": metadata.get("title") or f"Project Gutenberg ebook {book_id}",
        "author": metadata.get("author"),
        "language": metadata.get("language"),
        "language_variety": None,
        "difficulty": difficulty,
        "difficulty_rationale": rationale,
        "rights_status": "Project Gutenberg edition; check local copyright status",
        "source": "Project Gutenberg",
        "source_id": book_id,
        "source_url": f"https://www.gutenberg.org/ebooks/{book_id}",
        "text_url": source_url,
    }]
    # Label used before the first detected heading (same as the PDF converter
    # and SentenceReader's default).
    chapter = "Unlabeled"
    sentence_index = 0
    paragraph_index = 0
    # Paragraphs are separated by one or more blank lines (lines that are
    # empty or whitespace-only). "\r" is removed first so CRLF files work.
    for raw_paragraph in re.split(r"\n\s*\n+", body.replace("\r", "")):
        paragraph = normalize_paragraph(raw_paragraph)
        if not paragraph:
            continue
        # Standalone short headings are chapter labels; avoid treating prose as
        # headings by requiring a recognized label or all-uppercase short line.
        if CHAPTER_RE.fullmatch(paragraph) or (
            len(paragraph) <= 80 and paragraph.isupper() and any(c.isalpha() for c in paragraph)
        ):
            # Convert ALL-CAPS headings to title case for display.
            chapter = paragraph.title() if paragraph.isupper() else paragraph
            continue
        paragraph_index += 1
        for sentence in split_sentences(paragraph):
            sentence_index += 1
            records.append({
                "record_type": "sentence",
                "sentence_index": sentence_index,
                "paragraph_index": paragraph_index,
                "chapter": chapter,
                "text": sentence,
            })
    if sentence_index == 0:
        raise RuntimeError("No sentences were extracted from the downloaded book.")

    # Written only after parsing succeeds, so a failure never leaves a
    # partial book file behind.
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as target:
        for record in records:
            target.write(json.dumps(record, ensure_ascii=False) + "\n")
    return sentence_index


def main() -> int:
    """Command-line entry point: convert one Gutenberg book by ID.

    Returns:
        Process exit code: 0 on success, 1 on a download, difficulty-estimate, or file error.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("book_id", type=int, help="Numeric Project Gutenberg ebook ID")
    parser.add_argument("-o", "--output", type=Path, help="Output JSONL path")
    args = parser.parse_args()
    if args.book_id <= 0:
        parser.error("book_id must be a positive integer")
    # Default destination: the project's library/ folder, where
    # ebook_reader.py discovers books.
    output = args.output or Path(__file__).resolve().parent / "library" / f"gutenberg_{args.book_id}.jsonl"
    try:
        count = convert(args.book_id, output.expanduser().resolve())
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {count} sentences to {output.expanduser().resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
