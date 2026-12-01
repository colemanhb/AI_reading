"""The local book library: finding books and saving uploaded PDFs.

Every book the reader can open is a sentence JSONL file (see README.md,
"JSONL structure"): the first non-blank line is a ``{"record_type": "book",
...}`` metadata record and each later line is one sentence record. This
module owns the on-disk ``library/`` folder that holds those files.

It is used by:

* ``ebook_reader.py`` -- calls :func:`discover_books` at startup to build the
  library screen, and :func:`reserve_upload_paths` when the browser uploads a
  PDF that ``pdf_to_book_jsonl.convert_pdf`` then converts into a JSONL book.
* ``pages.py`` -- reads :data:`MAX_PDF_UPLOAD_BYTES` and
  :data:`PDF_UPLOAD_LANGUAGES` to render the upload form and enforce the size
  limit client-side as well.

Sidecar files that the reader writes next to a book (``*.ebook.progress.json``,
``*.ebookview.json``, ``*.ebook_embeddings.json``) do not end in ``.jsonl`` and
are therefore never mistaken for books.
"""
from __future__ import annotations

import json
import re
import threading
from pathlib import Path


# Folder (next to this source file, not the current working directory) where
# downloaded Gutenberg books and uploaded PDFs, plus their converted JSONL,
# are stored. Resolving via __file__ lets the reader be started from anywhere.
LIBRARY_DIRECTORY = Path(__file__).resolve().parent / "library"

# Largest PDF upload accepted, in bytes (200 MiB). The server checks the
# request's Content-Length against this before reading the body, and the
# upload page checks the file size in JavaScript before sending it.
MAX_PDF_UPLOAD_BYTES = 200 * 1024 * 1024

# The PDF converter's sentence splitter supports these languages; the values
# are OCR.space language codes, used only when a PDF is a scanned image.
PDF_UPLOAD_LANGUAGES = {"Spanish": "spa", "Portuguese": "por", "French": "fre",
                        "German": "ger", "Italian": "ita", "English": "eng"}
# (The keys double as the language names shown in the upload form's dropdown
# and as the only values the /upload-pdf endpoint accepts for "language".)

# The HTTP server is threaded (ThreadingHTTPServer), so two uploads could race
# to claim the same file name. This lock serializes the "check name, create
# file" sequence in reserve_upload_paths.
_UPLOAD_NAME_LOCK = threading.Lock()


# A library entry: (path, title, author, language, difficulty). ``language``
# is the metadata's raw value ("es", "Spanish", ...) and ``difficulty`` is
# "easy", "medium" or "hard"; either is "" when the metadata lacks it.
BookEntry = tuple[Path, str, str, str, str]


def book_entry(path: Path, metadata: dict) -> BookEntry:
    """Build a library entry from a book's metadata record.

    Args:
        path: The book's JSONL file.
        metadata: Its first-line ``{"record_type": "book", ...}`` record.

    Returns:
        ``(path, title, author, language, difficulty)``; title falls back to
        the file stem, the others to "". Unknown difficulties become "".
    """
    difficulty = str(metadata.get("difficulty") or "").strip().lower()
    return (path, str(metadata.get("title") or path.stem), str(metadata.get("author") or ""),
            str(metadata.get("language") or "").strip(),
            difficulty if difficulty in {"easy", "medium", "hard"} else "")


def discover_books(root: Path) -> list[BookEntry]:
    """Find every readable book JSONL file under ``root``.

    Walks ``root`` recursively for ``*.jsonl`` files and keeps only those whose
    first non-blank line is a book metadata record (``"record_type": "book"``).
    Files that cannot be read or whose first record is not valid JSON are
    silently skipped, so one corrupt file never breaks the library screen.

    Args:
        root: Directory to search (normally :data:`LIBRARY_DIRECTORY`). It
            must exist; ``Path.rglob`` on a missing directory yields nothing.

    Returns:
        A list of :func:`book_entry` tuples ``(path, title, author, language,
        difficulty)`` sorted case-insensitively by title. The list's order
        matters: ``pages.py`` uses each tuple's index as the form value that
        ``ebook_reader.py``'s ``/open`` handler looks up.
    """
    books = []
    for path in sorted(root.rglob("*.jsonl")):
        # Skip anything inside a hidden directory (e.g. .git, .cache) or a
        # hidden file, checking only the part of the path below ``root``.
        if any(part.startswith(".") for part in path.relative_to(root).parts):
            continue
        try:
            with path.open(encoding="utf-8") as source:
                # Parse only the first non-blank line; the generator stops
                # after one item, so large books are not read in full. An
                # empty file yields the {} default and is rejected below.
                first = next((json.loads(line) for line in source if line.strip()), {})
            # Only the converters' book header marks a file as a book; other
            # JSONL files (logs such as reader_decisions.jsonl) are ignored.
            # Note: a first line that is valid JSON but not an object (e.g. a
            # list) would raise AttributeError here, which is not caught.
            if first.get("record_type") != "book":
                continue
            books.append(book_entry(path, first))
        except (OSError, json.JSONDecodeError):
            # Unreadable or malformed file: leave it out of the library.
            # (A non-UTF-8 file raises UnicodeDecodeError, which is not in
            # this tuple and would propagate.)
            continue
    # casefold() gives a case-insensitive, Unicode-aware sort so "Él" and
    # "el" titles group together regardless of capitalization.
    return sorted(books, key=lambda book: book[1].casefold())


def reserve_upload_paths(filename: str, data: bytes) -> tuple[Path, Path]:
    """Save uploaded PDF bytes in the library under a unique name.

    Returns the saved PDF path and the JSONL path its conversion should use.
    Neither path overwrites an existing book.

    The file name is derived from the browser-supplied ``filename`` but is
    sanitized first, so a malicious name such as ``../../etc/passwd`` cannot
    escape :data:`LIBRARY_DIRECTORY`. If the name is taken, ``_2``, ``_3``,
    ... suffixes are tried in turn.

    Args:
        filename: The original name of the uploaded file (only its stem is
            used; the directory part and extension are discarded).
        data: The raw PDF bytes to write.

    Returns:
        ``(pdf_path, jsonl_path)``: the PDF has already been written to
        ``pdf_path``; ``jsonl_path`` does not exist yet and is where the
        caller should write the converted book. The caller is responsible for
        deleting both if conversion fails.

    Side effects:
        Creates :data:`LIBRARY_DIRECTORY` if needed and writes the PDF file.

    Raises:
        RuntimeError: If no free name was found after 999 attempts.
        OSError: If the directory cannot be created or the file written.
    """
    # Replace every run of characters other than letters, digits, underscore
    # (\w, Unicode-aware so accented titles survive) and hyphen with a single
    # "_"; this removes path separators, dots, and spaces. Then trim stray
    # underscores, cap the length at 80 characters to stay well under file
    # system name limits, and fall back to a generic name if nothing is left.
    stem = re.sub(r"[^\w\-]+", "_", Path(filename).stem).strip("_")[:80] or "uploaded_book"
    LIBRARY_DIRECTORY.mkdir(parents=True, exist_ok=True)
    with _UPLOAD_NAME_LOCK:
        # Attempt 1 uses the bare stem; later attempts add "_2", "_3", ...
        # 999 tries is an arbitrary but generous cap that prevents an endless
        # loop if something is badly wrong with the directory.
        for attempt in range(1, 1000):
            name = stem if attempt == 1 else f"{stem}_{attempt}"
            pdf_path = LIBRARY_DIRECTORY / f"{name}.pdf"
            jsonl_path = LIBRARY_DIRECTORY / f"{name}.jsonl"
            # A JSONL with this name may be a book from another source (e.g.
            # a Gutenberg import) even if no matching PDF exists; never
            # clobber it.
            if jsonl_path.exists():
                continue
            try:
                # Mode "x" (exclusive create) fails atomically if the file
                # already exists, so an existing PDF is never overwritten even
                # by a process that does not share this lock.
                with pdf_path.open("xb") as handle:
                    handle.write(data)
            except FileExistsError:
                continue
            return pdf_path, jsonl_path
    raise RuntimeError("Could not choose a file name for the uploaded PDF.")
