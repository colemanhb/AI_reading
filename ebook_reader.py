#!/usr/bin/env python3
"""Serve an ebook-style local reader for the project's sentence JSONL books.

Run: python ebook_reader.py [book.jsonl]. The other modules hold the agents,
API clients, study database helpers, and page HTML.

This is the project's entry point: a small, dependency-free web server
(``http.server``) that runs on localhost and opens the reader in the browser.
It keeps a single "session" (one open book shared by every browser tab) and
wires HTTP routes to the rest of the project:

GET routes
    ``/``                  -- the book page for the open book (or the library
                              screen if none is open), from ``pages.page_html``.
    ``/library``           -- always the library screen.
    ``/gutenberg-books``   -- JSON page of the offline Gutenberg catalog for a
                              language and/or a title/author search ``q``
                              (``gutenberg_catalog.books_for_language``).
    ``/language-stats``    -- JSON counts of saved/learned vocabulary and grammar
                              for one language (``vocabulary_database``).
    ``/study-items``       -- JSON study list for one language (``study``).

POST routes (JSON APIs, called by the page's JavaScript)
    ``/upload-pdf``        -- raw PDF body; converted with ``pdf_to_book_jsonl``.
    ``/chat``              -- question about the open book (``reader_agent``).
    ``/clarify``           -- learner's answer to the agent's clarifying question.
    ``/language-chat``     -- free conversation practice (``practice_agent``).
    ``/refresh-gutenberg-catalog`` / ``/refresh-gutenberg-popularity`` --
                              re-download catalog data.

POST routes (HTML forms; answer with a 303 redirect back to ``/``)
    ``/open``, ``/open-gutenberg``, ``/next``, ``/reset``, ``/resize``, ``/seek``.

Reading state lives in two sidecar files next to each book: the
``SentenceReader`` progress file (``<book>.jsonl.ebook.progress.json``, the
cursor of the next unread sentence) and the view file
(``<book>.jsonl.ebookview.json``, the page currently on screen) so that
restarting the server shows the same page instead of skipping ahead.

All model-backed routes need ``OPENAI_API_KEY`` in the environment.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from gutenberg_catalog import (DEFAULT_CATALOG_PATH, books_for_language, languages as gutenberg_languages,
                               load_catalog, refresh_catalog, refresh_download_counts)
from gutenberg_to_jsonl import convert as convert_gutenberg_book
from pdf_to_book_jsonl import convert_pdf
from sentence_reader import SentenceReader
from vocabulary_database import VocabularyDatabase, database_path_for_language
from library import (LIBRARY_DIRECTORY, MAX_PDF_UPLOAD_BYTES, PDF_UPLOAD_LANGUAGES, book_entry, discover_books,
                     reserve_upload_paths)
from pages import page_html
from charges import charge_context
from practice_agent import practice_reply
from reader_agent import chat_reply, resolve_clarification
from study import PRACTICE_LANGUAGES, study_items


def main() -> int:
    """Parse arguments, start the local reader server, and serve until Ctrl+C.

    Everything (session state, helpers, and the request handler class) is
    defined inside ``main`` so the handler can close over ``args``, ``books``,
    ``session`` and ``catalog_state`` without module-level globals.

    Returns:
        A process exit code: 0 after a normal shutdown, 1 if the initial book
        could not be loaded or the server could not bind its port.

    Side effects:
        Binds a TCP port, opens the default web browser, reads and writes
        progress/view files next to books, and on shutdown resolves any
        pending clarifying question (saving the agent's default choice).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path, nargs="?", help="Optional JSONL file; omit to choose in the browser")
    parser.add_argument("--host", default="127.0.0.1", help="Interface to bind (default: localhost)")
    parser.add_argument("--port", type=int, default=8001, help="Local web port (default: 8001)")
    parser.add_argument("--state", type=Path, help="SentenceReader progress file")
    args = parser.parse_args()
    # Sentences shown per page ("k") until the learner changes the zoom.
    # Zoom and k are inversely linked (k = 11 - zoom), so 3 is zoom level 8.
    default_sentences = 3

    def create_reader(path: Path) -> SentenceReader:
        """Open ``path`` as a SentenceReader with its progress sidecar file.

        Args:
            path: Book JSONL file.

        Returns:
            A reader whose saved position is restored from
            ``<path>.ebook.progress.json`` (or from ``--state`` if given).

        Raises:
            FileNotFoundError, ValueError, OSError: If the book is missing or
                malformed (propagated from ``SentenceReader``).
        """
        # Note: an explicit --state file is reused for *every* book opened in
        # this run, not just the one named on the command line, so switching
        # books in the browser would share one progress cursor.
        progress_path = args.state or path.with_suffix(path.suffix + ".ebook.progress.json")
        return SentenceReader(path, progress_path)

    try:
        initial_reader = create_reader(args.jsonl) if args.jsonl else None
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    # Library listing, built once at startup. It is appended to (never
    # rebuilt) when books are downloaded or uploaded, so existing indexes
    # used by the library page's /open form stay valid.
    books = discover_books(LIBRARY_DIRECTORY)
    # Wrapped in a dict so request handlers can replace the catalog list
    # after a refresh (rebinding a closure variable would need ``nonlocal``).
    try:
        catalog_state: dict[str, object] = {"books": load_catalog(DEFAULT_CATALOG_PATH)}
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        catalog_state = {"books": []}
    # The single shared reading session:
    #   reader       -- open SentenceReader, or None on the library screen
    #   batch        -- sentence records currently displayed
    #   requested_k  -- sentences per page the learner asked for (a batch can
    #                   be shorter at a chapter end)
    #   state_path   -- the open book's .ebookview.json file
    #   start        -- sentence index of the first displayed sentence
    # Note: handlers run on separate threads but this dict is not locked.
    session: dict[str, object] = {"reader": None, "batch": [], "requested_k": default_sentences,
                                 "state_path": None, "start": 0}

    def open_book(reader: SentenceReader) -> None:
        """Make ``reader`` the session's book and restore the page on screen.

        The SentenceReader progress cursor points *after* the displayed page,
        so the page itself is recovered from the ``.ebookview.json`` file,
        which stores ``{"start", "count", "requested_k"}``. The saved view is
        only trusted if ``start + count`` equals the reader's position; if it
        is missing (first open), the first page is read and the view file is
        created.

        Args:
            reader: Newly created reader for the book to open.

        Side effects:
            Updates ``session``; may advance the reader (saving its progress)
            and write the view file. An OSError from that write propagates.
        """
        # e.g. "book.jsonl" -> "book.jsonl.ebookview.json"
        state_path = reader.jsonl_path.with_suffix(reader.jsonl_path.suffix + ".ebookview.json")
        requested_k = default_sentences
        batch: list[dict] = []
        start = reader.position
        if state_path.exists():
            try:
                saved = json.loads(state_path.read_text(encoding="utf-8"))
                start, count = saved["start"], saved["count"]
                # Reject non-integers, negatives, ranges past the end of the
                # book, and views that no longer line up with the progress
                # cursor (e.g. progress was changed by another tool).
                if (not isinstance(start, int) or not isinstance(count, int) or start < 0 or count < 0 or
                        start + count > len(reader.sentences) or start + count != reader.position):
                    raise ValueError
                batch = reader.sentences[start:start + count]
                requested_k = int(saved.get("requested_k", requested_k))
            except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
                # Fall back to an empty page. Note that ``start`` may already
                # hold the bad saved value at this point, and an empty batch
                # renders as "You have reached the end of this book" even when
                # the reader is not finished; "Next page" then recovers.
                batch = []
        elif not reader.finished:
            # First time this book is opened in the reader: show its first
            # page from the saved progress position and record the view.
            start = reader.position
            batch = reader.next_sentences(requested_k)
            state_path.write_text(json.dumps({
                "start": start, "count": len(batch), "requested_k": requested_k,
            }) + "\n", encoding="utf-8")
        session.update(reader=reader, batch=batch, requested_k=requested_k,
                       state_path=state_path, start=start)

    if initial_reader:
        open_book(initial_reader)

    class Handler(BaseHTTPRequestHandler):
        """HTTP request handler for every route of the local reader.

        ``ThreadingHTTPServer`` creates one instance per request on its own
        thread. Routing is a chain of ``if`` checks on the URL path; each
        branch sends exactly one response and returns.
        """

        def send_json(self, status: int, payload: dict) -> None:
            """Send ``payload`` as a UTF-8 JSON response with ``status``.

            ``ensure_ascii=False`` keeps non-English text (accents, kana, ...)
            readable, and ``Cache-Control: no-store`` stops the browser from
            reusing stale API results such as study-list counts.
            """
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            """Serve the HTML pages and the read-only JSON endpoints.

            Unknown paths get a 404. Query parameters are parsed with
            ``parse_qs``, which maps each name to a list of values; the
            ``.get(name, [default])[0]`` idiom takes the first value.
            """
            parsed_url = urlsplit(self.path)
            if parsed_url.path == "/gutenberg-books":
                query = parse_qs(parsed_url.query)
                language = query.get("language", [""])[0]
                # Optional title/author search; capped so a huge query
                # cannot make every catalog comparison expensive.
                search = query.get("q", [""])[0].strip()[:200]
                try:
                    page = int(query.get("page", ["1"])[0])
                    sort = query.get("sort", ["title"])[0]
                    # A language, a search, or both is required: listing the
                    # whole catalog unfiltered is not useful.
                    if page < 1 or not (language or search):
                        raise ValueError
                    if sort not in {"title", "popular"}:
                        raise ValueError
                    # "popular" uses download counts; "title" is alphabetical.
                    result = books_for_language(catalog_state["books"], language, page, sort=sort, query=search)
                except (ValueError, TypeError):
                    self.send_json(400, {"error": "Choose a language or enter a search, and a valid page number."})
                    return
                self.send_json(200, result)
                return
            if parsed_url.path == "/language-stats":
                language = parse_qs(parsed_url.query).get("language", [""])[0]
                if language not in PRACTICE_LANGUAGES:
                    self.send_json(400, {"error": "Choose a supported target language."})
                    return
                # Each target language has its own SQLite file; if the learner
                # has never saved anything for it, report all zeros rather
                # than creating an empty database.
                db_path = database_path_for_language(language)
                counts = {"unknown_terms": 0, "unknown_concepts": 0,
                          "learned_terms": 0, "learned_concepts": 0}
                if db_path.exists():
                    # "terms" are vocabulary concepts and "concepts" are grammar
                    # concepts; list_concepts without learned=True returns the
                    # ones still being studied.
                    with VocabularyDatabase(db_path) as database:
                        counts["unknown_terms"] = len(database.list_concepts(concept_type="vocabulary"))
                        counts["unknown_concepts"] = len(database.list_concepts(concept_type="grammar"))
                        counts["learned_terms"] = len(database.list_concepts(learned=True, concept_type="vocabulary"))
                        counts["learned_concepts"] = len(database.list_concepts(learned=True, concept_type="grammar"))
                self.send_json(200, counts)
                return
            if parsed_url.path == "/study-items":
                language = parse_qs(parsed_url.query).get("language", [""])[0]
                if language not in PRACTICE_LANGUAGES:
                    self.send_json(400, {"error": "Choose a supported target language."})
                    return
                self.send_json(200, study_items(language))
                return
            if parsed_url.path not in {"/", "/library"}:
                self.send_error(404)
                return
            # Languages (with book counts) for the Gutenberg browse dropdown;
            # an empty list makes the page offer to download the catalog.
            language_options = gutenberg_languages(catalog_state["books"])
            if parsed_url.path == "/library":
                # The library screen ignores the open book entirely
                # (reader=None), so the learner can switch books mid-read.
                body = page_html(None, [], default_sentences, books,
                                 catalog_languages=language_options).encode("utf-8")
            else:
                body = page_html(session["reader"], session["batch"], session["requested_k"], books,
                                 session["start"], language_options).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            """Handle the JSON API calls and the HTML form submissions.

            JSON endpoints answer with ``send_json`` (4xx for bad input, 502
            when an upstream API/download fails, 503 when no API key is set).
            Form endpoints (``/open``, ``/next``, ...) answer with a
            303 See Other redirect to ``/`` (Post/Redirect/Get), so reloading
            the page does not resubmit the form and advance again.
            """
            # Only /upload-pdf carries a query string (filename, title, ...),
            # so it is matched on the path alone; the other routes compare
            # self.path exactly and would 404 if given a query string.
            if urlsplit(self.path).path == "/upload-pdf":
                self.handle_pdf_upload()
                return
            if self.path == "/language-chat":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    payload = json.loads(self.rfile.read(length).decode("utf-8"))
                except (ValueError, UnicodeDecodeError, json.JSONDecodeError):
                    self.send_json(400, {"error": "Invalid chat request."})
                    return
                language = payload.get("language") if isinstance(payload, dict) else None
                question = payload.get("question") if isinstance(payload, dict) else None
                history = payload.get("history", []) if isinstance(payload, dict) else []
                if language not in PRACTICE_LANGUAGES:
                    self.send_json(400, {"error": "Choose a supported target language."})
                    return
                if not isinstance(question, str) or not question.strip():
                    self.send_json(400, {"error": "Enter a message first."})
                    return
                api_key = os.getenv("OPENAI_API_KEY", "").strip()
                if not api_key:
                    self.send_json(503, {"error": "Set OPENAI_API_KEY before starting the ebook reader."})
                    return
                try:
                    # Broad except: any failure in the agent (network, API
                    # error, bad model output) becomes a 502 with its message
                    # instead of crashing the request thread.
                    with charge_context(f"Practice message ({language}): {question.strip()}"):
                        result = practice_reply(language, question.strip(),
                                                history if isinstance(history, list) else [], api_key)
                except Exception as exc:
                    print(f"Language chat request failed: {exc}", file=sys.stderr)
                    self.send_json(502, {"error": str(exc)})
                    return
                self.send_json(200, result)
                return
            if self.path == "/refresh-gutenberg-catalog":
                # Re-download the catalog file, then reload it into memory so
                # subsequent /gutenberg-books calls see the new data.
                try:
                    count = refresh_catalog(DEFAULT_CATALOG_PATH)
                    catalog_state["books"] = load_catalog(DEFAULT_CATALOG_PATH)
                except (RuntimeError, ValueError, OSError) as exc:
                    self.send_json(502, {"error": str(exc)})
                    return
                self.send_json(200, {"count": count})
                return
            if self.path == "/refresh-gutenberg-popularity":
                # Download Gutenberg's download statistics (large; see the
                # "~121 MB" button label in pages.py) to support popularity
                # sorting, then reload the catalog.
                try:
                    count = refresh_download_counts(DEFAULT_CATALOG_PATH)
                    catalog_state["books"] = load_catalog(DEFAULT_CATALOG_PATH)
                except (RuntimeError, ValueError, OSError) as exc:
                    self.send_json(502, {"error": str(exc)})
                    return
                self.send_json(200, {"count": count})
                return
            if self.path == "/chat":
                # Question about the open book, optionally about the sentence
                # the learner clicked; "history" is the prior chat turns.
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    payload = json.loads(self.rfile.read(length).decode("utf-8"))
                except (ValueError, UnicodeDecodeError, json.JSONDecodeError):
                    self.send_json(400, {"error": "Invalid chat request."})
                    return
                reader = session["reader"]
                question = payload.get("question") if isinstance(payload, dict) else None
                selected = payload.get("selected_sentence", "") if isinstance(payload, dict) else ""
                history = payload.get("history", []) if isinstance(payload, dict) else []
                if reader is None:
                    self.send_json(400, {"error": "Choose a book before starting a chat."})
                    return
                if not isinstance(question, str) or not question.strip():
                    self.send_json(400, {"error": "Enter a question first."})
                    return
                if not isinstance(selected, str):
                    selected = ""
                if not isinstance(history, list):
                    history = []
                api_key = os.getenv("OPENAI_API_KEY", "").strip()
                if not api_key:
                    self.send_json(503, {"error": "Set OPENAI_API_KEY before starting the ebook reader."})
                    return
                try:
                    # Cap the selected text at 5000 characters so a huge
                    # selection cannot blow up the prompt size/cost.
                    title = (reader.metadata or {}).get("title") or reader.jsonl_path.stem
                    with charge_context(f"Reader question ({title}): {question.strip()}"):
                        result = chat_reply(reader, question.strip(), selected[:5000], history, api_key)
                except Exception as exc:
                    print(f"Chat request failed: {exc}", file=sys.stderr)
                    self.send_json(502, {"error": str(exc)})
                    return
                self.send_json(200, result)
                return
            if self.path == "/clarify":
                # The reader picked an answer to the agent's clarifying question.
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    payload = json.loads(self.rfile.read(length).decode("utf-8"))
                    clarification_id, option = str(payload["id"]), payload["option"]
                    # bool is a subclass of int in Python, so JSON true/false
                    # must be excluded explicitly.
                    if not isinstance(option, int) or isinstance(option, bool):
                        raise ValueError("option must be a number")
                except (ValueError, KeyError, TypeError, UnicodeDecodeError, json.JSONDecodeError):
                    self.send_json(400, {"error": "Invalid clarification answer."})
                    return
                try:
                    with charge_context(f"Clarifying-question answer: option {option}"):
                        resolved = resolve_clarification(option, clarification_id=clarification_id, how="clicked")
                except Exception as exc:
                    print(f"Saving a clarification answer failed: {exc}", file=sys.stderr)
                    self.send_json(502, {"error": str(exc)})
                    return
                # None means the question was already resolved (or replaced
                # by a newer one), e.g. by a second click or another tab.
                if resolved is None:
                    self.send_json(409, {"error": "That question was already answered."})
                    return
                self.send_json(200, resolved)
                return
            if self.path not in {"/open", "/open-gutenberg", "/next", "/reset", "/resize", "/seek"}:
                self.send_error(404)
                return
            # The remaining routes are plain HTML forms, posted as
            # application/x-www-form-urlencoded bodies.
            try:
                length = int(self.headers.get("Content-Length", "0"))
                form = parse_qs(self.rfile.read(length).decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                self.send_error(400, "Invalid form data")
                return
            if self.path == "/open":
                # "book" is an index into ``books`` (the library page renders
                # one submit button per entry with its index as the value).
                # Note: a negative index passes int() and Python indexing, so
                # e.g. -1 would open the last book rather than fail.
                try:
                    index = int(form.get("book", [""])[0])
                    reader = create_reader(books[index][0])
                    open_book(reader)
                except (ValueError, IndexError, FileNotFoundError, OSError) as exc:
                    self.send_error(400, f"Could not open that book: {exc}")
                    return
            elif self.path == "/open-gutenberg":
                try:
                    book_id = int(form.get("book_id", [""])[0])
                    if book_id <= 0:
                        raise ValueError("Book ID must be positive.")
                    output_path = LIBRARY_DIRECTORY / f"gutenberg_{book_id}.jsonl"
                    # Reuse a previously downloaded copy instead of fetching
                    # and converting it again.
                    if not output_path.exists():
                        convert_gutenberg_book(book_id, output_path)
                    reader = create_reader(output_path)
                    open_book(reader)
                    # Add the book to the library list unless it is already
                    # there (compare resolved paths to ignore spelling
                    # differences such as relative vs. absolute).
                    if not any(path.resolve() == output_path.resolve() for path, *_ in books):
                        metadata = dict(reader.metadata or {})
                        metadata.setdefault("title", f"Gutenberg {book_id}")
                        books.append(book_entry(output_path, metadata))
                except (ValueError, RuntimeError, FileNotFoundError, OSError) as exc:
                    print(f"Could not open Project Gutenberg ebook {form.get('book_id', ['?'])[0]}: {exc}",
                          file=sys.stderr)
                    # This form is submitted via fetch() by the page script,
                    # so the error is returned as JSON rather than HTML.
                    self.send_json(502, {"error": f"Could not download or convert that book: {exc}"})
                    return
            else:
                # /next, /reset, /resize and /seek all act on the open book,
                # then display a fresh page of ``requested_k`` sentences.
                reader = session["reader"]
                if reader is None:
                    self.send_error(400, "Choose a book first")
                    return
                try:
                    # Work out how many sentences the new page should hold.
                    # /resize receives a zoom level from the slider (1-10);
                    # larger zoom means bigger text and fewer sentences, so
                    # k = 11 - zoom maps zoom 1..10 to k 10..1. The other
                    # routes send k directly in a hidden field, defaulting to
                    # the current value.
                    if self.path == "/resize":
                        zoom = int(form.get("zoom", ["8"])[0])
                        if not 1 <= zoom <= 10:
                            raise ValueError
                        requested_k = 11 - zoom
                    else:
                        requested_k = int(form.get("k", [str(session["requested_k"])])[0])
                    if not 1 <= requested_k <= 10:
                        raise ValueError
                except ValueError:
                    self.send_error(400, "Invalid zoom value")
                    return
                # Choose where the new page starts:
                #   /reset  -- back to sentence 0
                #   /seek   -- an explicit position (chapter list or slider)
                #   /resize -- re-read the *current* page at the new size, so
                #              rewind the cursor to the page's start first
                #   /next   -- continue from the progress cursor, which already
                #              points just past the displayed page
                if self.path == "/reset":
                    reader.reset()
                    start = 0
                elif self.path == "/seek":
                    try:
                        start = int(form.get("position", [""])[0])
                        reader.seek(start)
                    except (ValueError, TypeError):
                        self.send_error(400, "Invalid book position")
                        return
                elif self.path == "/resize":
                    start = session["start"]
                    reader.seek(start)
                else:
                    start = reader.position
                # next_sentences advances (and saves) the progress cursor; it
                # may return fewer than k sentences at a chapter boundary.
                batch = reader.next_sentences(requested_k) if not reader.finished else []
                # Record the displayed page so a restart shows it again.
                state_path = session["state_path"]
                try:
                    state_path.write_text(json.dumps({
                        "start": start, "count": len(batch), "requested_k": requested_k,
                    }) + "\n", encoding="utf-8")
                except OSError as exc:
                    self.send_error(500, f"Could not save reader state: {exc}")
                    return
                session.update(batch=batch, requested_k=requested_k, start=start)
            # Post/Redirect/Get: send the browser back to the book page.
            self.send_response(303)
            self.send_header("Location", "/")
            self.end_headers()

        def handle_pdf_upload(self) -> None:
            """Save an uploaded PDF to the library, convert it to JSONL, and open it.

            The request body is the raw PDF bytes (``Content-Type:
            application/pdf``, not multipart form data); the original file name
            and optional ``title``, ``author`` and ``language`` overrides travel
            in the query string. On success the new book becomes the open book
            and is appended to the library list, and the response is
            ``{"title", "sentences"}``. Errors are JSON: 400 (empty, not a PDF,
            or unsupported language), 413 (too large), 422 (conversion
            rejected the PDF, i.e. RuntimeError) or 502 (other failures, such as
            an API error). Failed conversions delete both the saved PDF and any
            partial JSONL.
            """
            query = parse_qs(urlsplit(self.path).query)
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = 0
            if length <= 0:
                self.send_json(400, {"error": "Choose a PDF file to upload."})
                return
            if length > MAX_PDF_UPLOAD_BYTES:
                # Don't read an oversized body; close the connection instead.
                self.close_connection = True
                self.send_json(413, {"error": "That PDF is larger than the upload limit."})
                return
            data = self.rfile.read(length)
            # Every PDF file begins with the "%PDF-" magic header (followed by
            # the version), a cheap sanity check before any conversion work.
            if not data.startswith(b"%PDF-"):
                self.send_json(400, {"error": "That file is not a PDF."})
                return
            # Optional learner-supplied metadata, trimmed and capped at 300
            # characters (matching the form inputs' maxlength). Empty strings
            # mean "use the converter's guess".
            overrides = {field: query.get(field, [""])[0].strip()[:300]
                         for field in ("title", "author", "language")}
            if overrides["language"] and overrides["language"] not in PDF_UPLOAD_LANGUAGES:
                self.send_json(400, {"error": "Choose a listed language or automatic detection."})
                return
            pdf_path, jsonl_path = reserve_upload_paths(query.get("filename", [""])[0], data)
            try:
                # convert_pdf normally prompts on the terminal to confirm each
                # guessed metadata field; ``choose`` replaces that prompt with
                # "use the learner's override if given, else the AI guess".
                # Language only selects the OCR.space code for scanned PDFs;
                # automatic detection falls back to English OCR ("eng").
                convert_pdf(pdf_path, jsonl_path,
                            ocr_language=PDF_UPLOAD_LANGUAGES.get(overrides["language"], "eng"),
                            choose=lambda field, guess, extra: overrides.get(field) or guess)
                reader = create_reader(jsonl_path)
            except Exception as exc:
                pdf_path.unlink(missing_ok=True)
                jsonl_path.unlink(missing_ok=True)
                print(f"Could not convert uploaded PDF {pdf_path.name}: {exc}", file=sys.stderr)
                status = 422 if isinstance(exc, RuntimeError) else 502
                self.send_json(status, {"error": f"Could not convert that PDF: {exc}"})
                return
            open_book(reader)
            metadata = reader.metadata or {}
            books.append(book_entry(jsonl_path, metadata))
            self.send_json(200, {"title": metadata.get("title"), "sentences": len(reader.sentences)})

        def log_message(self, fmt: str, *values: object) -> None:
            """Silence the default per-request access log on stderr.

            The pages call several JSON endpoints, which would clutter the
            terminal; errors are still printed explicitly by the handlers.
            """
            return

    try:
        # A threading server lets a slow request (a model call, a PDF
        # conversion, a catalog download) run without blocking page loads.
        server = ThreadingHTTPServer((args.host, args.port), Handler)
        # Daemon threads do not keep the process alive after Ctrl+C, so an
        # in-flight request cannot block shutdown.
        server.daemon_threads = True
    except OSError as exc:
        print(f"Could not start ebook reader: {exc}", file=sys.stderr)
        return 1
    address = server.server_address
    url = f"http://{address[0]}:{address[1]}"
    print(f"Ebook reader ready at {url}  (press Ctrl+C to stop)")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nEbook reader stopped.")
    finally:
        server.server_close()
        try:  # an unanswered clarifying question keeps the agent's best guess
            resolve_clarification()
        except Exception as exc:
            print(f"Could not save the pending clarification: {exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
