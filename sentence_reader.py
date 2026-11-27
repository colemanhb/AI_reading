#!/usr/bin/env python3
"""Read the next chapter-bounded batch of sentences from a book JSONL file.

This module has no AI or network dependencies. Other Python programs can use it:

    reader = SentenceReader("book.jsonl")
    batch = reader.next_sentences(2)

Progress is stored beside the JSONL file by default, so a new reader instance
continues where the previous one stopped. Pass a custom state path (or None to
disable persistence) when needed.

Role in the project: book files are produced by ``pdf_to_book_jsonl.py`` or
``gutenberg_to_jsonl.py``. Each file has one ``{"record_type": "book", ...}``
metadata line followed by ``{"record_type": "sentence", "text": ...,
"chapter": ..., ...}`` lines. ``ebook_reader.py``, ``pages.py``,
``reader_agent.py`` and ``book_search.py`` all use ``SentenceReader`` as the
single source of truth for a book's sentences and the learner's position.
Batches never cross a chapter boundary so a page shows text from one chapter.

The progress file (``<book>.jsonl.progress.json`` by default) looks like::

    {"source": "book.jsonl", "next_sentence_index": 42}
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any


class SentenceReader:
    """Return sequential sentences without mixing chapters in a batch.

    Attributes:
        jsonl_path: Absolute path of the book JSONL file.
        metadata: The book metadata record, or None if the file has none.
        sentences: All sentence records, in file order.
        state_path: Progress file path, or None when persistence is off.
        position: Zero-based index of the next sentence to return.
    """

    def __init__(self, jsonl_path: str | Path, state_path: str | Path | None = None,
                 persist: bool = True):
        """Load every record of a book and restore saved reading progress.

        Args:
            jsonl_path: Book JSONL file to read.
            state_path: Custom progress file; defaults to
                ``<jsonl_path>.progress.json`` beside the book.
            persist: If False, progress is neither loaded nor saved and
                reading starts at the first sentence.

        Raises:
            FileNotFoundError: If the book file does not exist.
            ValueError: If a line is invalid JSON, a sentence lacks ``text``,
                the book has no sentences, or the progress file is invalid.
        """
        self.jsonl_path = Path(jsonl_path).expanduser().resolve()
        if not self.jsonl_path.is_file():
            raise FileNotFoundError(f"Book JSONL not found: {self.jsonl_path}")

        self.metadata: dict[str, Any] | None = None
        self.sentences: list[dict[str, Any]] = []
        # The whole book is held in memory; books are small enough that this
        # is simpler than seeking within the file.
        with self.jsonl_path.open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON on line {line_number}: {exc}") from exc
                # Records are distinguished by "record_type"; any other type
                # is silently ignored for forward compatibility.
                if record.get("record_type") == "book":
                    self.metadata = record
                elif record.get("record_type") == "sentence":
                    if "text" not in record:
                        raise ValueError(f"Sentence on line {line_number} has no text field")
                    self.sentences.append(record)

        if not self.sentences:
            raise ValueError(f"No sentence records found in {self.jsonl_path}")

        # Progress path: None when persistence is disabled, otherwise the
        # explicit state_path or "<book>.jsonl.progress.json" next to the book
        # (the suffix is appended, not replaced, so ".jsonl" stays visible).
        self.state_path = None if not persist else (
            Path(state_path).expanduser().resolve() if state_path is not None
            else self.jsonl_path.with_suffix(self.jsonl_path.suffix + ".progress.json")
        )
        self.position = self._load_position() if self.state_path is not None else 0

    def _load_position(self) -> int:
        """Read the saved next-sentence index from the progress file.

        Returns:
            The saved index, or 0 if no progress file exists yet.

        Raises:
            ValueError: If the file is unreadable, malformed, or holds an index
                outside ``0..len(sentences)`` (e.g. the book was regenerated
                with fewer sentences). Failing loudly avoids silently
                restarting or jumping to the wrong place.
        """
        if not self.state_path.exists():
            return 0
        try:
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
            position = state["next_sentence_index"]
            # bool is a subclass of int in Python, so reject it explicitly.
            if not isinstance(position, int) or isinstance(position, bool):
                raise ValueError
            # len(sentences) itself is valid: it means the book is finished.
            if not 0 <= position <= len(self.sentences):
                raise ValueError
            return position
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid reading progress file: {self.state_path}") from exc

    def _save_position(self) -> None:
        """Write the current position to the progress file (no-op if not persisting).

        Side effects:
            Creates the progress file's parent directory if needed and
            atomically replaces the progress file.
        """
        if self.state_path is None:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({
            "source": self.jsonl_path.name,
            "next_sentence_index": self.position,
        }) + "\n"
        # Replace atomically so an interrupted write cannot corrupt progress.
        # The temp file must be in the same directory so os.replace is a
        # same-filesystem rename.
        fd, temporary = tempfile.mkstemp(prefix=self.state_path.name + ".", dir=self.state_path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as target:
                target.write(payload)
            os.replace(temporary, self.state_path)
        finally:
            # After a successful replace the temp name no longer exists; this
            # only cleans up when writing or replacing failed.
            if os.path.exists(temporary):
                os.unlink(temporary)

    @property
    def finished(self) -> bool:
        """True once every sentence has been returned."""
        return self.position >= len(self.sentences)

    def next_sentences(self, k: int) -> list[dict[str, Any]]:
        """Advance and return up to *k* records, stopping before a chapter change.

        The batch can be shorter than ``k`` when the chapter (or book) ends;
        the next call then starts at the first sentence of the new chapter.

        Args:
            k: Maximum number of sentences to return (positive int).

        Returns:
            The sentence records, or an empty list when the book is finished.

        Raises:
            ValueError: If ``k`` is not a positive integer.

        Side effects:
            Moves the position forward and saves progress.
        """
        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            raise ValueError("k must be a positive integer")
        if self.finished:
            return []

        start = self.position
        # Sentences without a chapter label are grouped under "Unlabeled",
        # matching the label the converters use before the first heading.
        chapter = self.sentences[start].get("chapter", "Unlabeled")
        end = start
        while end < len(self.sentences) and end - start < k:
            if self.sentences[end].get("chapter", "Unlabeled") != chapter:
                break
            end += 1
        batch = self.sentences[start:end]
        self.position = end
        self._save_position()
        return batch

    def reset(self) -> None:
        """Return progress to the beginning of the book (and save it)."""
        self.position = 0
        self._save_position()

    def seek(self, next_sentence_index: int) -> None:
        """Set the next sentence position, using the same zero-based cursor as progress.

        Args:
            next_sentence_index: Index of the next sentence to read;
                ``len(sentences)`` marks the book as finished.

        Raises:
            ValueError: If the index is not an int in ``0..len(sentences)``.

        Side effects:
            Saves progress.
        """
        if (not isinstance(next_sentence_index, int) or isinstance(next_sentence_index, bool)
                or not 0 <= next_sentence_index <= len(self.sentences)):
            raise ValueError(f"Sentence position must be between 0 and {len(self.sentences)}")
        self.position = next_sentence_index
        self._save_position()


def main() -> int:
    """Command-line entry point: print the next batch of sentences as JSONL.

    Usage: ``python sentence_reader.py book.jsonl K [--state FILE] [--no-save]``

    Returns:
        Process exit code: 0 on success, 1 on a file or format error.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path, help="Book JSONL produced by pdf_to_book_jsonl.py")
    parser.add_argument("k", type=int, help="Maximum sentences to return")
    parser.add_argument("--state", type=Path, help="Progress file (default: <jsonl>.progress.json)")
    parser.add_argument("--no-save", action="store_true", help="Do not load or save reading progress")
    args = parser.parse_args()

    try:
        reader = SentenceReader(args.jsonl, args.state, persist=not args.no_save)
        batch = reader.next_sentences(args.k)
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    # ensure_ascii=False keeps accented target-language text readable.
    for sentence in batch:
        print(json.dumps(sentence, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
