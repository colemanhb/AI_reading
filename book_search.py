"""Paragraph-level embedding search over a book, used by the reader agent's search_book tool.

When the learner asks the book chat a question that is not about the selected
sentence (e.g. "Who is Hagrid?"), ``reader_agent.py`` exposes a
``search_book`` function tool to the model. That tool calls
:func:`search_book` here, which performs a small semantic search:

1. :func:`book_paragraphs` groups the book's sentence records back into
   paragraph-sized passages.
2. :func:`book_embedding_index` embeds every passage with the OpenAI
   Embeddings API (``openai_client.EMBEDDING_MODEL``) and caches the vectors,
   both in memory and in a ``<book>.jsonl.ebook_embeddings.json`` sidecar file,
   so a book is only embedded once unless its JSONL changes.
3. :func:`search_book` embeds the query and ranks passages by cosine
   similarity, returning the best few to the agent.

Everything is plain Python (no numpy); a book has at most a few thousand
passages, so a linear scan is fast enough.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from sentence_reader import SentenceReader
from openai_client import EMBEDDING_MODEL, OPENAI_EMBEDDINGS_URL, openai_json


# In-memory cache of embedded passages, keyed by the book's JSONL path.
# Each value is (source mtime in ns, source size in bytes, passages); the
# first two act as a cheap fingerprint so an edited/reconverted book is
# re-indexed instead of returning stale vectors. Lives for the server process.
_BOOK_INDEXES: dict[Path, tuple[int, int, list[dict]]] = {}

# Longest passage, in characters, that book_paragraphs will emit. The
# embedding model rejects any input over 8192 tokens, and PDF-converted books
# can tag a whole page or chapter as one "paragraph" (30k+ characters).
# 2000 characters is far below the token limit in any script and also keeps
# search hits focused enough to quote back to the learner.
MAX_PASSAGE_CHARS = 2000

# Bump when passage splitting changes so cached sidecar indexes built with
# the old splitting are rebuilt instead of reused.
INDEX_VERSION = 2


def _bounded_passages(meta: dict, sentences: list[str]) -> list[dict]:
    """Join ``sentences`` into passages of at most MAX_PASSAGE_CHARS each.

    Splits fall between sentences; a single sentence that is itself too long
    (e.g. a PDF page with no detected sentence breaks) is cut into
    fixed-size pieces. Every piece carries a copy of ``meta``.
    """
    pieces: list[str] = []
    for sentence in sentences:
        while len(sentence) > MAX_PASSAGE_CHARS:
            pieces.append(sentence[:MAX_PASSAGE_CHARS])
            sentence = sentence[MAX_PASSAGE_CHARS:]
        pieces.append(sentence)
    passages: list[dict] = []
    current = ""
    for piece in pieces:
        if current and len(current) + 1 + len(piece) > MAX_PASSAGE_CHARS:
            passages.append({**meta, "text": current})
            current = piece
        else:
            current = f"{current} {piece}" if current else piece
    if current:
        passages.append({**meta, "text": current})
    return passages


def book_paragraphs(reader: SentenceReader) -> list[dict]:
    """Use source paragraph IDs, with bounded same-page groups for older books.

    The JSONL format stores one record per sentence. Newer converters
    (``gutenberg_to_jsonl.py``, ``pdf_to_book_jsonl.py``) tag each sentence with
    a ``paragraph_index``; consecutive sentences sharing a chapter and
    paragraph index are joined into one passage. Older books lack that field,
    so their sentences are grouped into runs of at most four sentences that
    never cross a chapter or PDF page boundary.

    Args:
        reader: The open book; only ``reader.sentences`` is read.

    Returns:
        A list of passage dicts, in book order, each with keys ``chapter``,
        ``page``, ``paragraph_index`` (an int, or ``"legacy-N"`` for grouped
        old-format passages) and ``text`` (the sentences joined by spaces).
        ``chapter``/``page`` come from the passage's first sentence.
        Passages longer than MAX_PASSAGE_CHARS are split into several
        consecutive passages sharing the same metadata, so no single
        embedding input can exceed the model's token limit.
        Passages whose text is blank are dropped.
    """
    paragraphs: list[dict] = []
    # Streaming group-by: current_key identifies the passage being built,
    # current_text collects its sentences, and current_meta holds the fields
    # copied onto it when it is flushed to ``paragraphs``.
    current_key = None
    current_text: list[str] = []
    current_meta: dict = {}
    legacy_group = 0  # counter that makes each legacy passage ID unique
    for sentence in reader.sentences:
        paragraph_id = sentence.get("paragraph_index")
        if paragraph_id is None:
            # Older JSONL files discarded paragraph boundaries. Keep fallback
            # passages short and never combine chapters or PDF pages.
            page_key = (sentence.get("chapter"), sentence.get("page"))
            # Start a new passage on a chapter/page change, or once the
            # current one already holds 4 sentences (a size small enough to
            # give focused search hits without real paragraph boundaries).
            if page_key != current_key or len(current_text) >= 4:
                if current_text:
                    paragraphs.extend(_bounded_passages(current_meta, current_text))
                legacy_group += 1
                current_key = page_key
                current_text, current_meta = [], {
                    "chapter": sentence.get("chapter"), "page": sentence.get("page"),
                    "paragraph_index": f"legacy-{legacy_group}",
                }
        else:
            # Including the chapter in the key guarantees a chapter change
            # always starts a new passage, even if paragraph IDs repeat.
            key = (sentence.get("chapter"), paragraph_id)
            if key != current_key:
                if current_text:
                    paragraphs.extend(_bounded_passages(current_meta, current_text))
                current_key = key
                current_text, current_meta = [], {
                    "chapter": sentence.get("chapter"), "page": sentence.get("page"),
                    "paragraph_index": paragraph_id,
                }
        current_text.append(str(sentence.get("text", "")))
    # Flush the final passage, which no later key change would trigger.
    if current_text:
        paragraphs.extend(_bounded_passages(current_meta, current_text))
    return [item for item in paragraphs if item["text"].strip()]


def book_embedding_index(reader: SentenceReader, api_key: str) -> list[dict]:
    """Return the book's passages with embedding vectors, building them if needed.

    Lookup order, cheapest first:

    1. The in-memory :data:`_BOOK_INDEXES` cache, if the JSONL's mtime and
       size still match.
    2. The on-disk sidecar ``<book>.jsonl.ebook_embeddings.json``, if its
       recorded mtime, size and embedding model all match.
    3. Otherwise, split the book with :func:`book_paragraphs` and embed all
       passages via the OpenAI Embeddings API, then save the sidecar.

    Args:
        reader: The open book (its ``jsonl_path`` and ``sentences`` are used).
        api_key: OpenAI API key, needed only when the index must be built.

    Returns:
        The list of passage dicts from :func:`book_paragraphs`, each with an
        added ``embedding`` key (a list of floats). The same list object is
        cached and returned on later calls, so callers must not mutate it.

    Side effects:
        May make one Embeddings API request per 64 passages, writes the
        sidecar JSON file (failures to write are ignored), and updates
        :data:`_BOOK_INDEXES`.

    Raises:
        RuntimeError: From ``openai_json`` if an API request fails.
        OSError: If the book's JSONL file cannot be stat'ed.
    """
    path = reader.jsonl_path
    # mtime_ns + size form the "has the book changed?" fingerprint used by
    # both cache layers; a reconverted book almost always differs in one.
    stat = path.stat()
    cached = _BOOK_INDEXES.get(path)
    if cached and cached[:2] == (stat.st_mtime_ns, stat.st_size):
        return cached[2]
    # Sidecar name appends to the full file name, e.g.
    # "book.jsonl" -> "book.jsonl.ebook_embeddings.json". It is not a .jsonl
    # file, so library.discover_books never mistakes it for a book.
    index_path = path.with_suffix(path.suffix + ".ebook_embeddings.json")
    if index_path.exists():
        try:
            saved = json.loads(index_path.read_text(encoding="utf-8"))
            if (saved.get("source_mtime_ns") == stat.st_mtime_ns and
                    saved.get("source_size") == stat.st_size and
                    saved.get("model") == EMBEDDING_MODEL and
                    saved.get("index_version") == INDEX_VERSION):
                # Vectors from a different model live in a different space
                # and can't be compared with new query vectors, hence the
                # model check above.
                passages = saved["passages"]
                _BOOK_INDEXES[path] = (stat.st_mtime_ns, stat.st_size, passages)
                return passages
        except (OSError, json.JSONDecodeError, KeyError, TypeError):
            # A corrupt or unreadable sidecar is treated as missing; fall
            # through and rebuild it.
            pass
    passages = book_paragraphs(reader)
    # Embed in batches of 64 inputs per request: far fewer round trips than
    # one call per passage, while keeping each request body modest.
    for start in range(0, len(passages), 64):
        batch = passages[start:start + 64]
        result = openai_json(OPENAI_EMBEDDINGS_URL, {
            "model": EMBEDDING_MODEL, "input": [item["text"] for item in batch],
        }, api_key, "search: index book for search",
            f"{path.name}, passages {start + 1}-{start + len(batch)} of {len(passages)}")
        # The API returns one {"embedding": [...]} object per input, in input
        # order, under "data"; attach each vector to its passage in place.
        # (If fewer vectors came back, zip silently leaves the extra passages
        # without an "embedding" key; search_book then scores them 0.)
        for item, embedding in zip(batch, result.get("data", [])):
            item["embedding"] = embedding["embedding"]
    # Persist the index with the fingerprint it was built from so a future
    # server run can reuse it. ensure_ascii=False keeps accented text readable
    # and the file smaller.
    try:
        index_path.write_text(json.dumps({
            "model": EMBEDDING_MODEL, "index_version": INDEX_VERSION,
            "source_mtime_ns": stat.st_mtime_ns,
            "source_size": stat.st_size, "passages": passages,
        }, ensure_ascii=False) + "\n", encoding="utf-8")
    except OSError:
        # Search can still proceed if the index directory is read-only.
        pass
    _BOOK_INDEXES[path] = (stat.st_mtime_ns, stat.st_size, passages)
    return passages


def search_book(reader: SentenceReader, query: str, api_key: str) -> dict:
    """Find the passages in the open book most relevant to ``query``.

    This is the implementation of the reader agent's ``search_book`` tool;
    its return value is serialized and handed back to the model as the tool
    result.

    Args:
        reader: The book currently open in the reader.
        query: Natural-language search text chosen by the agent.
        api_key: OpenAI API key used to embed the query (and, on first use,
            to build the book's index).

    Returns:
        ``{"found": False, "message": ...}`` when even the best passage scores
        below the relevance threshold; otherwise ``{"found": True,
        "passages": [...]}`` with up to five passages, best first, each a dict
        of ``score`` (cosine similarity rounded to 3 places), ``chapter``,
        ``page`` and ``text``. When found is True the list always has at
        least one entry, because a top score of >= 0.22 also clears the
        0.18 floor.

    Raises:
        RuntimeError: If an Embeddings API request fails.
    """
    passages = book_embedding_index(reader, api_key)
    result = openai_json(OPENAI_EMBEDDINGS_URL, {
        "model": EMBEDDING_MODEL, "input": query,
    }, api_key, "search: embed search query", query)
    query_vector = result["data"][0]["embedding"]
    # Cosine similarity = dot(q, v) / (|q| * |v|). OpenAI embeddings are
    # already unit-length, but normalizing explicitly keeps this correct for
    # any model; "or 1.0" avoids dividing by zero for an empty/zero vector.
    query_norm = math.sqrt(sum(value * value for value in query_vector)) or 1.0
    matches = []
    for item in passages:
        vector = item.get("embedding", [])
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        score = sum(a * b for a, b in zip(query_vector, vector)) / (query_norm * norm)
        matches.append((score, item))
    # Sort on the score only; comparing the dicts on a tie would raise.
    matches.sort(key=lambda pair: pair[0], reverse=True)
    # Hand-picked thresholds for this embedding model: if even the best
    # passage scores below 0.22 the book likely doesn't discuss the topic, so
    # report "not found" rather than feed the agent irrelevant text. Among
    # the top five, passages below the looser 0.18 floor are dropped.
    if not matches or matches[0][0] < 0.22:
        return {"found": False, "message": "No relevant passages were found in this book."}
    return {"found": True, "passages": [
        {"score": round(score, 3), "chapter": item.get("chapter"),
         "page": item.get("page"), "text": item["text"]}
        for score, item in matches[:5] if score >= 0.18
    ]}
