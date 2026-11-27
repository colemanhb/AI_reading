"""SQLite storage for vocabulary and grammar concepts.

Typical use::

    from vocabulary_database import VocabularyDatabase

    with VocabularyDatabase() as database:
        entry_id = database.add_concept(
            "vocabulary", "saudade", "What does 'saudade' mean?"
        )
        database.mark_learned(entry_id)

Repeated additions record another question on the existing entry. Question
history is retained when an entry is moved to the already_learned table.

Role in the project
-------------------
When a learner asks the reading agent about a word or grammar point, the
concept and the learner's question are saved here (``ebook_reader.py`` and
``study.py``). The practice chat (``practice_agent.py``) later reads the
active items, oldest first, to steer conversation toward them, and moves an
item to ``already_learned`` once a reviewer confirms the learner has
mastered it. Asking about a learned item again while reading moves it back
to active study.

There is one SQLite file per target language
(``vocabulary_<code>.sqlite3`` beside this module; see
``database_path_for_language``), each with four tables:

- ``concepts``: items still being studied.
- ``already_learned``: mastered items, plus the evidence and score.
- ``question_history`` / ``learned_question_history``: every question asked
  about an item, with the specific meaning it was about.

An item keeps the same ID when it moves between the active and learned
tables, so IDs are unique across both.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import re
import sqlite3
from typing import Any

# Fallback database used when no language is given. Language-specific files
# come from database_path_for_language instead.
DEFAULT_DATABASE_PATH = Path(__file__).with_name("vocabulary.sqlite3")
# Directory that holds the per-language databases (this module's directory,
# resolved so it does not depend on the current working directory).
DATABASE_DIRECTORY = Path(__file__).resolve().parent
# The two kinds of study item. Must match the CHECK constraints in the schema.
CONCEPT_TYPES = ("vocabulary", "grammar")

# Maps every accepted spelling of a language (ISO 639-1 code, ISO 639-2/B
# and /T codes, English name, native name, unaccented variants) to its
# two-letter code. Built by inverting {code: aliases}. Also imported by
# standard_forms.py and study.py.
LANGUAGE_CODES = {
    alias: code
    for code, aliases in {
        "es": ("es", "spa", "spanish", "español", "espanol", "castellano"),
        "fr": ("fr", "fra", "fre", "french", "français", "francais"),
        "de": ("de", "deu", "ger", "german", "deutsch"),
        "it": ("it", "ita", "italian", "italiano"),
        "pt": ("pt", "por", "portuguese", "português", "portugues"),
        "ja": ("ja", "jpn", "japanese", "日本語"),
        "zh": ("zh", "zho", "chi", "chinese", "mandarin", "mandarin chinese", "中文"),
        "ko": ("ko", "kor", "korean", "한국어"),
        "en": ("en", "eng", "english"),
    }.items()
    for alias in aliases
}


def database_path_for_language(language: str) -> Path:
    """Return the SQLite path for a target language.

    Known languages map to ``vocabulary_<iso-code>.sqlite3``; any other
    value is turned into a filesystem-safe slug (lowercase letters, digits
    and underscores), e.g. ``"Old Norse"`` -> ``vocabulary_old_norse.sqlite3``.

    Args:
        language: Language name or code, in any case.

    Returns:
        Path of the language's database file in ``DATABASE_DIRECTORY``.
        The file itself is not created here.

    Raises:
        ValueError: If ``language`` is empty, not a string, or contains no
            ASCII letters or digits.
    """
    if not isinstance(language, str) or not language.strip():
        raise ValueError("language must be a non-empty string")
    normalized = language.strip().casefold()
    # Books record language either as a name ("Spanish", from the PDF
    # converter) or an ISO 639-1 code ("es", from Gutenberg), and the practice
    # chat uses names. Map all of them to one code so a language always uses
    # the same database file.
    # Unknown languages: replace each run of non [a-z0-9] characters with "_"
    # and trim underscores at the ends (also prevents path traversal).
    slug = LANGUAGE_CODES.get(normalized) or re.sub(r"[^a-z0-9]+", "_", normalized).strip("_")
    if not slug:
        raise ValueError("language must contain letters or numbers")
    return DATABASE_DIRECTORY / f"vocabulary_{slug}.sqlite3"


def _timestamp() -> str:
    """Return an ISO 8601 UTC timestamp with microsecond precision.

    Timestamps are stored as TEXT. Because the format is fixed and always
    UTC, they sort chronologically as plain strings, which the
    ``ORDER BY COALESCE(last_reviewed_at, created_at)`` queue relies on.
    """
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


class VocabularyDatabase:
    """Manage active concepts, learned concepts, and their question history.

    Use as a context manager (or call ``close``) to release the connection.
    Write methods commit their own transactions.

    Args:
        database_path: SQLite file path. Defaults to ``vocabulary.sqlite3``
            beside this module. Parent directories are created automatically.

    Attributes:
        database_path: Resolved absolute path of the SQLite file.
        connection: Open ``sqlite3.Connection`` whose rows are
            ``sqlite3.Row`` (accessible by column name).
    """

    def __init__(self, database_path: str | Path = DEFAULT_DATABASE_PATH):
        """Open (creating if needed) the database and ensure the schema.

        Raises:
            sqlite3.Error: If the file cannot be opened or initialized.
        """
        self.database_path = Path(database_path).expanduser().resolve()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.database_path)
        # Rows behave like read-only dicts: row["concept"], dict(row).
        self.connection.row_factory = sqlite3.Row
        self._initialize()

    def _initialize(self) -> None:
        """Create missing tables and indexes and migrate older files.

        Safe to run on every open: ``CREATE ... IF NOT EXISTS`` leaves
        existing tables alone, and columns added in later versions of the
        schema are added with ``ALTER TABLE`` when absent. All added columns
        are nullable, so existing rows stay valid.

        Side effects:
            Enables foreign keys for this connection and commits any changes.
        """
        # Schema notes:
        # - Foreign keys are off by default in SQLite and must be enabled per
        #   connection for the ON DELETE CASCADE clauses to take effect.
        # - concepts.id uses AUTOINCREMENT so IDs are never reused, even after
        #   rows are deleted. That matters because a learned item keeps its ID
        #   in already_learned; a reused ID could collide when it moves back.
        # - already_learned.id has no AUTOINCREMENT because it is always copied
        #   from concepts.id.
        # - Each history row points at its item. The indexes on
        #   (concept_id, asked_at) speed up "questions for this item" lookups.
        self.connection.executescript(
            """
            PRAGMA foreign_keys = ON;

            CREATE TABLE IF NOT EXISTS concepts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                concept_type TEXT NOT NULL CHECK (concept_type IN ('vocabulary', 'grammar')),
                concept TEXT NOT NULL,
                part_of_speech TEXT,
                standard_form TEXT,
                created_at TEXT NOT NULL,
                last_reviewed_at TEXT
            );

            CREATE TABLE IF NOT EXISTS already_learned (
                id INTEGER PRIMARY KEY,
                concept_type TEXT NOT NULL CHECK (concept_type IN ('vocabulary', 'grammar')),
                concept TEXT NOT NULL,
                part_of_speech TEXT,
                standard_form TEXT,
                created_at TEXT NOT NULL,
                learned_at TEXT NOT NULL,
                mastery_evidence TEXT,
                mastery_score REAL
            );

            CREATE TABLE IF NOT EXISTS question_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                concept_id INTEGER NOT NULL REFERENCES concepts(id) ON DELETE CASCADE,
                question TEXT NOT NULL,
                asked_at TEXT NOT NULL,
                meaning TEXT
            );

            CREATE TABLE IF NOT EXISTS learned_question_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                concept_id INTEGER NOT NULL REFERENCES already_learned(id) ON DELETE CASCADE,
                question TEXT NOT NULL,
                asked_at TEXT NOT NULL,
                meaning TEXT
            );

            CREATE INDEX IF NOT EXISTS question_history_concept_idx
                ON question_history(concept_id, asked_at);
            CREATE INDEX IF NOT EXISTS learned_question_history_concept_idx
                ON learned_question_history(concept_id, asked_at);
            """
        )
        # Migrations for databases created before these columns existed.
        # PRAGMA table_info returns one row per column; its "name" field is the
        # column name. Table names come from fixed tuples, so the f-strings
        # are safe from injection.
        # part_of_speech and standard_form were added to both item tables.
        for table in ("concepts", "already_learned"):
            columns = {row["name"] for row in self.connection.execute(f"PRAGMA table_info({table})")}
            if "part_of_speech" not in columns:
                self.connection.execute(f"ALTER TABLE {table} ADD COLUMN part_of_speech TEXT")
            if "standard_form" not in columns:
                self.connection.execute(f"ALTER TABLE {table} ADD COLUMN standard_form TEXT")
        # The per-question meaning was added to both history tables.
        for table in ("question_history", "learned_question_history"):
            columns = {row["name"] for row in self.connection.execute(f"PRAGMA table_info({table})")}
            if "meaning" not in columns:
                self.connection.execute(f"ALTER TABLE {table} ADD COLUMN meaning TEXT")
        # last_reviewed_at (practice queue order) exists only on active items.
        columns = {row["name"] for row in self.connection.execute("PRAGMA table_info(concepts)")}
        if "last_reviewed_at" not in columns:
            self.connection.execute("ALTER TABLE concepts ADD COLUMN last_reviewed_at TEXT")
        # Mastery evidence and reviewer score exist only on learned items.
        columns = {row["name"] for row in self.connection.execute("PRAGMA table_info(already_learned)")}
        if "mastery_evidence" not in columns:
            self.connection.execute("ALTER TABLE already_learned ADD COLUMN mastery_evidence TEXT")
        if "mastery_score" not in columns:
            self.connection.execute("ALTER TABLE already_learned ADD COLUMN mastery_score REAL")
        self.connection.commit()

    @staticmethod
    def _validate_text(value: str, field: str) -> str:
        """Check that ``value`` is a non-blank string and return it stripped.

        Args:
            value: Value to check.
            field: Field name used in the error message.

        Returns:
            ``value`` with surrounding whitespace removed.

        Raises:
            ValueError: If ``value`` is not a string or is blank.
        """
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} must be a non-empty string")
        return value.strip()

    @staticmethod
    def _validate_type(concept_type: str) -> str:
        """Check that ``concept_type`` is one of ``CONCEPT_TYPES``.

        Returns:
            ``concept_type`` unchanged.

        Raises:
            ValueError: If it is not ``"vocabulary"`` or ``"grammar"``.
        """
        if concept_type not in CONCEPT_TYPES:
            raise ValueError("concept_type must be 'vocabulary' or 'grammar'")
        return concept_type

    def add_concept(self, concept_type: str, concept: str, question: str,
                    part_of_speech: str | None = None,
                    standard_form: str | None = None,
                    meaning: str | None = None,
                    same_as: list[int] | None = None) -> int:
        """Add a concept or record another question for an existing one.

        ``same_as`` names the existing items (active or learned) that are the
        same study item as this one, usually chosen from ``matching_concepts``
        after comparing meanings:

        - ``None``: every item whose form matches (see ``matching_concepts``)
          is the same item. Grammar uses this.
        - ``[]``: this is a new item, even if an item with the same spelling
          exists (for example *banco* "bench" when *banco* "bank" is saved).
        - a list of IDs: the question is added to those items. When there are
          several (a save that links items saved separately, such as *corre*
          and *corrió* once both are known to be *correr*), they are combined
          into the oldest one with all of their questions.

        Asking about a learned item again suggests the learner forgot it, so
        that item moves back to active study with its history. The first
        spelling is kept as the saved concept. ``meaning`` is the specific
        sense the question was about and is kept with that question.

        Args:
            concept_type: ``"vocabulary"`` or ``"grammar"``.
            concept: The word, phrase, or grammar label as written.
            question: The learner's question about it.
            part_of_speech: Vocabulary only; defaults to ``"unknown"``.
                Ignored for grammar.
            standard_form: Vocabulary only; dictionary headword (e.g. the
                infinitive). Ignored for grammar.
            meaning: The specific sense the question was about.
            same_as: See above.

        Returns:
            The ID of the item that received the question (the oldest target
            when merging, or the new item's ID).

        Raises:
            ValueError: For an invalid type or blank concept/question.
            KeyError: If an ID in ``same_as`` is not an item of this type.

        Side effects:
            One transaction: may reactivate learned items, merge items,
            insert a concept and a question, and fill in missing fields.
        """
        concept_type = self._validate_type(concept_type)
        concept = self._validate_text(concept, "concept")
        question = self._validate_text(question, "question")
        # Blank optional strings are stored as NULL.
        meaning = meaning.strip() if isinstance(meaning, str) and meaning.strip() else None
        if concept_type == "vocabulary":
            part_of_speech = part_of_speech or "unknown"
            standard_form = standard_form.strip() if isinstance(standard_form, str) and standard_form.strip() else None
        else:
            # Grammar items have no part of speech or headword.
            part_of_speech = None
            standard_form = None
        now = _timestamp()
        # "with connection" wraps everything in one transaction: commit on
        # success (including the early return), roll back on any exception.
        with self.connection:
            if same_as is None:
                # Automatic mode: every item with a matching form is a target.
                targets = [entry["id"] for entry in self._matching(concept_type, concept, standard_form)]
            else:
                # Explicit mode: deduplicate, sort, and verify every ID exists.
                targets = sorted({int(concept_id) for concept_id in same_as})
                for concept_id in targets:
                    if self._locate(concept_id, concept_type) is None:
                        raise KeyError(f"No {concept_type} concept with id {concept_id}")
            if targets:
                # IDs come from an AUTOINCREMENT sequence and are preserved
                # across moves, so the smallest ID is the oldest item.
                keeper = min(targets)
                # Reactivate learned targets first: _absorb and the question
                # insert below only work on the active tables.
                for concept_id in targets:
                    if self._locate(concept_id, concept_type) == "already_learned":
                        self._reactivate(concept_id)
                for concept_id in targets:
                    if concept_id != keeper:
                        self._absorb(keeper, concept_id)
                self.connection.execute(
                    "INSERT INTO question_history(concept_id, question, asked_at, meaning) VALUES (?, ?, ?, ?)",
                    (keeper, question, now, meaning),
                )
                if concept_type == "vocabulary":
                    # Fill in fields the keeper lacks without overwriting known
                    # ones: NULLIF turns the 'unknown' placeholder into NULL so
                    # COALESCE replaces it with the new part of speech.
                    self.connection.execute(
                        "UPDATE concepts "
                        "SET part_of_speech = COALESCE(NULLIF(part_of_speech, 'unknown'), ?), "
                        "standard_form = COALESCE(standard_form, ?) WHERE id = ?",
                        (part_of_speech, standard_form, keeper),
                    )
                return keeper
            # No existing item: create one with its first question.
            cursor = self.connection.execute(
                "INSERT INTO concepts(concept_type, concept, part_of_speech, standard_form, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (concept_type, concept, part_of_speech, standard_form, now),
            )
            concept_id = int(cursor.lastrowid)
            self.connection.execute(
                "INSERT INTO question_history(concept_id, question, asked_at, meaning) VALUES (?, ?, ?, ?)",
                (concept_id, question, now, meaning),
            )
        return concept_id

    def _locate(self, concept_id: int, concept_type: str) -> str | None:
        """The table holding an item of this type ("concepts" or "already_learned"), if any.

        Args:
            concept_id: Item ID.
            concept_type: Required type; an item of the other type is not found.

        Returns:
            ``"concepts"``, ``"already_learned"``, or ``None``.
        """
        for table in ("concepts", "already_learned"):
            if self.connection.execute(f"SELECT 1 FROM {table} WHERE id = ? AND concept_type = ?",
                                       (concept_id, concept_type)).fetchone():
                return table
        return None

    def _absorb(self, keeper: int, other: int) -> None:
        """Combine active item ``other`` into active item ``keeper`` (inside the caller's transaction).

        Moves all of ``other``'s questions to ``keeper``, copies over its
        part of speech and standard form where ``keeper`` lacks them, then
        deletes ``other``. ``keeper``'s own spelling is kept.

        Args:
            keeper: ID of the surviving active item.
            other: ID of the active item to merge away.
        """
        # Re-point history first; deleting ``other`` would otherwise cascade
        # and delete its questions.
        self.connection.execute("UPDATE question_history SET concept_id = ? WHERE concept_id = ?", (keeper, other))
        # Same fill-in-only rule as add_concept: 'unknown' and NULL are
        # replaced by the other item's values via scalar subqueries.
        self.connection.execute(
            "UPDATE concepts SET "
            "part_of_speech = COALESCE(NULLIF(part_of_speech, 'unknown'), "
            "(SELECT part_of_speech FROM concepts WHERE id = ?)), "
            "standard_form = COALESCE(standard_form, (SELECT standard_form FROM concepts WHERE id = ?)) "
            "WHERE id = ?", (other, other, keeper))
        self.connection.execute("DELETE FROM concepts WHERE id = ?", (other,))

    @staticmethod
    def _spanish_vocabulary_key(concept: str) -> str:
        """Normalize common Spanish adjective gender endings for duplicate checks.

        Both genders map to the feminine form, so *famoso*/*famosa* and
        *cansado*/*cansada* share a key. Only the listed suffix pairs are
        handled; other words are just casefolded.

        Args:
            concept: A word or phrase.

        Returns:
            The comparison key (casefolded, gender-normalized).
        """
        word = concept.strip().casefold()
        for masculine, feminine in (("oso", "osa"), ("ado", "ada"),
                                    ("ido", "ida"), ("ero", "era"),
                                    ("ivo", "iva"), ("ico", "ica"),
                                    ("ario", "aria"), ("torio", "toria")):
            # Masculine "-o" ending: swap the final "o" for "a".
            if word.endswith(masculine):
                return word[:-1] + "a"
            # Already feminine: it is the key as-is.
            if word.endswith(feminine):
                return word
        return word

    @staticmethod
    def _grammar_key(label: str) -> str:
        """Normalize a grammar label: case, quotes, emphasis marks, and spacing.

        For example ``'"Subjunctive"  mood.'`` and ``"subjunctive mood"``
        share a key.

        Args:
            label: Grammar concept label.

        Returns:
            The comparison key; may be ``""`` if the label was only punctuation.
        """
        # Remove straight, curly and angle quotes, backticks, and Markdown
        # emphasis characters (* and _).
        label = re.sub(r"[\"'`*_“”‘’«»]", "", label.casefold())
        # Collapse internal whitespace, then trim surrounding punctuation.
        return " ".join(label.split()).strip(" .:;,")

    def _match_keys(self, concept_type: str, *names: str | None) -> set[str]:
        """Normalized names used to recognize the same item spelled differently.

        Args:
            concept_type: ``"vocabulary"`` or ``"grammar"``.
            *names: Spellings to normalize (e.g. concept and standard form);
                ``None`` and blank values are ignored.

        Returns:
            The set of comparison keys. Two items match when their key sets
            intersect.
        """
        names = [name for name in names if isinstance(name, str) and name.strip()]
        if concept_type == "grammar":
            # Drop empty keys so two all-punctuation labels never match.
            return {self._grammar_key(name) for name in names} - {""}
        # The Spanish gender rule is chosen by database file name, since the
        # database does not otherwise know its language.
        if self.database_path.name == "vocabulary_es.sqlite3":
            return {self._spanish_vocabulary_key(name) for name in names}
        return {name.strip().casefold() for name in names}

    def _matching(self, concept_type: str, concept: str,
                  standard_form: str | None = None) -> list[dict[str, Any]]:
        """Active and learned items whose form matches, active first, oldest first.

        Grammar concepts match by normalized label. Vocabulary matches when any
        written or dictionary form is shared, including Spanish adjective
        gender forms. Each result includes the meanings its questions were
        about (most recent first) and its last three questions.

        Args:
            concept_type: Already-validated type.
            concept: Spelling to look up.
            standard_form: Optional headword; also compared for vocabulary.

        Returns:
            List of dicts with ``id``, ``learned``, ``concept``,
            ``standard_form``, ``part_of_speech``, ``meanings`` and
            ``questions`` (newest first, at most three).
        """
        vocabulary = concept_type == "vocabulary"
        targets = self._match_keys(concept_type, concept, standard_form if vocabulary else None)
        matches = []
        # Scan active items, then learned ones. Each pass loads every item of
        # this type and compares keys in Python, because normalization
        # (gender endings, quote stripping) cannot be expressed in SQL.
        for learned, table, history in ((False, "concepts", "question_history"),
                                        (True, "already_learned", "learned_question_history")):
            for row in self.connection.execute(
                    f"SELECT id, concept, standard_form, part_of_speech FROM {table} "
                    "WHERE concept_type = ? ORDER BY id", (concept_type,)):
                names = (row["concept"], row["standard_form"]) if vocabulary else (row["concept"],)
                # Skip unless at least one normalized name is shared.
                if not targets & self._match_keys(concept_type, *names):
                    continue
                # Newest question first (history IDs increase with time).
                questions = self.connection.execute(
                    f"SELECT question, meaning FROM {history} WHERE concept_id = ? ORDER BY id DESC",
                    (row["id"],)).fetchall()
                # Distinct meanings in newest-first order (an ordered set).
                meanings = []
                for question in questions:
                    if question["meaning"] and question["meaning"] not in meanings:
                        meanings.append(question["meaning"])
                matches.append({"id": row["id"], "learned": learned, "concept": row["concept"],
                                "standard_form": row["standard_form"],
                                "part_of_speech": row["part_of_speech"], "meanings": meanings,
                                "questions": [question["question"] for question in questions[:3]]})
        return matches

    def matching_concepts(self, concept_type: str, concept: str,
                          standard_form: str | None = None) -> list[dict[str, Any]]:
        """Return the active and learned items with a matching form (see ``_matching``).

        Each result has ``id``, ``learned``, ``concept``, ``standard_form``,
        ``part_of_speech``, ``meanings`` and ``questions``. A matching word may
        still be a different item if it was saved for a different meaning.

        Args:
            concept_type: ``"vocabulary"`` or ``"grammar"``.
            concept: Spelling to look up.
            standard_form: Optional dictionary form to match as well.

        Returns:
            Matching items, active first, then by ID (oldest first).

        Raises:
            ValueError: For an invalid type or blank concept.
        """
        concept_type = self._validate_type(concept_type)
        concept = self._validate_text(concept, "concept")
        return self._matching(concept_type, concept, standard_form)

    def find_concept(self, concept_type: str, concept: str,
                     standard_form: str | None = None) -> dict[str, Any] | None:
        """Return the first item with a matching form, or None (see ``matching_concepts``).

        "First" means the oldest active match, or the oldest learned match if
        no active item matches.
        """
        matches = self.matching_concepts(concept_type, concept, standard_form)
        return matches[0] if matches else None

    def concept_by_id(self, concept_id: int) -> dict[str, Any] | None:
        """Return an active or learned item's basic fields, with ``learned`` set, or None.

        Args:
            concept_id: Item ID (unique across both tables).

        Returns:
            Dict with ``id``, ``concept_type``, ``concept``, ``standard_form``,
            ``part_of_speech`` and ``learned``; or ``None`` if not found.
            Question history is not included.
        """
        for learned, table in ((False, "concepts"), (True, "already_learned")):
            row = self.connection.execute(
                f"SELECT id, concept_type, concept, standard_form, part_of_speech FROM {table} WHERE id = ?",
                (concept_id,)).fetchone()
            if row is not None:
                return dict(row, learned=learned)
        return None

    def labels(self, concept_type: str) -> list[str]:
        """Every saved name of this type, active and learned, alphabetically.

        Duplicates are removed and sorting ignores case. Useful for showing a
        model the existing labels so it reuses them.

        Args:
            concept_type: ``"vocabulary"`` or ``"grammar"``.

        Returns:
            Sorted list of distinct ``concept`` strings.

        Raises:
            ValueError: For an invalid type.
        """
        concept_type = self._validate_type(concept_type)
        return sorted({row["concept"] for table in ("concepts", "already_learned")
                       for row in self.connection.execute(
                           f"SELECT concept FROM {table} WHERE concept_type = ?", (concept_type,))},
                      key=str.casefold)

    def _reactivate(self, concept_id: int) -> None:
        """Move a learned item and its question history back to active study.

        Runs inside the caller's transaction. The item keeps its ID and original
        creation time, so it returns near the front of the practice queue.

        Args:
            concept_id: ID of the item in ``already_learned``.

        Raises:
            KeyError: If no learned item has that ID.
        """
        row = self.connection.execute(
            "SELECT id, concept_type, concept, part_of_speech, standard_form, created_at "
            "FROM already_learned WHERE id = ?", (concept_id,)).fetchone()
        if row is None:
            raise KeyError(f"No learned concept with id {concept_id}")
        # Insert with the explicit old ID. last_reviewed_at is cleared so the
        # queue orders it by created_at. Mastery evidence/score are dropped.
        self.connection.execute(
            "INSERT INTO concepts(id, concept_type, concept, part_of_speech, standard_form, created_at, last_reviewed_at) "
            "VALUES (?, ?, ?, ?, ?, ?, NULL)",
            (row["id"], row["concept_type"], row["concept"], row["part_of_speech"],
             row["standard_form"], row["created_at"]),
        )
        # Copy history in original order (the rows get new history IDs, but
        # ORDER BY id keeps their relative order), then delete the originals
        # and the learned row. The history is deleted explicitly even though
        # the cascade would also do it.
        self.connection.execute(
            "INSERT INTO question_history(concept_id, question, asked_at, meaning) "
            "SELECT concept_id, question, asked_at, meaning FROM learned_question_history WHERE concept_id = ? ORDER BY id",
            (concept_id,),
        )
        self.connection.execute("DELETE FROM learned_question_history WHERE concept_id = ?", (concept_id,))
        self.connection.execute("DELETE FROM already_learned WHERE id = ?", (concept_id,))

    def record_question(self, concept_id: int, question: str) -> int:
        """Record another question for an active concept and return its event ID.

        Unlike ``add_concept``, this does not record a meaning and does not
        reactivate learned items.

        Args:
            concept_id: ID of an active item.
            question: The learner's question.

        Returns:
            The new ``question_history`` row ID.

        Raises:
            ValueError: If the question is blank.
            KeyError: If no active item has that ID (nothing is inserted).
        """
        question = self._validate_text(question, "question")
        with self.connection:
            # INSERT ... SELECT inserts zero rows when the concept does not
            # exist, so a rowcount of 0 detects a bad ID without a separate
            # lookup.
            cursor = self.connection.execute(
                "INSERT INTO question_history(concept_id, question, asked_at) "
                "SELECT id, ?, ? FROM concepts WHERE id = ?",
                (question, _timestamp(), concept_id),
            )
            if cursor.rowcount == 0:
                raise KeyError(f"No active concept with id {concept_id}")
        return int(cursor.lastrowid)

    def mark_learned(self, concept_id: int, *, evidence: str | None = None,
                     score: float | None = None) -> None:
        """Move an active concept and all its question history to learned.

        ``evidence`` is the learner input that demonstrated mastery and
        ``score`` the verifier's confidence; both are kept with the learned item.

        Args:
            concept_id: ID of an active item.
            evidence: Optional learner message that showed mastery.
            score: Optional reviewer confidence.

        Raises:
            KeyError: If no active item has that ID.

        Side effects:
            One transaction: inserts into ``already_learned`` and
            ``learned_question_history`` (same ID), then deletes the active rows.
        """
        with self.connection:
            row = self.connection.execute(
                "SELECT id, concept_type, concept, part_of_speech, standard_form, created_at "
                "FROM concepts WHERE id = ?",
                (concept_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"No active concept with id {concept_id}")
            # Keep the same ID so references (and a later reactivation) still
            # point at this item.
            self.connection.execute(
                "INSERT INTO already_learned(id, concept_type, concept, part_of_speech, standard_form, "
                "created_at, learned_at, mastery_evidence, mastery_score) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (row["id"], row["concept_type"], row["concept"], row["part_of_speech"],
                 row["standard_form"], row["created_at"], _timestamp(), evidence, score),
            )
            # Copy history in its original order, then remove the active copy.
            self.connection.execute(
                "INSERT INTO learned_question_history(concept_id, question, asked_at, meaning) "
                "SELECT concept_id, question, asked_at, meaning FROM question_history WHERE concept_id = ? ORDER BY id",
                (concept_id,),
            )
            self.connection.execute("DELETE FROM question_history WHERE concept_id = ?", (concept_id,))
            self.connection.execute("DELETE FROM concepts WHERE id = ?", (concept_id,))

    def defer_concept(self, concept_id: int) -> None:
        """Keep an active concept in study and move it to the end of the queue.

        Sets ``last_reviewed_at`` to now; the queue (``list_concepts``) orders
        by ``COALESCE(last_reviewed_at, created_at)``, so this item now sorts
        after everything not touched since.

        Raises:
            KeyError: If no active item has that ID.
        """
        with self.connection:
            cursor = self.connection.execute(
                "UPDATE concepts SET last_reviewed_at = ? WHERE id = ?",
                (_timestamp(), concept_id),
            )
            if cursor.rowcount == 0:
                raise KeyError(f"No active concept with id {concept_id}")

    def remove_concept(self, concept_id: int) -> None:
        """Remove an active entry by moving it to ``already_learned``.

        Nothing is ever deleted outright; this is ``mark_learned`` without
        evidence or score.

        Raises:
            KeyError: If no active item has that ID.
        """
        self.mark_learned(concept_id)

    def list_concepts(self, *, learned: bool = False,
                      concept_type: str | None = None) -> list[dict[str, Any]]:
        """Return active or learned entries, with their question histories.

        Args:
            learned: If True, list ``already_learned``; otherwise ``concepts``.
            concept_type: Optional filter, ``"vocabulary"`` or ``"grammar"``.

        Returns:
            One dict per item with all table columns plus ``questions`` (dicts
            with ``id``, ``question``, ``asked_at``, ``meaning``, oldest
            first). Active items are in practice-queue order: least recently
            reviewed (or created) first. Learned items are ordered by ID.

        Raises:
            ValueError: For an invalid ``concept_type``.
        """
        table = "already_learned" if learned else "concepts"
        history_table = "learned_question_history" if learned else "question_history"
        if concept_type is not None:
            concept_type = self._validate_type(concept_type)
        # The SQL is built from fixed table names only; the user-supplied
        # type is always passed as a bound parameter.
        sql = f"SELECT * FROM {table}"
        params: tuple[Any, ...] = ()
        if concept_type is not None:
            sql += " WHERE concept_type = ?"
            params = (concept_type,)
        if learned:
            sql += " ORDER BY id"
        else:
            # Practice queue: items never reviewed are ordered by creation
            # time, deferred items by when they were deferred; id breaks ties.
            sql += " ORDER BY COALESCE(last_reviewed_at, created_at), id"
        results = []
        # One history query per item (N+1 queries); fine for a personal
        # vocabulary list.
        for row in self.connection.execute(sql, params):
            entry = dict(row)
            entry["questions"] = [
                dict(question) for question in self.connection.execute(
                    f"SELECT id, question, asked_at, meaning FROM {history_table} "
                    "WHERE concept_id = ? ORDER BY id", (entry["id"],)
                )
            ]
            results.append(entry)
        return results

    def get_concept(self, concept_id: int, *, learned: bool = False) -> dict[str, Any]:
        """Return one entry and its question history, or raise ``KeyError``.

        Args:
            concept_id: Item ID.
            learned: Look in ``already_learned`` instead of ``concepts``.

        Returns:
            The item dict in the same shape as ``list_concepts`` entries.

        Raises:
            KeyError: If the item is not in the chosen table.
        """
        # Simple linear scan over list_concepts; loads every item's history.
        entries = self.list_concepts(learned=learned)
        for entry in entries:
            if entry["id"] == concept_id:
                return entry
        state = "learned" if learned else "active"
        raise KeyError(f"No {state} concept with id {concept_id}")

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self.connection.close()

    def __enter__(self) -> VocabularyDatabase:
        """Enter a ``with`` block and return this database."""
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        """Close the connection when the ``with`` block exits.

        Exceptions are not suppressed. Each write method commits its own
        transaction, so nothing is committed here.
        """
        self.close()


# Public names for ``from vocabulary_database import *``. (LANGUAGE_CODES is
# imported explicitly by other modules even though it is not listed here.)
__all__ = ["CONCEPT_TYPES", "DEFAULT_DATABASE_PATH", "VocabularyDatabase",
           "database_path_for_language"]
