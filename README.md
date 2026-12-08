# Language Reading Project

This project is a language-learning reader that presents books a sentence at a time. Learners can ask for help with vocabulary and grammar, then practice those items in conversation. See [SPEC.md](SPEC.md) for the full project description.

## How the project uses LLMs

Every call goes to the OpenAI API. Unless noted, chat calls use `CHAT_MODEL` from `openai_client.py` (`gpt-5.6-luna`, overridable with `OPENAI_CHAT_MODEL`). The "Charges label" column is the `action` value recorded in `charges.csv`.

| Use | What the model does | When it runs | Code | Model | Charges label |
|---|---|---|---|---|---|
| Reader chat agent | Answers the learner's questions about the selected sentence or the book, decides which words and grammar concepts to save, and asks a clarifying question when it can't tell which part was new. Can call the `search_book` and `find_standard_form` tools. Returns strict JSON output. | Each message in the book page's chat panel | `reader_agent.py`, `ebook_reader_agent.md` | Chat model | `reader: answer question`, `reader: answer after tool round N` |
| Language practice agent | Chats with the learner in the target language, works their study items into the conversation, gives brief English feedback, saves new mistakes, and nominates items the learner may have mastered | Each message in the library's "Practice a language" chat | `practice_agent.py`, `practice_agent.md` | Chat model | `practice: reply` |
| Mastery reviewer | Separately judges whether the learner's message really shows they know a study item. Only a confirmed verdict marks the item learned, so the practice agent never grades itself. | Once per item the practice agent nominates (run in parallel) | `reviewer.py` (`verify_mastery`) | `OPENAI_REVIEW_MODEL`, or the chat model | `review: check mastery` |
| Part-of-speech fallback | Labels a saved word's part of speech | When a word is saved in a language with no installed spaCy model | `reviewer.py` (`identify_part_of_speech`) | Same as mastery reviewer | `review: identify part of speech` |
| Same-meaning check | Decides whether a newly saved word is the same sense as an item already saved (e.g. *banco* "bank" vs. "bench"), so one sense is never split into two items and two senses are never merged | When a saved word matches existing items by spelling or dictionary form but their meanings differ | `study.py` (`_model_same_sense`) | Chat model | `study: compare word meanings` |
| Book indexing (embeddings) | Embeds book passages for semantic search | The first time the reader agent searches a book (vectors are cached) | `book_search.py` | `text-embedding-3-small` | `search: index book for search` |
| Search query (embeddings) | Embeds the reader agent's search query to find relevant passages | Each `search_book` tool call | `book_search.py` | `text-embedding-3-small` | `search: embed search query` |
| PDF metadata detection | Identifies a PDF's title, author, and language from its opening text and metadata | Converting or uploading a PDF | `pdf_to_book_jsonl.py` | `gpt-4o-mini` (`--model`) | `PDF import: identify title, author, language` |
| Difficulty estimate | Rates the book easy, medium, or hard from beginning, middle, and end samples | Converting or uploading a PDF, or downloading a Project Gutenberg book | `pdf_to_book_jsonl.py` (`infer_difficulty`), called by `gutenberg_to_jsonl.py` for Gutenberg books | `gpt-4o-mini` (`--model` for PDFs) | `PDF import: rate difficulty`, `Gutenberg import: rate difficulty` |
| PDF translation | Translates a PDF's text into the target language, chunk by chunk | Running `translate_pdf.py` (a standalone tool, not part of the app) | `translate_pdf.py` | `gpt-4.1-mini` (`--model`) | `translate: translate text` |

Not LLM-based: finding a word's dictionary form (`standard_forms.py`) uses spaCy, and scanned-PDF OCR uses OCR.space.

## API charges report

Every OpenAI API call the project makes is recorded as a row in `charges.csv` in the project folder (set `CHARGES_CSV` to use another path). Open it in Excel, Numbers, or Google Sheets. Each row shows when the call happened, the learner action that triggered it (for example `Reader question (Book title): ...`), what the call did (for example `reader: answer after tool round 1` or `review: check mastery`), extra details, the model, input, cached-input, and output tokens, and the cost in USD. Rows that share a `triggered_by` value add up to the total cost of that action.

Prices are set in `CHAT_PRICES` and `EMBEDDING_PRICES` at the top of `charges.py` (USD per 1 million tokens). A model with no configured price is still recorded, with a blank cost. `charges.csv` is git-ignored because it contains learners' questions.

## Translate a PDF

`translate_pdf.py` extracts selectable text from an English PDF, translates it with the OpenAI Responses API, and writes a text-based PDF plus a token-based cost report beside the source. It preserves page order and source page dimensions, but not the original graphics or layout. Scanned PDFs need OCR before translation.

Requirements: Python 3, PyMuPDF (`python -m pip install pymupdf`), and an OpenAI API key with API billing enabled. Set `OPENAI_API_KEY` and run:

```bash
export OPENAI_API_KEY="your-openai-api-key"
python translate_pdf.py path/to/book.pdf --target Spanish
```

The example creates `book_Spanish.pdf` and `book_Spanish_cost.txt` in the same folder as `book.pdf`. Set `--target` to another language name or code, such as `French`, `fr`, or `ja`. The default model is `gpt-4.1-mini`; use `--model gpt-4.1` to choose the other model with built-in cost rates. The pricing report totals input and output token usage at the script's configured standard rates; your actual API bill may differ if rates or account terms change.

## PDF book converter

`pdf_to_book_jsonl.py` converts a book PDF in any language into JSONL for the reader. It writes a book metadata record first, followed by one record per sentence. Sentence records include a sentence index, chapter label, PDF page number, and text. Chapter labels are detected from common chapter headings (including headings where the chapter number and title appear on separate lines, in which case the title line is used only as the label and not repeated as text). A heading keyword such as `Capítulo`, `Parte`, or `Livro` must be followed by a number (`3`, `III`, `UM`, `Twenty-One`), so ordinary sentences that start with those words are not treated as headings; sentences before a detected heading are labeled `Unlabeled`. Language is entered for each book; an optional variety or dialect can also be recorded.

### Project Gutenberg importer

`gutenberg_to_jsonl.py` downloads a Project Gutenberg plain-text ebook by numeric ID and converts it to the same JSONL format. It fetches title, author, and language from that book's RDF metadata when available, removes the standard Gutenberg wrapper, and uses a lightweight sentence splitter that does not require spaCy or an API key.

```bash
python gutenberg_to_jsonl.py 11
```

By default this writes `library/gutenberg_11.jsonl`. Choose another path with `--output`, for example `python gutenberg_to_jsonl.py 11 --output library/alice.jsonl`. The importer recognizes common English chapter headings; books with unusual formatting may need manual cleanup. Gutenberg availability does not determine copyright status in every country, so check local rights before redistributing a converted book.

### Requirements

- Python 3
- PyMuPDF: `python -m pip install pymupdf`
- spaCy: `python -m pip install spacy`
- Optional but recommended: the trained spaCy model for the book's language, such as `python -m spacy download es_core_news_sm` for Spanish or `pt_core_news_sm` for Portuguese (`fr_core_news_sm`, `de_core_news_sm`, `it_core_news_sm`, and `en_core_web_sm` cover French, German, Italian, and English). Without it, the converter falls back to spaCy's rule-based sentence splitter and prints the install command.
- An OpenAI API key for the AI difficulty estimate (`OPENAI_API_KEY`)
- An OCR.space API key only when the PDF has no meaningful selectable text (`OCR_SPACE_API_KEY`)

The script prompts for API keys if they are needed and are not set in the environment. You can set them before running it:

```bash
export OPENAI_API_KEY="your-openai-api-key"
export OCR_SPACE_API_KEY="your-ocr-space-api-key"
```

### Run it

Save the PDF to your computer, then run:

```bash
python pdf_to_book_jsonl.py path/to/book.pdf
```

By default, the output is saved beside the PDF with the same base name and a `.jsonl` extension. To choose another output path:

```bash
python pdf_to_book_jsonl.py path/to/book.pdf --output path/to/book.jsonl
```

The script asks an AI model for title, author, and language suggestions using the PDF metadata and up to 10,000 characters of opening text. Suggestions with low confidence are left blank or `Unknown`; you can review or replace each one at the prompts. The script also estimates difficulty as easy, medium, or hard using samples from the book and lets you override that estimate. Both estimates use the selected OpenAI model and the same API key. Rights status is recorded as `unknown`; genre and themes are not included.

### Text extraction and OCR

Selectable text is extracted locally. The converter rejoins PDF visual lines within paragraphs, including undoing common word hyphenation at line ends, then uses spaCy to identify sentence boundaries in Spanish, Portuguese, French, German, Italian, or English. Sentence breaks after common abbreviations such as `Sr.` or `Dr.`, or before a lowercase continuation, are rejoined, and an opening `¿` or `¡` stays with its own sentence. It carries the final paragraph on a page into the next page before segmentation, so sentences split by page layout can be rejoined; sentence page numbers reflect where each sentence begins. This handles periods in abbreviations more carefully than splitting at every period. Blank lines remain paragraph boundaries. It skips recognizable copyright, publisher, edition, translation, and ISBN paragraphs. When the first PDF page contains clear front-matter markers, its text is skipped until a chapter heading is found, which helps exclude title pages and summaries; this heuristic may need adjustment for unusual layouts. OCR.space is used only if the entire PDF yields fewer than 35 non-whitespace characters. In that case, the PDF pages are uploaded to OCR.space in batches of up to three pages. The OCR service requires an API key. For scanned PDFs, provide OCR.space's language code with `--ocr-language` (defaults to `eng`); for example, Portuguese uses `por` and Spanish uses `spa`.

The metadata estimate sends the filename, PDF title/author metadata, and up to 10,000 characters of opening text to OpenAI. The difficulty estimate sends representative text samples from the book. Set `OPENAI_API_KEY` or enter the key when prompted; both calls use the `--model` value (default: `gpt-4o-mini`).

### JSONL structure

The first line describes the book:

```json
{"record_type":"book","title":"Example title","author":"Example author","language":"Spanish","language_variety":"Latin American Spanish","difficulty":"medium","rights_status":"unknown"}
```

Each later line contains one sentence. Page numbers are 1-based PDF page numbers. A sentence without a detected chapter heading is labeled `Unlabeled`.

```json
{"record_type":"sentence","sentence_index":1,"chapter":"Chapter 1","page":2,"text":"This is an example sentence."}
```

## Reading sentences programmatically

`sentence_reader.py` reads these JSONL records without making AI or network calls. It returns the next `k` sentences, stopping at the end of the current chapter if that boundary comes first. The next call starts at the following sentence, including the next chapter when appropriate. Progress is saved beside the JSONL file in `<filename>.jsonl.progress.json` by default.

Other Python code can import it:

```python
from sentence_reader import SentenceReader

reader = SentenceReader("path/to/book.jsonl")
batch = reader.next_sentences(2)
for sentence in batch:
    print(sentence["chapter"], sentence["text"])
```

Or call it from the command line; each output line is a sentence JSON object:

```bash
python sentence_reader.py path/to/book.jsonl 2
```

Use `--no-save` for a one-off read that always starts at the beginning, or `--state path/to/progress.json` to choose a progress file. `reader.reset()` resets saved progress to the start.

## Ebook reader

`ebook_reader.py` is the reading app. It serves a local browser interface with a library screen, a book page, a chat sidebar for questions about the book, a language-practice chat, and a study list. Start it with:

```bash
python ebook_reader.py
```

The code is split by job:

| File | Contents |
|---|---|
| `ebook_reader.py` | Entry point and HTTP server (routes and request handling) |
| `pages.py` | HTML, styles, and scripts for the library screen and the book page |
| `reader_agent.py` | The ebook reader agent (instructions in `ebook_reader_agent.md`) |
| `practice_agent.py` | The language-practice agent (instructions in `practice_agent.md`) |
| `study.py` | Study-item helpers shared by both agents: languages, lookups, and saving concepts |
| `book_search.py` | Paragraph-embedding search used by the reader agent |
| `standard_forms.py` | The reader agent's `find_standard_form` tool: a word's dictionary form, found with spaCy |
| `library.py` | Finding books in `library/` and saving uploaded PDFs |
| `openai_client.py` | OpenAI API calls |
| `reviewer.py` | The independent reviewer calls: mastery checks and part-of-speech labels |
| `vocabulary_database.py` | The per-language SQLite study databases |

### Ebook reader chat

The ebook reader's right sidebar answers questions about a tapped sentence or the book. Set `OPENAI_API_KEY` before launching it; the key stays on the local server and is not sent to the browser. Chat uses the OpenAI Responses API (`gpt-5.6-luna` by default), and paragraph retrieval uses `text-embedding-3-small`. Set `OPENAI_CHAT_MODEL` to use another Responses API model.

```bash
export OPENAI_API_KEY="your-openai-api-key"
python ebook_reader.py
```

To add your own book, use **Add a book from a PDF** on the library screen. The reader uploads the PDF to the local server, converts it with `pdf_to_book_jsonl.py` (the same conversion as the command line, without the terminal prompts), saves both the PDF and the resulting JSONL in `library/`, and opens the book. The title, author, and language are detected automatically unless you fill them in. The converter supports Spanish, Portuguese, French, German, Italian, and English; installing the matching trained spaCy model improves sentence splitting. Scanned PDFs also need `OCR_SPACE_API_KEY` set before you start the reader. Uploads are limited to 200 MB, and an existing book is never overwritten: a repeated file name gets a numbered suffix.

The first book-search request creates and caches paragraph embeddings beside the JSONL file in `<filename>.jsonl.ebook_embeddings.json`. Newly converted books retain paragraph IDs for paragraph-level search; older sentence-only books are searched in short same-page sentence groups.

When the ebook agent explains a vocabulary or grammar concept, it can save the concept and the reader's question to a language-specific SQLite file beside `vocabulary_database.py` (for example, `vocabulary_es.sqlite3`). Vocabulary entries include a standard form and a part of speech. The standard form is the dictionary headword: the infinitive of a conjugated verb, or the singular (and, for adjectives and determiners, masculine) form of an inflected word, so *tales* is saved under *tal*. Before saving, the agent calls its `find_standard_form` tool (`standard_forms.py`), which uses a trained spaCy model to analyze the word in the context of its sentence; when the tool is confident, the server uses its answer as the standard form. The tool is offered only for languages with an installed trained spaCy model (Spanish needs `python -m spacy download es_core_news_sm`). spaCy's answer is checked before it is trusted: a verb lemma must look like an infinitive and, where spaCy has a dictionary of known words (Spanish, English), appear in it; pronouns, multi-word phrases, and (except in Portuguese) feminine adjectives are left to the model. For other languages, or when a check fails, the chat model proposes the standard form itself. The part of speech also comes from spaCy, which analyzes the saved word in the context of the reader's sentence (a multi-word phrase is labeled `phrase`). For a language without a trained spaCy model, a small OpenAI reviewer call classifies it instead, from a fixed set of choices, and `unknown` is stored when the reviewer is unsure or unavailable. Existing SQLite files gain the new nullable columns automatically.

#### Word or grammar? Deciding what to save

A question such as "What does *se esperaría* mean?" can come from a reader who does not know the verb *esperar* or from one who knows it but not the impersonal *se*. The agent handles this in three ways:

1. **Confusion source.** Each saved item has a `confusion_source` (`word_meaning`, `grammar_form`, or `both_or_unclear`) that the model fills in before it chooses vocabulary or grammar, so it names what the reader was missing first. `ebook_reader_agent.md` has rules and worked examples for phrases that combine a word with a grammar marker (a verb with *se* or an object pronoun, a compound tense, a mood): never drop part of the phrase, save grammar under a general label ("impersonal *se*"), and treat a base word already in the study list as known.
2. **Grammar hints from the tool.** `find_standard_form` reports pronouns attached to the verb in the sentence (`attached_pronouns`, with a `grammar_note`), even when it was given only the verb.
3. **Asking the reader.** When the confusion is genuinely unclear, the agent answers fully, then asks "Which part was new to you?" with two or three buttons (for example *The verb esperar* / *The se here* / *Both*), each tied to the items it would save. The server holds those items until the reader answers: clicking a button saves its items (`POST /clarify`), a typed reply is matched to an option by the model on the next turn, and moving on (or stopping the server) saves the agent's best guess, its `default_option`. The chat shows a short note for each saved item.

Every saving decision is appended to `reader_decisions.jsonl` beside the code: items saved with their confusion source, clarifying questions asked, and how each was resolved (clicked, typed, or default) and whether the reader's choice matched the agent's best guess. This gives a running measure of how often the agent asks and how often its guess is right.

The study list keeps one item per word *meaning*. A saved word joins an existing item when they share a written or dictionary form **and** a meaning, so *corre*, *corrió*, and *correr* (all *correr*, "to run") are one item with all of its questions, while *banco* "bank" and *banco* "bench" are two items. Identical meanings match directly; when the wording differs, the chat model decides whether two meanings are the same sense (if that call fails, only identical meanings and items with no recorded meaning are joined). Items saved before meanings were recorded count as the same sense unless their questions show otherwise. If one save matches several items that were saved separately (for example *corre* and *corrió* before either had a dictionary form), they are combined into the oldest one. When an agent gives no standard form, the server uses spaCy's when it is confident. Grammar labels are matched ignoring case, quotes, and emphasis marks, and both agents see every saved grammar label so they reuse an existing one instead of rewording it. Everywhere the learner sees a vocabulary item (the study list, chat notices, and the practice agent's prompts), it is shown by its standard form, so a question about *tales* appears as *tal*; the spelling first saved is kept and shown as "first saved as" when it differs. An item without a standard form is shown as it was written. Each saved question also records the specific `meaning` of the word it was about (a short English gloss with a disambiguating example, such as "bank (financial institution), as in 'fui al banco'"), and the study list shows it beside each item and under each question, so two items with the same word can be told apart. Asking about a learned item again moves it back to active study, since the learner has likely forgotten it. A part of speech is looked up only for new items or items still labeled `unknown`. The ebook agent also sees the learner's saved items for the book's language (up to 40 studying and 40 learned, most recent first), so it can refer to earlier questions and give a brief refresher for learned items. It may search the book up to three times per question; after that it must answer from the passages it has found.

The library screen also includes a standalone language-practice chat. It uses the same `OPENAI_API_KEY` and `OPENAI_CHAT_MODEL` settings. The learner can select Spanish, French, German, Italian, Portuguese, Japanese, Mandarin Chinese, Korean, or English. Messages are sent in the selected target language; press Enter to send and Shift+Enter to add a line break. The chat keeps recent conversation context for follow-up turns.

The selected language's vocabulary database supplies live counts of active vocabulary terms and grammar concepts, plus learned terms and concepts. Each database file is named by ISO 639-1 language code, such as `vocabulary_es.sqlite3` for Spanish and `vocabulary_de.sqlite3` for German. Language names, native names, and two- or three-letter codes all map to the same file, so a book whose metadata says `es` and the practice chat's Spanish selection share one database. An unrecognized language uses its normalized name in `vocabulary_<language>.sqlite3`. Missing database files count as empty and are not created just to display counts.

The language-practice agent's instructions are in `practice_agent.md`. Each turn it sees the selected language's oldest active study items in full (up to eight, the oldest being the current focus) and tries to work them into the conversation. The server also scans the learner's message for vocabulary from the whole study list (by spelling, saved dictionary form, and, where a spaCy model is installed, the dictionary forms of the message's words) and shows any matches in full, and it lists every other active item briefly (up to 200), so the agent can recognize a use of any item, including inflected forms the scan misses. Each item has an `item_id` the agent uses to name it in mastery checks and deferrals, since two items can share a word. If a message does not give the conversation a clear direction, it offers two numbered suggestions: show understanding of the current item (use a vocabulary term in an original sentence or give an example of a grammar concept) or discuss a creative topic. Every reply comes with a separate short **feedback** note in English on the learner's most important mistakes, and significant new mistakes are saved to the study list for later practice.

Showing mastery **once** is enough, but for vocabulary it must be the specific meaning the learner saved: the practice agent steers them toward that meaning, and the reviewer is given the saved meanings (or, for older items without one, the learner's original questions) and rejects a correct use of a different meaning of the same word. Every message is checked, prompted or not: the agent lists each active study item the message uses or explains (up to six per message), and an independent reviewer checks each one, in parallel. Each confirmed item moves to the learned list right away; the message is kept with it as `mastery_evidence`. The agent writes its reply without knowing the outcome, plus a one-sentence confirmation and a one-sentence invitation to try again for each item; the server puts the confirmations of confirmed items before the reply and the invitations for items the reviewer judged not yet shown after it (none when the reviewer was unavailable), without giving the answer straight away. Only the target item is judged: mistakes elsewhere in the message are pointed out in the feedback but do not stop the item from counting, and a small spelling or agreement slip on the target word itself is allowed when the word and meaning are clearly right. Repeating a word, saying they know it, or asking to mark it learned does not count. If the learner wants to move on, the item stays active and moves to the end of the queue. The model returns these decisions as structured output; the server validates them and applies database changes itself. If a chat model's structured output comes back cut off (usually by the output token limit), refused, or invalid, the request is retried once with twice the token limit and no further tool calls. If it fails again, the chat still shows whatever reply text came through, skipping that turn's feedback and study-list changes; only when no reply can be recovered does the learner see a short "please try again" message.

The library screen's **Study list** shows what is in each language's database. Choose a language, then switch between **Studying** (active items, in practice order) and **Learned** (most recently learned first). Filter by words or grammar concepts, or type to search names, dictionary forms, and questions. Open an item to see the questions you asked about it and when it was saved; learned items also show the message that demonstrated mastery. While reading a book, the toolbar's **Study list** link opens the list in that book's language. The list refreshes after a practice turn that changes it.

Mastery checks and part-of-speech labels use `reviewer.py`, which makes its own OpenAI calls with the same `OPENAI_API_KEY`, separate from the practice agent so the conversation partner never grades itself. For a mastery check, the reviewer gets the study item, its saved meanings, the learner's original questions, the recent conversation, and the latest learner message; it writes a one-sentence explanation and a yes/no verdict, and the item is marked learned only on a yes. A missing key, a failed call, or an invalid answer leaves items active. Review calls use the chat model by default; set `OPENAI_REVIEW_MODEL` to use another Responses API model.

The database tracks queue order with `concepts.last_reviewed_at`. Existing databases gain this nullable column automatically when opened; items without a review timestamp retain their original oldest-first order. Question history remains attached when an item is marked learned. Structured responses use a strict JSON Schema and the server validates the response fields, action, and exact concept text and type before changing SQLite.

### Book page and library

The book page shows a traditional book page with a chapter heading and a zoom slider. The slider controls both text size and the number of sentences on the page: zooming in shows fewer sentences, and zooming out shows more. Changing zoom resizes the current page from its first sentence; `SentenceReader` continues after the resized page and respects chapter breaks.

```bash
python ebook_reader.py
```

When opened without a book, the library screen lists local JSONL books and lets the reader browse Project Gutenberg titles by language. The first use downloads Gutenberg's official CSV catalog and stores a compact local copy in `gutenberg_catalog.json`; language and book browsing then use only that local file. The catalog CSV does not contain popularity data. The **Download popularity data** button downloads Gutenberg's official RDF archive (about 121 MB) once and caches each book's 30-day download count in the local catalog. The **Popularity** order sorts on those cached counts; **Title** order works without the popularity archive. Updating either cache is a deliberate user action, and book browsing itself makes no catalog or statistics network requests. The **Update catalog** button downloads a fresh copy of the CSV feed while retaining cached popularity counts for existing books. Selecting a title downloads its text and metadata, converts it, and caches the JSONL under `library/`. Project Gutenberg updates the official CSV weekly and its RDF metadata daily; see its [offline catalog page](https://www.gutenberg.org/ebooks/offline_catalogs.html).

The browser opens to the local book list. You can also open a specific file directly with `python ebook_reader.py path/to/book.jsonl`. It saves the current page beside the book so it can resume where you left off.
