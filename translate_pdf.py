#!/usr/bin/env python3
"""Translate selectable text in a PDF with the OpenAI Responses API.

Usage: python translate_pdf.py input.pdf --target Spanish
Requires PyMuPDF and OPENAI_API_KEY. Writes a translated PDF and a token-based
cost report beside the source PDF. Original graphics and layout are not kept.

Role in the project: a standalone helper for producing target-language reading
material from an English PDF (the output can then be fed to
``pdf_to_book_jsonl.py``). It is not imported by the reader app and keeps its
own minimal HTTP code instead of using ``openai_client.py``.

Pipeline per source page: extract plain text -> split into chunks of at most
``CHUNK_CHARS`` characters on line boundaries -> translate each chunk ->
re-wrap the translation and lay it out as plain text on one or more new pages
of the same size. Token usage is summed across all calls for the cost report.

Outputs (beside the source): ``<stem>_<target>.pdf`` and
``<stem>_<target>_cost.txt``, where ``<target>`` is a lower-cased slug of
``--target`` (e.g. "Spanish" -> "spanish").
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import textwrap
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from charges import CHAT_PRICES, charge_context, record_charge

# OpenAI Responses API endpoint.
API_URL = "https://api.openai.com/v1/responses"
# Default translation model (cheap and good enough for prose).
DEFAULT_MODEL = "gpt-4.1-mini"
# Maximum characters per translation request. Roughly 1,250 English tokens,
# which keeps each request (and its output) well within model limits.
CHUNK_CHARS = 5000
# Standard API rates, USD per million tokens, taken from the shared price
# table in charges.py. Each value is (input rate, output rate). Only these
# models are accepted by --model, since the cost report needs a known rate.
MODEL_PRICES = {name: (input_rate, output_rate) for name, (input_rate, _, output_rate) in CHAT_PRICES.items()}


def api_request(text: str, target: str, key: str, model: str) -> tuple[str, int, int, str]:
    """Translate one chunk of text with a single Responses API call.

    Args:
        text: English text to translate (at most ``CHUNK_CHARS`` characters).
        target: Target language name or code, inserted into the instructions.
        key: OpenAI API key.
        model: Model name to request.

    Returns:
        ``(translation, input_tokens, output_tokens, model)`` where ``model``
        is the exact model version reported by the API.

    Raises:
        RuntimeError: On HTTP/network errors, an empty translation, missing
            usage data, or a response that did not complete (e.g. cut off).
    """
    payload = {
        "model": model,
        # Don't keep the request/response on OpenAI's side; nothing here needs
        # to be retrieved later.
        "store": False,
        "instructions": (
            f"Translate the provided English text into {target}. Preserve paragraph breaks and meaning. "
            "Return only the translation, with no notes or commentary."
        ),
        "input": text,
        # Output budget scales with input size (2 tokens per input character is
        # very generous, since a token is ~4 characters), clamped to
        # 2,000-10,000 so short chunks still have room and long ones are capped.
        "max_output_tokens": max(2000, min(10000, len(text) * 2)),
    }
    req = urllib.request.Request(API_URL, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Authorization": f"Bearer {key}",
                                          "Content-Type": "application/json"}, method="POST")
    try:
        # Longer timeout than the chat helpers: a full chunk of output can be slow.
        with urllib.request.urlopen(req, timeout=180) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenAI API returned HTTP {exc.code}: {detail[:1000]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach OpenAI API: {exc.reason}") from exc

    # Collect text from every "output_text" part of every "message" item in the
    # response's "output" list (skipping reasoning/tool items).
    output = "".join(part.get("text", "")
                     for item in result.get("output", []) if item.get("type") == "message"
                     for part in item.get("content", []) if part.get("type") == "output_text").strip()
    record_charge(result, model, "translate: translate text", f"to {target}, {len(text):,} characters")
    usage = result.get("usage") or {}
    if not output or not usage:
        raise RuntimeError("OpenAI API returned no translation or token usage.")
    # Anything other than "completed" (usually "incomplete" from hitting
    # max_output_tokens) means the translation may be truncated.
    if result.get("status") != "completed":
        raise RuntimeError(f"OpenAI response was not completed (status: {result.get('status')}).")
    return output, int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0)), result.get("model", model)


def chunks(text: str, limit: int = CHUNK_CHARS) -> list[str]:
    """Split on paragraph boundaries, keeping each request within a safe size.

    Lines are packed greedily into chunks joined by ``"\\n"`` (so blank lines
    and paragraph breaks survive). A single line longer than ``limit`` is cut
    at the last space before the limit (or hard-cut if there is none) and each
    piece becomes its own chunk.

    Args:
        text: Page text to split.
        limit: Maximum characters per chunk.

    Returns:
        Chunks in order; an empty list for empty text.
    """
    result: list[str] = []
    current = ""
    for paragraph in text.splitlines():
        part = paragraph
        # Break an over-long line into limit-sized pieces at word boundaries.
        while len(part) > limit:
            cut = part.rfind(" ", 0, limit + 1)
            # No usable space (or only at position 0): cut mid-word.
            if cut < 1:
                cut = limit
            # Flush the chunk in progress first so ordering is preserved.
            if current:
                result.append(current)
                current = ""
            result.append(part[:cut])
            part = part[cut:].lstrip()
        # Append the (remaining) line to the current chunk, starting a new
        # chunk if it would overflow the limit.
        addition = ("\n" if current else "") + part
        if len(current) + len(addition) > limit:
            result.append(current)
            current = part
        else:
            current += addition
    if current:
        result.append(current)
    return result


def translate_text(text: str, target: str, key: str, model: str) -> tuple[str, int, int, str]:
    """Translate a page's text chunk by chunk and total the token usage.

    Whitespace-only chunks are not sent to the API (an empty string is kept in
    their place).

    Args:
        text: Full text of one page.
        target: Target language.
        key: OpenAI API key.
        model: Requested model.

    Returns:
        ``(translation, input_tokens, output_tokens, model)``; the chunk
        translations are joined with newlines, and ``model`` is the version
        reported by the last API call.

    Raises:
        RuntimeError: Propagated from ``api_request``.
    """
    translated_parts: list[str] = []
    input_tokens = output_tokens = 0
    actual_model = model
    for piece in chunks(text):
        if not piece.strip():
            translated_parts.append("")
            continue
        translated, incoming, outgoing, actual_model = api_request(piece, target, key, model)
        translated_parts.append(translated)
        input_tokens += incoming
        output_tokens += outgoing
    return "\n".join(translated_parts), input_tokens, output_tokens, actual_model


def main() -> int:
    """Command-line entry point: translate a PDF and write the PDF and cost report.

    Returns:
        0 on success, 2 if PyMuPDF is missing or the PDF has no selectable
        text. Argument errors exit via ``parser.error``; API errors raise
        ``RuntimeError`` (handled in the ``__main__`` block).

    Side effects:
        Calls the OpenAI API (billed), prints progress to stderr, and writes
        two files beside the source PDF.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path, help="English PDF with selectable text")
    parser.add_argument("--target", required=True, help="Target language name or code, such as Spanish or es")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"OpenAI model (default: {DEFAULT_MODEL})")
    args = parser.parse_args()
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        parser.error("Set OPENAI_API_KEY to your OpenAI API key.")
    if args.model not in MODEL_PRICES:
        parser.error(f"No cost rates are configured for {args.model!r}; choose one of {', '.join(MODEL_PRICES)}.")
    pdf_path = args.pdf.expanduser().resolve()
    if not pdf_path.is_file():
        parser.error(f"PDF not found: {pdf_path}")
    # Filename-safe slug of the target: lower-case alphanumerics, everything
    # else becomes "_" (e.g. "Brazilian Portuguese" -> "brazilian_portuguese").
    target_slug = "".join(c.lower() if c.isalnum() else "_" for c in args.target).strip("_")
    output = pdf_path.with_name(f"{pdf_path.stem}_{target_slug}.pdf")
    cost_path = pdf_path.with_name(f"{pdf_path.stem}_{target_slug}_cost.txt")
    # Imported lazily so --help and argument errors work without PyMuPDF.
    try:
        import pymupdf
    except ImportError:
        print("Missing dependency: install PyMuPDF with python -m pip install pymupdf", file=sys.stderr)
        return 2

    source_doc = pymupdf.open(pdf_path)
    # A PDF with no extractable text on any page is almost certainly scanned
    # images; translating it would just produce blank pages.
    if not any(page.get_text().strip() for page in source_doc):
        source_doc.close()
        print("No selectable text found. Run OCR on this scanned PDF first.", file=sys.stderr)
        return 2
    translated_doc = pymupdf.open()  # new, empty PDF
    input_tokens = output_tokens = 0
    actual_model = args.model
    try:
        for index, page in enumerate(source_doc):
            original = page.get_text("text").strip()
            with charge_context(f"Translate PDF: {pdf_path.name} to {args.target}, page {index + 1}"):
                translated, incoming, outgoing, actual_model = translate_text(original, args.target, key, args.model)
            input_tokens += incoming
            output_tokens += outgoing

            # Text area: the page minus a 42 pt (~0.58 inch) margin on each side.
            box = pymupdf.Rect(42, 42, page.rect.width - 42, page.rect.height - 42)
            # Approximate characters per line, assuming an average glyph width
            # of ~5.2 pt for 10 pt Helvetica; never narrower than 20 chars.
            line_width = max(20, int(box.width / 5.2))
            lines: list[str] = []
            # Wrap each paragraph ourselves (so we can count lines); blank
            # lines are kept as empty lines to preserve paragraph spacing.
            for paragraph in translated.splitlines():
                lines.extend(textwrap.wrap(paragraph, width=line_width, break_long_words=True) if paragraph else [""])
            # Lines per output page: 10 pt font x 1.2 line height = 12 pt per line.
            per_page = max(1, int(box.height / 12))
            # Translations are often longer than the source, so one source page
            # may spill onto several output pages. max(1, ...) ensures even an
            # empty page produces one (blank) output page, keeping page counts
            # aligned with the source.
            for start in range(0, max(1, len(lines)), per_page):
                out_page = translated_doc.new_page(width=page.rect.width, height=page.rect.height)
                out_page.insert_textbox(box, "\n".join(lines[start:start + per_page]),
                                        fontsize=10, fontname="helv", lineheight=1.2)
            print(f"Translated page {index + 1}/{len(source_doc)}", file=sys.stderr)

        translated_doc.save(output)
    finally:
        translated_doc.close()
        source_doc.close()

    # Cost = tokens x (USD per million tokens) / 1,000,000, for input and output.
    input_rate, output_rate = MODEL_PRICES[args.model]
    input_cost = input_tokens * input_rate / 1_000_000
    output_cost = output_tokens * output_rate / 1_000_000
    total_cost = input_cost + output_cost
    report = (
        f"Translation cost estimate\n"
        f"Source PDF: {pdf_path.name}\n"
        f"Translated PDF: {output.name}\n"
        f"Target language: {args.target}\n"
        f"Model: {actual_model}\n"
        f"Input tokens: {input_tokens:,} at ${input_rate:.2f} per 1M = ${input_cost:.6f}\n"
        f"Output tokens: {output_tokens:,} at ${output_rate:.2f} per 1M = ${output_cost:.6f}\n"
        f"Estimated total: ${total_cost:.6f} USD\n\n"
        "This estimate uses standard token rates configured in translate_pdf.py. "
        "Actual billing may differ if rates, discounts, or account terms differ."
    )
    cost_path.write_text(report + "\n", encoding="utf-8")
    print(f"Saved translated PDF: {output}")
    print(f"Saved pricing report: {cost_path}")
    return 0


if __name__ == "__main__":
    # API failures surface as RuntimeError; show a one-line message instead
    # of a traceback.
    try:
        raise SystemExit(main())
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
