"""Record every OpenAI API charge as a row in a CSV report.

Each API call that returns token usage is appended to ``charges.csv`` (or the
path in the ``CHARGES_CSV`` environment variable) with what caused it and what
it cost. The file opens directly in Excel, Numbers, or Google Sheets.

Columns:

* ``timestamp`` -- local time of the call.
* ``triggered_by`` -- the learner action that led to the call, such as
  "Reader question: ..." (set with :func:`charge_context`). Several rows can
  share one trigger, e.g. a question that needed book searches.
* ``action`` -- what this specific call did, such as "reader: answer".
* ``details`` -- extra context for the call (a search query, a word, a file).
* ``model`` -- the model that was billed.
* ``input_tokens`` / ``cached_input_tokens`` / ``output_tokens`` -- usage as
  reported by OpenAI. Cached tokens are part of the input total and are billed
  at the cheaper cached rate.
* ``cost_usd`` -- the cost at the rates in :data:`CHAT_PRICES` /
  :data:`EMBEDDING_PRICES`, or blank when the model has no configured price.

Recording never interrupts the app: if the file cannot be written, a warning
is printed to stderr and the call proceeds normally.
"""
from __future__ import annotations

import contextvars
import csv
import os
import sys
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Generator

# Standard API rates, USD per 1 million tokens: (input, cached input, output).
# Update these if OpenAI changes its pricing.
CHAT_PRICES: dict[str, tuple[float, float, float]] = {
    "gpt-4.1": (2.00, 0.50, 8.00),
    "gpt-4.1-mini": (0.40, 0.10, 1.60),
    "gpt-4o": (2.50, 1.25, 10.00),
    "gpt-4o-mini": (0.15, 0.075, 0.60),
    "gpt-5.6-luna": (0.20, 0.02, 1.20),
    "gpt-5.6-terra": (2.00, 0.20, 12.00),
    "gpt-5.6-sol": (5.00, 0.50, 30.00),
    "gpt-6-luna": (0.10, 0.01, 0.50),
    "gpt-6-sol": (2.00, 0.20, 10.00),
    "gpt-6-astra": (10.00, 1.00, 50.00),
    "gpt-6.1-terra": (1.00, 0.05, 5.00),
    "gpt-6.1-sol": (2.00, 0.10, 10.00),
    "gpt-6.2-sol": (2.00, 0.10, 10.00),
    "gpt-6.2-astra": (8.00, 0.40, 40.00),
}

# Embedding models bill input tokens only: USD per 1 million tokens.
EMBEDDING_PRICES: dict[str, float] = {
    "text-embedding-3-small": 0.02,
}

CHARGES_PATH = Path(os.getenv("CHARGES_CSV") or Path(__file__).resolve().with_name("charges.csv"))

COLUMNS = ["timestamp", "triggered_by", "action", "details", "model",
           "input_tokens", "cached_input_tokens", "output_tokens", "cost_usd"]

# The learner action currently being handled. A ContextVar keeps concurrent
# requests on the threaded web server from mixing up their triggers.
_TRIGGER: contextvars.ContextVar[str] = contextvars.ContextVar("charge_trigger", default="")
# Serializes appends so rows from parallel calls never interleave.
_WRITE_LOCK = threading.Lock()


def _clean(text: object, limit: int = 200) -> str:
    """Collapse whitespace and shorten text so it fits on one readable CSV row."""
    value = " ".join(str(text or "").split())
    return value if len(value) <= limit else value[:limit - 1] + "…"


@contextmanager
def charge_context(trigger: str) -> Generator[None, None, None]:
    """Label every charge recorded inside this block with ``trigger``.

    Example::

        with charge_context(f"Reader question: {question}"):
            chat_reply(...)
    """
    token = _TRIGGER.set(_clean(trigger))
    try:
        yield
    finally:
        _TRIGGER.reset(token)


def _price_key(model: str, prices: dict) -> str | None:
    """Find the price entry for ``model``, accepting dated versions like gpt-4.1-mini-2025-04-14.

    The longest matching name wins, so "gpt-4.1-mini-..." is priced as
    gpt-4.1-mini, not gpt-4.1.
    """
    if model in prices:
        return model
    matches = [name for name in prices if model.startswith(name + "-")]
    return max(matches, key=len) if matches else None


def charge_cost(model: str, input_tokens: int, cached_tokens: int, output_tokens: int) -> float | None:
    """Return the USD cost of one call, or None if ``model`` has no configured price."""
    key = _price_key(model, CHAT_PRICES)
    if key is not None:
        input_rate, cached_rate, output_rate = CHAT_PRICES[key]
        uncached = max(0, input_tokens - cached_tokens)
        return (uncached * input_rate + cached_tokens * cached_rate + output_tokens * output_rate) / 1_000_000
    key = _price_key(model, EMBEDDING_PRICES)
    if key is not None:
        return input_tokens * EMBEDDING_PRICES[key] / 1_000_000
    return None


def record_charge(result: dict, model: str, action: str, details: str = "") -> None:
    """Append one API call's usage and cost to the charges CSV.

    Args:
        result: The decoded API response; its ``usage`` block is read.
            Responses API usage has ``input_tokens``/``output_tokens``;
            Embeddings API usage has ``prompt_tokens``. A response with no
            usage is ignored.
        model: The model name that was requested (used for pricing). Falls
            back to the model the response reports.
        action: Short description of what this call did.
        details: Optional extra context for the row.
    """
    usage = result.get("usage") if isinstance(result, dict) else None
    if not usage:
        return
    model = model or str(result.get("model") or "")
    input_tokens = int(usage.get("input_tokens", usage.get("prompt_tokens", 0)) or 0)
    cached_tokens = int((usage.get("input_tokens_details") or {}).get("cached_tokens", 0) or 0)
    output_tokens = int(usage.get("output_tokens", 0) or 0)
    cost = charge_cost(model, input_tokens, cached_tokens, output_tokens)
    row = [datetime.now().strftime("%Y-%m-%d %H:%M:%S"), _TRIGGER.get(), _clean(action), _clean(details),
           model, input_tokens, cached_tokens, output_tokens, "" if cost is None else f"{cost:.8f}"]
    try:
        with _WRITE_LOCK:
            new_file = not CHARGES_PATH.exists() or CHARGES_PATH.stat().st_size == 0
            with CHARGES_PATH.open("a", encoding="utf-8", newline="") as handle:
                if new_file:
                    # A byte-order mark makes Excel read accented text as UTF-8.
                    handle.write("﻿")
                    csv.writer(handle).writerow(COLUMNS)
                csv.writer(handle).writerow(row)
    except OSError as exc:
        print(f"Could not record API charge in {CHARGES_PATH}: {exc}", file=sys.stderr)
