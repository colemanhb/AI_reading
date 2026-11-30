"""OpenAI Responses and Embeddings API helpers shared by the reader's agents.

Every module that talks to OpenAI (``reader_agent.py``, ``practice_agent.py``,
``reviewer.py``, ``study.py``, ``book_search.py``) goes through this file, so
the HTTP plumbing, model selection, and structured-output handling live in one
place. It deliberately uses only the standard library (``urllib``) rather than
the ``openai`` SDK, so the project has no third-party dependency for API calls.

Main pieces:

* ``openai_json`` -- POST a JSON payload and decode the JSON reply.
* ``response_output_text`` / ``response_output_json`` -- pull the model's text
  (or validated JSON object) out of a Responses API result.
* ``structured_response_json`` -- send a structured-output request and retry
  once with a larger token budget if the output is cut off or malformed.
* ``salvage_string_field`` -- last-resort recovery of one string field from
  truncated JSON, so a chat reply can still be shown to the learner.
* ``nullable_schema`` / ``structured_format`` -- small JSON-Schema builders for
  the ``text.format`` parameter of the Responses API.
"""
from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.request

from charges import record_charge

# Endpoint for the Responses API, used for every chat/agent call in the project.
OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"

# Endpoint for the Embeddings API, used by book_search.py to index paragraphs.
OPENAI_EMBEDDINGS_URL = "https://api.openai.com/v1/embeddings"

# Chat model for all agents. Overridable via the OPENAI_CHAT_MODEL environment
# variable so a different model can be tried without editing code.
CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4.1-mini")

# Embedding model for semantic book search. Not configurable because cached
# embedding indexes are only comparable when built with the same model.
EMBEDDING_MODEL = "text-embedding-3-small"


def openai_json(url: str, payload: dict, api_key: str, action: str = "", details: str = "") -> dict:
    """POST ``payload`` as JSON to an OpenAI endpoint and return the decoded reply.

    Every successful call is recorded in the charges report (``charges.py``).

    Args:
        url: Full endpoint URL (e.g. ``OPENAI_RESPONSES_URL``).
        payload: Request body; serialized with ``json.dumps``.
        api_key: OpenAI API key, sent as a Bearer token.
        action: What this call does, for the charges report.
        details: Extra context for the charges report row.

    Returns:
        The response body parsed as a JSON object.

    Raises:
        RuntimeError: On an HTTP error status (message includes the first 700
            characters of the error body) or when the server cannot be reached.
    """
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), method="POST",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    try:
        # A generous 120 s timeout: long structured responses can take a while.
        with urllib.request.urlopen(request, timeout=120) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        # OpenAI puts a JSON error description in the body; include a
        # truncated copy so the cause (bad key, quota, bad schema) is visible.
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenAI API returned HTTP {exc.code}: {detail[:700]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach OpenAI: {exc.reason}") from exc
    record_charge(result, str(payload.get("model") or ""), action or "unlabeled call", details)
    return result


def response_output_text(result: dict) -> str:
    """Return the concatenated model text from a Responses API result.

    Some SDKs/responses include a convenience ``output_text`` field; when it is
    absent, the text is assembled from the raw structure, which looks like::

        {"output": [{"type": "message",
                     "content": [{"type": "output_text", "text": "..."}]}]}

    Non-text parts (tool calls, refusals, reasoning items) are skipped.

    Args:
        result: Decoded Responses API reply.

    Returns:
        The model's output text, or an empty string if there is none.
    """
    if result.get("output_text"):
        return str(result["output_text"])
    return "".join(part.get("text", "") for item in result.get("output", [])
                   for part in item.get("content", []) if part.get("type") == "output_text")


class StructuredOutputError(RuntimeError):
    """The model's structured output was cut off, refused, or not valid JSON.

    ``text`` holds whatever output text came back, so a caller can still
    recover the reply from a cut-off response (see ``salvage_string_field``).
    """

    def __init__(self, message: str, text: str = ""):
        """Store the error message and the raw (possibly partial) output text.

        Args:
            message: Human-readable reason the output is unusable.
            text: The raw output text received, if any.
        """
        super().__init__(message)
        self.text = text


def response_output_json(result: dict, expected_keys: set[str]) -> dict:
    """Decode structured model output and enforce the expected top-level contract.

    Args:
        result: Decoded Responses API reply for a request that used a
            ``json_schema`` text format.
        expected_keys: The exact set of top-level keys the object must have.

    Returns:
        The decoded JSON object.

    Raises ``StructuredOutputError`` saying why the output is unusable: the
    response stopped early (usually the output token limit, which cuts the
    JSON off mid-way), the model refused, or the JSON is invalid.
    """
    raw = response_output_text(result).strip()
    # With structured outputs, a refusal arrives as a separate content part of
    # type "refusal" instead of JSON, so it must be checked explicitly.
    refusal = "".join(part.get("refusal", "") for item in result.get("output", [])
                      for part in item.get("content", []) if part.get("type") == "refusal")
    if refusal:
        raise StructuredOutputError(f"The chat model declined to answer: {refusal[:300]}", raw)
    # status == "incomplete" means generation stopped early (most often
    # reason "max_output_tokens"), so the JSON is almost certainly truncated.
    if result.get("status") == "incomplete":
        reason = (result.get("incomplete_details") or {}).get("reason", "unknown reason")
        raise StructuredOutputError(f"The chat model's response was cut off ({reason}).", raw)
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise StructuredOutputError("The chat model did not return valid JSON structured output.", raw) from exc
    # Strict schemas should guarantee the shape, but verify anyway: an exact
    # key match protects callers that index the result directly.
    if not isinstance(value, dict) or set(value) != expected_keys:
        raise StructuredOutputError("The chat model returned structured output with an invalid shape.", raw)
    return value


def structured_response_json(payload: dict, api_key: str, expected_keys: set[str],
                             result: dict | None = None, action: str = "", details: str = "") -> dict:
    """Return a Responses API call's structured output, retrying once if it is unusable.

    ``result`` is a response already received for ``payload``; without it the
    request is sent first. If the output is cut off or invalid, the request is
    sent again with twice the output token limit (and no further tool calls).
    A second failure raises ``StructuredOutputError``.

    Args:
        payload: The Responses API request body.
        api_key: OpenAI API key.
        expected_keys: Exact top-level keys the output object must have.
        result: Optional already-received response for ``payload``.
        action: What the call does, for the charges report; the retry is
            recorded as "<action> (retry)".
        details: Extra context for the charges report row.

    Returns:
        The validated JSON object.

    Side effects:
        Logs the first failure to stderr before retrying.
    """
    if result is None:
        result = openai_json(OPENAI_RESPONSES_URL, payload, api_key, action, details)
    try:
        return response_output_json(result, expected_keys)
    except StructuredOutputError as exc:
        print(f"Retrying unusable structured output: {exc} Output began: {exc.text[:200]!r}", file=sys.stderr)
    # Copy the payload with a doubled token budget (1000 is assumed when the
    # caller set no limit). Truncation is the most common failure, so more
    # room usually fixes it.
    retry = dict(payload, max_output_tokens=int(payload.get("max_output_tokens") or 1000) * 2)
    # If the original request offered tools (e.g. a book search), forbid them
    # on the retry so the model must produce the final JSON answer directly.
    if retry.get("tools"):
        retry["tool_choice"] = "none"
    return response_output_json(openai_json(OPENAI_RESPONSES_URL, retry, api_key, f"{action or 'unlabeled call'} (retry)", details),
                                expected_keys)


def salvage_string_field(text: str, field: str) -> str | None:
    """Recover a string field from structured output that may be cut off or malformed.

    For example, the ``reply`` of ``{"reply": "Olá! Tudo bem? Hoje`` is
    "Olá! Tudo bem? Hoje". Returns None if the field is not found.

    Args:
        text: Raw (possibly truncated) JSON text from the model.
        field: Name of the string field to extract.

    Returns:
        The field's value, stripped, or None if it is missing, not a string,
        or empty.
    """
    # Find `"field"` followed by optional whitespace, a colon, and the opening
    # quote of a string value.
    match = re.search(r'"%s"\s*:\s*"' % re.escape(field), text or "")
    if match is None:
        return None
    # Start at the opening quote (match.end() - 1) so the remainder begins
    # with a JSON string literal that raw_decode can parse on its own.
    rest = text[match.end() - 1:]
    try:
        # raw_decode parses one JSON value and ignores whatever follows it.
        value, _ = json.JSONDecoder().raw_decode(rest)
    except json.JSONDecodeError:
        # The string itself was cut off: close it, dropping a dangling escape.
        partial = rest
        # A truncated \uXXXX escape (backslash + "u" + 0-3 hex digits at the
        # end). An odd run of backslashes means the last one really starts an
        # escape (an even run is escaped backslashes followed by literal "u"),
        # so cut from that final backslash onward.
        unicode_escape = re.search(r"(\\+)u[0-9a-fA-F]{0,3}$", partial)
        if unicode_escape and len(unicode_escape.group(1)) % 2:
            partial = partial[:unicode_escape.end(1) - 1]
        # Otherwise, an odd number of trailing backslashes means the string
        # ends mid-escape; drop the lone backslash so the added quote is not
        # swallowed as \".
        elif (len(partial) - len(partial.rstrip("\\"))) % 2:
            partial = partial[:-1]
        try:
            value = json.loads(partial + '"')
        except json.JSONDecodeError:
            return None
    return value.strip() if isinstance(value, str) and value.strip() else None


def nullable_schema(schema: dict) -> dict:
    """Wrap a JSON Schema so it also accepts ``null``.

    Strict structured outputs require every property to be listed in
    ``required``, so an optional value is expressed as "schema or null".

    Args:
        schema: Any JSON Schema fragment.

    Returns:
        ``{"anyOf": [schema, {"type": "null"}]}``.
    """
    return {"anyOf": [schema, {"type": "null"}]}


def structured_format(name: str, schema: dict) -> dict:
    """Build the Responses API ``text`` parameter for strict JSON-Schema output.

    Args:
        name: Identifier for the schema (shown in API logs/errors).
        schema: The JSON Schema the model's output must follow.

    Returns:
        A dict to pass as the request's ``"text"`` value, e.g.
        ``payload["text"] = structured_format("reply", SCHEMA)``.
    """
    # strict=True makes the API constrain decoding to the schema exactly.
    return {"format": {"type": "json_schema", "name": name, "strict": True, "schema": schema}}
