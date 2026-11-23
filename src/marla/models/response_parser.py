"""Best-effort extraction of a scores mapping from raw (possibly noisy) LM output.

An unparsable or malformed response is a normal, expected outcome -- the
Gatekeeper's correction loop exists precisely to handle it -- so this module
never raises; it returns ``None``/drops entries it can't make sense of.
"""

from __future__ import annotations

import json
import re

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def _find_first_balanced_object_span(text: str) -> tuple[int, int] | None:
    """(start, end) indices of the first top-level ``{...}`` span in ``text``.

    Tracks brace depth and JSON-string state (so a ``{``/``}`` inside a
    quoted string value, or trailing prose after the object, doesn't throw
    off the match) rather than naively pairing the first ``{`` with the
    *last* ``}`` in the whole text -- a small model's response commonly
    continues with unrelated prose (or its own stray braces) after a
    complete JSON object, and the last-``}`` approach would sweep that in
    and fail to parse a response that was otherwise perfectly fine.
    """
    start = text.find("{")
    if start == -1:
        return None

    depth = 0
    in_string = False
    escaped = False
    for i in range(start, len(text)):
        char = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return start, i
    return None


def extract_json_object(raw_text: str) -> dict | None:
    """Extract the first top-level JSON object found in ``raw_text``, if any."""
    text = raw_text.strip()

    fence_match = _FENCE_RE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()

    span = _find_first_balanced_object_span(text)
    if span is None:
        return None
    start, end = span

    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None

    return parsed if isinstance(parsed, dict) else None


def coerce_scores(raw_scores: dict) -> dict[str, float]:
    """Best-effort coercion of a raw {action_id: value} mapping to floats.

    Entries that can't be coerced are dropped (not defaulted) -- the
    Gatekeeper's exact-coverage check will then correctly flag the response
    as invalid rather than MARLA silently inventing a score.
    """
    coerced: dict[str, float] = {}
    for key, value in raw_scores.items():
        if not isinstance(key, str):
            continue
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            coerced[key] = float(value)
            continue
        if isinstance(value, str):
            try:
                coerced[key] = float(value)
            except ValueError:
                continue
    return coerced


DISCOURAGEMENT_KEY = "subnet_discouragement"


def split_advice_object(raw: dict) -> tuple[dict, float | None, bool]:
    """``(scores, subnet_discouragement, present)`` from a parsed response object.

    Accepts the structured form ``{"scores": {...}, "subnet_discouragement": d}``
    and, leniently, a flat score mapping that carries ``subnet_discouragement``
    as one more top-level key (small models often merge the two). ``present``
    says whether the key appeared at all; a value that cannot be read as a
    number is reported as ``present`` with ``None`` so validation rejects it
    instead of MARLA inventing a value.
    """
    if isinstance(raw.get("scores"), dict):
        scores = raw["scores"]
    else:
        scores = {k: v for k, v in raw.items() if k != DISCOURAGEMENT_KEY}
    if DISCOURAGEMENT_KEY not in raw:
        return scores, None, False
    value = raw[DISCOURAGEMENT_KEY]
    if isinstance(value, bool):
        return scores, None, True
    if isinstance(value, (int, float)):
        return scores, float(value), True
    if isinstance(value, str):
        try:
            return scores, float(value), True
        except ValueError:
            return scores, None, True
    return scores, None, True


def parse_advice(raw_text: str, subnet_discouragement_requested: bool) -> tuple[dict[str, float], object]:
    """``(scores, subnet_discouragement)`` from raw model output, exactly as
    the Plan Maker puts them into its response payload (``None`` = leave the
    field out). Without a discouragement request the output is read as the
    plain score mapping, unchanged from before the field existed. With one,
    the structured form (or a flat mapping carrying the key) is accepted; a
    present but unreadable value is passed through as-is, so validation
    rejects it rather than MARLA guessing a number."""
    raw = extract_json_object(raw_text) or {}
    if not subnet_discouragement_requested:
        return coerce_scores(raw), None
    scores, value, present = split_advice_object(raw)
    if present and value is None:
        value = raw.get(DISCOURAGEMENT_KEY)
    return coerce_scores(scores), value if present else None
