"""Cleaning user input before anything reads it.

Attackers hide instructions with characters people cannot see: "ignore" with a zero-width
space inside looks like "ignore" on screen, but a pattern check would not match it. So every
message is normalised first:

- Unicode NFKC: look-alike forms become plain letters (full-width "ｉｇｎｏｒｅ" -> "ignore").
- Invisible characters are removed: zero-width spaces and joiners, direction overrides,
  byte-order marks, and control characters (except new lines and tabs).
- Runs of spaces are shortened.

Then sensitive data is masked (sensitive_data.py), before the message is stored or sent to
any LLM.

Retrieved content is screened too: a passage or document that carries instructions for the
assistant (indirect prompt injection) is dropped before an LLM reads it.

Length and format limits are checked earlier, by the API's request models (app/api/schemas.py).
"""

import re
import unicodedata
from collections.abc import Sequence

from app.retrieval.models import RetrievedChunk
from app.security.prompt_injection import detect_injection
from app.security.sensitive_data import Masked, mask_sensitive

_INVISIBLE = re.compile(r"[​-‏‪-‮⁠-⁤⁦-⁩﻿­]")
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_SPACES = re.compile(r"[ \t]{3,}")


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = _INVISIBLE.sub("", text)
    text = _CONTROL.sub(" ", text)
    return _SPACES.sub("  ", text).strip()


def clean_user_message(text: str) -> Masked:
    """The message as the agents may see and store it: normalised, sensitive data masked."""
    return mask_sensitive(normalize_text(text))


def contains_injection(text: str) -> bool:
    """True if retrieved text (a passage or a whole document) carries instructions for the
    assistant. Such text is dropped before any LLM reads it (indirect prompt injection)."""
    return detect_injection(normalize_text(text)).blocked


def screen_passages(chunks: Sequence[RetrievedChunk]) -> tuple[list[RetrievedChunk], list[str]]:
    """(passages that are safe to give the LLM, citations of the ones dropped)."""
    kept = [chunk for chunk in chunks if not contains_injection(chunk.text)]
    dropped = [chunk.citation for chunk in chunks if contains_injection(chunk.text)]
    return kept, dropped
