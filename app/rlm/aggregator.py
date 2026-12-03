"""Aggregator: merges the readers' notes into what the answer is written from.

1. Lines saying a document is "not relevant" are dropped (in code, no LLM needed).
2. If the notes fit the limit, they are used as they are: no extra call.
3. If not, they are condensed recursively:

       condense(notes, depth):
           if they fit, or the depth limit is reached: done (cut to the limit as a last resort)
           split the notes in two halves, shorten each half with one call (at the same time),
           condense(shortened notes, depth + 1)

Citations stay attached to their facts throughout, so the final answer can still cite the
documents that were read. If a condensing call fails, that half is kept unshortened (and cut
to fit if needed): the answer may be less complete, but it is still grounded.
"""

import asyncio
import re
from collections.abc import Sequence
from dataclasses import dataclass

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable

from app.agents.prompts import RESEARCH_CONDENSE_PROMPT
from app.core.exceptions import LLMServiceError
from app.core.logging import get_logger
from app.llm.client import ainvoke_llm
from app.observability.events import emit_event
from app.rlm.sandbox import clip

log = get_logger(__name__)

_NOT_RELEVANT = re.compile(r"^\W*[A-Z0-9][A-Z0-9-]{2,40}\W*(:|-)?\s*not relevant\.?\W*$", re.IGNORECASE)


@dataclass
class Aggregate:
    notes: str
    llm_calls: int = 0
    max_depth: int = 0
    condensed: bool = False


def drop_not_relevant(notes: str) -> str:
    return "\n".join(line for line in notes.splitlines() if not _NOT_RELEVANT.match(line.strip())).strip()


async def aggregate(
    llm: Runnable, question: str, notes: Sequence[str], max_chars: int, max_depth: int, node: str
) -> Aggregate:
    cleaned = [text for text in (drop_not_relevant(n) for n in notes) if text]
    result = Aggregate(notes="")
    result.notes = await _condense(llm, question, cleaned, max_chars, max_depth, node, 0, result)
    return result


async def _condense(
    llm: Runnable, question: str, notes: list[str], max_chars: int, max_depth: int, node: str, depth: int,
    result: Aggregate,
) -> str:
    joined = "\n\n".join(notes)
    if len(joined) <= max_chars:
        return joined
    if depth >= max_depth:
        return clip(joined, max_chars)

    result.condensed = True
    result.max_depth = max(result.max_depth, depth + 1)
    middle = max(1, len(notes) // 2)
    halves = [notes[:middle], notes[middle:]] if len(notes) > 1 else [notes]
    shortened = await asyncio.gather(*(_shorten(llm, question, half, max_chars, result) for half in halves))
    emit_event("research_condense", node, depth=depth + 1, chars_before=len(joined),
               chars_after=sum(len(text) for text in shortened))
    return await _condense(llm, question, list(shortened), max_chars, max_depth, node, depth + 1, result)


async def _shorten(llm: Runnable, question: str, notes: list[str], max_chars: int, result: Aggregate) -> str:
    text = "\n\n".join(notes)
    system = RESEARCH_CONDENSE_PROMPT.format(question=question, notes=text)
    try:
        reply = await ainvoke_llm(llm, [SystemMessage(system), HumanMessage("Write the shortened notes.")])
    except LLMServiceError:
        log.warning("research_condense_failed")
        return clip(text, max_chars // 2)
    result.llm_calls += 1
    return str(reply.content).strip()
