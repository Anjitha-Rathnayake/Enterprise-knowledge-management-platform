"""Recursive reader: reads the planned documents through sub-calls to a smaller model.

    read(batch, depth):
        if the batch is larger than the limit (and may still be split):
            read(first half,  depth + 1)    } at the same time
            read(second half, depth + 1)    }
        else:
            one LLM call reads the batch and returns cited notes

So each call sees only as much text as fits comfortably, however many documents the plan
has, and the depth reached shows how much splitting was needed.

The readers use the smaller, faster model (gpt-oss-20b): taking notes from given text is an
easy task, and it has its own rate limit on Groq, separate from the main model, which still
has to write the answer.

Failures are contained: if a reading call fails (rate limit, timeout), its documents are
recorded as "failed" and the other batches carry on. The answer then says which documents
could not be read, instead of the whole research failing. Progress is recorded as it
happens, so even if the research step runs out of time, what was read so far is kept.
"""

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass, field

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable

from app.agents.prompts import RESEARCH_READER_PROMPT
from app.core.exceptions import LLMServiceError
from app.core.logging import get_logger
from app.llm.client import ainvoke_llm
from app.observability.events import emit_event
from app.rlm.batching import DocumentText, batch_chars, join, split_in_half
from app.rlm.sandbox import ResearchLimits

log = get_logger(__name__)


@dataclass
class ReadingProgress:
    """Filled in while reading. Kept even if the research step is stopped part-way."""

    notes: dict[str, str] = field(default_factory=dict)  # first doc ID of a batch -> its notes
    read: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    llm_calls: int = 0
    max_depth: int = 0

    def ordered_notes(self, plan_order: Sequence[str]) -> list[str]:
        """Notes in the plan's order (batches finish in any order)."""
        position = {doc_id: index for index, doc_id in enumerate(plan_order)}
        return [self.notes[key] for key in sorted(self.notes, key=lambda k: position.get(k, len(position)))]


class RecursiveReader:
    def __init__(self, llm: Runnable, limits: ResearchLimits, node: str):
        self.llm = llm
        self.limits = limits
        self.node = node
        self.semaphore = asyncio.Semaphore(limits.concurrency)  # calls at the same time

    async def read(
        self, question: str, aspects: Sequence[str], batch: Sequence[DocumentText], progress: ReadingProgress,
        depth: int = 0,
    ) -> None:
        if not batch:
            return
        progress.max_depth = max(progress.max_depth, depth)
        size = batch_chars(batch)
        if size > self.limits.batch_chars and len(batch) > 1 and depth < self.limits.max_depth:
            first, second = split_in_half(batch)
            emit_event(
                "research_split", self.node, depth=depth, chars=size, limit=self.limits.batch_chars,
                halves=[[d.doc_id for d in first], [d.doc_id for d in second]],
            )
            await asyncio.gather(
                self.read(question, aspects, first, progress, depth + 1),
                self.read(question, aspects, second, progress, depth + 1),
            )
            return
        await self._read_batch(question, aspects, batch, progress, depth)

    async def _read_batch(
        self, question: str, aspects: Sequence[str], batch: Sequence[DocumentText], progress: ReadingProgress,
        depth: int,
    ) -> None:
        ids = [document.doc_id for document in batch]
        system = RESEARCH_READER_PROMPT.format(question=question, aspects="; ".join(aspects), documents=join(batch))
        async with self.semaphore:
            try:
                reply = await ainvoke_llm(self.llm, [SystemMessage(system), HumanMessage("Write the notes.")])
            except LLMServiceError:
                progress.failed.extend(ids)
                emit_event("research_batch", self.node, status="failed", depth=depth, documents=ids)
                log.warning("research_batch_failed", documents=len(ids))
                return
        progress.llm_calls += 1
        notes = str(reply.content).strip()
        progress.notes[ids[0]] = notes
        progress.read.extend(ids)
        emit_event(
            "research_batch", self.node, status="read", depth=depth, documents=ids,
            chars_in=batch_chars(batch), chars_out=len(notes),
        )
