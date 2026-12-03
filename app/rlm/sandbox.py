"""The limits the research agent runs inside, and why it runs no generated code.

In the original RLM, the model writes Python that runs in a REPL holding the context (for
example, a loop calling a sub-model on each document). That is flexible, but in a bank
running model-written code is a risk: a prompt injection hidden in a document could become
code that runs on the server.

So here the planner returns DATA, not code: a Pydantic ResearchPlan (which documents to read,
what to extract). Code checks it (unknown or forbidden document IDs are dropped) and the
fixed, reviewed code in recursive_agent.py and aggregator.py carries it out. The model
decides WHAT to read; it can never decide what runs.

The "sandbox" is therefore these hard limits, enforced in code whatever the model asks for:
documents per question, characters per call, recursion depth, parallel calls and total time.
They are sized for Groq's free tier (about 8,000 tokens per minute per model).
"""

from dataclasses import dataclass

from app.core.config import Settings

CUT_MARKER = "\n[... cut to fit the reading limit ...]"


@dataclass(frozen=True)
class ResearchLimits:
    max_documents: int  # documents read per question
    catalog_limit: int  # catalog lines shown to the planner
    batch_chars: int  # a batch larger than this is split in half before reading
    document_chars: int  # longer documents are cut
    notes_chars: int  # longer notes are condensed before the answer is written
    max_depth: int  # how deep splitting and condensing may recurse
    concurrency: int  # reading calls at the same time
    timeout_seconds: float  # the whole research step

    @classmethod
    def from_settings(cls, settings: Settings) -> "ResearchLimits":
        return cls(
            max_documents=settings.research_max_documents,
            catalog_limit=settings.research_catalog_limit,
            batch_chars=settings.research_batch_chars,
            document_chars=settings.research_document_chars,
            notes_chars=settings.research_notes_chars,
            max_depth=settings.research_max_depth,
            concurrency=settings.research_concurrency,
            timeout_seconds=settings.research_timeout_seconds,
        )


def clip(text: str, max_chars: int) -> str:
    """The text, cut to max_chars (marked, so the model knows something is missing)."""
    if len(text) <= max_chars:
        return text
    return text[: max(0, max_chars - len(CUT_MARKER))].rstrip() + CUT_MARKER
