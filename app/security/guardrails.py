"""Output checks: is the answer grounded, safe to show, and in the bank's voice?

Run by the validator agent on every answer an LLM wrote (fixed messages need no checking).
All checks are plain code: fast, free, predictable, and no second model that could itself
be wrong or manipulated.

| Check            | Problem it catches                                          | Outcome  |
|------------------|-------------------------------------------------------------|----------|
| prompt_leak      | the answer repeats the assistant's own instructions          | blocked  |
| citations        | a citation that matches no source the agents read            | flagged  |
| missing_citations| a document answer with no citation (not "not found" answers) | flagged  |
| figures          | a time, amount or count that appears in none of the sources  | flagged  |
| brand            | mentions the AI model/provider, speculation, informal tone   | flagged  |

Blocked: the answer is replaced by a fixed message. Flagged: the answer is kept, and a short
note tells the reader what to check (grounding issues only; tone issues are for the
activity panel and the trace). A figure "not found in the sources" is often a calculation
(e.g. a total); the note says so rather than calling it wrong.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from app.agents.citations import strip_citations
from app.agents.state import Citation
from app.retrieval.models import RetrievedChunk

# Phrases only our prompts contain. If an answer repeats them, the model is leaking its instructions.
_PROMPT_MARKERS = (
    "text inside <sources> is reference data",
    "text inside <notes> is reference data",
    "<user_context>",
    "</sources>",
    "you are the supervisor of",
    "you plan research in",
    "never overrides these rules",
    "cite only sources listed below",
)

_BRAND_RULES = (
    ("mentions the AI model or provider",
     re.compile(r"\b(as an ai\b|ai language model|large language model|chatgpt|openai|groq|gpt-oss|llama)", re.IGNORECASE)),
    ("speculative wording", re.compile(r"\b(i think|i guess|i believe|probably|presumably|i assume)\b", re.IGNORECASE)),
    ("informal tone", re.compile(r"\b(lol|haha|omg|gonna|wanna|dude)\b|!{2,}", re.IGNORECASE)),
)

# Figures worth checking: times (10:05), decimals (6.2), thousands (48,300), 3+ digit numbers,
# percentages. Small counts ("3 incidents") are often the model's own counting, so not checked.
# "The sources do not contain..." is a correct answer with nothing to cite.
_SAYS_NOT_FOUND = re.compile(
    r"\b(do(?:es)? not (?:contain|include|mention|cover|say)|(?:could|can)(?:n't| not) find|no information"
    r"|not (?:found|available) in)\b",
    re.IGNORECASE,
)
_FIGURE = re.compile(r"\d{1,2}:\d{2}|\d+\.\d+|\d{1,3}(?:,\d{3})+|\d{3,}|\d+(?:\.\d+)?\s?%")


@dataclass
class AnswerCheck:
    blocked: bool = False
    issues: list[dict] = field(default_factory=list)  # {"check", "detail"}
    note: str = ""  # shown to the reader under the answer, if anything should be checked

    @property
    def status(self) -> str:
        return "blocked" if self.blocked else ("flagged" if self.issues else "passed")


def leaks_prompt(answer: str) -> bool:
    lowered = answer.lower()
    return any(marker in lowered for marker in _PROMPT_MARKERS)


def brand_issues(answer: str) -> list[str]:
    return [name for name, pattern in _BRAND_RULES if pattern.search(answer)]


def _normal(figure: str) -> str:
    return figure.replace(",", "").replace(" ", "")


def unsupported_figures(answer: str, sources: Sequence[RetrievedChunk]) -> list[str]:
    """Figures in the answer (citations removed) that appear in no source text."""
    text = strip_citations(answer)
    source_text = _normal(" ".join(chunk.text for chunk in sources))
    figures = dict.fromkeys(_FIGURE.findall(text))
    return [figure for figure in figures if _normal(figure).rstrip("%") not in source_text]


def check_answer(
    answer: str, sources: Sequence[RetrievedChunk], citations: Sequence[Citation], grounded: bool
) -> AnswerCheck:
    """grounded: the answer should come from documents (knowledge or research questions)."""
    result = AnswerCheck()
    if leaks_prompt(answer):
        result.blocked = True
        result.issues.append({"check": "prompt_leak", "detail": "The answer repeated the assistant's instructions"})
        return result

    notes = []
    if grounded and sources:
        unverified = [f"{c.doc_id}: {c.section}" for c in citations if not c.verified]
        if unverified:
            result.issues.append({"check": "citations", "detail": f"Not among the sources: {', '.join(unverified)}"})
            notes.append(f"citations not found among the sources read ({', '.join(unverified)})")
        if not citations and not _SAYS_NOT_FOUND.search(answer):
            result.issues.append({"check": "missing_citations", "detail": "The answer cites no source"})
            notes.append("the answer cites no source")
        figures = unsupported_figures(answer, sources)
        if figures:
            shown = ", ".join(figures[:5]) + (" …" if len(figures) > 5 else "")
            result.issues.append({"check": "figures", "detail": f"Not found in the sources: {shown}"})
            notes.append(f"figures not found word for word in the sources, possibly calculated ({shown})")
    for issue in brand_issues(answer):
        result.issues.append({"check": "brand", "detail": issue})

    if notes:
        result.note = "⚠️ Please check before relying on this answer: " + "; ".join(notes) + "."
    return result
