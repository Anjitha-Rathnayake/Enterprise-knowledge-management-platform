"""Python analysis tool: exact counts over the documents a user may read.

LLMs are unreliable at counting ("how many incidents per department in 2026?"). This tool
does it with pandas, so the numbers are exact.

Safe by design: the LLM does not write code. It picks from fixed options (which documents,
grouped by what), validated by Pydantic; this fixed code does the work. So there is nothing to
sandbox: no model-written code ever runs (see app/rlm/sandbox.py for the same reasoning).

The data is the document catalog (ID, title, type, department, date), filtered by the
caller's role in code, the same way search is: a viewer's counts include only internal
documents. Analysts and administrators only (registry.py).
"""

from datetime import date
from typing import Literal

import pandas as pd
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field, model_validator

from app.ingestion.models import Department, DocumentType
from app.rlm.explorer import DocumentLibrary
from app.tools.registry import authorize_tool_call

TOOL_NAME = "python_analysis"
MAX_ROWS = 30

GroupBy = Literal["department", "document_type", "month", "quarter", "access_level"]


class AnalysisInput(BaseModel):
    group_by: GroupBy | None = Field(default=None, description="Count per this column. Empty for one total.")
    document_types: list[DocumentType] | None = Field(default=None, description="Only these document types.")
    departments: list[Department] | None = Field(default=None, description="Only these departments.")
    date_from: date | None = Field(default=None, description="Only documents dated on or after this.")
    date_to: date | None = Field(default=None, description="Only documents dated on or before this.")
    list_titles: bool = Field(default=False, description="Also list the matching documents (up to 30).")

    @model_validator(mode="after")
    def _check_dates(self) -> "AnalysisInput":
        if self.date_from and self.date_to and self.date_from > self.date_to:
            raise ValueError("date_from must be on or before date_to")
        return self


def analyse(frame: pd.DataFrame, request: AnalysisInput) -> str:
    """The analysis as short text: the filters, the total, the counts and optionally the titles."""
    if request.document_types:
        frame = frame[frame.document_type.isin(request.document_types)]
    if request.departments:
        frame = frame[frame.department.isin(request.departments)]
    if request.date_from:
        frame = frame[frame.created_date >= pd.Timestamp(request.date_from)]
    if request.date_to:
        frame = frame[frame.created_date <= pd.Timestamp(request.date_to)]

    filters = request.model_dump(exclude_none=True, exclude={"group_by", "list_titles"}, mode="json")
    lines = [f"Filters: {filters or 'none'}", f"Matching documents: {len(frame)}"]
    if request.group_by and len(frame):
        counts = frame.groupby(request.group_by).size().sort_index()
        lines.append(f"Count by {request.group_by}:")
        lines += [f"- {key}: {value}" for key, value in counts.head(MAX_ROWS).items()]
    if request.list_titles:
        for row in frame.sort_values("created_date").head(MAX_ROWS).itertuples():
            lines.append(f"* {row.doc_id} ({row.created_date.date()}, {row.department}): {row.title}")
    return "\n".join(lines)


def make_python_analysis_tool(library: DocumentLibrary) -> BaseTool:
    async def python_analysis(**arguments) -> str:
        context = authorize_tool_call(TOOL_NAME)
        catalog = library.catalog(context.role)  # only documents this role may read
        frame = pd.DataFrame([m.model_dump(mode="json") for m in catalog])
        if frame.empty:
            return "No documents are available to analyse."
        frame["created_date"] = pd.to_datetime(frame["created_date"])
        frame["month"] = frame["created_date"].dt.strftime("%Y-%m")
        frame["quarter"] = frame["created_date"].dt.to_period("Q").astype(str)
        return analyse(frame, AnalysisInput(**arguments))

    return StructuredTool.from_function(
        coroutine=python_analysis,
        name=TOOL_NAME,
        description="Exact counts over the bank's documents you may read: how many, per department, type, month "
        "or quarter, with optional filters and a list of matching documents.",
        args_schema=AnalysisInput,
    )
