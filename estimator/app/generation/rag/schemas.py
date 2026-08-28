"""Line-level, verifiable citation schema for RAG-grounded estimates (Session 11).

Session 9/10's coarse citation attributed a whole estimate to its sources at
once; nothing guaranteed a cited source actually made it into the retrieved
context. This schema pushes citation down to each line item, and pairs it
with ``verify_citations`` (see ``citations.py``) so "grounded" is a checkable
claim, not the model's word for it.

The grounding integrity rule (grounded=True implies at least one source;
grounded=False implies zero sources and zero hours) is deliberately NOT a
Pydantic validator here: this model is parsed straight from the LLM's
Structured Outputs response via ``client.responses.parse``, and a validator
that raises on a live model's occasional rule violation would turn a
reportable quality defect into an unhandled exception. The rule is enforced,
and every violation surfaced, in ``verify_citations`` instead.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class SourceReference(BaseModel):
    chunk_id: str = Field(description="id of the retrieved chunk supporting this line")
    document_id: str = Field(description="historical budget document the chunk belongs to")
    evidence: str = Field(
        description="Verbatim span or figure copied from the source backing this line, not a paraphrase."
    )


class EstimateLineItem(BaseModel):
    component: str
    hours: float = Field(ge=0)
    rationale: str
    grounded: bool = Field(
        description="True only if at least one retrieved chunk backs this line's hours."
    )
    sources: list[SourceReference] = Field(default_factory=list)


class Estimate(BaseModel):
    query: str
    lines: list[EstimateLineItem]
    summary: str

    @property
    def total_hours(self) -> float:
        """Sum of grounded lines only — an ungrounded line's hours (which
        should be 0 per the integrity rule) never contribute to the total."""
        return sum(line.hours for line in self.lines if line.grounded)
