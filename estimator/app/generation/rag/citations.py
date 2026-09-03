"""Post-generation citation verification (Session 11, Parte 1.3).

A citation is only as good as the check that it points somewhere real. This
walks every line of a generated ``Estimate`` and classifies it against the
actual set of chunk ids that were retrieved and handed to the LLM — the
model's own ``grounded``/``sources`` claims are never taken at face value.
"""

from __future__ import annotations

from typing import Literal

import structlog
from pydantic import BaseModel

from app.generation.rag.schemas import Estimate, EstimateLineItem

log = structlog.get_logger()

LineStatus = Literal["grounded", "dangling_citation", "insufficient_context", "integrity_violation"]


class LineVerdict(BaseModel):
    component: str
    status: LineStatus
    detail: str = ""


class CitationReport(BaseModel):
    request_id: str
    total_lines: int
    grounded_lines: int
    dangling_citation_lines: int
    insufficient_context_lines: int
    integrity_violation_lines: int
    verdicts: list[LineVerdict]

    @property
    def has_dangling_citations(self) -> bool:
        return self.dangling_citation_lines > 0


def _classify_line(line: EstimateLineItem, retrieved_chunk_ids: set[str]) -> LineVerdict:
    if not line.grounded:
        # Integrity rule: an ungrounded line must not carry sources or hours —
        # there is nothing to cite and nothing to invent a number from.
        if line.sources or line.hours != 0:
            return LineVerdict(
                component=line.component,
                status="integrity_violation",
                detail="grounded=False but the line still carries sources and/or non-zero hours",
            )
        return LineVerdict(component=line.component, status="insufficient_context")

    if not line.sources:
        return LineVerdict(
            component=line.component,
            status="integrity_violation",
            detail="grounded=True but no sources were cited",
        )

    dangling = [s.chunk_id for s in line.sources if s.chunk_id not in retrieved_chunk_ids]
    if dangling:
        return LineVerdict(
            component=line.component,
            status="dangling_citation",
            detail=f"cited chunk_id(s) not present in the retrieved context: {dangling}",
        )

    return LineVerdict(component=line.component, status="grounded")


def verify_citations(
    estimate: Estimate,
    retrieved_chunk_ids: set[str],
    *,
    request_id: str,
) -> CitationReport:
    """Flag any line whose cited chunk_id was never in the retrieved context."""
    verdicts = [_classify_line(line, retrieved_chunk_ids) for line in estimate.lines]
    report = CitationReport(
        request_id=request_id,
        total_lines=len(verdicts),
        grounded_lines=sum(1 for v in verdicts if v.status == "grounded"),
        dangling_citation_lines=sum(1 for v in verdicts if v.status == "dangling_citation"),
        insufficient_context_lines=sum(1 for v in verdicts if v.status == "insufficient_context"),
        integrity_violation_lines=sum(1 for v in verdicts if v.status == "integrity_violation"),
        verdicts=verdicts,
    )

    log.info(
        "citation_verification_completed",
        request_id=request_id,
        total_lines=report.total_lines,
        grounded_lines=report.grounded_lines,
        dangling_citation_lines=report.dangling_citation_lines,
        insufficient_context_lines=report.insufficient_context_lines,
        integrity_violation_lines=report.integrity_violation_lines,
    )
    if report.has_dangling_citations:
        # A dangling citation is a quality failure, not a cosmetic detail —
        # surfaced at warning level, not buried inside the info summary.
        log.warning(
            "citation_verification_dangling_citations",
            request_id=request_id,
            dangling_lines=[v.model_dump() for v in verdicts if v.status == "dangling_citation"],
        )

    return report
