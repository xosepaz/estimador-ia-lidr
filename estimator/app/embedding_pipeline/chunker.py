import tiktoken

from app.embedding_pipeline.schemas import Budget, BudgetComponent, Chunk


class JSONStructuralChunker:
    """One budget component = one chunk, enriched with parent budget context."""

    def __init__(self) -> None:
        self._encoder = tiktoken.encoding_for_model("text-embedding-3-small")

    def chunk(self, budgets: list[Budget]) -> list[Chunk]:
        chunks = []
        for budget in budgets:
            for component in budget.components:
                text = self._build_text(budget, component)
                chunks.append(
                    Chunk(
                        chunk_id=f"{budget.budget_id}::{component.component_id}",
                        text=text,
                        metadata={
                            "budget_id": budget.budget_id,
                            "component_id": component.component_id,
                            "client_sector": budget.client_metadata.sector,
                            "main_technology": budget.main_technology,
                            "year": budget.year,
                            "complexity": component.complexity,
                            "estimated_hours": component.estimated_hours,
                        },
                        token_count=len(self._encoder.encode(text)),
                    )
                )
        return chunks

    def _build_text(self, budget: Budget, component: BudgetComponent) -> str:
        tech_stack = ", ".join(component.tech_stack)
        return (
            f"[Project: {budget.project_summary}]\n"
            f"[Client sector: {budget.client_metadata.sector} | "
            f"Year: {budget.year} | Main tech: {budget.main_technology}]\n\n"
            f"Component: {component.name}\n"
            f"Description: {component.description}\n"
            f"Tech stack: {tech_stack}\n"
            f"Complexity: {component.complexity}\n"
            f"Estimated hours: {component.estimated_hours}"
        )
