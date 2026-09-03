"""Session 13 — the estimation flow reexpressed as an explicit LangGraph
StateGraph: extract_requirements -> classify_components -> search_budgets ->
generate_estimate -> validate_and_consolidate -> (validated | needs_review).

Sequential for now (Nivel 1/2 scope) — parallelising search_budgets per
component (Send API) and serious error handling are the live session's job.
"""
