"""Session 14 — the Session 13 estimation graph reorganised as a
supervisor/workers star topology, plus a human-in-the-loop review gate.

Not new infrastructure: same typed state (extended), same Postgres
checkpointer, same Session 12 tools — just redistributed with a routing node
that decides at runtime, and specialists that see only the one tool each
needs (minimum privilege).
"""
