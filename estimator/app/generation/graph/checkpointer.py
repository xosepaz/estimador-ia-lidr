"""AsyncPostgresSaver lifecycle, over the project's existing Postgres (Session 13).

Reuses the same database that already hosts pgvector's documents/chunks
tables (Session 08) — the checkpointer creates and owns its own tables
(checkpoints, checkpoint_writes, checkpoint_blobs, ...) via ``.setup()``, no
new infrastructure to stand up.

AsyncPostgresSaver speaks psycopg3, not the asyncpg driver the rest of this
app's SQLAlchemy engine uses (app.db.session) — a second, small connection
to the same database, not a second database.
"""

from __future__ import annotations

import asyncio

from psycopg import AsyncConnection
from psycopg.rows import dict_row

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from app.config import get_settings

_connection: AsyncConnection | None = None
_checkpointer: AsyncPostgresSaver | None = None
_init_lock = asyncio.Lock()


def _psycopg_dsn() -> str:
    return get_settings().DATABASE_URL.replace("postgresql+asyncpg://", "postgresql://")


async def ensure_checkpointer() -> AsyncPostgresSaver:
    """Open the checkpointer's connection and create its tables if missing.

    Lazy, not app-startup-eager: psycopg's async driver needs a selector
    event loop, unavailable by default on Windows (ProactorEventLoop) — so
    this connects on first real use (the graph endpoint), inside whatever
    event loop is actually running the request, rather than unconditionally
    during the app lifespan where it would break every test that never
    touches the graph at all. Safe to call on every request: the lock keeps
    concurrent first-callers from opening the connection twice.
    """
    global _connection, _checkpointer
    if _checkpointer is not None:
        return _checkpointer

    async with _init_lock:
        if _checkpointer is not None:  # another request won the race
            return _checkpointer
        _connection = await AsyncConnection.connect(
            _psycopg_dsn(), autocommit=True, prepare_threshold=0, row_factory=dict_row
        )
        _checkpointer = AsyncPostgresSaver(conn=_connection)
        await _checkpointer.setup()
        return _checkpointer


async def close_checkpointer() -> None:
    global _connection, _checkpointer
    if _connection is not None:
        await _connection.close()
    _connection = None
    _checkpointer = None
