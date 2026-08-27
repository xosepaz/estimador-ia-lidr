"""SQLAlchemy ORM models for the pgvector persistence layer (Session 8).

Two tables, not one. A budget produces N chunks; a single table with the
document's metadata duplicated on every chunk row loses referential
integrity (updating a document means updating N rows) and turns deleting a
document into a manual multi-row cleanup instead of ``ON DELETE CASCADE``.

``metadata`` is the reserved attribute name SQLAlchemy uses for the
declarative ``MetaData`` registry, so the JSONB columns are mapped under
Python names (``doc_metadata`` / ``chunk_metadata``) while keeping the actual
database column named ``metadata`` — the migration, ``information_schema``,
and raw SQL all still see a column called ``metadata``.
"""

from __future__ import annotations

from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import BigInteger, DateTime, ForeignKey, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

# Dimensionality of text-embedding-3-small. Hardcoded on purpose: changing it
# means re-embedding the whole corpus, so it is not meant to vary at runtime.
EMBEDDING_DIMENSIONS = 1536


class Base(DeclarativeBase):
    pass


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    source_path: Mapped[str] = mapped_column(Text, nullable=False)
    document_type: Mapped[str] = mapped_column(String(50), nullable=False)
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    doc_metadata: Mapped[dict] = mapped_column(
        "metadata", JSONB, server_default="{}", nullable=False
    )

    chunks: Mapped[list["Chunk"]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )


class Chunk(Base):
    __tablename__ = "chunks"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    document_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    chunk_type: Mapped[str] = mapped_column(String(50), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    # Nullable: a chunk row can in principle be created before its embedding
    # is computed (e.g. async ingestion in a later session). This exercise
    # always writes chunk + embedding atomically, so it is never actually
    # null in practice here.
    embedding: Mapped[list[float] | None] = mapped_column(
        Vector(EMBEDDING_DIMENSIONS), nullable=True
    )
    chunk_metadata: Mapped[dict] = mapped_column(
        "metadata", JSONB, server_default="{}", nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    # Generated column (Session 10, see migration 0002): `GENERATED ALWAYS AS
    # (...) STORED`. Postgres computes it from `content` on every write and
    # REJECTS any INSERT/UPDATE that supplies a value for it directly, so no
    # default is declared here — the ORM must never assign this attribute.
    content_tsv: Mapped[str | None] = mapped_column(TSVECTOR, nullable=True)

    document: Mapped["Document"] = relationship(back_populates="chunks")
