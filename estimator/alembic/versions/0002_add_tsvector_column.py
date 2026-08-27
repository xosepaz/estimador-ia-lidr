"""add tsvector column for lexical search

Revision ID: aa1991147d29
Revises: fe420bffc562
Create Date: 2026-08-28 01:12:25.504937

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'aa1991147d29'
down_revision: Union[str, Sequence[str], None] = 'fe420bffc562'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# The seed corpus (data/budgets_sample.json) is written in English (project
# summaries, component descriptions, tech stacks — see Session 07's chunker),
# even though the client transcripts the exercise anchors on are Spanish. The
# text search config has to match what's actually IN chunks.content, not the
# language of the query side, or stemming/stopwords silently degrade lexical
# recall: 'spanish' config against English content would e.g. not stem
# "authentication"/"authenticating" together at all.
_TS_CONFIG = "english"


def upgrade() -> None:
    """Upgrade schema."""
    op.execute(
        f"""
        ALTER TABLE chunks
        ADD COLUMN content_tsv tsvector
        GENERATED ALWAYS AS (to_tsvector('{_TS_CONFIG}', content)) STORED
        """
    )
    op.create_index(
        "ix_chunks_content_tsv_gin", "chunks", ["content_tsv"], postgresql_using="gin"
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index("ix_chunks_content_tsv_gin", table_name="chunks")
    op.drop_column("chunks", "content_tsv")
