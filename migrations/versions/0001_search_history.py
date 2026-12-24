from alembic import op
import sqlalchemy as sa

revision = "0001_search_history"
down_revision = None


def upgrade():
    op.create_table(
        "search_history",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("owner", sa.String(128), nullable=False),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("model", sa.String(128), nullable=False),
        sa.Column("hits", sa.JSON(), nullable=False),
    )
    op.create_index("ix_search_history_owner", "search_history", ["owner"])


def downgrade():
    op.drop_table("search_history")
