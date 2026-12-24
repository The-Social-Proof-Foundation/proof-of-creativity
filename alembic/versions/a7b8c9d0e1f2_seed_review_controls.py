"""Review controls and popularity for the seed corpus (fingerprint-only, approve before embed)."""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "a7b8c9d0e1f2"
down_revision: Union[str, None] = "f1a2b3c4d5e6"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Rows that existed before review controls were already being embedded, so they stay approved.
    op.add_column(
        "discovery_assets",
        sa.Column("review_status", sa.String(16), server_default="approved", nullable=False),
    )
    op.add_column("discovery_assets", sa.Column("popularity_score", sa.Float(), nullable=True))
    op.add_column("discovery_assets", sa.Column("license", sa.String(64), nullable=True))
    op.add_column("discovery_assets", sa.Column("rights_class", sa.String(32), nullable=True))
    op.add_column("discovery_assets", sa.Column("slice_test_status", sa.String(16), nullable=True))
    op.add_column("discovery_assets", sa.Column("slice_test_score", sa.Float(), nullable=True))
    op.add_column("discovery_assets", sa.Column("reviewed_at", sa.DateTime(timezone=True), nullable=True))
    op.create_index(
        "idx_discovery_assets_review",
        "discovery_assets",
        ["review_status", sa.text("popularity_score DESC NULLS LAST")],
    )

    op.add_column(
        "creator_candidates",
        sa.Column("review_status", sa.String(16), server_default="pending", nullable=False),
    )
    op.add_column("creator_candidates", sa.Column("reviewed_at", sa.DateTime(timezone=True), nullable=True))
    op.create_index("idx_creator_candidates_review", "creator_candidates", ["review_status"])


def downgrade() -> None:
    op.drop_index("idx_creator_candidates_review", table_name="creator_candidates")
    op.drop_column("creator_candidates", "reviewed_at")
    op.drop_column("creator_candidates", "review_status")
    op.drop_index("idx_discovery_assets_review", table_name="discovery_assets")
    for column in (
        "reviewed_at",
        "slice_test_score",
        "slice_test_status",
        "rights_class",
        "license",
        "popularity_score",
        "review_status",
    ):
        op.drop_column("discovery_assets", column)
