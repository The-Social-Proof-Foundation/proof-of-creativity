"""Seed assets: their corpus row, and links between copies of the same work (ownership unmerged)."""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "b8c9d0e1f2a3"
down_revision: Union[str, None] = "a7b8c9d0e1f2"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "discovery_assets",
        sa.Column("duplicate_of_asset_id", postgresql.UUID(as_uuid=True), nullable=True),
    )
    op.add_column("discovery_assets", sa.Column("duplicate_score", sa.Float(), nullable=True))
    op.add_column("discovery_assets", sa.Column("corpus_media_id", sa.String(128), nullable=True))
    op.create_index("idx_discovery_assets_duplicate_of", "discovery_assets", ["duplicate_of_asset_id"])
    # Staff override of a source's YAML `max_assets` (the YAML is re-read every poll).
    op.add_column("discovery_sources", sa.Column("max_assets_override", sa.Integer(), nullable=True))
    op.create_table(
        "seed_import_settings",
        sa.Column("id", sa.Boolean(), primary_key=True, server_default=sa.text("true")),
        sa.Column("paused", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("ramp_start", sa.Integer(), nullable=False, server_default="500"),
        sa.Column("ramp_per_day", sa.Integer(), nullable=False, server_default="2000"),
        sa.Column("total_target", sa.Integer(), nullable=False, server_default="20000"),
        sa.Column("max_failure_rate", sa.Float(), nullable=False, server_default="0.25"),
        sa.Column("updated_by", sa.String(128), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.CheckConstraint("id", name="seed_import_settings_single_row"),
    )
    op.execute("INSERT INTO seed_import_settings (id) VALUES (true)")


def downgrade() -> None:
    op.drop_table("seed_import_settings")
    op.drop_column("discovery_sources", "max_assets_override")
    op.drop_index("idx_discovery_assets_duplicate_of", table_name="discovery_assets")
    op.drop_column("discovery_assets", "corpus_media_id")
    op.drop_column("discovery_assets", "duplicate_score")
    op.drop_column("discovery_assets", "duplicate_of_asset_id")
