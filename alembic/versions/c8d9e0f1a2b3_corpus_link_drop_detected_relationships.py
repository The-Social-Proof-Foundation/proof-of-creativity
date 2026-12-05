"""Link chain media assets to the similarity corpus; drop detected-relationship proposals.

Registration now decides lineage automatically (exact fingerprint or similarity above the
on-chain threshold), so the propose/accept/reject table has no writer left.
"""

from alembic import op
import sqlalchemy as sa

revision = "c8d9e0f1a2b3"
down_revision = "e5f6a7b8c9d0"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "chain_media_assets",
        sa.Column("corpus_media_id", sa.String(128), nullable=True),
    )
    op.create_index(
        "idx_chain_media_assets_corpus_media",
        "chain_media_assets",
        ["network", "corpus_media_id"],
    )
    op.drop_index("idx_detected_relationships_pending", table_name="detected_asset_relationships")
    op.drop_table("detected_asset_relationships")


def downgrade() -> None:
    op.create_table(
        "detected_asset_relationships",
        sa.Column("network", sa.String(20), nullable=False),
        sa.Column("proposal_id", sa.String(128), nullable=False),
        sa.Column("accused_pending_id", sa.String(128), nullable=False),
        sa.Column("accused_asset_id", sa.String(128)),
        sa.Column("original_asset_id", sa.String(128), nullable=False),
        sa.Column("similarity_bps", sa.Integer(), nullable=False),
        sa.Column("status", sa.Integer(), server_default="0"),
        sa.Column("evidence_commitment", sa.String(256)),
        sa.Column("tx_digest", sa.String(128)),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        sa.PrimaryKeyConstraint("network", "proposal_id"),
    )
    op.create_index(
        "idx_detected_relationships_pending",
        "detected_asset_relationships",
        ["network", "accused_pending_id"],
    )
    op.drop_index("idx_chain_media_assets_corpus_media", table_name="chain_media_assets")
    op.drop_column("chain_media_assets", "corpus_media_id")
