"""Store searchable audio landmarks.

audio_fingerprints keeps one provenance row per recording; what it sounds like moves to
audio_landmarks. The dropped columns only ever held empty fingerprints. Run
scripts/rebuild_audio_landmarks.py afterwards to fingerprint media registered before this.
"""

from alembic import op
import sqlalchemy as sa

revision = "f1a2b3c4d5e6"
down_revision = "c8d9e0f1a2b3"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "audio_landmarks",
        sa.Column("hash", sa.Integer(), nullable=False),
        sa.Column("media_id", sa.String(100), nullable=False),
        sa.Column("t", sa.Integer(), nullable=False),
    )
    op.create_index("idx_audio_landmarks_hash", "audio_landmarks", ["hash"], postgresql_include=["media_id", "t"])
    op.create_index("idx_audio_landmarks_media_id", "audio_landmarks", ["media_id"])
    op.execute("DROP INDEX IF EXISTS idx_audio_fingerprints_hash")
    op.execute("DROP INDEX IF EXISTS idx_audio_fingerprints_hash_created")
    op.execute("DROP INDEX IF EXISTS idx_audio_fingerprints_media_offset")
    op.execute("DROP INDEX IF EXISTS idx_audio_fingerprints_media_id")
    for column in ("fp_hash", "offset_seconds", "fingerprint_data"):
        op.execute(f"ALTER TABLE audio_fingerprints DROP COLUMN IF EXISTS {column}")
    op.create_index("idx_audio_fingerprints_media_id", "audio_fingerprints", ["media_id"])


def downgrade() -> None:
    op.drop_index("idx_audio_fingerprints_media_id", table_name="audio_fingerprints")
    op.add_column("audio_fingerprints", sa.Column("fp_hash", sa.String(128), nullable=False, server_default=""))
    op.add_column("audio_fingerprints", sa.Column("offset_seconds", sa.Float(), server_default="0"))
    op.add_column("audio_fingerprints", sa.Column("fingerprint_data", sa.LargeBinary()))
    op.create_index("idx_audio_fingerprints_hash", "audio_fingerprints", ["fp_hash"])
    op.create_index("idx_audio_fingerprints_media_id", "audio_fingerprints", ["media_id", "offset_seconds"])
    op.drop_table("audio_landmarks")
