"""Seed import has no daily ramp: it keeps the embed queue full instead."""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "c9d0e1f2a3b4"
down_revision: Union[str, None] = "b8c9d0e1f2a3"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    for column in ("ramp_start", "ramp_per_day", "total_target"):
        op.drop_column("seed_import_settings", column)


def downgrade() -> None:
    op.add_column("seed_import_settings", sa.Column("total_target", sa.Integer(), nullable=False, server_default="20000"))
    op.add_column("seed_import_settings", sa.Column("ramp_per_day", sa.Integer(), nullable=False, server_default="2000"))
    op.add_column("seed_import_settings", sa.Column("ramp_start", sa.Integer(), nullable=False, server_default="500"))
