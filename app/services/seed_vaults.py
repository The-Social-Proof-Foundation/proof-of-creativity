"""Create beneficiary vaults ahead of time for approved seed creators.

Uploads that match a creator's seeded media pay into this vault before the creator joins. They
take it over by verifying their X account and running the existing claim flow.
"""

from __future__ import annotations

import structlog

from app.discovery.store import DiscoveryStore
from app.services.username_beneficiary import UsernameBeneficiaryService

logger = structlog.get_logger()


async def provision_seed_vaults(network: str, limit: int) -> dict:
    """Provision up to `limit` vaults. Safe to rerun: provisioned creators are not selected again."""
    creators = DiscoveryStore().approved_creators_for_vaults(network, limit)
    service = UsernameBeneficiaryService(network)
    provisioned, failed = [], []
    for creator in creators:
        try:
            address = await service.ensure_provisioned(
                post_id=f"seed:{creator['id']}",
                identity_hash=creator["identity_hash"],
                username=creator["primary_x_handle"],
            )
            provisioned.append(
                {"creator_id": creator["id"], "x_handle": creator["primary_x_handle"], "beneficiary_address": address}
            )
        except Exception as exc:
            logger.warning("Seed vault provisioning failed", creator_id=creator["id"], error=str(exc))
            failed.append({"creator_id": creator["id"], "x_handle": creator["primary_x_handle"], "error": str(exc)})
    return {"network": network, "provisioned": provisioned, "failed": failed}
