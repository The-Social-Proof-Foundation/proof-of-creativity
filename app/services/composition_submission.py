"""Build CompositionAnalysis, RevenueManifest, and analyze_post_composition Move args."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any

from app.services.media_asset_submission import MANIFEST_BPS_TOTAL, PUBLIC_DOMAIN_OWNER
from app.services.myso_client import (
    _clock_object_id,
    _move_option_address,
    _move_option_string,
    _move_option_vector_string,
    _normalize_object_id,
)
from app.services.poc_utils import DERIVATIVE_TARGET_ESCROW, DERIVATIVE_TARGET_WALLET

# Mirrors social_contracts::media_asset
USAGE_SOCIAL_POST = 1
COMPOSITION_PENDING = 1
COMPOSITION_VERIFIED = 2
COMPOSITION_INVALID = 3
MONETIZATION_NONE = 0
MONETIZATION_ENABLED = 2
MONETIZATION_RESTRICTED = 3
PAYOUT_WALLET = 0
PAYOUT_ESCROW = 1


@dataclass
class AssetVersionInput:
    asset_id: str
    rights_version: int = 1
    economics_version: int = 1
    authorization_version: int = 1
    usage_class: int = USAGE_SOCIAL_POST
    share_bps: int = 0
    beneficiary: str | None = None
    payout_mode: int = PAYOUT_WALLET
    source_asset_id: str | None = None


@dataclass
class CompositionSubmission:
    post_id: str
    composition_status: int
    monetization_status: int
    analysis: dict[str, Any]
    manifest: dict[str, Any] | None
    reasoning: str | None
    evidence_urls: list[str] | None
    contains_derivatives: bool
    contains_unresolved_assets: bool
    spt_pool_id: str | None = None


def _package_id() -> str:
    return os.getenv("MYSO_POC_PACKAGE_ID", "").strip()


def encode_asset_version_commitment(asset: AssetVersionInput) -> dict[str, Any]:
    """Field map for unsafe_moveCall JSON-to-BCS (no type wrapper)."""
    return {
        "asset_id": _normalize_object_id(asset.asset_id),
        "rights_version": str(int(asset.rights_version)),
        "economics_version": str(int(asset.economics_version)),
        "authorization_version": str(int(asset.authorization_version)),
        "usage_class": int(asset.usage_class),
    }


def build_composition_analysis(
    assets: list[AssetVersionInput],
    *,
    usage_context: int = USAGE_SOCIAL_POST,
    analyzed_at_ms: int | None = None,
) -> dict[str, Any]:
    return {
        "analyzed_at": str(analyzed_at_ms or int(time.time() * 1000)),
        "usage_context": int(usage_context),
        "assets": [encode_asset_version_commitment(a) for a in assets],
    }


def build_revenue_manifest(
    entries: list[AssetVersionInput],
    *,
    derivative_redirection_target: int = DERIVATIVE_TARGET_WALLET,
    max_embedded_asset_redirect_bps: int | None = None,
    owner: str | None = None,
) -> dict[str, Any]:
    """Split the creator-attributable pool across manifest entries (must sum to 10_000 bps).

    With `owner`, each source entry keeps its own share (capped like the contract does) and the
    owner takes the remainder as the no-source entry. The contract's cap needs such an entry to
    absorb any excess, so redirects without an owner entry abort on chain.
    """
    cap = MANIFEST_BPS_TOTAL
    if max_embedded_asset_redirect_bps is not None:
        cap = min(int(max_embedded_asset_redirect_bps), MANIFEST_BPS_TOTAL)

    # Public-domain works are never paid; their share stays with the owner (poster) entry.
    positive = [
        e
        for e in entries
        if int(e.share_bps) > 0 and not (e.beneficiary and _normalize_object_id(e.beneficiary) == PUBLIC_DOMAIN_OWNER)
    ]
    if not positive:
        return {"entries": []}

    payout_mode = PAYOUT_ESCROW if derivative_redirection_target == DERIVATIVE_TARGET_ESCROW else PAYOUT_WALLET

    if owner:
        shares = [(e, min(int(e.share_bps), cap)) for e in positive]
        total = sum(bps for _, bps in shares)
        if total > MANIFEST_BPS_TOTAL:
            scaled: list[tuple[AssetVersionInput, int]] = []
            running = 0
            for i, (entry, bps) in enumerate(shares):
                if i == len(shares) - 1:
                    part = MANIFEST_BPS_TOTAL - running
                else:
                    part = bps * MANIFEST_BPS_TOTAL // total
                    running += part
                scaled.append((entry, part))
            shares = scaled
            total = MANIFEST_BPS_TOTAL
        manifest_entries = [
            {
                "beneficiary": _normalize_object_id(str(entry.beneficiary or entry.asset_id)),
                "share_bps": str(bps),
                "source_asset_id": _move_option_address(_source_id(entry)),
                "payout_mode": int(entry.payout_mode or payout_mode),
            }
            for entry, bps in shares
            if bps > 0
        ]
        remainder = MANIFEST_BPS_TOTAL - total
        if remainder > 0:
            manifest_entries.append(
                {
                    "beneficiary": _normalize_object_id(str(owner)),
                    "share_bps": str(remainder),
                    "source_asset_id": _move_option_address(None),
                    "payout_mode": PAYOUT_WALLET,
                }
            )
        return {"entries": manifest_entries}

    manifest_entries: list[dict[str, Any]] = []
    total = sum(int(e.share_bps) for e in positive)
    if total != MANIFEST_BPS_TOTAL:
        # Normalize proportionally then fix rounding on last entry.
        scaled = []
        running = 0
        for i, entry in enumerate(positive):
            if i == len(positive) - 1:
                bps = MANIFEST_BPS_TOTAL - running
            else:
                bps = int(round(int(entry.share_bps) * MANIFEST_BPS_TOTAL / total))
                running += bps
            scaled.append((entry, bps))
        positive_bps = scaled
    else:
        positive_bps = [(e, int(e.share_bps)) for e in positive]

    reclaimed = 0
    clamped: list[tuple[AssetVersionInput, int]] = []
    for entry, bps in positive_bps:
        source_id = _embedded_source(entry)
        if source_id and bps > cap:
            reclaimed += bps - cap
            bps = cap
        clamped.append((entry, bps))

    if reclaimed > 0:
        for i, (entry, bps) in enumerate(clamped):
            if not _embedded_source(entry):
                clamped[i] = (entry, bps + reclaimed)
                reclaimed = 0
                break
        if reclaimed > 0 and clamped:
            entry, bps = clamped[0]
            clamped[0] = (entry, bps + reclaimed)

    for entry, bps in clamped:
        beneficiary = entry.beneficiary or entry.asset_id
        manifest_entries.append(
            {
                "beneficiary": _normalize_object_id(str(beneficiary)),
                "share_bps": str(bps),
                "source_asset_id": _move_option_address(_source_id(entry)),
                "payout_mode": int(entry.payout_mode or payout_mode),
            }
        )

    return {"entries": manifest_entries}


def _embedded_source(entry: AssetVersionInput) -> str | None:
    """Empty source_asset_id means the share is the post owner's, not an embedded work."""
    if entry.source_asset_id == "":
        return None
    return entry.source_asset_id or entry.asset_id or None


def _source_id(entry: AssetVersionInput) -> str | None:
    source = _embedded_source(entry)
    return _normalize_object_id(source) if source else None


def _analysis_parts(analysis: dict[str, Any]) -> list[Any]:
    assets = analysis.get("assets") or []
    return [
        str(analysis.get("analyzed_at") or int(time.time() * 1000)),
        int(analysis.get("usage_context") or USAGE_SOCIAL_POST),
        [a["asset_id"] for a in assets],
        [str(a.get("rights_version") or 1) for a in assets],
        [str(a.get("economics_version") or 1) for a in assets],
        [str(a.get("authorization_version") or 1) for a in assets],
        [int(a.get("usage_class") or USAGE_SOCIAL_POST) for a in assets],
    ]


def _manifest_parts(manifest: dict[str, Any] | None) -> list[Any]:
    entries = (manifest or {}).get("entries") or []
    return [
        [e["beneficiary"] for e in entries],
        [str(e["share_bps"]) for e in entries],
        [e.get("source_asset_id") or [] for e in entries],
        [int(e.get("payout_mode") or PAYOUT_WALLET) for e in entries],
    ]


def build_analyze_post_composition_move_call(
    submission: CompositionSubmission,
    *,
    config_id: str | None = None,
    registry_id: str | None = None,
    vault_directory_id: str | None = None,
    token_registry_id: str | None = None,
    clock_id: str | None = None,
) -> dict[str, Any]:
    """`analyze_post_composition_from_parts(_sync_token_pool)`.

    The plain entry points take `CompositionAnalysis` / `RevenueManifest` by value, which the
    executor rejects as pure arguments, so the analysis and manifest go as parallel vectors.
    """
    cfg = config_id or os.getenv("MYSO_POC_CONFIG_ID", "")
    registry = registry_id or os.getenv("MYSO_POC_REGISTRY_ID", "")
    vault_dir = vault_directory_id or os.getenv("MYSO_POC_VAULT_DIRECTORY_ID", "")
    token_reg = token_registry_id or os.getenv("MYSO_TOKEN_REGISTRY_ID", "")

    tail = [
        int(submission.composition_status),
        int(submission.monetization_status),
        *_analysis_parts(submission.analysis),
        *_manifest_parts(submission.manifest),
        _move_option_string(submission.reasoning),
        _move_option_vector_string(submission.evidence_urls),
        bool(submission.contains_derivatives),
        bool(submission.contains_unresolved_assets),
        clock_id or _clock_object_id(),
    ]

    sync_ok = submission.spt_pool_id and token_reg and registry
    if sync_ok:
        return {
            "packageObjectId": _package_id(),
            "module": "proof_of_creativity",
            "function": "analyze_post_composition_from_parts_sync_token_pool",
            "typeArguments": [],
            "arguments": [
                cfg,
                registry,
                token_reg,
                vault_dir,
                _normalize_object_id(submission.post_id),
                _normalize_object_id(submission.spt_pool_id),
                *tail,
            ],
        }

    return {
        "packageObjectId": _package_id(),
        "module": "proof_of_creativity",
        "function": "analyze_post_composition_from_parts",
        "typeArguments": [],
        "arguments": [
            cfg,
            registry,
            vault_dir,
            _normalize_object_id(submission.post_id),
            *tail,
        ],
    }


def build_attach_resolved_media_assets_move_call(
    post_id: str,
    media_asset_ids: list[str],
    *,
    config_id: str | None = None,
    clock_id: str | None = None,
) -> dict[str, Any]:
    return {
        "packageObjectId": _package_id(),
        "module": "proof_of_creativity",
        "function": "attach_resolved_media_assets",
        "typeArguments": [],
        "arguments": [
            config_id or os.getenv("MYSO_POC_CONFIG_ID", ""),
            _normalize_object_id(post_id),
            [_normalize_object_id(a) for a in media_asset_ids],
            clock_id or _clock_object_id(),
        ],
    }


def build_attach_and_analyze_calls(
    submission: CompositionSubmission,
    attach_media_asset_ids: list[str],
) -> list[dict[str, Any]]:
    """Ordered Move calls for one atomic batch: attach (when needed) then analyze.

    Attaching and analyzing in the same transaction keeps the post's `media_asset_ids`
    and the submitted analysis from drifting apart.
    """
    calls: list[dict[str, Any]] = []
    if attach_media_asset_ids:
        calls.append(
            build_attach_resolved_media_assets_move_call(
                submission.post_id, attach_media_asset_ids
            )
        )
    calls.append(build_analyze_post_composition_move_call(submission))
    return calls


def build_composition_submission_from_assets(
    *,
    post_id: str,
    assets: list[AssetVersionInput],
    manifest_entries: list[AssetVersionInput] | None = None,
    derivative_redirection_target: int = DERIVATIVE_TARGET_WALLET,
    max_embedded_asset_redirect_bps: int | None = None,
    contains_derivatives: bool = False,
    contains_unresolved_assets: bool = False,
    reasoning: str | None = None,
    evidence_urls: list[str] | None = None,
    spt_pool_id: str | None = None,
    owner: str | None = None,
) -> CompositionSubmission:
    analysis = build_composition_analysis(assets)
    manifest_src = manifest_entries or [a for a in assets if int(a.share_bps) > 0]
    manifest = build_revenue_manifest(
        manifest_src,
        derivative_redirection_target=derivative_redirection_target,
        max_embedded_asset_redirect_bps=max_embedded_asset_redirect_bps,
        owner=owner,
    )

    composition_status = COMPOSITION_VERIFIED
    monetization_status = MONETIZATION_NONE
    if contains_unresolved_assets:
        # Partial result: clips are still registering and composition will run again, so the
        # post reads "review pending" rather than invalid.
        composition_status = COMPOSITION_PENDING
        monetization_status = MONETIZATION_RESTRICTED
    elif manifest_src and any(int(e.share_bps) > 0 for e in manifest_src):
        monetization_status = MONETIZATION_ENABLED

    return CompositionSubmission(
        post_id=post_id,
        composition_status=composition_status,
        monetization_status=monetization_status,
        analysis=analysis,
        manifest=manifest if manifest_src else None,
        reasoning=reasoning,
        evidence_urls=evidence_urls,
        contains_derivatives=contains_derivatives,
        contains_unresolved_assets=contains_unresolved_assets,
        spt_pool_id=spt_pool_id,
    )
