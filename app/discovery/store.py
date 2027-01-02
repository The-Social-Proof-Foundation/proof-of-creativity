"""Repository for off-network discovery tables."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from psycopg2 import extras

from app.core.database import get_db_connection
from app.discovery.identity import identity_hash_from_x_handle, resolve_identity_hash
from app.discovery.lifecycle import (
    AssetLifecycleState,
    LifecycleError,
    LifecycleEvent,
    parse_callback_event,
    transition,
)
from app.discovery.seed_ramp import SeedRampSnapshot


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class DiscoveryStore:
    def upsert_source(
        self,
        *,
        source_id: str,
        adapter_type: str,
        domain: str,
        trust_score: float,
        enabled: bool,
        config: dict | None = None,
        preserve_controls: bool = False,
    ) -> str:
        # With preserve_controls the YAML only seeds a new row; admin edits to enabled/trust stick.
        controls = (
            ""
            if preserve_controls
            else "trust_score = EXCLUDED.trust_score, enabled = EXCLUDED.enabled,"
        )
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    INSERT INTO discovery_sources (
                        id, adapter_type, domain, trust_score, enabled, config, created_at, updated_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, NOW(), NOW())
                    ON CONFLICT (id) DO UPDATE SET
                        adapter_type = EXCLUDED.adapter_type,
                        domain = EXCLUDED.domain,
                        {controls}
                        config = EXCLUDED.config,
                        updated_at = NOW()
                    RETURNING id::text
                    """,
                    (
                        source_id,
                        adapter_type,
                        domain,
                        trust_score,
                        enabled,
                        json.dumps(config or {}),
                    ),
                )
                row = cur.fetchone()
                conn.commit()
                return str(row[0])

    def touch_source_polled(self, source_id: str) -> None:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE discovery_sources SET last_polled_at = NOW(), updated_at = NOW() WHERE id = %s",
                    (source_id,),
                )
                conn.commit()

    def source_state(self, source_id: str) -> dict | None:
        with get_db_connection() as conn:
            with conn.cursor(cursor_factory=extras.RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT enabled, trust_score, last_polled_at, max_assets_override
                    FROM discovery_sources WHERE id = %s
                    """,
                    (source_id,),
                )
                row = cur.fetchone()
                return dict(row) if row else None

    def update_source(self, source_id: str, *, enabled: bool | None, trust_score: float | None) -> bool:
        sets, params = ["updated_at = NOW()"], []
        if enabled is not None:
            sets.append("enabled = %s")
            params.append(enabled)
        if trust_score is not None:
            sets.append("trust_score = %s")
            params.append(trust_score)
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(f"UPDATE discovery_sources SET {', '.join(sets)} WHERE id = %s", (*params, source_id))
                updated = cur.rowcount > 0
                conn.commit()
                return updated

    def resolve_or_create_candidate(
        self,
        *,
        creator_x_handle: str | None,
        creator_confidence: float = 0.0,
    ) -> str | None:
        if not creator_x_handle:
            return None
        handle = creator_x_handle.strip().lstrip("@").lower()
        identity_hash = identity_hash_from_x_handle(handle)
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id::text FROM creator_candidates WHERE primary_x_handle = %s",
                    (handle,),
                )
                row = cur.fetchone()
                if row:
                    cur.execute(
                        """
                        UPDATE creator_candidates
                        SET identity_hash = %s,
                            creator_confidence = GREATEST(creator_confidence, %s),
                            updated_at = NOW()
                        WHERE id = %s
                        """,
                        (identity_hash, creator_confidence, row[0]),
                    )
                    conn.commit()
                    return str(row[0])
                candidate_id = str(uuid.uuid4())
                cur.execute(
                    """
                    INSERT INTO creator_candidates (
                        id, primary_x_handle, identity_hash, creator_confidence, created_at, updated_at
                    ) VALUES (%s, %s, %s, %s, NOW(), NOW())
                    """,
                    (candidate_id, handle, identity_hash, creator_confidence),
                )
                conn.commit()
                return candidate_id

    def upsert_asset(
        self,
        *,
        source_id: str | None,
        external_source_url: str,
        media_type: str,
        content_kind: str = "media",
        trust_score: float,
        creator_x_handle: str | None = None,
        creator_confidence: float = 0.0,
        metadata: dict | None = None,
        priority_score: int = 0,
        review_status: str = "approved",
        popularity_score: float | None = None,
        license: str | None = None,
        rights_class: str | None = None,
        approve_creator: bool = False,
    ) -> tuple[str, bool]:
        candidate_id = self.resolve_or_create_candidate(
            creator_x_handle=creator_x_handle,
            creator_confidence=creator_confidence,
        )
        if candidate_id and approve_creator:
            self.approve_candidate_if_pending(candidate_id)
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO discovery_assets (
                        id, source_id, external_source_url, canonical_metadata, media_type,
                        content_kind, lifecycle_state, source_trust_score, creator_confidence,
                        creator_candidate_id, priority_score, review_status, popularity_score,
                        license, rights_class, discovered_at, updated_at
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, 'discovered', %s, %s, %s, %s, %s, %s, %s, %s, NOW(), NOW()
                    )
                    ON CONFLICT (external_source_url) DO NOTHING
                    RETURNING id::text
                    """,
                    (
                        str(uuid.uuid4()),
                        source_id,
                        external_source_url,
                        json.dumps(metadata or {}),
                        media_type,
                        content_kind,
                        trust_score,
                        creator_confidence,
                        candidate_id,
                        priority_score,
                        review_status,
                        popularity_score,
                        license,
                        rights_class,
                    ),
                )
                inserted = cur.fetchone()
                if inserted:
                    asset_id = str(inserted[0])
                    self._transition_asset_locked(cur, asset_id, LifecycleEvent.NORMALIZE)
                    if candidate_id:
                        cur.execute(
                            """
                            INSERT INTO creator_candidate_assets (
                                creator_candidate_id, discovery_asset_id, attribution_confidence
                            ) VALUES (%s, %s, %s)
                            ON CONFLICT DO NOTHING
                            """,
                            (candidate_id, asset_id, creator_confidence),
                        )
                    conn.commit()
                    return asset_id, True
                cur.execute(
                    "SELECT id::text FROM discovery_assets WHERE external_source_url = %s",
                    (external_source_url,),
                )
                row = cur.fetchone()
                conn.commit()
                return str(row[0]), False

    def get_asset(self, asset_id: str) -> dict | None:
        with get_db_connection() as conn:
            with conn.cursor(cursor_factory=extras.RealDictCursor) as cur:
                cur.execute("SELECT * FROM discovery_assets WHERE id = %s", (asset_id,))
                row = cur.fetchone()
                return dict(row) if row else None

    def asset_lifecycle_state(self, asset_id: str) -> AssetLifecycleState | None:
        asset = self.get_asset(asset_id)
        if not asset:
            return None
        raw = asset.get("lifecycle_state") or "discovered"
        try:
            return AssetLifecycleState(raw)
        except ValueError:
            return None

    def _transition_asset_locked(self, cur, asset_id: str, event: LifecycleEvent) -> AssetLifecycleState:
        cur.execute(
            "SELECT lifecycle_state FROM discovery_assets WHERE id = %s FOR UPDATE",
            (asset_id,),
        )
        row = cur.fetchone()
        if not row:
            raise ValueError(f"discovery asset not found: {asset_id}")
        current = AssetLifecycleState(row[0])
        next_state = transition(current, event)
        cur.execute(
            """
            UPDATE discovery_assets
            SET lifecycle_state = %s, updated_at = NOW()
            WHERE id = %s
            """,
            (next_state.value, asset_id),
        )
        return next_state

    def transition_asset(self, asset_id: str, event: LifecycleEvent | str) -> AssetLifecycleState:
        if isinstance(event, str):
            parsed = parse_callback_event(event)
            if parsed is None:
                try:
                    parsed = LifecycleEvent(event)
                except ValueError as exc:
                    raise ValueError(f"unknown lifecycle event: {event}") from exc
            event = parsed
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                try:
                    next_state = self._transition_asset_locked(cur, asset_id, event)
                except LifecycleError:
                    conn.rollback()
                    raise
                conn.commit()
                return next_state

    def update_embed_result(
        self,
        asset_id: str,
        *,
        work_confidence: float,
        embedding_version: str,
        identity_hash: str | None = None,
        corpus_media_id: str | None = None,
    ) -> None:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE discovery_assets
                    SET work_confidence = %s,
                        active_embedding_version = %s,
                        corpus_media_id = COALESCE(%s, corpus_media_id),
                        updated_at = NOW()
                    WHERE id = %s
                    """,
                    (work_confidence, embedding_version, corpus_media_id, asset_id),
                )
                if identity_hash:
                    cur.execute(
                        """
                        UPDATE creator_candidates cc
                        SET identity_hash = COALESCE(cc.identity_hash, %s),
                            updated_at = NOW()
                        FROM discovery_assets ca
                        WHERE ca.creator_candidate_id = cc.id AND ca.id = %s
                        """,
                        (identity_hash, asset_id),
                    )
                conn.commit()

    def has_active_embed_job(self, asset_id: str) -> bool:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT 1 FROM discovery_jobs
                    WHERE discovery_asset_id = %s
                      AND job_type = 'embed_asset'
                      AND status IN ('pending', 'processing')
                    LIMIT 1
                    """,
                    (asset_id,),
                )
                return cur.fetchone() is not None

    def enqueue_embed_job(
        self,
        asset_id: str,
        *,
        priority_score: int = 0,
        max_attempts: int = 5,
    ) -> str | None:
        state = self.asset_lifecycle_state(asset_id)
        if state is None:
            return None
        if state.is_at_least_indexed():
            return None
        if state.is_embed_in_progress() and self.has_active_embed_job(asset_id):
            return None
        if self.has_active_embed_job(asset_id):
            return None
        if state and state.needs_embed_enqueue():
            self.transition_asset(asset_id, LifecycleEvent.ENQUEUE)
        job_id = str(uuid.uuid4())
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO discovery_jobs (
                        id, job_type, discovery_asset_id, priority_score, status,
                        max_attempts, payload, created_at, updated_at
                    ) VALUES (%s, 'embed_asset', %s, %s, 'pending', %s, '{}', NOW(), NOW())
                    """,
                    (job_id, asset_id, priority_score, max_attempts),
                )
                conn.commit()
        return job_id

    def claim_next_embed_job(self) -> dict | None:
        with get_db_connection() as conn:
            with conn.cursor(cursor_factory=extras.RealDictCursor) as cur:
                cur.execute(
                    """
                    UPDATE discovery_jobs
                    SET status = 'processing',
                        attempts = attempts + 1,
                        updated_at = NOW()
                    WHERE id = (
                        SELECT id FROM discovery_jobs
                        WHERE status = 'pending'
                          AND job_type = 'embed_asset'
                          AND run_after <= NOW()
                          AND attempts < max_attempts
                        ORDER BY priority_score DESC, created_at ASC
                        FOR UPDATE SKIP LOCKED
                        LIMIT 1
                    )
                    RETURNING *
                    """,
                )
                row = cur.fetchone()
                conn.commit()
                return dict(row) if row else None

    def release_interrupted_jobs(self) -> int:
        """Return embed jobs a previous process was running when it stopped to the queue."""
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE discovery_jobs
                    SET status = 'pending', attempts = GREATEST(attempts - 1, 0), updated_at = NOW()
                    WHERE status = 'processing'
                    """
                )
                count = cur.rowcount
                conn.commit()
                return count

    def complete_job(self, job_id: str, *, status: str, error: str | None = None) -> None:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE discovery_jobs
                    SET status = %s, last_error = %s, updated_at = NOW()
                    WHERE id = %s
                    """,
                    (status, error, job_id),
                )
                conn.commit()

    def defer_job(self, job_id: str, *, delay_seconds: int, error: str) -> None:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE discovery_jobs
                    SET status = 'pending',
                        last_error = %s,
                        run_after = %s,
                        updated_at = NOW()
                    WHERE id = %s
                    """,
                    (error, _utcnow() + timedelta(seconds=delay_seconds), job_id),
                )
                conn.commit()

    def asset_counts(self) -> dict[str, int]:
        sql = """
        SELECT lifecycle_state, COUNT(*)::int AS cnt
        FROM discovery_assets
        GROUP BY lifecycle_state
        """
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql)
                return {row[0]: row[1] for row in cur.fetchall()}

    def list_assets_by_state(self, state: str, *, limit: int = 20) -> list[dict]:
        with get_db_connection() as conn:
            with conn.cursor(cursor_factory=extras.RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT * FROM discovery_assets
                    WHERE lifecycle_state = %s
                    ORDER BY updated_at DESC
                    LIMIT %s
                    """,
                    (state, limit),
                )
                return [dict(r) for r in cur.fetchall()]

    def asset_for_embed(self, asset_id: str) -> dict[str, Any] | None:
        asset = self.get_asset(asset_id)
        if not asset:
            return None
        candidate_handle = None
        candidate_id = asset.get("creator_candidate_id")
        if candidate_id:
            with get_db_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT primary_x_handle FROM creator_candidates WHERE id = %s",
                        (str(candidate_id),),
                    )
                    row = cur.fetchone()
                    if row:
                        candidate_handle = row[0]
        meta = asset.get("canonical_metadata") or {}
        if isinstance(meta, str):
            meta = json.loads(meta)
        return {
            "discovery_asset_id": str(asset["id"]),
            "external_source_url": asset["external_source_url"],
            "media_type": asset["media_type"],
            "creator_x_handle": candidate_handle or meta.get("creator_x_handle"),
            "creator_tiktok_handle": meta.get("creator_tiktok_handle"),
            "creator_confidence": float(asset.get("creator_confidence") or 0),
            "creator_candidate_id": str(candidate_id) if candidate_id else None,
            # Seed adapters set a rights class; older discovery rows have none.
            "seed": asset.get("rights_class") is not None,
        }

    # --- Seed ramp, backlog and duplicates -----------------------------------------------------
    # Seed assets are the rows a seed adapter wrote: they always carry a rights class.

    def seed_ramp_snapshot(self) -> SeedRampSnapshot:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT COUNT(*)::int
                    FROM discovery_assets
                    WHERE rights_class IS NOT NULL
                      AND lifecycle_state NOT IN ('discovered', 'normalized')
                    """
                )
                admitted = int(cur.fetchone()[0])
                cur.execute(
                    """
                    SELECT COUNT(*) FILTER (WHERE j.status IN ('pending', 'processing'))::int,
                           COUNT(*) FILTER (
                               WHERE j.status IN ('completed', 'failed')
                                 AND j.updated_at >= NOW() - INTERVAL '24 hours'
                           )::int,
                           COUNT(*) FILTER (
                               WHERE j.status = 'failed'
                                 AND j.updated_at >= NOW() - INTERVAL '24 hours'
                           )::int
                    FROM discovery_jobs j
                    JOIN discovery_assets a ON a.id = j.discovery_asset_id
                    WHERE j.job_type = 'embed_asset' AND a.rights_class IS NOT NULL
                    """
                )
                queued, recent, failed = cur.fetchone()
                return SeedRampSnapshot(
                    admitted=admitted,
                    queued=int(queued or 0),
                    recent_jobs=int(recent or 0),
                    recent_failed=int(failed or 0),
                )

    def seed_backlog(self, limit: int) -> list[dict]:
        """Approved seed assets not yet sent to embedding: each source's most popular in turn, and
        within a turn video, then pictures, then audio: video is what reposting platforms need most
        and the slowest to fingerprint, so it starts first. Sources measure popularity on different
        scales (Archive downloads vs. Openverse rank), so one global sort would let a single
        source, and its slow long films, take every slot."""
        if limit <= 0:
            return []
        with get_db_connection() as conn:
            with conn.cursor(cursor_factory=extras.RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT id, priority_score FROM (
                        SELECT id::text AS id, priority_score, media_type,
                               ROW_NUMBER() OVER (
                                   PARTITION BY source_id
                                   ORDER BY popularity_score DESC NULLS LAST, discovered_at
                               ) AS turn
                        FROM discovery_assets
                        WHERE rights_class IS NOT NULL
                          AND review_status = 'approved'
                          AND lifecycle_state IN ('discovered', 'normalized')
                    ) backlog
                    ORDER BY turn,
                             CASE media_type WHEN 'video' THEN 0 WHEN 'image' THEN 1 ELSE 2 END
                    LIMIT %s
                    """,
                    (limit,),
                )
                return [dict(r) for r in cur.fetchall()]

    # Editable fields of seed_import_settings and their bounds.
    IMPORT_SETTINGS = {
        "max_failure_rate": (0.0, 1.0),
        "paused": (False, True),
    }

    def seed_import_settings(self) -> dict:
        with get_db_connection() as conn:
            with conn.cursor(cursor_factory=extras.RealDictCursor) as cur:
                cur.execute("SELECT * FROM seed_import_settings WHERE id")
                row = cur.fetchone()
                return dict(row) if row else {
                    "paused": False, "max_failure_rate": 0.25,
                }

    def update_seed_import_settings(self, changes: dict, actor: str) -> dict:
        sets = [f"{column} = %s" for column in changes] + ["updated_by = %s", "updated_at = NOW()"]
        with get_db_connection() as conn:
            with conn.cursor(cursor_factory=extras.RealDictCursor) as cur:
                cur.execute(
                    f"UPDATE seed_import_settings SET {', '.join(sets)} WHERE id RETURNING *",
                    (*changes.values(), actor),
                )
                row = cur.fetchone()
                conn.commit()
                return dict(row)

    def update_source_controls(
        self,
        source_id: str,
        *,
        enabled: bool | None,
        trust_score: float | None,
        max_assets: int | None,
        clear_max_assets: bool = False,
    ) -> bool:
        sets, params = ["updated_at = NOW()"], []
        if enabled is not None:
            sets.append("enabled = %s")
            params.append(enabled)
        if trust_score is not None:
            sets.append("trust_score = %s")
            params.append(trust_score)
        if clear_max_assets:
            sets.append("max_assets_override = NULL")
        elif max_assets is not None:
            sets.append("max_assets_override = %s")
            params.append(max_assets)
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(f"UPDATE discovery_sources SET {', '.join(sets)} WHERE id = %s", (*params, source_id))
                updated = cur.rowcount > 0
                conn.commit()
                return updated

    def seed_source_stats(self) -> list[dict]:
        """Every seed source with its controls and how far its assets have got."""
        with get_db_connection() as conn:
            with conn.cursor(cursor_factory=extras.RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT s.id::text, s.adapter_type, s.enabled, s.trust_score, s.last_polled_at,
                           s.max_assets_override, s.config->'config'->>'max_assets' AS yaml_max_assets,
                           s.config->>'id' AS name,
                           COUNT(a.id)::int AS assets,
                           COUNT(a.id) FILTER (WHERE a.lifecycle_state IN (
                               'indexed', 'matched', 'provenance_confirmed', 'vault_eligible',
                               'vault_created', 'claimed'))::int AS fingerprinted,
                           COUNT(a.id) FILTER (WHERE a.lifecycle_state IN ('queued', 'acquiring', 'embedded'))::int
                               AS in_progress,
                           COUNT(a.id) FILTER (WHERE a.lifecycle_state = 'failed')::int AS failed,
                           COUNT(a.id) FILTER (WHERE a.rights_class = 'open')::int AS reusable,
                           COUNT(a.id) FILTER (WHERE a.duplicate_of_asset_id IS NOT NULL)::int AS duplicates
                    FROM discovery_sources s
                    LEFT JOIN discovery_assets a ON a.source_id = s.id
                    WHERE s.adapter_type IN ('openverse', 'wikimedia_commons', 'internet_archive')
                    GROUP BY s.id
                    ORDER BY s.config->>'id'
                    """
                )
                return [dict(r) for r in cur.fetchall()]

    def prioritize_seed_jobs(self) -> int:
        """Pictures, then audio, then video among waiting seed jobs: pictures fingerprint in
        seconds, films take minutes. Returns how many jobs moved."""
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE discovery_jobs j
                    SET priority_score = p.score, updated_at = NOW()
                    FROM (
                        SELECT j2.id,
                               CASE a.media_type WHEN 'image' THEN 700 WHEN 'audio' THEN 600 ELSE 500 END AS score
                        FROM discovery_jobs j2
                        JOIN discovery_assets a ON a.id = j2.discovery_asset_id
                        WHERE j2.status = 'pending' AND j2.job_type = 'embed_asset'
                          AND a.rights_class IS NOT NULL
                    ) p
                    WHERE j.id = p.id AND j.priority_score <> p.score
                    """
                )
                moved = cur.rowcount
                conn.commit()
                return moved

    def source_asset_count(self, source_id: str) -> int:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*)::int FROM discovery_assets WHERE source_id = %s", (source_id,))
                return int(cur.fetchone()[0])

    def mark_duplicate(self, asset_id: str, duplicate_of: str, score: float) -> None:
        """Link to the earlier record of the same work. Creator and rights fields stay as they are."""
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE discovery_assets
                    SET duplicate_of_asset_id = %s, duplicate_score = %s, updated_at = NOW()
                    WHERE id = %s AND id <> %s
                    """,
                    (duplicate_of, score, asset_id, duplicate_of),
                )
                conn.commit()

    _REUSABLE = """
        a.rights_class = 'open'
        AND a.review_status = 'approved'
        AND a.duplicate_of_asset_id IS NULL
        AND a.corpus_media_id IS NOT NULL
        AND a.lifecycle_state IN (
            'indexed', 'matched', 'provenance_confirmed', 'vault_eligible', 'vault_created', 'claimed'
        )
    """

    def reusable_catalog(
        self, *, network: str, after: tuple[datetime, str] | None, limit: int, newest_first: bool = False
    ) -> list[dict]:
        """Seed works others may repost and that are registered on `network`: open license,
        fingerprinted, not a copy of another row. Ordered by (updated_at, id) for incremental sync;
        registering a work's anchor touches `updated_at`, so the work appears once it can be used.
        `newest_first` walks the same order backwards, for display."""
        direction, past = ("DESC", "<") if newest_first else ("ASC", ">")
        params: list[Any] = [network]
        cursor_sql = ""
        if after is not None:
            cursor_sql = f"AND (a.updated_at, a.id) {past} (%s, %s::uuid)"
            params += [after[0], after[1]]
        params.append(limit)
        with get_db_connection() as conn:
            with conn.cursor(cursor_factory=extras.RealDictCursor) as cur:
                cur.execute(
                    f"""
                    SELECT a.id::text AS discovery_asset_id, a.external_source_url, a.media_type,
                           a.license, a.popularity_score, a.canonical_metadata, a.slice_test_status,
                           a.updated_at, s.adapter_type AS source, m.asset_id AS anchor_asset_id
                    FROM discovery_assets a
                    JOIN chain_media_assets m
                        ON m.network = %s AND m.corpus_media_id = a.corpus_media_id
                    LEFT JOIN discovery_sources s ON s.id = a.source_id
                    WHERE {self._REUSABLE}
                      {cursor_sql}
                    ORDER BY a.updated_at {direction}, a.id {direction}
                    LIMIT %s
                    """,
                    params,
                )
                return [dict(r) for r in cur.fetchall()]

    def seed_owners(self, network: str, asset_ids: list[str]) -> list[dict]:
        """Who each seed work is credited to on `network`: its creator's X handle and, once created,
        the creator's vault. Unknown or malformed ids are left out."""
        if not asset_ids:
            return []
        with get_db_connection() as conn:
            with conn.cursor(cursor_factory=extras.RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT a.id::text AS discovery_asset_id,
                           COALESCE(c.primary_x_handle, a.canonical_metadata->>'creator_x_handle') AS x_handle,
                           c.review_status AS creator_review_status,
                           b.username AS vault_username,
                           b.beneficiary_address AS vault_address,
                           b.claimed = 'true' AS vault_claimed
                    FROM discovery_assets a
                    LEFT JOIN creator_candidates c ON c.id = a.creator_candidate_id
                    LEFT JOIN username_beneficiaries b
                        ON b.network = %s AND b.identity_hash = c.identity_hash
                       AND b.provision_tx_digest IS NOT NULL
                    WHERE a.id::text = ANY(%s)
                    """,
                    (network, asset_ids),
                )
                return [dict(r) for r in cur.fetchall()]

    def assets_needing_anchor(self, network: str, limit: int) -> list[str]:
        """Reusable seed works not yet registered on `network`, most popular first."""
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    SELECT a.id::text
                    FROM discovery_assets a
                    WHERE {self._REUSABLE}
                      AND NOT EXISTS (
                          SELECT 1 FROM chain_media_assets m
                          WHERE m.network = %s AND m.corpus_media_id = a.corpus_media_id
                      )
                    ORDER BY a.popularity_score DESC NULLS LAST, a.discovered_at
                    LIMIT %s
                    """,
                    (network, limit),
                )
                return [r[0] for r in cur.fetchall()]

    def touch_asset(self, asset_id: str) -> None:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("UPDATE discovery_assets SET updated_at = NOW() WHERE id = %s", (asset_id,))
                conn.commit()

    def match_rights(self, asset_id: str) -> dict | None:
        """What a match against this asset may decide: its rights class and whether its creator
        was approved. Seed rows without an approved creator never route money anywhere."""
        with get_db_connection() as conn:
            with conn.cursor(cursor_factory=extras.RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT a.id::text AS discovery_asset_id, a.rights_class, a.license,
                           a.external_source_url, a.canonical_metadata, a.media_type,
                           a.corpus_media_id,
                           (a.rights_class IS NOT NULL) AS seed,
                           COALESCE(c.review_status = 'approved', FALSE) AS creator_approved,
                           c.primary_x_handle, c.identity_hash
                    FROM discovery_assets a
                    LEFT JOIN creator_candidates c ON c.id = a.creator_candidate_id
                    WHERE a.id = %s
                    """,
                    (asset_id,),
                )
                row = cur.fetchone()
                return dict(row) if row else None

    # --- Seed review controls -----------------------------------------------------------------

    def asset_review_status(self, asset_id: str) -> str | None:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT review_status FROM discovery_assets WHERE id = %s", (asset_id,))
                row = cur.fetchone()
                return str(row[0]) if row else None

    def list_sources(self) -> list[dict]:
        with get_db_connection() as conn:
            with conn.cursor(cursor_factory=extras.RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT s.id::text, s.adapter_type, s.domain, s.trust_score, s.enabled, s.config,
                           s.last_polled_at,
                           COUNT(a.id)::int AS asset_count,
                           COUNT(a.id) FILTER (WHERE a.review_status = 'pending')::int AS pending_count,
                           COUNT(a.id) FILTER (WHERE a.review_status = 'approved')::int AS approved_count
                    FROM discovery_sources s
                    LEFT JOIN discovery_assets a ON a.source_id = s.id
                    GROUP BY s.id
                    ORDER BY s.trust_score DESC
                    """
                )
                return [dict(r) for r in cur.fetchall()]

    def list_review_assets(
        self,
        *,
        review_status: str | None,
        source_id: str | None,
        limit: int,
        offset: int,
    ) -> list[dict]:
        clauses, params = [], []
        if review_status:
            clauses.append("a.review_status = %s")
            params.append(review_status)
        if source_id:
            clauses.append("a.source_id = %s")
            params.append(source_id)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        with get_db_connection() as conn:
            with conn.cursor(cursor_factory=extras.RealDictCursor) as cur:
                cur.execute(
                    f"""
                    SELECT a.id::text, a.source_id::text, a.external_source_url, a.media_type,
                           a.canonical_metadata, a.review_status, a.lifecycle_state, a.popularity_score,
                           a.license, a.rights_class, a.slice_test_status, a.slice_test_score,
                           a.creator_candidate_id::text, c.primary_x_handle AS creator_x_handle
                    FROM discovery_assets a
                    LEFT JOIN creator_candidates c ON c.id = a.creator_candidate_id
                    {where}
                    ORDER BY a.popularity_score DESC NULLS LAST, a.discovered_at
                    LIMIT %s OFFSET %s
                    """,
                    (*params, limit, offset),
                )
                return [dict(r) for r in cur.fetchall()]

    def set_asset_review(self, asset_id: str, review_status: str) -> bool:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE discovery_assets
                    SET review_status = %s, reviewed_at = NOW(), updated_at = NOW()
                    WHERE id = %s
                    """,
                    (review_status, asset_id),
                )
                updated = cur.rowcount > 0
                conn.commit()
                return updated

    def attach_creator(self, asset_id: str, candidate_id: str) -> None:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE discovery_assets SET creator_candidate_id = %s, updated_at = NOW() WHERE id = %s",
                    (candidate_id, asset_id),
                )
                cur.execute(
                    """
                    INSERT INTO creator_candidate_assets (creator_candidate_id, discovery_asset_id, attribution_source)
                    VALUES (%s, %s, 'review')
                    ON CONFLICT DO NOTHING
                    """,
                    (candidate_id, asset_id),
                )
                conn.commit()

    def set_slice_test(self, asset_id: str, status: str, score: float | None) -> None:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE discovery_assets
                    SET slice_test_status = %s, slice_test_score = %s, updated_at = NOW()
                    WHERE id = %s
                    """,
                    (status, score, asset_id),
                )
                conn.commit()

    def list_creators(self, *, review_status: str | None, limit: int, offset: int) -> list[dict]:
        where = "WHERE c.review_status = %s" if review_status else ""
        params: list[Any] = [review_status] if review_status else []
        with get_db_connection() as conn:
            with conn.cursor(cursor_factory=extras.RealDictCursor) as cur:
                cur.execute(
                    f"""
                    SELECT c.id::text, c.primary_x_handle, c.identity_hash, c.display_name, c.aliases,
                           c.platform_handles, c.creator_confidence, c.review_status, c.lifecycle_state,
                           COUNT(ca.discovery_asset_id)::int AS asset_count
                    FROM creator_candidates c
                    LEFT JOIN creator_candidate_assets ca ON ca.creator_candidate_id = c.id
                    {where}
                    GROUP BY c.id
                    ORDER BY asset_count DESC, c.created_at
                    LIMIT %s OFFSET %s
                    """,
                    (*params, limit, offset),
                )
                return [dict(r) for r in cur.fetchall()]

    def approve_candidate_if_pending(self, candidate_id: str) -> None:
        """Approve a creator their source vouched for; a staff rejection is never overturned."""
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE creator_candidates
                    SET review_status = 'approved', reviewed_at = NOW(), updated_at = NOW()
                    WHERE id = %s AND review_status = 'pending'
                    """,
                    (candidate_id,),
                )
                conn.commit()

    def seed_registry_counts(self, network: str) -> dict:
        """How much of the registry is on chain and paying creators on `network`."""
        with get_db_connection() as conn:
            with conn.cursor(cursor_factory=extras.RealDictCursor) as cur:
                cur.execute(
                    f"""
                    SELECT
                      (SELECT COUNT(*)::int FROM discovery_assets a WHERE {self._REUSABLE}) AS reusable,
                      (SELECT COUNT(*)::int FROM discovery_assets a
                         JOIN chain_media_assets m ON m.network = %s AND m.corpus_media_id = a.corpus_media_id
                         WHERE a.rights_class IS NOT NULL) AS on_chain,
                      (SELECT COUNT(*)::int FROM creator_candidates WHERE review_status = 'approved') AS approved_creators,
                      (SELECT COUNT(*)::int FROM creator_candidates c
                         JOIN username_beneficiaries b ON b.network = %s AND b.identity_hash = c.identity_hash
                         WHERE c.review_status = 'approved' AND b.provision_tx_digest IS NOT NULL) AS vaults
                    """,
                    (network, network),
                )
                return dict(cur.fetchone())

    def update_creator(
        self,
        candidate_id: str,
        *,
        review_status: str | None = None,
        display_name: str | None = None,
        tiktok_handle: str | None = None,
        aliases: list[str] | None = None,
    ) -> bool:
        sets, params = ["updated_at = NOW()"], []
        if review_status:
            sets += ["review_status = %s", "reviewed_at = NOW()"]
            params.append(review_status)
        if display_name is not None:
            sets.append("display_name = %s")
            params.append(display_name)
        if aliases is not None:
            sets.append("aliases = %s")
            params.append(json.dumps(aliases))
        if tiktok_handle is not None:
            sets.append("platform_handles = platform_handles || jsonb_build_object('tiktok', %s::text)")
            params.append(tiktok_handle)
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"UPDATE creator_candidates SET {', '.join(sets)} WHERE id = %s",
                    (*params, candidate_id),
                )
                updated = cur.rowcount > 0
                conn.commit()
                return updated

    def approved_creators_for_vaults(self, network: str, limit: int) -> list[dict]:
        """Approved creators with an X handle whose vault is not provisioned on `network` yet."""
        with get_db_connection() as conn:
            with conn.cursor(cursor_factory=extras.RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT id::text, primary_x_handle, identity_hash
                    FROM creator_candidates
                    WHERE review_status = 'approved'
                      AND primary_x_handle IS NOT NULL
                      AND identity_hash IS NOT NULL
                      AND NOT EXISTS (
                          SELECT 1 FROM username_beneficiaries b
                          WHERE b.network = %s
                            AND b.identity_hash = creator_candidates.identity_hash
                            AND b.provision_tx_digest IS NOT NULL
                      )
                    ORDER BY reviewed_at NULLS LAST, created_at
                    LIMIT %s
                    """,
                    (network, limit),
                )
                return [dict(r) for r in cur.fetchall()]
