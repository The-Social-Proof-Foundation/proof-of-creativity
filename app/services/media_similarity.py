"""Image and audio similarity entrypoints shared by REST + background upload pipeline."""

from __future__ import annotations

import asyncio
import os
from contextvars import ContextVar
from typing import List, Optional

import structlog

from app.discovery.context import EmbeddingContext, default_embedding_version
from app.db.discovery_repository import ProvenanceHitRepository
from app.services import image_hash
from app.services.embedding import image_embedding
from app.services.fingerprint import (
    AudioLandmarks,
    SoundMatch,
    confidence_level,
    copied_share,
    fingerprint_audio,
    match_landmarks,
)
from app.core.database import (
    insert_audio_landmarks,
    insert_embedding,
    insert_image_hashes,
    insert_similarity_match,
    search_embedding_with_timescale_ai,
    search_shared_landmarks,
    search_similar_image_hashes,
)
from app.models.media import ConfidenceLevel
from app.models.similarity import MatchType, MediaMatch
from app.services.poc_utils import similarity_float_to_u64_percent

logger = structlog.get_logger()

_active_embedding_context: ContextVar[Optional[EmbeddingContext]] = ContextVar(
    "active_embedding_context", default=None
)
_provenance_repo = ProvenanceHitRepository()


def set_active_embedding_context(ctx: Optional[EmbeddingContext]) -> None:
    _active_embedding_context.set(ctx)


def _active_context() -> EmbeddingContext:
    return _active_embedding_context.get() or EmbeddingContext()


def corpus_search_kwargs() -> dict:
    version = os.getenv("POC_ACTIVE_EMBEDDING_VERSION", os.getenv("DISCOVERY_ACTIVE_EMBEDDING_VERSION", default_embedding_version()))
    return {
        "corpus_scopes": ["platform", "discovered"],
        "active_embedding_version": version,
    }


def insert_kwargs_from_context() -> dict:
    return _insert_kwargs(_active_context())


def _corpus_search_kwargs() -> dict:
    return corpus_search_kwargs()


def _insert_kwargs(ctx: EmbeddingContext) -> dict:
    row = ctx.corpus_row_kwargs()
    return row


def _enrich_match_details(match_media_id: str, base: dict) -> dict:
    details = dict(base)
    provenance = _provenance_repo.get_embedding_provenance(match_media_id)
    if not provenance:
        return details
    meta = provenance.get("metadata") or {}
    details.update(
        {
            "corpus_scope": provenance.get("corpus_scope") or meta.get("corpus_scope", "platform"),
            "discovery_asset_id": provenance.get("discovery_asset_id") or meta.get("discovery_asset_id"),
            "identity_hash": meta.get("identity_hash"),
            "creator_x_handle": meta.get("creator_x_handle"),
            "creator_tiktok_handle": meta.get("creator_tiktok_handle"),
            "creator_candidate_id": meta.get("creator_candidate_id"),
            "creator_confidence": meta.get("creator_confidence"),
            "work_confidence": meta.get("work_confidence"),
            "visibility": meta.get("visibility", "platform"),
        }
    )
    return details


def _media_match_from_hit(
    match_media_id: str,
    similarity_score: float,
    match_type: MatchType,
    confidence: ConfidenceLevel,
    match_details: dict | None = None,
) -> MediaMatch:
    details = _enrich_match_details(match_media_id, match_details or {})
    return MediaMatch(
        media_id=match_media_id,
        similarity_score=float(similarity_score),
        similarity_score_percent=similarity_float_to_u64_percent(float(similarity_score)),
        match_type=match_type,
        confidence_level=confidence,
        match_details=details,
    )


async def detect_image_similarity(file_path: str, media_id: str) -> List[MediaMatch]:
    """Process image: perceptual hash + optional CLIP embedding search."""
    ctx = _active_context()
    search_kwargs = _corpus_search_kwargs()
    insert_kwargs = _insert_kwargs(ctx)
    metadata = ctx.provenance_metadata()
    try:
        logger.info("Processing image for similarity detection", media_id=media_id)
        image_hashes = image_hash.generate_image_hashes(file_path)
        hash_matches = search_similar_image_hashes(
            image_hashes, exclude_media_id=media_id, **search_kwargs
        )
        insert_image_hashes(media_id, image_hashes, **insert_kwargs)
        matches: List[MediaMatch] = []

        for hash_match in hash_matches:
            match_media_id = hash_match[0]
            stored_hashes = {
                "dhash": hash_match[1],
                "phash": hash_match[2],
                "ahash": hash_match[3],
                "dhash_16": hash_match[4],
                "phash_16": hash_match[5],
            }
            hash_similarity, hash_type = image_hash.calculate_hash_similarity(image_hashes, stored_hashes)
            if hash_similarity >= 0.99:
                confidence = ConfidenceLevel.HIGH
                details = _enrich_match_details(
                    match_media_id,
                    {
                        "hash_type": hash_type,
                        "match_category": "exact_duplicate",
                        "hash_similarity": hash_similarity,
                    },
                )
                insert_similarity_match(
                    query_media_id=media_id,
                    match_media_id=match_media_id,
                    match_type="perceptual_hash",
                    similarity_score=float(hash_similarity),
                    confidence_level=confidence.value,
                    match_details=details,
                )
                matches.append(
                    _media_match_from_hit(
                        match_media_id,
                        hash_similarity,
                        MatchType.PERCEPTUAL_HASH,
                        confidence,
                        details,
                    )
                )

        if not matches:
            logger.debug("No perceptual hash duplicates, checking CLIP", media_id=media_id)
            embedding_vector = image_embedding(file_path)
            duplicate_threshold = 0.98
            similar_threshold = 0.90
            duplicate_embeddings = search_embedding_with_timescale_ai(
                vector=embedding_vector,
                top_k=10,
                kind_filter="image",
                similarity_threshold=duplicate_threshold,
                **search_kwargs,
            )
            similar_embeddings = (
                search_embedding_with_timescale_ai(
                    vector=embedding_vector,
                    top_k=10,
                    kind_filter="image",
                    similarity_threshold=similar_threshold,
                    **search_kwargs,
                )
                if not duplicate_embeddings
                else []
            )
            insert_embedding(media_id, "image", embedding_vector, metadata, **insert_kwargs)
            all_embeddings = duplicate_embeddings + similar_embeddings
            for match in all_embeddings:
                match_media_id, kind, _metadata, _uploaded_at, similarity_score, _distance = match
                if match_media_id == media_id:
                    continue
                if similarity_score >= 0.99:
                    confidence = ConfidenceLevel.HIGH
                    match_category = "semantic_duplicate"
                elif similarity_score >= 0.98:
                    confidence = ConfidenceLevel.HIGH
                    match_category = "semantic_near_duplicate"
                elif similarity_score >= 0.95:
                    confidence = ConfidenceLevel.MEDIUM
                    match_category = "similar_content"
                elif similarity_score >= 0.90:
                    confidence = ConfidenceLevel.MEDIUM
                    match_category = "related_content"
                else:
                    confidence = ConfidenceLevel.LOW
                    match_category = "loosely_related"
                details = _enrich_match_details(
                    match_media_id,
                    {
                        "embedding_type": "clip",
                        "kind": kind,
                        "match_category": match_category,
                        "duplicate_threshold": duplicate_threshold,
                        "similar_threshold": similar_threshold,
                    },
                )
                insert_similarity_match(
                    query_media_id=media_id,
                    match_media_id=match_media_id,
                    match_type="embedding",
                    similarity_score=float(similarity_score),
                    confidence_level=confidence.value,
                    match_details=details,
                )
                matches.append(
                    _media_match_from_hit(
                        match_media_id,
                        similarity_score,
                        MatchType.EMBEDDING,
                        confidence,
                        details,
                    )
                )
        else:
            try:
                embedding_vector = image_embedding(file_path)
                insert_embedding(media_id, "image", embedding_vector, metadata, **insert_kwargs)
            except Exception as exc:
                logger.warning(
                    "CLIP embedding storage skipped after hash match",
                    media_id=media_id,
                    error=str(exc),
                )

        return matches

    except Exception as e:
        logger.error("Failed to detect image similarity", media_id=media_id, error=str(e))
        raise RuntimeError(f"Image similarity detection failed: {e}") from e


def recognise_sounds(landmarks: AudioLandmarks, media_id: str) -> List[SoundMatch]:
    """Known recordings playing in a track and when, then add the track to the corpus."""
    shared = search_shared_landmarks(
        landmarks,
        exclude_media_id=media_id,
        corpus_scopes=corpus_search_kwargs()["corpus_scopes"],
    )
    matches = match_landmarks(landmarks, shared)
    insert_audio_landmarks(media_id, landmarks, **insert_kwargs_from_context())
    for match in matches:
        insert_similarity_match(
            query_media_id=media_id,
            match_media_id=match.media_id,
            match_type="fingerprint",
            similarity_score=match.similarity,
            confidence_level=confidence_level(match.similarity).value,
            match_details=_sound_details(match),
        )
    return matches


def _sound_details(match: SoundMatch) -> dict:
    return {
        "start_seconds": match.start,
        "end_seconds": match.end,
        "source_start_seconds": match.source_start,
        "matching_hashes": match.votes,
    }


async def detect_audio_similarity(file_path: str, media_id: str) -> List[MediaMatch]:
    """Recordings an audio file copies, scored by how much of the file each one covers."""
    ctx = _active_context()
    try:
        landmarks = await asyncio.to_thread(fingerprint_audio, file_path)
        sounds = recognise_sounds(landmarks, media_id)
        metadata = ctx.provenance_metadata()
        if metadata.get("corpus_scope") == "discovered":
            from app.core.database import insert_provenance_metadata

            insert_provenance_metadata(media_id, "audio", metadata, **_insert_kwargs(ctx))
        by_media: dict[str, List[SoundMatch]] = {}
        for sound in sounds:
            by_media.setdefault(sound.media_id, []).append(sound)
        matches: List[MediaMatch] = []
        for match_media_id, stretches in by_media.items():
            score = copied_share(landmarks, stretches)
            matches.append(
                _media_match_from_hit(
                    match_media_id,
                    score,
                    MatchType.FINGERPRINT,
                    confidence_level(score),
                    _sound_details(stretches[0]),
                )
            )
        return matches
    except Exception as e:
        logger.error("Audio similarity failed", media_id=media_id, error=str(e))
        raise RuntimeError(f"Error processing audio: {e}") from e
