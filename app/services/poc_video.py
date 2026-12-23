"""Video modality similarity: frame embeddings + embedded audio fingerprints."""

from __future__ import annotations

from typing import List

from app.models.media import ConfidenceLevel
from app.models.similarity import MediaMatch, MatchType
from app.services.poc_media_ids import (
    corpus_parent_media_id,
    dedupe_media_matches_by_canonical_parent,
)
from app.services.poc_video_types import VideoSimilarityAnalysis
from app.services.video_processing import process_video
from app.services.media_similarity import (
    corpus_search_kwargs,
    insert_kwargs_from_context,
    recognise_sounds,
    _enrich_match_details,
    _media_match_from_hit,
)
from app.core.database import (
    insert_embedding,
    insert_similarity_match,
    search_embedding_with_timescale_ai,
)


def analyze_video_similarity(temp_file_path: str, query_media_id: str) -> VideoSimilarityAnalysis:
    """
    Compare the picture and the sound separately: `matches` holds videos that look the same, `sounds`
    the known recordings heard in this one. Shared music never makes the footage a copy.
    """
    frame_embeddings, landmarks = process_video(temp_file_path)
    matches: List[MediaMatch] = []

    search_kwargs = corpus_search_kwargs()
    insert_kwargs = insert_kwargs_from_context()

    for idx, frame_embedding in enumerate(frame_embeddings):
        similar_embeddings = search_embedding_with_timescale_ai(
            vector=frame_embedding,
            top_k=5,
            kind_filter="video_frame",
            similarity_threshold=0.7,
            **search_kwargs,
        )
        frame_media_id = f"{query_media_id}_frame_{idx}"
        insert_embedding(
            frame_media_id,
            "video_frame",
            frame_embedding,
            {"parent_media_id": query_media_id, "frame_index": idx},
            **insert_kwargs,
        )
        for match in similar_embeddings:
            match_media_id, kind, metadata, uploaded_at, similarity_score, distance = match
            if match_media_id.startswith(query_media_id):
                continue
            sim = float(similarity_score)
            confidence: ConfidenceLevel
            if sim > 0.9:
                confidence = ConfidenceLevel.HIGH
            elif sim > 0.7:
                confidence = ConfidenceLevel.MEDIUM
            else:
                confidence = ConfidenceLevel.LOW
            details = _enrich_match_details(
                match_media_id,
                {"embedding_type": "clip", "kind": kind, "frame_index": idx},
            )
            insert_similarity_match(
                query_media_id=query_media_id,
                match_media_id=match_media_id,
                match_type="embedding",
                similarity_score=sim,
                confidence_level=confidence.value,
                match_details=details,
            )
            meta_dict = metadata if isinstance(metadata, dict) else None
            matches.append(
                _media_match_from_hit(
                    corpus_parent_media_id(match_media_id, meta_dict),
                    sim,
                    MatchType.EMBEDDING,
                    confidence,
                    details,
                )
            )

    sounds = recognise_sounds(landmarks, query_media_id) if landmarks else []

    visual_matches = dedupe_media_matches_by_canonical_parent(matches)
    best_visual = max(visual_matches, key=lambda m: m.similarity_score, default=None)
    best_sound = max(sounds, key=lambda m: m.similarity, default=None)

    return VideoSimilarityAnalysis(
        matches=visual_matches,
        max_visual_similarity=best_visual.similarity_score if best_visual else 0.0,
        best_visual_match_media_id=best_visual.media_id if best_visual else None,
        audio_fingerprint_match=best_sound is not None,
        embedded_audio_similarity=best_sound.similarity if best_sound else 0.0,
        best_audio_match_media_id=best_sound.media_id if best_sound else None,
        sounds=sounds,
    )
