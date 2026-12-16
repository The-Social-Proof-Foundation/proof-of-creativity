import os
import psycopg2
import structlog
from typing import List, Any, Dict, Optional, Tuple
from psycopg2 import extras
from psycopg2.pool import ThreadedConnectionPool
from contextlib import contextmanager
import uuid
from datetime import datetime, timedelta

logger = structlog.get_logger()

# Redis cache for performance optimization
def get_redis_cache():
    """Lazy import to avoid circular dependencies"""
    try:
        from app.core.redis_client import get_redis
        return get_redis()
    except Exception as e:
        logger.warning("Could not import Redis cache", error=str(e))
        return None

# Database configuration - works with regular PostgreSQL + pgvector
def get_database_url():
    """Get database URL and fix Railway's postgres:// format for SQLAlchemy 2.0"""
    url = os.getenv("DATABASE_URL") or os.getenv("TIMESCALE_DB_DSN") or os.getenv("DB_DSN") or \
          "postgresql://user:password@localhost:5432/proof_of_creativity"
    
    # Fix Railway/Heroku format (postgres:// → postgresql://)
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql://", 1)
    
    return url

DB_DSN = get_database_url()

# Connection pool configuration
MIN_CONNECTIONS = 1
MAX_CONNECTIONS = 20

# Global connection pool
_connection_pool = None

def initialize_connection_pool():
    """Initialize the PostgreSQL database connection pool."""
    global _connection_pool
    if _connection_pool is None:
        try:
            # Threaded: the sync and oracle workers can run on their own threads in the API process.
            _connection_pool = ThreadedConnectionPool(
                MIN_CONNECTIONS, 
                MAX_CONNECTIONS, 
                DB_DSN
            )
            logger.info("PostgreSQL connection pool initialized", 
                       min_connections=MIN_CONNECTIONS, 
                       max_connections=MAX_CONNECTIONS)
            
            # Test vector extension
            with get_db_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT extname FROM pg_extension WHERE extname = 'vector';")
                    result = cur.fetchone()
                    if result:
                        logger.info("Vector extension confirmed available")
                    else:
                        logger.warning("Vector extension not found - ensure pgvector is installed")
                        
        except Exception as e:
            logger.error("Failed to initialize PostgreSQL connection pool", error=str(e))
            raise

@contextmanager
def get_db_connection():
    """Context manager for PostgreSQL database connections with automatic cleanup."""
    if _connection_pool is None:
        initialize_connection_pool()
    
    conn = None
    try:
        conn = _connection_pool.getconn()
        try:
            from pgvector.psycopg2 import register_vector

            register_vector(conn)
        except Exception:
            pass
        yield conn
    except Exception as e:
        if conn:
            conn.rollback()
        logger.error("Database operation failed", error=str(e))
        raise
    finally:
        if conn:
            _connection_pool.putconn(conn)

def get_conn():
    """Legacy function for backward compatibility."""
    return psycopg2.connect(DB_DSN)

# Embedding management with pgvector
def _corpus_filter_clause(
    corpus_scopes: Optional[List[str]] = None,
    active_embedding_version: Optional[str] = None,
) -> tuple[str, list]:
    clause = ""
    params: list = []
    if corpus_scopes:
        clause += " AND corpus_scope = ANY(%s)"
        params.append(corpus_scopes)
    if active_embedding_version:
        clause += " AND (embedding_version IS NULL OR embedding_version = %s)"
        params.append(active_embedding_version)
    return clause, params


def insert_embedding(
    media_id: str,
    kind: str,
    embedding: List[float],
    metadata: Dict[str, Any],
    *,
    corpus_scope: str = "platform",
    discovery_asset_id: Optional[str] = None,
    embedding_model: Optional[str] = None,
    embedding_version: Optional[str] = None,
    embedding_dimension: Optional[int] = None,
    embedding_created_at=None,
):
    """Insert a new embedding with vector indexing."""
    from datetime import datetime, timezone

    created_at = embedding_created_at or datetime.now(timezone.utc)
    sql = """
    INSERT INTO media_embeddings (
        id, media_id, kind, embedding, metadata,
        corpus_scope, discovery_asset_id, embedding_model, embedding_version,
        embedding_dimension, embedding_created_at
    )
    VALUES (gen_random_uuid(), %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql,
                    (
                        media_id,
                        kind,
                        embedding,
                        extras.Json(metadata),
                        corpus_scope,
                        discovery_asset_id,
                        embedding_model,
                        embedding_version,
                        embedding_dimension or len(embedding),
                        created_at,
                    ),
                )
                conn.commit()
        
        logger.debug("Embedding inserted successfully", 
                    media_id=media_id, kind=kind, embedding_dim=len(embedding),
                    corpus_scope=corpus_scope)
                    
    except Exception as e:
        logger.error("Failed to insert embedding", 
                    media_id=media_id, kind=kind, error=str(e))
        raise

def insert_provenance_metadata(
    media_id: str,
    kind: str,
    metadata: Dict[str, Any],
    *,
    corpus_scope: str = "platform",
    discovery_asset_id: Optional[str] = None,
    embedding_model: Optional[str] = None,
    embedding_version: Optional[str] = None,
    embedding_dimension: Optional[int] = None,
    embedding_created_at=None,
):
    """Store discovery provenance metadata without a searchable embedding vector."""
    from datetime import datetime, timezone

    dim = embedding_dimension or int(os.getenv("EMBEDDING_DIMENSION", "512"))
    zero_vector = [0.0] * dim
    insert_embedding(
        media_id,
        kind,
        zero_vector,
        metadata,
        corpus_scope=corpus_scope,
        discovery_asset_id=discovery_asset_id,
        embedding_model=embedding_model,
        embedding_version=embedding_version,
        embedding_dimension=dim,
        embedding_created_at=embedding_created_at,
    )

def search_embedding_with_timescale_ai(
    vector: List[float], 
    top_k: int = 5, 
    kind_filter: Optional[str] = None,
    time_filter_hours: Optional[int] = None,
    similarity_threshold: float = 0.7,
    corpus_scopes: Optional[List[str]] = None,
    active_embedding_version: Optional[str] = None,
) -> List[Tuple]:
    """
    Vector similarity search using PostgreSQL + pgvector.
    
    Args:
        vector: Query embedding vector
        top_k: Number of results to return
        kind_filter: Filter by media kind (image, video_frame, etc.)
        time_filter_hours: Only search within last N hours
        similarity_threshold: Minimum similarity score
    """
    # Build advanced query with time-series filtering
    base_sql = """
    SELECT 
        media_id, 
        kind, 
        metadata, 
        uploaded_at,
        1 - (embedding <=> %s::vector) AS similarity_score,
        embedding <=> %s::vector AS distance
    FROM media_embeddings
    WHERE 1 = 1
    """
    
    params = [vector, vector]
    
    # Add filters
    if kind_filter:
        base_sql += " AND kind = %s"
        params.append(kind_filter)
    
    corpus_clause, corpus_params = _corpus_filter_clause(corpus_scopes, active_embedding_version)
    base_sql += corpus_clause
    params.extend(corpus_params)
    
    if time_filter_hours:
        base_sql += " AND uploaded_at > NOW() - INTERVAL '%s hours'"
        params.append(time_filter_hours)
    
    # Add similarity threshold
    base_sql += " AND (1 - (embedding <=> %s::vector)) >= %s"
    params.extend([vector, similarity_threshold])
    
    # Order by similarity (distance) and limit results
    base_sql += " ORDER BY embedding <=> %s::vector LIMIT %s"
    params.extend([vector, top_k])
    
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(base_sql, params)
                results = cur.fetchall()
        
        logger.debug("Advanced embedding search completed", 
                    results_count=len(results), 
                    top_k=top_k, 
                    kind_filter=kind_filter,
                    time_filter_hours=time_filter_hours,
                    similarity_threshold=similarity_threshold)
        return results
        
    except Exception as e:
        logger.error("Failed to search embeddings with pgvector", 
                    top_k=top_k, error=str(e))
        raise

def search_embedding(vector: List[float], top_k: int = 5, kind_filter: Optional[str] = None) -> List[Tuple]:
    """Legacy search function for backward compatibility."""
    results = search_embedding_with_timescale_ai(
        vector=vector,
        top_k=top_k,
        kind_filter=kind_filter,
        similarity_threshold=0.0  # No threshold for legacy compatibility
    )
    # Convert to legacy format (media_id, kind, metadata, distance)
    return [(r[0], r[1], r[2], r[5]) for r in results]

def get_embedding_by_media_id(media_id: str) -> Optional[Tuple]:
    """Get embedding for a specific media ID."""
    sql = "SELECT media_id, kind, embedding, metadata FROM media_embeddings WHERE media_id = %s"
    
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (media_id,))
                result = cur.fetchone()
        
        return result
        
    except Exception as e:
        logger.error("Failed to get embedding", media_id=media_id, error=str(e))
        raise

# Audio fingerprint management functions
def insert_fingerprint(
    fp_hash: str,
    media_id: str,
    offset_seconds: float,
    fingerprint_data: Optional[bytes] = None,
    *,
    corpus_scope: str = "platform",
    discovery_asset_id: Optional[str] = None,
    embedding_model: Optional[str] = None,
    embedding_version: Optional[str] = None,
    embedding_dimension: Optional[int] = None,
    embedding_created_at=None,
):
    """Insert audio fingerprint; fingerprint_data is optional pickled constellation hashes (see fingerprint_audio_with_blob)."""
    from datetime import datetime, timezone
    from app.services.fingerprint import normalize_audio_fp_hash

    fp_hash = normalize_audio_fp_hash(fp_hash)
    blob_octets = len(fingerprint_data) if fingerprint_data else 0
    created_at = embedding_created_at or datetime.now(timezone.utc)
    sql = """
    INSERT INTO audio_fingerprints (
        id, fp_hash, media_id, offset_seconds, fingerprint_data,
        corpus_scope, discovery_asset_id, embedding_model, embedding_version,
        embedding_dimension, embedding_created_at
    )
    VALUES (gen_random_uuid(), %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql,
                    (
                        fp_hash,
                        media_id,
                        offset_seconds,
                        fingerprint_data,
                        corpus_scope,
                        discovery_asset_id,
                        embedding_model,
                        embedding_version,
                        embedding_dimension,
                        created_at,
                    ),
                )
                conn.commit()

        logger.debug(
            "Fingerprint inserted successfully",
            fp_hash=fp_hash,
            fp_hash_len=len(fp_hash),
            media_id=media_id,
            offset=offset_seconds,
            fingerprint_data_octets=blob_octets,
        )

    except Exception as e:
        logger.error("Failed to insert fingerprint",
                    fp_hash=fp_hash, media_id=media_id, error=str(e))
        raise

def search_fingerprint_rows(
    fp_hash: str,
    *,
    corpus_scopes: Optional[List[str]] = None,
    active_embedding_version: Optional[str] = None,
) -> List[Tuple[str, float, Optional[bytes]]]:
    """
    Corpus candidates for audio similarity: latest row per media_id (handles retries).
    Includes fingerprint_data for README step 5 (constellation verification).
    PostgreSQL only — Redis is not authoritative for similarity.
    """
    from app.services.fingerprint import normalize_audio_fp_hash

    fp_hash = normalize_audio_fp_hash(fp_hash)
    sql = """
    SELECT DISTINCT ON (media_id) media_id, offset_seconds, fingerprint_data
    FROM audio_fingerprints
    WHERE fp_hash = %s
    """
    params: list = [fp_hash]
    corpus_clause, corpus_params = _corpus_filter_clause(corpus_scopes, active_embedding_version)
    sql += corpus_clause
    params.extend(corpus_params)
    sql += """
    ORDER BY media_id, created_at DESC
    """
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                results = cur.fetchall()
        logger.debug(
            "Fingerprint candidate rows loaded",
            fp_hash=fp_hash,
            candidates=len(results),
        )
        return results
    except Exception as e:
        logger.error("Failed to search fingerprint rows", fp_hash=fp_hash, error=str(e))
        raise


def search_fingerprint(fp_hash: str) -> List[Tuple]:
    """Return (media_id, offset_seconds) for callers that do not need blobs."""
    rows = search_fingerprint_rows(fp_hash)
    return [(mid, off) for mid, off, _blob in rows]

# Image perceptual hash management functions
def insert_image_hashes(
    media_id: str,
    hashes: dict,
    *,
    corpus_scope: str = "platform",
    discovery_asset_id: Optional[str] = None,
    embedding_model: Optional[str] = None,
    embedding_version: Optional[str] = None,
    embedding_dimension: Optional[int] = None,
    embedding_created_at=None,
) -> None:
    """Insert image perceptual hashes into database (delete-then-insert; works without UNIQUE)."""
    from datetime import datetime, timezone

    created_at = embedding_created_at or datetime.now(timezone.utc)
    sql_insert = """
    INSERT INTO image_hashes (
        id, media_id, dhash, phash, ahash, dhash_16, phash_16,
        corpus_scope, discovery_asset_id, embedding_model, embedding_version,
        embedding_dimension, embedding_created_at
    )
    VALUES (gen_random_uuid(), %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM image_hashes WHERE media_id = %s", (media_id,))
                cur.execute(
                    sql_insert,
                    (
                        media_id,
                        hashes.get("dhash"),
                        hashes.get("phash"),
                        hashes.get("ahash"),
                        hashes.get("dhash_16"),
                        hashes.get("phash_16"),
                        corpus_scope,
                        discovery_asset_id,
                        embedding_model,
                        embedding_version,
                        embedding_dimension,
                        created_at,
                    ),
                )
                conn.commit()

        logger.debug("Image hashes inserted", media_id=media_id, hash_types=list(hashes.keys()))

    except Exception as e:
        logger.error("Failed to insert image hashes", media_id=media_id, error=str(e))
        raise

def search_similar_image_hashes(
    hashes: dict,
    exclude_media_id: Optional[str] = None,
    *,
    corpus_scopes: Optional[List[str]] = None,
    active_embedding_version: Optional[str] = None,
) -> List[Tuple]:
    """Search for similar image hashes in database."""
    # Search for exact matches first (fastest)
    sql = """
    SELECT media_id, dhash, phash, ahash, dhash_16, phash_16, created_at
    FROM image_hashes 
    WHERE (dhash = %s OR phash = %s OR ahash = %s OR dhash_16 = %s OR phash_16 = %s)
    """
    params = [
        hashes.get('dhash'),
        hashes.get('phash'),
        hashes.get('ahash'),
        hashes.get('dhash_16'),
        hashes.get('phash_16')
    ]
    
    if exclude_media_id:
        sql += " AND media_id != %s"
        params.append(exclude_media_id)

    corpus_clause, corpus_params = _corpus_filter_clause(corpus_scopes, active_embedding_version)
    sql += corpus_clause
    params.extend(corpus_params)
    
    sql += " ORDER BY created_at DESC"
    
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                results = cur.fetchall()
        
        logger.debug("Image hash search completed", 
                    results_count=len(results),
                    hash_types=list(hashes.keys()))
        return results
        
    except Exception as e:
        logger.error("Failed to search image hashes", error=str(e))
        raise

def get_image_hashes(media_id: str) -> Optional[Dict]:
    """Get stored image hashes for a media file."""
    sql = """
    SELECT media_id, dhash, phash, ahash, dhash_16, phash_16, created_at, updated_at
    FROM image_hashes 
    WHERE media_id = %s
    """
    
    try:
        with get_db_connection() as conn:
            with conn.cursor(cursor_factory=extras.RealDictCursor) as cur:
                cur.execute(sql, (media_id,))
                result = cur.fetchone()
        
        return dict(result) if result else None
        
    except Exception as e:
        logger.error("Failed to get image hashes", media_id=media_id, error=str(e))
        raise

# Media file management functions
def insert_media_file(
    media_id: str,
    filename: str,
    original_filename: str,
    content_type: str,
    file_size: int,
    file_hash: str,
    status: str = "processing",
    creator_address: Optional[str] = None,
):
    """Insert a new media file record with Redis caching for deduplication."""
    sql = """
    INSERT INTO media_files (
        media_id, filename, original_filename, content_type, file_size, 
        file_hash, creator_address, status
    )
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
    """
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql,
                    (
                        media_id,
                        filename,
                        original_filename,
                        content_type,
                        file_size,
                        file_hash,
                        creator_address,
                        status,
                    ),
                )
                conn.commit()

        
        # Cache file hash for fast deduplication
        redis_cache = get_redis_cache()
        if redis_cache:
            redis_cache.cache_file_hash(file_hash, media_id)
        
        logger.info("Media file record inserted", 
                   media_id=media_id, filename=filename, file_size=file_size)
                   
    except Exception as e:
        logger.error(
            "Failed to insert media file record",
            media_id=media_id,
            filename=filename,
            error=str(e),
        )
        raise


def lookup_mysocial_creator_for_media_ids(media_ids: List[str]) -> Optional[str]:
    """
    Return first non-empty creator_address among catalog rows.

    Enables mapping matched media_id → on-chain attribution address once rows are labeled.
    Video frame ids (suffix \"_frame_<n>\") are expanded to their parent media_id so
    creator_address stored on the parent row resolves correctly.
    """
    from app.services.poc_media_ids import expand_media_ids_for_creator_lookup

    ids = expand_media_ids_for_creator_lookup(media_ids)
    if not ids:
        return None
    try:
        placeholders = ",".join(["%s"] * len(ids))
        sql = f"""
            SELECT creator_address FROM media_files
            WHERE media_id IN ({placeholders})
              AND creator_address IS NOT NULL
              AND TRIM(creator_address) <> ''
            LIMIT 1
        """
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, tuple(ids))
                row = cur.fetchone()
                if row and row[0]:
                    return str(row[0]).strip()
    except Exception as e:
        logger.warning(
            "lookup_mysocial_creator_for_media_ids failed",
            error=str(e),
            media_sample=ids[:3],
        )
    return None


def update_media_file_status(

    media_id: str, 
    status: str, 
    storage_uri: Optional[str] = None,
    streaming_uri: Optional[str] = None,
    processing_results: Optional[Dict] = None
):
    """Update media file status and related information with normalized columns."""
    # Extract key fields from processing_results for dedicated columns
    matches_found = processing_results.get('matches_found', 0) if processing_results else 0
    processing_time_ms = processing_results.get('processing_time_ms', 0.0) if processing_results else 0.0
    media_type = processing_results.get('media_type') if processing_results else None
    
    sql = """
    UPDATE media_files 
    SET status = %s, storage_uri = COALESCE(%s, storage_uri), 
        streaming_uri = COALESCE(%s, streaming_uri),
        processing_results = COALESCE(%s, processing_results),
        matches_found = %s, processing_time_ms = %s, media_type = %s,
        updated_at = NOW()
    WHERE media_id = %s
    """
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (
                    status, 
                    storage_uri,
                    streaming_uri,
                    extras.Json(processing_results) if processing_results else None,
                    matches_found, processing_time_ms, media_type,
                    media_id
                ))
                conn.commit()
        
        logger.debug("Media file status updated with normalized data", 
                    media_id=media_id, status=status, storage_uri=storage_uri,
                    streaming_uri=streaming_uri, matches_found=matches_found, media_type=media_type)
                    
    except Exception as e:
        logger.error("Failed to update media file status", 
                    media_id=media_id, status=status, error=str(e))
        raise

def get_media_file(media_id: str) -> Optional[Dict]:
    """Get media file information by ID."""
    sql = """
    SELECT media_id, filename, original_filename, content_type, file_size,
           storage_uri, file_hash, status, processing_results, created_at, updated_at
    FROM media_files 
    WHERE media_id = %s
    """
    try:
        with get_db_connection() as conn:
            with conn.cursor(cursor_factory=extras.RealDictCursor) as cur:
                cur.execute(sql, (media_id,))
                result = cur.fetchone()
        
        return dict(result) if result else None
        
    except Exception as e:
        logger.error("Failed to get media file", media_id=media_id, error=str(e))
        raise

def find_duplicate_files(file_hash: str, exclude_media_id: Optional[str] = None) -> List[Dict]:
    """Find duplicate files by hash."""
    sql = """
    SELECT media_id, filename, content_type, file_size, created_at
    FROM media_files 
    WHERE file_hash = %s
    """
    params = [file_hash]
    
    if exclude_media_id:
        sql += " AND media_id != %s"
        params.append(exclude_media_id)
    
    sql += " ORDER BY created_at"
    
    try:
        with get_db_connection() as conn:
            with conn.cursor(cursor_factory=extras.RealDictCursor) as cur:
                cur.execute(sql, params)
                results = cur.fetchall()
        
        return [dict(row) for row in results]
        
    except Exception as e:
        logger.error("Failed to find duplicate files", file_hash=file_hash, error=str(e))
        raise

# Similarity match management functions
def insert_similarity_match(
    query_media_id: str,
    match_media_id: str,
    match_type: str,
    similarity_score: float,
    confidence_level: str = "medium",
    match_details: Optional[Dict] = None
):
    """Insert a similarity match record with normalized columns."""
    # Extract key fields from match_details for dedicated columns
    match_category = match_details.get('match_category') if match_details else None
    embedding_type = match_details.get('embedding_type') if match_details else None
    fingerprint_hash = match_details.get('fingerprint_hash') if match_details else None
    offset_seconds = match_details.get('offset') if match_details else None
    
    sql = """
    INSERT INTO similarity_matches (
        id, query_media_id, match_media_id, match_type, 
        similarity_score, confidence_level, match_details,
        match_category, embedding_type, fingerprint_hash, offset_seconds
    )
    VALUES (gen_random_uuid(), %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (
                    query_media_id, match_media_id, match_type,
                    similarity_score, confidence_level, 
                    extras.Json(match_details) if match_details else None,
                    match_category, embedding_type, fingerprint_hash, offset_seconds
                ))
                conn.commit()
        
        logger.debug("Similarity match inserted with normalized data", 
                    query_media_id=query_media_id, match_media_id=match_media_id,
                    similarity_score=similarity_score, match_category=match_category,
                    embedding_type=embedding_type)
                    
    except Exception as e:
        logger.error("Failed to insert similarity match", 
                    query_media_id=query_media_id, match_media_id=match_media_id, error=str(e))
        raise

def get_similarity_matches(
    media_id: str, 
    limit: int = 10,
    min_score: float = 0.0,
    match_type_filter: Optional[str] = None
) -> List[Dict]:
    """Get similarity matches for a media file."""
    sql = """
    SELECT sm.match_media_id, sm.match_type, sm.similarity_score, 
           sm.confidence_level, sm.match_details, sm.created_at,
           mf.filename, mf.content_type, mf.storage_uri
    FROM similarity_matches sm
    LEFT JOIN media_files mf ON sm.match_media_id = mf.media_id
    WHERE sm.query_media_id = %s AND sm.similarity_score >= %s
    """
    params = [media_id, min_score]
    
    if match_type_filter:
        sql += " AND sm.match_type = %s"
        params.append(match_type_filter)
    
    sql += " ORDER BY sm.similarity_score DESC LIMIT %s"
    params.append(limit)
    
    try:
        with get_db_connection() as conn:
            with conn.cursor(cursor_factory=extras.RealDictCursor) as cur:
                cur.execute(sql, params)
                results = cur.fetchall()
        
        return [dict(row) for row in results]
        
    except Exception as e:
        logger.error("Failed to get similarity matches", 
                    media_id=media_id, error=str(e))
        raise

# Blockchain attribution functions
def insert_attribution_record(
    media_id: str,
    attribution_type: str = "original",
    tx_hash: Optional[str] = None,
    wallet_address: Optional[str] = None,
    proof_data: Optional[Dict] = None
):
    """Insert a blockchain attribution record with normalized columns."""
    # Extract key fields from proof_data for dedicated columns
    file_hash = proof_data.get('file_hash') if proof_data else None
    media_type = proof_data.get('media_type') if proof_data else None
    matches_found = proof_data.get('matches_found', 0) if proof_data else 0
    high_confidence_matches = proof_data.get('high_confidence_matches', 0) if proof_data else 0
    max_similarity_score = proof_data.get('max_similarity_score', 0.0) if proof_data else 0.0
    processing_time_ms = proof_data.get('processing_time_ms', 0.0) if proof_data else 0.0

    sql = """
    INSERT INTO attribution_records (
        id, media_id, tx_hash, wallet_address, 
        attribution_type, proof_data,
        file_hash, media_type, matches_found, high_confidence_matches,
        max_similarity_score, processing_time_ms
    )
    VALUES (gen_random_uuid(), %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (
                    media_id, tx_hash, wallet_address,
                    attribution_type, extras.Json(proof_data) if proof_data else None,
                    file_hash, media_type, matches_found, high_confidence_matches,
                    max_similarity_score, processing_time_ms
                ))
                conn.commit()
        
        logger.info("Attribution record inserted with normalized data", 
                   media_id=media_id, attribution_type=attribution_type,
                   matches_found=matches_found, media_type=media_type)
                   
    except Exception as e:
        logger.error("Failed to insert attribution record", 
                    media_id=media_id, error=str(e))
        raise

def get_attribution_records(media_id: str) -> List[Dict]:
    """Get attribution records for a media file."""
    sql = """
    SELECT tx_hash, wallet_address, attribution_type, 
           proof_data, created_at
    FROM attribution_records 
    WHERE media_id = %s
    ORDER BY created_at DESC
    """
    try:
        with get_db_connection() as conn:
            with conn.cursor(cursor_factory=extras.RealDictCursor) as cur:
                cur.execute(sql, (media_id,))
                results = cur.fetchall()
        
        return [dict(row) for row in results]
        
    except Exception as e:
        logger.error("Failed to get attribution records", 
                    media_id=media_id, error=str(e))
        raise

# PostgreSQL + pgvector specific functions
def create_vector_index_if_not_exists():
    """Create vector index for optimal similarity search performance."""
    sql = """
    CREATE INDEX IF NOT EXISTS idx_media_embeddings_vector_hnsw 
    ON media_embeddings USING hnsw (embedding vector_cosine_ops) 
    WITH (m = 16, ef_construction = 64);
    """
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql)
                conn.commit()
        
        logger.info("Vector HNSW index ensured")
        
    except Exception as e:
        logger.error("Failed to create vector index", error=str(e))
        raise

def get_vector_index_stats() -> Dict:
    """Get statistics about vector index performance."""
    sql = """
    SELECT 
        schemaname,
        tablename,
        indexname,
        idx_scan,
        idx_tup_read,
        idx_tup_fetch
    FROM pg_stat_user_indexes 
    WHERE indexname LIKE '%vector%';
    """
    try:
        with get_db_connection() as conn:
            with conn.cursor(cursor_factory=extras.RealDictCursor) as cur:
                cur.execute(sql)
                results = cur.fetchall()
        
        return [dict(row) for row in results]
        
    except Exception as e:
        logger.error("Failed to get vector index stats", error=str(e))
        return []

# Database utility functions
def check_database_connection() -> bool:
    """Check if PostgreSQL database connection is working."""
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                result = cur.fetchone()
        
        logger.info("PostgreSQL database connection check successful")
        return result[0] == 1
        
    except Exception as e:
        logger.error("PostgreSQL database connection check failed", error=str(e))
        return False

def get_database_stats() -> Dict:
    """Get comprehensive database statistics."""
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                # Get table counts
                cur.execute("""
                    SELECT 
                        (SELECT COUNT(*) FROM media_embeddings) as embeddings_count,
                        (SELECT COUNT(*) FROM audio_fingerprints) as fingerprints_count,
                        (SELECT COUNT(*) FROM media_files) as media_files_count,
                        (SELECT COUNT(*) FROM similarity_matches) as matches_count,
                        (SELECT COUNT(*) FROM attribution_records) as attribution_count,
                        (SELECT version()) as postgres_version,
                        (SELECT extversion FROM pg_extension WHERE extname = 'vector') as vector_version
                """)
                
                result = cur.fetchone()
                
                return {
                    "embeddings_count": result[0],
                    "fingerprints_count": result[1],
                    "media_files_count": result[2],
                    "similarity_matches_count": result[3],
                    "attribution_records_count": result[4],
                    "postgres_version": result[5],
                    "vector_extension_version": result[6],
                    "connection_pool_size": len(_connection_pool._pool) if _connection_pool else 0,
                    "database_type": "postgresql"
                }
                
    except Exception as e:
        logger.error("Failed to get database stats", error=str(e))
        return {"error": str(e)}

def cleanup_old_records(days_old: int = 30) -> Dict:
    """Clean up old temporary records (for maintenance)."""
    try:
        cutoff_date = datetime.now() - timedelta(days=days_old)
        
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                # Clean up failed media files
                cur.execute("""
                    DELETE FROM media_files 
                    WHERE status = 'failed' AND created_at < %s
                """, (cutoff_date,))
                failed_files_deleted = cur.rowcount
                
                # Clean up orphaned embeddings (no corresponding media file)
                cur.execute("""
                    DELETE FROM media_embeddings 
                    WHERE NOT EXISTS (
                        SELECT 1 FROM media_files 
                        WHERE media_files.media_id = media_embeddings.media_id
                    ) AND created_at < %s
                """, (cutoff_date,))
                orphaned_embeddings_deleted = cur.rowcount
                
                conn.commit()
        
        result = {
            "failed_files_deleted": failed_files_deleted,
            "orphaned_embeddings_deleted": orphaned_embeddings_deleted,
            "cutoff_date": cutoff_date.isoformat()
        }
        
        logger.info("Database cleanup completed", **result)
        return result
        
    except Exception as e:
        logger.error("Database cleanup failed", error=str(e))
        raise

# Connection pool and indexes are initialized in app startup (after migrations run)
# See app/main.py lifespan function 