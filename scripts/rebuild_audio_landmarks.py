#!/usr/bin/env python3
"""Fingerprint the audio of registered media that has no landmarks yet. Safe to run again."""

from __future__ import annotations

import asyncio
import os
import sys

from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _pending() -> list[tuple]:
    from app.core.database import get_db_connection

    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT a.asset_id, a.media_type, a.corpus_media_id, a.content_commitment, a.request_id,
                       (SELECT l.media_url FROM media_post_links l
                         WHERE l.network = a.network AND l.media_id = a.corpus_media_id
                         ORDER BY l.created_at LIMIT 1)
                FROM chain_media_assets a
                WHERE a.media_type IN (2, 3)
                  AND a.corpus_media_id IS NOT NULL
                  AND NOT EXISTS (SELECT 1 FROM audio_landmarks m WHERE m.media_id = a.corpus_media_id)
                ORDER BY a.registered_at
                """
            )
            return cur.fetchall()


async def main() -> None:
    from app.core.database import insert_audio_landmarks
    from app.services.fingerprint import fingerprint_audio
    from app.services.poc_utils import MEDIA_TYPE_AUDIO
    from app.services.source_access import fetch_audio_source

    done = silent = failed = 0
    for asset_id, media_type, media_id, commitment, request_id, url in _pending():
        try:
            if media_type == MEDIA_TYPE_AUDIO:
                access = await fetch_audio_source(
                    content_commitment=f"0x{str(commitment).removeprefix('0x')}",
                    resolution_request_id=str(request_id),
                )
                url = access.get("sourceUrl")
            if not url:
                raise ValueError("no source URL recorded")
            landmarks = await asyncio.to_thread(fingerprint_audio, str(url))
            insert_audio_landmarks(media_id, landmarks)
        except Exception as exc:
            failed += 1
            print(f"failed  {asset_id}: {exc}")
            continue
        if len(landmarks):
            done += 1
            print(f"added   {asset_id}: {len(landmarks)} landmarks")
        else:
            silent += 1
            print(f"skipped {asset_id}: no recognisable sound")
    print(f"{done} added, {silent} without sound, {failed} failed")


if __name__ == "__main__":
    asyncio.run(main())
