"""Songs and sounds heard in a video become their own entries on the post."""

from __future__ import annotations


import pytest

from app.chain.move_address import bytes_to_move_hex
from app.services.fingerprint import SoundMatch
from app.services.media_asset_submission import required_rights_for_usage
from app.services.myso_client import _normalize_object_id as norm
from app.services.post_enforcement_submission import audio_edit_recipe_commitment
from app.services.sound_credit import credit_sounds
from tests.unit.test_post_first_ptb import (
    ARG_ASSET_IDS,
    ARG_BENEFICIARIES,
    ARG_SHARE_BPS,
    ARG_USAGE_CLASSES,
    ORIGINAL,
    OTHER,
    OWNER,
    RECIPE,
    SOUNDTRACK,
    VIDEO,
    _analysis,
    _job,
    _run,
    make_worker,
    poc_env,  # noqa: F401
)

SONG = "0x7001"


def heard(media_id: str, start: float = 3.3, end: float = 23.7, votes: int = 200, similarity: float = 1.0):
    return SoundMatch(media_id, start, end, votes, similarity, 0.0)


def row(asset_id: str, corpus: str, media_type: int = 3, creators=(OTHER,), at: str = "2026-01-01", grants=()):
    return {
        "asset_id": asset_id,
        "corpus_media_id": corpus,
        "media_type": media_type,
        "creators": list(creators),
        "registered_at": at,
        "rights_json": {"usage_grants": list(grants)},
    }


def soundtrack_grant(bps: int = 0) -> dict:
    return {
        "usage_class": 5,
        "granted_rights": required_rights_for_usage(5),
        "derivatives_permitted": True,
        "compensation_type": 2 if bps else 0,
        "compensation_bps": bps,
    }


def credit(sounds, rows, **kwargs):
    by_corpus = {r["corpus_media_id"]: r for r in rows}
    out = credit_sounds(sounds, find_asset=by_corpus.get, threshold=95, submitter=OWNER, **kwargs)
    return [(s["asset_id"], s["sections"]) for s in out]


def test_songs_at_different_times_are_credited_separately():
    rows = [row("a", "ca"), row("b", "cb")]
    sounds = [heard("ca", 0, 8), heard("cb", 12, 20), heard("ca", 25, 30)]
    assert credit(sounds, rows) == [("a", [[0, 8], [25, 30]]), ("b", [[12, 20]])]


def test_song_beats_an_earlier_video_using_it():
    rows = [row("video", "cv", media_type=2, at="2020-01-01"), row("song", "cs")]
    assert credit([heard("cv", votes=400), heard("cs", votes=150)], rows) == [("song", [[3.3, 23.7]])]


def test_earliest_video_owns_an_unregistered_sound():
    rows = [
        row("second", "c2", media_type=2, at="2026-02-01"),
        row("first", "c1", media_type=2, at="2026-01-01"),
    ]
    assert credit([heard("c2", votes=210), heard("c1", votes=200)], rows) == [("first", [[3.3, 23.7]])]


def test_copies_earn_nothing_from_the_original_poster():
    rows = [
        row("mine", "c1", media_type=2, creators=[OWNER], at="2026-01-01"),
        row("copy", "c2", media_type=2, at="2026-02-01"),
    ]
    assert credit([heard("c1"), heard("c2")], rows) == []
    other = [{**rows[0], "creators": ["0xthird"]}, rows[1]]
    assert credit([heard("c1"), heard("c2")], other, excluded_ids=["mine"]) == []


def test_earliest_registration_wins_and_weak_or_unregistered_sounds_are_ignored():
    rows = [row("early", "c1", at="2020-01-01"), row("copy", "c2")]
    assert credit([heard("c1", votes=190), heard("c2", votes=200)], rows) == [("early", [[3.3, 23.7]])]
    assert credit([heard("c1", similarity=0.9), heard("nobody")], rows) == []


def test_short_sample_does_not_hide_the_song_playing():
    rows = [row("sampled", "c1", at="2020-01-01"), row("song", "c2")]
    found = credit([heard("c1", 5, 9, votes=30), heard("c2", 0, 20, votes=300)], rows)
    assert found == [("song", [[0, 20]])]


def _undeclared_job() -> dict:
    return _job(existing_media_asset_ids=[], audio_edit_recipe=None, media_asset_roles={})


async def _post_with(sound_row: dict):
    rows = {sound_row["asset_id"]: sound_row}
    worker = make_worker(rows, analysis=_analysis(sounds=[heard(sound_row["corpus_media_id"])]))
    await _run(worker, _undeclared_job())
    calls = {c["function"]: c["arguments"] for c in worker.submitter.submit_move_call_batch.call_args.args[0]}
    return worker, rows, calls


@pytest.mark.asyncio
async def test_undeclared_song_is_attached_with_evidence_and_the_video_stays_original():
    worker, rows, calls = await _post_with(row(SONG, "cs", grants=[soundtrack_grant()]))
    assert calls["attach_resolved_media_assets"][2] == [norm(VIDEO), norm(SONG)]
    analyze = calls["analyze_post_composition_from_parts"]
    assert analyze[ARG_ASSET_IDS] == [norm(VIDEO), norm(SONG)]
    assert analyze[ARG_USAGE_CLASSES] == [1, 5]
    assert analyze[ARG_SHARE_BPS] == []
    assert rows[VIDEO]["originality_status"] == 1
    assert rows[VIDEO]["lineage_parent_id"] is None

    bindings = calls["record_embedded_bindings_from_parts"]
    assert bindings[4] == [1, 5]
    assert bindings[6] == [2, 3]
    expected = audio_edit_recipe_commitment({"source": "detected", "sections": [[3.3, 23.7]]})
    assert bindings[7] == [[], [bytes_to_move_hex(expected)]]


@pytest.mark.asyncio
async def test_song_share_follows_its_license():
    _, _, calls = await _post_with(row(SONG, "cs", grants=[soundtrack_grant(1500)]))
    analyze = calls["analyze_post_composition_from_parts"]
    assert analyze[ARG_BENEFICIARIES] == [norm(OTHER), norm(OWNER)]
    assert analyze[ARG_SHARE_BPS] == ["1500", "8500"]


@pytest.mark.asyncio
async def test_song_without_permission_is_credited_and_left_for_the_contract_to_mute():
    worker, _, calls = await _post_with(row(SONG, "cs"))
    assert calls["analyze_post_composition_from_parts"][ARG_ASSET_IDS] == [norm(VIDEO), norm(SONG)]
    assert calls["analyze_post_composition_from_parts"][ARG_SHARE_BPS] == []
    refresh = worker.jobs.enqueue.call_args.kwargs
    assert refresh["job_type"] == "refresh_post_usage_decisions"
    assert [b["usage_class"] for b in refresh["payload"]["bindings"]] == [1, 5]


@pytest.mark.asyncio
async def test_sound_from_another_video_is_an_audio_entry_with_the_embedded_rate():
    _, rows, calls = await _post_with(row(ORIGINAL, "cv", media_type=2))
    analyze = calls["analyze_post_composition_from_parts"]
    assert analyze[ARG_USAGE_CLASSES] == [1, 5]
    assert analyze[ARG_SHARE_BPS] == ["3000", "7000"]
    assert calls["record_embedded_bindings_from_parts"][6] == [2, 3]
    assert rows[VIDEO]["lineage_parent_id"] is None


@pytest.mark.asyncio
async def test_sound_of_the_video_being_replied_to_is_a_remix():
    rows = {ORIGINAL: row(ORIGINAL, "cv", media_type=2)}
    worker = make_worker(rows, analysis=_analysis(sounds=[heard("cv")]))
    worker.posts.get.side_effect = lambda _net, pid: (
        {"media_asset_ids": [ORIGINAL]} if pid == "0xparent" else {"post_id": pid, "creator_address": OWNER}
    )
    await _run(worker, {**_undeclared_job(), "payload": {**_undeclared_job()["payload"], "parent_post_id": "0xparent"}})
    calls = {c["function"]: c["arguments"] for c in worker.submitter.submit_move_call_batch.call_args.args[0]}
    assert calls["record_embedded_bindings_from_parts"][4] == [1, 7]
    assert calls["record_embedded_bindings_from_parts"][6] == [2, 3]
    assert calls["analyze_post_composition_from_parts"][ARG_SHARE_BPS] == ["3000", "7000"]


@pytest.mark.asyncio
async def test_clip_shown_in_the_post_stays_a_clip_when_another_clip_shares_its_sound():
    post_grant = {**soundtrack_grant(), "usage_class": 1, "granted_rights": required_rights_for_usage(1)}
    rows = {ORIGINAL: row(ORIGINAL, "cv", media_type=2, grants=[post_grant])}
    worker = make_worker(rows, analysis=_analysis(sounds=[heard("cv")]))
    await _run(worker, _job(existing_media_asset_ids=[ORIGINAL], audio_edit_recipe=None, media_asset_roles={}))
    calls = {c["function"]: c["arguments"] for c in worker.submitter.submit_move_call_batch.call_args.args[0]}
    assert calls["record_embedded_bindings_from_parts"][6] == [2, 2]
    assert calls["analyze_post_composition_from_parts"][ARG_SHARE_BPS] == ["5000", "5000"]


@pytest.mark.asyncio
async def test_declaring_a_copy_does_not_take_credit_from_the_original_song():
    grants = [soundtrack_grant()]
    rows = {
        SONG: row(SONG, "cs", at="2020-01-01", grants=grants),
        SOUNDTRACK: row(SOUNDTRACK, "cc", creators=[OWNER], grants=grants),
    }
    worker = make_worker(rows, analysis=_analysis(sounds=[heard("cs"), heard("cc")]))
    await _run(worker, _job())
    assert [s["asset_id"] for s in rows[VIDEO]["metadata"]["sounds"]] == [SONG]


@pytest.mark.asyncio
async def test_declared_song_keeps_its_recipe_when_also_heard():
    rows = {SOUNDTRACK: row(SOUNDTRACK, "cs", grants=[soundtrack_grant(1500)])}
    worker = make_worker(rows, analysis=_analysis(sounds=[heard("cs")]))
    await _run(worker, _job())
    calls = {c["function"]: c["arguments"] for c in worker.submitter.submit_move_call_batch.call_args.args[0]}
    assert calls["analyze_post_composition_from_parts"][ARG_ASSET_IDS] == [norm(SOUNDTRACK), norm(VIDEO)]
    recipe = bytes_to_move_hex(audio_edit_recipe_commitment(RECIPE))
    assert calls["record_embedded_bindings_from_parts"][7] == [[recipe], []]
    analyze = calls["analyze_post_composition_from_parts"]
    assert analyze[ARG_BENEFICIARIES] == [norm(OTHER), norm(OWNER)]
    assert analyze[ARG_SHARE_BPS] == ["1500", "8500"]
    assert calls["record_embedded_bindings_from_parts"][6] == [3, 2]


async def _declared(sounds, *, extra_rows=None, **job):
    rows = {SOUNDTRACK: row(SOUNDTRACK, "cs", grants=[soundtrack_grant(1500)]), **(extra_rows or {})}
    worker = make_worker(rows, analysis=_analysis(sounds=sounds))
    await _run(worker, _job(**job))
    calls = {c["function"]: c["arguments"] for c in worker.submitter.submit_move_call_batch.call_args.args[0]}
    bindings = calls["record_embedded_bindings_from_parts"]
    return dict(zip(bindings[3], bindings[6])), calls["analyze_post_composition_from_parts"][ARG_SHARE_BPS]


@pytest.mark.asyncio
async def test_declared_song_never_heard_earns_nothing_and_is_marked():
    components, shares = await _declared([])
    assert components == {norm(SOUNDTRACK): 4, norm(VIDEO): 2}
    assert shares == []


@pytest.mark.asyncio
async def test_declared_copy_that_matched_is_not_called_undetected():
    original = row(SONG, "c0", at="2020-01-01", grants=[soundtrack_grant(1500)])
    components, shares = await _declared([heard("cs"), heard("c0")], extra_rows={SONG: original})
    assert components[norm(SOUNDTRACK)] == 3
    assert shares == ["1500", "8500"]


@pytest.mark.asyncio
async def test_song_is_not_called_undetected_when_a_video_was_never_listened_to():
    earlier = row(ORIGINAL, "cv", media_type=2, creators=[OWNER])
    earlier["rights_json"] = {}
    components, _ = await _declared(
        [], extra_rows={ORIGINAL: earlier}, existing_media_asset_ids=[SOUNDTRACK, ORIGINAL]
    )
    assert components[norm(SOUNDTRACK)] == 3


@pytest.mark.asyncio
async def test_registering_a_song_never_makes_it_a_copy_of_a_video():
    worker = make_worker({ORIGINAL: row(ORIGINAL, "cv", media_type=2)})
    parent, _, sounds = await worker._match_registered_asset(
        media_type=3,
        submitter=OWNER,
        payload={"_registration_similarity": {"media_id": "new", "matches": [("cv", 100)]}},
    )
    assert parent is None and sounds == {}
