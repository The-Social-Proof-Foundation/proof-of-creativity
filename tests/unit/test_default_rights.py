"""Default rights of a new picture or video, and what a copy of someone else's work may allow."""

from __future__ import annotations

import pytest

from app.services.media_asset_submission import (
    DEFAULT_VISUAL_USAGES,
    USAGE_ADVERTISEMENT,
    USAGE_DOWNLOAD,
    USAGE_REMIX,
    USAGE_SOCIAL_POST,
    grant_covers_usage,
    verified_visual_registration_rights,
)
from tests.unit.test_post_first_ptb import ORIGINAL, OTHER, OWNER, VIDEO, _analysis, make_worker, poc_env  # noqa: F401
from tests.unit.test_registration_dedup import _match, _original_row, _register


def _rights(**kwargs) -> dict:
    return verified_visual_registration_rights(
        submitter=OWNER, content_commitment_hex="0102", fingerprint_commitment_hex="0304", **kwargs
    )


def _usages(rights: dict) -> set[int]:
    return {g["usage_class"] for g in rights["usage_grants"]}


def test_new_work_allows_everything_but_ads():
    rights = _rights()
    assert _usages(rights) == set(range(1, 10)) - {USAGE_ADVERTISEMENT}
    for grant in rights["usage_grants"]:
        assert grant_covers_usage(grant, grant["usage_class"])
        assert grant["commercial_use_permitted"] and grant["attribution_required"]
        assert grant["compensation_bps"] == 0


def test_copy_never_allows_more_than_the_original():
    parent = [g for g in _rights()["usage_grants"] if g["usage_class"] not in (USAGE_REMIX, USAGE_DOWNLOAD)]
    assert _usages(_rights(parent_grants=parent)) == set(DEFAULT_VISUAL_USAGES) - {USAGE_REMIX, USAGE_DOWNLOAD}
    assert _usages(_rights(parent_grants=[])) == {USAGE_SOCIAL_POST}


@pytest.mark.asyncio
@pytest.mark.parametrize("creator,expected", [(OTHER, {USAGE_SOCIAL_POST}), (OWNER, set(DEFAULT_VISUAL_USAGES))])
async def test_registering_a_copy_checks_who_made_the_original(creator, expected):
    post_only = [g for g in _rights()["usage_grants"] if g["usage_class"] == USAGE_SOCIAL_POST]
    rows = {ORIGINAL: {**_original_row(), "creators": [creator], "rights_json": {"usage_grants": post_only}}}
    worker = make_worker(rows, analysis=_analysis(matches=[_match("corpus-orig", 0.97)]))
    await _register(worker)
    assert _usages(rows[VIDEO]["rights_json"]) == expected


def test_poster_choice_grants_only_the_chosen_uses():
    rights = _rights(selected_usages=[USAGE_SOCIAL_POST, USAGE_ADVERTISEMENT])
    assert _usages(rights) == {USAGE_SOCIAL_POST, USAGE_ADVERTISEMENT}
    # Withheld uses stay under the owner's control.
    assert rights["claims"][1]["rights_mask"] == _rights()["claims"][1]["rights_mask"]


def test_poster_may_grant_nothing():
    assert _usages(_rights(selected_usages=[])) == set()


def test_poster_choice_is_still_capped_by_the_original():
    parent = [g for g in _rights()["usage_grants"] if g["usage_class"] != USAGE_REMIX]
    rights = _rights(parent_grants=parent, selected_usages=[USAGE_REMIX, USAGE_DOWNLOAD])
    assert _usages(rights) == {USAGE_DOWNLOAD}


def test_usage_rights_parsed_from_post_metadata():
    from app.chain.event_parser import parse_post_usage_rights

    assert parse_post_usage_rights('{"usage_rights": [1, "6", 1, "x"]}') == [1, 6]
    assert parse_post_usage_rights('{"usage_rights": []}') == []
    assert parse_post_usage_rights('{"content_commitment": "ab"}') is None
