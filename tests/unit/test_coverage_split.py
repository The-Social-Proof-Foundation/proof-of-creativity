from app.services.composition_submission import AssetVersionInput, build_revenue_manifest
from app.services.coverage import (
    clip_coverage,
    post_clips,
    post_length_seconds,
    sound_coverage,
    weighted_share_bps,
)
from app.services.media_asset_submission import PUBLIC_DOMAIN_OWNER
from app.services.poc_utils import MEDIA_TYPE_AUDIO, MEDIA_TYPE_IMAGE, MEDIA_TYPE_VIDEO

POSTER = "0x" + "aa" * 32
OWNER_A = "0x" + "b1" * 32
OWNER_B = "0x" + "b2" * 32


def _clip(duration, media_type=MEDIA_TYPE_VIDEO):
    return {"media_type": media_type, "duration_s": duration}


def test_five_clips_split_by_length():
    states = {f"c{i}": _clip(d) for i, d in enumerate([10, 20, 5, 10, 5])}
    clips = post_clips(states, set(states))
    length = post_length_seconds(clips)
    assert length == 50
    shares = [weighted_share_bps(5000, clip_coverage(s, clips, length), s["duration_s"]) for s in clips]
    assert shares == [1000, 2000, 500, 1000, 500]


def test_a_song_pays_for_the_seconds_it_is_heard():
    assert sound_coverage([(0.0, 15.0)], 60.0) == 0.25
    assert weighted_share_bps(4000, 0.25, 15.0) == 1000


def test_tiny_matches_are_noise():
    assert weighted_share_bps(5000, 0.01, 30.0) == 0
    assert weighted_share_bps(5000, 0.5, 0.5) == 0


def test_without_every_length_clips_split_equally():
    states = {"v": _clip(30), "i": _clip(None, MEDIA_TYPE_IMAGE)}
    clips = post_clips(states, set(states))
    assert post_length_seconds(clips) is None
    assert clip_coverage(states["v"], clips, None) == 0.5


def test_an_audio_track_under_a_clip_is_not_part_of_its_length():
    states = {"v": _clip(20), "song": _clip(180, MEDIA_TYPE_AUDIO)}
    assert post_length_seconds(post_clips(states, set(states))) == 20


def test_public_domain_works_are_left_out_of_the_split():
    entries = [
        AssetVersionInput(asset_id="pd", share_bps=3000, beneficiary=PUBLIC_DOMAIN_OWNER),
        AssetVersionInput(asset_id="a", share_bps=2000, beneficiary=OWNER_A),
    ]
    manifest = build_revenue_manifest(entries, owner=POSTER, max_embedded_asset_redirect_bps=5000)
    payees = {e["beneficiary"]: int(e["share_bps"]) for e in manifest["entries"]}
    assert PUBLIC_DOMAIN_OWNER not in payees
    assert sum(payees.values()) == 10_000
    assert max(payees.values()) == 8000


def test_an_all_public_domain_post_redirects_nothing():
    entries = [AssetVersionInput(asset_id="pd", share_bps=5000, beneficiary=PUBLIC_DOMAIN_OWNER)]
    assert build_revenue_manifest(entries, owner=POSTER) == {"entries": []}


def test_each_work_stays_capped():
    entries = [
        AssetVersionInput(asset_id="a", share_bps=9000, beneficiary=OWNER_A),
        AssetVersionInput(asset_id="b", share_bps=500, beneficiary=OWNER_B),
    ]
    manifest = build_revenue_manifest(entries, owner=POSTER, max_embedded_asset_redirect_bps=5000)
    shares = sorted(int(e["share_bps"]) for e in manifest["entries"])
    assert shares == [500, 4500, 5000]
