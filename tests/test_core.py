from app.core.utils import new_media_id

def test_new_media_id_unique():
    ids = {new_media_id() for _ in range(5)}
    assert len(ids) == 5
