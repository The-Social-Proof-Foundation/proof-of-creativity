import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))


def _stub_embedding_if_unloadable() -> None:
    """Let worker tests import when the CLIP stack (transformers → scipy) can't load locally.

    Only kicks in when the real import fails; tests here never compute embeddings.
    """
    try:
        import app.services.embedding  # noqa: F401
    except ImportError:
        import types

        stub = types.ModuleType("app.services.embedding")
        stub.image_embedding = lambda *args, **kwargs: None
        stub.batch_image_embeddings = lambda *args, **kwargs: []
        sys.modules["app.services.embedding"] = stub


_stub_embedding_if_unloadable()
