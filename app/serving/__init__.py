from functools import lru_cache

from app import config
from app.serving.base import InferenceEngine


@lru_cache(maxsize=None)
def _build(name: str) -> InferenceEngine:
    if name == "mock":
        from app.serving.mock_engine import MockEngine
        return MockEngine()
    if name == "vllm":
        from app.serving.vllm_engine import VLLMEngine
        return VLLMEngine()
    if name == "llamacpp":
        from app.serving.llamacpp_engine import LlamaCppEngine
        return LlamaCppEngine()
    raise ValueError(f"Unknown ENGINE: {name}")


def get_engine(name: str | None = None) -> InferenceEngine:
    """Return the engine chosen by ENGINE in .env. Owner: Yomna.

    It is a SINGLETON on purpose. pipeline.py calls get_engine() on every request, and:
      1. loading a model takes tens of seconds and gigabytes of GPU memory, so we do it once;
      2. cancel(session_id) must reach the SAME engine object that is running the request.
    """
    return _build(name or config.ENGINE)
