from app import config
from app.serving.base import InferenceEngine


def get_engine() -> InferenceEngine:
    """Return the engine chosen by ENGINE in .env. Owner: Yomna."""
    if config.ENGINE == "mock":
        from app.serving.mock_engine import MockEngine
        return MockEngine()
    if config.ENGINE == "vllm":
        from app.serving.vllm_engine import VLLMEngine
        return VLLMEngine()
    if config.ENGINE == "llamacpp":
        from app.serving.llamacpp_engine import LlamaCppEngine
        return LlamaCppEngine()
    raise ValueError(f"Unknown ENGINE: {config.ENGINE}")
