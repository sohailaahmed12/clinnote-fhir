"""Real engine on vLLM. Owner: Yomna."""
from app.serving.base import InferenceEngine


class VLLMEngine(InferenceEngine):
    def __init__(self):
        # TODO[Yomna]: load a 4-bit AWQ model with vLLM (AsyncLLMEngine), settings from app.config
        # TODO[Yomna]: enable continuous batching + prefix caching (same prompt prefix for every note)
        # TODO[Yomna]: pass the JSON schema as guided decoding (so output always matches Sohaila's schema)
        raise NotImplementedError

    async def generate_stream(self, prompt, json_schema, request_id=None):
        # TODO[Yomna]: yield text deltas as they are produced
        raise NotImplementedError
        yield ""

    async def generate_batch(self, prompts, json_schema):
        # TODO[Yomna]: submit all prompts at once, return results in the same order
        raise NotImplementedError

    async def cancel(self, request_id: str) -> None:
        # TODO[Yomna]: abort the request so GPU time is freed when the clinician interrupts
        raise NotImplementedError
