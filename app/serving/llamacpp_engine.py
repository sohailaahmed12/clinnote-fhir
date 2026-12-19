"""CPU / no-GPU fallback using llama.cpp (GGUF). Owner: Yomna."""
from app.serving.base import InferenceEngine


class LlamaCppEngine(InferenceEngine):
    def __init__(self):
        # TODO[Yomna]: only needed if no GPU is available. Load a GGUF Q4 model.
        # TODO[Yomna]: use a GBNF grammar built from the JSON schema for constrained output
        raise NotImplementedError

    async def generate_stream(self, prompt, json_schema, request_id=None):
        raise NotImplementedError
        yield ""

    async def generate_batch(self, prompts, json_schema):
        raise NotImplementedError
