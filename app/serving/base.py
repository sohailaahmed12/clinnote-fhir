from abc import ABC, abstractmethod
from typing import AsyncIterator


class InferenceEngine(ABC):
    """Contract every engine must follow (see docs/CONTRACTS.md)."""

    @abstractmethod
    def generate_stream(self, prompt: str, jjson_schema: dict | None, request_id: str | None = None) -> AsyncIterator[str]:
        """Yield text chunks of ONE JSON document that matches json_schema.

        request_id is the handle that cancel() will use (the pipeline passes the session id).
        """

    @abstractmethod
    async def generate_batch(self, prompts: list[str], jjson_schema: dict | None) -> list[str]:
        """Return one complete JSON string per prompt (used for throughput)."""

    async def cancel(self, request_id: str) -> None:
        """Stop an in-flight generation (needed for HITL interrupt)."""
        # TODO[Yomna]: implement in the real engines (vLLM: engine.abort(request_id))
        return None
