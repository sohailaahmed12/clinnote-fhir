from abc import ABC, abstractmethod
from dataclasses import dataclass
from time import perf_counter
from typing import AsyncIterator


@dataclass
class GenResult:
    """One finished generation plus the numbers the benchmark needs."""
    text: str
    n_tokens: int | None = None      # output tokens (None if the engine can't count them)
    ttft_s: float | None = None      # time from submit to first text (includes queueing)
    total_s: float | None = None     # time from submit to finished


class InferenceEngine(ABC):
    """Contract every engine must follow (see docs/CONTRACTS.md)."""

    @abstractmethod
    def generate_stream(self, prompt: str, json_schema: dict, request_id: str | None = None) -> AsyncIterator[str]:
        """Yield text chunks of ONE JSON document that matches json_schema.

        request_id is the handle that cancel() will use (the pipeline passes the session id).
        """

    @abstractmethod
    async def generate_batch(self, prompts: list[str], json_schema: dict) -> list[str]:
        """Return one complete JSON string per prompt (used for throughput)."""

    async def cancel(self, request_id: str) -> None:
        """Stop an in-flight generation (needed for HITL interrupt). Real engines override this."""
        return None

    async def generate_batch_detailed(self, prompts: list[str], json_schema: dict) -> list[GenResult]:
        """Like generate_batch, but with timing/token numbers (used by the benchmark).

        Default: only whole-batch timing is known. Real engines override it with per-request numbers.
        """
        t0 = perf_counter()
        texts = await self.generate_batch(prompts, json_schema)
        total = perf_counter() - t0
        return [GenResult(text=t, total_s=total) for t in texts]
