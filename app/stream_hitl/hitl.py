"""Pause / resume / cancel. Owner: Alyaa."""
import asyncio
from dataclasses import dataclass, field


@dataclass
class ReviewSession:
    id: str
    decision_event: asyncio.Event = field(default_factory=asyncio.Event)
    decision: dict | None = None


_SESSIONS: dict[str, ReviewSession] = {}


def create_session() -> ReviewSession:
    # TODO[Alyaa]: generate an id (uuid4), store in _SESSIONS, return it
    raise NotImplementedError


async def wait_for_decision(session: ReviewSession, timeout: float = 300) -> dict:
    # TODO[Alyaa]: await session.decision_event with a timeout; on timeout return {"action": "reject"}
    # TODO[Alyaa]: CLEAR the event and decision before returning: one session handles MANY reviews
    #   (the pipeline calls this once per risky item)
    raise NotImplementedError


def close_session(session: ReviewSession) -> None:
    # TODO[Alyaa]: remove the session from _SESSIONS (called by the pipeline when the stream ends or is cancelled)
    raise NotImplementedError


def set_decision(session_id: str, decision: dict) -> None:
    # TODO[Alyaa]: store decision and set the event so the pipeline continues
    raise NotImplementedError

# TODO[Alyaa]: an EDIT is currently applied by PATCHING the item in app/pipeline.py (_apply_decision).
#   Keep that, or change it to regenerate with the correction in the prompt? Explain the choice in the report.
# NOTE: cancel is handled by the pipeline (it calls engine.cancel when the stream stops early).
