"""Pause / resume / cancel. Owner: Alyaa.

One ReviewSession belongs to one streaming request. The pipeline calls wait_for_decision() once for
every risky item, the web endpoint POST /review/{session_id} calls set_decision() when the clinician clicks.

    pipeline                                   clinician (browser)
    --------                                   -------------------
    send "review_required" event  ----------->  sees the card
    await wait_for_decision()  (paused)         clicks Approve / Edit / Reject
                              <-----------      POST /review/{id} -> set_decision()
    event is set, decision read, event CLEARED, stream continues
"""
import asyncio
import uuid
from dataclasses import dataclass, field

ACTIONS = ("approve", "edit", "reject")


@dataclass
class ReviewSession:
    id: str
    decision_event: asyncio.Event = field(default_factory=asyncio.Event)
    decision: dict | None = None


_SESSIONS: dict[str, ReviewSession] = {}


def create_session() -> ReviewSession:
    session = ReviewSession(id=uuid.uuid4().hex)
    _SESSIONS[session.id] = session
    return session


def _clean(decision) -> dict:
    """Anything we do not understand becomes a rejection: dropping an item is the safe default."""
    if not isinstance(decision, dict) or decision.get("action") not in ACTIONS:
        return {"action": "reject", "reason": "invalid decision"}
    return decision


async def wait_for_decision(session: ReviewSession, timeout: float = 300) -> dict:
    try:
        await asyncio.wait_for(session.decision_event.wait(), timeout)
        decision = _clean(session.decision)
    except asyncio.TimeoutError:
        decision = {"action": "reject", "reason": "timeout"}   # nobody answered: do NOT keep an unchecked risky item
    # One session handles MANY reviews, so reset for the next risky item.
    session.decision_event.clear()
    session.decision = None
    return decision


def close_session(session: ReviewSession) -> None:
    """Called when the stream ends or is cancelled. Safe to call twice."""
    _SESSIONS.pop(session.id, None)
    session.decision = {"action": "reject", "reason": "session closed"}
    session.decision_event.set()      # wake anyone still waiting, so no task hangs forever


def set_decision(session_id: str, decision: dict) -> bool:
    """Store the clinician's answer and wake the pipeline. Returns False if the session no longer exists."""
    session = _SESSIONS.get(session_id)
    if session is None:
        return False
    session.decision = decision
    session.decision_event.set()
    return True
