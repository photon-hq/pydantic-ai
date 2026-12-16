"""The reply context: lets tool calls during a run know which inbound message they answer.

The inbound handler opens a context around the agent run. Inside it, a send to the same space goes
out from the line that received the message, with an idempotency key derived from the event and
the content, and the context records that the run has replied, so the handler does not send the
run's final text on top.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from pydantic_ai_photon._recipients import AllowedRecipients


def event_key(event_id: str, suffix: str) -> str:
    """An idempotency key derived from an event, within Photon's limit of 1 to 255 printable ASCII characters."""
    if len(event_id) > 200 or any(not 33 <= ord(character) <= 126 for character in event_id):
        event_id = hashlib.sha256(event_id.encode()).hexdigest()
    return f"{event_id}.{suffix}"


@dataclass(frozen=True)
class KeyClaim:
    key: str
    signature: str
    occurrence: int


@dataclass
class PhotonReplyContext:
    """Where a reply to one inbound message goes, who sends it, and what the run has sent so far."""

    project_id: str
    event_id: str
    space_id: str
    agent_user_id: str
    platform: str | None = None
    replied: bool = False
    auto_reply_allowed: bool | None = None
    """Whether the run's final text may go out without approval, as PhotonCapability's policy decided.

    None when nothing decided it."""
    allowed_recipients: AllowedRecipients | None = None
    """PhotonCapability's allowlist, which the final text has to pass too."""
    _counts: dict[str, int] = field(default_factory=dict[str, int])
    _released: dict[str, set[int]] = field(default_factory=dict[str, set[int]])

    def claim_key(self, payload: Mapping[str, Any]) -> KeyClaim:
        """The same content sent twice in one turn gets two keys; a redelivered event repeating the
        same sends gets the same keys. A key released after a send that may not have arrived is
        claimed again first, so retrying that send cannot deliver it twice."""
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
        signature = hashlib.sha256(canonical.encode()).hexdigest()[:16]
        released = self._released.get(signature)
        if released:
            occurrence = min(released)
            released.discard(occurrence)
        else:
            occurrence = self._counts.get(signature, 0) + 1
            self._counts[signature] = occurrence
        return KeyClaim(event_key(self.event_id, f"{signature}.{occurrence}"), signature, occurrence)

    def release_key(self, claim: KeyClaim) -> None:
        self._released.setdefault(claim.signature, set()).add(claim.occurrence)


_current: ContextVar[PhotonReplyContext | None] = ContextVar("photon_reply", default=None)


@contextmanager
def reply_context(context: PhotonReplyContext) -> Generator[PhotonReplyContext]:
    token = _current.set(context)
    try:
        yield context
    finally:
        _current.reset(token)


def current_reply(space_id: str, project_id: str | None = None) -> PhotonReplyContext | None:
    """The open reply context for this space, if the run answers a message there."""
    context = _current.get()
    if context is None or context.space_id != space_id:
        return None
    if project_id is not None and context.project_id != project_id:
        return None
    return context


def active_reply(project_id: str | None = None) -> PhotonReplyContext | None:
    """The open reply context for this project, regardless of target space."""
    context = _current.get()
    if context is None:
        return None
    if project_id is not None and context.project_id != project_id:
        return None
    return context
