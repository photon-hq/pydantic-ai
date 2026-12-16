"""The ``allowed_recipients`` allowlist: which people an agent may message."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

from pydantic_ai_photon.models import PhotonToolError

_PHONE_NUMBER = re.compile(r"\+[\d\s().-]+")


def normalize_handle(handle: str) -> str:
    """The form two spellings of one handle share: no punctuation in a phone number, and no letter case."""
    handle = handle.strip()
    if _PHONE_NUMBER.fullmatch(handle):
        return "+" + re.sub(r"\D", "", handle)
    return handle.casefold()


class AllowedRecipients:
    """The handles an agent may message. An empty list allows nobody."""

    def __init__(self, handles: Sequence[str]) -> None:
        if isinstance(handles, str):
            raise ValueError("allowed_recipients must be a list of handles, not a single string.")
        self._handles = frozenset(normalize_handle(handle) for handle in handles)
        if "" in self._handles:
            raise ValueError("allowed_recipients contains an empty handle.")

    def check(self, handles: Iterable[str]) -> None:
        """Refuse unless there is at least one handle and all of them are allowed."""
        people = list(dict.fromkeys(handles))
        if not people:
            raise PhotonToolError(
                "RECIPIENT_NOT_ALLOWED", "Photon lists nobody in this conversation to check against allowed_recipients."
            )
        refused = [handle or "a person without a handle" for handle in people if not self._allows(handle)]
        if refused:
            raise PhotonToolError("RECIPIENT_NOT_ALLOWED", f"Not in allowed_recipients: {', '.join(refused)}.")

    def _allows(self, handle: str) -> bool:
        return normalize_handle(handle) in self._handles
