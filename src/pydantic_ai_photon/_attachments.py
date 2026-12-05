"""Which local files the model may send, and reading them within the size limit.

v0.1 sends local files only. A path is resolved, symlinks included, before it is compared with the
permitted roots, so a link cannot lead outside them.
"""

from __future__ import annotations

import hashlib
import mimetypes
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic_ai_photon.models import PhotonToolError

MAX_ATTACHMENT_BYTES = 100 * 1024 * 1024
_URL = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")


@dataclass(frozen=True)
class PreparedAttachment:
    data: bytes
    content_type: str
    filename: str
    digest: str


def _refused(message: str) -> PhotonToolError:
    return PhotonToolError("ATTACHMENT_SOURCE_REFUSED", message)


class AttachmentPolicy:
    """The directories the model may send local files from. No roots means no local files."""

    def __init__(self, roots: Sequence[Path]) -> None:
        self.roots = tuple(root.expanduser().resolve() for root in roots)

    def select(self, value: str) -> Path:
        if _URL.match(value.strip()):
            raise _refused("Only local files can be attached; URLs are not supported.")
        if not self.roots:
            raise _refused("Sending local files is turned off for this agent.")
        try:
            path = Path(value).expanduser().resolve()
        except (OSError, RuntimeError, ValueError) as error:
            raise PhotonToolError("FILE_NOT_FOUND", "Could not resolve the attachment path.") from error
        if not any(path.is_relative_to(root) for root in self.roots):
            raise _refused("This attachment file is outside the permitted directories.")
        if not path.is_file():
            raise PhotonToolError("FILE_NOT_FOUND", "Could not find the attachment file.")
        return path


def read_attachment(path: Path) -> PreparedAttachment:
    """Read at most one byte past the limit, so an oversized file is refused without reading all of it."""
    try:
        with path.open("rb") as source:
            data = source.read(MAX_ATTACHMENT_BYTES + 1)
    except OSError as error:
        raise PhotonToolError("FILE_NOT_FOUND", "Could not read the attachment file.") from error
    if len(data) > MAX_ATTACHMENT_BYTES:
        raise PhotonToolError("ATTACHMENT_TOO_LARGE", f"The attachment is larger than {MAX_ATTACHMENT_BYTES} bytes.")
    content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return PreparedAttachment(data, content_type, path.name, hashlib.sha256(data).hexdigest())
