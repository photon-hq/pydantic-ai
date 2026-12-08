"""Tool argument types, the trimmed results the tools return, and the error the client raises."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, NotRequired

from pydantic import BaseModel, Field
from typing_extensions import TypedDict

Platform = Literal["imessage", "sms", "whatsapp", "whatsapp_business", "email", "telegram", "slack"]

ToolName = Literal[
    "create_or_get_user",
    "get_user",
    "create_or_get_space",
    "get_space",
    "list_spaces",
    "send_message",
    "get_message",
    "list_messages",
]

DEFAULT_TOOLS: tuple[ToolName, ...] = (
    "create_or_get_user",
    "create_or_get_space",
    "send_message",
    "get_message",
    "list_messages",
)
ALL_TOOLS: tuple[ToolName, ...] = (*DEFAULT_TOOLS, "get_user", "get_space", "list_spaces")


class EmailOptions(BaseModel):
    """Options that only apply when the space is an email thread."""

    subject: str | None = Field(default=None, description="Subject line. Defaults to the thread subject.")
    cc: list[str] | None = Field(default=None, description="Email addresses to copy.")
    bcc: list[str] | None = Field(default=None, description="Email addresses to blind copy.")
    reply_to: list[str] | None = Field(default=None, description="Addresses that replies should go to.")

    def to_api(self) -> dict[str, Any]:
        body: dict[str, Any] = {}
        if self.subject is not None:
            body["subject"] = self.subject
        for addresses, key in ((self.cc, "cc"), (self.bcc, "bcc"), (self.reply_to, "replyTo")):
            if addresses:
                body[key] = [{"address": address} for address in addresses]
        return body


class TelegramOptions(BaseModel):
    """Options that only apply when the space is a Telegram chat."""

    rich_message: bool | None = Field(
        default=None, description="Render text as a rich message. Not accepted together with attachments."
    )
    send_as: Literal["file"] | None = Field(default=None, description='Use "file" to send images uncompressed.')

    def to_api(self) -> dict[str, Any]:
        body: dict[str, Any] = {}
        if self.rich_message is not None:
            body["richMessage"] = self.rich_message
        if self.send_as is not None:
            body["sendAs"] = self.send_as
        return body


class UserSummary(TypedDict):
    id: str
    platform: NotRequired[str]
    kind: NotRequired[str]
    handle: NotRequired[str]
    createdAt: NotRequired[str]


class SpaceSummary(TypedDict):
    id: str
    platform: NotRequired[str]
    kind: NotRequired[str]
    participantIds: NotRequired[list[str]]
    createdAt: NotRequired[str]
    updatedAt: NotRequired[str]


class SpaceListResult(TypedDict):
    items: list[SpaceSummary]
    nextPageToken: NotRequired[str]


class SentMessageSummary(TypedDict):
    id: NotRequired[str]
    spaceId: NotRequired[str]
    platform: NotRequired[str]
    status: NotRequired[str]
    parentMessageId: NotRequired[str]
    failure: NotRequired[dict[str, Any]]
    createdAt: NotRequired[str]
    note: NotRequired[str]
    sentText: NotRequired[str]


class MessageDetail(TypedDict):
    id: str
    spaceId: NotRequired[str]
    platform: NotRequired[str]
    status: NotRequired[str]
    sentBy: NotRequired[dict[str, Any]]
    receivedBy: NotRequired[dict[str, Any]]
    content: NotRequired[dict[str, Any]]
    parentMessageId: NotRequired[str]
    timestamps: NotRequired[dict[str, Any]]
    acceptance: NotRequired[dict[str, Any]]
    failure: NotRequired[dict[str, Any]]
    createdAt: NotRequired[str]
    updatedAt: NotRequired[str]


class MessageListResult(TypedDict):
    items: list[MessageDetail]
    nextPageToken: NotRequired[str]


class PhotonToolError(Exception):
    """A failed Photon request or a refused tool input, with the API's error code.

    ``status`` and ``request_id`` are set only for errors returned by the Photon API.
    """

    def __init__(
        self,
        code: str,
        message: str,
        *,
        hint: str | None = None,
        status: int | None = None,
        request_id: str | None = None,
    ) -> None:
        super().__init__(f"{code}: {message}" + (f" (request {request_id})" if request_id else ""))
        self.code = code
        self.message = message
        self.hint = hint
        self.status = status
        self.request_id = request_id


def _pick(source: Mapping[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    return {key: source[key] for key in keys if source.get(key) is not None}


def _participant(user: Any) -> dict[str, Any] | None:
    return _pick(user, ("id", "handle", "kind")) or None if isinstance(user, Mapping) else None


def space_id_of(message: Mapping[str, Any]) -> str | None:
    space = message.get("space")
    space_id = space.get("id") if isinstance(space, Mapping) else None
    return space_id if isinstance(space_id, str) and space_id else None


def summarize_user(user: Mapping[str, Any]) -> UserSummary:
    return _pick(user, ("id", "platform", "kind", "handle", "createdAt"))  # type: ignore[return-value]


def summarize_space(space: Mapping[str, Any], timestamp: str = "createdAt") -> SpaceSummary:
    return _pick(space, ("id", "platform", "kind", "participantIds", timestamp))  # type: ignore[return-value]


def summarize_sent(message: Mapping[str, Any]) -> SentMessageSummary:
    result = _pick(message, ("id", "platform", "status"))
    if space_id := space_id_of(message):
        result["spaceId"] = space_id
    result.update(_pick(message, ("parentMessageId", "failure", "createdAt")))
    return result  # type: ignore[return-value]


def summarize_message(message: Mapping[str, Any], *, detail: bool = False) -> MessageDetail:
    """Trim a message; ``detail`` adds the fields only ``get_message`` returns."""
    result = _pick(message, ("id", "platform", "status"))
    if space_id := space_id_of(message):
        result["spaceId"] = space_id
    if sent_by := _participant(message.get("sentBy")):
        result["sentBy"] = sent_by
    keys: tuple[str, ...] = ("content", "parentMessageId", "createdAt")
    if detail:
        if received_by := _participant(message.get("receivedBy")):
            result["receivedBy"] = received_by
        keys += ("timestamps", "acceptance", "failure", "updatedAt")
    result.update(_pick(message, keys))
    return result  # type: ignore[return-value]
