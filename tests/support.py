"""Test doubles at the package's boundaries: Photon API JSON, and a scripted model."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from collections.abc import Mapping, Sequence
from typing import Any

import httpx
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

PROJECT = "pho_prj_1"
API_KEY = "pho_sk_test_secret_value"
BASE_URL = "https://photon.test"
LINE = "pho_usr_line"
HUMAN = "pho_usr_bob"
SPACE = "pho_spc_1"
NOW = "2026-07-01T00:00:00Z"

JSON = dict[str, Any]


def api_url(path: str) -> str:
    return f"{BASE_URL}/v1/projects/{PROJECT}{path}"


def user_json(
    user_id: str,
    *,
    kind: str = "human",
    platform: str = "imessage",
    handle: str = "+15551112222",
    resource_id: str | None = None,
) -> JSON:
    return {
        "id": user_id,
        "platform": platform,
        "kind": kind,
        "handle": handle,
        "projectId": PROJECT,
        "details": {"resourceId": resource_id} if resource_id else {},
        "metadata": {},
        "createdAt": NOW,
        "updatedAt": NOW,
    }


def space_json(
    space_id: str = SPACE, participant_ids: Sequence[str] = (LINE, HUMAN), platform: str = "imessage"
) -> JSON:
    return {
        "id": space_id,
        "platform": platform,
        "kind": "direct",
        "participantIds": list(participant_ids),
        "projectId": PROJECT,
        "details": {},
        "metadata": {},
        "createdAt": NOW,
        "updatedAt": NOW,
    }


def message_json(
    message_id: str = "pho_msg_1",
    *,
    space_id: str = SPACE,
    sender_id: str = LINE,
    content: Mapping[str, Any] | None = None,
) -> JSON:
    return {
        "id": message_id,
        "platform": "imessage",
        "status": "accepted",
        "projectId": PROJECT,
        "space": {"id": space_id, "platform": "imessage", "kind": "direct", "participantIds": [LINE, HUMAN]},
        "sentBy": {"id": sender_id, "platform": "imessage", "kind": "agent" if sender_id == LINE else "human"},
        "content": dict(content or {"type": "text", "text": "hi", "format": "plain"}),
        "timestamps": {"acceptedAt": NOW},
        "metadata": {},
        "createdAt": NOW,
        "updatedAt": NOW,
    }


def page(items: list[JSON], next_page_token: str | None = None) -> JSON:
    result: JSON = {"items": items}
    if next_page_token:
        result["nextPageToken"] = next_page_token
    return result


def problem(status: int, code: str, detail: str = "Refused.", **extra: Any) -> httpx.Response:
    body = {"code": code, "title": code, "status": status, "detail": detail, **extra}
    return httpx.Response(status, json=body, headers={"content-type": "application/problem+json"})


def scripted(*calls: tuple[str, dict[str, Any]], final: str = "done") -> FunctionModel:
    """A model that makes the given tool calls one per step, then answers with ``final``.

    Each step looks at how many tool results the history holds, so a resumed run continues where it paused.
    """

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returned = sum(
            isinstance(part, ToolReturnPart) or part.part_kind == "retry-prompt"
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
        )
        made = sum(
            isinstance(part, ToolCallPart)
            for message in messages
            if isinstance(message, ModelResponse)
            for part in message.parts
        )
        if made < len(calls) and returned >= made:
            name, args = calls[made]
            return ModelResponse(parts=[ToolCallPart(name, args, tool_call_id=f"call_{made}")])
        return ModelResponse(parts=[TextPart(final)])

    return FunctionModel(respond)


def tool_results(messages: Sequence[ModelMessage]) -> list[Any]:
    """Every tool return and retry prompt in a run's history, in order."""
    return [
        part
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if part.part_kind in ("tool-return", "retry-prompt")
    ]


WEBHOOK_SECRET = "whsec_" + base64.b64encode(b"webhook-signing-key").decode()
JPEG = b"\xff\xd8\xff\xe0" + b"jpeg-body"


def event_json(
    text: str | None = "hi",
    *,
    event_id: str = "evt_1",
    type: str = "message.received",
    sender_id: str = HUMAN,
    receiver_id: str | None = LINE,
    space_id: str = SPACE,
    content: Mapping[str, Any] | None = None,
    project_id: str = PROJECT,
    **extra: Any,
) -> JSON:
    """A Photon event envelope as webhooks deliver it."""
    message: JSON = {
        "id": f"pho_msg_{event_id}",
        "platform": "imessage",
        "space": {"id": space_id},
        "sentBy": {"id": sender_id, "kind": "agent" if sender_id == LINE else "human"},
        "content": dict(content or {"type": "text", "text": text}),
    }
    if receiver_id is not None:
        message["receivedBy"] = {"id": receiver_id}
    return {
        "id": event_id,
        "type": type,
        "apiVersion": "2026-07-01",
        "data": {"projectId": project_id, "object": message},
        **extra,
    }


def signed(
    body: bytes, *, delivery_id: str = "evt_1", secret: str = WEBHOOK_SECRET, at: float | None = None
) -> dict[str, str]:
    """Standard Webhooks signature headers for ``body``."""
    timestamp = str(int(at if at is not None else time.time()))
    key = base64.b64decode(secret.removeprefix("whsec_"))
    digest = hmac.new(key, f"{delivery_id}.{timestamp}.".encode() + body, hashlib.sha256).digest()
    return {
        "webhook-id": delivery_id,
        "webhook-timestamp": timestamp,
        "webhook-signature": "v1," + base64.b64encode(digest).decode(),
    }


def body_of(event: JSON) -> bytes:
    return json.dumps(event).encode()
