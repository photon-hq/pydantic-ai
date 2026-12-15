from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import httpx
import pytest
import respx
from conftest import ClientFactory
from support import (
    API_KEY,
    BASE_URL,
    HUMAN,
    LINE,
    PROJECT,
    SPACE,
    api_url,
    message_json,
    page,
    problem,
    space_json,
    user_json,
)

from pydantic_ai_photon import PhotonClient, PhotonToolError
from pydantic_ai_photon._attachments import PreparedAttachment
from pydantic_ai_photon.client import MessageContent, is_retryable


def test_reads_the_environment(photon_env: None) -> None:
    client = PhotonClient()
    assert client.project_id == PROJECT
    assert client.base_url == BASE_URL


def test_missing_credentials_fail_at_construction(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="PHOTON_PROJECT_ID"):
        PhotonClient(api_key=API_KEY)
    with pytest.raises(ValueError, match="PHOTON_API_KEY"):
        PhotonClient(PROJECT)


def test_defaults_to_the_production_api(monkeypatch: pytest.MonkeyPatch) -> None:
    assert PhotonClient(PROJECT, api_key=API_KEY).base_url == "https://api.photon.codes"


def test_repr_hides_the_key(client: PhotonClient) -> None:
    assert API_KEY not in repr(client)
    assert repr(client) == f"PhotonClient(project_id={PROJECT!r}, base_url={BASE_URL!r})"


async def test_sends_the_key_and_api_version(photon: respx.MockRouter, client: PhotonClient) -> None:
    route = photon.get(api_url(f"/spaces/{SPACE}")).respond(json=space_json())
    await client.request("get_space", path={"spaceId": SPACE})
    request = route.calls.last.request
    assert request.headers["authorization"] == f"Bearer {API_KEY}"
    assert request.headers["photon-version"] == "2026-07-01"


async def test_api_errors_carry_the_code_and_every_issue(photon: respx.MockRouter, client: PhotonClient) -> None:
    photon.get(api_url(f"/spaces/{SPACE}")).mock(
        return_value=problem(
            422, "VALIDATION_FAILED", "Invalid.", issues=[{"message": "text is too long"}, {"message": "bad id"}]
        )
    )
    with pytest.raises(PhotonToolError) as raised:
        await client.request("get_space", path={"spaceId": SPACE})
    assert raised.value.code == "VALIDATION_FAILED"
    assert raised.value.status == 422
    assert raised.value.message == "Invalid.: text is too long; bad id"


async def test_errors_never_echo_the_key(photon: respx.MockRouter, client: PhotonClient) -> None:
    photon.get(api_url(f"/spaces/{SPACE}")).mock(return_value=problem(400, "BAD", f"Token {API_KEY} rejected"))
    with pytest.raises(PhotonToolError) as raised:
        await client.request("get_space", path={"spaceId": SPACE})
    assert API_KEY not in str(raised.value)
    assert API_KEY not in raised.value.message


async def test_network_failures_are_transport_errors(photon: respx.MockRouter, client: PhotonClient) -> None:
    photon.get(api_url(f"/spaces/{SPACE}")).mock(side_effect=httpx.ConnectError("down"))
    with pytest.raises(PhotonToolError) as raised:
        await client.request("get_space", path={"spaceId": SPACE})
    assert raised.value.code == "TRANSPORT_ERROR"
    assert "ConnectError" in raised.value.message


# -- choosing the sender -------------------------------------------------------


async def test_the_configured_agent_user_sends(make_client: ClientFactory) -> None:
    client = make_client(agent_user_id="pho_usr_fixed")
    assert await client.resolve_sender(SPACE) == "pho_usr_fixed"


async def test_the_agent_user_in_the_space_sends(photon: respx.MockRouter, client: PhotonClient) -> None:
    photon.get(api_url(f"/spaces/{SPACE}")).respond(json=space_json())
    users = photon.get(api_url("/users")).respond(
        json=page([user_json(HUMAN), user_json(LINE, kind="agent"), user_json("pho_usr_other", kind="agent")])
    )
    assert await client.resolve_sender(SPACE) == LINE
    assert await client.resolve_sender(SPACE) == LINE
    assert users.call_count == 1


async def test_released_lines_are_not_candidates(photon: respx.MockRouter, client: PhotonClient) -> None:
    photon.get(api_url("/spaces/pho_spc_new")).respond(json=space_json("pho_spc_new", participant_ids=(HUMAN,)))
    photon.get(api_url("/users")).respond(
        json=page(
            [
                user_json("pho_usr_old", kind="agent", resource_id="res_old"),
                user_json(LINE, kind="agent", resource_id="res_new"),
            ]
        )
    )
    photon.get(api_url("/platforms/resources")).respond(json={"resources": [{"id": "res_new"}]})
    assert await client.resolve_sender("pho_spc_new") == LINE


async def test_an_unknown_sender_is_reported(photon: respx.MockRouter, client: PhotonClient) -> None:
    photon.get(api_url(f"/spaces/{SPACE}")).respond(json=space_json(participant_ids=(HUMAN,)))
    photon.get(api_url("/users")).respond(json=page([user_json("a", kind="agent"), user_json("b", kind="agent")]))
    with pytest.raises(PhotonToolError) as raised:
        await client.resolve_sender(SPACE)
    assert raised.value.code == "SENDER_UNRESOLVED"


async def test_imessage_spaces_list_our_line_first(photon: respx.MockRouter, client: PhotonClient) -> None:
    photon.get(api_url("/users")).respond(json=page([user_json(LINE, kind="agent")]))
    route = photon.post(api_url("/spaces")).respond(json=space_json())
    await client.create_or_get_space("imessage", [HUMAN], idempotency_key="space-1")
    body = json.loads(route.calls.last.request.content)
    assert body["participantIds"] == [LINE, HUMAN]
    assert route.calls.last.request.headers["idempotency-key"] == "space-1"


async def test_async_space_creation_202_raises_pending_tool_error(
    photon: respx.MockRouter, make_client: ClientFactory
) -> None:
    client = make_client(agent_user_id=LINE)
    photon.post(api_url("/spaces")).respond(202)
    with pytest.raises(PhotonToolError) as raised:
        await client.create_or_get_space("imessage", [HUMAN, "pho_usr_alice"], idempotency_key="space-202")
    assert raised.value.code == "SPACE_CREATION_PENDING"
    assert raised.value.status == 202


# -- sending -------------------------------------------------------------------


async def test_attachments_upload_with_keys_derived_from_the_send(
    photon: respx.MockRouter, make_client: ClientFactory
) -> None:
    client = make_client(agent_user_id=LINE)
    uploads = photon.post(api_url("/attachments")).respond(
        201,
        json={
            "id": "pho_att_1",
            "contentType": "image/png",
            "sizeBytes": 3,
            "projectId": PROJECT,
            "createdAt": "x",
            "updatedAt": "x",
        },
    )
    send = photon.post(api_url("/messages")).respond(202, json=message_json())
    file = PreparedAttachment(b"png", "image/png", "a.png", "ab" * 32)
    await client.send(SPACE, MessageContent.prepare("hi", attachments=[file]), idempotency_key="send-1")
    assert uploads.calls.last.request.headers["idempotency-key"] == "send-1.att.0." + "ab" * 8
    body = json.loads(send.calls.last.request.content)
    assert body["senderId"] == LINE
    assert body["content"] == {
        "type": "group",
        "parts": [
            {"type": "text", "text": "hi", "format": "plain"},
            {"type": "attachment", "attachmentId": "pho_att_1"},
        ],
    }
    assert send.calls.last.request.headers["idempotency-key"] == "send-1"


async def test_idempotency_keys_are_passed_by_field_name_not_header_alias(
    photon: respx.MockRouter, make_client: ClientFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = make_client(agent_user_id=LINE)
    photon.post(api_url("/spaces")).respond(json=space_json())
    photon.post(api_url("/attachments")).respond(201, json={"id": "pho_att_1"})
    photon.post(api_url("/messages")).respond(202, json=message_json())
    headers: dict[str, dict[str, str]] = {}
    build = client._input  # pyright: ignore[reportPrivateUsage]

    def spy(operation: str, parts: Mapping[str, Any]) -> Any:
        if "headers" in parts:
            headers[operation] = dict(parts["headers"])
        return build(operation, parts)

    monkeypatch.setattr(client, "_input", spy)
    await client.create_or_get_space("imessage", [HUMAN], idempotency_key="space-1")
    file = PreparedAttachment(b"png", "image/png", "a.png", "ab" * 32)
    await client.send(SPACE, MessageContent.prepare("hi", attachments=[file]), idempotency_key="send-1")
    assert set(headers) == {"create_or_get_space", "upload_attachment", "send_message"}
    assert all(list(sent) == ["idempotency_key"] for sent in headers.values())


async def test_a_refused_group_gets_a_hint_to_split_it(photon: respx.MockRouter, make_client: ClientFactory) -> None:
    client = make_client(agent_user_id=LINE)
    photon.post(api_url("/attachments")).respond(201, json={"id": "pho_att_1"})
    photon.post(api_url("/messages")).mock(return_value=problem(422, "UNSUPPORTED_CONTENT"))
    file = PreparedAttachment(b"png", "image/png", "a.png", "ab" * 32)
    with pytest.raises(PhotonToolError) as raised:
        await client.send(SPACE, MessageContent.prepare("hi", attachments=[file]), idempotency_key="k")
    assert raised.value.hint is not None and "separately" in raised.value.hint


async def test_api_errors_name_the_request_id(photon: respx.MockRouter, client: PhotonClient) -> None:
    response = problem(403, "SHARED_LINE_INBOUND_REQUIRED")
    response.headers["x-request-id"] = "pho_req_123"
    photon.get(api_url(f"/spaces/{SPACE}")).mock(return_value=response)
    with pytest.raises(PhotonToolError) as raised:
        await client.request("get_space", path={"spaceId": SPACE})
    assert raised.value.request_id == "pho_req_123"
    assert str(raised.value).endswith("(request pho_req_123)")


async def test_remediation_hint_is_scrubbed(photon: respx.MockRouter, client: PhotonClient) -> None:
    photon.get(api_url(f"/spaces/{SPACE}")).mock(
        return_value=problem(400, "BAD", "bad", remediation=f"Rotate {API_KEY}")
    )
    with pytest.raises(PhotonToolError) as raised:
        await client.request("get_space", path={"spaceId": SPACE})
    assert raised.value.hint is not None
    assert API_KEY not in raised.value.hint
    assert "[REDACTED]" in raised.value.hint


async def test_a_remediation_object_becomes_its_action_and_link(photon: respx.MockRouter, client: PhotonClient) -> None:
    remediation = {
        "action": "Wait a moment, then retry.",
        "documentation": "https://photon.codes/docs/problems/rate-limited",
    }
    photon.get(api_url(f"/spaces/{SPACE}")).mock(
        return_value=problem(429, "RATE_LIMITED", "Too many requests.", remediation=remediation)
    )
    with pytest.raises(PhotonToolError) as raised:
        await client.request("get_space", path={"spaceId": SPACE})
    assert raised.value.hint == "Wait a moment, then retry. See https://photon.codes/docs/problems/rate-limited"


@pytest.mark.parametrize("status, code", [(400, "INVALID_API_VERSION"), (410, "RETIRED_API_VERSION")])
async def test_api_version_errors_keep_their_code(
    photon: respx.MockRouter, client: PhotonClient, status: int, code: str
) -> None:
    response = problem(status, code, "Photon-Version is not supported.", supportedVersions=["2026-07-01"])
    response.headers["x-request-id"] = "pho_req_version"
    photon.get(api_url(f"/spaces/{SPACE}")).mock(return_value=response)
    with pytest.raises(PhotonToolError) as raised:
        await client.request("get_space", path={"spaceId": SPACE})
    assert (raised.value.code, raised.value.status, raised.value.request_id) == (code, status, "pho_req_version")
    assert not is_retryable(raised.value)


async def test_resolve_sender_refreshes_when_cached_space_has_multiple_candidates(
    photon: respx.MockRouter, client: PhotonClient
) -> None:
    photon.get(api_url(f"/spaces/{SPACE}")).respond(json=space_json(participant_ids=("pho_usr_old", LINE, HUMAN)))
    photon.get(api_url("/users")).mock(
        side_effect=[
            httpx.Response(
                200,
                json=page(
                    [
                        user_json("pho_usr_old", kind="agent", resource_id="res_old"),
                        user_json(LINE, kind="agent", resource_id="res_new"),
                    ]
                ),
            ),
            httpx.Response(
                200,
                json=page(
                    [
                        user_json("pho_usr_old", kind="agent", resource_id="res_old"),
                        user_json(LINE, kind="agent", resource_id="res_new"),
                    ]
                ),
            ),
        ]
    )
    photon.get(api_url("/platforms/resources")).mock(
        side_effect=[
            httpx.Response(200, json={"resources": [{"id": "res_old"}, {"id": "res_new"}]}),
            httpx.Response(200, json={"resources": [{"id": "res_new"}]}),
        ]
    )
    assert await client.resolve_sender(SPACE) == LINE


async def test_pagination_stops_on_repeated_page_token(photon: respx.MockRouter, client: PhotonClient) -> None:
    users = photon.get(api_url("/users")).respond(json=page([user_json(LINE, kind="agent")], next_page_token="loop"))
    photon.get(api_url(f"/spaces/{SPACE}")).respond(json=space_json())
    assert await client.resolve_sender(SPACE) == LINE
    assert users.call_count == 2
