"""allowed_recipients: nobody off the list is messaged, whichever way a send goes out."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

import pytest
import respx
from pydantic_ai import Agent, DeferredToolRequests
from pydantic_ai.messages import ToolReturnPart
from pydantic_ai.tools import ToolApproved
from support import (
    HUMAN,
    LINE,
    SPACE,
    api_url,
    event_json,
    message_json,
    scripted,
    space_json,
    tool_results,
    user_json,
)

from pydantic_ai_photon import (
    InboundProcessor,
    PhotonCapability,
    PhotonClient,
    PhotonToolset,
    PhotonWebhookEvent,
    allow_inbound_space_replies,
)

BOB = "+15551112222"
EVE = "pho_usr_eve"
EVE_HANDLE = "+15559998888"
OTHER_SPACE = "pho_spc_other"
SEND = ("send_message", {"space_id": SPACE, "text": "hi"})


@pytest.fixture
def fixed(client: PhotonClient) -> PhotonClient:
    client._agent_user_id = LINE  # pyright: ignore[reportPrivateUsage]
    return client


@pytest.fixture
def send(photon: respx.MockRouter) -> respx.Route:
    """Bob is in SPACE, Eve in OTHER_SPACE."""
    photon.get(api_url(f"/users/{LINE}")).respond(json=user_json(LINE, kind="agent", handle="+15550000000"))
    photon.get(api_url(f"/users/{HUMAN}")).respond(json=user_json(HUMAN, handle=BOB))
    photon.get(api_url(f"/users/{EVE}")).respond(json=user_json(EVE, handle=EVE_HANDLE))
    photon.get(api_url(f"/spaces/{SPACE}")).respond(json=space_json())
    photon.get(api_url(f"/spaces/{OTHER_SPACE}")).respond(json=space_json(OTHER_SPACE, [LINE, EVE]))
    return photon.post(api_url("/messages")).respond(202, json=message_json())


def agent_for(toolset: PhotonToolset[None], *calls: tuple[str, dict[str, Any]]) -> Agent[None, Any]:
    return Agent[None, Any](
        scripted(*calls), deps_type=type(None), toolsets=[toolset], output_type=[str, DeferredToolRequests]
    )


def refusal(result: Any) -> str:
    part = tool_results(result.all_messages())[0]
    assert isinstance(part, ToolReturnPart) and part.outcome == "failed", part
    assert "RECIPIENT_NOT_ALLOWED" in str(part.content)
    return str(part.content)


def email_space(photon: respx.MockRouter) -> None:
    photon.get(api_url(f"/spaces/{SPACE}")).respond(json=space_json(platform="email"))
    photon.get(api_url(f"/users/{LINE}")).respond(
        json=user_json(LINE, kind="agent", platform="email", handle="agent@example.com")
    )
    photon.get(api_url(f"/users/{HUMAN}")).respond(json=user_json(HUMAN, platform="email", handle="bob@example.com"))


# -- configuration ---------------------------------------------------------------


@pytest.mark.parametrize("handles", [BOB, ["  "]], ids=["a-string", "an-empty-handle"])
def test_a_mistyped_list_is_rejected(fixed: PhotonClient, handles: Any) -> None:
    with pytest.raises(ValueError, match="allowed_recipients"):
        PhotonCapability[None](client=fixed, allowed_recipients=handles)


async def test_a_spec_can_set_the_list(photon_env: None, send: respx.Route) -> None:
    options = {"allowed_recipients": [EVE_HANDLE], "approval_policy": False}
    spec = {"model": "test", "capabilities": [{"PhotonCapability": options}]}
    agent = Agent.from_spec(spec, custom_capability_types=[PhotonCapability])
    with agent.override(model=scripted(SEND)):
        refusal(await agent.run("text bob"))
    assert not send.called


# -- sends -----------------------------------------------------------------------


@pytest.mark.parametrize("allowed", [[BOB], ["+1 (555) 111-2222"], [EVE_HANDLE, BOB]])
async def test_people_on_the_list_are_messaged(fixed: PhotonClient, send: respx.Route, allowed: list[str]) -> None:
    toolset = PhotonToolset[None](fixed, approval_policy=False, allowed_recipients=allowed)
    result = await agent_for(toolset, SEND).run("text bob")
    assert result.output == "done"
    assert "email" not in json.loads(send.calls.last.request.content)


@pytest.mark.parametrize("allowed", [[EVE_HANDLE], []], ids=["someone-else", "nobody"])
async def test_people_off_the_list_are_not_messaged(fixed: PhotonClient, send: respx.Route, allowed: list[str]) -> None:
    toolset = PhotonToolset[None](fixed, approval_policy=False, allowed_recipients=allowed)
    assert BOB in refusal(await agent_for(toolset, SEND).run("text bob"))
    assert not send.called


async def test_a_refused_send_does_not_ask_for_approval(fixed: PhotonClient, send: respx.Route) -> None:
    result = await agent_for(PhotonToolset[None](fixed, allowed_recipients=[EVE_HANDLE]), SEND).run("text bob")
    assert result.output == "done"
    refusal(result)


async def test_an_approver_cannot_redirect_a_send_off_the_list(fixed: PhotonClient, send: respx.Route) -> None:
    agent = agent_for(PhotonToolset[None](fixed, allowed_recipients=[BOB]), SEND)
    paused = await agent.run("text bob")
    assert isinstance(paused.output, DeferredToolRequests)
    redirected = ToolApproved(override_args={"space_id": OTHER_SPACE, "text": "hi"})
    resumed = await agent.run(
        conversation=paused.conversation,
        deferred_tool_results=paused.output.build_results(approvals={"call_0": redirected}),
    )
    assert EVE_HANDLE in refusal(resumed)
    assert not send.called


async def test_a_group_needs_everyone_on_the_list(
    photon: respx.MockRouter, fixed: PhotonClient, send: respx.Route
) -> None:
    """Eve joined after the space was cached, so only a fresh read sees her."""
    await fixed.space(SPACE)
    photon.get(api_url(f"/spaces/{SPACE}")).respond(json=space_json(participant_ids=[LINE, HUMAN, EVE]))
    toolset = PhotonToolset[None](fixed, approval_policy=False, allowed_recipients=[BOB])
    message = refusal(await agent_for(toolset, SEND).run("text the group"))
    assert EVE_HANDLE in message and BOB not in message
    assert not send.called


async def test_a_space_without_known_people_is_refused(
    photon: respx.MockRouter, fixed: PhotonClient, send: respx.Route
) -> None:
    photon.get(api_url(f"/spaces/{SPACE}")).respond(json=space_json(participant_ids=[LINE]))
    toolset = PhotonToolset[None](fixed, approval_policy=False, allowed_recipients=[BOB])
    refusal(await agent_for(toolset, SEND).run("text bob"))
    assert not send.called


# -- email -----------------------------------------------------------------------


async def test_an_email_goes_only_to_the_checked_people(
    photon: respx.MockRouter, fixed: PhotonClient, send: respx.Route
) -> None:
    """Without an explicit To and Cc, Photon would also use the answered email's Reply-To and Cc."""
    email_space(photon)
    toolset = PhotonToolset[None](fixed, approval_policy=False, allowed_recipients=["Bob@Example.com"])
    await agent_for(toolset, SEND).run("reply")
    assert json.loads(send.calls.last.request.content)["email"] == {"to": [{"address": "bob@example.com"}], "cc": []}


async def test_an_allowed_copy_is_not_repeated_in_to(
    photon: respx.MockRouter, fixed: PhotonClient, send: respx.Route
) -> None:
    """Photon refuses an address that appears in two roles."""
    email_space(photon)
    toolset = PhotonToolset[None](
        fixed, approval_policy=False, allowed_recipients=["bob@example.com", "sam@example.com"]
    )
    copies = {"subject": "Hi", "cc": ["bob@example.com"], "bcc": ["sam@example.com"]}
    await agent_for(toolset, ("send_message", {**SEND[1], "email": copies})).run("reply")
    assert json.loads(send.calls.last.request.content)["email"] == {
        "subject": "Hi",
        "to": [],
        "cc": [{"address": "bob@example.com"}],
        "bcc": [{"address": "sam@example.com"}],
    }


@pytest.mark.parametrize("field", ["cc", "bcc", "reply_to"])
@pytest.mark.parametrize("approval", [True, False])
async def test_email_addresses_have_to_be_on_the_list(
    photon: respx.MockRouter, fixed: PhotonClient, send: respx.Route, field: str, approval: bool
) -> None:
    email_space(photon)
    toolset = PhotonToolset[None](fixed, approval_policy=approval, allowed_recipients=["bob@example.com"])
    call = ("send_message", {**SEND[1], "email": {field: ["eve@example.com"]}})
    assert "eve@example.com" in refusal(await agent_for(toolset, call).run("reply"))
    assert not send.called


# -- finding people and opening conversations ------------------------------------


async def test_users_off_the_list_are_not_created(
    photon: respx.MockRouter, fixed: PhotonClient, send: respx.Route
) -> None:
    create = photon.post(api_url("/users")).respond(json=user_json(EVE, handle=EVE_HANDLE))
    toolset = PhotonToolset[None](fixed, allowed_recipients=[BOB])
    call = ("create_or_get_user", {"platform": "imessage", "handle": EVE_HANDLE})
    refusal(await agent_for(toolset, call).run("find eve"))
    assert not create.called


async def test_conversations_with_people_off_the_list_are_not_opened(
    photon: respx.MockRouter, fixed: PhotonClient, send: respx.Route
) -> None:
    create = photon.post(api_url("/spaces")).respond(json=space_json())
    toolset = PhotonToolset[None](fixed, allowed_recipients=[BOB])
    call = ("create_or_get_space", {"platform": "imessage", "participant_ids": [HUMAN, EVE]})
    refusal(await agent_for(toolset, call).run("open a group"))
    assert not create.called
    allowed = ("create_or_get_space", {"platform": "imessage", "participant_ids": [HUMAN]})
    await agent_for(toolset, allowed).run("open a chat")
    assert create.called


# -- automatic replies -----------------------------------------------------------


@pytest.mark.parametrize("allowed, replies", [([BOB], True), ([EVE_HANDLE], False)], ids=["on", "off"])
async def test_automatic_replies_follow_the_list(
    fixed: PhotonClient,
    send: respx.Route,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    allowed: list[str],
    replies: bool,
) -> None:
    caplog.set_level(logging.INFO, logger="pydantic_ai_photon.webhook")
    capability = PhotonCapability[None](
        client=fixed, approval_policy=allow_inbound_space_replies(), allowed_recipients=allowed
    )
    agent = Agent[None, Any](
        scripted(final="hello"),
        deps_type=type(None),
        capabilities=[capability],
        output_type=[str, DeferredToolRequests],
    )
    inbound = InboundProcessor(
        agent, client=fixed, database=tmp_path / "app.db", batch_window=0, reply_check_after=None
    )
    async with inbound:
        await inbound.submit(PhotonWebhookEvent.from_payload(event_json("hi")))
        while inbound._batches:  # pyright: ignore[reportPrivateUsage]
            await asyncio.sleep(0.01)
    assert send.called is replies
    assert ("automatic reply refused by allowed_recipients" in caplog.text) is not replies
