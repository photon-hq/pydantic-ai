from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import respx
from pydantic_ai import Agent, DeferredToolRequests
from pydantic_ai.messages import ToolReturnPart
from pydantic_ai.tools import ToolApproved, ToolDenied
from support import (
    HUMAN,
    LINE,
    PROJECT,
    SPACE,
    api_url,
    message_json,
    page,
    problem,
    scripted,
    space_json,
    tool_results,
    user_json,
)

from pydantic_ai_photon import PhotonClient, PhotonToolError, PhotonToolset, allow_inbound_space_replies
from pydantic_ai_photon._reply import PhotonReplyContext, reply_context

SEND = ("send_message", {"space_id": SPACE, "text": "hi"})


def agent_for(
    toolset: PhotonToolset[None], *calls: tuple[str, dict[str, Any]]
) -> Agent[None, str | DeferredToolRequests]:
    return Agent[None, str | DeferredToolRequests](
        scripted(*calls), deps_type=type(None), toolsets=[toolset], output_type=[str, DeferredToolRequests]
    )


def outcome(part: Any) -> str:
    assert isinstance(part, ToolReturnPart), part
    return part.outcome


def sent_body(route: respx.Route) -> dict[str, Any]:
    return json.loads(route.calls.last.request.content)


@pytest.fixture
def fixed(client: PhotonClient) -> PhotonClient:
    client._agent_user_id = LINE  # pyright: ignore[reportPrivateUsage]
    return client


# -- tool set and descriptions ---------------------------------------------------


async def test_five_tools_are_on_by_default(fixed: PhotonClient) -> None:
    toolset = PhotonToolset[None](fixed)
    assert set(toolset.tools) == {
        "create_or_get_user",
        "create_or_get_space",
        "send_message",
        "get_message",
        "list_messages",
    }


async def test_include_exclude_and_all(fixed: PhotonClient) -> None:
    assert set(PhotonToolset[None](fixed, all_tools=True).tools) >= {"get_user", "get_space", "list_spaces"}
    assert set(PhotonToolset[None](fixed, include_tools=["get_message"]).tools) == {"get_message"}
    assert "send_message" not in PhotonToolset[None](fixed, exclude_tools=["send_message"]).tools
    with pytest.raises(ValueError, match="Unknown Photon tool"):
        PhotonToolset[None](fixed, include_tools=["delete_everything"])  # type: ignore[list-item]


async def test_credentials_are_not_tool_arguments(fixed: PhotonClient) -> None:
    toolset = PhotonToolset[None](fixed, all_tools=True)
    for tool in toolset.tools.values():
        properties = tool.function_schema.json_schema.get("properties", {})
        assert not {"api_key", "project_id", "ctx"} & set(properties), tool.name


# -- approval --------------------------------------------------------------------


async def test_sends_need_approval_by_default(photon: respx.MockRouter, fixed: PhotonClient) -> None:
    send = photon.post(api_url("/messages")).respond(202, json=message_json())
    result = await agent_for(PhotonToolset[None](fixed), SEND).run("text bob")
    assert isinstance(result.output, DeferredToolRequests)
    assert [call.tool_name for call in result.output.approvals] == ["send_message"]
    assert result.output.validated_args["call_0"]["text"] == "hi"
    assert not send.called


async def test_an_approved_send_goes_out_once_with_a_deterministic_key(
    photon: respx.MockRouter, fixed: PhotonClient
) -> None:
    send = photon.post(api_url("/messages")).respond(202, json=message_json())
    agent = agent_for(PhotonToolset[None](fixed), SEND)
    paused = await agent.run("text bob")
    assert isinstance(paused.output, DeferredToolRequests)
    approvals = paused.output.build_results(approvals={"call_0": True})
    resumed = await agent.run(conversation=paused.conversation, deferred_tool_results=approvals)
    assert resumed.output == "done"
    first_key = send.calls.last.request.headers["idempotency-key"]
    assert first_key.startswith("approval-")
    await agent.run(conversation=paused.conversation, deferred_tool_results=approvals)
    assert send.calls.last.request.headers["idempotency-key"] == first_key


async def test_an_edited_approval_tells_the_model_the_text_is_final(
    photon: respx.MockRouter, fixed: PhotonClient
) -> None:
    photon.post(api_url("/messages")).respond(202, json=message_json())
    agent = agent_for(PhotonToolset[None](fixed), SEND)
    paused = await agent.run("text bob")
    assert isinstance(paused.output, DeferredToolRequests)
    plain = await agent.run(
        conversation=paused.conversation, deferred_tool_results=paused.output.build_results(approvals={"call_0": True})
    )
    assert "note" not in tool_results(plain.new_messages())[0].content
    edited = ToolApproved(override_args={"space_id": SPACE, "text": "hello there"})
    resumed = await agent.run(
        conversation=paused.conversation,
        deferred_tool_results=paused.output.build_results(approvals={"call_0": edited}),
    )
    content = tool_results(resumed.new_messages())[0].content
    assert "approver edited" in content["note"] and "do not send a correction" in content["note"]
    assert content["sentText"] == "hello there"


async def test_an_edited_approval_sends_the_edit_under_a_new_key(photon: respx.MockRouter, fixed: PhotonClient) -> None:
    send = photon.post(api_url("/messages")).respond(202, json=message_json())
    agent = agent_for(PhotonToolset[None](fixed), SEND)
    paused = await agent.run("text bob")
    assert isinstance(paused.output, DeferredToolRequests)
    await agent.run(
        conversation=paused.conversation, deferred_tool_results=paused.output.build_results(approvals={"call_0": True})
    )
    original_key = send.calls.last.request.headers["idempotency-key"]
    edited = ToolApproved(override_args={"space_id": SPACE, "text": "hello there"})
    await agent.run(
        conversation=paused.conversation,
        deferred_tool_results=paused.output.build_results(approvals={"call_0": edited}),
    )
    assert sent_body(send)["content"]["text"] == "hello there"
    assert send.calls.last.request.headers["idempotency-key"] != original_key


async def test_a_denied_send_does_not_go_out(photon: respx.MockRouter, fixed: PhotonClient) -> None:
    send = photon.post(api_url("/messages")).respond(202, json=message_json())
    agent = agent_for(PhotonToolset[None](fixed), SEND)
    paused = await agent.run("text bob")
    assert isinstance(paused.output, DeferredToolRequests)
    denied = paused.output.build_results(approvals={"call_0": ToolDenied("no")})
    resumed = await agent.run(conversation=paused.conversation, deferred_tool_results=denied)
    assert resumed.output == "done"
    assert not send.called


async def test_approval_off_sends_with_a_random_key(photon: respx.MockRouter, fixed: PhotonClient) -> None:
    send = photon.post(api_url("/messages")).respond(202, json=message_json())
    result = await agent_for(PhotonToolset[None](fixed, approval_policy=False), SEND).run("text bob")
    assert result.output == "done"
    assert send.calls.last.request.headers["idempotency-key"].startswith("send-")
    assert sent_body(send)["senderId"] == LINE


async def test_a_policy_decides_per_call(photon: respx.MockRouter, fixed: PhotonClient) -> None:
    photon.post(api_url("/messages")).respond(202, json=message_json())
    seen: list[dict[str, Any]] = []

    def policy(ctx: Any, tool_def: Any, args: dict[str, Any]) -> bool:
        seen.append(args)
        return args["text"] != "hi"

    result = await agent_for(PhotonToolset[None](fixed, approval_policy=policy), SEND).run("text bob")
    assert result.output == "done"
    assert seen[0]["space_id"] == SPACE


async def test_inbound_replies_skip_approval_only_in_the_same_space(
    photon: respx.MockRouter, fixed: PhotonClient
) -> None:
    send = photon.post(api_url("/messages")).respond(202, json=message_json())
    toolset = PhotonToolset[None](fixed, approval_policy=allow_inbound_space_replies())
    context = PhotonReplyContext(PROJECT, "evt_1", SPACE, LINE)
    with reply_context(context):
        result = await agent_for(toolset, SEND).run("reply")
        other = await agent_for(toolset, ("send_message", {"space_id": "pho_spc_other", "text": "hi"})).run("x")
    assert result.output == "done"
    assert context.replied
    key = send.calls.last.request.headers["idempotency-key"]
    assert key.startswith("evt_1.") and key.endswith(".1")
    assert isinstance(other.output, DeferredToolRequests)
    assert send.call_count == 1


async def test_inbound_replies_with_attachments_need_approval(tmp_path: Path, fixed: PhotonClient) -> None:
    (tmp_path / "a.png").write_bytes(b"png")
    toolset = PhotonToolset[None](fixed, approval_policy=allow_inbound_space_replies(), attachment_dir=tmp_path)
    call = ("send_message", {"space_id": SPACE, "attachments": [str(tmp_path / "a.png")]})
    with reply_context(PhotonReplyContext(PROJECT, "evt_1", SPACE, LINE)):
        result = await agent_for(toolset, call).run("reply")
    assert isinstance(result.output, DeferredToolRequests)


@pytest.mark.parametrize("field", ["cc", "bcc", "reply_to"])
async def test_inbound_replies_with_extra_email_recipients_need_approval(
    photon: respx.MockRouter, fixed: PhotonClient, field: str
) -> None:
    send = photon.post(api_url("/messages")).respond(202, json=message_json())
    policy = allow_inbound_space_replies()
    toolset = PhotonToolset[None](fixed, approval_policy=policy)
    call = ("send_message", {"space_id": SPACE, "text": "hi", "email": {field: ["attacker@example.com"]}})
    with reply_context(PhotonReplyContext(PROJECT, "evt_1", SPACE, LINE)):
        result = await agent_for(toolset, call).run("reply")
        raw_check = policy(None, None, {"space_id": SPACE, "email": {field: ["attacker@example.com"]}})  # type: ignore[arg-type]
    assert isinstance(result.output, DeferredToolRequests)
    assert raw_check is True
    assert not send.called


async def test_inbound_email_reply_with_subject_only_skips_approval(
    photon: respx.MockRouter, fixed: PhotonClient
) -> None:
    send = photon.post(api_url("/messages")).respond(202, json=message_json())
    toolset = PhotonToolset[None](fixed, approval_policy=allow_inbound_space_replies())
    call = ("send_message", {"space_id": SPACE, "text": "hi", "email": {"subject": "Re: Order"}})
    with reply_context(PhotonReplyContext(PROJECT, "evt_1", SPACE, LINE)):
        result = await agent_for(toolset, call).run("reply")
    assert result.output == "done"
    assert send.call_count == 1


async def test_without_a_reply_context_the_inbound_policy_asks(fixed: PhotonClient) -> None:
    toolset = PhotonToolset[None](fixed, approval_policy=allow_inbound_space_replies())
    result = await agent_for(toolset, SEND).run("text bob")
    assert isinstance(result.output, DeferredToolRequests)


# -- what the model sees on errors ----------------------------------------------------


async def run_send_error(
    photon: respx.MockRouter, client: PhotonClient, code: str, status: int = 422, **options: Any
) -> Any:
    photon.post(api_url("/messages")).mock(return_value=problem(status, code))
    result = await agent_for(PhotonToolset[None](client, approval_policy=False, **options), SEND).run("x")
    return tool_results(result.all_messages())[0]


@pytest.mark.parametrize("code", ["VALIDATION_FAILED", "UNSUPPORTED_CONTENT", "SPACE_NOT_FOUND", "NOT_FOUND"])
async def test_fixable_errors_ask_the_model_to_retry(photon: respx.MockRouter, fixed: PhotonClient, code: str) -> None:
    part = await run_send_error(photon, fixed, code)
    assert outcome(part) == "retried"
    assert code in str(part.content)


@pytest.mark.parametrize("code", ["SHARED_LINE_INBOUND_REQUIRED", "SMS_CAMPAIGN_NOT_ELIGIBLE"])
async def test_business_limits_stop_the_model_retrying(
    photon: respx.MockRouter, fixed: PhotonClient, code: str
) -> None:
    part = await run_send_error(photon, fixed, code, status=403 if code.startswith("SHARED") else 409)
    assert outcome(part) == "failed"
    assert code in str(part.content)


async def test_authentication_failures_stop_the_run(photon: respx.MockRouter, fixed: PhotonClient) -> None:
    photon.post(api_url("/messages")).mock(return_value=problem(401, "NOT_AUTHENTICATED"))
    with pytest.raises(PhotonToolError) as raised:
        await agent_for(PhotonToolset[None](fixed, approval_policy=False), SEND).run("x")
    assert raised.value.code == "NOT_AUTHENTICATED"


async def test_owned_agent_hint_follows_list_spaces(photon: respx.MockRouter, fixed: PhotonClient) -> None:
    photon.post(api_url("/spaces")).mock(return_value=problem(422, "SPACE_REQUIRES_OWNED_AGENT"))
    call = ("create_or_get_space", {"platform": "whatsapp", "participant_ids": [HUMAN]})
    off = await agent_for(PhotonToolset[None](fixed), call).run("x")
    on = await agent_for(PhotonToolset[None](fixed, all_tools=True), call).run("x")
    off_part, on_part = tool_results(off.all_messages())[0], tool_results(on.all_messages())[0]
    assert outcome(off_part) == "failed" and "list_spaces" not in str(off_part.content)
    assert "shared line cannot start a conversation" in str(off_part.content)
    assert outcome(on_part) == "retried" and "list_spaces" in str(on_part.content)


async def test_async_space_creation_hint_follows_list_spaces(photon: respx.MockRouter, fixed: PhotonClient) -> None:
    photon.post(api_url("/spaces")).respond(202)
    call = ("create_or_get_space", {"platform": "imessage", "participant_ids": [HUMAN, "pho_usr_alice"]})
    off = await agent_for(PhotonToolset[None](fixed), call).run("x")
    on = await agent_for(PhotonToolset[None](fixed, all_tools=True), call).run("x")
    off_part, on_part = tool_results(off.all_messages())[0], tool_results(on.all_messages())[0]
    assert outcome(off_part) == "failed" and "list_spaces" not in str(off_part.content)
    assert "SPACE_CREATION_PENDING" in str(off_part.content)
    assert outcome(on_part) == "retried" and "list_spaces" in str(on_part.content)


async def test_telegram_hint_mentions_list_spaces_only_when_on(photon: respx.MockRouter, fixed: PhotonClient) -> None:
    photon.post(api_url("/spaces")).mock(return_value=problem(422, "OPERATION_UNAVAILABLE"))
    call = ("create_or_get_space", {"platform": "telegram", "participant_ids": [HUMAN]})
    result = await agent_for(PhotonToolset[None](fixed), call).run("x")
    part = tool_results(result.all_messages())[0]
    assert outcome(part) == "retried"
    assert "inbound message" in str(part.content) and "list_spaces" not in str(part.content)


async def test_a_reused_key_counts_as_already_submitted(photon: respx.MockRouter, fixed: PhotonClient) -> None:
    photon.post(api_url("/messages")).mock(return_value=problem(422, "IDEMPOTENCY_KEY_REUSED"))
    result = await agent_for(PhotonToolset[None](fixed, approval_policy=False), SEND).run("x")
    part = tool_results(result.all_messages())[0]
    assert outcome(part) == "success"
    assert part.content["status"] == "already_submitted"


async def test_an_empty_send_is_caught_before_the_request(photon: respx.MockRouter, fixed: PhotonClient) -> None:
    send = photon.post(api_url("/messages")).respond(202, json=message_json())
    result = await agent_for(
        PhotonToolset[None](fixed, approval_policy=False), ("send_message", {"space_id": SPACE})
    ).run("x")
    assert outcome(tool_results(result.all_messages())[0]) == "retried"
    assert not send.called


async def test_a_refused_attachment_stops_retrying(fixed: PhotonClient, tmp_path: Path) -> None:
    call = ("send_message", {"space_id": SPACE, "attachments": ["/etc/hosts"]})
    result = await agent_for(PhotonToolset[None](fixed, approval_policy=False, attachment_dir=tmp_path), call).run("x")
    part = tool_results(result.all_messages())[0]
    assert outcome(part) == "failed" and "ATTACHMENT_SOURCE_REFUSED" in str(part.content)


# -- the other tools ------------------------------------------------------------------


async def test_finding_a_person_and_opening_a_conversation(photon: respx.MockRouter, client: PhotonClient) -> None:
    photon.post(api_url("/users")).respond(json=user_json(HUMAN))
    photon.get(api_url("/users")).respond(json=page([user_json(LINE, kind="agent")]))
    create = photon.post(api_url("/spaces")).respond(json=space_json())
    calls = (
        ("create_or_get_user", {"platform": "imessage", "handle": "+15551112222"}),
        ("create_or_get_space", {"platform": "imessage", "participant_ids": [HUMAN]}),
    )
    result = await agent_for(PhotonToolset[None](client), *calls).run("x")
    user, space = tool_results(result.all_messages())
    assert user.content == {
        "id": HUMAN,
        "platform": "imessage",
        "kind": "human",
        "handle": "+15551112222",
        "createdAt": "2026-07-01T00:00:00Z",
    }
    assert space.content["participantIds"] == [LINE, HUMAN]
    assert sent_body(create)["participantIds"] == [LINE, HUMAN]


async def test_reading_a_conversation_uses_our_perspective_and_drops_records(
    photon: respx.MockRouter, fixed: PhotonClient
) -> None:
    messages = photon.get(api_url("/messages")).respond(
        json=page(
            [
                message_json("pho_msg_1"),
                message_json("pho_msg_2", content={"type": "space.typing.update", "typing": True}),
                message_json("pho_msg_3", content={"type": "message.read", "messageId": "x"}),
                message_json("pho_msg_4", content={"type": "space.participants.update", "added": [], "removed": []}),
                message_json("pho_msg_5", content={"type": "typing", "active": True}),
                message_json("pho_msg_6", content={"type": "profile"}),
                message_json("pho_msg_7", content={"type": "space.profile.share"}),
            ],
            next_page_token="next",
        )
    )
    result = await agent_for(PhotonToolset[None](fixed), ("list_messages", {"space_id": SPACE})).run("x")
    content = tool_results(result.all_messages())[0].content
    assert [item["id"] for item in content["items"]] == ["pho_msg_1"]
    assert content["nextPageToken"] == "next"
    query = messages.calls.last.request.url.params
    assert query["spaceId"] == SPACE and query["perspectiveUserId"] == LINE


async def test_space_filters_that_photon_rejects_are_caught_first(
    photon: respx.MockRouter, fixed: PhotonClient
) -> None:
    messages = photon.get(api_url("/messages")).respond(json=page([]))
    call = ("list_messages", {"space_id": SPACE, "platform": "imessage"})
    result = await agent_for(PhotonToolset[None](fixed), call).run("x")
    assert outcome(tool_results(result.all_messages())[0]) == "retried"
    assert not messages.called


async def test_get_message_returns_delivery_details(photon: respx.MockRouter, fixed: PhotonClient) -> None:
    photon.get(api_url("/messages/pho_msg_1")).respond(json=message_json())
    result = await agent_for(PhotonToolset[None](fixed), ("get_message", {"message_id": "pho_msg_1"})).run("x")
    content = tool_results(result.all_messages())[0].content
    assert content["status"] == "accepted"
    assert content["timestamps"] == {"acceptedAt": "2026-07-01T00:00:00Z"}
    assert "projectId" not in content


async def test_inbound_turn_uses_its_line_for_same_platform_spaces_only(
    photon: respx.MockRouter, client: PhotonClient
) -> None:
    import httpx

    users = photon.get(api_url("/users")).respond(json=page([user_json("pho_usr_sms_1", kind="agent", platform="sms")]))
    create = photon.post(api_url("/spaces")).mock(
        side_effect=[
            httpx.Response(200, json=space_json("pho_spc_2", ("pho_usr_line_2", HUMAN))),
            httpx.Response(200, json=space_json("pho_spc_sms", ("pho_usr_sms_1", HUMAN), platform="sms")),
        ]
    )
    calls = (
        ("create_or_get_space", {"platform": "imessage", "participant_ids": [HUMAN]}),
        ("create_or_get_space", {"platform": "sms", "participant_ids": [HUMAN]}),
    )
    context = PhotonReplyContext(PROJECT, "evt_1", SPACE, "pho_usr_line_2", platform="imessage")
    with reply_context(context):
        await agent_for(PhotonToolset[None](client), *calls).run("x")
    assert json.loads(create.calls[0].request.content)["participantIds"] == ["pho_usr_line_2", HUMAN]
    assert json.loads(create.calls[1].request.content)["participantIds"] == [HUMAN, "pho_usr_sms_1"]
    assert users.call_count == 1


async def test_the_model_sees_the_request_id(photon: respx.MockRouter, fixed: PhotonClient) -> None:
    response = problem(403, "SHARED_LINE_INBOUND_REQUIRED")
    response.headers["x-request-id"] = "pho_req_abc"
    photon.post(api_url("/messages")).mock(return_value=response)
    result = await agent_for(PhotonToolset[None](fixed, approval_policy=False), SEND).run("x")
    part = tool_results(result.all_messages())[0]
    assert outcome(part) == "failed"
    assert "Photon request ID: pho_req_abc" in str(part.content)


def test_inspecting_approvals_reads_validated_then_raw_arguments() -> None:
    from pydantic_ai.messages import ToolCallPart

    from pydantic_ai_photon import inspect_send_approvals

    requests = DeferredToolRequests(
        approvals=[
            ToolCallPart("send_message", {"space_id": SPACE, "text": "raw"}, tool_call_id="a"),
            ToolCallPart("photon_send_message", '{"space_id": "s2", "text": "streamed"}', tool_call_id="b"),
            ToolCallPart("other_tool", {}, tool_call_id="c"),
        ],
        validated_args={"a": {"space_id": SPACE, "text": "validated", "format": "plain"}},
    )
    approvals = inspect_send_approvals(requests)
    assert [(item.tool_call_id, item.args["text"]) for item in approvals] == [("a", "validated"), ("b", "streamed")]


async def test_plain_reply_allowed_respects_disabled_send_tool_and_markdown_policy(fixed: PhotonClient) -> None:
    disabled = PhotonToolset[None](fixed, exclude_tools=["send_message"], approval_policy=False)
    assert disabled.plain_reply_allowed(None, SPACE, "hi") is False  # type: ignore[arg-type]

    no_markdown = PhotonToolset[None](
        fixed, approval_policy=lambda ctx, tool_def, args: args.get("format") == "markdown"
    )
    assert no_markdown.plain_reply_allowed(None, SPACE, "**bold**") is False  # type: ignore[arg-type]
