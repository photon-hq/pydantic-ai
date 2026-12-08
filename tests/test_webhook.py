from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import pytest
import respx
from pydantic_ai import Agent, DeferredToolRequests
from pydantic_ai.conversation_store import ConversationConflict, InMemoryConversationStore
from pydantic_ai.messages import (
    BinaryContent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from support import (
    HUMAN,
    JPEG,
    LINE,
    PROJECT,
    SPACE,
    WEBHOOK_SECRET,
    api_url,
    body_of,
    event_json,
    message_json,
    problem,
    signed,
)

from pydantic_ai_photon import (
    InboundProcessor,
    PhotonCapability,
    PhotonClient,
    PhotonWebhookEvent,
    WebhookAuthError,
    WebhookPayloadError,
    allow_inbound_space_replies,
    parse_webhook,
)
from pydantic_ai_photon._event_log import EventLog

# -- parse_webhook ------------------------------------------------------------------


def test_a_signed_event_is_read() -> None:
    body = body_of(event_json("hello"))
    event = parse_webhook(body, signed(body), secret=WEBHOOK_SECRET, expected_project_id=PROJECT)
    assert event.id == "evt_1" and event.type == "message.received"
    assert event.message is not None
    assert event.message.text() == "hello"
    assert (event.message.space_id, event.message.sender_id, event.message.agent_user_id) == (SPACE, HUMAN, LINE)


def test_the_secret_defaults_to_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PHOTON_WEBHOOK_SECRET", WEBHOOK_SECRET)
    body = body_of(event_json())
    assert parse_webhook(body, signed(body)).id == "evt_1"


def test_no_secret_is_a_configuration_error() -> None:
    body = body_of(event_json())
    with pytest.raises(ValueError, match="PHOTON_WEBHOOK_SECRET"):
        parse_webhook(body, signed(body))


def _tampered(body: bytes) -> dict[str, str]:
    return signed(body + b" ")


def _expired(body: bytes) -> dict[str, str]:
    return signed(body, at=time.time() - 600)


def _other_secret(body: bytes) -> dict[str, str]:
    return signed(body, secret="whsec_" + "b3RoZXIta2V5")


def _unsigned(body: bytes) -> dict[str, str]:
    return {}


@pytest.mark.parametrize("headers", [_tampered, _expired, _other_secret, _unsigned])
def test_bad_signatures_are_auth_errors(headers: Any) -> None:
    body = body_of(event_json())
    with pytest.raises(WebhookAuthError):
        parse_webhook(body, headers(body), secret=WEBHOOK_SECRET)


@pytest.mark.parametrize(
    "event, delivery_id",
    [
        (event_json(project_id="pho_prj_other"), "evt_1"),
        (event_json(), "evt_other"),
        (event_json(apiVersion="2099-01-01"), "evt_1"),
        ({"id": "evt_1", "type": "message.received", "data": {"projectId": PROJECT}}, "evt_1"),
        ({"id": "evt_1"}, "evt_1"),
    ],
    ids=["other-project", "id-mismatch", "unsupported-version", "no-message", "no-type"],
)
def test_unusable_events_are_payload_errors(event: dict[str, Any], delivery_id: str) -> None:
    body = body_of(event)
    with pytest.raises(WebhookPayloadError):
        parse_webhook(body, signed(body, delivery_id=delivery_id), secret=WEBHOOK_SECRET, expected_project_id=PROJECT)


def test_a_body_that_is_not_json_is_a_payload_error() -> None:
    with pytest.raises(WebhookPayloadError):
        parse_webhook(b"nope", signed(b"nope"), secret=WEBHOOK_SECRET)


def test_a_telegram_caption_is_part_of_the_text() -> None:
    content = {
        "type": "attachment",
        "attachmentId": "pho_att_1",
        "metadata": {"caption": {"text": "What number did I ask you to remember?"}},
    }
    event = PhotonWebhookEvent.from_payload(event_json(content=content))
    assert event.message is not None
    assert event.message.text() == "What number did I ask you to remember?"
    assert event.message.attachment_ids() == ["pho_att_1"]


def test_a_caption_inside_a_group_is_kept() -> None:
    content = {
        "type": "group",
        "parts": [{"type": "attachment", "attachmentId": "pho_att_1", "metadata": {"caption": "look at this"}}],
    }
    event = PhotonWebhookEvent.from_payload(event_json(content=content))
    assert event.message is not None
    assert event.message.text() == "look at this"


def test_groups_are_taken_apart() -> None:
    content = {
        "type": "group",
        "parts": [{"type": "text", "text": "look"}, {"type": "attachment", "attachmentId": "pho_att_1"}],
    }
    event = PhotonWebhookEvent.from_payload(event_json(content=content))
    assert event.message is not None
    assert event.message.text() == "look"
    assert event.message.attachment_ids() == ["pho_att_1"]


# -- the processor ------------------------------------------------------------------


class Brain:
    """A model whose steps are scripted: each step is a tool call or a text answer, then "hello back"."""

    def __init__(self, *steps: tuple[str, Any]) -> None:
        self.steps = list(steps)
        self.prompts: list[list[Any]] = []
        self.histories: list[list[ModelMessage]] = []

    def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        last = messages[-1]
        if isinstance(last, ModelRequest):
            prompts = [part.content for part in last.parts if part.part_kind == "user-prompt"]
            if prompts:
                content = prompts[-1]
                self.prompts.append(list(content) if isinstance(content, list) else [content])
                self.histories.append(list(messages))
        if self.steps:
            kind, value = self.steps.pop(0)
            if kind == "tool":
                name, args = value
                return ModelResponse(parts=[ToolCallPart(name, args)])
            return ModelResponse(parts=[TextPart(value)])
        return ModelResponse(parts=[TextPart("hello back")])


def make_agent(client: PhotonClient, brain: Brain, **options: Any) -> Agent[None, str | DeferredToolRequests]:
    options.setdefault("approval_policy", allow_inbound_space_replies())
    return Agent[None, str | DeferredToolRequests](
        FunctionModel(brain),
        deps_type=type(None),
        capabilities=[PhotonCapability(client=client, **options)],
        output_type=[str, DeferredToolRequests],
    )


async def settle(inbound: InboundProcessor[Any]) -> None:
    """Wait until every batch has been handed over and every turn has finished."""
    for _ in range(500):
        if not inbound._batches and not inbound._tasks:  # pyright: ignore[reportPrivateUsage]
            return
        await asyncio.sleep(0.01)
    raise AssertionError("the processor did not settle")


def event(text: str | None = "hi", **options: Any) -> PhotonWebhookEvent:
    return PhotonWebhookEvent.from_payload(event_json(text, **options))


@pytest.fixture
def fixed(client: PhotonClient) -> PhotonClient:
    client._agent_user_id = LINE  # pyright: ignore[reportPrivateUsage]
    return client


@pytest.fixture
def database(tmp_path: Path) -> Path:
    return tmp_path / "app.db"


def processor(agent: Agent[Any, Any], client: PhotonClient, database: Path, **options: Any) -> InboundProcessor[Any]:
    options.setdefault("batch_window", 0.02)
    options.setdefault("reply_check_after", None)
    options.setdefault("batch_max_wait", 0.5)
    return InboundProcessor(agent, client=client, database=database, **options)


async def test_a_message_gets_the_final_text_as_a_reply(
    photon: respx.MockRouter, fixed: PhotonClient, database: Path
) -> None:
    send = photon.post(api_url("/messages")).respond(202, json=message_json())
    brain = Brain()
    async with processor(make_agent(fixed, brain), fixed, database) as inbound:
        assert await inbound.submit(event("hello"))
        await settle(inbound)
    assert brain.prompts[0][0] == (
        f"[Photon context: space_id={SPACE}, message_id=pho_msg_evt_1, platform=imessage, sender_id={HUMAN}]\nhello"
    )
    body = json.loads(send.calls.last.request.content)
    assert body["content"]["text"] == "hello back" and body["senderId"] == LINE
    assert body["content"]["format"] == "markdown"
    assert send.calls.last.request.headers["idempotency-key"] == "evt_1.reply"


async def test_a_redelivered_event_runs_once(photon: respx.MockRouter, fixed: PhotonClient, database: Path) -> None:
    photon.post(api_url("/messages")).respond(202, json=message_json())
    brain = Brain()
    async with processor(make_agent(fixed, brain), fixed, database) as inbound:
        assert await inbound.submit(event())
        await settle(inbound)
        assert not await inbound.submit(event())
        await settle(inbound)
    async with processor(make_agent(fixed, brain), fixed, database) as inbound:
        assert not await inbound.submit(event())
        await settle(inbound)
    assert len(brain.prompts) == 1


@pytest.mark.parametrize(
    "payload",
    [
        event_json(content={"type": "message.read", "messageId": "x"}),
        event_json(content={"type": "space.typing.update", "typing": True}),
        event_json(sender_id=LINE),
        event_json(type="message.updated"),
    ],
    ids=["read-receipt", "typing", "echo", "other-type"],
)
async def test_records_and_echoes_start_no_run(
    photon: respx.MockRouter, fixed: PhotonClient, database: Path, payload: dict[str, Any]
) -> None:
    brain = Brain()
    async with processor(make_agent(fixed, brain), fixed, database) as inbound:
        assert not await inbound.submit(PhotonWebhookEvent.from_payload(payload))
        await settle(inbound)
    assert brain.prompts == []


async def test_a_tool_reply_suppresses_the_automatic_one(
    photon: respx.MockRouter, fixed: PhotonClient, database: Path
) -> None:
    send = photon.post(api_url("/messages")).respond(202, json=message_json())
    brain = Brain(("tool", ("send_message", {"space_id": SPACE, "text": "from the tool"})))
    async with processor(make_agent(fixed, brain), fixed, database) as inbound:
        await inbound.submit(event())
        await settle(inbound)
    assert send.call_count == 1
    assert json.loads(send.calls.last.request.content)["content"]["text"] == "from the tool"
    assert send.calls.last.request.headers["idempotency-key"].startswith("evt_1.")


async def test_messages_close_together_are_one_turn(
    photon: respx.MockRouter, fixed: PhotonClient, database: Path
) -> None:
    send = photon.post(api_url("/messages")).respond(202, json=message_json())
    brain = Brain()
    async with processor(make_agent(fixed, brain), fixed, database, batch_window=0.2) as inbound:
        await inbound.submit(event("a photo", event_id="evt_1"))
        await inbound.submit(event("with a caption", event_id="evt_2"))
        await settle(inbound)
    assert len(brain.prompts) == 1
    assert brain.prompts[0][0].endswith("a photo\nwith a caption")
    assert send.calls.last.request.headers["idempotency-key"] == "evt_2.reply"


async def test_the_batch_waits_no_longer_than_the_maximum(
    photon: respx.MockRouter, fixed: PhotonClient, database: Path
) -> None:
    """Messages keep arriving faster than the quiet window, so only the maximum wait can start the turn.

    The test checks the order of events, not wall-clock bounds, so a slow CI runner cannot fail it.
    """
    photon.post(api_url("/messages")).respond(202, json=message_json())
    brain = Brain()
    sent = 0
    async with processor(make_agent(fixed, brain), fixed, database, batch_window=0.25, batch_max_wait=0.5) as inbound:
        for index in range(60):
            await inbound.submit(event(f"m{index}", event_id=f"evt_{index}"))
            sent += 1
            await asyncio.sleep(0.05)
            if brain.prompts:
                break
        await settle(inbound)
    assert brain.prompts, "the turn did not start while messages kept arriving"
    assert sent < 60
    first_turn = brain.prompts[0][0]
    assert "m0" in first_turn and "m1" in first_turn


async def test_a_change_of_sender_starts_a_new_turn(
    photon: respx.MockRouter, fixed: PhotonClient, database: Path
) -> None:
    photon.post(api_url("/messages")).respond(202, json=message_json())
    brain = Brain()
    async with processor(make_agent(fixed, brain), fixed, database, batch_window=0.2) as inbound:
        await inbound.submit(event("bob 1", event_id="evt_1"))
        await inbound.submit(event("alice", event_id="evt_2", sender_id="pho_usr_alice"))
        await inbound.submit(event("bob 2", event_id="evt_3"))
        await settle(inbound)
    assert [prompt[0].rsplit("\n", 1)[1] for prompt in brain.prompts] == ["bob 1", "alice", "bob 2"]


async def test_the_conversation_carries_over(photon: respx.MockRouter, fixed: PhotonClient, database: Path) -> None:
    photon.post(api_url("/messages")).respond(202, json=message_json())
    brain = Brain()
    async with processor(make_agent(fixed, brain), fixed, database) as inbound:
        await inbound.submit(event("first", event_id="evt_1"))
        await settle(inbound)
    async with processor(make_agent(fixed, brain), fixed, database) as inbound:
        await inbound.submit(event("second", event_id="evt_2"))
        await settle(inbound)
    second = brain.histories[1]
    assert any(isinstance(m, ModelResponse) and m.text == "hello back" for m in second)


async def test_events_left_by_a_crash_are_handled_on_start(
    photon: respx.MockRouter, fixed: PhotonClient, database: Path
) -> None:
    photon.post(api_url("/messages")).respond(202, json=message_json())
    await EventLog(database).record("evt_9", SPACE, event_json("left over", event_id="evt_9"))
    brain = Brain()
    async with processor(make_agent(fixed, brain), fixed, database) as inbound:
        await settle(inbound)
    assert brain.prompts[0][0].endswith("left over")
    assert await EventLog(database).pending() == []


async def test_unanswerable_pending_events_are_skipped_on_start(
    photon: respx.MockRouter, fixed: PhotonClient, database: Path
) -> None:
    send = photon.post(api_url("/messages")).respond(202, json=message_json())
    log = EventLog(database)
    await log.record("evt_echo", SPACE, event_json("echo", event_id="evt_echo", sender_id=LINE))
    await log.record("evt_read", SPACE, event_json(event_id="evt_read", content={"type": "message.read"}))
    await log.record(
        "evt_typing", SPACE, event_json(event_id="evt_typing", content={"type": "space.typing.update", "typing": True})
    )
    await log.record("evt_updated", SPACE, event_json(event_id="evt_updated", type="message.updated"))
    await log.record("evt_no_receiver", SPACE, event_json("orphan", event_id="evt_no_receiver", receiver_id=None))
    await log.record("evt_bad", SPACE, {"id": "evt_bad"})
    brain = Brain()
    async with processor(make_agent(fixed, brain), fixed, database) as inbound:
        await settle(inbound)
    assert brain.prompts == []
    assert not send.called
    assert await log.pending() == []


async def test_a_failed_turn_is_finished_and_not_rerun(fixed: PhotonClient, database: Path) -> None:
    def broken(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise RuntimeError("model down")

    agent = Agent(FunctionModel(broken), capabilities=[PhotonCapability(client=fixed)])
    async with processor(agent, fixed, database) as inbound:
        await inbound.submit(event())
        await settle(inbound)
    assert await EventLog(database).pending() == []


async def test_a_reply_already_submitted_is_not_an_error(
    photon: respx.MockRouter, fixed: PhotonClient, database: Path
) -> None:
    photon.post(api_url("/messages")).mock(return_value=problem(422, "IDEMPOTENCY_KEY_REUSED"))
    async with processor(make_agent(fixed, Brain()), fixed, database) as inbound:
        await inbound.submit(event())
        await settle(inbound)
    assert await EventLog(database).pending() == []


async def test_a_new_message_supersedes_a_pending_approval(
    photon: respx.MockRouter, fixed: PhotonClient, database: Path
) -> None:
    send = photon.post(api_url("/messages")).respond(202, json=message_json())
    brain = Brain(("tool", ("send_message", {"space_id": "pho_spc_other", "text": "hi other"})))
    async with processor(make_agent(fixed, brain), fixed, database) as inbound:
        await inbound.submit(event("tell bob", event_id="evt_1"))
        await settle(inbound)
        assert await inbound.pending_approvals(SPACE) is not None
        assert not send.called
        await inbound.submit(event("never mind", event_id="evt_2"))
        await settle(inbound)
        assert await inbound.pending_approvals(SPACE) is None
    denial = [
        part
        for message in brain.histories[1]
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == "send_message"
    ]
    assert denial and "cancelled" in str(denial[0].content)
    assert "Do not send it again" in str(denial[0].content)
    assert json.loads(send.calls.last.request.content)["content"]["text"] == "hello back"


async def test_an_approval_sends_the_pending_message_and_replies_to_sender(
    photon: respx.MockRouter, fixed: PhotonClient, database: Path
) -> None:
    send = photon.post(api_url("/messages")).respond(202, json=message_json())
    brain = Brain(("tool", ("send_message", {"space_id": "pho_spc_other", "text": "hi other"})))
    async with processor(make_agent(fixed, brain), fixed, database) as inbound:
        await inbound.submit(event("tell bob"))
        await settle(inbound)
        pending = await inbound.pending_approvals(SPACE)
        assert pending is not None
        await inbound.resolve_approvals(SPACE, pending.build_results(approve_all=True))
        assert await inbound.pending_approvals(SPACE) is None
        with pytest.raises(ValueError, match="waiting for approval"):
            await inbound.resolve_approvals(SPACE, pending.build_results(approve_all=True))
    assert send.call_count == 2
    first, second = json.loads(send.calls[0].request.content), json.loads(send.calls[1].request.content)
    assert first["spaceId"] == "pho_spc_other" and first["content"]["text"] == "hi other"
    assert send.calls[0].request.headers["idempotency-key"].startswith("approval-")
    assert second["spaceId"] == SPACE and second["content"]["text"] == "hello back"
    assert send.calls[1].request.headers["idempotency-key"] == "evt_1.reply"


async def test_resolving_approval_opens_reply_context_for_follow_up_tool_reply(
    photon: respx.MockRouter, client: PhotonClient, database: Path
) -> None:
    send = photon.post(api_url("/messages")).respond(202, json=message_json())
    brain = Brain(
        ("tool", ("send_message", {"space_id": "pho_spc_other", "text": "hi other"})),
        ("tool", ("send_message", {"space_id": SPACE, "text": "told bob for you"})),
    )
    # Only set sender on the cross-space target via space/users lookup so SPACE relies on reply_context.
    photon.get(api_url("/spaces/pho_spc_other")).respond(
        json={"id": "pho_spc_other", "platform": "imessage", "participantIds": [LINE, HUMAN]}
    )
    photon.get(api_url("/users")).respond(json={"items": [{"id": LINE, "kind": "agent", "platform": "imessage"}]})
    async with processor(make_agent(client, brain), client, database) as inbound:
        await inbound.submit(event("tell bob"))
        await settle(inbound)
        pending = await inbound.pending_approvals(SPACE)
        assert pending is not None
        resumed = await inbound.resolve_approvals(SPACE, pending.build_results(approve_all=True))
    assert resumed.output == "hello back"
    assert send.call_count == 2
    bodies = [json.loads(call.request.content) for call in send.calls]
    assert [(b["spaceId"], b["content"]["text"], b["senderId"]) for b in bodies] == [
        ("pho_spc_other", "hi other", LINE),
        (SPACE, "told bob for you", LINE),
    ]


async def test_denying_own_space_send_does_not_auto_reply(
    photon: respx.MockRouter, fixed: PhotonClient, database: Path
) -> None:
    from pydantic_ai.tools import ToolDenied

    send = photon.post(api_url("/messages")).respond(202, json=message_json())
    brain = Brain(("tool", ("send_message", {"space_id": SPACE, "text": "draft reply"})))
    async with processor(make_agent(fixed, brain, approval_policy=True), fixed, database) as inbound:
        await inbound.submit(event("hi"))
        await settle(inbound)
        pending = await inbound.pending_approvals(SPACE)
        assert pending is not None
        decisions = {call.tool_call_id: ToolDenied("operator declined") for call in pending.approvals}
        await inbound.resolve_approvals(SPACE, pending.build_results(approvals=decisions))
    assert not send.called


async def test_resolve_approvals_rejects_partial_decisions_and_stale_revisions(
    fixed: PhotonClient, database: Path
) -> None:
    def two_calls(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart("send_message", {"space_id": "s1", "text": "a"}, tool_call_id="c1"),
                    ToolCallPart("send_message", {"space_id": "s2", "text": "b"}, tool_call_id="c2"),
                ]
            )
        return ModelResponse(parts=[TextPart("done")])

    agent = Agent(
        FunctionModel(two_calls), capabilities=[PhotonCapability(client=fixed)], output_type=[str, DeferredToolRequests]
    )
    async with processor(agent, fixed, database) as inbound:
        await inbound.submit(event("text both"))
        await settle(inbound)
        pending = await inbound.pending_approvals(SPACE)
        assert pending is not None
        with pytest.raises(ValueError, match="Missing approval decisions"):
            await inbound.resolve_approvals(SPACE, pending.build_results(approvals={"c1": False}))
        with pytest.raises(ConversationConflict):
            await inbound.resolve_approvals(
                SPACE, pending.build_results(approve_all=True), expected_revision="stale-rev"
            )


async def test_images_reach_the_model_and_other_files_become_notes(
    photon: respx.MockRouter, fixed: PhotonClient, database: Path
) -> None:
    photon.post(api_url("/messages")).respond(202, json=message_json())
    photon.get(api_url("/attachments/pho_att_1")).respond(
        json={"id": "pho_att_1", "contentType": "image/jpeg", "sizeBytes": len(JPEG), "filename": "a.jpg"}
    )
    photon.get(api_url("/attachments/pho_att_1/content")).respond(content=JPEG)
    photon.get(api_url("/attachments/pho_att_2")).respond(
        json={"id": "pho_att_2", "contentType": "image/png", "sizeBytes": 4, "filename": "fake.png"}
    )
    photon.get(api_url("/attachments/pho_att_2/content")).respond(content=b"nope")
    photon.get(api_url("/attachments/pho_att_3")).respond(
        json={"id": "pho_att_3", "contentType": "application/pdf", "sizeBytes": 10, "filename": "doc.pdf"}
    )
    content = {
        "type": "group",
        "parts": [
            {"type": "text", "text": "see these"},
            {"type": "attachment", "attachmentId": "pho_att_1"},
            {"type": "attachment", "attachmentId": "pho_att_2"},
            {"type": "attachment", "attachmentId": "pho_att_3"},
        ],
    }
    brain = Brain()
    async with processor(make_agent(fixed, brain), fixed, database) as inbound:
        await inbound.submit(event(content=content))
        await settle(inbound)
    prompt = brain.prompts[0]
    images = [item for item in prompt if isinstance(item, BinaryContent)]
    notes = [item for item in prompt if isinstance(item, str)]
    assert len(images) == 1 and images[0].data == JPEG
    assert any("pho_att_2" in note and "not a readable" in note for note in notes)
    assert any("doc.pdf" in note and "not opened" in note for note in notes)


async def test_submit_needs_a_started_processor(fixed: PhotonClient, database: Path) -> None:
    inbound = processor(make_agent(fixed, Brain()), fixed, database)
    with pytest.raises(RuntimeError, match="Start"):
        await inbound.submit(event())


def test_a_missing_sqlite_extra_says_what_to_install(
    monkeypatch: pytest.MonkeyPatch, fixed: PhotonClient, database: Path
) -> None:
    import builtins

    real_import = builtins.__import__

    def without_harness(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.startswith("pydantic_ai_harness"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_harness)
    with pytest.raises(ImportError, match=r"pydantic-ai-photon\[sqlite\]"):
        InboundProcessor(make_agent(fixed, Brain()), client=fixed, database=database)


class ConflictingStore(InMemoryConversationStore):
    """A store another process wrote to between this turn's load and save."""

    async def save(self, conversation: Any, *, scope: str | None = None) -> Any:
        raise ConversationConflict(SPACE)


async def test_a_stale_revision_is_not_rerun_and_not_answered(
    photon: respx.MockRouter, fixed: PhotonClient, database: Path
) -> None:
    send = photon.post(api_url("/messages")).respond(202, json=message_json())
    brain = Brain()
    async with processor(make_agent(fixed, brain), fixed, database, store=ConflictingStore()) as inbound:
        await inbound.submit(event())
        await settle(inbound)
    assert len(brain.prompts) == 1
    assert not send.called
    assert await EventLog(database).pending() == []


@pytest.mark.parametrize(("policy", "sent"), [(True, False), (False, True)], ids=["approval-on", "approval-off"])
async def test_the_final_text_follows_the_approval_policy(
    photon: respx.MockRouter, fixed: PhotonClient, database: Path, policy: bool, sent: bool
) -> None:
    send = photon.post(api_url("/messages")).respond(202, json=message_json())
    async with processor(make_agent(fixed, Brain(), approval_policy=policy), fixed, database) as inbound:
        await inbound.submit(event("Say hi to me."))
        await settle(inbound)
    assert send.called is sent
    assert await EventLog(database).pending() == []


async def test_without_the_capability_the_final_text_is_not_sent(
    photon: respx.MockRouter, fixed: PhotonClient, database: Path
) -> None:
    from pydantic_ai_photon import PhotonToolset

    send = photon.post(api_url("/messages")).respond(202, json=message_json())
    agent = Agent[None, str | DeferredToolRequests](
        FunctionModel(Brain()),
        deps_type=type(None),
        toolsets=[PhotonToolset[None](fixed, approval_policy=False)],
        output_type=[str, DeferredToolRequests],
    )
    async with processor(agent, fixed, database) as inbound:
        await inbound.submit(event())
        await settle(inbound)
    assert not send.called


async def test_each_turn_is_logged_with_its_outcome(
    photon: respx.MockRouter, fixed: PhotonClient, database: Path, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    photon.post(api_url("/messages")).respond(202, json=message_json())
    caplog.set_level(logging.INFO, logger="pydantic_ai_photon.webhook")
    async with processor(make_agent(fixed, Brain()), fixed, database) as inbound:
        await inbound.submit(event("hello", event_id="evt_log"))
        await settle(inbound)
    lines = [record.getMessage() for record in caplog.records if "turn in" in record.getMessage()]
    assert lines == [f"Photon: turn in {SPACE} for events ['evt_log']: automatic reply sent"]


async def settle_checks(inbound: InboundProcessor[Any]) -> None:
    for _ in range(500):
        if not inbound._reply_checks:  # pyright: ignore[reportPrivateUsage]
            return
        await asyncio.sleep(0.01)
    raise AssertionError("the delivery check did not finish")


@pytest.mark.parametrize(("status", "reported"), [("failed", True), ("delivered", False)])
async def test_a_failed_automatic_reply_is_reported(
    photon: respx.MockRouter,
    fixed: PhotonClient,
    database: Path,
    caplog: pytest.LogCaptureFixture,
    status: str,
    reported: bool,
) -> None:
    photon.post(api_url("/messages")).respond(202, json=message_json("pho_msg_reply"))
    read_back = {**message_json("pho_msg_reply"), "status": status}
    if status == "failed":
        read_back["failure"] = {"code": "message_submission_unknown", "message": "Could not confirm."}
    check = photon.get(api_url("/messages/pho_msg_reply")).respond(json=read_back)
    calls: list[tuple[str, str]] = []

    async def on_reply_failed(event: PhotonWebhookEvent, message: dict[str, Any]) -> None:
        calls.append((event.id, message["id"]))

    options: dict[str, Any] = {"reply_check_after": 0.01, "on_reply_failed": on_reply_failed}
    async with processor(make_agent(fixed, Brain()), fixed, database, **options) as inbound:
        await inbound.submit(event("hello", event_id="evt_fail"))
        await settle(inbound)
        await settle_checks(inbound)
    assert check.called
    assert calls == ([("evt_fail", "pho_msg_reply")] if reported else [])
    warned = [r.getMessage() for r in caplog.records if "failed after it was accepted" in r.getMessage()]
    assert bool(warned) is reported
    if reported:
        assert "message_submission_unknown" in warned[0]


async def test_the_delivery_check_can_be_turned_off(
    photon: respx.MockRouter, fixed: PhotonClient, database: Path
) -> None:
    photon.post(api_url("/messages")).respond(202, json=message_json("pho_msg_reply"))
    check = photon.get(api_url("/messages/pho_msg_reply")).respond(json=message_json("pho_msg_reply"))
    async with processor(make_agent(fixed, Brain()), fixed, database, reply_check_after=None) as inbound:
        await inbound.submit(event("hello"))
        await settle(inbound)
        await asyncio.sleep(0.05)
    assert not check.called


async def test_a_broken_check_is_logged_not_raised(
    photon: respx.MockRouter, fixed: PhotonClient, database: Path, caplog: pytest.LogCaptureFixture
) -> None:
    photon.post(api_url("/messages")).respond(202, json=message_json("pho_msg_reply"))
    photon.get(api_url("/messages/pho_msg_reply")).mock(return_value=problem(404, "MESSAGE_NOT_FOUND"))
    async with processor(make_agent(fixed, Brain()), fixed, database, reply_check_after=0.01) as inbound:
        await inbound.submit(event("hello"))
        await settle(inbound)
        await settle_checks(inbound)
    assert any("could not check delivery" in r.getMessage() for r in caplog.records)


async def test_stop_cancels_a_pending_check(photon: respx.MockRouter, fixed: PhotonClient, database: Path) -> None:
    photon.post(api_url("/messages")).respond(202, json=message_json("pho_msg_reply"))
    check = photon.get(api_url("/messages/pho_msg_reply")).respond(json=message_json("pho_msg_reply"))
    inbound = processor(make_agent(fixed, Brain()), fixed, database, reply_check_after=30)
    async with inbound:
        await inbound.submit(event("hello"))
        await settle(inbound)
    assert not inbound._reply_checks  # pyright: ignore[reportPrivateUsage]
    assert not check.called


async def test_history_limit_changes_what_is_loaded_not_what_is_stored(
    photon: respx.MockRouter, fixed: PhotonClient, database: Path
) -> None:
    from pydantic_ai.conversation_store import InMemoryConversationStore

    class RecordingStore(InMemoryConversationStore):
        def __init__(self) -> None:
            super().__init__()
            self.limits: list[int | None] = []

        async def load(self, conversation_id: str, *, limit: int | None = None, scope: str | None = None) -> Any:
            self.limits.append(limit)
            return await super().load(conversation_id, limit=limit, scope=scope)

    photon.post(api_url("/messages")).respond(202, json=message_json())
    store = RecordingStore()
    brain = Brain(
        ("text", "one"),
        ("text", "two"),
        ("tool", ("send_message", {"space_id": "pho_spc_other", "text": "ask"})),
    )
    async with processor(make_agent(fixed, brain), fixed, database, store=store, history_limit=2) as inbound:
        for index in range(3):
            await inbound.submit(event(f"turn {index}", event_id=f"evt_{index}"))
            await settle(inbound)
        pending = await inbound.pending_approvals(SPACE)
        assert pending is not None
        await inbound.resolve_approvals(SPACE, pending.build_results(approve_all=True))
    assert len(brain.histories[2]) <= 3
    assert store.limits == [2, 2, 2, 2, 2]
    stored = await store.load(SPACE)
    assert stored is not None and len(stored.messages) >= 6


async def test_resolve_approvals_does_not_steal_pending_newer_event_key(
    photon: respx.MockRouter, fixed: PhotonClient, database: Path
) -> None:
    send = photon.post(api_url("/messages")).respond(202, json=message_json())
    brain = Brain(
        ("tool", ("send_message", {"space_id": "pho_spc_other", "text": "ping"})),
        ("text", "approved reply"),
        ("text", "second turn reply"),
    )
    async with processor(make_agent(fixed, brain), fixed, database, batch_window=0.15) as inbound:
        await inbound.submit(event("ping bob", event_id="evt_1"))
        await settle(inbound)
        pending = await inbound.pending_approvals(SPACE)
        assert pending is not None
        await inbound.submit(event("another question", event_id="evt_2"))
        await inbound.resolve_approvals(SPACE, pending.build_results(approve_all=True))
        await settle(inbound)
    keys = [call.request.headers["idempotency-key"] for call in send.calls]
    assert keys[1] == "evt_1.reply"
    assert keys[2] == "evt_2.reply"


async def test_stop_closes_owned_client_and_rejects_new_submissions(
    photon_env: None, photon: respx.MockRouter, database: Path
) -> None:
    photon.post(api_url("/messages")).respond(202, json=message_json())
    agent = Agent(FunctionModel(Brain()), capabilities=[PhotonCapability(agent_user_id=LINE)])
    inbound = InboundProcessor(agent, database=database, batch_window=0.01, reply_check_after=None)
    async with inbound:
        _ = inbound.client._client()  # pyright: ignore[reportPrivateUsage]
        assert inbound.client._sdk is not None  # pyright: ignore[reportPrivateUsage]
    assert inbound.client._sdk is None  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(RuntimeError, match="Start"):
        await inbound.submit(event())


async def test_excluded_send_message_never_auto_replies(
    photon: respx.MockRouter, fixed: PhotonClient, database: Path
) -> None:
    send = photon.post(api_url("/messages")).respond(202, json=message_json())
    agent = make_agent(fixed, Brain(), exclude_tools=["send_message"])
    async with processor(agent, fixed, database) as inbound:
        await inbound.submit(event("hello"))
        await settle(inbound)
    assert not send.called


async def test_space_locks_are_reclaimed_when_unused(
    photon: respx.MockRouter, fixed: PhotonClient, database: Path
) -> None:
    import gc

    photon.post(api_url("/messages")).respond(202, json=message_json())
    async with processor(make_agent(fixed, Brain()), fixed, database) as inbound:
        await inbound.submit(event("hello", space_id="pho_spc_ephemeral"))
        await settle(inbound)
        gc.collect()
        assert "pho_spc_ephemeral" not in inbound._locks  # pyright: ignore[reportPrivateUsage]


async def test_oversized_downloaded_image_without_size_metadata_is_not_passed_to_model(
    photon: respx.MockRouter, fixed: PhotonClient, database: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pydantic_ai_photon.webhook as webhook_mod

    monkeypatch.setattr(webhook_mod, "_MAX_IMAGE_BYTES", 8)
    photon.post(api_url("/messages")).respond(202, json=message_json())
    photon.get(api_url("/attachments/pho_att_big")).respond(
        json={"id": "pho_att_big", "contentType": "image/jpeg; charset=binary", "filename": "big.jpg"}
    )
    photon.get(api_url("/attachments/pho_att_big/content")).respond(content=JPEG)
    brain = Brain()
    content = {"type": "attachment", "attachmentId": "pho_att_big"}
    async with processor(make_agent(fixed, brain), fixed, database) as inbound:
        await inbound.submit(event(content=content))
        await settle(inbound)
    assert not any(isinstance(item, BinaryContent) for item in brain.prompts[0])
    assert any("Too large to show" in item for item in brain.prompts[0] if isinstance(item, str))


async def test_event_log_creates_parent_dir_and_indexes(tmp_path: Path) -> None:
    import sqlite3

    db = tmp_path / "nested" / "dir" / "events.db"
    log = EventLog(db)
    assert await log.record("evt_1", SPACE, event_json())
    with sqlite3.connect(db) as conn:
        indexes = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'index'").fetchall()}
    assert "idx_photon_events_space_status_received" in indexes
    assert "idx_photon_events_pending_received" in indexes


async def test_new_message_supersedes_pending_external_deferred_calls(
    photon: respx.MockRouter, fixed: PhotonClient, database: Path
) -> None:
    from pydantic_ai.tools import ToolDefinition
    from pydantic_ai.toolsets import ExternalToolset

    photon.post(api_url("/messages")).respond(202, json=message_json())
    brain = Brain(("tool", ("ext_tool", {"value": 1})), ("text", "fresh answer"))
    agent = Agent[None, str | DeferredToolRequests](
        FunctionModel(brain),
        deps_type=type(None),
        capabilities=[PhotonCapability(client=fixed, approval_policy=allow_inbound_space_replies())],
        toolsets=[ExternalToolset([ToolDefinition(name="ext_tool")])],
        output_type=[str, DeferredToolRequests],
    )
    async with processor(agent, fixed, database) as inbound:
        await inbound.submit(event("run ext", event_id="evt_1"))
        await settle(inbound)
        await inbound.submit(event("never mind", event_id="evt_2"))
        await settle(inbound)
    assert len(brain.prompts) == 2
    assert await EventLog(database).pending() == []


# -- Slack: mentions and threads ----------------------------------------------------

CHANNEL = "pho_spc_channel"


def slack_event(
    text: str = "hi",
    *,
    event_id: str = "evt_1",
    mentions: list[Any] | None = None,
    parent: str | None = None,
    platform: str = "slack",
    space_kind: str | None = "group",
    space_id: str = CHANNEL,
    sender_id: str = HUMAN,
) -> PhotonWebhookEvent:
    """A message in a group space. ``mentions=None`` leaves the field out, as platforms without mentions do."""
    content: dict[str, Any] = {"type": "text", "text": text}
    if mentions is not None:
        content["mentions"] = mentions
    payload = event_json(event_id=event_id, space_id=space_id, sender_id=sender_id, content=content)
    message = payload["data"]["object"]
    message["platform"] = platform
    if space_kind is not None:
        message["space"]["kind"] = space_kind
    if parent is not None:
        message["parentMessageId"] = parent
    return PhotonWebhookEvent.from_payload(payload)


def test_mentions_are_read_from_the_content_and_group_parts() -> None:
    content = {
        "type": "group",
        "mentions": ["pho_usr_a", {"id": "pho_usr_b"}, 7, {"name": "x"}, ""],
        "parts": [{"type": "text", "text": "hey", "mentions": [{"id": "pho_usr_c"}, "pho_usr_a"]}],
    }
    message = PhotonWebhookEvent.from_payload(event_json(content=content)).message
    assert message is not None
    assert message.mentions == ("pho_usr_a", "pho_usr_b", "pho_usr_c")
    absent = PhotonWebhookEvent.from_payload(event_json("hi")).message
    assert absent is not None and absent.mentions is None and absent.space_kind is None


def test_only_slack_messages_have_a_thread() -> None:
    root = slack_event().message
    reply = slack_event(event_id="evt_2", parent="pho_msg_root").message
    imessage = slack_event(platform="imessage").message
    assert root is not None and reply is not None and imessage is not None
    assert (root.thread_id, root.conversation_id) == ("pho_msg_evt_1", f"{CHANNEL}:pho_msg_evt_1")
    assert (reply.thread_id, reply.conversation_id) == ("pho_msg_root", f"{CHANNEL}:pho_msg_root")
    assert (imessage.thread_id, imessage.conversation_id) == (None, CHANNEL)
    for space_kind in ("direct", None):
        dm = slack_event(space_kind=space_kind).message
        dm_reply = slack_event(space_kind=space_kind, parent="pho_msg_root").message
        assert dm is not None and dm_reply is not None
        assert (dm.thread_id, dm.conversation_id) == (None, CHANNEL)
        assert (dm_reply.thread_id, dm_reply.conversation_id) == ("pho_msg_root", f"{CHANNEL}:pho_msg_root")


async def test_a_slack_message_that_does_not_mention_the_agent_is_skipped(
    photon: respx.MockRouter, fixed: PhotonClient, database: Path
) -> None:
    send = photon.post(api_url("/messages")).respond(202, json=message_json())
    brain = Brain()
    async with processor(make_agent(fixed, brain), fixed, database) as inbound:
        assert not await inbound.submit(slack_event(mentions=[]))
        assert not await inbound.submit(slack_event(event_id="evt_2", mentions=["pho_usr_alice"]))
        await settle(inbound)
    assert brain.prompts == []
    assert not send.called
    assert await EventLog(database).pending() == []


@pytest.mark.parametrize("parent", [None, "pho_msg_root"], ids=["starts-thread", "in-thread"])
async def test_a_mention_is_answered_in_its_thread(
    photon: respx.MockRouter, fixed: PhotonClient, database: Path, parent: str | None
) -> None:
    send = photon.post(api_url("/messages")).respond(202, json=message_json())
    brain = Brain()
    async with processor(make_agent(fixed, brain), fixed, database) as inbound:
        assert await inbound.submit(slack_event("hey bot", mentions=[{"id": LINE}], parent=parent))
        await settle(inbound)
    root = parent or "pho_msg_evt_1"
    assert brain.prompts[0][0] == (
        f"[Photon context: space_id={CHANNEL}, message_id=pho_msg_evt_1, platform=slack, sender_id={HUMAN}, "
        f"thread_id={root}]\nhey bot"
    )
    body = json.loads(send.calls.last.request.content)
    assert body["spaceId"] == CHANNEL and body["parentMessageId"] == root
    assert await inbound.store.load(f"{CHANNEL}:{root}") is not None
    assert await inbound.store.load(CHANNEL) is None


@pytest.mark.parametrize(
    ("platform", "space_kind", "mentions"),
    [("slack", "direct", []), ("slack", None, []), ("imessage", "direct", None)],
    ids=["slack-dm", "kind-missing", "imessage-dm"],
)
async def test_a_direct_message_is_answered_without_a_mention(
    photon: respx.MockRouter,
    fixed: PhotonClient,
    database: Path,
    platform: str,
    space_kind: str | None,
    mentions: list[Any] | None,
) -> None:
    send = photon.post(api_url("/messages")).respond(202, json=message_json())
    brain = Brain()
    async with processor(make_agent(fixed, brain), fixed, database) as inbound:
        event = slack_event(platform=platform, space_kind=space_kind, mentions=mentions)
        assert await inbound.submit(event)
        await settle(inbound)
    assert len(brain.prompts) == 1 and send.called


async def test_a_group_on_a_platform_without_mentions_is_answered_as_before(
    photon: respx.MockRouter, fixed: PhotonClient, database: Path
) -> None:
    send = photon.post(api_url("/messages")).respond(202, json=message_json())
    brain = Brain()
    async with processor(make_agent(fixed, brain), fixed, database) as inbound:
        assert await inbound.submit(slack_event("hello all", platform="imessage", parent="pho_msg_earlier"))
        await settle(inbound)
    assert brain.prompts[0][0] == (
        f"[Photon context: space_id={CHANNEL}, message_id=pho_msg_evt_1, platform=imessage, sender_id={HUMAN}]"
        "\nhello all"
    )
    body = json.loads(send.calls.last.request.content)
    assert "parentMessageId" not in body
    assert await inbound.store.load(CHANNEL) is not None


async def test_two_slack_threads_in_one_channel_are_separate_conversations(
    photon: respx.MockRouter, fixed: PhotonClient, database: Path
) -> None:
    send = photon.post(api_url("/messages")).respond(202, json=message_json())
    brain = Brain()
    mention = [LINE]
    async with processor(make_agent(fixed, brain), fixed, database, batch_window=0.2) as inbound:
        await inbound.submit(slack_event("thread a", event_id="evt_1", mentions=mention, parent="pho_msg_a"))
        await inbound.submit(slack_event("thread b", event_id="evt_2", mentions=mention, parent="pho_msg_b"))
        assert set(inbound._batches) == {f"{CHANNEL}:pho_msg_a", f"{CHANNEL}:pho_msg_b"}  # pyright: ignore[reportPrivateUsage]
        await settle(inbound)
        conversations = [await inbound.store.load(f"{CHANNEL}:{root}") for root in ("pho_msg_a", "pho_msg_b")]
    assert sorted(prompt[0].rsplit("\n", 1)[1] for prompt in brain.prompts) == ["thread a", "thread b"]
    assert all(conversation is not None for conversation in conversations)
    a, b = (conversation for conversation in conversations if conversation is not None)
    assert a.conversation_id != b.conversation_id
    parents = sorted(json.loads(call.request.content)["parentMessageId"] for call in send.calls)
    assert parents == ["pho_msg_a", "pho_msg_b"]


async def test_respond_to_all_answers_without_a_mention(
    photon: respx.MockRouter, fixed: PhotonClient, database: Path
) -> None:
    send = photon.post(api_url("/messages")).respond(202, json=message_json())
    brain = Brain()
    async with processor(make_agent(fixed, brain), fixed, database, respond_to="all") as inbound:
        assert await inbound.submit(slack_event("anyone?", mentions=[]))
        await settle(inbound)
    assert len(brain.prompts) == 1
    assert json.loads(send.calls.last.request.content)["parentMessageId"] == "pho_msg_evt_1"


def test_respond_to_is_checked(fixed: PhotonClient, database: Path) -> None:
    with pytest.raises(ValueError, match="respond_to"):
        processor(make_agent(fixed, Brain()), fixed, database, respond_to="everyone")


async def test_a_tool_reply_in_a_slack_thread_stays_in_the_thread(
    photon: respx.MockRouter, fixed: PhotonClient, database: Path
) -> None:
    send = photon.post(api_url("/messages")).respond(202, json=message_json())
    brain = Brain(("tool", ("send_message", {"space_id": CHANNEL, "text": "from the tool"})))
    async with processor(make_agent(fixed, brain), fixed, database) as inbound:
        await inbound.submit(slack_event(mentions=[LINE], parent="pho_msg_root"))
        await settle(inbound)
    assert send.call_count == 1
    body = json.loads(send.calls.last.request.content)
    assert body["content"]["text"] == "from the tool" and body["parentMessageId"] == "pho_msg_root"


async def test_slack_approvals_belong_to_their_thread(
    photon: respx.MockRouter, fixed: PhotonClient, database: Path
) -> None:
    """A message in thread B does not cancel the send waiting in thread A, which is approved by its thread."""
    send = photon.post(api_url("/messages")).respond(202, json=message_json())
    brain = Brain(
        ("tool", ("send_message", {"space_id": "pho_spc_other", "text": "hi other"})),
        ("text", "thread b answer"),
        ("text", "approved in a"),
    )
    async with processor(make_agent(fixed, brain), fixed, database) as inbound:
        await inbound.submit(slack_event("ask", event_id="evt_1", mentions=[LINE], parent="pho_msg_a"))
        await settle(inbound)
        await inbound.submit(slack_event("other", event_id="evt_2", mentions=[LINE], parent="pho_msg_b"))
        await settle(inbound)
        assert await inbound.pending_approvals(CHANNEL) is None
        assert await inbound.pending_approvals(CHANNEL, thread_id="pho_msg_b") is None
        pending = await inbound.pending_approvals(CHANNEL, thread_id="pho_msg_a")
        assert pending is not None
        await inbound.resolve_approvals(CHANNEL, pending.build_results(approve_all=True), thread_id="pho_msg_a")
    bodies = [json.loads(call.request.content) for call in send.calls]
    assert [(b["spaceId"], b["content"]["text"], b.get("parentMessageId")) for b in bodies] == [
        (CHANNEL, "thread b answer", "pho_msg_b"),
        ("pho_spc_other", "hi other", None),
        (CHANNEL, "approved in a", "pho_msg_a"),
    ]
    assert send.calls[2].request.headers["idempotency-key"] == "evt_1.reply"


async def test_a_top_level_slack_dm_stays_flat(photon: respx.MockRouter, fixed: PhotonClient, database: Path) -> None:
    send = photon.post(api_url("/messages")).respond(202, json=message_json())
    brain = Brain()
    async with processor(make_agent(fixed, brain), fixed, database) as inbound:
        assert await inbound.submit(slack_event("hi bot", space_kind="direct", mentions=[]))
        await settle(inbound)
        assert await inbound.store.load(CHANNEL) is not None
        assert await inbound.store.load(f"{CHANNEL}:pho_msg_evt_1") is None
    assert brain.prompts[0][0] == (
        f"[Photon context: space_id={CHANNEL}, message_id=pho_msg_evt_1, platform=slack, sender_id={HUMAN}]\nhi bot"
    )
    assert "parentMessageId" not in json.loads(send.calls.last.request.content)


async def test_a_thread_reply_in_a_slack_dm_stays_in_its_thread(
    photon: respx.MockRouter, fixed: PhotonClient, database: Path
) -> None:
    send = photon.post(api_url("/messages")).respond(202, json=message_json())
    brain = Brain()
    async with processor(make_agent(fixed, brain), fixed, database) as inbound:
        assert await inbound.submit(slack_event("in thread", space_kind="direct", mentions=[], parent="pho_msg_root"))
        await settle(inbound)
        assert await inbound.store.load(f"{CHANNEL}:pho_msg_root") is not None
        assert await inbound.store.load(CHANNEL) is None
    assert brain.prompts[0][0].endswith(", thread_id=pho_msg_root]\nin thread")
    assert json.loads(send.calls.last.request.content)["parentMessageId"] == "pho_msg_root"
