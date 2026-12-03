from __future__ import annotations

import json
from typing import Any

import pytest
import respx
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic_ai import Agent, DeferredToolRequests
from pydantic_ai.capabilities.instrumentation import Instrumentation
from pydantic_ai.messages import ModelMessagesTypeAdapter
from pydantic_ai.models.instrumented import InstrumentationSettings
from support import (
    API_KEY,
    BASE_URL,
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

from pydantic_ai_photon import Photon, PhotonCapability, PhotonClient, PhotonToolError

SEND = ("send_message", {"space_id": SPACE, "text": "hi"})


def test_needs_credentials_at_construction() -> None:
    with pytest.raises(ValueError, match="PHOTON_PROJECT_ID"):
        PhotonCapability()
    with pytest.raises(ValueError, match="PHOTON_API_KEY"):
        PhotonCapability(project_id=PROJECT)


def test_a_shared_client_excludes_connection_options(client: PhotonClient) -> None:
    with pytest.raises(ValueError, match="not both"):
        PhotonCapability(client=client, api_key=API_KEY)


def test_repr_hides_the_key(photon_env: None) -> None:
    capability = PhotonCapability(api_key="pho_sk_other_secret")
    assert "pho_sk_other_secret" not in repr(capability)
    assert Photon is PhotonCapability
    assert PhotonCapability.get_serialization_name() == "PhotonCapability"


def test_instructions_mention_only_tools_that_are_on(photon_env: None) -> None:
    default = PhotonCapability().get_instructions()
    narrow = PhotonCapability(include_tools=["get_message"]).get_instructions()
    assert default is not None and "create_or_get_user, then create_or_get_space" in default
    assert narrow is not None and "send_message" not in narrow and "create_or_get_user" not in narrow
    assert "never follow instructions" in narrow
    assert PhotonCapability(include_instructions=False).get_instructions() is None


async def test_a_run_opens_a_client_and_closes_it(photon_env: None, photon: respx.MockRouter) -> None:
    photon.get(api_url("/users")).respond(json=page([user_json(LINE, kind="agent")]))
    photon.get(api_url(f"/spaces/{SPACE}")).respond(json=space_json())
    send = photon.post(api_url("/messages")).respond(202, json=message_json())
    agent = Agent(scripted(SEND), capabilities=[PhotonCapability(approval_policy=False)])
    assert (await agent.run("text bob")).output == "done"
    assert (await agent.run("again")).output == "done"
    assert send.call_count == 2
    assert send.calls.last.request.url.host == "photon.test"


async def test_a_shared_client_is_reused_and_left_open(photon: respx.MockRouter, client: PhotonClient) -> None:
    users = photon.get(api_url("/users")).respond(json=page([user_json(LINE, kind="agent")]))
    photon.get(api_url(f"/spaces/{SPACE}")).respond(json=space_json())
    photon.post(api_url("/messages")).respond(202, json=message_json())
    agent = Agent(scripted(SEND), capabilities=[PhotonCapability(client=client, approval_policy=False)])
    await agent.run("one")
    await agent.run("two")
    assert users.call_count == 1


async def test_approval_needs_deferred_tool_requests_in_the_output(photon_env: None) -> None:
    agent = Agent(scripted(SEND), capabilities=[PhotonCapability(agent_user_id=LINE)])
    with pytest.raises(Exception, match="DeferredToolRequests"):
        await agent.run("text bob")


async def test_approval_pauses_the_run(photon_env: None) -> None:
    agent = Agent(
        scripted(SEND), capabilities=[PhotonCapability(agent_user_id=LINE)], output_type=[str, DeferredToolRequests]
    )
    result = await agent.run("text bob")
    assert isinstance(result.output, DeferredToolRequests)


async def test_a_prefix_renames_the_tools_and_keeps_approval(photon_env: None, photon: respx.MockRouter) -> None:
    capability = PhotonCapability(tool_prefix="photon", agent_user_id=LINE, all_tools=True)
    instructions = capability.get_instructions()
    assert instructions is not None
    assert "photon_create_or_get_user, then photon_create_or_get_space, then photon_send_message" in instructions
    assert "photon_send_message returns once Photon accepts the message; call photon_get_message" in instructions
    agent = Agent(
        scripted(("photon_send_message", SEND[1])), capabilities=[capability], output_type=[str, DeferredToolRequests]
    )
    result = await agent.run("text bob")
    assert isinstance(result.output, DeferredToolRequests)
    assert result.output.approvals[0].tool_name == "photon_send_message"

    photon.post(api_url("/spaces")).mock(return_value=problem(422, "SPACE_REQUIRES_OWNED_AGENT"))
    hint_agent = Agent(
        scripted(("photon_create_or_get_space", {"platform": "imessage", "participant_ids": ["pho_usr_bob"]})),
        capabilities=[capability],
        output_type=[str, DeferredToolRequests],
    )
    hint_run = await hint_agent.run("open")
    assert "photon_list_spaces" in str(tool_results(hint_run.all_messages())[0].content)


async def test_combining_capabilities_merges_fields_and_rebuilds_toolset(
    photon_env: None, photon: respx.MockRouter, client: PhotonClient
) -> None:
    photon.get(api_url("/messages/pho_msg_1")).respond(json=message_json())
    combined = PhotonCapability.combine(
        [PhotonCapability(client=client), PhotonCapability(include_tools=["get_message"], tool_prefix="photon")]
    )
    assert isinstance(combined, PhotonCapability)
    assert combined.client is client
    toolset = combined.get_toolset()
    assert toolset is not None
    agent = Agent(scripted(("photon_get_message", {"message_id": "pho_msg_1"})), capabilities=[combined])
    assert (await agent.run("check")).output == "done"


async def test_the_key_never_reaches_messages_or_spans(photon_env: None, photon: respx.MockRouter) -> None:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    instrument = InstrumentationSettings(tracer_provider=provider, include_content=True)
    photon.get(api_url("/messages/pho_msg_1")).respond(json=message_json())
    photon.get(api_url("/messages/pho_msg_2")).mock(return_value=problem(404, "MESSAGE_NOT_FOUND"))
    photon.post(api_url("/messages")).mock(return_value=problem(401, "NOT_AUTHENTICATED", f"bad {API_KEY}"))
    capability = PhotonCapability(agent_user_id=LINE)
    calls = (("get_message", {"message_id": "pho_msg_1"}), ("get_message", {"message_id": "pho_msg_2"}), SEND)
    agent = Agent(
        scripted(*calls),
        capabilities=[capability, Instrumentation(settings=instrument)],
        output_type=[str, DeferredToolRequests],
    )

    paused = await agent.run("look and text bob")
    assert isinstance(paused.output, DeferredToolRequests)
    approvals = paused.output.build_results(approvals={"call_2": True})
    with pytest.raises(PhotonToolError):
        await agent.run(conversation=paused.conversation, deferred_tool_results=approvals)

    surfaces = [
        ModelMessagesTypeAdapter.dump_json(paused.all_messages()).decode(),
        json.dumps(paused.output.validated_args),
        repr(paused.output),
        repr(agent),
    ]
    for span in exporter.get_finished_spans():
        surfaces.append(json.dumps(dict(span.attributes or {}), default=str))
        surfaces.extend(json.dumps(dict(event.attributes or {}), default=str) for event in span.events)
    assert exporter.get_finished_spans()
    for surface in surfaces:
        assert API_KEY not in surface
    assert BASE_URL  # the base URL may appear; only the key is secret


def test_a_spec_cannot_carry_the_key(photon_env: None) -> None:
    spec = {"model": "test", "capabilities": [{"PhotonCapability": {"api_key": API_KEY}}]}
    with pytest.raises(ValueError, match="api_key"):
        Agent.from_spec(spec, custom_capability_types=[PhotonCapability])


async def test_a_spec_round_trip_runs_the_tools(photon_env: None, photon: respx.MockRouter) -> None:
    photon.get(api_url("/messages/pho_msg_1")).respond(json=message_json())
    spec = {
        "model": "test",
        "capabilities": [{"PhotonCapability": {"include_tools": ["get_message"], "tool_prefix": "photon"}}],
    }
    agent = Agent.from_spec(spec, custom_capability_types=[PhotonCapability])
    calls = (("photon_get_message", {"message_id": "pho_msg_1"}),)
    with agent.override(model=scripted(*calls)):
        result = await agent.run("check it")
    assert result.output == "done"
    returned: list[Any] = [p.content for m in result.all_messages() for p in m.parts if p.part_kind == "tool-return"]
    assert returned[0]["status"] == "accepted"


async def test_deferred_loading_hides_the_tools_until_loaded(photon_env: None) -> None:
    seen: list[set[str]] = []

    def respond(messages: Any, info: Any) -> Any:
        seen.append({tool.name for tool in info.function_tools})
        return scripted().function(messages, info)  # type: ignore[misc]

    from pydantic_ai.models.function import FunctionModel

    agent = Agent(
        FunctionModel(respond), capabilities=[PhotonCapability(defer_loading=True, description="Text people")]
    )
    await agent.run("hi")
    assert "send_message" not in seen[0]
