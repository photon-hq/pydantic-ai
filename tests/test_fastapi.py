from __future__ import annotations

import json
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import respx
from fastapi import FastAPI
from fastapi.testclient import TestClient
from support import SPACE, WEBHOOK_SECRET, api_url, body_of, event_json, message_json, signed
from test_webhook import Brain, make_agent

from pydantic_ai_photon import InboundProcessor, PhotonClient
from pydantic_ai_photon.fastapi import photon_router


def app_for(inbound: InboundProcessor[Any], **options: Any) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        async with inbound:
            yield

    app = FastAPI(lifespan=lifespan)
    app.include_router(photon_router(inbound, secret=WEBHOOK_SECRET, **options))
    return app


def wait_for(http: TestClient, path: str) -> list[Any]:
    for _ in range(300):
        pending = http.get(path).json()
        if pending:
            return pending
        time.sleep(0.02)
    raise AssertionError("nothing became pending")


def test_the_router_answers_and_approves(photon: respx.MockRouter, client: PhotonClient, tmp_path: Path) -> None:
    client._agent_user_id = "pho_usr_line"  # pyright: ignore[reportPrivateUsage]
    send = photon.post(api_url("/messages")).respond(202, json=message_json())
    brain = Brain(("tool", ("send_message", {"space_id": "pho_spc_other", "text": "hi other"})))
    inbound = InboundProcessor(
        make_agent(client, brain), client=client, database=tmp_path / "app.db", batch_window=0.01
    )
    with TestClient(app_for(inbound)) as http:
        body = body_of(event_json("tell bob"))
        assert http.post("/webhooks/photon", content=body).status_code == 401
        bad = body_of(event_json(project_id="pho_prj_other"))
        assert http.post("/webhooks/photon", content=bad, headers=signed(bad)).status_code == 400
        assert http.post("/webhooks/photon", content=body, headers=signed(body)).status_code == 204
        pending = wait_for(http, f"/approvals/{SPACE}")
        assert pending[0]["args"]["text"] == "hi other"
        decided = http.post(f"/approvals/{SPACE}", json={pending[0]["tool_call_id"]: {"action": "deny"}})
        assert decided.status_code == 200
        assert http.post(f"/approvals/{SPACE}", json={"x": {"action": "approve"}}).status_code == 404
    assert not any(json.loads(call.request.content)["spaceId"] == "pho_spc_other" for call in send.calls)


def test_the_approval_routes_can_be_left_out(client: PhotonClient, tmp_path: Path) -> None:
    inbound = InboundProcessor(make_agent(client, Brain()), client=client, database=tmp_path / "app.db")
    with TestClient(app_for(inbound, approvals_path=None)) as http:
        assert http.get(f"/approvals/{SPACE}").status_code == 404


def test_the_router_returns_400_for_partial_decisions_and_409_for_stale_ids(
    photon: respx.MockRouter, client: PhotonClient, tmp_path: Path
) -> None:
    from pydantic_ai import Agent, DeferredToolRequests
    from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
    from pydantic_ai.models.function import AgentInfo, FunctionModel

    from pydantic_ai_photon import PhotonCapability

    client._agent_user_id = "pho_usr_line"  # pyright: ignore[reportPrivateUsage]
    photon.post(api_url("/messages")).respond(202, json=message_json())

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
        FunctionModel(two_calls),
        capabilities=[PhotonCapability(client=client)],
        output_type=[str, DeferredToolRequests],
    )
    inbound = InboundProcessor(agent, client=client, database=tmp_path / "app.db", batch_window=0.01)
    with TestClient(app_for(inbound)) as http:
        body = body_of(event_json("text both"))
        assert http.post("/webhooks/photon", content=body, headers=signed(body)).status_code == 204
        pending = wait_for(http, f"/approvals/{SPACE}")
        assert len(pending) == 2
        partial = http.post(f"/approvals/{SPACE}", json={"c1": {"action": "deny"}})
        assert partial.status_code == 400
        stale = http.post(f"/approvals/{SPACE}", json={"old_call": {"action": "approve"}})
        assert stale.status_code == 409
        both = http.post(f"/approvals/{SPACE}", json={"c1": {"action": "deny"}, "c2": {"action": "deny"}})
        assert both.status_code == 200
        assert both.json() == {"output": "done", "pending": []}


def test_the_router_lists_non_send_approvals_and_returns_follow_up_pending(
    photon: respx.MockRouter, client: PhotonClient, tmp_path: Path
) -> None:
    from pydantic_ai import Agent, DeferredToolRequests
    from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
    from pydantic_ai.models.function import AgentInfo, FunctionModel

    from pydantic_ai_photon import PhotonCapability

    client._agent_user_id = "pho_usr_line"  # pyright: ignore[reportPrivateUsage]
    photon.post(api_url("/messages")).respond(202, json=message_json())
    step = 0

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(parts=[ToolCallPart("other_action", {"target": "x"}, tool_call_id="other_1")])
        if step == 2:
            return ModelResponse(
                parts=[ToolCallPart("send_message", {"space_id": "s_next", "text": "follow up"}, tool_call_id="send_2")]
            )
        return ModelResponse(parts=[TextPart("all done")])

    agent = Agent(
        FunctionModel(model_fn),
        capabilities=[PhotonCapability(client=client)],
        output_type=[str, DeferredToolRequests],
    )

    @agent.tool_plain(requires_approval=True)
    def other_action(target: str) -> str:
        return f"ran {target}"

    inbound = InboundProcessor(agent, client=client, database=tmp_path / "app.db", batch_window=0.01)
    with TestClient(app_for(inbound)) as http:
        body = body_of(event_json("do it"))
        assert http.post("/webhooks/photon", content=body, headers=signed(body)).status_code == 204
        pending = wait_for(http, f"/approvals/{SPACE}")
        assert pending == [{"tool_call_id": "other_1", "tool": "other_action", "args": {"target": "x"}}]
        first = http.post(f"/approvals/{SPACE}", json={"other_1": {"action": "approve"}})
        assert first.status_code == 200
        payload = first.json()
        assert payload["output"] is None
        assert len(payload["pending"]) == 1
        assert payload["pending"][0]["tool_call_id"] == "send_2"
        second = http.post(f"/approvals/{SPACE}", json={"send_2": {"action": "deny"}})
        assert second.status_code == 200
        assert second.json() == {"output": "all done", "pending": []}


def test_the_approval_routes_take_a_slack_thread(
    photon: respx.MockRouter, client: PhotonClient, tmp_path: Path
) -> None:
    client._agent_user_id = "pho_usr_line"  # pyright: ignore[reportPrivateUsage]
    send = photon.post(api_url("/messages")).respond(202, json=message_json())
    brain = Brain(("tool", ("send_message", {"space_id": "pho_spc_other", "text": "hi other"})))
    inbound = InboundProcessor(
        make_agent(client, brain), client=client, database=tmp_path / "app.db", batch_window=0.01
    )
    event = event_json("tell bob", content={"type": "text", "text": "tell bob", "mentions": ["pho_usr_line"]})
    event["data"]["object"].update(platform="slack", parentMessageId="pho_msg_root")
    event["data"]["object"]["space"]["kind"] = "group"
    with TestClient(app_for(inbound)) as http:
        body = body_of(event)
        assert http.post("/webhooks/photon", content=body, headers=signed(body)).status_code == 204
        pending = wait_for(http, f"/approvals/{SPACE}?thread_id=pho_msg_root")
        assert http.get(f"/approvals/{SPACE}").json() == []
        decided = http.post(
            f"/approvals/{SPACE}?thread_id=pho_msg_root", json={pending[0]["tool_call_id"]: {"action": "approve"}}
        )
        assert decided.status_code == 200
    bodies = [json.loads(call.request.content) for call in send.calls]
    assert [(b["spaceId"], b.get("parentMessageId")) for b in bodies] == [
        ("pho_spc_other", None),
        (SPACE, "pho_msg_root"),
    ]
