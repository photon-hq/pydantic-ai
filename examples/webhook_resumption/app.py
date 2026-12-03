"""Answer inbound Photon messages with an agent, and approve its other sends over HTTP.

See README.md in this directory for setup and local testing with a tunnel.
"""

from __future__ import annotations

import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel
from pydantic_ai import Agent, DeferredToolRequests
from pydantic_ai.conversation_store import ConversationConflict
from pydantic_ai.tools import ToolApproved, ToolDenied

from pydantic_ai_photon import (
    InboundProcessor,
    PhotonCapability,
    PhotonClient,
    WebhookAuthError,
    WebhookPayloadError,
    allow_inbound_space_replies,
    parse_webhook,
)

client = PhotonClient()
agent = Agent(
    os.environ.get("MODEL", "openai:gpt-5"),
    instructions="You are a friendly assistant answering people who text you. Keep replies short.",
    capabilities=[PhotonCapability(client=client, approval_policy=allow_inbound_space_replies())],
    output_type=[str, DeferredToolRequests],
)
inbound = InboundProcessor(agent, client=client, database=os.environ.get("DATABASE", "app.db"))


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    async with client, inbound:
        yield


app = FastAPI(lifespan=lifespan)


@app.post("/webhooks/photon")
async def photon_webhook(request: Request) -> Response:
    try:
        event = parse_webhook(await request.body(), request.headers, expected_project_id=client.project_id)
    except WebhookAuthError:
        raise HTTPException(status_code=401) from None
    except WebhookPayloadError:
        raise HTTPException(status_code=400) from None
    await inbound.submit(event)
    return Response(status_code=204)


@app.get("/approvals/{space_id}")
async def list_approvals(space_id: str) -> list[dict[str, Any]]:
    """The sends in a conversation waiting for approval, with the arguments they will run with."""
    pending = await inbound.pending_approvals(space_id)
    if pending is None:
        return []
    return [
        {
            "tool_call_id": call.tool_call_id,
            "tool": call.tool_name,
            "args": pending.validated_args.get(call.tool_call_id, call.args_as_dict()),
        }
        for call in pending.approvals
    ]


class Decision(BaseModel):
    action: Literal["approve", "deny"]
    text: str | None = None
    """With "approve", send this text instead of the agent's."""


@app.post("/approvals/{space_id}")
async def decide(space_id: str, decisions: dict[str, Decision]) -> dict[str, Any]:
    """Approve, edit and approve, or deny pending sends, keyed by tool_call_id."""
    pending = await inbound.pending_approvals(space_id)
    if pending is None:
        raise HTTPException(status_code=404, detail="Nothing is waiting for approval.")
    results: dict[str, ToolApproved | ToolDenied] = {}
    for tool_call_id, decision in decisions.items():
        if decision.action == "deny":
            results[tool_call_id] = ToolDenied("The operator declined this message.")
        elif decision.text is not None:
            args = dict(pending.validated_args.get(tool_call_id, {}))
            results[tool_call_id] = ToolApproved(override_args={**args, "text": decision.text})
        else:
            results[tool_call_id] = ToolApproved()
    try:
        result = await inbound.resolve_approvals(space_id, pending.build_results(approvals=results))
    except (ValueError, ConversationConflict) as error:
        raise HTTPException(status_code=409, detail=f"The approval no longer applies: {error}") from None
    return {"output": result.output if isinstance(result.output, str) else "waiting for more approvals"}
