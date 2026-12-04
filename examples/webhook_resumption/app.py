"""Answer inbound Photon messages with an agent, and approve its other sends over HTTP.

See README.md in this directory for setup and local testing with a tunnel.
"""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel
from pydantic_ai import Agent, DeferredToolRequests, DeferredToolResults
from pydantic_ai.conversation_store import ConversationConflict
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.tools import ToolApproved, ToolDenied

from pydantic_ai_photon import (
    ApprovalNotFoundError,
    InboundProcessor,
    PhotonCapability,
    PhotonClient,
    WebhookAuthError,
    WebhookPayloadError,
    allow_inbound_space_replies,
    parse_webhook,
)

# One line per turn: what came in and whether the agent replied, sent automatically, or is waiting for approval.
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

# Files the agent may send. Sending one waits for approval, which makes "send me <file>" an easy way to
# see approval on a shared line, where the agent can only reach conversations that already exist.
files = Path(os.environ.get("ATTACHMENT_DIR", Path(__file__).parent / "files"))
files.mkdir(parents=True, exist_ok=True)

client = PhotonClient()
agent = Agent(
    os.environ.get("MODEL", "openai:gpt-5"),
    instructions="You are a friendly assistant answering people who text you. Keep replies short.",
    capabilities=[PhotonCapability(client=client, approval_policy=allow_inbound_space_replies(), attachment_dir=files)],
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


def _args_of(pending: DeferredToolRequests, call: ToolCallPart) -> dict[str, Any]:
    args = pending.validated_args.get(call.tool_call_id)
    if args is not None:
        return dict(args)
    try:
        return dict(call.args_as_dict())
    except ValueError:
        return {}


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
            "args": _args_of(pending, call),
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

    def build(pending: DeferredToolRequests) -> DeferredToolResults:
        approval_ids = {call.tool_call_id for call in pending.approvals}
        if set(decisions) - approval_ids:
            raise ConversationConflict(space_id)
        if missing := approval_ids - set(decisions):
            raise HTTPException(
                status_code=400, detail=f"Every pending approval needs a decision; missing: {sorted(missing)}"
            )
        by_id = {call.tool_call_id: _args_of(pending, call) for call in pending.approvals}
        results: dict[str, ToolApproved | ToolDenied] = {}
        for tool_call_id, decision in decisions.items():
            if decision.action == "deny":
                results[tool_call_id] = ToolDenied("The operator declined this message.")
            elif decision.text is not None:
                results[tool_call_id] = ToolApproved(override_args={**by_id[tool_call_id], "text": decision.text})
            else:
                results[tool_call_id] = ToolApproved()
        return pending.build_results(approvals=results)

    try:
        result = await inbound.resolve_approvals(space_id, build)
    except ApprovalNotFoundError:
        raise HTTPException(status_code=404, detail="Nothing is waiting for approval.") from None
    except (ValueError, ConversationConflict, UserError) as error:
        raise HTTPException(status_code=409, detail=f"The approval no longer applies: {error}") from None
    return {"output": result.output if isinstance(result.output, str) else "waiting for more approvals"}
