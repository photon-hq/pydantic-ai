"""A ready-made FastAPI router: the Photon webhook endpoint and the approval endpoints.

Install with ``pip install "pydantic-ai-photon[fastapi]"``. The application still owns the
processor's lifetime: enter ``async with inbound:`` in its lifespan.
"""

from __future__ import annotations

from typing import Any, Literal

try:
    from fastapi import APIRouter, HTTPException, Request, Response
except ImportError as error:  # pragma: no cover
    raise ImportError("The FastAPI router needs FastAPI. Install pydantic-ai-photon[fastapi].") from error
from pydantic import BaseModel
from pydantic_ai import DeferredToolRequests, DeferredToolResults
from pydantic_ai.conversation_store import ConversationConflict
from pydantic_ai.exceptions import UserError
from pydantic_ai.tools import ToolApproved, ToolDenied

from pydantic_ai_photon.webhook import (
    ApprovalNotFoundError,
    InboundProcessor,
    WebhookAuthError,
    WebhookPayloadError,
    parse_webhook,
)

__all__ = ["Decision", "photon_router"]


def _approval_items(pending: DeferredToolRequests) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for call in pending.approvals:
        args = pending.validated_args.get(call.tool_call_id)
        if args is None:
            try:
                args = call.args_as_dict()
            except ValueError:
                args = {}
        items.append({"tool_call_id": call.tool_call_id, "tool": call.tool_name, "args": dict(args)})
    return items


class Decision(BaseModel):
    """What to do with one pending send."""

    action: Literal["approve", "deny"]
    text: str | None = None
    """With ``"approve"``, send this text instead of the agent's."""


def photon_router(
    inbound: InboundProcessor[Any],
    *,
    webhook_path: str = "/webhooks/photon",
    approvals_path: str | None = "/approvals",
    secret: str | None = None,
) -> APIRouter:
    """Build the routes for ``inbound``.

    - ``POST {webhook_path}``: verifies the delivery (401 for a bad signature, 400 for an unusable
      event), records it, and answers 204.
    - ``GET {approvals_path}/{space_id}``: the sends waiting for approval in a conversation. On Slack, add
      ``?thread_id=`` with the thread's first message ID: each thread is its own conversation.
    - ``POST {approvals_path}/{space_id}``: decisions keyed by ``tool_call_id``, one for every waiting
      send (400 otherwise). When a newer message already cancelled them it answers 404 "Nothing is
      waiting for approval.", or 409 if other sends now wait under different IDs.

    Put the approval routes behind your own authentication, or pass ``approvals_path=None`` to
    leave them out.

    Args:
        inbound: The processor that answers messages.
        webhook_path: Where Photon delivers webhooks.
        approvals_path: The prefix of the approval routes, or ``None`` for none.
        secret: The webhook signing secret. Defaults to ``PHOTON_WEBHOOK_SECRET``.
    """
    router = APIRouter()
    project_id = inbound.client.project_id

    @router.post(webhook_path, status_code=204)
    async def receive(request: Request) -> Response:  # pyright: ignore[reportUnusedFunction]
        try:
            event = parse_webhook(await request.body(), request.headers, secret=secret, expected_project_id=project_id)
        except WebhookAuthError:
            raise HTTPException(status_code=401) from None
        except WebhookPayloadError:
            raise HTTPException(status_code=400) from None
        await inbound.submit(event)
        return Response(status_code=204)

    if approvals_path is None:
        return router

    @router.get(f"{approvals_path}/{{space_id}}")
    async def list_approvals(  # pyright: ignore[reportUnusedFunction]
        space_id: str, thread_id: str | None = None
    ) -> list[dict[str, Any]]:
        pending = await inbound.pending_approvals(space_id, thread_id=thread_id)
        if pending is None:
            return []
        return _approval_items(pending)

    @router.post(f"{approvals_path}/{{space_id}}")
    async def decide(  # pyright: ignore[reportUnusedFunction]
        space_id: str, decisions: dict[str, Decision], thread_id: str | None = None
    ) -> dict[str, Any]:
        def build(pending: DeferredToolRequests) -> DeferredToolResults:
            items = _approval_items(pending)
            approval_ids = {item["tool_call_id"] for item in items}
            if set(decisions) - approval_ids:
                raise ConversationConflict(space_id)
            if missing := approval_ids - set(decisions):
                raise HTTPException(
                    status_code=400, detail=f"Every pending approval needs a decision; missing: {sorted(missing)}"
                )
            args = {item["tool_call_id"]: item["args"] for item in items}
            results: dict[str, ToolApproved | ToolDenied] = {}
            for tool_call_id, decision in decisions.items():
                if decision.action == "deny":
                    results[tool_call_id] = ToolDenied("The operator declined this message.")
                elif decision.text is not None:
                    results[tool_call_id] = ToolApproved(
                        override_args={**args.get(tool_call_id, {}), "text": decision.text}
                    )
                else:
                    results[tool_call_id] = ToolApproved()
            return pending.build_results(approvals=results)

        try:
            result = await inbound.resolve_approvals(space_id, build, thread_id=thread_id)
        except ApprovalNotFoundError:
            raise HTTPException(status_code=404, detail="Nothing is waiting for approval.") from None
        except (ValueError, ConversationConflict, UserError) as error:
            raise HTTPException(status_code=409, detail=f"The approval no longer applies: {error}") from None
        pending_after = _approval_items(result.output) if isinstance(result.output, DeferredToolRequests) else []
        return {
            "output": result.output if isinstance(result.output, str) else None,
            "pending": pending_after,
        }

    return router
