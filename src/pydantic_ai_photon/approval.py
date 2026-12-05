"""Approval policies for ``send_message``.

A policy has the shape of Pydantic AI's own approval function, ``(ctx, tool_def, tool_args) -> bool``,
where ``True`` means the call needs approval. It is asked only about ``send_message``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, TypeAlias

from pydantic_ai import DeferredToolRequests, RunContext
from pydantic_ai.tools import AgentDepsT, ToolDefinition

from pydantic_ai_photon._reply import current_reply
from pydantic_ai_photon.models import EmailOptions

__all__ = ["ApprovalPolicy", "SendApproval", "allow_inbound_space_replies", "inspect_send_approvals"]

ApprovalPolicy: TypeAlias = Callable[[RunContext[AgentDepsT], ToolDefinition, dict[str, Any]], bool]
"""Returns ``True`` when a ``send_message`` call needs approval."""


def _has_extra_recipients(email: Any) -> bool:
    if email is None:
        return False
    if isinstance(email, EmailOptions):
        return bool(email.cc or email.bcc or email.reply_to)
    if isinstance(email, Mapping):
        return bool(email.get("cc") or email.get("bcc") or email.get("reply_to") or email.get("replyTo"))
    return True


def allow_inbound_space_replies(*, allow_attachments: bool = False) -> ApprovalPolicy[Any]:
    """Let a reply to an inbound message, in that same conversation, go out without approval.

    Any other send needs approval: to another conversation, to a new contact, with email copy or
    reply-to addresses, or outside an inbound turn. A reply with attachments needs approval too,
    unless ``allow_attachments`` is set.
    """

    def needs_approval(ctx: RunContext[Any], tool_def: ToolDefinition, tool_args: dict[str, Any]) -> bool:
        space_id = tool_args.get("space_id")
        if (
            not isinstance(space_id, str)
            or current_reply(space_id) is None
            or _has_extra_recipients(tool_args.get("email"))
        ):
            return True
        return bool(tool_args.get("attachments")) and not allow_attachments

    return needs_approval


@dataclass(frozen=True)
class SendApproval:
    """One ``send_message`` call waiting for approval, and the arguments it will run with."""

    tool_call_id: str
    tool_name: str
    args: dict[str, Any]


def inspect_send_approvals(requests: DeferredToolRequests) -> list[SendApproval]:
    """The ``send_message`` calls in ``requests``, with what each is about to send.

    Reads the validated arguments, and falls back to the raw tool-call arguments when there are
    none, as for a run that ``run_stream()`` ended (pydantic/pydantic-ai#13690). Prefixed tool
    names, such as ``photon_send_message``, are recognized.
    """
    approvals: list[SendApproval] = []
    for call in requests.approvals:
        if call.tool_name != "send_message" and not call.tool_name.endswith("_send_message"):
            continue
        args = requests.validated_args.get(call.tool_call_id)
        if args is None:
            try:
                args = call.args_as_dict()
            except ValueError:
                args = {}
        approvals.append(SendApproval(call.tool_call_id, call.tool_name, dict(args)))
    return approvals
