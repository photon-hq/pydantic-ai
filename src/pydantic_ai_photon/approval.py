"""Approval policies for ``send_message``.

A policy has the shape of Pydantic AI's own approval function, ``(ctx, tool_def, tool_args) -> bool``,
where ``True`` means the call needs approval. It is asked only about ``send_message``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeAlias

from pydantic_ai import RunContext
from pydantic_ai.tools import AgentDepsT, ToolDefinition

from pydantic_ai_photon._reply import current_reply

__all__ = ["ApprovalPolicy", "allow_inbound_space_replies"]

ApprovalPolicy: TypeAlias = Callable[[RunContext[AgentDepsT], ToolDefinition, dict[str, Any]], bool]
"""Returns ``True`` when a ``send_message`` call needs approval."""


def allow_inbound_space_replies(*, allow_attachments: bool = False) -> ApprovalPolicy[Any]:
    """Let a reply to an inbound message, in that same conversation, go out without approval.

    Any other send needs approval: to another conversation, to a new contact, or outside an inbound
    turn. A reply with attachments needs approval too, unless ``allow_attachments`` is set.
    """

    def needs_approval(ctx: RunContext[Any], tool_def: ToolDefinition, tool_args: dict[str, Any]) -> bool:
        space_id = tool_args.get("space_id")
        if not isinstance(space_id, str):
            return True
        if current_reply(space_id) is None:
            return True
        return bool(tool_args.get("attachments")) and not allow_attachments

    return needs_approval
