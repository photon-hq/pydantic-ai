"""PhotonCapability: plug Photon messaging into a Pydantic AI agent."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property
from os import getenv
from pathlib import Path
from typing import Any

from pydantic import SecretStr
from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.capabilities.abstract import WrapRunHandler
from pydantic_ai.run import AgentRunResult
from pydantic_ai.tools import AgentDepsT
from pydantic_ai.toolsets import AbstractToolset

from pydantic_ai_photon._reply import active_reply
from pydantic_ai_photon.approval import ApprovalPolicy
from pydantic_ai_photon.client import PhotonClient
from pydantic_ai_photon.models import ToolName
from pydantic_ai_photon.toolset import PhotonToolset, build_instructions, enabled_tools, run_client

__all__ = ["Photon", "PhotonCapability"]


@dataclass(init=False)
class PhotonCapability(AbstractCapability[AgentDepsT]):
    """Lets an agent message people over iMessage, SMS, WhatsApp, email, and Telegram through Photon.

    ``send_message`` needs approval by default, so the agent's output type must include
    ``DeferredToolRequests``. Pass ``approval_policy=False`` to send without confirmation, or a
    policy such as ``allow_inbound_space_replies()``.
    """

    client: PhotonClient | None = field(default=None, repr=False)
    project_id: str | None = None
    api_key: SecretStr | None = field(default=None, repr=False)
    agent_user_id: str | None = None
    base_url: str | None = None
    include_tools: tuple[ToolName, ...] | None = None
    exclude_tools: tuple[ToolName, ...] | None = None
    all_tools: bool = False
    approval_policy: ApprovalPolicy[AgentDepsT] | bool = True
    allowed_recipients: tuple[str, ...] | None = None
    include_instructions: bool = True
    tool_prefix: str | None = None
    attachment_dir: Path | None = None
    attachment_roots: tuple[Path, ...] | None = None

    def __init__(
        self,
        *,
        client: PhotonClient | None = None,
        project_id: str | None = None,
        api_key: str | SecretStr | None = None,
        agent_user_id: str | None = None,
        base_url: str | None = None,
        include_tools: Sequence[ToolName] | None = None,
        exclude_tools: Sequence[ToolName] | None = None,
        all_tools: bool = False,
        approval_policy: ApprovalPolicy[AgentDepsT] | bool = True,
        allowed_recipients: Sequence[str] | None = None,
        include_instructions: bool = True,
        tool_prefix: str | None = None,
        attachment_dir: str | Path | None = None,
        attachment_roots: Sequence[str | Path] | None = None,
        id: str | None = "photon",
        description: str | None = None,
        defer_loading: bool = False,
    ) -> None:
        """Create the capability.

        Args:
            client: A shared ``PhotonClient``. Pass one in a long-running service so runs reuse its
                connections and caches. Without it, each run opens a client and closes it at the end.
            project_id: The Photon project ID. Defaults to ``PHOTON_PROJECT_ID``.
            api_key: A project API key (``pho_sk_...``). Defaults to ``PHOTON_API_KEY``.
            agent_user_id: The agent user that sends. Defaults to ``PHOTON_AGENT_USER_ID``.
            base_url: The API base URL. Defaults to ``PHOTON_API_URL``, then ``https://api.photon.codes``.
            include_tools: The tools to turn on. Defaults to the five default tools.
            exclude_tools: Tools to turn off.
            all_tools: Turn on every tool.
            approval_policy: ``True`` (default) asks for approval on every send, ``False`` never does, and a
                function ``(ctx, tool_def, tool_args) -> bool`` decides per call.
            allowed_recipients: The only people the model may message, as phone numbers, email addresses, or
                platform usernames. Checked on every send, replies and approved sends included. Defaults to
                no restriction; an empty list allows nobody.
            include_instructions: Add a short system instruction about the tools that are on.
            tool_prefix: A prefix for the tool names, such as ``"photon"`` for ``photon_send_message``.
            attachment_dir: A directory the model may send local files from.
            attachment_roots: The directories the model may send local files from. Defaults to
                ``attachment_dir``; an empty list turns local files off.
            id: The capability ID.
            description: The capability description.
            defer_loading: Hide the tools until the model loads the capability.
        """
        if client is not None and any(value is not None for value in (project_id, api_key, base_url, agent_user_id)):
            raise ValueError("Pass either client or the connection options (project_id, api_key, ...), not both.")
        if client is None:
            if not (project_id or getenv("PHOTON_PROJECT_ID")):
                raise ValueError("No Photon project ID. Pass project_id or set PHOTON_PROJECT_ID.")
            if not (api_key or getenv("PHOTON_API_KEY")):
                raise ValueError("No Photon API key. Pass api_key or set PHOTON_API_KEY.")
        self.client = client
        self.project_id = client.project_id if client is not None else project_id
        self.api_key = SecretStr(api_key) if isinstance(api_key, str) else api_key
        self.agent_user_id = agent_user_id
        self.base_url = client.base_url if client is not None else base_url
        self.include_tools = tuple(include_tools) if include_tools is not None else None
        self.exclude_tools = tuple(exclude_tools) if exclude_tools is not None else None
        self.all_tools = all_tools
        self.approval_policy = approval_policy
        if isinstance(allowed_recipients, str):
            raise ValueError("allowed_recipients must be a list of handles, not a single string.")
        self.allowed_recipients = tuple(allowed_recipients) if allowed_recipients is not None else None
        self.include_instructions = include_instructions
        self.tool_prefix = tool_prefix
        self.attachment_dir = Path(attachment_dir) if attachment_dir is not None else None
        self.attachment_roots = tuple(Path(root) for root in attachment_roots) if attachment_roots is not None else None
        self.id = id
        self.description = description
        self.defer_loading = defer_loading
        _ = self._toolset

    @cached_property
    def _enabled(self) -> tuple[ToolName, ...]:
        return enabled_tools(self.include_tools, self.exclude_tools, self.all_tools)

    @cached_property
    def _toolset(self) -> PhotonToolset[AgentDepsT]:
        return PhotonToolset[AgentDepsT](
            self.client,
            include_tools=self._enabled,
            approval_policy=self.approval_policy,
            allowed_recipients=self.allowed_recipients,
            attachment_dir=self.attachment_dir,
            attachment_roots=self.attachment_roots,
            id=self.id,
            _client_per_run=self.client is None,
            _tool_prefix=self.tool_prefix,
        )

    @classmethod
    def get_serialization_name(cls) -> str | None:
        return "PhotonCapability"

    @classmethod
    def from_spec(
        cls,
        *,
        project_id: str | None = None,
        agent_user_id: str | None = None,
        base_url: str | None = None,
        include_tools: list[ToolName] | None = None,
        exclude_tools: list[ToolName] | None = None,
        all_tools: bool = False,
        approval_policy: bool = True,
        allowed_recipients: list[str] | None = None,
        include_instructions: bool = True,
        tool_prefix: str | None = None,
        attachment_dir: str | None = None,
        attachment_roots: list[str] | None = None,
        id: str | None = "photon",
        description: str | None = None,
        defer_loading: bool = False,
    ) -> PhotonCapability[Any]:
        """Build from an agent spec file (``Agent.from_spec`` / ``Agent.from_file``).

        The API key is read from ``PHOTON_API_KEY``, so it never sits in a spec file. In a spec,
        ``approval_policy`` is a boolean; a policy function has to be passed in code.
        """
        return cls(
            project_id=project_id,
            agent_user_id=agent_user_id,
            base_url=base_url,
            include_tools=include_tools,
            exclude_tools=exclude_tools,
            all_tools=all_tools,
            approval_policy=approval_policy,
            allowed_recipients=allowed_recipients,
            include_instructions=include_instructions,
            tool_prefix=tool_prefix,
            attachment_dir=attachment_dir,
            attachment_roots=attachment_roots,
            id=id,
            description=description,
            defer_loading=defer_loading,
        )

    def get_instructions(self) -> str | None:
        return build_instructions(self._enabled, tool_prefix=self.tool_prefix) if self.include_instructions else None

    def get_toolset(self) -> AbstractToolset[AgentDepsT] | None:
        if self.tool_prefix:
            return self._toolset.prefixed(self.tool_prefix)
        return self._toolset

    async def wrap_run(self, ctx: RunContext[AgentDepsT], *, handler: WrapRunHandler) -> AgentRunResult[Any]:
        if self.client is not None:
            return self._decide_auto_reply(ctx, await handler(), self.client.project_id)
        client = PhotonClient(
            self.project_id, api_key=self.api_key, agent_user_id=self.agent_user_id, base_url=self.base_url
        )
        token = run_client.set(client)
        try:
            return self._decide_auto_reply(ctx, await handler(), client.project_id)
        finally:
            run_client.reset(token)
            await client.aclose()

    def _decide_auto_reply(
        self, ctx: RunContext[AgentDepsT], result: AgentRunResult[Any], project_id: str
    ) -> AgentRunResult[Any]:
        """Record whether InboundProcessor may send the run's final text without approval.

        The automatic reply is a send like any other, so the same approval policy decides it.
        """
        context = active_reply(project_id)
        if context is not None and isinstance(result.output, str):
            context.allowed_recipients = self._toolset.allowed_recipients
            context.auto_reply_allowed = self._toolset.plain_reply_allowed(ctx, context.space_id, result.output)
        return result


Photon = PhotonCapability
