"""PhotonClient: the connection to one Photon project, and the details the model never sees.

It chooses which agent user sends in a space, puts the project's own line first when an iMessage
space is created, uploads attachments with keys derived from the send's idempotency key, and turns
every failure into a ``PhotonToolError`` carrying Photon's error code.
"""

from __future__ import annotations

import asyncio
import logging
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from os import getenv
from types import TracebackType
from typing import Any, Generic, TypeVar, cast

import photon_api.v2026_07_01.rpc_generated as rpc
from photon_api import (
    ApiError,
    ApiVersionError,
    HttpApiVersionErrorOrigin,
    PhotonError,
    ResponseValidationError,
    UploadFile,
)
from photon_api.v2026_07_01 import API_VERSION, AsyncPhoton
from pydantic import SecretStr, ValidationError

from pydantic_ai_photon._attachments import PreparedAttachment
from pydantic_ai_photon._recipients import AllowedRecipients, normalize_handle
from pydantic_ai_photon.models import EmailOptions, PhotonToolError, TelegramOptions

__all__ = ["DEFAULT_BASE_URL", "PHOTON_API_VERSION", "MessageContent", "PhotonClient"]

logger = logging.getLogger(__name__)

PHOTON_API_VERSION = API_VERSION
"""The Photon API version this package is written against. The dated SDK client sends it as ``Photon-Version``
on every request."""

DEFAULT_BASE_URL = "https://api.photon.codes"

_MAX_PAGE = 100
_CACHE_SIZE = 4096

K = TypeVar("K")
V = TypeVar("V")


class _BoundedCache(Generic[K, V]):
    """A dict that forgets its least recently used entries beyond ``size``."""

    def __init__(self, size: int = _CACHE_SIZE) -> None:
        self._size = size
        self._items: OrderedDict[K, V] = OrderedDict()

    def get(self, key: K) -> V | None:
        if key not in self._items:
            return None
        self._items.move_to_end(key)
        return self._items[key]

    def put(self, key: K, value: V) -> None:
        self._items[key] = value
        self._items.move_to_end(key)
        if len(self._items) > self._size:
            self._items.popitem(last=False)


@dataclass(frozen=True)
class MessageContent:
    """What one send carries. ``channel_options`` holds only the channel options that set something."""

    text: str | None
    format: str
    parent_message_id: str | None
    attachments: Sequence[PreparedAttachment]
    channel_options: Mapping[str, dict[str, Any]]

    @classmethod
    def prepare(
        cls,
        text: str | None,
        *,
        format: str = "plain",
        parent_message_id: str | None = None,
        attachments: Sequence[PreparedAttachment] = (),
        email: EmailOptions | None = None,
        telegram: TelegramOptions | None = None,
    ) -> MessageContent:
        options: dict[str, dict[str, Any]] = {}
        for channel, option in (("email", email), ("telegram", telegram)):
            if option is not None and (values := option.to_api()):
                options[channel] = values
        return cls(text or None, format, parent_message_id or None, attachments, options)

    def signature_payload(self) -> dict[str, Any]:
        """Everything that makes two sends the same send, for deriving a stable idempotency key."""
        return {
            "text": self.text,
            "format": self.format if self.text else None,
            "parent_message_id": self.parent_message_id,
            "attachments": [(file.filename, file.content_type, file.digest) for file in self.attachments],
            **self.channel_options,
        }

    def email_addresses(self, *fields: str) -> list[str]:
        email = self.channel_options.get("email", {})
        return [mailbox["address"] for field in fields for mailbox in email.get(field, [])]


def _input_model(operation: str) -> Any:
    name = "".join(part.capitalize() for part in operation.rsplit(".", 1)[-1].split("_")) + "Input"
    return getattr(rpc, name)


def _sdk_method(projects: Any, operation: str) -> Any:
    target = projects
    for name in operation.split("."):
        target = getattr(target, name)
    return target


def _resource_id(user: Mapping[str, Any]) -> str | None:
    """The line or email domain behind an agent user. Shared lines have none."""
    details = user.get("details")
    resource = details.get("resourceId") if isinstance(details, Mapping) else None
    return resource if isinstance(resource, str) and resource else None


def _remediation(value: Any) -> str | None:
    """What a problem's ``remediation`` tells the caller to do: its ``action``, then its ``documentation`` link."""
    if isinstance(value, str):
        return value or None
    if not isinstance(value, Mapping):
        return None
    remediation = cast(Mapping[str, Any], value)
    action, documentation = remediation.get("action"), remediation.get("documentation")
    if not isinstance(action, str) or not action:
        return None
    return f"{action} See {documentation}" if isinstance(documentation, str) and documentation else action


def _dump(result: Any) -> Any:
    if result is None or isinstance(result, bytes | dict | list):
        return result
    return result.model_dump(mode="json", by_alias=True)


def is_retryable(error: PhotonToolError) -> bool:
    """Whether the same request may succeed later: a lost connection, a timeout, rate limiting, or a 5xx."""
    return error.code == "TRANSPORT_ERROR" or error.status in (408, 429) or (error.status or 0) >= 500


class PhotonClient:
    """The connection to one Photon project.

    Share one client between the capability and the webhook handler of a long-running service, so
    they reuse one HTTP connection pool and one cache of senders and spaces. Close it with
    ``await client.aclose()`` or ``async with client:``.
    """

    def __init__(
        self,
        project_id: str | None = None,
        *,
        api_key: str | SecretStr | None = None,
        agent_user_id: str | None = None,
        base_url: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        """Create a client.

        Args:
            project_id: The Photon project ID. Defaults to ``PHOTON_PROJECT_ID``.
            api_key: A project API key (``pho_sk_...``). Defaults to ``PHOTON_API_KEY``.
            agent_user_id: The agent user that sends. Defaults to ``PHOTON_AGENT_USER_ID``, then to the
                project's agent user in each space.
            base_url: The API base URL. Defaults to ``PHOTON_API_URL``, then ``https://api.photon.codes``.
            timeout: Per-request timeout in seconds.
        """
        resolved_project = project_id or getenv("PHOTON_PROJECT_ID")
        if not resolved_project:
            raise ValueError("No Photon project ID. Pass project_id or set PHOTON_PROJECT_ID.")
        key = api_key.get_secret_value() if isinstance(api_key, SecretStr) else api_key
        key = key or getenv("PHOTON_API_KEY")
        if not key:
            raise ValueError("No Photon API key. Pass api_key or set PHOTON_API_KEY.")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.project_id: str = resolved_project
        self.base_url: str = (base_url or getenv("PHOTON_API_URL") or DEFAULT_BASE_URL).rstrip("/")
        self._api_key = SecretStr(key)
        self._agent_user_id = agent_user_id or getenv("PHOTON_AGENT_USER_ID") or None
        self._timeout = timeout
        self._sdk: AsyncPhoton | None = None
        self._agent_users: dict[str, list[dict[str, Any]]] = {}
        self._agent_user_locks: dict[str, asyncio.Lock] = {}
        self._spaces: _BoundedCache[str, dict[str, Any]] = _BoundedCache()
        self._senders: _BoundedCache[str, str] = _BoundedCache()

    def __repr__(self) -> str:
        return f"PhotonClient(project_id={self.project_id!r}, base_url={self.base_url!r})"

    @property
    def agent_user_id(self) -> str | None:
        """The configured sending agent user, if one was set."""
        return self._agent_user_id

    async def __aenter__(self) -> PhotonClient:
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the HTTP connections. The client opens new ones if it is used again."""
        if self._sdk is not None:
            sdk, self._sdk = self._sdk, None
            await sdk.close()

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key.get_secret_value()}"}

    def _client(self) -> AsyncPhoton:
        if self._sdk is None:
            self._sdk = AsyncPhoton(base_url=self.base_url, headers=self._headers, timeout=self._timeout)
        return self._sdk

    def _scrub(self, text: str) -> str:
        return text.replace(self._api_key.get_secret_value(), "[REDACTED]")

    def _to_tool_error(self, error: Exception) -> PhotonToolError:
        if isinstance(error, PhotonToolError):
            return error
        if isinstance(error, ApiVersionError) and isinstance(error.origin, HttpApiVersionErrorOrigin):
            error = error.origin.error
        if isinstance(error, ApiError):
            body = cast(dict[str, Any], error.body) if isinstance(error.body, dict) else {}
            code = str(body.get("code") or f"HTTP_{error.status}")
            message = str(body.get("detail") or body.get("title") or error)
            issues = [
                str(issue["message"])
                for issue in cast(list[Any], body.get("issues") or [])
                if isinstance(issue, dict) and cast(dict[str, Any], issue).get("message")
            ]
            if issues:
                message = f"{message}: " + "; ".join(issues)
            remediation = _remediation(body.get("remediation"))
            return PhotonToolError(
                code,
                self._scrub(message),
                hint=self._scrub(remediation) if remediation else None,
                status=error.status,
                request_id=error.request_id,
            )
        if isinstance(error, ResponseValidationError):
            return PhotonToolError("RESPONSE_INVALID", self._scrub(str(error)), request_id=error.request_id)
        if isinstance(error, PhotonError):
            # The SDK raises "Photon request failed" from the last httpx error; naming its class tells a
            # timeout or a refused connection apart from a DNS or TLS failure, without echoing the request.
            cause = error.__cause__
            detail = f"{error} ({type(cause).__name__})" if cause is not None else str(error)
            return PhotonToolError("TRANSPORT_ERROR", self._scrub(detail), request_id=error.request_id)
        if isinstance(error, ValidationError):
            return PhotonToolError(
                "INVALID_INPUT", f"The arguments do not match the Photon API: {error.errors()[0]['msg']}"
            )
        return PhotonToolError("CLIENT_ERROR", self._scrub(f"{type(error).__name__}: {error}"))

    def _input(self, operation: str, parts: Mapping[str, Any]) -> Any:
        model = _input_model(operation)
        path = model.model_fields.get("path")
        fields = path.annotation.model_fields if path is not None else {}
        aliases = {info.alias or name for name, info in fields.items()}
        project_param = next((name for name in ("projectId", "id") if name in aliases), None)
        if project_param is None:
            raise RuntimeError(f"Photon SDK operation {operation} has no projectId or id path parameter.")
        merged = dict(parts)
        merged["path"] = {**merged.get("path", {}), project_param: self.project_id}
        return model.model_validate(merged)

    async def request(self, operation: str, **parts: Any) -> Any:
        """Call one Photon API operation in this project.

        ``operation`` is the SDK method name under ``projects`` (``platforms.list_resources`` reaches a
        nested resource), and ``parts`` are the SDK input members: path, query, body, headers.
        """
        try:
            method = _sdk_method(self._client().projects, operation)
            logger.debug("Photon %s", operation)
            return _dump(await method(self._input(operation, parts)))
        except Exception as error:
            raise self._to_tool_error(error) from None

    # -- senders and spaces ------------------------------------------------------

    async def space(self, space_id: str) -> dict[str, Any]:
        """Read a space for choosing its sender, cached by ID.

        Only the platform and the agent user in the space matter here, and neither changes. Anything
        that shows participants to the model reads the space fresh.
        """
        space = self._spaces.get(space_id)
        if space is None:
            space = cast(dict[str, Any], await self.request("get_space", path={"spaceId": space_id}))
            self._spaces.put(space_id, space)
        return space

    async def _agent_users_on(self, platform: str, refresh: bool) -> list[dict[str, Any]]:
        """The project's agent users on a platform. Photon cannot filter by kind, so every page is read."""
        if not refresh and platform in self._agent_users:
            return self._agent_users[platform]
        lock = self._agent_user_locks.setdefault(platform, asyncio.Lock())
        async with lock:
            if not refresh and platform in self._agent_users:
                return self._agent_users[platform]
            agents: list[dict[str, Any]] = []
            seen_ids: set[str] = set()
            query: dict[str, Any] = {"platform": platform, "pageSize": _MAX_PAGE}
            seen_tokens: set[str] = set()
            while True:
                page = cast(dict[str, Any], await self.request("list_users", query=query))
                for user in page.get("items", []):
                    user_id = user.get("id")
                    if user.get("kind") == "agent" and isinstance(user_id, str) and user_id not in seen_ids:
                        seen_ids.add(user_id)
                        agents.append(user)
                token = page.get("nextPageToken")
                if not token or token in seen_tokens:
                    break
                seen_tokens.add(token)
                query = {**query, "pageToken": token}
            self._agent_users[platform] = await self._drop_released(agents)
            return self._agent_users[platform]

    async def _drop_released(self, agents: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Drop agent users whose line or email domain the project has released.

        Photon keeps listing them as agents, so a project that moved to a new line would otherwise
        have two candidate senders. Reading resources needs platforms:read; without it every
        candidate is kept.
        """
        if not any(_resource_id(user) for user in agents):
            return agents
        active: set[str] = set()
        query: dict[str, Any] = {"state": "active", "pageSize": _MAX_PAGE}
        seen_tokens: set[str] = set()
        try:
            while True:
                page = cast(dict[str, Any], await self.request("platforms.list_resources", query=query))
                active.update(resource["id"] for resource in page.get("resources", []))
                token = page.get("nextPageToken")
                if not token or token in seen_tokens:
                    break
                seen_tokens.add(token)
                query = {**query, "pageToken": token}
        except PhotonToolError as error:
            logger.debug("Photon could not list active resources (%s); keeping all agent users", error.code)
            return agents
        return [user for user in agents if not _resource_id(user) or _resource_id(user) in active]

    async def resolve_sender(self, space_id: str) -> str:
        """The agent user that sends in a space: the configured one, or the project's agent user in that space."""
        if self._agent_user_id:
            return self._agent_user_id
        cached = self._senders.get(space_id)
        if cached is not None:
            return cached
        space = await self.space(space_id)
        platform = str(space.get("platform", ""))
        participants = set(space.get("participantIds", []))
        candidates: list[dict[str, Any]] = []
        for refresh in (False, True):
            candidates = await self._agent_users_on(platform, refresh)
            in_space = [user for user in candidates if user["id"] in participants]
            sender: str | None = None
            if len(in_space) == 1:
                sender = in_space[0]["id"]
            elif refresh and not in_space and len(candidates) == 1:
                sender = candidates[0]["id"]
            if sender is not None:
                self._senders.put(space_id, sender)
                return sender
            if refresh and len(in_space) > 1:
                candidates = in_space
                break
        ids = ", ".join(user["id"] for user in candidates) or "none"
        raise PhotonToolError(
            "SENDER_UNRESOLVED",
            f"Cannot tell which agent user sends in {space_id} ({platform}). Candidates: {ids}.",
            hint="Set agent_user_id on PhotonCapability or PHOTON_AGENT_USER_ID.",
        )

    async def create_or_get_space(
        self,
        platform: str,
        participant_ids: Sequence[str],
        *,
        idempotency_key: str,
        agent_user_id: str | None = None,
        preferred_agent_user_id: str | None = None,
    ) -> dict[str, Any]:
        """Create or get a space with the project's agent user added. iMessage needs it listed first."""
        participants = list(dict.fromkeys(participant_ids))
        fixed = self._agent_user_id or agent_user_id
        if fixed:
            agent_ids = [fixed]
        else:
            agents = await self._agent_users_on(platform, refresh=False)
            if len(agents) != 1:
                agents = await self._agent_users_on(platform, refresh=True)
            agent_ids = [user["id"] for user in agents]
        if not any(agent_id in participants for agent_id in agent_ids):
            if len(agent_ids) == 1:
                chosen = agent_ids[0]
            elif preferred_agent_user_id and preferred_agent_user_id in agent_ids:
                chosen = preferred_agent_user_id
            else:
                raise PhotonToolError(
                    "SENDER_UNRESOLVED",
                    f"The project has {len(agent_ids)} agent users on {platform}: {', '.join(agent_ids) or 'none'}.",
                    hint="Set agent_user_id on PhotonCapability or PHOTON_AGENT_USER_ID.",
                )
            participants.append(chosen)
        if platform == "imessage":
            participants.sort(key=lambda user_id: user_id not in agent_ids)
        space = cast(
            dict[str, Any] | None,
            await self.request(
                "create_or_get_space",
                body={"platform": platform, "participantIds": participants},
                headers={"idempotency_key": idempotency_key},
            ),
        )
        if space is None:
            raise PhotonToolError(
                "SPACE_CREATION_PENDING",
                "Photon accepted the conversation creation asynchronously (HTTP 202); no space ID is available yet.",
                status=202,
            )
        self._spaces.put(space["id"], space)
        in_space = [aid for aid in agent_ids if aid in set(space.get("participantIds") or participants)]
        if len(in_space) == 1:
            self._senders.put(space["id"], in_space[0])
        return space

    # -- sending -----------------------------------------------------------------

    async def check_people(
        self, allowed: AllowedRecipients, user_ids: Sequence[str], extra_handles: Sequence[str] = ()
    ) -> list[str]:
        """Refuse unless every one of these users, apart from the project's own lines, is allowed.

        Returns their handles.
        """
        users = await asyncio.gather(
            *(self.request("get_user", path={"userId": user_id}) for user_id in dict.fromkeys(user_ids))
        )
        people = [str(user.get("handle") or "") for user in users if user.get("kind") != "agent"]
        allowed.check(people)
        if extra_handles:
            allowed.check(extra_handles)
        return people

    async def check_recipients(
        self, allowed: AllowedRecipients, space_id: str, content: MessageContent
    ) -> Mapping[str, dict[str, Any]]:
        """Refuse a send that would reach anyone who is not allowed. Returns the channel options to send with.

        The space is read fresh, because people can join a group after it was cached.
        """
        space = cast(dict[str, Any], await self.request("get_space", path={"spaceId": space_id}))
        people = await self.check_people(
            allowed, space.get("participantIds") or [], content.email_addresses("cc", "bcc", "replyTo")
        )
        if space.get("platform") != "email":
            return content.channel_options
        # Photon fills an omitted To and Cc from the email being answered, including its Reply-To, which can name
        # people who are not in the space. Setting both, even to an empty list, sends to the checked people only.
        copied = {normalize_handle(address) for address in content.email_addresses("cc", "bcc")}
        email = {
            "cc": [],
            **content.channel_options.get("email", {}),
            "to": [{"address": person} for person in people if normalize_handle(person) not in copied],
        }
        return {**content.channel_options, "email": email}

    async def send(
        self,
        space_id: str,
        content: MessageContent,
        *,
        idempotency_key: str,
        sender_id: str | None = None,
        allowed_recipients: AllowedRecipients | None = None,
    ) -> dict[str, Any]:
        """Upload the attachments, then send text, attachments, or both as one message.

        With ``allowed_recipients``, nothing is uploaded or sent unless everyone it would reach is allowed.
        """
        if not content.text and not content.attachments:
            raise PhotonToolError("INVALID_INPUT", "Pass text, attachments, or both.")
        channel_options = content.channel_options
        if allowed_recipients is not None:
            channel_options = await self.check_recipients(allowed_recipients, space_id, content)
        sender = sender_id or await self.resolve_sender(space_id)
        parts: list[dict[str, Any]] = []
        if content.text:
            parts.append({"type": "text", "text": content.text, "format": content.format})
        for index, file in enumerate(content.attachments):
            body = UploadFile(data=file.data, content_type=file.content_type, filename=file.filename)
            attachment = await self.request(
                "upload_attachment",
                body=body,
                headers={"idempotency_key": f"{idempotency_key}.att.{index}.{file.digest[:16]}"},
            )
            parts.append({"type": "attachment", "attachmentId": attachment["id"]})
        message: dict[str, Any] = {
            "spaceId": space_id,
            "senderId": sender,
            "content": parts[0] if len(parts) == 1 else {"type": "group", "parts": parts},
            **channel_options,
        }
        if content.parent_message_id:
            message["parentMessageId"] = content.parent_message_id
        try:
            sent = await self.request("send_message", body=message, headers={"idempotency_key": idempotency_key})
        except PhotonToolError as error:
            if error.code == "UNSUPPORTED_CONTENT" and len(parts) > 1:
                error.hint = (
                    "This line cannot carry text and an attachment in one message. "
                    "Call send_message separately for the text and for each attachment."
                )
            raise
        return cast(dict[str, Any], sent)
