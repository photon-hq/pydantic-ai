"""Inbound messages: verify a webhook delivery, then answer it with the agent.

``parse_webhook`` checks the signature and the event. ``InboundProcessor`` does the rest: it records
each event by ID so a redelivery is skipped, batches messages that arrive close together, runs one
turn per conversation at a time, loads and saves the conversation, and picks up events a crash left
unfinished.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from os import getenv
from pathlib import Path
from types import TracebackType
from typing import Any, Generic, cast

from photon_api import WebhookVerificationError, verify_webhook
from pydantic_ai import Agent, DeferredToolRequests, DeferredToolResults
from pydantic_ai.conversation import Conversation
from pydantic_ai.conversation_store import ConversationConflict, ConversationStore
from pydantic_ai.messages import BinaryContent, UserContent
from pydantic_ai.run import AgentRunResult
from pydantic_ai.tools import AgentDepsT, ToolDenied

from pydantic_ai_photon._event_log import EventLog
from pydantic_ai_photon._reply import PhotonReplyContext, event_key, reply_context
from pydantic_ai_photon.client import MessageContent, PhotonClient
from pydantic_ai_photon.models import PhotonToolError

__all__ = [
    "SUPPORTED_API_VERSIONS",
    "InboundProcessor",
    "PhotonMessage",
    "PhotonWebhookEvent",
    "WebhookAuthError",
    "WebhookPayloadError",
    "parse_webhook",
]

logger = logging.getLogger(__name__)

SUPPORTED_API_VERSIONS = frozenset({"2026-07-01"})
"""The webhook API versions this package reads. A destination's version is fixed when it is created."""

SUPERSEDED = "Superseded by a newer inbound message from the user."

_ANSWERED_CONTENT = frozenset({"text", "attachment", "group"})
_MODEL_IMAGE_TYPES = frozenset({"image/jpeg", "image/png", "image/webp", "image/gif"})
_MAX_IMAGE_BYTES = 20 * 1024 * 1024


class WebhookAuthError(Exception):
    """The delivery has no valid signature. Answer it with 401."""


class WebhookPayloadError(Exception):
    """The delivery is signed but cannot be used: malformed, for another project, or an unsupported version.
    Answer it with 400."""


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _related_id(record: Mapping[str, Any], name: str) -> str | None:
    relation = record.get(name)
    if relation is None:
        return None
    if not isinstance(relation, Mapping):
        raise WebhookPayloadError(f"Malformed message relationship: {name}")
    return _text(cast(Mapping[str, Any], relation).get("id"))


def _parts(content: Mapping[str, Any]) -> list[dict[str, Any]]:
    parts = content.get("parts") if content.get("type") == "group" else [content]
    if not isinstance(parts, list) or not all(isinstance(part, dict) for part in parts):
        raise WebhookPayloadError("Malformed message content")
    for part in cast(list[dict[str, Any]], parts):
        if part.get("type") == "text" and not isinstance(part.get("text"), str):
            raise WebhookPayloadError("Malformed message text")
        if part.get("type") == "attachment" and not _text(part.get("attachmentId")):
            raise WebhookPayloadError("Missing attachment ID")
    return cast(list[dict[str, Any]], parts)


@dataclass(frozen=True)
class PhotonMessage:
    """The fields of an inbound message needed to answer it. ``agent_user_id`` is the line that received it."""

    id: str
    platform: str
    space_id: str
    sender_id: str
    sender_kind: str | None
    agent_user_id: str | None
    content: dict[str, Any]
    parent_message_id: str | None = None

    @classmethod
    def from_api(cls, message: Mapping[str, Any]) -> PhotonMessage:
        message_id, platform = _text(message.get("id")), _text(message.get("platform"))
        space_id, sender_id = _related_id(message, "space"), _related_id(message, "sentBy")
        if not (message_id and platform and space_id and sender_id):
            raise WebhookPayloadError("Missing message routing identity")
        content = message.get("content")
        if not isinstance(content, Mapping) or not _text(cast(Mapping[str, Any], content).get("type")):
            raise WebhookPayloadError("Missing message content type")
        content = dict(cast(Mapping[str, Any], content))
        if content["type"] in _ANSWERED_CONTENT:
            _parts(content)
        sent_by = message.get("sentBy")
        sender_kind = cast(Mapping[str, Any], sent_by).get("kind") if isinstance(sent_by, Mapping) else None
        return cls(
            id=message_id,
            platform=platform,
            space_id=space_id,
            sender_id=sender_id,
            sender_kind=sender_kind if isinstance(sender_kind, str) else None,
            agent_user_id=_related_id(message, "receivedBy"),
            content=content,
            parent_message_id=_text(message.get("parentMessageId")),
        )

    @property
    def content_type(self) -> str:
        return str(self.content.get("type", ""))

    def text(self) -> str:
        """The text of a text message, or the text parts of a group joined by newlines."""
        return "\n".join(part["text"] for part in _parts(self.content) if part.get("type") == "text")

    def attachment_ids(self) -> list[str]:
        return [part["attachmentId"] for part in _parts(self.content) if part.get("type") == "attachment"]


@dataclass(frozen=True)
class PhotonWebhookEvent:
    """One verified Photon event. ``raw`` is the event exactly as delivered."""

    id: str
    type: str
    project_id: str
    message: PhotonMessage | None
    raw: dict[str, Any] = field(repr=False)

    @classmethod
    def from_payload(cls, payload: Any) -> PhotonWebhookEvent:
        if not isinstance(payload, dict):
            raise WebhookPayloadError("Malformed event")
        event = cast(dict[str, Any], payload)
        event_id, event_type = _text(event.get("id")), _text(event.get("type"))
        data = event.get("data")
        if not (event_id and event_type) or not isinstance(data, dict):
            raise WebhookPayloadError("Malformed event envelope")
        data = cast(dict[str, Any], data)
        project_id = _text(data.get("projectId"))
        if project_id is None:
            raise WebhookPayloadError("The event has no project")
        api_version = event.get("apiVersion")
        if api_version is not None and api_version not in SUPPORTED_API_VERSIONS:
            raise WebhookPayloadError(f"Unsupported webhook API version {api_version!r}")
        message = None
        if event_type.startswith("message."):
            obj = data.get("object")
            if not isinstance(obj, dict):
                raise WebhookPayloadError("The message event has no message")
            message = PhotonMessage.from_api(cast(dict[str, Any], obj))
        return cls(event_id, event_type, project_id, message, event)


def parse_webhook(
    body: bytes | str,
    headers: Mapping[str, str],
    *,
    secret: str | None = None,
    expected_project_id: str | None = None,
) -> PhotonWebhookEvent:
    """Verify a webhook delivery and read its event.

    Pass the request body exactly as it arrived. ``secret`` defaults to ``PHOTON_WEBHOOK_SECRET``.
    The timestamp must be within five minutes, and during a secret rotation either secret verifies.

    Raises:
        WebhookAuthError: The signature is missing or wrong. Answer 401.
        WebhookPayloadError: The event is malformed, belongs to another project, or uses an API
            version this package does not read. Answer 400.
        ValueError: No signing secret is configured, or it is not a ``whsec_`` secret.
    """
    signing_secret = secret or getenv("PHOTON_WEBHOOK_SECRET")
    if not signing_secret:
        raise ValueError("No webhook signing secret. Pass secret or set PHOTON_WEBHOOK_SECRET.")
    try:
        verify_webhook(body, headers, secret=signing_secret)
    except WebhookVerificationError as error:
        raise WebhookAuthError(str(error)) from None
    try:
        payload = json.loads(body)
    except ValueError:
        raise WebhookPayloadError("The body is not JSON") from None
    event = PhotonWebhookEvent.from_payload(payload)
    delivery_id = next((value for name, value in headers.items() if name.lower() == "webhook-id"), None)
    if delivery_id != event.id:
        raise WebhookPayloadError("The webhook-id header does not match the event ID")
    if expected_project_id is not None and event.project_id != expected_project_id:
        raise WebhookPayloadError("The event belongs to another project")
    return event


# -- inbound media ------------------------------------------------------------------


def _is_model_image(mime: str, data: bytes) -> bool:
    """Whether the bytes start with the signature of the declared image type."""
    if mime == "image/jpeg":
        return data.startswith(b"\xff\xd8\xff")
    if mime == "image/png":
        return data.startswith(b"\x89PNG\r\n\x1a\n")
    if mime == "image/gif":
        return data.startswith((b"GIF87a", b"GIF89a"))
    return mime == "image/webp" and data[:4] == b"RIFF" and data[8:12] == b"WEBP"


async def _attachment_content(client: PhotonClient, attachment_id: str) -> UserContent:
    """An image the model can read, or a short note describing the attachment."""
    try:
        meta = cast(dict[str, Any], await client.request("get_attachment", path={"attachmentId": attachment_id}))
    except PhotonToolError as error:
        logger.warning("Photon: could not read attachment %s: %s", attachment_id, error.code)
        return f"(Attachment {attachment_id} could not be read.)"
    mime = str(meta.get("contentType") or "application/octet-stream")
    name = meta.get("filename") or "unnamed"
    size = meta.get("sizeBytes")
    described = f"{name}, {mime}" + (f", {size} bytes" if size is not None else "")
    if mime not in _MODEL_IMAGE_TYPES:
        return f"(Attachment {attachment_id}: {described}. It was not opened.)"
    if isinstance(size, int) and size > _MAX_IMAGE_BYTES:
        return f"(Attachment {attachment_id}: {described}. Too large to show.)"
    try:
        data = await client.request("download_attachment", path={"attachmentId": attachment_id})
    except PhotonToolError as error:
        logger.warning("Photon: could not download attachment %s: %s", attachment_id, error.code)
        return f"(Attachment {attachment_id}: {described}. It could not be downloaded.)"
    if not isinstance(data, bytes) or not _is_model_image(mime, data):
        return f"(Attachment {attachment_id}: {described}. Its content is not a readable {mime} image.)"
    return BinaryContent(data=data, media_type=mime)


# -- the processor --------------------------------------------------------------------


@dataclass
class _Batch:
    events: list[PhotonWebhookEvent]
    first_at: float
    timer: asyncio.TimerHandle | None = None


class InboundProcessor(Generic[AgentDepsT]):
    """Answer inbound messages with an agent.

    ``submit`` records the event and returns; a worker in this process does the rest. Use it as an
    async context manager around the application's lifetime: entering starts the worker and picks up
    events a crash left unfinished, leaving waits for running turns.

    Only one process may use a database: the per-conversation lock is in memory.
    """

    def __init__(
        self,
        agent: Agent[AgentDepsT, Any],
        *,
        client: PhotonClient | None = None,
        database: str | Path | None = None,
        store: ConversationStore | None = None,
        deps: AgentDepsT = None,
        batch_window: float = 5.0,
        batch_max_wait: float = 10.0,
    ) -> None:
        """Create a processor.

        Args:
            agent: The agent that answers. With approval on, its output type must include ``DeferredToolRequests``.
            client: The project connection; share it with the agent's ``PhotonCapability``. Defaults to one
                built from the environment.
            database: The SQLite file that holds the event table and, unless ``store`` is given, the conversations.
            store: Where conversations are kept. Defaults to pydantic-ai-harness's ``SqliteConversationStore`` in
                ``database`` (install ``pydantic-ai-photon[sqlite]``).
            deps: The dependencies passed to every run.
            batch_window: Seconds without a new message before a conversation's messages are answered.
            batch_max_wait: The most seconds to wait after a conversation's first message.
        """
        if database is None:
            raise ValueError("InboundProcessor needs database= for its event table.")
        if batch_window < 0 or batch_max_wait < batch_window:
            raise ValueError("batch_window must be at least 0 and at most batch_max_wait")
        self.agent = agent
        self.client = client or PhotonClient()
        self.deps = deps
        self.batch_window = batch_window
        self.batch_max_wait = batch_max_wait
        self._events = EventLog(database)
        self.store = store if store is not None else _sqlite_store(database)
        self._batches: dict[str, _Batch] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._tasks: set[asyncio.Task[None]] = set()
        self._started = False

    async def __aenter__(self) -> InboundProcessor[AgentDepsT]:
        await self.start()
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        await self.stop()

    async def start(self) -> None:
        """Start the worker and handle events left unfinished by a crash."""
        if self._started:
            return
        self._started = True
        recovered: dict[str, list[PhotonWebhookEvent]] = {}
        skipped: list[str] = []
        for payload in await self._events.pending():
            try:
                event = PhotonWebhookEvent.from_payload(payload)
            except WebhookPayloadError:
                if isinstance(event_id := payload.get("id"), str):
                    skipped.append(event_id)
                continue
            if event.type != "message.received" or event.message is None or not self._answerable(event.message):
                skipped.append(event.id)
                continue
            recovered.setdefault(event.message.space_id, []).append(event)
        if skipped:
            await self._events.finish(skipped)
        for space_id, events in recovered.items():
            logger.info("Photon: resuming %d unfinished events in %s", len(events), space_id)
            self._spawn(space_id, events)

    async def stop(self) -> None:
        """Wait for running turns. Batches not yet started stay pending and are handled on the next start."""
        for batch in self._batches.values():
            if batch.timer is not None:
                batch.timer.cancel()
        self._batches.clear()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._started = False

    async def submit(self, event: PhotonWebhookEvent) -> bool:
        """Record an event and schedule its answer. Returns once the event ID is stored.

        Returns False when the event is skipped: a redelivery, an event other than
        ``message.received``, an echo of the project's own message, or content that is not text,
        an attachment, or a group (such as a read receipt or a typing update).
        """
        if not self._started:
            raise RuntimeError("Start the InboundProcessor first: use it as `async with inbound:`.")
        message = event.message
        if event.type != "message.received" or message is None or not self._answerable(message):
            return False
        if not await self._events.record(event.id, message.space_id, event.raw):
            logger.debug("Photon: event %s was already received", event.id)
            return False
        self._add_to_batch(message.space_id, event)
        return True

    def _answerable(self, message: PhotonMessage) -> bool:
        if message.content_type not in _ANSWERED_CONTENT or not message.agent_user_id:
            return False
        return message.sender_kind != "agent" and message.sender_id != message.agent_user_id

    def _add_to_batch(self, space_id: str, event: PhotonWebhookEvent) -> None:
        loop = asyncio.get_running_loop()
        now = loop.time()
        batch = self._batches.get(space_id)
        if batch is None:
            batch = self._batches[space_id] = _Batch([], now)
        batch.events.append(event)
        if batch.timer is not None:
            batch.timer.cancel()
        delay = max(0.0, min(now + self.batch_window, batch.first_at + self.batch_max_wait) - now)
        batch.timer = loop.call_later(delay, self._flush, space_id)

    def _flush(self, space_id: str) -> None:
        batch = self._batches.pop(space_id, None)
        if batch is not None and batch.events:
            self._spawn(space_id, batch.events)

    def _spawn(self, space_id: str, events: list[PhotonWebhookEvent]) -> None:
        task = asyncio.create_task(self._handle(space_id, events))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def _lock(self, space_id: str) -> asyncio.Lock:
        return self._locks.setdefault(space_id, asyncio.Lock())

    async def _handle(self, space_id: str, events: list[PhotonWebhookEvent]) -> None:
        async with self._lock(space_id):
            for block in _by_sender(events):
                try:
                    await self._turn(space_id, block)
                except ConversationConflict:
                    logger.error("Photon: conversation %s changed during the turn; not rerunning it", space_id)
                except Exception:
                    logger.exception("Photon: turn for events %s failed", [event.id for event in block])
                await self._events.finish([event.id for event in block])

    async def _turn(self, space_id: str, events: list[PhotonWebhookEvent]) -> None:
        messages = [event.message for event in events if event.message is not None]
        latest, last_event = messages[-1], events[-1]
        assert latest.agent_user_id is not None
        prior = await self.store.load(space_id) or Conversation(conversation_id=space_id)
        deferred: DeferredToolResults | None = None
        pending = prior.deferred_tool_requests
        if pending is not None and pending.approvals:
            deferred = pending.build_results(
                approvals={call.tool_call_id: ToolDenied(SUPERSEDED) for call in pending.approvals}
            )
        prompt = await self._prompt(messages)
        context = PhotonReplyContext(self.client.project_id, last_event.id, space_id, latest.agent_user_id)
        with reply_context(context):
            result = await self.agent.run(prompt, conversation=prior, deferred_tool_results=deferred, deps=self.deps)
        await self.store.save(result)
        if context.replied or isinstance(result.output, DeferredToolRequests):
            return
        text = result.output if isinstance(result.output, str) else None
        if text is None or not text.strip():
            return
        try:
            await self.client.send(
                space_id,
                MessageContent.prepare(text),
                idempotency_key=event_key(last_event.id, "reply"),
                sender_id=latest.agent_user_id,
            )
        except PhotonToolError as error:
            if error.code != "IDEMPOTENCY_KEY_REUSED":
                raise

    async def _prompt(self, messages: Sequence[PhotonMessage]) -> list[UserContent]:
        latest = messages[-1]
        routing = (
            f"[Photon context: space_id={latest.space_id}, message_id={latest.id}, "
            f"platform={latest.platform}, sender_id={latest.sender_id}]"
        )
        text = "\n".join(filter(None, (message.text() for message in messages)))
        prompt: list[UserContent] = [f"{routing}\n{text or '(The user sent attachments without text.)'}"]
        for message in messages:
            for attachment_id in message.attachment_ids():
                prompt.append(await _attachment_content(self.client, attachment_id))
        return prompt

    # -- approvals ----------------------------------------------------------------------

    async def pending_approvals(self, space_id: str) -> DeferredToolRequests | None:
        """The sends in this conversation waiting for approval, if any."""
        conversation = await self.store.load(space_id)
        pending = conversation.deferred_tool_requests if conversation is not None else None
        return pending if pending is not None and pending.approvals else None

    async def resolve_approvals(self, space_id: str, results: DeferredToolResults) -> AgentRunResult[Any]:
        """Continue a conversation with decisions on its pending sends, and save it.

        Raises:
            ConversationConflict: The conversation changed since the approval was requested, for
                example because a newer message superseded it. The decision no longer applies.
            ValueError: The conversation has nothing waiting for approval.
        """
        async with self._lock(space_id):
            conversation = await self.store.load(space_id)
            if conversation is None or conversation.deferred_tool_requests is None:
                raise ValueError(f"Nothing in {space_id} is waiting for approval.")
            result = await self.agent.run(conversation=conversation, deferred_tool_results=results, deps=self.deps)
            await self.store.save(result)
            return result


def _by_sender(events: list[PhotonWebhookEvent]) -> list[list[PhotonWebhookEvent]]:
    """Neighbouring messages from one sender form one turn; a change of sender starts the next."""
    blocks: list[list[PhotonWebhookEvent]] = []
    for event in events:
        sender = event.message.sender_id if event.message else None
        if blocks and blocks[-1][-1].message and blocks[-1][-1].message.sender_id == sender:
            blocks[-1].append(event)
        else:
            blocks.append([event])
    return blocks


def _sqlite_store(database: str | Path) -> ConversationStore:
    try:
        from pydantic_ai_harness.conversation_store import SqliteConversationStore
    except ImportError as error:
        raise ImportError(
            "InboundProcessor stores conversations with pydantic-ai-harness. "
            "Install pydantic-ai-photon[sqlite], or pass store=."
        ) from error
    return SqliteConversationStore(database=database)
