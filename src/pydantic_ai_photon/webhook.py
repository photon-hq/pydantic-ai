"""Inbound messages: verify a webhook delivery, then answer it with the agent.

``parse_webhook`` checks the signature and the event. ``InboundProcessor`` does the rest: it records
each event by ID so a redelivery is skipped, batches messages that arrive close together, runs one
turn per conversation at a time, loads and saves the conversation, and picks up events a crash left
unfinished.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from os import getenv
from pathlib import Path
from types import TracebackType
from typing import Any, Generic, cast
from weakref import WeakValueDictionary

from photon_api import EventDecodeError, WebhookVerificationError, verify_webhook
from pydantic_ai import Agent, DeferredToolRequests, DeferredToolResults
from pydantic_ai.conversation import Conversation
from pydantic_ai.conversation_store import ConversationConflict, ConversationStore
from pydantic_ai.messages import BinaryContent, UserContent
from pydantic_ai.run import AgentRunResult
from pydantic_ai.tools import AgentDepsT, ToolDenied

from pydantic_ai_photon._event_log import EventLog
from pydantic_ai_photon._recipients import AllowedRecipients
from pydantic_ai_photon._reply import PhotonReplyContext, event_key, reply_context
from pydantic_ai_photon.client import MessageContent, PhotonClient
from pydantic_ai_photon.models import PhotonToolError

__all__ = [
    "SUPPORTED_API_VERSIONS",
    "ApprovalNotFoundError",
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

SUPERSEDED = (
    "The user sent a newer message before this send was approved, so it was cancelled. "
    "Do not send it again unless the user asks again; answer their newest message."
)
"""Why a send waiting for approval is denied when the same person writes again.

Worded as a cancellation by the user: a model reading a softer "superseded" re-queued the same send.
"""

_ANSWERED_CONTENT = frozenset({"text", "attachment", "group"})
_MODEL_IMAGE_TYPES = frozenset({"image/jpeg", "image/png", "image/webp", "image/gif"})
_MAX_IMAGE_BYTES = 20 * 1024 * 1024


class WebhookAuthError(Exception):
    """The delivery has no valid signature, or its ``webhook-id`` is not the event's ID. Answer it with 401."""


class WebhookPayloadError(Exception):
    """The delivery is signed but cannot be used: malformed, for another project, or an unsupported version.
    Answer it with 400."""


class ApprovalNotFoundError(ValueError):
    """The conversation has no tool calls waiting for approval."""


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


def _caption(part: Mapping[str, Any]) -> str | None:
    """The caption an attachment carries itself. Telegram sends a photo and its caption as one attachment
    message with the caption in ``metadata.caption``; iMessage sends the caption as a separate text message."""
    metadata = part.get("metadata")
    caption = cast(Mapping[str, Any], metadata).get("caption") if isinstance(metadata, Mapping) else None
    if isinstance(caption, Mapping):
        caption = cast(Mapping[str, Any], caption).get("text")
    return caption if isinstance(caption, str) and caption.strip() else None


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
        texts: list[str] = []
        for part in _parts(self.content):
            if part.get("type") == "text":
                texts.append(part["text"])
            elif part.get("type") == "attachment" and (caption := _caption(part)):
                texts.append(caption)
        return "\n".join(texts)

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
        if event_type.startswith("message.") and (event_type == "message.received" or "object" in data):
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
        WebhookAuthError: The signature is missing or wrong, or the ``webhook-id`` header is not the
            event's ID. Answer 401.
        WebhookPayloadError: The body is not a JSON event, or the event is malformed, belongs to another
            project, or uses an API version this package does not read. Answer 400.
        ValueError: No signing secret is configured, or it is not a ``whsec_`` secret.
    """
    signing_secret = secret or getenv("PHOTON_WEBHOOK_SECRET")
    if not signing_secret:
        raise ValueError("No webhook signing secret. Pass secret or set PHOTON_WEBHOOK_SECRET.")
    try:
        verify_webhook(body, headers, secret=signing_secret)
    except WebhookVerificationError as error:
        raise WebhookAuthError(str(error)) from None
    except EventDecodeError as error:
        raise WebhookPayloadError(str(error)) from None
    event = PhotonWebhookEvent.from_payload(json.loads(body))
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
    mime = str(meta.get("contentType") or "application/octet-stream").split(";", 1)[0].strip().lower()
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
    if isinstance(data, bytes) and len(data) > _MAX_IMAGE_BYTES:
        return f"(Attachment {attachment_id}: {described}. Too large to show.)"
    if not isinstance(data, bytes) or not _is_model_image(mime, data):
        return f"(Attachment {attachment_id}: {described}. Its content is not a readable {mime} image.)"
    return BinaryContent(data=data, media_type=mime)


# -- the processor --------------------------------------------------------------------


@dataclass
class _Batch:
    events: list[PhotonWebhookEvent]
    first_at: float
    timer: asyncio.TimerHandle | None = None


ReplyFailedHandler = Callable[["PhotonWebhookEvent", dict[str, Any]], Awaitable[None] | None]
"""Called with the last event of the turn and the failed message, as ``get_message`` returns it."""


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
        reply_check_after: float | None = 5.0,
        on_reply_failed: ReplyFailedHandler | None = None,
        history_limit: int | None = None,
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
            reply_check_after: Seconds after an automatic reply is sent to read it back once and check that it
                did not fail. Photon can accept a message and fail it afterwards. ``None`` turns the check off.
            on_reply_failed: Called when that check finds the automatic reply failed, with the last event of the
                turn and the message. A failure is also logged as a warning.
            history_limit: Load only this many of a conversation's most recent messages for each turn. The
                stored conversation keeps every message. Defaults to no limit.
        """
        if database is None:
            raise ValueError("InboundProcessor needs database= for its event table.")
        if batch_window < 0 or batch_max_wait < batch_window:
            raise ValueError("batch_window must be at least 0 and at most batch_max_wait")
        if reply_check_after is not None and reply_check_after < 0:
            raise ValueError("reply_check_after must be at least 0, or None")
        self.agent = agent
        self._owns_client = client is None
        self.client = client or PhotonClient()
        self.deps = deps
        self.batch_window = batch_window
        self.batch_max_wait = batch_max_wait
        if history_limit is not None and history_limit < 1:
            raise ValueError("history_limit must be at least 1")
        self.history_limit = history_limit
        self._events = EventLog(database)
        self.store = store if store is not None else _sqlite_store(database)
        self._batches: dict[str, _Batch] = {}
        self._locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        self._tasks: set[asyncio.Task[None]] = set()
        self.reply_check_after = reply_check_after
        self.on_reply_failed = on_reply_failed
        self._reply_checks: set[asyncio.Task[None]] = set()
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
        self._started = False
        for batch in self._batches.values():
            if batch.timer is not None:
                batch.timer.cancel()
        self._batches.clear()
        while self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)
        # A delivery check only reads and logs; waiting up to reply_check_after on shutdown is not worth it.
        for check in list(self._reply_checks):
            check.cancel()
        if self._reply_checks:
            await asyncio.gather(*list(self._reply_checks), return_exceptions=True)
        if self._owns_client:
            await self.client.aclose()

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
        if self._started:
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
        lock = self._locks.get(space_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[space_id] = lock
        return lock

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
        prior = await self.store.load(space_id, limit=self.history_limit) or Conversation(conversation_id=space_id)
        deferred: DeferredToolResults | None = None
        pending = prior.deferred_tool_requests
        if pending is not None and (pending.approvals or pending.calls):
            deferred = pending.build_results(
                approvals={call.tool_call_id: ToolDenied(SUPERSEDED) for call in pending.approvals},
                calls={call.tool_call_id: SUPERSEDED for call in pending.calls},
            )
        prompt = await self._prompt(messages)
        context = PhotonReplyContext(
            self.client.project_id, last_event.id, space_id, latest.agent_user_id, platform=latest.platform
        )
        with reply_context(context):
            result = await self.agent.run(prompt, conversation=prior, deferred_tool_results=deferred, deps=self.deps)
        await self.store.save(result)
        outcome = await self._send_reply(
            space_id,
            last_event.id,
            latest.agent_user_id,
            result,
            replied=context.replied,
            allowed=context.auto_reply_allowed,
            allowed_recipients=context.allowed_recipients,
            event=last_event,
        )
        cancelled = f"; cancelled {len(pending.approvals)} send(s) waiting for approval" if deferred and pending else ""
        logger.info(
            "Photon: turn in %s for events %s: %s%s", space_id, [event.id for event in events], outcome, cancelled
        )

    async def _send_reply(
        self,
        space_id: str,
        event_id: str,
        sender_id: str | None,
        result: AgentRunResult[Any],
        *,
        replied: bool,
        allowed: bool | None,
        allowed_recipients: AllowedRecipients | None,
        event: PhotonWebhookEvent | None = None,
    ) -> str:
        """Send the run's final text back when the agent did not reply itself. Returns what happened, for the log."""
        if replied:
            return "the agent replied with send_message"
        if isinstance(result.output, DeferredToolRequests):
            return "waiting for approval"
        text = result.output if isinstance(result.output, str) else None
        if text is None or not text.strip():
            return "no reply (empty final text)"
        if allowed is not True:
            # The final text is a send too. Without PhotonCapability's approval policy allowing it, the agent has
            # to reply with send_message, which goes through approval.
            logger.warning(
                "Photon: not sending the final text in %s automatically: the approval policy did not allow it%s",
                space_id,
                "" if allowed is False else " (no PhotonCapability decided it)",
            )
            return "automatic reply skipped by the approval policy"
        try:
            sent = await self.client.send(
                space_id,
                # Models write Markdown; sent as plain text, iMessage showed literal **bold**. Photon renders
                # Markdown where the platform supports it, as send_message's format option does.
                MessageContent.prepare(text, format="markdown"),
                idempotency_key=event_key(event_id, "reply"),
                sender_id=sender_id,
                allowed_recipients=allowed_recipients,
            )
        except PhotonToolError as error:
            if error.code == "RECIPIENT_NOT_ALLOWED":
                logger.warning("Photon: not sending the final text in %s automatically: %s", space_id, error.message)
                return "automatic reply refused by allowed_recipients"
            if error.code != "IDEMPOTENCY_KEY_REUSED":
                raise
            return "automatic reply already sent before"
        message_id = sent.get("id")
        if self.reply_check_after is not None and isinstance(message_id, str):
            check = asyncio.create_task(self._check_reply(space_id, message_id, event))
            self._reply_checks.add(check)
            check.add_done_callback(self._reply_checks.discard)
        return "automatic reply sent"

    async def _check_reply(self, space_id: str, message_id: str, event: PhotonWebhookEvent | None) -> None:
        """Read an automatic reply back once and report it if Photon failed it after accepting it.

        Photon can accept a send and fail it a moment later, for example with message_submission_unknown,
        after the turn has moved on. Never raises: a failed check is only logged.
        """
        assert self.reply_check_after is not None
        await asyncio.sleep(self.reply_check_after)
        try:
            message = cast(dict[str, Any], await self.client.request("get_message", path={"messageId": message_id}))
            if message.get("status") != "failed":
                return
            failure = message.get("failure")
            failure = cast(dict[str, Any], failure) if isinstance(failure, dict) else {}
            logger.warning(
                "Photon: automatic reply %s in %s failed after it was accepted: %s %s",
                message_id,
                space_id,
                failure.get("code"),
                failure.get("message"),
            )
            if self.on_reply_failed is not None and event is not None:
                handled = self.on_reply_failed(event, message)
                if inspect.isawaitable(handled):
                    await handled
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Photon: could not check delivery of automatic reply %s in %s", message_id, space_id)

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
        conversation = await self.store.load(space_id, limit=self.history_limit)
        pending = conversation.deferred_tool_requests if conversation is not None else None
        return pending if pending is not None and pending.approvals else None

    async def resolve_approvals(
        self,
        space_id: str,
        results: DeferredToolResults | Callable[[DeferredToolRequests], DeferredToolResults],
        *,
        expected_revision: str | None = None,
    ) -> AgentRunResult[Any]:
        """Continue a conversation with decisions on its pending sends, and save it.

        ``results`` may be a ``DeferredToolResults`` or a function building one from the
        conversation's current ``DeferredToolRequests`` under the per-space lock.

        Raises:
            ConversationConflict: The conversation changed since ``expected_revision``, for example
                because a newer message superseded it. The decision no longer applies.
            ApprovalNotFoundError: The conversation has nothing waiting for approval.
            ValueError: ``results`` has missing or unknown tool call IDs for the pending requests.
        """
        async with self._lock(space_id):
            conversation = await self.store.load(space_id, limit=self.history_limit)
            pending = conversation.deferred_tool_requests if conversation is not None else None
            if conversation is None or pending is None or not (pending.approvals or pending.calls):
                raise ApprovalNotFoundError(f"Nothing in {space_id} is waiting for approval.")
            if expected_revision is not None and conversation.revision != expected_revision:
                raise ConversationConflict(space_id)
            resolved = results(pending) if callable(results) else results
            _check_deferred_results(pending, resolved)
            denied_own_space = _denied_space(space_id, pending, resolved)
            last_event = await self._latest_event(space_id)
            event_id = last_event.id if last_event is not None else f"approval-{conversation.revision or space_id}"
            inbound_msg = last_event.message if last_event is not None else None
            sender_id = (inbound_msg.agent_user_id if inbound_msg is not None else None) or self.client.agent_user_id
            platform = inbound_msg.platform if inbound_msg is not None else None
            context = (
                PhotonReplyContext(self.client.project_id, event_id, space_id, sender_id, platform=platform)
                if sender_id
                else None
            )
            scope: AbstractContextManager[Any] = reply_context(context) if context is not None else nullcontext()
            with scope:
                result = await self.agent.run(conversation=conversation, deferred_tool_results=resolved, deps=self.deps)
            await self.store.save(result)
            if not denied_own_space:
                replied = context.replied if context is not None else _replied_in_run(space_id, result)
                allowed = context.auto_reply_allowed if context is not None else None
                await self._send_reply(
                    space_id,
                    event_id,
                    sender_id,
                    result,
                    replied=replied,
                    allowed=allowed,
                    allowed_recipients=context.allowed_recipients if context is not None else None,
                    event=last_event,
                )
            return result

    async def _latest_event(self, space_id: str) -> PhotonWebhookEvent | None:
        payload = await self._events.latest_for_space(space_id)
        if payload is None:
            return None
        try:
            return PhotonWebhookEvent.from_payload(payload)
        except WebhookPayloadError:
            return None


def _check_deferred_results(pending: DeferredToolRequests, results: DeferredToolResults) -> None:
    approval_ids = {call.tool_call_id for call in pending.approvals}
    call_ids = {call.tool_call_id for call in pending.calls}
    if extra := set(results.approvals) - approval_ids:
        raise ValueError(f"Unknown or superseded approval tool call IDs: {sorted(extra)}")
    if extra_calls := set(results.calls) - call_ids:
        raise ValueError(f"Unknown or superseded deferred tool call IDs: {sorted(extra_calls)}")
    if missing := approval_ids - set(results.approvals):
        raise ValueError(f"Missing approval decisions for tool call IDs: {sorted(missing)}")
    if missing_calls := call_ids - set(results.calls):
        raise ValueError(f"Missing deferred tool results for tool call IDs: {sorted(missing_calls)}")


def _call_args(pending: DeferredToolRequests, call_id: str) -> dict[str, Any]:
    validated = pending.validated_args.get(call_id)
    if validated is not None:
        return dict(validated)
    for call in pending.approvals:
        if call.tool_call_id == call_id:
            try:
                return dict(call.args_as_dict())
            except ValueError:
                return {}
    return {}


def _denied_space(space_id: str, pending: DeferredToolRequests, results: DeferredToolResults) -> bool:
    for call in pending.approvals:
        if call.tool_name != "send_message" and not call.tool_name.endswith("_send_message"):
            continue
        decision = results.approvals.get(call.tool_call_id)
        if (decision is False or isinstance(decision, ToolDenied)) and (
            _call_args(pending, call.tool_call_id).get("space_id") == space_id
        ):
            return True
    return False


def _replied_in_run(space_id: str, result: AgentRunResult[Any]) -> bool:
    for message in result.new_messages():
        for part in message.parts:
            if (
                part.part_kind == "tool-return"
                and (part.tool_name == "send_message" or part.tool_name.endswith("_send_message"))
                and isinstance(part.content, Mapping)
                and cast(Mapping[str, Any], part.content).get("spaceId") == space_id
            ):
                return True
    return False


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
