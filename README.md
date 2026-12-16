# pydantic-ai-photon

Let a [Pydantic AI](https://ai.pydantic.dev) agent message people over iMessage, SMS, WhatsApp, email, and Telegram through [Photon](https://photon.codes).

```bash
pip install pydantic-ai-photon
```

Python 3.11 or later, pydantic-ai-slim 2.76 or later.

## Quick start

Set your project credentials:

```bash
export PHOTON_PROJECT_ID=pho_prj_...
export PHOTON_API_KEY=pho_sk_...
```

The key needs the `project:read` and `project:write` permissions. `platforms:read` is optional: with it, lines the project has released are not picked as senders.

Then add the capability to an agent:

```python
from pydantic_ai import Agent, DeferredToolRequests
from pydantic_ai_photon import PhotonCapability

agent = Agent(
    "openai:gpt-5",
    capabilities=[PhotonCapability()],
    output_type=[str, DeferredToolRequests],  # sends need approval by default
)

result = await agent.run("Text +14155550100 on iMessage that their order is ready.")
if isinstance(result.output, DeferredToolRequests):
    for call in result.output.approvals:
        print(result.output.validated_args[call.tool_call_id])  # what the agent wants to send
    decisions = {call.tool_call_id: True for call in result.output.approvals}
    result = await agent.run(
        conversation=result.conversation,
        deferred_tool_results=result.output.build_results(approvals=decisions),
    )
```

> [!NOTE]
> A shared line (iMessage or WhatsApp) can only message people who have messaged it first. On a shared line, text the line from your phone before running the example, and ask the agent to text that same number; on a dedicated line it works as is. Two errors come from this rule:
>
> - `SPACE_REQUIRES_OWNED_AGENT`: opening a conversation with someone who has not written to the line.
> - `SHARED_LINE_INBOUND_REQUIRED`: sending into an existing conversation whose person has not texted the line since their number was added. Removing and re-adding a number in the dashboard resets this, so they have to text the line again.
>
> When the project has more than one line on a platform, set `agent_user_id` (or `PHOTON_AGENT_USER_ID`) to the line that should start conversations; otherwise opening one fails with `SENDER_UNRESOLVED`.

## Sending needs approval

`send_message` pauses the run until someone approves, edits and approves, or denies the call, so the agent's output type must include `DeferredToolRequests`. To edit the text before it goes out, approve with `ToolApproved(override_args={...})`. Approving the same call twice sends one message.

`approval_policy` changes this:

| Value | Effect |
| -- | -- |
| `True` (default) | Every send waits for approval. |
| `allow_inbound_space_replies()` | A text reply in the conversation the agent is answering goes out; anything else waits. Pass `allow_attachments=True` to let replies with files through too. |
| A function `(ctx, tool_def, tool_args) -> bool` | Return `True` when a call needs approval. |
| `False` | Sends go out without confirmation. |

## Limiting who can be messaged

`allowed_recipients` lists the only people the agent may message. A message to anyone else is refused, even if someone approved it:

```python
PhotonCapability(allowed_recipients=["+14155550100", "sam@example.com"])
```

- **Where it applies:** every `send_message` call and every automatic reply. The agent does not answer someone who is off the list, even when they write first. `create_or_get_user` and `create_or_get_space` refuse them too.
- **Groups:** everyone Photon lists in the conversation must be on the list.
- **Email:** `cc`, `bcc`, and `reply_to` addresses must be on the list. The email goes only to the people in the conversation and those copies, so a Reply-To or Cc in the email being answered adds nobody.
- **Handles:** list people the way each platform identifies them; see [Tools](#tools). Phone number punctuation and letter case do not matter.
- **Default:** `None` means no restriction. An empty list allows nobody.

The list limits who receives messages, not who can write to the agent or what it can read: a message from someone off the list still starts a run, and `list_messages` still reads every conversation. Each send also reads the conversation and its people from Photon first, so it takes a little longer.

## Tools

| Tool | Default | What it does |
| -- | -- | -- |
| `create_or_get_user` | on | Find or create the Photon user for a phone number, email address, or username. |
| `create_or_get_space` | on | Find or create the conversation with those users. The project's own line is added for you. |
| `send_message` | on | Send text, Markdown, a reply to a message, or local files. |
| `get_message` | on | Read a message's delivery status and failure reason. |
| `list_messages` | on | Read a conversation or the whole project, without typing updates, read receipts, and membership changes. |
| `get_user`, `get_space`, `list_spaces` | off | Lookups. Turn them on with `include_tools` or `all_tools=True`. |

Every tool you turn on adds to each request's input tokens and to response time, so turn on only what the agent needs.

`list_messages` can read every conversation in the project. For an agent that talks to end users, consider `exclude_tools=["list_messages"]`, so one person cannot get it to read another's messages.

Handles are what each platform identifies people by: an E.164 phone number for iMessage, SMS and WhatsApp, an email address for email, and for Telegram the user's numeric ID, not their @username.

When a tool fails, the model sees the error code, a hint, and the Photon request ID, which finds the request in the dashboard's API Activities.

The package picks the line that sends, orders iMessage participants, adds idempotency keys, and turns Photon's errors into either a retry with a hint the model can act on, or a failure it should not retry. Authentication failures, server errors, and network errors stop the run.

## Answering inbound messages

Point a Photon webhook destination at your app, verify each delivery with `parse_webhook`, and hand it to `InboundProcessor`:

```bash
pip install "pydantic-ai-photon[sqlite]" fastapi uvicorn
export PHOTON_WEBHOOK_SECRET=whsec_...
```

```python
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response
from pydantic_ai import Agent, DeferredToolRequests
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
    "openai:gpt-5",
    capabilities=[PhotonCapability(client=client, approval_policy=allow_inbound_space_replies())],
    output_type=[str, DeferredToolRequests],
)
inbound = InboundProcessor(agent, client=client, database="app.db")


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with inbound:
        yield


app = FastAPI(lifespan=lifespan)


@app.post("/webhooks/photon")
async def photon_webhook(request: Request) -> Response:
    try:
        event = parse_webhook(await request.body(), request.headers, expected_project_id=client.project_id)
    except WebhookAuthError:
        raise HTTPException(status_code=401)
    except WebhookPayloadError:
        raise HTTPException(status_code=400)
    await inbound.submit(event)
    return Response(status_code=204)
```

What `InboundProcessor` does:

- Records each event by ID before `submit` returns, so a redelivered event is skipped, and events a crash left unfinished are handled when it starts again.
- Waits until a conversation has been quiet for 5 seconds (at most 10) and answers its messages together, so a photo and its caption, or text and the link iMessage splits off it, get one reply.
- Runs one turn per conversation at a time, and keeps each conversation in the same SQLite file, keyed by its space ID.
- Answers text, attachments, and groups; read receipts, typing updates, and the line's own messages start no run. JPEG, PNG, WebP, and GIF images reach the model; other files arrive as a short note.
  Most photos taken on an iPhone are HEIC, which this version does not convert, so the agent does not see them: it gets a short note instead, until Photon converts them server-side. Asking the person to re-send the photo as JPEG rarely works; iOS chooses the format itself (the Camera's Most Compatible setting sends JPEG).
- Reads a caption whether it arrives as its own message (iMessage) or on the photo itself (Telegram).
- Sends the run's final text back, as Markdown, when the agent did not reply with `send_message` itself, and only if the capability's `approval_policy` lets a plain-text reply in that conversation go out without approval (for example `allow_inbound_space_replies()`). With approval on for every send, the final text is not sent: the agent has to reply with `send_message`, which waits for approval.
- When a send is waiting for approval and the person writes again, cancels the waiting send and answers the new message.
- Logs one line per turn with what happened: replied, automatic reply sent or skipped, or waiting for approval.

Pending sends can be listed with `await inbound.pending_approvals(space_id)` and decided with `await inbound.resolve_approvals(space_id, pending.build_results(...))`. `inspect_send_approvals(pending)` returns what each waiting send is about to send, also for a run that `run_stream()` ended.

With `pip install "pydantic-ai-photon[fastapi]"`, `photon_router(inbound)` gives you the webhook route and the approval routes ready-made:

```python
from pydantic_ai_photon.fastapi import photon_router

app.include_router(photon_router(inbound))  # POST /webhooks/photon, GET/POST /approvals/{space_id}
```

Put the approval routes behind your own authentication, or pass `approvals_path=None`.

For long conversations, `InboundProcessor(..., history_limit=50)` loads only the latest 50 messages for each turn; the database keeps them all.

Limits of this version:

- One process per database: the per-conversation lock is in memory.
- Save the signing secret before you enable the webhook destination. With a wrong secret, `parse_webhook` rejects deliveries with 401, which Photon does not retry, so they are lost. With no secret configured at all, `parse_webhook` raises `ValueError` and the route answers 500, which Photon retries.
- After a crash, a message the model sent with `send_message` can go out again if the model words it differently on the rerun. The automatic reply cannot repeat.

### Delivery failures

Photon can accept a message and fail it a few seconds later, for example with `message_submission_unknown`: "Photon could not confirm whether the message was sent". The send call has already returned by then, so nothing in the run sees it.

For the automatic reply, `InboundProcessor` reads the message back once, `reply_check_after` seconds after sending it (5 by default; `None` turns it off). If it failed, it logs a warning and calls `on_reply_failed(event, message)`, where you can alert someone or retry:

```python
async def reply_failed(event, message):
    print("reply failed", message["id"], message.get("failure"))


inbound = InboundProcessor(agent, client=client, database="app.db", on_reply_failed=reply_failed)
```

For messages the agent sends with `send_message`, check them with `get_message`, or subscribe your webhook destination to Photon's message failure events.

## Options

```python
PhotonCapability(
    client=None,  # a shared PhotonClient; see below
    project_id=None,  # default: PHOTON_PROJECT_ID
    api_key=None,  # default: PHOTON_API_KEY
    agent_user_id=None,  # the agent user that sends; default: PHOTON_AGENT_USER_ID, then the project's line in each space
    base_url=None,  # default: PHOTON_API_URL, then https://api.photon.codes
    include_tools=None,  # default: the five tools above
    exclude_tools=None,
    all_tools=False,
    approval_policy=True,
    allowed_recipients=None,  # the only people the agent may message; default: anyone
    include_instructions=True,  # a short system instruction about the tools that are on
    tool_prefix=None,  # "photon" names the tools photon_send_message, ...
    attachment_dir=None,  # the directory the agent may send local files from
    attachment_roots=None,  # several directories; an empty list turns local files off
)
```

Without `attachment_dir` or `attachment_roots` the agent cannot send files. Paths are resolved, symlinks included, before they are checked, and files over 100 MiB are refused. URLs are not accepted.

Without `client`, each run opens a connection and closes it at the end. In a long-running service, create one `PhotonClient` and pass it, so runs share its connections and its cache of lines and conversations:

```python
from pydantic_ai_photon import PhotonClient, PhotonCapability

client = PhotonClient()
agent = Agent("openai:gpt-5", capabilities=[PhotonCapability(client=client)], output_type=[str, DeferredToolRequests])
...
await client.aclose()
```

The capability can also be loaded from an agent spec file. The key is read from `PHOTON_API_KEY` and cannot be written in the spec:

```yaml
model: openai:gpt-5
capabilities:
  - PhotonCapability:
      include_tools: [create_or_get_user, create_or_get_space, send_message]
      approval_policy: true
```

```python
agent = Agent.from_file("agent.yaml", custom_capability_types=[PhotonCapability])
```

`PhotonToolset` can also be used on its own with `Agent(toolsets=[...])`. It asks for approval on sends by default as well.

## Credentials

The API key stays inside `PhotonClient`. It is not part of any tool's arguments or results, is hidden when the capability or client is printed, and is removed from error messages.

## License

Apache-2.0
