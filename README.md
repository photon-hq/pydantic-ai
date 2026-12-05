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

`PhotonToolset` can also be used on its own with `Agent(toolsets=[...])`. It asks for approval on sends by default as well.

## Credentials

The API key stays inside `PhotonClient`. It is not part of any tool's arguments or results, is hidden when the capability or client is printed, and is removed from error messages.

## License

Apache-2.0
