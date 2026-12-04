"""Ask an agent to message someone, approve (or edit, or deny) the send, then check delivery.

    export PHOTON_PROJECT_ID=pho_prj_... PHOTON_API_KEY=pho_sk_...
    export MODEL=openai:gpt-5 OPENAI_API_KEY=...   # any Pydantic AI model string
    python examples/outreach_approval.py "Text +14155550100 on iMessage that their order is ready."

On a shared line, the person has to message the line first. Opening a conversation with someone
who has not fails with SPACE_REQUIRES_OWNED_AGENT; sending into a conversation whose person has not
texted the line since their number was (re-)added fails with SHARED_LINE_INBOUND_REQUIRED. On a
dedicated line the example works as is. Failed tool calls are printed with their error code and
Photon request ID, which finds them in the dashboard's API Activities.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys

from pydantic_ai import Agent, DeferredToolRequests
from pydantic_ai.tools import ToolApproved, ToolDenied

from pydantic_ai_photon import PhotonCapability, PhotonClient


def decide(args: dict[str, object]) -> ToolApproved | ToolDenied:
    print("\nThe agent wants to send:")
    print(json.dumps(args, indent=2, ensure_ascii=False))
    answer = input("[a]pprove, [e]dit the text, or [d]eny? ").strip().lower()
    if answer.startswith("a"):
        return ToolApproved()
    if answer.startswith("e"):
        text = input("New text: ")
        return ToolApproved(override_args={**args, "text": text})
    return ToolDenied("The user declined to send this message.")


async def main(task: str) -> None:
    async with PhotonClient() as client:
        agent = Agent(
            os.environ.get("MODEL", "openai:gpt-5"),
            capabilities=[PhotonCapability(client=client)],
            output_type=[str, DeferredToolRequests],
        )
        result = await agent.run(task)
        while isinstance(result.output, DeferredToolRequests):
            requests = result.output
            decisions = {
                call.tool_call_id: decide(requests.validated_args.get(call.tool_call_id, call.args_as_dict()))
                for call in requests.approvals
            }
            result = await agent.run(
                conversation=result.conversation,
                deferred_tool_results=requests.build_results(approvals=decisions),
            )
        print("\nAgent:", result.output)

        for message in result.all_messages():
            for part in message.parts:
                if part.part_kind == "tool-return" and part.outcome in ("failed", "retried"):
                    print(f"\n{part.tool_name} {part.outcome}: {part.content}")

        sent = [
            part.content
            for message in result.all_messages()
            for part in message.parts
            if part.part_kind == "tool-return" and part.tool_name == "send_message" and isinstance(part.content, dict)
        ]
        for message in sent:
            if message_id := message.get("id"):
                await asyncio.sleep(3)
                detail = await client.request("get_message", path={"messageId": message_id})
                print(f"Delivery of {message_id}: {detail.get('status')}", detail.get("failure") or "")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    asyncio.run(main(sys.argv[1]))
