# Webhook example: answer inbound messages, approve other sends

`app.py` answers every inbound message with an agent. A plain-text reply in the conversation it is answering goes out at once; any other send (to another person, or with a file) waits for approval at `/approvals/{space_id}`.

## Run it

```bash
pip install "pydantic-ai-photon[sqlite,examples]" "pydantic-ai-slim[openai]"
export PHOTON_PROJECT_ID=pho_prj_... PHOTON_API_KEY=pho_sk_...
export MODEL=openai:gpt-5 OPENAI_API_KEY=...
uvicorn app:app --port 8000
```

Set `PHOTON_API_URL` when you test against an environment other than production.

## Receive webhooks locally

1. Start a tunnel and note the `https://….trycloudflare.com` URL it prints:

   ```bash
   cloudflared tunnel --url http://localhost:8000
   ```

2. In the Photon dashboard, create a webhook destination for `<tunnel URL>/webhooks/photon` with the `message.received` event and API version `2026-07-01`.
3. Copy its signing secret, set it, and restart the app **before** you enable the destination. Photon does not retry a 401, so deliveries that arrive before the secret is set are lost.

   ```bash
   export PHOTON_WEBHOOK_SECRET=whsec_...
   ```

4. Text the line from your phone. The reply arrives a few seconds after you stop typing: messages sent close together, such as a photo and its caption, are answered together.

## Approve a send

Ask the agent to message someone else ("tell +14155550100 I'm running late"). The send waits:

```bash
curl localhost:8000/approvals/pho_spc_...
# [{"tool_call_id": "call_…", "tool": "send_message", "args": {"space_id": "…", "text": "…"}}]

curl -X POST localhost:8000/approvals/pho_spc_... \
  -H 'content-type: application/json' \
  -d '{"call_…": {"action": "approve"}}'
```

Use `{"action": "approve", "text": "…"}` to send different text, or `{"action": "deny"}`. If the person writes again before you decide, the waiting send is dropped and the new message is answered; deciding afterwards returns 409.

## Limits

- One process per database file.
- After a crash, a send the agent made with `send_message` can repeat if the agent words it differently on the rerun.
