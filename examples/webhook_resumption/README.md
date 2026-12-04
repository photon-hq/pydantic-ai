# Webhook example: answer inbound messages, approve other sends

`app.py` answers every inbound message with an agent. A plain-text reply in the conversation it is answering goes out at once; any other send (to another conversation, or with a file) waits for approval at `/approvals/{space_id}`. While a send waits, the person sees nothing.

The app logs one line per turn, saying whether the agent replied, sent its final text automatically, or is waiting for approval. Files in `files/` next to `app.py` (or `ATTACHMENT_DIR`) are the ones the agent may send.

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

2. Create a webhook destination for `<tunnel URL>/webhooks/photon` with the `message.received` event and API version `2026-07-01`, **disabled**, so nothing is delivered before the app can verify it. In the dashboard, or with the API:

   ```python
   import uuid
   from pydantic_ai_photon import PhotonClient

   async with PhotonClient() as client:
       destination = await client.request(
           "create_webhook_destination",
           headers={"Idempotency-Key": str(uuid.uuid4())},
           body={
               "name": "local test",
               "url": "https://….trycloudflare.com/webhooks/photon",
               "apiVersion": "2026-07-01",
               "enabledEvents": ["message.received"],
               "status": "disabled",
           },
       )
       # destination["signingSecret"] is shown once: save it
   ```

3. Set the signing secret and restart the app, then enable the destination (dashboard, or `update_webhook_destination` with `{"status": "enabled"}`). A delivery signed with a secret the app does not have gets 401, which Photon does not retry, so it is lost.

   ```bash
   export PHOTON_WEBHOOK_SECRET=whsec_...
   ```

4. Text the line from your phone. The reply arrives a few seconds after you stop typing: messages sent close together, such as a photo and its caption, are answered together.

## Approve a send

On a shared line the agent can only reach conversations that already exist: a person who has not texted the line cannot be messaged, and asking for it ends before any approval. The reliable way to see approval is a file: put one in `files/`, then text the line "send me report.pdf". The send waits:

```bash
curl localhost:8000/approvals/pho_spc_...
# [{"tool_call_id": "call_…", "tool": "send_message", "args": {"space_id": "…", "text": "…"}}]

curl -X POST localhost:8000/approvals/pho_spc_... \
  -H 'content-type: application/json' \
  -d '{"call_…": {"action": "approve"}}'
```

Use `{"action": "approve", "text": "…"}` to send different text, or `{"action": "deny"}`. Every waiting send in the conversation needs a decision (400 otherwise). If the person writes again before you decide, the waiting send is cancelled and the new message is answered. Deciding afterwards returns 404 "Nothing is waiting for approval.", or 409 if other sends are now waiting under different IDs.

## Limits

- One process per database file.
- After a crash, a send the agent made with `send_message` can repeat if the agent words it differently on the rerun.
