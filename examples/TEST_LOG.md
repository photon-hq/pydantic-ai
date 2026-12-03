# Staging test log

Runs of the examples against Photon staging with a real model and real devices (ENG-6725).

## 2026-12-03

- **Environment:** Photon staging, in a test project with three shared iMessage lines and no dedicated line. An iPhone texted one of the shared lines. A Telegram bot was connected during the run.
- **Model:** DeepSeek `deepseek-flash` through `pydantic-ai-slim[openai]`.
- **Webhooks:** a cloudflared quick tunnel to `examples/webhook_resumption/app.py`. A temporary destination for `message.received`, API version `2026-07-01`, was created disabled, the secret was set, then it was enabled; it was deleted after the run. On this network QUIC was blocked, so the tunnel ran with `--protocol http2`.

| # | Case | Expected | Result |
| -- | -- | -- | -- |
| 1 | `outreach_approval.py` to a new number | Fails clearly, nothing sent | ✅ Nothing sent. On a shared iMessage line the failure is `SPACE_REQUIRES_OWNED_AGENT` when opening the conversation, not `SHARED_LINE_INBOUND_REQUIRED` at send time. |
| 2 | `outreach_approval.py`, approve | One message on the phone; `get_message` shows the status | ✅ Delivered; `get_message` said `delivered` 3 s later. |
| 3 | `outreach_approval.py`, edit then approve | The edited text arrives, once | ✅ `[edited] Case 3: 10 min late` delivered once. |
| 4 | `outreach_approval.py`, deny | Nothing arrives | ✅ |
| 5 | Resend with the same idempotency key | `Idempotent-Replayed: true`; one message | ✅ Same message ID; second response `Idempotent-Replayed: true`; one message in the Inbox. |
| 6 | Webhook: several turns from iMessage | Replies keep the context | ✅ "What's my name?" answered from the previous turn. The model replied with `send_message`; no extra automatic reply. |
| 7 | Webhook: photo with a caption from iMessage | One reply that mentions both | ⚠️ Text and photo arrived as two events and were answered in one turn. A JPEG reached the model and was described. The iPhone's default HEIC photo is not converted in v0.1, so the model only got a note (waiting on ENG-6345). |
| 8 | Webhook: text with a link from iMessage | One reply | ✅ with the 5 s window. Splits seen: 3 parts within 1 s (one turn), and once 2 parts 4.5 s apart, which the earlier 3 s window answered as two turns. The default is now 5 s. A third send arrived unsplit. |
| 9 | Webhook: redeliver the same event | No second reply | ✅ simulated: the stored event re-signed with the destination secret and the same `webhook-id` got 204 and no new run. Photon's `retry_webhook_delivery` only redelivers failed deliveries (`FAILED_PRECONDITION: no longer the waiting head`). |
| 10 | Webhook: new message while a send waits for approval | The waiting send is dropped; the new message is answered | ✅ with every send requiring approval: the waiting reply was denied as superseded, the new message got a new pending reply, and approving the old call returned 409. |
| 11 | Webhook: restart the app between turns | The conversation continues | ✅ restarted three times during the run; context carried over. |
| 12 | Webhook: Telegram bot conversation | Replies arrive | ✅ The model answered with text and the processor sent it back as the automatic reply (`delivered`), from the bot. |
| 13 | Delivery status in the Dashboard v2 Inbox | Matches `get_message` | ✅ Sent messages and status match; denied and superseded replies are absent. |

### Findings for the walkthrough (ENG-6726)

- Shared iMessage lines cannot open a conversation with anyone who has not written first, and the error code is `SPACE_REQUIRES_OWNED_AGENT`. The tool hint said "WhatsApp" only; fixed to "a shared line".
- A project with more than one line on a platform cannot open a conversation from a webhook turn without `agent_user_id`, even though the inbound line is known (`SENDER_UNRESOLVED`). Setting `PHOTON_AGENT_USER_ID` pins every send to one line, which is wrong for other platforms. Candidate improvement: use the inbound line when the new conversation is on the same platform.
- Once a tool call failed, the model tended to answer the next request from history without calling the tool again.
- Inbox: status shows only under the last bubble; message and conversation IDs have no copy action in the thread view.
- The SDK's webhook destination endpoints expect the header alias `Idempotency-Key`, while the message endpoints take `idempotency-key`.
