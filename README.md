# tlp-platform

Unified Python (`uv` workspace) monorepo for **Three Little Pigs Masonry** voice and SMS workflows. Both voice agent contenders directly import the same application-owned tools, allowlist/blocklist guards, and draft-only operational store from `packages/tlp_core` so latency and quality comparisons stay apples-to-apples.

## Workspace Layout

- `packages/tlp_core` — Shared Pydantic v2 models (including 6-category job budgets, draft lifecycle, CoA mapping, quota status, SMS/receipt/photo/email drafts), thread-safe SQLite store, embedded SurrealDB 3.0 `SurrealStore` (`surrealkv://` with all 8+ operational tables, `DEFINE EVENT` append-only `audit_log`, anti-TOCTOU draft transitions, single-flight OAuth lock, 75%/85%/95% CorePlus quota breakers, agent memory, and vector RAG), security helpers, stub adapters, and the 5 application-owned tools.
- `services/webhooks` — Always-on FastAPI service (`create_app` factory) exposing `/health`, OAuth callbacks (`/oauth/jobber/callback`, `/oauth/qbo/callback`), Twilio SMS intake (`/webhooks/twilio/sms` with job-ref/hours parsing), and OpenAI Realtime SIP incoming-call webhook (`/webhooks/openai/sip`).
- `agents/livekit` — **Contender A**: LiveKit Agents (`livekit-agents==1.9.7`) multi-agent voice worker (`TriageAgent` -> `LeadIntakeAgent` / `CrewUpdateAgent`) using LiveKit Inference with switchable model profiles (`pipeline`, `openai_realtime`, `gemini_live` via `google/gemini-live-1`), `TaskGroup` structured lead intake (`start_guided_intake`), warm-then-cold SIP transfer (`WarmTransferTask` + `TransferSIPParticipant`), opt-in `BackgroundAudioPlayer`, `RecordingOptions` (with PII `redaction=True`), `ivr_detection`, `AMD` helper, non-SIP `VoiceActivityVideoSampler` pre-dispatch video, non-SIP LemonSlice `inference.AvatarSession`, `agents/livekit/simulations/scenarios.yaml`, and `livekit.agents.evals` judges.
- `agents/openai_sip` — **Contender B**: OpenAI Agents SDK (`openai-agents` `0.30.0`) native SIP contender plus Phase 2 modules: full `client.realtime.calls.{accept,reject,refer,hangup,create}`, 4-layer guardrails (`guardrails.py`), `SurrealSession` + Responses compaction (`memory.py`), dynamic per-caller MCP client (`mcp_client.py`), async/multimodal agents (`multimodal.py`: SMS parser, receipt OCR, `ImageGenerationTool` photo annotation, `FileSearchTool`, `WebSearchTool`, `CodeInterpreterTool`, isolated-VM `ComputerTool`, approval-gated draft proposals), and redaction-safe tracing (`tracing.py`).
- `benchmarks/PROTOCOL.md` — Repeatable 10-call side-by-side latency and quality evaluation matrix.
- `.ankra/` — Ankra Cloud application, CI pipeline, and Kubernetes manifests (PVC-backed, `Recreate` strategy, `tlp-platform-secrets`, no `cloudflared` sidecar).

## Quickstart

```bash
uv sync --locked
uv run pytest -q
```

Run the webhooks service locally (uses `--factory` so importing modules never opens a database):

```bash
cp .env.example .env
uv run uvicorn tlp_webhooks.app:create_app --factory --host 0.0.0.0 --port 8000 --reload
```

### Seeding Allowlisted Crew & Blocked Numbers

Set `TLP_SEED_FILE=/path/to/seed.json` to idempotently load initial allowlisted crew numbers and blocked numbers on startup:

```json
{
  "workers": [
    {"phone": "+14165550199", "name": "Marco", "role": "mason"}
  ],
  "blocked": [
    {"phone": "+14165550666", "reason": "robocall"}
  ]
}
```

Live integration tests are disabled by default and gated behind `TLP_LIVE_TESTS=1`.

## Phase Four office workflows

Use a single SurrealStore owner for office operations, review and outbound claims.
SQLite still supports the original intake tools. Both LiveKit and webhooks now
honor TLP_SURREAL_URL. Embedded SurrealKV is single-writer. Do not open one
directory from concurrent jobs, webhook processes or a separate batch command.
Inject the same store in-process or run batches with the writer stopped.
Multiple independent writers and distributed delivery claims are unsupported.

Build the office assistant with a **server-authenticated** worker phone. Never
bind the actor from a model argument or an unverified caller. Populate jobs via
SurrealStore.upsert_job, workers via upsert_worker, and site photo drafts via
extract_and_save_annotated_photos with a matching job reference.

```python
from tlp_core.office import Receivable
from tlp_core.tools import TLPToolContext
from tlp_openai_sip.multimodal import build_office_assistant_agent

# store, staff_phone and snapshot_rows are supplied by the trusted host.
assistant = build_office_assistant_agent(
    TLPToolContext(store=store),
    trusted_actor_phone=staff_phone,
    balances=[Receivable.model_validate(row) for row in snapshot_rows],
    enable_web_search=False,
    enable_code_interpreter=False,
)
```

| Active role | New tools |
| --- | --- |
| estimator | propose_estimate |
| billing | daily_billing, propose_invoice, propose_contact |
| dispatcher | crew_schedule, propose_shift, propose_contact |
| office, admin | All of the above |

The host must handle SDK approval interruptions. Each mutation then creates
a separate review draft. Only a trusted reviewer should call transition_draft
with the actual actor role and reviewed content hash. Never expose that method
as an agent tool. Staff eligibility is rechecked on each office operation.

* Estimates store escaped printable HTML in payload.document_html, original
  and annotated photo references, source hashes, quantities and CAD cent prices.
  Supply measured quantities and reviewed rates. Photos are references only.
  The workflow neither infers dimensions nor downloads images.
* Approve the estimate to place it in the billing queue. One net invoice draft
  per estimate uses its approved lines. No tax, payment processing or QBO writes.
  Supply a fresh snapshot per daily run with invoice_id, job_number, due (ISO date),
  total_cents and balance_cents. Omitted balances mean unavailable. Empty means
  no receivables. Aging uses the supplied date and current snapshot balances.
* Crew reservations take offset-aware times. Pending shifts also reserve time.
  Read the UTC day view before approval. No calendar sync or crew notification.
* The assistant proposes a callback purpose or RCS body with a consent reference.
  The job supplies the phone number. A trusted worker must independently check
  consent and block status at dispatch. No worker runs automatically.

### Two-stage asynchronous review

Call tlp_livekit_agent.triage.triage_pending(store, model) with a LiveKit
DecisionModel, or explicitly run `uv run python -m tlp_livekit_agent.triage`
with TLP_ENABLE_TRIAGE=1, TLP_SURREAL_URL, TLP_DECISION_MODEL and LiveKit
credentials exported. This opt-in command sends up to 2,000 characters per
item to inference and can incur charges. It handles up to 25 pending items
per run. It classifies a queue, then scores urgency and routing clarity.
Urgency at least 0.7 escalates, clarity below 0.8 routes to office. Errors
require manual review. Inspect drafts_of_type("triage") for the source ID,
queue and priority. No decisions approve drafts or initiate delivery.

### Provider boundaries

* For [LiveKit SIP](https://docs.livekit.io/reference/telephony/sip-api/),
  dial_callback requires TLP_ENABLE_CALLBACKS=1, TLP_LIVEKIT_OUTBOUND_TRUNK_ID,
  a dedicated started session with no automatic greeting, room, API client,
  approved draft ID, reviewed hash and synchronous consent_check(phone, ref).
  The host owns the human conversation and session shutdown. Machine outcomes
  disconnect. A posted callback records the attempt and AMD outcome only.
* For [Twilio RCS](https://www.twilio.com/docs/rcs/send-an-rcs-message), set
  PUBLIC_BASE_URL, TWILIO_AUTH_TOKEN and TLP_RCS_SENDER, then configure the
  signed form POST /webhooks/twilio/rcs. Text goes to the review inbox, never
  to admin commands. For outbound delivery, inject the Messaging Service SID,
  consent checker and async sender returning a Message SID into
  tlp_webhooks.channels.deliver_rcs. It requests RCS only. Provider acceptance
  does not prove delivery. Reconcile failed or interrupted sends and calls
  manually before retrying.
* For [Google OAuth](https://developers.google.com/identity/protocols/oauth2/web-server),
  register the HTTPS /oauth/gmail/callback redirect. Inject GmailOAuth into
  create_app(gmail=...) with client ID, secret, redirect URI, private state
  secret, host-owned httpx.AsyncClient and async save_tokens vault callback.
  Generate authorization_url() inside an authenticated office session only.
  Restrict access to that URL and suppress callback query logging. State expires
  in ten minutes and is single-use. Scope is gmail.readonly. The host supplies
  secure storage, refresh and mailbox polling. Pass plain-text excerpts and
  stable message IDs to stage_gmail. No email sender is installed.

Run `TLP_LIVE_TESTS=0 uv run --frozen pytest -q` for offline coverage.
Provider tests use doubles. No live acceptance, deployment or billing is implied.
