# tlp-platform

Unified Python (`uv` workspace) monorepo for **Three Little Pigs Masonry** voice and SMS workflows. Both voice agent contenders directly import the same application-owned tools, allowlist/blocklist guards, and draft-only operational store from `packages/tlp_core` so latency and quality comparisons stay apples-to-apples.

## Workspace Layout

- `packages/tlp_core` — Shared Pydantic v2 models, thread-safe SQLite operational store (zero second financial ledger, no post/approve methods, SQLite-enforced append-only `audit_log`, `workers` allowlist, `blocked_numbers`), webhook/OAuth security helpers, stub Jobber/Calendar adapters, and the 5 application-owned tools.
- `services/webhooks` — Always-on FastAPI service (`create_app` factory) exposing `/health`, OAuth callbacks (`/oauth/jobber/callback`, `/oauth/qbo/callback`), Twilio SMS intake (`/webhooks/twilio/sms`), and OpenAI Realtime SIP incoming-call webhook (`/webhooks/openai/sip`).
- `agents/livekit` — **Contender A**: LiveKit Agents (`livekit-agents`) multi-agent voice worker (`TriageAgent` -> `LeadIntakeAgent` / `CrewUpdateAgent`) using LiveKit Inference, `TurnDetector`, `BVCTelephony` noise cancellation, and `TransferSIPParticipant` cold transfer.
- `agents/openai_sip` — **Contender B**: OpenAI Agents SDK (`openai-agents`) native SIP contender (`OpenAIRealtimeSIPModel`, `client.realtime.calls.{accept,refer,reject}`, `RealtimeRunner`, `RealtimeSession`, `realtime_handoff`, debounced `OutputGuardrail`, `CallRegistry`).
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
