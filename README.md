# tlp-platform

Unified Python (`uv` workspace) monorepo for **Three Little Pigs Masonry** voice and SMS workflows. Both voice agent contenders directly import the same application-owned tools, allowlist guards, and draft-only SQLite store from `packages/tlp_core` so latency and quality comparisons stay apples-to-apples.

## Workspace Layout

- `packages/tlp_core` — Shared Pydantic v2 models, SQLite operational store (zero second financial ledger, no post/approve methods, append-only `audit_log`), webhook/OAuth security helpers, stub Jobber/Calendar adapters, and the 5 application-owned tools.
- `services/webhooks` — Always-on FastAPI service exposing `/health`, OAuth callbacks (`/oauth/jobber/callback`, `/oauth/qbo/callback`), Twilio SMS intake (`/webhooks/twilio/sms`), and OpenAI Realtime SIP incoming-call webhook (`/webhooks/openai/sip`).
- `agents/livekit` — **Contender A**: LiveKit Agents (`livekit-agents`) multi-agent voice worker (`TriageAgent` -> `LeadIntakeAgent` / `CrewUpdateAgent`) using LiveKit Inference defaults and `TransferSIPParticipant` cold transfer.
- `agents/openai_sip` — **Contender B**: OpenAI Agents SDK (`openai-agents`) native SIP contender (`OpenAIRealtimeSIPModel`, `RealtimeRunner`, `RealtimeSession`, `realtime_handoff`, debounced `OutputGuardrail`, `CallRegistry`).
- `benchmarks/PROTOCOL.md` — Repeatable 10-call side-by-side latency and quality evaluation matrix.
- `.ankra/` — Ankra Cloud application, CI pipeline, and Kubernetes manifests (no `cloudflared` sidecar).

## Quickstart

```bash
uv sync
uv run pytest -q
```

Run the webhooks service locally:

```bash
cp .env.example .env
uv run uvicorn tlp_webhooks.app:app --host 0.0.0.0 --port 8000 --reload
```

Live integration tests are disabled by default and gated behind `TLP_LIVE_TESTS=1`.
