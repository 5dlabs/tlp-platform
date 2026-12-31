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
