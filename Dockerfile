# Multi-stage non-root build for tlp-platform webhooks service
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1

WORKDIR /app

COPY pyproject.toml uv.lock .python-version ./
COPY packages/tlp_core/pyproject.toml packages/tlp_core/pyproject.toml
COPY services/webhooks/pyproject.toml services/webhooks/pyproject.toml
COPY services/workflows/pyproject.toml services/workflows/pyproject.toml
COPY agents/livekit/pyproject.toml agents/livekit/pyproject.toml
COPY agents/openai_sip/pyproject.toml agents/openai_sip/pyproject.toml

RUN uv sync --frozen --no-dev --no-install-workspace

COPY packages ./packages
COPY services ./services
COPY agents ./agents

RUN uv sync --frozen --no-dev

FROM python:3.12-slim-bookworm AS runtime

RUN groupadd --gid 10001 app && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin app

WORKDIR /app

COPY --from=builder --chown=10001:10001 /app/.venv /app/.venv
COPY --from=builder --chown=10001:10001 /app/packages /app/packages
COPY --from=builder --chown=10001:10001 /app/services /app/services
COPY --from=builder --chown=10001:10001 /app/agents /app/agents

ENV PATH="/app/.venv/bin:$PATH" \
    HOST="::" \
    PORT="8000"

USER 10001:10001

EXPOSE 8000

CMD ["uvicorn", "tlp_webhooks.app:create_app", "--factory", "--host", "::", "--port", "8000"]
