"""Persistent agent memory backed by embedded SurrealDB plus Responses compaction helper."""

from __future__ import annotations

from typing import Any

from agents import OpenAIResponsesCompactionSession, SessionABC
from agents.items import TResponseInputItem
from openai import AsyncOpenAI

from tlp_core.surreal_store import SurrealStore


class SurrealSession(SessionABC):
    """OpenAI Agents SDK SessionABC implementation persisted in SurrealStore."""

    def __init__(
        self,
        session_id: str,
        store: SurrealStore,
        *,
        max_items: int | None = None,
    ) -> None:
        self.session_id = session_id
        self._store = store
        self._max_items = max_items
        self.session_settings = None

    async def get_items(self, limit: int | None = None) -> list[TResponseInputItem]:
        effective_limit = limit
        if self._max_items is not None:
            effective_limit = min(limit, self._max_items) if limit is not None else self._max_items
        return list(self._store.get_memory_items(self.session_id, limit=effective_limit))

    async def add_items(self, items: list[TResponseInputItem]) -> None:
        if not items:
            return
        self._store.add_memory_items(self.session_id, list(items))
        if self._max_items is not None and self._max_items > 0:
            current = self._store.get_memory_items(self.session_id)
            while len(current) > self._max_items:
                self._store.pop_memory_item(self.session_id)
                current = self._store.get_memory_items(self.session_id)

    async def pop_item(self) -> TResponseInputItem | None:
        return self._store.pop_memory_item(self.session_id)

    async def clear_session(self) -> None:
        self._store.clear_memory(self.session_id)


def build_compaction_session(
    session_id: str,
    underlying_session: SessionABC,
    *,
    client: AsyncOpenAI | None = None,
    **kwargs: Any,
) -> OpenAIResponsesCompactionSession:
    """Wrap any SessionABC (e.g., SurrealSession) with automatic Responses compaction."""
    return OpenAIResponsesCompactionSession(
        session_id=session_id,
        underlying_session=underlying_session,
        client=client,
        **kwargs,
    )


__all__ = ["SurrealSession", "build_compaction_session"]
