"""Shared fakes, and settings independent of the developer's local .env file."""

from datetime import UTC, datetime
from uuid import UUID

import pytest

from app.config.settings import Settings

# Set at import time: app.main reads the settings before any fixture can run.
Settings.model_config["env_file"] = None

from app.modules.conversations.models import Conversation, Exchange  # noqa: E402


class InMemoryConversations:
    """Keeps the repository contract: unique exchange ids in existing conversations."""

    def __init__(self) -> None:
        self.conversations: list[Conversation] = []
        self.exchanges: list[Exchange] = []

    async def get(self, conversation_id: UUID) -> Conversation | None:
        return next((c for c in self.conversations if c.id == conversation_id), None)

    async def list_for_project(
        self, project_id: UUID, *, limit: int, offset: int
    ) -> tuple[list[Conversation], int]:
        rows = [c for c in self.conversations if c.project_id == project_id]
        rows.sort(key=lambda c: c.updated_at, reverse=True)
        return rows[offset : offset + limit], len(rows)

    async def rename(self, conversation: Conversation, title: str) -> None:
        conversation.title = title

    async def delete(self, conversation: Conversation) -> None:
        self.conversations.remove(conversation)
        self.exchanges = [
            e for e in self.exchanges if e.conversation_id != conversation.id
        ]

    async def get_exchange(self, exchange_id: UUID) -> Exchange | None:
        return next((e for e in self.exchanges if e.id == exchange_id), None)

    async def list_exchanges(
        self, conversation_id: UUID, *, limit: int, offset: int = 0
    ) -> tuple[list[Exchange], int]:
        rows = [e for e in self.exchanges if e.conversation_id == conversation_id]
        return rows[::-1][offset : offset + limit], len(rows)

    async def save(self, exchange: Exchange, *, new: Conversation | None) -> bool:
        now = datetime.now(UTC)
        conversation = new or await self.get(exchange.conversation_id)
        if conversation is None or await self.get_exchange(exchange.id):
            return False
        if new is not None:
            new.created_at = now
            self.conversations.append(new)
        conversation.updated_at = exchange.created_at = now
        self.exchanges.append(exchange)
        return True


@pytest.fixture
def conversations() -> InMemoryConversations:
    return InMemoryConversations()
