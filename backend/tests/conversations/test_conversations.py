import asyncio
from collections.abc import AsyncIterator
from contextlib import nullcontext
from typing import Any
from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError

from app.modules.conversations.chat import ask as ask_in_conversation
from app.modules.conversations.exceptions import (
    ConversationNotFoundError,
    ExchangeConflictError,
)
from app.modules.conversations.schemas import ChatRequest, ExchangeData
from app.modules.conversations.service import (
    HISTORY_EXCHANGES,
    MAX_TURN_LENGTH,
    TITLE_LENGTH,
    ConversationService,
)
from app.modules.projects.public import ProjectNotFoundError
from app.modules.rag.public import RagData, RagRequest, SearchHitData

PROJECT_ID, OTHER_PROJECT_ID, OWNER_ID = uuid4(), uuid4(), uuid4()
SOURCE = SearchHitData(
    chunk_id=uuid4(),
    document_id=uuid4(),
    filename="prices.pdf",
    page=2,
    score=0.8,
    content="The router costs 900.",
)


class FakeProjects:
    async def require_owner(self, project_id: UUID, owner_id: UUID) -> None:
        if owner_id != OWNER_ID:
            raise ProjectNotFoundError()


class FakeRag:
    """Records what the workflow receives."""

    def __init__(self) -> None:
        self.requests: list[RagRequest] = []
        self.text: str | None = None
        self.during: Any = None

    async def answer(
        self, project_id: UUID, owner_id: UUID, payload: RagRequest
    ) -> AsyncIterator[str | RagData]:
        self.requests.append(payload)
        if self.during is not None:
            during, self.during = self.during, None
            await during()
        text = self.text or f"Answer to: {payload.message}"
        yield text
        yield RagData(model="test-model", answer=text, sources=[SOURCE])


@pytest.fixture
def rag() -> FakeRag:
    return FakeRag()


@pytest.fixture
def service(conversations: Any) -> ConversationService:
    return ConversationService(conversations, FakeProjects())


def ask(
    service: ConversationService,
    rag: FakeRag,
    message: str,
    *,
    project_id: UUID = PROJECT_ID,
    **fields: Any,
) -> ExchangeData:
    payload = ChatRequest(message=message, **fields)
    return asyncio.run(last_part(service, rag, payload, project_id))


async def last_part(
    service: ConversationService,
    rag: FakeRag,
    payload: ChatRequest,
    project_id: UUID = PROJECT_ID,
) -> Any:
    parts = ask_in_conversation(
        project_id,
        OWNER_ID,
        payload,
        scope=lambda: nullcontext(service),
        answer=rag.answer,
    )
    return [part async for part in parts][-1]


def exchanges_of(service: ConversationService, conversation_id: UUID) -> Any:
    return asyncio.run(
        service.list_exchanges(conversation_id, OWNER_ID, limit=20, offset=0)
    )


def test_a_first_question_starts_a_conversation_named_after_it(
    service: ConversationService, conversations: Any, rag: FakeRag
) -> None:
    exchange = ask(service, rag, "  How much is\n the router?  ")

    [conversation] = conversations.conversations
    assert conversation.title == "How much is the router?"
    assert exchange.conversation_id == conversation.id
    assert exchange.sources == [SOURCE]
    assert rag.requests[0].history == []


def test_a_long_first_question_gives_a_short_title(
    service: ConversationService, conversations: Any, rag: FakeRag
) -> None:
    ask(service, rag, "word " * 100)

    title = conversations.conversations[0].title
    assert len(title) <= TITLE_LENGTH
    assert title.endswith("word…")


def test_a_follow_up_brings_the_last_exchanges_oldest_first(
    service: ConversationService, conversations: Any, rag: FakeRag
) -> None:
    conversation_id = ask(service, rag, "Question 0").conversation_id
    for number in range(1, HISTORY_EXCHANGES + 2):
        ask(service, rag, f"Question {number}", conversation_id=conversation_id)

    history = rag.requests[-1].history
    assert [(turn.role, turn.content) for turn in history] == [
        turn
        for number in range(1, HISTORY_EXCHANGES + 1)
        for turn in (
            ("user", f"Question {number}"),
            ("assistant", f"Answer to: Question {number}"),
        )
    ]
    assert len(conversations.conversations) == 1


def test_a_very_long_answer_is_shortened_in_the_history_only(
    service: ConversationService, rag: FakeRag
) -> None:
    rag.text = "x" * (MAX_TURN_LENGTH + 1)
    first = ask(service, rag, "Tell me everything")
    ask(service, rag, "And then?", conversation_id=first.conversation_id)

    assert len(first.answer) == MAX_TURN_LENGTH + 1
    assert len(rag.requests[-1].history[-1].content) == MAX_TURN_LENGTH


def test_repeating_a_request_returns_the_saved_answer(
    service: ConversationService, conversations: Any, rag: FakeRag
) -> None:
    exchange_id = uuid4()
    first = ask(service, rag, "How much?", id=exchange_id)

    assert ask(service, rag, "How much?", id=exchange_id) == first
    assert len(rag.requests) == len(conversations.exchanges) == 1


def test_the_same_request_twice_at_once_is_saved_once(
    service: ConversationService, conversations: Any, rag: FakeRag
) -> None:
    payload = ChatRequest(message="How much?")
    results = []

    async def same_request() -> None:
        results.append(await last_part(service, rag, payload))

    rag.during = same_request
    asyncio.run(same_request())

    assert results[0] == results[1]
    assert len(conversations.conversations) == len(conversations.exchanges) == 1


@pytest.mark.parametrize(
    "change",
    [
        {"message": "Something else"},
        {"conversation_id": uuid4()},
        {"project_id": OTHER_PROJECT_ID},
    ],
)
def test_an_id_cannot_be_reused_for_another_question(
    service: ConversationService, rag: FakeRag, change: dict[str, Any]
) -> None:
    exchange_id = uuid4()
    ask(service, rag, "How much?", id=exchange_id)

    with pytest.raises(ExchangeConflictError):
        ask(service, rag, **{"message": "How much?", "id": exchange_id, **change})


def test_nothing_is_saved_when_the_model_fails(
    service: ConversationService, conversations: Any, rag: FakeRag
) -> None:
    async def fail() -> None:
        raise RuntimeError("The model is down")

    rag.during = fail
    with pytest.raises(RuntimeError):
        ask(service, rag, "How much?")

    assert conversations.conversations == conversations.exchanges == []


def test_a_conversation_deleted_while_answering_does_not_come_back(
    service: ConversationService, conversations: Any, rag: FakeRag
) -> None:
    conversation_id = ask(service, rag, "How much?").conversation_id
    rag.during = lambda: service.delete(conversation_id, OWNER_ID)

    with pytest.raises(ConversationNotFoundError):
        ask(service, rag, "And now?", conversation_id=conversation_id)

    assert conversations.conversations == conversations.exchanges == []


def test_a_conversation_belongs_to_one_project(
    service: ConversationService, rag: FakeRag
) -> None:
    conversation_id = ask(service, rag, "How much?").conversation_id

    with pytest.raises(ConversationNotFoundError):
        ask(
            service,
            rag,
            "And now?",
            project_id=OTHER_PROJECT_ID,
            conversation_id=conversation_id,
        )
    assert len(rag.requests) == 1


def test_another_user_cannot_reach_a_conversation(
    service: ConversationService, conversations: Any, rag: FakeRag
) -> None:
    conversation_id = ask(service, rag, "How much?").conversation_id
    stranger = uuid4()

    for call in (
        service.list_exchanges(conversation_id, stranger, limit=20, offset=0),
        service.rename(conversation_id, stranger, "Mine"),
        service.delete(conversation_id, stranger),
    ):
        with pytest.raises(ConversationNotFoundError):
            asyncio.run(call)
    with pytest.raises(ProjectNotFoundError):
        asyncio.run(service.list_for_project(PROJECT_ID, stranger, limit=20, offset=0))
    assert conversations.conversations[0].title == "How much?"


def test_the_latest_answer_brings_its_conversation_to_the_top(
    service: ConversationService, rag: FakeRag
) -> None:
    first = ask(service, rag, "First").conversation_id
    second = ask(service, rag, "Second").conversation_id
    ask(service, rag, "More", conversation_id=first)

    page = asyncio.run(
        service.list_for_project(PROJECT_ID, OWNER_ID, limit=20, offset=0)
    )

    assert [item.id for item in page.items] == [first, second]
    assert page.total == 2
    assert [e.question for e in exchanges_of(service, first).items] == ["More", "First"]


def test_the_client_no_longer_sends_the_history() -> None:
    with pytest.raises(ValidationError):
        ChatRequest(message="How much?", history=[])
    with pytest.raises(ValidationError):
        ChatRequest(message="   ")
