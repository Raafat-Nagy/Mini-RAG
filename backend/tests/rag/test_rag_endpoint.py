import asyncio
import json
import re
from collections.abc import Iterator
from contextlib import nullcontext
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, Mock
from uuid import UUID, uuid4

import groq
import httpx
import httpx2
import langsmith
import openai
import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import PrivateAttr

from app.config.settings import Settings
from app.main import app
from app.modules.auth.deps import get_auth_service
from app.modules.auth.models import User
from app.modules.auth.repository import DuplicateEmailError, UserRepository
from app.modules.auth.service import AuthService
from app.modules.conversations.deps import get_conversation_scope
from app.modules.conversations.service import ConversationService
from app.modules.projects.deps import get_project_service
from app.modules.projects.models import Project
from app.modules.projects.public import ProjectNotFoundError
from app.modules.projects.repository import (
    DuplicateProjectNameError,
    ProjectRepository,
)
from app.modules.projects.service import ProjectService
from app.modules.rag.deps import get_rag_service
from app.modules.rag.schemas.search import SearchHitData
from app.modules.rag.services.rag_service import CANDIDATES, MIN_SCORE, RagService
from app.modules.rag.services.reranker import Reranker
from app.modules.rag.services.retrieval import RetrievalService
from app.modules.rag.services.workflow import (
    MAX_CONTEXT_CHARS,
    MAX_EXCERPT_CHARS,
    NO_ANSWER,
    Plan,
)
from app.modules.rag.vector_db.base import SearchMode, VectorMatch

SETTINGS = Settings(
    jwt_secret_key="test-secret-key-at-least-32-characters-long",
    chat_model="test-chat-model",
)


class InMemoryUserRepository(UserRepository):
    def __init__(self) -> None:
        self.users_by_email: dict[str, User] = {}
        self.users_by_id: dict[UUID, User] = {}

    async def get_by_email(self, email: str) -> User | None:
        return self.users_by_email.get(email)

    async def get_by_id(self, user_id: UUID) -> User | None:
        return self.users_by_id.get(user_id)

    async def create(self, user: User) -> User:
        if user.email in self.users_by_email:
            raise DuplicateEmailError
        user.id = uuid4()
        user.created_at = datetime.now(UTC)
        self.users_by_email[user.email] = user
        self.users_by_id[user.id] = user
        return user


class InMemoryProjectRepository(ProjectRepository):
    def __init__(self) -> None:
        self.projects: list[Project] = []

    async def get_for_owner(self, project_id: UUID, owner_id: UUID) -> Project | None:
        return next(
            (
                project
                for project in self.projects
                if project.id == project_id and project.owner_user_id == owner_id
            ),
            None,
        )

    async def require_owner(self, project_id: UUID, owner_id: UUID) -> None:
        if await self.get_for_owner(project_id, owner_id) is None:
            raise ProjectNotFoundError()

    async def get_by_owner_and_name(self, owner_id: UUID, name: str) -> Project | None:
        return next(
            (
                project
                for project in self.projects
                if project.owner_user_id == owner_id and project.name == name
            ),
            None,
        )

    async def list_for_owner(
        self, owner_id: UUID, limit: int, offset: int
    ) -> tuple[list[Project], int]:
        projects = [
            project for project in self.projects if project.owner_user_id == owner_id
        ]
        return projects[offset : offset + limit], len(projects)

    async def update(self, project: Project) -> Project:
        project.updated_at = datetime.now(UTC)
        return project

    async def create(self, project: Project) -> Project:
        if await self.get_by_owner_and_name(project.owner_user_id, project.name):
            raise DuplicateProjectNameError
        now = datetime.now(UTC)
        project.id = uuid4()
        project.created_at = now
        project.updated_at = now
        self.projects.append(project)
        return project


class FakeDocumentChunks:
    def __init__(self) -> None:
        self.refs: dict[UUID, tuple[UUID, str, int | None]] = {}

    async def for_indexing(
        self, project_id: UUID, owner_id: UUID
    ) -> list[tuple[UUID, UUID, str]]:
        return []

    async def references(
        self, project_id: UUID, owner_id: UUID, chunk_ids: list[UUID]
    ) -> dict[UUID, tuple[UUID, str, int | None]]:
        return {key: value for key, value in self.refs.items() if key in chunk_ids}


class FakeVectorStore:
    def __init__(self) -> None:
        self.matches: list[VectorMatch] = []
        self.by_query: dict[str, list[VectorMatch]] = {}
        self.dense: dict[UUID, float] = {}
        self.search_calls: list[dict[str, Any]] = []
        self.dense_calls: list[dict[str, Any]] = []

    async def upsert(self, vectors: Any) -> None:  # pragma: no cover - unused here
        raise NotImplementedError

    async def existing_ids(
        self, *, project_id: UUID
    ) -> set[UUID]:  # pragma: no cover - unused here
        raise NotImplementedError

    async def delete_stale(
        self, *, project_id: UUID, keep: list[UUID]
    ) -> None:  # pragma: no cover - unused here
        raise NotImplementedError

    async def search(
        self,
        *,
        project_id: UUID,
        query: str,
        limit: int = 10,
        mode: SearchMode = SearchMode.DENSE,
        hybrid_weight: float | None = None,
    ) -> list[VectorMatch]:
        self.search_calls.append(
            {"project_id": project_id, "query": query, "limit": limit, "mode": mode}
        )
        return self.by_query.get(query, self.matches)[:limit]

    async def score_dense(
        self, *, project_id: UUID, query: str, chunk_ids: list[UUID]
    ) -> dict[UUID, float]:
        self.dense_calls.append(
            {"project_id": project_id, "query": query, "chunk_ids": chunk_ids}
        )
        return {key: value for key, value in self.dense.items() if key in chunk_ids}


class FakeChatModel(BaseChatModel):
    """Answers each step from a script and records the prompts."""

    _reply: AIMessage = PrivateAttr()
    # The number of characters after which the connection breaks.
    _breaks_after: int | None = PrivateAttr(default=None)
    _breaks_with: Exception = PrivateAttr(default=ConnectionError("The model stopped"))
    _plan: Plan | Exception | None = PrivateAttr(default=None)
    _prompts: dict[str, list[list[BaseMessage]]] = PrivateAttr(
        default_factory=lambda: {"Plan": [], "Reply": []}
    )

    @property
    def _llm_type(self) -> str:
        return "fake"

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Runnable[Any, Any]:
        def fill(prompt: Any) -> Any:
            messages = self._convert_input(prompt).to_messages()
            self._prompts[schema.__name__].append(messages)
            question = messages[-1].content
            result = self._plan or Plan(question=question, queries=[question])
            if isinstance(result, Exception):
                raise result
            return result

        return RunnableLambda(fill)

    def _generate(
        self, messages: list[BaseMessage], *args: Any, **kwargs: Any
    ) -> ChatResult:  # pragma: no cover - the answer is streamed
        raise NotImplementedError

    def _stream(
        self, messages: list[BaseMessage], *args: Any, **kwargs: Any
    ) -> Iterator[ChatGenerationChunk]:
        """Send a few characters at a time, then the usage."""
        self._prompts["Reply"].append(messages)
        content = self._reply.content
        parts = (
            [content[i : i + 3] for i in range(0, len(content), 3)]
            if isinstance(content, str)
            else [[block] for block in content]
        )
        for number, part in enumerate(parts):
            if self._breaks_after is not None and number * 3 >= self._breaks_after:
                raise self._breaks_with
            yield ChatGenerationChunk(message=AIMessageChunk(content=part))
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content="",
                response_metadata=self._reply.response_metadata,
                usage_metadata=self._reply.usage_metadata,
            )
        )


def build_hit(score: float, filename: str, content: str) -> VectorMatch:
    return VectorMatch(chunk_id=uuid4(), content=content, score=score)


@pytest.fixture
def rag_client(conversations: Any) -> TestClient:
    auth = AuthService(InMemoryUserRepository(), SETTINGS)
    projects = InMemoryProjectRepository()
    project_service = ProjectService(
        projects, stage_files=AsyncMock(), delete_vectors=Mock()
    )
    chunks = FakeDocumentChunks()
    store = FakeVectorStore()
    chat_model = FakeChatModel()
    chat_model._reply = AIMessage(
        content="SOURCES:\nShipping is free inside Cairo.",
        response_metadata={"model_name": "test-chat-model"},
        usage_metadata={"input_tokens": 120, "output_tokens": 12, "total_tokens": 132},
    )

    overrides = {
        get_auth_service: lambda: auth,
        get_project_service: lambda: project_service,
        get_conversation_scope: lambda: (
            lambda: nullcontext(ConversationService(conversations, projects))
        ),
        get_rag_service: lambda: RagService(
            retrieval=RetrievalService(
                chunks=chunks,
                store=store,
                projects=projects,
                settings=SETTINGS,
                release_connection=AsyncMock(),
            ),
            chat_model=chat_model,
            settings=SETTINGS,
        ),
    }

    previous = {key: app.dependency_overrides.get(key) for key in overrides}
    app.dependency_overrides.update(overrides)
    app.state.rag_fakes = {"chunks": chunks, "store": store, "chat": chat_model}

    try:
        with TestClient(app) as client:
            yield client
    finally:
        for key, value in previous.items():
            if value is None:
                app.dependency_overrides.pop(key, None)
            else:
                app.dependency_overrides[key] = value


def authenticate(client: TestClient) -> str:
    password = "rag-test-password"
    registration = client.post(
        "/api/v1/auth/register", json={"email": "rag@example.com", "password": password}
    )
    assert registration.status_code == 201, registration.text
    login = client.post(
        "/api/v1/auth/login", json={"email": "rag@example.com", "password": password}
    )
    assert login.status_code == 200, login.text
    return login.json()["data"]["access_token"]


def create_project(client: TestClient, token: str) -> UUID:
    response = client.post(
        "/api/v1/projects",
        json={"name": "RAG project"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 201
    return UUID(response.json()["data"]["id"])


def ask(client: TestClient, token: str, project_id: UUID, **body: Any) -> Any:
    return client.post(
        f"/api/v1/projects/{project_id}/chat",
        json={"message": "How much is shipping?", **body},
        headers={"Authorization": f"Bearer {token}"},
    )


def add_hit(fakes: dict[str, Any], filename: str, score: float = 0.8) -> VectorMatch:
    hit = build_hit(score, filename, f"Text of {filename}")
    fakes["chunks"].refs[hit.chunk_id] = (uuid4(), filename, None)
    return hit


def source_names(response: Any) -> list[str]:
    assert response.status_code == 200, response.text
    return [source["filename"] for source in response.json()["data"]["sources"]]


def test_rag_answers_from_several_excerpts(rag_client: TestClient) -> None:
    token = authenticate(rag_client)
    project_id = create_project(rag_client, token)
    fakes = rag_client.app.state.rag_fakes
    first = build_hit(0.83, "shipping.pdf", "Free shipping inside Cairo.")
    second = build_hit(0.79, "delivery.pdf", "Delivery takes two to five days.")
    fakes["store"].matches = [first, second]
    fakes["chunks"].refs[first.chunk_id] = (uuid4(), "shipping.pdf", None)
    fakes["chunks"].refs[second.chunk_id] = (uuid4(), "delivery.pdf", None)

    response = ask(rag_client, token, project_id, limit=2)

    assert response.status_code == 200
    data = response.json()["data"]
    assert data["answer"] == "Shipping is free inside Cairo."
    assert [source["filename"] for source in data["sources"]] == [
        "shipping.pdf",
        "delivery.pdf",
    ]
    assert data["model"] == "test-chat-model"

    [[system, human]] = fakes["chat"]._prompts["Reply"]
    assert system.type == "system"
    assert "You answer questions using only excerpts" in system.content
    assert human.type == "human"
    assert human.content == (
        "Excerpts:\n[1] (shipping.pdf)\nFree shipping inside Cairo.\n\n"
        "[2] (delivery.pdf)\nDelivery takes two to five days.\n\n"
        "Searches made: ['How much is shipping?']\n\n"
        "Question: How much is shipping?"
    )


def test_rag_sources_are_exactly_the_excerpts_sent_to_the_model(
    rag_client: TestClient,
) -> None:
    token = authenticate(rag_client)
    project_id = create_project(rag_client, token)
    fakes = rag_client.app.state.rag_fakes
    fitting = MAX_CONTEXT_CHARS // MAX_EXCERPT_CHARS
    hits = [
        build_hit(0.8, f"part-{number}.txt", "x" * MAX_EXCERPT_CHARS)
        for number in range(fitting + 2)
    ]
    fakes["store"].matches = hits
    for number, hit in enumerate(hits):
        fakes["chunks"].refs[hit.chunk_id] = (uuid4(), f"part-{number}.txt", None)

    response = ask(rag_client, token, project_id, limit=len(hits))

    assert response.status_code == 200
    # The excerpts that fill the budget exactly are kept; the rest are dropped.
    expected = [f"part-{number}.txt" for number in range(fitting)]
    sources = response.json()["data"]["sources"]
    assert [source["filename"] for source in sources] == expected
    [[_, human]] = fakes["chat"]._prompts["Reply"]
    assert re.findall(r"\((part-\d+\.txt)\)", human.content) == expected


def test_rag_keeps_braces_in_prompt_inputs_and_reads_text_blocks(
    rag_client: TestClient,
) -> None:
    token = authenticate(rag_client)
    project_id = create_project(rag_client, token)
    fakes = rag_client.app.state.rag_fakes
    hit = build_hit(0.8, "prices.txt", '{"shipping": 0}')
    fakes["store"].matches = [hit]
    fakes["chunks"].refs[hit.chunk_id] = (uuid4(), "prices.txt", None)
    fakes["chat"]._reply = AIMessage(
        content=[
            {"type": "text", "text": "Free."},
            {"type": "image", "text": "image metadata"},
        ]
    )

    response = ask(rag_client, token, project_id, message="What is {shipping}?")

    assert response.status_code == 200
    assert response.json()["data"]["answer"] == "Free."
    [[_, human]] = fakes["chat"]._prompts["Reply"]
    assert '{"shipping": 0}' in human.content
    assert "Question: What is {shipping}?" in human.content


def test_rag_skips_the_model_when_nothing_is_relevant(
    rag_client: TestClient,
) -> None:
    token = authenticate(rag_client)
    project_id = create_project(rag_client, token)
    fakes = rag_client.app.state.rag_fakes
    fakes["store"].matches = [build_hit(MIN_SCORE - 0.1, "shipping.pdf", "Unrelated.")]

    response = ask(rag_client, token, project_id)

    assert response.status_code == 200
    data = response.json()["data"]
    assert data["answer"] == NO_ANSWER
    assert data["sources"] == []
    assert data["usage"] is None
    assert fakes["chat"]._prompts["Reply"] == []


def test_rag_returns_no_sources_when_the_project_has_no_vectors(
    rag_client: TestClient,
) -> None:
    token = authenticate(rag_client)
    project_id = create_project(rag_client, token)

    response = ask(rag_client, token, project_id)

    assert response.status_code == 200
    assert response.json()["data"]["sources"] == []


def test_rag_searches_widely_and_keeps_only_the_limit(rag_client: TestClient) -> None:
    token = authenticate(rag_client)
    project_id = create_project(rag_client, token)
    fakes = rag_client.app.state.rag_fakes
    hits = [add_hit(fakes, f"{number}.txt") for number in range(9)]
    fakes["store"].matches = hits

    response = ask(rag_client, token, project_id, limit=7)

    assert fakes["store"].search_calls[-1]["limit"] == CANDIDATES
    assert source_names(response) == [f"{number}.txt" for number in range(7)]


def test_rag_hides_projects_the_user_does_not_own(rag_client: TestClient) -> None:
    token = authenticate(rag_client)

    response = ask(rag_client, token, uuid4())

    assert response.status_code == 404


def test_rag_rejects_an_empty_message(rag_client: TestClient) -> None:
    token = authenticate(rag_client)
    project_id = create_project(rag_client, token)

    response = rag_client.post(
        f"/api/v1/projects/{project_id}/chat",
        json={"message": ""},
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 422


def test_hybrid_chat_keeps_only_the_dense_relevant_excerpts(
    rag_client: TestClient,
) -> None:
    token = authenticate(rag_client)
    project_id = create_project(rag_client, token)
    fakes = rag_client.app.state.rag_fakes
    close, far = (
        build_hit(1.0, "shipping.pdf", "Free shipping inside Cairo."),
        build_hit(0.6, "noise.txt", "Unrelated text."),
    )
    fakes["store"].matches = [close, far]
    for hit in (close, far):
        fakes["chunks"].refs[hit.chunk_id] = (uuid4(), "shipping.pdf", None)
    fakes["store"].dense = {close.chunk_id: 0.74, far.chunk_id: 0.05}

    response = ask(rag_client, token, project_id, mode="hybrid")

    assert response.status_code == 200
    data = response.json()["data"]
    assert [source["chunk_id"] for source in data["sources"]] == [str(close.chunk_id)]
    prompt = fakes["chat"]._prompts["Reply"][0][1].content
    assert "Free shipping inside Cairo." in prompt
    assert "Unrelated text." not in prompt
    assert fakes["store"].dense_calls[0]["chunk_ids"] == [
        close.chunk_id,
        far.chunk_id,
    ]


def test_hybrid_chat_answers_nothing_when_dense_evidence_is_weak(
    rag_client: TestClient,
) -> None:
    token = authenticate(rag_client)
    project_id = create_project(rag_client, token)
    fakes = rag_client.app.state.rag_fakes
    best = build_hit(1.0, "noise.txt", "Nothing to do with the question.")
    fakes["store"].matches = [best]
    fakes["chunks"].refs[best.chunk_id] = (uuid4(), "noise.txt", None)
    fakes["store"].dense = {best.chunk_id: MIN_SCORE - 0.05}

    response = ask(rag_client, token, project_id, mode="hybrid")

    data = response.json()["data"]
    assert data["answer"] == NO_ANSWER
    assert data["sources"] == []
    # The model sees no excerpts, so even a claimed answer is not used.
    [[_, human]] = fakes["chat"]._prompts["Reply"]
    assert "Excerpts:\n(none)" in human.content


def test_dense_chat_does_not_ask_for_dense_scores(rag_client: TestClient) -> None:
    token = authenticate(rag_client)
    project_id = create_project(rag_client, token)
    fakes = rag_client.app.state.rag_fakes
    hit = build_hit(0.8, "shipping.pdf", "Free shipping.")
    fakes["store"].matches = [hit]
    fakes["chunks"].refs[hit.chunk_id] = (uuid4(), "shipping.pdf", None)

    ask(rag_client, token, project_id)

    assert fakes["store"].dense_calls == []
    assert fakes["store"].search_calls[0]["mode"] == SearchMode.DENSE


def test_a_follow_up_is_searched_and_answered_as_a_complete_question(
    rag_client: TestClient,
) -> None:
    token = authenticate(rag_client)
    project_id = create_project(rag_client, token)
    fakes = rag_client.app.state.rag_fakes
    fakes["store"].matches = [add_hit(fakes, "prices.txt")]
    first = ask(rag_client, token, project_id, message="Is the router guaranteed?")
    fakes["chat"]._plan = Plan(
        question="How much is the router?", queries=["router price"]
    )
    fakes["store"].search_calls.clear()

    ask(
        rag_client,
        token,
        project_id,
        message="And how much is it?",
        conversation_id=first.json()["data"]["conversation_id"],
    )

    [_, plan_prompt] = fakes["chat"]._prompts["Plan"]
    assert [message.type for message in plan_prompt] == [
        "system",
        "human",
        "ai",
        "human",
    ]
    assert [call["query"] for call in fakes["store"].search_calls] == ["router price"]
    [_, [_, human]] = fakes["chat"]._prompts["Reply"]
    assert human.content.endswith("Question: How much is the router?")


def test_a_first_question_reaches_the_model_unchanged(rag_client: TestClient) -> None:
    token = authenticate(rag_client)
    project_id = create_project(rag_client, token)
    fakes = rag_client.app.state.rag_fakes
    fakes["store"].matches = [add_hit(fakes, "prices.txt")]
    fakes["chat"]._plan = Plan(question="Something else", queries=["price"])

    ask(rag_client, token, project_id, message="What does it cost?")

    [[_, human]] = fakes["chat"]._prompts["Reply"]
    assert human.content.endswith("Question: What does it cost?")


def test_each_part_of_a_question_gets_its_share_of_the_excerpts(
    rag_client: TestClient,
) -> None:
    token = authenticate(rag_client)
    project_id = create_project(rag_client, token)
    fakes = rag_client.app.state.rag_fakes
    fakes["store"].by_query = {
        name: [add_hit(fakes, f"{name}-{number}") for number in range(5)]
        for name in ("employee", "customer")
    }
    fakes["chat"]._plan = Plan(question="?", queries=["employee", "customer"])

    response = ask(rag_client, token, project_id, limit=4)

    assert source_names(response) == [
        "employee-0",
        "customer-0",
        "employee-1",
        "customer-1",
    ]


def test_a_missing_answer_causes_one_more_search_only(rag_client: TestClient) -> None:
    token = authenticate(rag_client)
    project_id = create_project(rag_client, token)
    fakes = rag_client.app.state.rag_fakes
    fakes["store"].by_query = {
        "first": [add_hit(fakes, "old.txt")],
        "second": [add_hit(fakes, "new.txt")],
    }
    fakes["chat"]._plan = Plan(question="?", queries=["first"])
    fakes["chat"]._reply = AIMessage("SEARCH: second")

    response = ask(rag_client, token, project_id)

    queries = [call["query"] for call in fakes["store"].search_calls]
    assert queries == ["first", "second"]
    first, second = fakes["chat"]._prompts["Reply"]
    assert "new.txt" not in first[1].content
    assert "new.txt" in second[1].content and "old.txt" in second[1].content
    assert response.json()["data"]["answer"] == NO_ANSWER
    assert source_names(response) == []


@pytest.mark.parametrize(
    ("first_line", "expected"),
    [
        ("SOURCES: 2\n", ["b.txt"]),
        ("**Sources:** [2]\n\n", ["b.txt"]),
        ("SOURCES:\n", ["a.txt", "b.txt"]),
        ("SOURCES: 9\n", ["a.txt", "b.txt"]),
        ("", ["a.txt", "b.txt"]),
    ],
)
def test_sources_are_the_cited_excerpts(
    rag_client: TestClient, first_line: str, expected: list[str]
) -> None:
    token = authenticate(rag_client)
    project_id = create_project(rag_client, token)
    fakes = rag_client.app.state.rag_fakes
    fakes["store"].matches = [add_hit(fakes, "a.txt"), add_hit(fakes, "b.txt")]
    fakes["chat"]._reply = AIMessage(f"{first_line}Yes.\n\n14 days.")

    response = ask(rag_client, token, project_id)

    assert source_names(response) == expected
    assert response.json()["data"]["answer"] == "Yes.\n\n14 days."


def test_chat_works_when_the_model_cannot_plan(
    rag_client: TestClient,
) -> None:
    token = authenticate(rag_client)
    project_id = create_project(rag_client, token)
    fakes = rag_client.app.state.rag_fakes
    fakes["store"].matches = [add_hit(fakes, "prices.txt")]
    fakes["chat"]._plan = ValueError("no valid JSON")

    response = ask(rag_client, token, project_id)

    data = response.json()["data"]
    assert data["answer"] == "Shipping is free inside Cairo."
    assert data["usage"]["total_tokens"] == 132
    assert source_names(response) == ["prices.txt"]
    assert fakes["store"].search_calls[0]["query"] == "How much is shipping?"


def stream(client: TestClient, token: str, project_id: UUID, **body: Any) -> Any:
    return client.post(
        f"/api/v1/projects/{project_id}/chat/stream",
        json={"message": "How much is shipping?", **body},
        headers={"Authorization": f"Bearer {token}"},
    )


def events_of(response: Any) -> list[dict[str, Any]]:
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    lines = response.text.strip().split("\n\n")
    return [json.loads(line.removeprefix("data: ")) for line in lines]


def test_a_streamed_answer_arrives_in_pieces_then_whole(
    rag_client: TestClient, conversations: Any
) -> None:
    token = authenticate(rag_client)
    project_id = create_project(rag_client, token)
    fakes = rag_client.app.state.rag_fakes
    fakes["store"].matches = [add_hit(fakes, "a.txt"), add_hit(fakes, "b.txt")]
    fakes["chat"]._reply.content = "SOURCES: 2\n\nFree.\nشحن بدون رسوم."

    *pieces, done = events_of(stream(rag_client, token, project_id))

    assert len(pieces) > 3
    assert {piece["type"] for piece in pieces} == {"text"}
    # Only the answer reaches the reader, without the line of the sources.
    assert "".join(piece["text"] for piece in pieces) == "Free.\nشحن بدون رسوم."
    assert done["type"] == "done"
    exchange = done["exchange"]
    assert exchange["answer"] == "Free.\nشحن بدون رسوم."
    assert [source["filename"] for source in exchange["sources"]] == ["b.txt"]
    assert exchange["usage"]["total_tokens"] == 132
    assert [str(saved.id) for saved in conversations.exchanges] == [exchange["id"]]


def test_a_trace_holds_every_step_and_the_id_of_its_request(
    rag_client: TestClient,
) -> None:
    token = authenticate(rag_client)
    project_id = create_project(rag_client, token)
    fakes = rag_client.app.state.rag_fakes
    fakes["store"].matches = [add_hit(fakes, "a.txt")]
    client = Mock()
    langsmith.configure(client=client, enabled=True)
    try:
        response = stream(rag_client, token, project_id)
    finally:
        langsmith.configure(client=None, enabled=False)

    runs = {call.kwargs["name"]: call.kwargs for call in client.create_run.mock_calls}
    assert {"chat", "plan", "retrieve", "rerank", "answer"} <= set(runs)
    metadata = runs["chat"]["extra"]["metadata"]
    assert metadata["request_id"] == response.headers["x-request-id"]
    assert metadata["project_id"] == str(project_id)


def test_a_new_search_is_never_shown_as_an_answer(rag_client: TestClient) -> None:
    token = authenticate(rag_client)
    project_id = create_project(rag_client, token)
    fakes = rag_client.app.state.rag_fakes
    fakes["store"].matches = [add_hit(fakes, "a.txt")]
    fakes["chat"]._reply = AIMessage("SEARCH: delivery cost\n")

    [done] = events_of(stream(rag_client, token, project_id))

    assert done["exchange"]["answer"] == NO_ANSWER
    assert len(fakes["store"].search_calls) == 2


def test_an_answer_that_breaks_is_reported_and_not_saved(
    rag_client: TestClient, conversations: Any
) -> None:
    token = authenticate(rag_client)
    project_id = create_project(rag_client, token)
    fakes = rag_client.app.state.rag_fakes
    fakes["store"].matches = [add_hit(fakes, "a.txt")]
    fakes["chat"]._breaks_after = 20

    *pieces, last = events_of(stream(rag_client, token, project_id))

    assert pieces
    assert (last["type"], last["code"]) == ("error", "internal_error")
    assert "The model stopped" not in last["message"]
    assert conversations.exchanges == []


def model_error(library: Any, status: int | None) -> Exception:
    http = httpx if library is groq else httpx2
    request = http.Request("POST", "http://model")
    if status is None:
        return library.APIConnectionError(request=request)
    response = http.Response(status, request=request)
    return library.APIStatusError("The model stopped", response=response, body=None)


@pytest.mark.parametrize("library", [groq, openai])
@pytest.mark.parametrize(
    ("status", "code"),
    [(429, "ai_busy"), (503, "ai_unavailable"), (None, "ai_unavailable")],
)
def test_a_model_that_cannot_answer_is_explained(
    rag_client: TestClient, library: Any, status: int | None, code: str
) -> None:
    token = authenticate(rag_client)
    project_id = create_project(rag_client, token)
    fakes = rag_client.app.state.rag_fakes
    fakes["store"].matches = [add_hit(fakes, "a.txt")]
    fakes["chat"]._breaks_with = model_error(library, status)

    fakes["chat"]._breaks_after = 0
    for response in (
        ask(rag_client, token, project_id),
        stream(rag_client, token, project_id),
    ):
        assert response.status_code == 503
        assert response.json()["error"]["code"] == code

    fakes["chat"]._breaks_after = 20
    *pieces, last = events_of(stream(rag_client, token, project_id))
    assert pieces
    assert (last["type"], last["code"]) == ("error", code)
    assert "The model stopped" not in last["message"]


def test_a_stopped_embeddings_server_is_named_in_the_chat(
    rag_client: TestClient,
) -> None:
    token = authenticate(rag_client)
    project_id = create_project(rag_client, token)
    store = rag_client.app.state.rag_fakes["store"]
    store.search = AsyncMock(side_effect=model_error(openai, None))

    for response in (
        ask(rag_client, token, project_id),
        stream(rag_client, token, project_id),
    ):
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "ai_unavailable"
        assert "embeddings server" in response.json()["message"]


def test_errors_before_the_answer_keep_their_status(rag_client: TestClient) -> None:
    token = authenticate(rag_client)

    response = stream(rag_client, token, uuid4())

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_streaming_a_saved_question_again_returns_its_answer(
    rag_client: TestClient,
) -> None:
    token = authenticate(rag_client)
    project_id = create_project(rag_client, token)
    fakes = rag_client.app.state.rag_fakes
    fakes["store"].matches = [add_hit(fakes, "a.txt")]
    exchange_id = str(uuid4())
    first = events_of(stream(rag_client, token, project_id, id=exchange_id))

    [again] = events_of(stream(rag_client, token, project_id, id=exchange_id))

    assert again == first[-1]
    assert len(fakes["chat"]._prompts["Reply"]) == 1


def test_an_empty_project_is_not_sent_to_the_answer_step(
    rag_client: TestClient,
) -> None:
    token = authenticate(rag_client)
    project_id = create_project(rag_client, token)

    response = ask(rag_client, token, project_id)

    assert response.json()["data"]["answer"] == NO_ANSWER
    fakes = rag_client.app.state.rag_fakes
    assert fakes["chat"]._prompts["Reply"] == []
    assert len(fakes["store"].search_calls) == 1


def test_another_users_project_is_rejected_before_any_model_call(
    rag_client: TestClient,
) -> None:
    token = authenticate(rag_client)

    assert ask(rag_client, token, uuid4()).status_code == 404
    assert rag_client.app.state.rag_fakes["chat"]._prompts["Plan"] == []


def test_the_reranker_puts_the_best_match_first() -> None:
    reranker = Reranker("unused")
    reranker._model = Mock()
    reranker._model.rerank.return_value = iter([0.1, 2.5, -1.0])
    hits = [
        SearchHitData(
            chunk_id=uuid4(),
            document_id=uuid4(),
            filename=name,
            score=0.5,
            content=name,
        )
        for name in ("a", "b", "c")
    ]

    ranked = asyncio.run(reranker.rank("query", hits))

    assert [hit.filename for hit in ranked] == ["b", "a", "c"]
    reranker._model.rerank.assert_called_once_with("query", ["a", "b", "c"])
