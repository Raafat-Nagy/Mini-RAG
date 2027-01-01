"""Answer a question from a project's own chunks."""

from collections.abc import AsyncIterator
from uuid import UUID

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from app.ai.schemas import ChatUsage
from app.config.settings import Settings
from app.modules.rag.schemas.rag import ChatTurn, RagData, RagRequest
from app.modules.rag.schemas.search import SearchHitData, SearchRequest
from app.modules.rag.services.reranker import Reranker
from app.modules.rag.services.retrieval import RetrievalService
from app.modules.rag.services.workflow import Answer, ChatWorkflow, SearchResult
from app.modules.rag.vector_db.base import SearchMode
from app.observability.logs import current_id

MIN_SCORE = 0.2
# Chunks each query brings before the best `limit` of them are chosen.
CANDIDATES = 20


class RagService:
    def __init__(
        self,
        *,
        retrieval: RetrievalService,
        chat_model: BaseChatModel,
        settings: Settings,
        reranker: Reranker | None = None,
    ) -> None:
        self._retrieval = retrieval
        self._chat_model = chat_model
        self._settings = settings
        self._reranker = reranker

    async def answer(
        self, project_id: UUID, owner_id: UUID, payload: RagRequest
    ) -> AsyncIterator[str | RagData]:
        """Find the best chunks of the project and answer from them only.

        Yields the text as the model writes it, then the whole answer. The database
        is not used after the first text.
        """
        await self._retrieval.require_access(project_id, owner_id)
        mode = SearchMode(payload.mode or self._settings.search_mode)

        async def search(query: str) -> SearchResult:
            hits = await self._retrieval.search(
                project_id,
                owner_id,
                SearchRequest(query=query, limit=CANDIDATES, mode=mode.value),
            )
            relevant = await self._relevant(project_id, query, hits, mode)
            return SearchResult(found=bool(hits), relevant=relevant)

        workflow = ChatWorkflow(
            chat_model=self._chat_model,
            search=search,
            reranker=self._reranker,
            limit=payload.limit,
        )
        usage = UsageMetadataCallbackHandler()
        config: RunnableConfig = {
            "run_name": "chat",
            "callbacks": [usage],
            # Finds the trace from the request id in the logs.
            "metadata": {"project_id": str(project_id), "request_id": current_id()},
        }
        async for part in workflow.stream(
            payload.message, _messages(payload.history), config
        ):
            if not isinstance(part, Answer):
                yield part
                continue
            yield RagData(
                model=self._settings.chat_model or "",
                answer=part.text,
                sources=part.sources,
                usage=_total(usage),
            )

    async def _relevant(
        self,
        project_id: UUID,
        query: str,
        hits: list[SearchHitData],
        mode: SearchMode,
    ) -> list[SearchHitData]:
        """Keep the hits that are actually close to the query.

        A dense hit carries its cosine similarity. A hybrid hit carries a fused
        rank, where the best result is always 1.0, so the threshold cannot be
        applied to it: the cosine similarity of the same chunks is used instead.
        """
        if mode is not SearchMode.HYBRID:
            return [hit for hit in hits if hit.score >= MIN_SCORE]

        scores = await self._retrieval.dense_scores(
            project_id, query, [hit.chunk_id for hit in hits]
        )
        return [hit for hit in hits if scores.get(hit.chunk_id, 0.0) >= MIN_SCORE]


def _messages(history: list[ChatTurn]) -> list[BaseMessage]:
    return [
        HumanMessage(turn.content) if turn.role == "user" else AIMessage(turn.content)
        for turn in history
    ]


def _total(usage: UsageMetadataCallbackHandler) -> ChatUsage | None:
    """Sum the tokens of every model call behind one answer."""
    calls = usage.usage_metadata.values()
    if not calls:
        return None
    return ChatUsage(
        input_tokens=sum(call["input_tokens"] for call in calls),
        output_tokens=sum(call["output_tokens"] for call in calls),
        total_tokens=sum(call["total_tokens"] for call in calls),
    )
