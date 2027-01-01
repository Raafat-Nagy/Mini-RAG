from typing import Annotated

from fastapi import Depends, Request
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from app.ai.model_runtime import ModelRuntime


def get_model_runtime(request: Request) -> ModelRuntime:
    return request.app.state.model_runtime


ModelRuntimeDep = Annotated[ModelRuntime, Depends(get_model_runtime)]


def get_chat_model(runtime: ModelRuntimeDep) -> BaseChatModel:
    return runtime.get_chat_model()


def get_embeddings(runtime: ModelRuntimeDep) -> Embeddings:
    return runtime.get_embeddings()


ChatModelDep = Annotated[BaseChatModel, Depends(get_chat_model)]
EmbeddingsDep = Annotated[Embeddings, Depends(get_embeddings)]
