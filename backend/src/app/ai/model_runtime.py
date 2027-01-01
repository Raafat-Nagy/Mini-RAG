from threading import Lock
from typing import Any, cast

from langchain.chat_models import init_chat_model
from langchain.embeddings import init_embeddings
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from app.ai.exceptions import (
    AIModelDimensionMismatchError,
    AIModelNotConfiguredError,
)
from app.config.settings import Settings


class ModelRuntime:
    """Lazily create and reuse LangChain models within one app process."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._chat_model: BaseChatModel | None = None
        self._embeddings: Embeddings | None = None
        self._embeddings_dimension: int | None = None
        self._chat_lock = Lock()
        self._embeddings_lock = Lock()

    def get_chat_model(self) -> BaseChatModel:
        if self._chat_model is None:
            with self._chat_lock:
                if self._chat_model is None:
                    model_name = self.settings.chat_model
                    if not model_name:
                        raise AIModelNotConfiguredError(
                            "CHAT_MODEL must be configured before using chat features."
                        )

                    kwargs: dict[str, Any] = {
                        "temperature": self.settings.chat_model_temperature,
                    }
                    if self.settings.chat_model_provider:
                        kwargs["model_provider"] = self.settings.chat_model_provider
                    if self.settings.chat_model_base_url:
                        kwargs["base_url"] = self.settings.chat_model_base_url
                    if self.settings.chat_model_api_key:
                        kwargs["api_key"] = (
                            self.settings.chat_model_api_key.get_secret_value()
                        )

                    self._chat_model = init_chat_model(model_name, **kwargs)

        return cast(BaseChatModel, self._chat_model)

    def get_embeddings(self) -> Embeddings:
        if self._embeddings is None:
            with self._embeddings_lock:
                if self._embeddings is None:
                    model_name = self.settings.embeddings_model
                    if not model_name:
                        raise AIModelNotConfiguredError(
                            "EMBEDDINGS_MODEL must be configured before using embedding features."
                        )

                    kwargs: dict[str, Any] = {}
                    if self.settings.embeddings_provider:
                        kwargs["provider"] = self.settings.embeddings_provider
                    if self.settings.embeddings_base_url:
                        kwargs["base_url"] = self.settings.embeddings_base_url
                    if self.settings.embeddings_api_key:
                        kwargs["api_key"] = (
                            self.settings.embeddings_api_key.get_secret_value()
                        )
                    if self.settings.embeddings_provider in {
                        "openai",
                        "azure_openai",
                    }:
                        kwargs["check_embedding_ctx_length"] = (
                            self.settings.embeddings_check_ctx_length
                        )

                    self._embeddings = init_embeddings(model_name, **kwargs)

        return cast(Embeddings, self._embeddings)

    def get_embeddings_dimension(self) -> int:
        """Cache the measured output size; EMBEDDINGS_DIMENSION is only a check."""
        if self._embeddings_dimension is not None:
            return self._embeddings_dimension

        measured = len(self.get_embeddings().embed_query("dimension probe"))
        if not measured:
            raise AIModelDimensionMismatchError(
                "The embeddings model returned an empty vector."
            )
        configured = self.settings.embeddings_dimension
        if configured is not None and configured != measured:
            raise AIModelDimensionMismatchError(
                f"EMBEDDINGS_DIMENSION is {configured}, "
                f"but the embeddings model returns {measured} values."
            )
        self._embeddings_dimension = measured
        return measured
