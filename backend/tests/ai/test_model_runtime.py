from unittest.mock import Mock

import pytest
from pydantic import SecretStr

from app.ai.exceptions import (
    AIModelDimensionMismatchError,
    AIModelNotConfiguredError,
)
from app.ai.model_runtime import ModelRuntime
from app.config.settings import Settings
from app.exceptions import ErrorCode


def test_chat_model_is_created_once_with_configured_options(monkeypatch) -> None:
    model = Mock()
    init_chat_model = Mock(return_value=model)
    monkeypatch.setattr("app.ai.model_runtime.init_chat_model", init_chat_model)
    runtime = ModelRuntime(
        Settings(
            chat_model="chat-model",
            chat_model_provider="openai",
            chat_model_base_url="https://models.example/v1",
            chat_model_api_key=SecretStr("chat-secret"),
            chat_model_temperature=0.4,
        )
    )

    assert runtime.get_chat_model() is model
    assert runtime.get_chat_model() is model

    init_chat_model.assert_called_once_with(
        "chat-model",
        temperature=0.4,
        model_provider="openai",
        base_url="https://models.example/v1",
        api_key="chat-secret",
    )


def test_embeddings_model_is_created_once_with_configured_options(monkeypatch) -> None:
    embeddings = Mock()
    init_embeddings = Mock(return_value=embeddings)
    monkeypatch.setattr("app.ai.model_runtime.init_embeddings", init_embeddings)
    runtime = ModelRuntime(
        Settings(
            embeddings_model="embedding-model",
            embeddings_provider="openai",
            embeddings_base_url="https://models.example/v1",
            embeddings_api_key=SecretStr("embedding-secret"),
        )
    )

    assert runtime.get_embeddings() is embeddings
    assert runtime.get_embeddings() is embeddings

    init_embeddings.assert_called_once_with(
        "embedding-model",
        provider="openai",
        base_url="https://models.example/v1",
        api_key="embedding-secret",
        check_embedding_ctx_length=False,
    )


def test_chat_and_embeddings_have_independent_locks() -> None:
    runtime = ModelRuntime(Settings())

    assert runtime._chat_lock is not runtime._embeddings_lock


def test_missing_model_configuration_raises_ai_not_configured() -> None:
    runtime = ModelRuntime(Settings())

    with pytest.raises(AIModelNotConfiguredError) as chat_error:
        runtime.get_chat_model()
    with pytest.raises(AIModelNotConfiguredError) as embeddings_error:
        runtime.get_embeddings()

    assert chat_error.value.code == ErrorCode.AI_NOT_CONFIGURED
    assert embeddings_error.value.code == ErrorCode.AI_NOT_CONFIGURED


def _runtime_with_embeddings(dimension: int, **settings) -> ModelRuntime:
    runtime = ModelRuntime(Settings(embeddings_model="embedding-model", **settings))
    runtime._embeddings = Mock(embed_query=Mock(return_value=[0.1] * dimension))
    return runtime


def test_embeddings_dimension_is_measured_from_the_model() -> None:
    runtime = _runtime_with_embeddings(384)

    assert runtime.get_embeddings_dimension() == 384


def test_an_empty_vector_is_rejected_and_not_cached() -> None:
    runtime = _runtime_with_embeddings(0)

    with pytest.raises(AIModelDimensionMismatchError, match="empty vector"):
        runtime.get_embeddings_dimension()

    runtime._embeddings.embed_query.return_value = [0.1] * 768
    assert runtime.get_embeddings_dimension() == 768


def test_embeddings_dimension_accepts_matching_configuration() -> None:
    runtime = _runtime_with_embeddings(384, embeddings_dimension=384)

    assert runtime.get_embeddings_dimension() == 384


def test_embeddings_dimension_rejects_mismatched_configuration() -> None:
    runtime = _runtime_with_embeddings(384, embeddings_dimension=768)

    with pytest.raises(AIModelDimensionMismatchError) as error:
        runtime.get_embeddings_dimension()

    assert error.value.code == ErrorCode.AI_MODEL_DIMENSION_MISMATCH
    assert "768" in error.value.message
    assert "384" in error.value.message


def test_openai_embeddings_send_raw_text(monkeypatch) -> None:
    init_embeddings = Mock(return_value=Mock())
    monkeypatch.setattr("app.ai.model_runtime.init_embeddings", init_embeddings)
    runtime = ModelRuntime(
        Settings(
            embeddings_model="embedding-model",
            embeddings_provider="openai",
            embeddings_base_url="http://127.0.0.1:8001/v1",
            embeddings_api_key=SecretStr("local"),
        )
    )

    runtime.get_embeddings()

    init_embeddings.assert_called_once_with(
        "embedding-model",
        provider="openai",
        base_url="http://127.0.0.1:8001/v1",
        api_key="local",
        check_embedding_ctx_length=False,
    )


def test_openai_embeddings_can_keep_tokenized_input(monkeypatch) -> None:
    init_embeddings = Mock(return_value=Mock())
    monkeypatch.setattr("app.ai.model_runtime.init_embeddings", init_embeddings)
    runtime = ModelRuntime(
        Settings(
            embeddings_model="embedding-model",
            embeddings_provider="openai",
            embeddings_check_ctx_length=True,
        )
    )

    runtime.get_embeddings()

    init_embeddings.assert_called_once_with(
        "embedding-model",
        provider="openai",
        check_embedding_ctx_length=True,
    )


def test_other_providers_do_not_receive_openai_options(monkeypatch) -> None:
    init_embeddings = Mock(return_value=Mock())
    monkeypatch.setattr("app.ai.model_runtime.init_embeddings", init_embeddings)
    runtime = ModelRuntime(
        Settings(embeddings_model="embedding-model", embeddings_provider="huggingface")
    )

    runtime.get_embeddings()

    init_embeddings.assert_called_once_with("embedding-model", provider="huggingface")


def test_embeddings_dimension_is_measured_once() -> None:
    runtime = _runtime_with_embeddings(384)

    assert runtime.get_embeddings_dimension() == 384
    assert runtime.get_embeddings_dimension() == 384
    runtime._embeddings.embed_query.assert_called_once_with("dimension probe")
