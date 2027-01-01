from contextvars import Context
from unittest.mock import Mock

import langsmith
import pytest
from langchain_core.runnables import RunnableLambda
from langsmith.utils import get_env_var, get_tracer_project, tracing_is_enabled

from app.config.settings import Settings
from app.observability.tracing import CLOSE_TIMEOUT_SECONDS, tracing


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Mock:
    client = Mock()
    monkeypatch.setattr(langsmith, "Client", Mock(return_value=client))
    return client


def test_without_a_key_nothing_is_sent_whatever_the_machine_says(
    client: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING", "true")

    with tracing(Settings(langsmith_api_key=" ")):
        assert not tracing_is_enabled()

    langsmith.Client.assert_not_called()  # type: ignore[attr-defined]


def test_a_key_turns_tracing_on_until_the_api_stops(client: Mock) -> None:
    settings = Settings(
        langsmith_api_key="ls-key", langsmith_endpoint="https://eu.example"
    )

    with tracing(settings):
        assert tracing_is_enabled()

    langsmith.Client.assert_called_once_with(  # type: ignore[attr-defined]
        api_url="https://eu.example", api_key="ls-key"
    )
    assert not tracing_is_enabled()
    # The last traces are still waiting when the API stops.
    client.close.assert_called_once_with(timeout=CLOSE_TIMEOUT_SECONDS)


def test_a_request_sends_its_trace_to_the_project_of_the_settings(
    client: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Restored after the test, together with what LangSmith remembers of it.
    monkeypatch.setenv("LANGSMITH_PROJECT", "other")
    get_env_var.cache_clear()
    get_tracer_project.cache_clear()
    settings = Settings(langsmith_api_key="ls-key", langsmith_project="my-project")

    with tracing(settings):
        # A request does not run in the context of the startup.
        Context().run(RunnableLambda(str).invoke, 1)

    assert client.create_run.call_args.kwargs["session_name"] == "my-project"
    get_env_var.cache_clear()
    get_tracer_project.cache_clear()


def test_the_key_stays_secret() -> None:
    assert "ls-key" not in repr(Settings(langsmith_api_key="ls-key"))
