"""Send the steps of each answer to LangSmith, when it has a key."""

import os
from collections.abc import Iterator
from contextlib import contextmanager

import langsmith

from app.config.settings import Settings

CLOSE_TIMEOUT_SECONDS = 5


@contextmanager
def tracing(settings: Settings) -> Iterator[None]:
    """LangChain and LangGraph report to LangSmith by themselves while this is open."""
    if settings.langsmith_api_key is None:
        # Said explicitly: a LANGSMITH_TRACING variable on the machine would
        # otherwise send the users' text.
        langsmith.configure(enabled=False)
        yield
        return

    client = langsmith.Client(
        api_url=settings.langsmith_endpoint,
        api_key=settings.langsmith_api_key.get_secret_value(),
    )
    # LangChain reads a project set in code from the context, which the requests do not
    # share with the startup, so it goes through the environment.
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    langsmith.configure(client=client, enabled=True)
    try:
        yield
    finally:
        langsmith.configure(client=None, enabled=False)
        # Traces are sent in the background; the last ones may still be waiting.
        client.close(timeout=CLOSE_TIMEOUT_SECONDS)
