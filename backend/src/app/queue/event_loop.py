"""Run async code inside synchronous Celery tasks."""

import asyncio
from collections.abc import Coroutine
from functools import lru_cache
from typing import Any


@lru_cache(maxsize=1)
def _runner() -> asyncio.Runner:
    """One loop per worker process, created on the first task.

    Database connections belong to the loop that opened them, so a new loop per task
    would break the pool. Creating it lazily also keeps it out of the parent process,
    whose connections the forked children must not share.
    """
    return asyncio.Runner()


def run_async[T](coroutine: Coroutine[Any, Any, T]) -> T:
    return _runner().run(coroutine)
