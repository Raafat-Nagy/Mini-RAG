from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict


class JobData(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    project_id: UUID
    kind: str
    status: Literal["queued", "running", "done", "failed"]
    # The tasks of the job in order, and the one that is running or runs next.
    steps: list[str]
    step: str
    # The options of each step, so a client can repeat the same request.
    params: dict[str, dict[str, object]]
    attempts: int
    # The result of each finished step, keyed by the step name.
    result: dict[str, object]
    error_code: str | None = None
    error_message: str | None = None
    created_at: datetime
    finished_at: datetime | None = None
