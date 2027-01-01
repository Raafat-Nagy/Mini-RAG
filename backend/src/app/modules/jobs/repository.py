from datetime import datetime
from typing import Any
from uuid import UUID

from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.jobs.models import ACTIVE_JOB, Job


class JobRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create_if_idle(
        self, *, project_id: UUID, kind: str, steps: list[str], params: dict[str, Any]
    ) -> Job | None:
        """Insert a job, or return None when the project has an unfinished one."""
        return await self._session.scalar(
            insert(Job)
            .values(
                project_id=project_id,
                kind=kind,
                steps=steps,
                step=steps[0],
                params=params,
                result={},
            )
            .on_conflict_do_nothing(
                index_elements=[Job.project_id], index_where=ACTIVE_JOB
            )
            .returning(Job)
        )

    async def get_active(self, project_id: UUID) -> Job | None:
        return await self._session.scalar(
            select(Job).where(Job.project_id == project_id, ACTIVE_JOB)
        )

    async def get_latest(self, project_id: UUID) -> Job | None:
        return await self._session.scalar(
            select(Job)
            .where(Job.project_id == project_id)
            .order_by(Job.created_at.desc())
            .limit(1)
        )

    async def get(self, job_id: UUID, *, for_update: bool = False) -> Job | None:
        stmt = select(Job).where(Job.id == job_id)
        if for_update:
            stmt = stmt.with_for_update()
        return await self._session.scalar(stmt)

    async def delete_finished_before(self, cutoff: datetime) -> int:
        """Delete done and failed jobs that ended before the cutoff."""
        deleted = await self._session.scalars(
            delete(Job).where(Job.finished_at < cutoff).returning(Job.id)
        )
        return len(deleted.all())

    async def commit(self) -> None:
        await self._session.commit()
