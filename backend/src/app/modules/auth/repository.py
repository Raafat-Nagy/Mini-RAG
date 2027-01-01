from uuid import UUID

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import load_only

from app.modules.auth.models import User


class DuplicateEmailError(Exception):
    """Raised when a user with the same email already exists."""


class UserRepository:
    """Database queries and persistence operations for users."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get_by_email(self, email: str) -> User | None:
        return await self.session.scalar(select(User).where(User.email == email))

    async def get_by_id(self, user_id: UUID) -> User | None:
        return await self.session.scalar(
            select(User)
            .options(load_only(User.id, User.email, User.created_at))
            .where(User.id == user_id)
        )

    async def create(self, user: User) -> User:
        self.session.add(user)
        try:
            await self.session.flush()
        except IntegrityError as exc:
            raise DuplicateEmailError from exc

        await self.session.refresh(user)
        return user
