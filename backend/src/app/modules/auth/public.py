"""The authenticated identity passed to callers, never the password-bearing User."""

from app.modules.auth.exceptions import UnauthorizedError
from app.modules.auth.schemas import UserData

__all__ = ["UnauthorizedError", "UserData"]
