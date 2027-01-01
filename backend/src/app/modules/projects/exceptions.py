from app.exceptions.common import AppError, ErrorCode


class ProjectAlreadyExistsError(AppError):
    code = ErrorCode.PROJECT_ALREADY_EXISTS
    default_message = "A project with this name already exists for this user."


class ProjectNotFoundError(AppError):
    code = ErrorCode.NOT_FOUND
    default_message = "Project not found."
