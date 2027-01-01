from typing import Annotated

from fastapi import Depends

from app.api.deps import DbSessionDep, SettingsDep
from app.modules.documents.public import project_file_cleanup
from app.modules.projects.repository import ProjectRepository
from app.modules.projects.service import ProjectService
from app.modules.rag.public import VectorCleanup


def get_project_service(session: DbSessionDep, settings: SettingsDep) -> ProjectService:
    return ProjectService(
        ProjectRepository(session),
        stage_files=project_file_cleanup(session, settings.upload_dir),
        delete_vectors=VectorCleanup(session, settings).delete_project,
    )


ProjectServiceDep = Annotated[ProjectService, Depends(get_project_service)]
