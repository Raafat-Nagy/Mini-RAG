import uvicorn

from app.config.settings import get_settings
from app.observability.logs import LOG_CONFIG

if __name__ == "__main__":
    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=settings.debug,
        log_config=LOG_CONFIG,
        # RequestLogMiddleware writes this line, with the id and the time.
        access_log=False,
    )
