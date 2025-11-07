from typing import Any
import logging

from fastapi import FastAPI
from contextlib import asynccontextmanager

from src.settings.app_settings import get_settings
from src.api.routers.query import router as query_router
from src.api.routers.chat import router as chat_router
from src.infrastructure.db.postgres_utils import DatabaseManager


def _configure_logging() -> None:
    level = getattr(logging, get_settings().LOG_LEVEL.upper(), logging.INFO)
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(level=level)
    else:
        root_logger.setLevel(level)


_configure_logging()

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.db = DatabaseManager()
    # Ensure database tables exist at startup
    await app.state.db.ensure_tables_exist()
    yield
    await app.state.db.dispose()

app: FastAPI = FastAPI(
    debug=get_settings().DEBUG,
    title=get_settings().APP_NAME,
    version=get_settings().VERSION,
    openapi_url="/api/openapi.json",
    docs_url="/api",
    redoc_url=None,
    lifespan=lifespan,
)


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {"status": "ok", "version": get_settings().VERSION}


app.include_router(query_router, prefix="/api")
app.include_router(chat_router, prefix="/api")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)


