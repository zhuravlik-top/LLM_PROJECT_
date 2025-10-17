import asyncio
import logging
from contextlib import asynccontextmanager
from types import TracebackType
from typing import AsyncGenerator, Optional

import asyncpg
import sqlalchemy
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.engine import Engine

from src.settings.app_settings import settings
from sqlmodel import Session, create_engine

logger = logging.getLogger(__name__)

from src.infrastructure.db.schema_models import (
    DatabaseSchema,
    TableSchema,
    ColumnSchema,
)

class UnitOfWork:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory
        self.session: AsyncSession | None = None

    async def __aenter__(self) -> "UnitOfWork":
        self.session = self._session_factory()
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc_val: BaseException | None, exc_tb: TracebackType | None
    ) -> None:
        if self.session is not None:
            if exc_type is not None:
                await self.rollback()
            await self.session.close()

    async def commit(self) -> None:
        if self.session is not None:
            await self.session.commit()

    async def rollback(self) -> None:
        if self.session is not None:
            await self.session.rollback()


class DatabaseManager:
    def __init__(self) -> None:
        """Initialize async engine and session factory using app settings."""
        self.engine: AsyncEngine = _create_async_engine()
        self.session_factory: async_sessionmaker[AsyncSession] = async_sessionmaker(
            self.engine,
            class_=AsyncSession,
            expire_on_commit=False,
        )

    async def get_connector(self) -> asyncpg.Connection:
        """Create a new asyncpg connection using settings."""
        logger.info("Creating new asyncpg connection")
        try:
            return await asyncpg.connect(
                host=settings.DATABASE_HOST,
                port=settings.DATABASE_PORT,
                user=settings.DATABASE_USER,
                password=settings.DATABASE_PASSWORD,
                database=settings.DATABASE_NAME,
            )
        except Exception as exc:
            logger.exception("Failed to create asyncpg connection: %s", exc)
            raise

    @asynccontextmanager
    async def get_uow(self) -> AsyncGenerator[UnitOfWork, None]:
        async with UnitOfWork(self.session_factory) as uow:
            yield uow

    async def dispose(self) -> None:
        if self.engine:
            await self.engine.dispose()

    async def ping(self) -> bool:
        try:
            async with self.get_uow() as uow:
                await uow.session.execute(text("SELECT 1"))
                return True
        except (
            asyncpg.PostgresError,
            sqlalchemy.exc.SQLAlchemyError,
            asyncio.TimeoutError,
        ) as exc:
            logger.error("Database ping failed: %s", exc)
            return False

    async def ensure_tables_exist(self) -> None:
        """Ensure all SQLModel tables are created in the database."""
        from sqlmodel import SQLModel
        # Import all entities to register them with SQLModel
        import src.domain.entities.db
        
        logger.info("Ensuring database tables exist")
        try:
            async with self.engine.begin() as conn:
                await conn.run_sync(SQLModel.metadata.create_all)
            logger.info("Database tables verified/created successfully")
        except Exception as exc:
            logger.exception("Failed to create database tables: %s", exc)
            raise

    async def get_db_schema(self) -> DatabaseSchema:
        """Return a compact Pydantic schema with only tables and columns."""
        def _reflect_schema_compact(sync_conn) -> DatabaseSchema:
            inspector = sqlalchemy.inspect(sync_conn)
            tables: dict[str, TableSchema] = {}
            for table_name in inspector.get_table_names():
                columns_raw = inspector.get_columns(table_name)
                columns = [
                    ColumnSchema(
                        name=str(col.get("name")),
                        type=str(col.get("type")),
                        nullable=bool(col.get("nullable")),
                        default=(str(col.get("default")) if col.get("default") is not None else None),
                        primary_key=False,  # keep minimal; primary key info omitted for compactness
                    )
                    for col in columns_raw
                ]
                tables[table_name] = TableSchema(
                    columns=columns,
                    foreign_keys=[],
                    indexes=[],
                )
            return DatabaseSchema(tables=tables)

        async with self.engine.begin() as conn:
            return await conn.run_sync(_reflect_schema_compact)


def _create_async_engine() -> AsyncEngine:
    """Create and return AsyncEngine configured for asyncpg."""
    url = f"postgresql+asyncpg://{settings.DATABASE_USER}:{settings.DATABASE_PASSWORD}@{settings.DATABASE_HOST}:{settings.DATABASE_PORT}/{settings.DATABASE_NAME}"
    return create_async_engine(
        url,
        echo=settings.DATABASE_ECHO,
        pool_size=settings.DATABASE_POOL_SIZE,
        max_overflow=settings.DATABASE_MAX_OVERFLOW,
        pool_pre_ping=True,
    )

# Provide a module-level DatabaseManager instance for convenience where DI is not available.
db_manager = DatabaseManager()


