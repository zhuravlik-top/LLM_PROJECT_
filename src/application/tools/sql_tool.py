import json
import logging
from typing import Any, Dict, List, Type

from langchain.tools import BaseTool
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from src.infrastructure.db.postgres_utils import db_manager


logger = logging.getLogger(__name__)


class SQLQueryInput(BaseModel):
    """Input schema for SQL query tool."""

    query: str = Field(
        min_length=1,
        description=(
            "SQL SELECT query to execute on the database. Only SELECT queries are allowed for security reasons. "
            "Example: 'SELECT * FROM jobposting WHERE location_country = \"Germany\" LIMIT 10'"
        ),
    )


class SQLTool(BaseTool):
    """Tool for executing SQL queries on the database using SQLAlchemy."""

    name: str = "sql_tool"
    description: str = (
        "Execute SQL SELECT queries on the database. Only SELECT queries are allowed for security reasons. "
        "Returns results in JSON format."
    )
    args_schema: Type[BaseModel] = SQLQueryInput

    async def _arun(self, query: str, **kwargs) -> str:
        """Execute SQL SELECT query on the database."""
        try:
            logger.info("SQL tool called with query: %s", query)
            logger.info("SQL tool execution started")

            query = query.replace('"', "'")
            
            # Validate that only SELECT queries are allowed
            query_upper = query.strip().upper()
            if not query_upper.startswith('SELECT'):
                error_msg = "Only SELECT queries are allowed for security reasons"
                logger.warning("Non-SELECT query attempted: %s", query)
                raise ValueError(error_msg)
            
            async with db_manager.get_uow() as uow:
                # Execute the SQL query using SQLAlchemy text()
                result = await uow.session.execute(text(query))
                
                # Fetch all results for SELECT queries
                rows = result.fetchall()
                
                # Convert rows to list of dictionaries
                if rows:
                    columns = result.keys()
                    results = [dict(zip(columns, row)) for row in rows]
                else:
                    results = []
                
                result_json = json.dumps(results, ensure_ascii=False, default=str)
                logger.info("SQL query returned %d rows", len(results))
                logger.info("SQL tool execution completed successfully")
                return result_json
                    
        except ValueError as exc:
            # Re-raise ValueError directly for validation errors
            # raise exc
            return "SQL query failed: " + str(exc)
        except SQLAlchemyError as exc:
            logger.exception("SQL query failed with SQLAlchemy error: %s", exc)
            error_msg = f"SQL query failed: {str(exc)}"
            # raise RuntimeError(error_msg) from exc
            return error_msg
        except Exception as exc:
            logger.exception("SQL tool failed with unexpected error: %s", exc)
            # raise RuntimeError(f"SQL tool failed: {exc}") from exc
            return f"SQL tool failed: {exc}"

    def _run(self, query: str, **kwargs) -> str:  # pragma: no cover - sync path unused
        """Synchronous version - not implemented as we use async."""
        raise NotImplementedError("Use async version of the tool")
