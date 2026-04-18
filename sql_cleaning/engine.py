"""
SQL Engine for OmniGuard Fraud Detection System.

Provides a connection-agnostic SQL execution engine that works with both
PostgreSQL and DuckDB (for local/development use).
"""

from __future__ import annotations

import os
import logging
from contextlib import contextmanager
from typing import Optional, Any, Dict, List, Union
from dataclasses import dataclass
from pathlib import Path

import duckdb
import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

logger = logging.getLogger(__name__)


@dataclass
class SQLEngineConfig:
    """Configuration for SQL engine connection."""

    db_type: str = "duckdb"  # duckdb, postgres
    database: str = "fraud_detection.db"
    host: str = "localhost"
    port: int = 5432
    user: str = "postgres"
    password: str = ""
    timeout: int = 300  # seconds
    max_connections: int = 10


class SQLEngine:
    """
    SQL execution engine supporting DuckDB (local) and PostgreSQL (production).

    Provides a unified interface for executing SQL queries with proper
    error handling, resource management, and performance optimization.
    """

    def __init__(self, config: Optional[SQLEngineConfig] = None):
        """Initialize the SQL engine with the given configuration."""
        self.config = config or SQLEngineConfig()
        self._engine: Optional[Engine] = None
        self._duckdb_conn: Optional[duckdb.DuckDBPyConnection] = None
        self._connected = False

    def connect(self) -> None:
        """Establish connection to the database."""
        if self.config.db_type == "duckdb":
            db_path = Path(self.config.database)
            db_path.parent.mkdir(parents=True, exist_ok=True)
            self._duckdb_conn = duckdb.connect(self.config.database)
            # Enable parallel execution
            self._duckdb_conn.execute("SET threads TO 4")
            self._duckdb_conn.execute("SET memory_limit = '4GB'")
            self._connected = True
            logger.info("Connected to DuckDB database")

        elif self.config.db_type == "postgres":
            conn_str = (
                f"postgresql://{self.config.user}:{self.config.password}"
                f"@{self.config.host}:{self.config.port}/{self.config.database}"
            )
            self._engine = create_engine(
                conn_str,
                pool_size=self.config.max_connections,
                pool_pre_ping=True,
                pool_recycle=3600,
            )
            # Test connection
            with self._engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            self._connected = True
            logger.info("Connected to PostgreSQL database")

        else:
            raise ValueError(f"Unsupported db_type: {self.config.db_type}")

    def disconnect(self) -> None:
        """Close database connection."""
        if self._engine is not None:
            self._engine.dispose()
            self._engine = None

        if self._duckdb_conn is not None:
            self._duckdb_conn.close()
            self._duckdb_conn = None

        self._connected = False
        logger.info("Disconnected from database")

    def execute(self, query: str, params: Optional[Dict[str, Any]] = None) -> Any:
        """
        Execute a SQL query and return results.

        Args:
            query: SQL query to execute
            params: Dictionary of query parameters for parameterized queries

        Returns:
            Query results (fetchall() result for SELECT, None otherwise)
        """
        if not self._connected:
            self.connect()

        try:
            if self.config.db_type == "duckdb":
                if params:
                    # Parameterize for DuckDB
                    for key, value in params.items():
                        query = query.replace(f":{key}", f"'{value}'" if isinstance(value, str) else str(value))
                result = self._duckdb_conn.execute(query).fetchdf()
                return result
            else:
                with self._engine.connect() as conn:
                    result = conn.execute(text(query), params or {})
                    if query.strip().upper().startswith("SELECT"):
                        return result.fetchall()
                    conn.commit()
                    return None
        except (SQLAlchemyError, duckdb.Error) as e:
            logger.error(f"SQL execution error: {e}")
            raise

    def execute_script(self, script: str) -> List[Any]:
        """Execute multiple SQL statements from a script."""
        if not self._connected:
            self.connect()

        results = []
        statements = [s.strip() for s in script.split(";") if s.strip()]

        for statement in statements:
            try:
                if self.config.db_type == "duckdb":
                    result = self._duckdb_conn.execute(statement).fetchdf()
                    results.append(result)
                else:
                    with self._engine.connect() as conn:
                        conn.execute(text(statement))
                        conn.commit()
                        results.append(None)
            except Exception as e:
                logger.error(f"Error executing statement: {statement[:50]}... - {e}")
                raise

        return results

    @contextmanager
    def transaction(self):
        """Context manager for transactions."""
        if not self._connected:
            self.connect()

        if self.config.db_type == "postgres":
            with self._engine.connect() as conn:
                with conn.begin():
                    try:
                        yield conn
                        conn.commit()
                    except Exception:
                        conn.rollback()
                        raise
        else:
            # DuckDB auto-commits by default
            try:
                yield self._duckdb_conn
            except Exception:
                raise

    def table_exists(self, table_name: str) -> bool:
        """Check if a table exists in the database."""
        if self.config.db_type == "duckdb":
            query = f"SELECT COUNT(*) FROM information_schema.tables WHERE table_name = '{table_name}'"
            result = self.execute(query)
            return result.iloc[0, 0] > 0
        else:
            query = """
                SELECT EXISTS (
                    SELECT 1 FROM information_schema.tables
                    WHERE table_name = :table_name
                )
            """
            result = self.execute(query, {"table_name": table_name})
            return bool(result[0][0])

    def get_table_schema(self, table_name: str) -> pd.DataFrame:
        """Get the schema of a table as a DataFrame."""
        if self.config.db_type == "duckdb":
            query = f"DESCRIBE {table_name}"
            return self.execute(query)
        else:
            query = """
                SELECT column_name, data_type, is_nullable
                FROM information_schema.columns
                WHERE table_name = :table_name
            """
            result = self.execute(query, {"table_name": table_name})
            return pd.DataFrame(result, columns=["column_name", "data_type", "is_nullable"])

    def load_dataframe(self, table_name: str, df: pd.DataFrame, if_exists: str = "fail") -> None:
        """Load a pandas DataFrame into a database table."""
        if not self._connected:
            self.connect()

        if self.config.db_type == "duckdb":
            self._duckdb_conn.register(table_name, df)
            if if_exists == "replace":
                self.execute(f"DROP TABLE IF EXISTS {table_name}")
            self.execute(f"CREATE TABLE {table_name} AS SELECT * FROM {table_name}")
            self._duckdb_conn.unregister(table_name)
        else:
            df.to_sql(table_name, self._engine, if_exists=if_exists, index=False)

    def save_dataframe(self, query: str, output_path: str, format: str = "csv") -> None:
        """Execute a query and save results to a file."""
        df = self.execute(query)
        if format == "csv":
            df.to_csv(output_path, index=False)
        elif format == "parquet":
            df.to_parquet(output_path, index=False)
        elif format == "json":
            df.to_json(output_path, orient="records")
        else:
            raise ValueError(f"Unsupported format: {format}")

    def __enter__(self):
        """Context manager entry."""
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.disconnect()
        return False


class QueryBuilder:
    """SQL query builder with fraud-detection specific helpers."""

    def __init__(self, engine: SQLEngine):
        """Initialize with an SQL engine."""
        self.engine = engine
        self._tables: List[str] = []
        self._columns: List[str] = ["*"]
        self._where_clauses: List[str] = []
        self._group_by: List[str] = []
        self._order_by: List[str] = []
        self._limit: Optional[int] = None

    def from_table(self, table: str) -> QueryBuilder:
        """Set the source table."""
        self._tables = [table]
        return self

    def select(self, *columns: str) -> QueryBuilder:
        """Set columns to select."""
        self._columns = list(columns) if columns else ["*"]
        return self

    def where(self, condition: str) -> QueryBuilder:
        """Add a WHERE clause condition."""
        self._where_clauses.append(condition)
        return self

    def where_in(self, column: str, values: List[Any]) -> QueryBuilder:
        """Add WHERE column IN (values) clause."""
        formatted_values = ", ".join(f"'{v}'" if isinstance(v, str) else str(v) for v in values)
        self._where_clauses.append(f"{column} IN ({formatted_values})")
        return self

    def group_by(self, *columns: str) -> QueryBuilder:
        """Add GROUP BY clause."""
        self._group_by = list(columns)
        return self

    def order_by(self, *columns: str) -> QueryBuilder:
        """Add ORDER BY clause."""
        self._order_by = list(columns)
        return self

    def limit(self, n: int) -> QueryBuilder:
        """Set LIMIT."""
        self._limit = n
        return self

    def build(self) -> str:
        """Build the final SQL query."""
        columns = ", ".join(self._columns)
        table = ", ".join(self._tables)

        query = f"SELECT {columns} FROM {table}"

        if self._where_clauses:
            query += f" WHERE {' AND '.join(self._where_clauses)}"

        if self._group_by:
            query += f" GROUP BY {', '.join(self._group_by)}"

        if self._order_by:
            query += f" ORDER BY {', '.join(self._order_by)}"

        if self._limit:
            query += f" LIMIT {self._limit}"

        return query

    def execute(self) -> pd.DataFrame:
        """Execute the built query and return results."""
        query = self.build()
        return self.engine.execute(query)
