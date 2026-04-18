"""DuckDB service for local data processing without PostgreSQL."""

import logging
import os
import sqlite3
from pathlib import Path
from typing import Generator, List, Optional, Any

import pandas as pd

from src.utils.security import SecurityUtils

logger = logging.getLogger(__name__)


class DuckDBService:
    """Simple SQLite-based database service for local development."""

    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
        self.db_path = Path(os.environ.get("OMNIGUARD_DB_PATH", "./data/omniguard_local.db"))
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        # Use in-memory database by default for testing
        use_in_memory = os.environ.get("OMNIGUARD_USE_IN_MEMORY", "true").lower() == "true"

        if use_in_memory:
            self.conn = sqlite3.connect(":memory:")
            self.logger.info("Using in-memory SQLite database")
        else:
            self.conn = sqlite3.connect(str(self.db_path))
            self.logger.info(f"Using SQLite database at {self.db_path}")

        self._create_tables()

    def _create_tables(self) -> None:
        """Create system tables."""
        cursor = self.conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS omniguard_tables (
                name TEXT PRIMARY KEY,
                created_at TEXT,
                row_count INTEGER
            )
        """)
        self.conn.commit()

    def _validate_name(self, name: str) -> bool:
        """Validate table/column name for SQL injection prevention."""
        return SecurityUtils.is_valid_table_name(name)

    def execute_query(self, query: str, params: Optional[dict] = None) -> List[tuple]:
        """Execute a SQL query and return results."""
        # Only validate table/column names in the query (not the whole query)
        # Use regex to extract table names for validation
        import re
        table_names = re.findall(r'FROM\s+(\w+)|INTO\s+(\w+)|TABLE\s+(\w+)', query, re.IGNORECASE)
        for table in table_names:
            table_name = table[0] or table[1] or table[2]
            if table_name and not self._validate_name(table_name):
                raise ValueError(f"Invalid table name: {table_name}")

        cursor = self.conn.cursor()
        try:
            if params:
                cursor.execute(query, params)
            else:
                cursor.execute(query)

            # For SELECT queries, return results
            if query.strip().upper().startswith("SELECT"):
                return cursor.fetchall()
            else:
                # For other queries, return affected row count
                self.conn.commit()
                return [{"rowcount": cursor.rowcount}]
        except Exception as e:
            self.logger.error(f"SQL execution error: {e}")
            raise

    def execute_script(self, script: str) -> dict:
        """Execute a SQL script with change tracking."""
        statements = self._split_sql_statements(script)
        results = []
        change_tracking = {
            "nulls_filled": 0,
            "duplicates_removed": 0,
            "type_changes": [],
            "rows_deleted": 0,
            "rows_inserted": 0,
            "rows_updated": 0,
        }

        cursor = self.conn.cursor()
        try:
            for statement in statements:
                if statement.strip():
                    cursor.execute(statement)
                    results.append({
                        "statement": statement[:100] + "..." if len(statement) > 100 else statement,
                        "rowcount": cursor.rowcount
                    })
                    # Track changes
                    stmt_upper = statement.strip().upper()
                    if "COALESCE" in stmt_upper:
                        change_tracking["nulls_filled"] += 1
                    if "DISTINCT" in stmt_upper and "SELECT" in stmt_upper:
                        change_tracking["duplicates_removed"] += 1
                    if "UPDATE" in stmt_upper:
                        change_tracking["rows_updated"] += cursor.rowcount
                    if "DELETE" in stmt_upper:
                        change_tracking["rows_deleted"] += cursor.rowcount
                    if "INSERT" in stmt_upper:
                        change_tracking["rows_inserted"] += cursor.rowcount
            self.conn.commit()

            return {
                "success": True,
                "results": results,
                "statements_executed": len(statements),
                "change_tracking": change_tracking
            }
        except Exception as e:
            self.logger.error(f"SQL script execution error: {e}")
            self.conn.rollback()
            return {
                "success": False,
                "error": str(e),
                "results": results,
                "statements_executed": len(results),
                "change_tracking": change_tracking
            }

    def _split_sql_statements(self, script: str) -> List[str]:
        """Split SQL script into individual statements."""
        statements = [stmt.strip() for stmt in script.split(';') if stmt.strip()]
        return statements

    def table_exists(self, table_name: str) -> bool:
        """Check if a table exists in the database."""
        query = """
        SELECT name FROM sqlite_master
        WHERE type='table' AND name=?
        """
        result = self.execute_query(query, (table_name,))
        return len(result) > 0

    def get_table_columns(self, table_name: str) -> List[dict]:
        """Get column information for a table."""
        query = f"PRAGMA table_info({table_name})"
        result = self.execute_query(query)

        # Handle both tuple and dict results
        if not result:
            return []

        # If first element is a dict, return as-is
        if isinstance(result[0], dict):
            return [
                {
                    "name": row.get("name", ""),
                    "data_type": row.get("data_type", ""),
                    "is_nullable": row.get("is_nullable", True),
                    "default_value": row.get("default_value")
                }
                for row in result
            ]

        # Otherwise assume tuple format (column_id, name, type, notnull, default_value, pk)
        return [
            {
                "name": row[1] if len(row) > 1 else "",
                "data_type": row[2] if len(row) > 2 else "",
                "is_nullable": row[3] != 1 if len(row) > 3 else True,
                "default_value": row[4] if len(row) > 4 else None
            }
            for row in result
        ]

    def create_table_from_df(self, table_name: str, df: pd.DataFrame) -> bool:
        """Create a table from a pandas DataFrame."""
        if not self._validate_name(table_name):
            raise ValueError(f"Invalid table name: {table_name}")

        try:
            # Create table with appropriate column types
            columns_sql = []
            for col in df.columns:
                if not self._validate_name(col):
                    raise ValueError(f"Invalid column name: {col}")

                # Determine SQL type based on pandas dtype
                dtype = str(df[col].dtype)
                if 'int' in dtype:
                    sql_type = "INTEGER"
                elif 'float' in dtype:
                    sql_type = "REAL"
                elif 'bool' in dtype:
                    sql_type = "BOOLEAN"
                elif 'datetime' in dtype:
                    sql_type = "TEXT"
                else:
                    sql_type = "TEXT"

                columns_sql.append(f'"{col}" {sql_type}')

            columns_sql_str = ", ".join(columns_sql)

            # Drop table if exists
            drop_sql = f"DROP TABLE IF EXISTS {table_name}"
            self.execute_query(drop_sql)

            # Create table
            create_sql = f"CREATE TABLE {table_name} ({columns_sql_str})"
            self.execute_query(create_sql)

            # Insert data
            for _, row in df.iterrows():
                # Convert row to tuple for parameterized query
                values = []
                for val in row:
                    if pd.isna(val):
                        values.append(None)
                    elif isinstance(val, (bool, int, float)):
                        values.append(val)
                    else:
                        values.append(str(val))

                placeholders = ", ".join(["?" for _ in values])
                insert_sql = f"INSERT INTO {table_name} VALUES ({placeholders})"
                self.execute_query(insert_sql, values)

            self.conn.commit()
            self._update_table_count(table_name, len(df))
            return True
        except Exception as e:
            self.logger.error(f"Failed to create table from DataFrame: {e}")
            return False

    def _update_table_count(self, table_name: str, row_count: int) -> None:
        """Update the table count in the metadata table."""
        cursor = self.conn.cursor()
        cursor.execute("""
            INSERT OR REPLACE INTO omniguard_tables (name, created_at, row_count)
            VALUES (?, datetime('now'), ?)
        """, (table_name, row_count))
        self.conn.commit()

    def get_table_count(self, table_name: str) -> int:
        """Get the row count of a table."""
        try:
            query = f"SELECT COUNT(*) FROM {table_name}"
            result = self.execute_query(query)
            return result[0][0] if result else 0
        except Exception:
            return 0

    def close(self) -> None:
        """Close the database connection."""
        if self.conn:
            self.conn.close()


# Global instance
_duckdb_service: Optional[DuckDBService] = None


def get_duckdb_service() -> DuckDBService:
    """Get or create DuckDB service instance."""
    global _duckdb_service
    if _duckdb_service is None:
        _duckdb_service = DuckDBService()
    return _duckdb_service
