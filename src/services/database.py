"""Database service for PostgreSQL connection and utilities."""

import logging
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Generator, Optional

import pandas as pd
from sqlalchemy import create_engine, text, exc
from sqlalchemy.orm import sessionmaker, Session

from src.config import config
from src.utils.security import SecurityUtils

logger = logging.getLogger(__name__)


class DatabaseService:
    """Service for PostgreSQL database connections and operations."""

    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
        self.engine = None
        self.SessionLocal = None
        self._initialize_connection()

    def _initialize_connection(self) -> None:
        """Initialize database connection."""
        try:
            # Override password from environment variable if available
            db_password = os.environ.get("OMNIGUARD_DB_PASSWORD", config.DATABASE_PASSWORD)
            database_url = config.DATABASE_URL.replace(
                f":{config.DATABASE_PASSWORD}@",
                f":{db_password}@" if db_password else "@"
            )

            self.engine = create_engine(
                database_url,
                pool_pre_ping=True,
                pool_recycle=300,
                echo=config.LOG_LEVEL == "DEBUG"
            )
            self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
            self.logger.info("Database connection initialized successfully")
        except Exception as e:
            self.logger.error(f"Failed to initialize database connection: {e}")
            raise

    @contextmanager
    def get_db_session(self) -> Generator[Session, None, None]:
        """Get a database session with automatic cleanup."""
        if self.SessionLocal is None:
            self._initialize_connection()

        session = self.SessionLocal()
        try:
            yield session
        except Exception as e:
            self.logger.error(f"Database session error: {e}")
            session.rollback()
            raise
        finally:
            session.close()

    def execute_query(self, query: str, params: Optional[dict] = None) -> list:
        """Execute a SQL query and return results."""
        with self.get_db_session() as session:
            try:
                result = session.execute(text(query), params or {})
                session.commit()

                # For SELECT queries, return results
                if query.strip().upper().startswith("SELECT"):
                    return result.fetchall()
                else:
                    # For other queries, return row count
                    return [{"rowcount": result.rowcount}]
            except exc.SQLAlchemyError as e:
                self.logger.error(f"SQL execution error: {e}")
                session.rollback()
                raise

    def execute_script(self, script: str) -> dict:
        """Execute a SQL script (multiple statements) and return results with change tracking."""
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

        with self.get_db_session() as session:
            try:
                for statement in statements:
                    if statement.strip():
                        result = session.execute(text(statement))
                        session.commit()

                        # Collect results for SELECT statements
                        if statement.strip().upper().startswith("SELECT"):
                            results.append({
                                "statement": statement[:100] + "..." if len(statement) > 100 else statement,
                                "data": result.fetchall(),
                                "rowcount": result.rowcount
                            })
                        else:
                            results.append({
                                "statement": statement[:100] + "..." if len(statement) > 100 else statement,
                                "rowcount": result.rowcount
                            })

                        # Track changes for certain statement types
                        stmt_upper = statement.strip().upper()
                        if "COALESCE" in stmt_upper:
                            change_tracking["nulls_filled"] += 1
                        if "DISTINCT" in stmt_upper and "SELECT" in stmt_upper:
                            change_tracking["duplicates_removed"] += 1
                        if "UPDATE" in stmt_upper:
                            change_tracking["rows_updated"] += result.rowcount
                        if "DELETE" in stmt_upper:
                            change_tracking["rows_deleted"] += result.rowcount
                        if "INSERT" in stmt_upper:
                            change_tracking["rows_inserted"] += result.rowcount

                return {
                    "success": True,
                    "results": results,
                    "statements_executed": len(statements),
                    "change_tracking": change_tracking
                }
            except exc.SQLAlchemyError as e:
                self.logger.error(f"SQL script execution error: {e}")
                session.rollback()
                return {
                    "success": False,
                    "error": str(e),
                    "results": results,
                    "statements_executed": len(results),
                    "change_tracking": change_tracking
                }

    def _split_sql_statements(self, script: str) -> list:
        """Split SQL script into individual statements."""
        # Simple split by semicolon, but this could be enhanced for robustness
        statements = [stmt.strip() for stmt in script.split(';') if stmt.strip()]
        return statements

    def table_exists(self, table_name: str) -> bool:
        """Check if a table exists in the database."""
        query = """
        SELECT EXISTS (
            SELECT FROM information_schema.tables
            WHERE table_schema = 'public'
            AND table_name = :table_name
        );
        """
        result = self.execute_query(query, {"table_name": table_name})
        return result[0][0] if result else False

    def get_table_columns(self, table_name: str) -> list:
        """Get column information for a table."""
        query = """
        SELECT column_name, data_type, is_nullable, column_default
        FROM information_schema.columns
        WHERE table_schema = 'public'
        AND table_name = :table_name
        ORDER BY ordinal_position;
        """
        result = self.execute_query(query, {"table_name": table_name})
        return [
            {
                "name": row[0],
                "data_type": row[1],
                "is_nullable": row[2] == "YES",
                "default_value": row[3]
            }
            for row in result
        ]

    def create_table_from_csv(self, table_name: str, csv_path: Path) -> bool:
        """Create a table from a CSV file using PostgreSQL COPY command."""
        try:
            # Validate table name for SQL injection prevention
            if not SecurityUtils.is_valid_table_name(table_name):
                raise ValueError(f"Invalid table name: {table_name}")

            # Create table structure based on CSV header (simplified)
            # In a real implementation, you'd analyze the CSV first
            with self.get_db_session() as session:
                # Create a temporary table for loading
                create_table_sql = f"""
                CREATE TABLE IF NOT EXISTS {table_name} (
                    -- Columns will be added dynamically based on CSV analysis
                    id SERIAL PRIMARY KEY
                );
                """
                session.execute(text(create_table_sql))
                session.commit()

                # Use COPY to load data (this is simplified)
                # In practice, you'd need to analyze CSV structure first
                copy_sql = f"""
                COPY {table_name} FROM '{csv_path.absolute()}'
                WITH CSV HEADER ENCODING 'UTF8';
                """
                session.execute(text(copy_sql))
                session.commit()

                return True
        except Exception as e:
            self.logger.error(f"Failed to create table from CSV: {e}")
            return False

    def create_table_from_df(self, table_name: str, df: pd.DataFrame) -> bool:
        """Create a table from a pandas DataFrame."""
        try:
            # Validate table name for SQL injection prevention
            if not SecurityUtils.is_valid_table_name(table_name):
                raise ValueError(f"Invalid table name: {table_name}")

            with self.get_db_session() as session:
                # Drop table if it exists
                drop_table_sql = f"DROP TABLE IF EXISTS {table_name};"
                session.execute(text(drop_table_sql))

                # Create table with appropriate column types
                columns_sql = []
                for col in df.columns:
                    # Validate column name for SQL injection prevention
                    if not SecurityUtils.is_valid_column_name(col):
                        raise ValueError(f"Invalid column name: {col}")

                    # Determine SQL type based on pandas dtype
                    dtype = str(df[col].dtype)
                    if 'int' in dtype:
                        sql_type = "INTEGER"
                    elif 'float' in dtype:
                        sql_type = "DOUBLE PRECISION"
                    elif 'bool' in dtype:
                        sql_type = "BOOLEAN"
                    elif 'datetime' in dtype:
                        sql_type = "TIMESTAMP"
                    else:
                        # Default to text for strings and other types
                        sql_type = "TEXT"

                    columns_sql.append(f'"{col}" {sql_type}')

                create_table_sql = f"""
                CREATE TABLE {table_name} (
                    {', '.join(columns_sql)}
                );
                """
                session.execute(text(create_table_sql))

                # Insert data using pandas to_sql method (requires SQLAlchemy)
                # For simplicity, we'll use iterative insertion (not optimal for large datasets)
                # In production, you'd want to use more efficient bulk insertion
                df.to_sql(table_name, session.bind, if_exists='append', index=False, method='multi')

                session.commit()
                return True
        except Exception as e:
            self.logger.error(f"Failed to create table from DataFrame: {e}")
            return False