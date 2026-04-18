"""SQL Executor with safe execution, transaction rollback, and timeout support."""

import logging
import time
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import create_engine, text, inspect, Integer, String, Float, Boolean, DateTime
from sqlalchemy.exc import SQLAlchemyError, TimeoutError as SQLAlchemyTimeoutError
from sqlalchemy.pool import StaticPool

from src.config import config

logger = logging.getLogger(__name__)


class SQLExecutionError(Exception):
    """Custom exception for SQL execution errors."""
    pass


class SQLTimeoutError(Exception):
    """Custom exception for SQL timeout errors."""
    pass


class SQLExecutor:
    """Execute SQL scripts safely with transaction rollback and timeout support."""

    def __init__(self, database_url: Optional[str] = None, timeout: Optional[int] = None):
        """
        Initialize the SQL executor.

        Args:
            database_url: Database connection URL (uses config if not provided)
            timeout: Query timeout in seconds (uses config if not provided)
        """
        self.database_url = database_url or config.DATABASE_URL
        self.timeout = timeout or config.SQL_EXECUTION_TIMEOUT

        # Create engine with appropriate settings
        self.engine = create_engine(
            self.database_url,
            poolclass=StaticPool,
            echo=False,
            pool_pre_ping=True
        )

        self.logger = logging.getLogger(self.__class__.__name__)
        self.last_query_time: Optional[float] = None

    @contextmanager
    def get_connection(self):
        """Get a database connection with automatic cleanup."""
        conn = self.engine.connect()
        try:
            yield conn
            conn.close()
        except Exception as e:
            self.logger.error(f"Connection error: {e}")
            raise

    def execute_script(self, sql_script: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Execute a SQL script with transaction rollback on error.

        Args:
            sql_script: SQL script to execute
            params: Optional parameters for the query

        Returns:
            Dictionary with execution results
        """
        start_time = time.time()

        try:
            with self.get_connection() as conn:
                # Begin transaction
                trans = conn.begin()

                try:
                    # Execute each statement in the script
                    results = []
                    for statement in self._split_sql_script(sql_script):
                        if not statement.strip():
                            continue

                        self.logger.debug(f"Executing statement: {statement[:100]}...")

                        # Check for timeout
                        elapsed = time.time() - start_time
                        if elapsed > self.timeout:
                            trans.rollback()
                            raise SQLTimeoutError(
                                f"Query execution exceeded timeout of {self.timeout}s"
                            )

                        # Execute statement
                        result = conn.execute(text(statement), params or {})

                        # Collect results for SELECT statements
                        if statement.strip().upper().startswith('SELECT'):
                            columns = result.keys()
                            rows = result.fetchall()
                            results.append({
                                'type': 'SELECT',
                                'columns': list(columns),
                                'row_count': len(rows),
                                'sample_data': rows[:5] if rows else []
                            })
                        else:
                            results.append({
                                'type': statement.strip().upper().split()[0],
                                'row_count': result.rowcount
                            })

                    # Commit transaction
                    trans.commit()

                    self.last_query_time = time.time() - start_time
                    self.logger.info(f"SQL execution completed in {self.last_query_time:.2f}s")

                    return {
                        'success': True,
                        'results': results,
                        'execution_time': self.last_query_time,
                        'error': None
                    }

                except Exception as e:
                    # Rollback on error
                    trans.rollback()
                    self.logger.error(f"SQL execution failed, transaction rolled back: {e}")
                    raise SQLExecutionError(f"SQL execution failed: {str(e)}")

        except SQLAlchemyTimeoutError:
            raise SQLTimeoutError(f"Query execution exceeded timeout of {self.timeout}s")
        except SQLExecutionError:
            raise
        except Exception as e:
            self.logger.error(f"Unexpected SQL error: {e}")
            raise SQLExecutionError(f"Unexpected SQL error: {str(e)}")

    def execute_query(self, sql: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Execute a single SQL query.

        Args:
            sql: SQL query to execute
            params: Optional parameters

        Returns:
            Dictionary with query results
        """
        return self.execute_script(sql, params)

    def fetch_all(self, sql: str, params: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Execute a SELECT query and return all rows.

        Args:
            sql: SQL SELECT query
            params: Optional parameters

        Returns:
            List of row dictionaries
        """
        result = self.execute_query(sql, params)
        if not result['success'] or not result['results']:
            return []

        rows = []
        for r in result['results']:
            if r['type'] == 'SELECT':
                columns = r['columns']
                for row in r['sample_data']:
                    rows.append(dict(zip(columns, row)))
        return rows

    def fetch_one(self, sql: str, params: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        """
        Execute a SELECT query and return one row.

        Args:
            sql: SQL SELECT query
            params: Optional parameters

        Returns:
            Row dictionary or None if no results
        """
        rows = self.fetch_all(sql, params)
        return rows[0] if rows else None

    def get_table_schema(self, table_name: str) -> Dict[str, str]:
        """
        Get the schema of a table.

        Args:
            table_name: Table name

        Returns:
            Dictionary mapping column names to SQL types
        """
        inspector = inspect(self.engine)
        columns = inspector.get_columns(table_name)
        return {col['name']: str(col['type']) for col in columns}

    def table_exists(self, table_name: str) -> bool:
        """
        Check if a table exists.

        Args:
            table_name: Table name

        Returns:
            True if table exists
        """
        inspector = inspect(self.engine)
        return table_name in inspector.get_table_names()

    def get_table_row_count(self, table_name: str) -> int:
        """
        Get the row count of a table.

        Args:
            table_name: Table name

        Returns:
            Row count
        """
        result = self.execute_query(f"SELECT COUNT(*) as count FROM {table_name}")
        if result['success'] and result['results']:
            return result['results'][0].get('row_count', 0)
        return 0

    def validate_table_exists(self, table_name: str) -> bool:
        """
        Validate that a table exists.

        Args:
            table_name: Table name

        Returns:
            True if table exists, raises exception otherwise
        """
        if not self.table_exists(table_name):
            raise SQLExecutionError(f"Table '{table_name}' does not exist")
        return True

    def _split_sql_script(self, script: str) -> List[str]:
        """
        Split a SQL script into individual statements.

        Handles:
        - Semicolon delimiters
        - Comments (single-line -- and multi-line /* */)
        - Parentheses matching for nested queries
        - String literals (single and double quotes)

        Args:
            script: SQL script

        Returns:
            List of SQL statements
        """
        statements = []
        current = []
        in_string = False
        string_char = None
        paren_depth = 0
        in_comment = False
        in_multiline_comment = False

        for i, char in enumerate(script):
            # Handle multiline comment end
            if in_multiline_comment:
                if char == '/' and i > 0 and script[i-1] == '*':
                    in_multiline_comment = False
                    current.append(' ')  # Replace comment with space
                continue

            # Handle multiline comment start
            if char == '/' and i + 1 < len(script) and script[i+1] == '*':
                in_multiline_comment = True
                current.append(' ')
                continue

            # Handle single-line comment
            if char == '-' and i + 1 < len(script) and script[i+1] == '-':
                # Skip to end of line
                while i + 1 < len(script) and script[i+1] != '\n':
                    i += 1
                    if i + 1 < len(script):
                        continue
                continue

            # Handle string literals
            if char in ('"', "'"):
                if not in_string:
                    in_string = True
                    string_char = char
                elif char == string_char:
                    # Check for escaped quote (doubled quote)
                    if char == "'" and i + 1 < len(script) and script[i+1] == "'":
                        current.append("''")
                        i += 1
                        continue
                    in_string = False
                current.append(char)
                continue

            # Track parentheses
            if not in_string:
                if char == '(':
                    paren_depth += 1
                elif char == ')':
                    paren_depth -= 1
                elif char == ';' and paren_depth == 0:
                    # End of statement
                    statement = ''.join(current).strip()
                    if statement:
                        statements.append(statement)
                    current = []
                    continue

            current.append(char)

        # Add any remaining statement
        statement = ''.join(current).strip()
        if statement:
            statements.append(statement)

        # Filter empty statements
        return [s for s in statements if s.strip()]

    def close(self):
        """Close the database connection."""
        if self.engine:
            self.engine.dispose()
            self.logger.info("Database connection closed")


class SafeSQLExecutor:
    """
    Wrapper around SQLExecutor with additional safety features:
    - Operation whitelisting
    - Timeout enforcement
    - Transaction management
    """

    def __init__(self, executor: SQLExecutor):
        """
        Initialize the safe SQL executor.

        Args:
            executor: SQLExecutor instance
        """
        self.executor = executor
        self.allowed_operations = config.ALLOWED_SQL_OPERATIONS
        self.forbidden_patterns = config.FORBIDDEN_SQL_PATTERNS

    def _validate_sql(self, sql: str) -> Tuple[bool, Optional[str]]:
        """
        Validate SQL for safety.

        Args:
            sql: SQL to validate

        Returns:
            Tuple of (is_valid, error_message)
        """
        sql_upper = sql.strip().upper()

        # Check for forbidden patterns
        for pattern in self.forbidden_patterns:
            if pattern.upper() in sql_upper:
                return False, f"Forbidden SQL pattern detected: {pattern}"

        # Check for allowed operations
        first_word = sql_upper.split()[0] if sql_upper.split() else ""
        if first_word not in self.allowed_operations:
            return False, f"Operation '{first_word}' not allowed. Allowed: {list(self.allowed_operations)}"

        # Check for dangerous patterns
        dangerous_patterns = [
            'DROP DATABASE',
            'DROP SCHEMA',
            'ALTER SYSTEM',
            'CREATE EXTENSION',
            'GRANT ALL',
            'REVOKE ALL',
        ]
        for pattern in dangerous_patterns:
            if pattern in sql_upper:
                return False, f"Potentially dangerous SQL detected: {pattern}"

        return True, None

    def execute_safe(self, sql: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Execute SQL with safety validation.

        Args:
            sql: SQL to execute
            params: Optional parameters

        Returns:
            Execution result
        """
        is_valid, error = self._validate_sql(sql)
        if not is_valid:
            raise SQLExecutionError(f"SQL validation failed: {error}")

        return self.executor.execute_script(sql, params)

    def execute_query_safe(self, sql: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Execute a query with safety validation.

        Args:
            sql: SQL query
            params: Optional parameters

        Returns:
            Query result
        """
        return self.execute_safe(sql, params)
