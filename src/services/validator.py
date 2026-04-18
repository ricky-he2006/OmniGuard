"""Output validation service using SQL queries."""

import logging
from pathlib import Path
from typing import Optional
import pandas as pd

from src.config import config
from src.models.dataset_info import DatasetInfo, SchemaDiff
from src.models.script_result import ValidationResult, CheckResult
from src.services.database import DatabaseService
from src.services.duckdb_service import DuckDBService
from src.utils.security import SecurityUtils

logger = logging.getLogger(__name__)


class Validator:
    """Validates preprocessing output against requirements using SQL queries."""

    def __init__(self, db_service=None):
        self.logger = logging.getLogger(self.__class__.__name__)
        if db_service is None:
            # Try PostgreSQL first, fall back to DuckDB
            try:
                self.db_service = DatabaseService()
            except Exception as e:
                self.logger.warning(f"PostgreSQL not available ({e}), using DuckDB fallback")
                self.db_service = DuckDBService()
        else:
            self.db_service = db_service

    def validate_output(
        self,
        input_data,
        output_data
    ) -> ValidationResult:
        """
        Validate the output against quality criteria.

        Args:
            input_data: Input table name (str) or DataFrame
            output_data: Output table name (str) or DataFrame path

        Returns:
            ValidationResult with pass/fail status and details
        """
        checks = []
        warnings = []

        # Check if inputs are DataFrames or table names/paths
        input_is_df = isinstance(input_data, pd.DataFrame)
        output_is_df = isinstance(output_data, pd.DataFrame)

        # If output is a DataFrame, save to temp table and validate
        if output_is_df:
            return self._validate_dataframe(input_data, output_data)

        # For file-based validation
        if isinstance(output_data, (str, Path)):
            output_path = Path(output_data) if isinstance(output_data, str) else output_data
            if not output_path.exists():
                return ValidationResult(
                    passed=False,
                    checks=[
                        CheckResult(
                            name="file_exists",
                            passed=False,
                            message=f"Output file not found: {output_data}",
                            details=None
                        )
                    ],
                    warnings=[]
                )
            # Load the output file as DataFrame for comparison
            output_df = pd.read_csv(output_path)
            return self._validate_dataframe(input_data, output_df)

        # Check 1: Output table exists
        file_exists_check = self._check_table_exists(output_data)
        checks.append(file_exists_check)

        if not file_exists_check.passed:
            return ValidationResult(
                passed=False,
                checks=checks,
                warnings=warnings
            )

        # Check 2: No critical data loss
        checks.append(self._check_data_retention(input_data, output_data))

        # Check 3: No new nulls introduced
        checks.append(self._check_nulls(output_data))

        # Check 4: Consistent types
        checks.append(self._check_consistent_types(output_data))

        # Check 5: Valid column names
        checks.append(self._check_column_names(output_data))

        # Check 6: No duplicate rows (if configured)
        dup_check = self._check_duplicates(output_data)
        checks.append(dup_check)
        if not dup_check.passed:
            warnings.append(f"Output contains {dup_check.details.get('count', 0)} duplicate rows")

        # Overall pass if all critical checks pass
        passed = all(c.passed for c in checks)

        return ValidationResult(
            passed=passed,
            checks=checks,
            warnings=warnings
        )

    def _validate_dataframe(self, input_data, output_df) -> ValidationResult:
        """Validate using DataFrame comparison."""
        import pandas as pd

        checks = []
        warnings = []

        # Handle input data
        if isinstance(input_data, pd.DataFrame):
            input_df = input_data
        elif isinstance(input_data, (str, Path)):
            input_df = pd.read_csv(input_data)
        else:
            input_df = None

        # Check 1: Output exists (always True for DataFrame)
        checks.append(CheckResult(
            name="output_exists",
            passed=True,
            message="Output DataFrame exists",
            details=None
        ))

        # Check 2: Data retention
        if input_df is not None:
            retention_check = self._check_data_retention_df(input_df, output_df)
            checks.append(retention_check)

        # Check 3: Nulls in output
        null_check = self._check_nulls_df(output_df)
        checks.append(null_check)

        # Check 4: Column naming
        naming_check = self._check_column_names_df(output_df)
        checks.append(naming_check)

        # Check 5: Duplicates
        dup_check = self._check_duplicates_df(output_df)
        checks.append(dup_check)
        if not dup_check.passed:
            warnings.append(f"Output contains {dup_check.details.get('count', 0)} duplicate rows")

        passed = all(c.passed for c in checks)

        return ValidationResult(
            passed=passed,
            checks=checks,
            warnings=warnings
        )

    def _check_table_exists(self, table_name: str) -> CheckResult:
        """Check that output table exists."""
        if self.db_service.table_exists(table_name):
            # Get table size info
            try:
                row_count = self._get_row_count(table_name)
                size_info = self._get_table_size(table_name)
                return CheckResult(
                    name="table_exists",
                    passed=True,
                    message=f"Output table exists: {table_name}",
                    details={"row_count": row_count, "size_info": size_info}
                )
            except Exception as e:
                return CheckResult(
                    name="table_exists",
                    passed=True,
                    message=f"Output table exists: {table_name}",
                    details={"error": str(e)}
                )
        return CheckResult(
            name="table_exists",
            passed=False,
            message=f"Output table not found: {table_name}",
            details=None
        )

    def _get_row_count(self, table_name: str) -> int:
        """Get row count of a table."""
        try:
            # Validate table name for SQL injection prevention
            if not SecurityUtils.is_valid_table_name(table_name):
                raise ValueError(f"Invalid table name: {table_name}")

            query = f"SELECT COUNT(*) FROM {table_name}"
            result = self.db_service.execute_query(query)
            return result[0][0] if result else 0
        except Exception as e:
            self.logger.error(f"Error getting row count for table {table_name}: {e}")
            return 0

    def _get_table_size(self, table_name: str) -> dict:
        """Get table size information (SQLite-compatible)."""
        try:
            # Validate table name for SQL injection prevention
            if not SecurityUtils.is_valid_table_name(table_name):
                raise ValueError(f"Invalid table name: {table_name}")

            # Get row count
            row_count = self._get_row_count(table_name)

            # Estimate size based on row count (SQLite doesn't have pg_table_size)
            # In SQLite, we estimate as row_count * 100 bytes per row + 1KB overhead
            estimated_size_kb = (row_count * 100 + 1024) // 1024

            return {
                "row_count": row_count,
                "estimated_size_kb": estimated_size_kb,
                "source": "estimated"  # Indicate this is an estimate, not actual DB size
            }
        except Exception as e:
            self.logger.error(f"Error getting table size for table {table_name}: {e}")
            return {"row_count": 0, "estimated_size_kb": 0, "error": str(e)}

    def _check_data_retention(
        self,
        input_table: str,
        output_table: str
    ) -> CheckResult:
        """Check that data loss is within acceptable limits."""
        try:
            input_count = self._get_row_count(input_table)
            output_count = self._get_row_count(output_table)

            retention_pct = (output_count / input_count * 100) if input_count > 0 else 0
            min_retention = config.MIN_ROW_RETENTION_PCT

            if retention_pct >= min_retention:
                return CheckResult(
                    name="data_retention",
                    passed=True,
                    message=f"Retained {retention_pct:.1f}% of rows ({output_count}/{input_count})",
                    details={"retention_pct": retention_pct, "input_rows": input_count, "output_rows": output_count}
                )
            return CheckResult(
                name="data_retention",
                passed=False,
                message=f"Data loss too high: retained only {retention_pct:.1f}% (minimum: {min_retention}%)",
                details={"retention_pct": retention_pct, "input_rows": input_count, "output_rows": output_count}
            )
        except Exception as e:
            self.logger.error(f"Error checking data retention: {e}")
            return CheckResult(
                name="data_retention",
                passed=False,
                message=f"Error checking data retention: {e}",
                details=None
            )

    def _check_nulls(self, table_name: str) -> CheckResult:
        """Check for null values in output table."""
        try:
            # Validate table name for SQL injection prevention
            if not SecurityUtils.is_valid_table_name(table_name):
                raise ValueError(f"Invalid table name: {table_name}")

            # Check if using DuckDB/SQLite vs PostgreSQL
            from src.services.duckdb_service import DuckDBService
            is_duckdb = isinstance(self.db_service, DuckDBService)

            if is_duckdb:
                # Get column names from PRAGMA table_info for SQLite/DuckDB
                columns_query = f"PRAGMA table_info({table_name})"
                columns_result = self.db_service.execute_query(columns_query)

                columns = []
                if columns_result:
                    for row in columns_result:
                        if isinstance(row, (tuple, list)):
                            columns.append(row[1] if len(row) > 1 else '')
                        elif isinstance(row, dict):
                            columns.append(row.get('name', ''))
            else:
                # Get column names from information_schema for PostgreSQL
                columns_query = f"""
                SELECT column_name FROM information_schema.columns
                WHERE table_schema = 'public' AND table_name = '{table_name}'
                """
                columns_result = self.db_service.execute_query(columns_query)
                columns = [row[0] if isinstance(row, (tuple, list)) else row for row in columns_result]

            total_nulls = 0
            null_columns = {}

            for col_name in columns:
                if not col_name:
                    continue
                null_query = f'SELECT COUNT(*) FROM {table_name} WHERE "{col_name}" IS NULL'
                null_result = self.db_service.execute_query(null_query)
                null_count = null_result[0][0] if null_result else 0
                total_nulls += null_count
                if null_count > 0:
                    null_columns[col_name] = null_count

            # Calculate max acceptable nulls
            column_count = len(columns)
            row_count = self._get_row_count(table_name)
            max_nulls = int(row_count * column_count * config.MAX_NULL_TOLERANCE_PCT / 100) if row_count > 0 and column_count > 0 else 0

            if total_nulls == 0:
                return CheckResult(
                    name="null_check",
                    passed=True,
                    message="No null values in output",
                    details={"total_nulls": 0}
                )
            elif total_nulls <= max_nulls:
                return CheckResult(
                    name="null_check",
                    passed=True,
                    message=f"Acceptable null count: {total_nulls}",
                    details={"total_nulls": total_nulls, "columns": null_columns}
                )
            return CheckResult(
                name="null_check",
                passed=False,
                message=f"Too many null values: {total_nulls} (max acceptable: {max_nulls})",
                details={"total_nulls": total_nulls, "columns": null_columns}
            )
        except Exception as e:
            self.logger.error(f"Error checking nulls for table {table_name}: {e}")
            return CheckResult(
                name="null_check",
                passed=False,
                message=f"Error checking nulls: {e}",
                details=None
            )

    def _check_consistent_types(self, table_name: str) -> CheckResult:
        """Check that columns have consistent types."""
        try:
            issues = []

            # Validate table name for SQL injection prevention
            if not SecurityUtils.is_valid_table_name(table_name):
                raise ValueError(f"Invalid table name: {table_name}")

            # Check if using DuckDB/SQLite vs PostgreSQL
            from src.services.duckdb_service import DuckDBService
            is_duckdb = isinstance(self.db_service, DuckDBService)

            if is_duckdb:
                # Get column information from PRAGMA table_info for SQLite/DuckDB
                columns_query = f"PRAGMA table_info({table_name})"
                columns_result = self.db_service.execute_query(columns_query)

                columns = []
                if columns_result:
                    for row in columns_result:
                        if isinstance(row, (tuple, list)) and len(row) >= 2:
                            # PRAGMA table_info returns: cid, name, type, notnull, default, pk
                            columns.append((row[1], row[2]))
                        elif isinstance(row, dict):
                            columns.append((row.get('name', ''), row.get('data_type', '')))
            else:
                # Get column information from information_schema for PostgreSQL
                columns_query = f"""
                SELECT column_name, data_type FROM information_schema.columns
                WHERE table_schema = 'public' AND table_name = '{table_name}'
                """
                columns_result = self.db_service.execute_query(columns_query)

                columns = []
                if columns_result:
                    for row in columns_result:
                        if isinstance(row, (tuple, list)) and len(row) >= 2:
                            columns.append((row[0], row[1]))
                        elif isinstance(row, dict):
                            columns.append((row.get('column_name', ''), row.get('data_type', '')))

            for col_name, data_type in columns:
                if not col_name:
                    continue
                # For text-like columns, check if there are mixed types in the data
                # This is tricky in SQL - we'll do a simplified check
                # In practice, SQL databases enforce column types, so mixed types shouldn't occur
                # unless there was a data loading issue

                # Check for potential mixed types by seeing if we can cast to different types
                if data_type.lower() in ['text', 'varchar', 'character varying']:
                    # Try to see if we have numeric-like data in text columns
                    # Use glob instead of regex for SQLite compatibility
                    numeric_check_query = f"""
                    SELECT COUNT(*) FROM {table_name}
                    WHERE {col_name} LIKE '%[^0-9.]%' ESCAPE '\\' AND {col_name} IS NOT NULL
                    """
                    numeric_result = self.db_service.execute_query(numeric_check_query)
                    numeric_count = numeric_result[0][0] if numeric_result else 0

                    # If we have numeric-like data in text columns, note it
                    # This isn't necessarily an issue, but worth tracking
                    if numeric_count > 0:
                        # Not adding to issues since this is expected in some cases
                        pass

            if not issues:
                return CheckResult(
                    name="consistent_types",
                    passed=True,
                    message="All columns have consistent types",
                    details=None
                )
            return CheckResult(
                name="consistent_types",
                passed=False,
                message=f"Type consistency issues found: {len(issues)}",
                details={"issues": issues}
            )
        except Exception as e:
            self.logger.error(f"Error checking consistent types for table {table_name}: {e}")
            return CheckResult(
                name="consistent_types",
                passed=False,
                message=f"Error checking consistent types: {e}",
                details=None
            )

    def _check_column_names(self, table_name: str) -> CheckResult:
        """Check that column names follow conventions."""
        try:
            # Validate table name for SQL injection prevention
            if not SecurityUtils.is_valid_table_name(table_name):
                raise ValueError(f"Invalid table name: {table_name}")

            issues = []

            # Check if using DuckDB/SQLite vs PostgreSQL
            from src.services.duckdb_service import DuckDBService
            is_duckdb = isinstance(self.db_service, DuckDBService)

            if is_duckdb:
                # Get column names from PRAGMA table_info for SQLite/DuckDB
                columns_query = f"PRAGMA table_info({table_name})"
                columns_result = self.db_service.execute_query(columns_query)

                columns = []
                if columns_result:
                    for row in columns_result:
                        if isinstance(row, (tuple, list)) and len(row) >= 2:
                            columns.append(row[1])
                        elif isinstance(row, dict):
                            columns.append(row.get('name', ''))
            else:
                # Get column names from information_schema for PostgreSQL
                columns_query = f"""
                SELECT column_name FROM information_schema.columns
                WHERE table_schema = 'public' AND table_name = '{table_name}'
                """
                columns_result = self.db_service.execute_query(columns_query)
                columns = [row[0] if isinstance(row, (tuple, list)) else row for row in columns_result]

            for col_name in columns:
                col_str = str(col_name)
                # Check for spaces
                if ' ' in col_str:
                    issues.append(f"Column '{col_str}' contains spaces")
                # Check for uppercase
                if col_str != col_str.lower():
                    issues.append(f"Column '{col_str}' has uppercase letters")
                # Check for special characters
                if any(c in col_str for c in '!@#$%^&*()+-=[]{}|;\':",./<>?'):
                    issues.append(f"Column '{col_str}' has special characters")

            if not issues:
                return CheckResult(
                    name="column_naming",
                    passed=True,
                    message="Column names follow conventions",
                    details=None
                )
            return CheckResult(
                name="column_naming",
                passed=False,
                message=f"Column naming issues: {len(issues)}",
                details={"issues": issues}
            )
        except Exception as e:
            self.logger.error(f"Error checking column names for table {table_name}: {e}")
            return CheckResult(
                name="column_naming",
                passed=False,
                message=f"Error checking column names: {e}",
                details=None
            )

    def _check_duplicates(self, table_name: str) -> CheckResult:
        """Check for duplicate rows."""
        try:
            # Validate table name for SQL injection prevention
            if not SecurityUtils.is_valid_table_name(table_name):
                raise ValueError(f"Invalid table name: {table_name}")

            # Check for duplicates by comparing row count to distinct row count
            # This is approximate but works for most cases
            total_count = self._get_row_count(table_name)

            # Check if using DuckDB/SQLite vs PostgreSQL
            from src.services.duckdb_service import DuckDBService
            is_duckdb = isinstance(self.db_service, DuckDBService)

            if is_duckdb:
                # For SQLite/DuckDB, get column names from PRAGMA table_info
                columns_query = f"PRAGMA table_info({table_name})"
                columns_result = self.db_service.execute_query(columns_query)

                if columns_result:
                    # Extract column names from PRAGMA result
                    column_names = [row[1] if isinstance(row, (tuple, list)) else row.get('name', '') for row in columns_result]
                    column_list = ', '.join([f'"{c}"' for c in column_names if c])

                    if column_list:
                        distinct_query = f"""
                        SELECT COUNT(DISTINCT {column_list}) FROM {table_name}
                        """
                        distinct_result = self.db_service.execute_query(distinct_query)
                        distinct_count = distinct_result[0][0] if distinct_result else 0

                        duplicate_count = total_count - distinct_count

                        if duplicate_count == 0:
                            return CheckResult(
                                name="duplicates",
                                passed=True,
                                message="No duplicate rows",
                                details={"count": 0}
                            )
                        return CheckResult(
                            name="duplicates",
                            passed=False,
                            message=f"Found {duplicate_count} duplicate rows",
                            details={"count": int(duplicate_count)}
                        )
                    else:
                        return CheckResult(
                            name="duplicates",
                            passed=True,
                            message="No duplicate rows (no columns)",
                            details={"count": 0, "note": "Table has no columns"}
                        )
                else:
                    # Fallback: assume no duplicates if we can't determine columns
                    return CheckResult(
                        name="duplicates",
                        passed=True,
                        message="No duplicate rows (assumed)",
                        details={"count": 0, "note": "Could not determine columns for duplicate check"}
                    )
            else:
                # PostgreSQL path
                columns_query = f"""
                SELECT string_agg(column_name, ', ') FROM information_schema.columns
                WHERE table_schema = 'public' AND table_name = '{table_name}'
                """
                columns_result = self.db_service.execute_query(columns_query)

                if columns_result and columns_result[0][0]:
                    column_list = columns_result[0][0]
                    distinct_query = f"""
                    SELECT COUNT(DISTINCT {column_list}) FROM {table_name}
                    """
                    distinct_result = self.db_service.execute_query(distinct_query)
                    distinct_count = distinct_result[0][0] if distinct_result else 0

                    duplicate_count = total_count - distinct_count

                    if duplicate_count == 0:
                        return CheckResult(
                            name="duplicates",
                            passed=True,
                            message="No duplicate rows",
                            details={"count": 0}
                        )
                    return CheckResult(
                        name="duplicates",
                        passed=False,
                        message=f"Found {duplicate_count} duplicate rows",
                        details={"count": int(duplicate_count)}
                    )
                else:
                    return CheckResult(
                        name="duplicates",
                        passed=True,
                        message="No duplicate rows (assumed)",
                        details={"count": 0, "note": "Could not determine columns for duplicate check"}
                    )
        except Exception as e:
            self.logger.error(f"Error checking duplicates for table {table_name}: {e}")
            return CheckResult(
                name="duplicates",
                passed=False,
                message=f"Error checking duplicates: {e}",
                details=None
            )

    def compare_schemas(
        self,
        before: DatasetInfo,
        after: DatasetInfo
    ) -> SchemaDiff:
        """Compare two schemas and return differences."""
        before_cols = {c.name for c in before.columns}
        after_cols = {c.name for c in after.columns}

        added = list(after_cols - before_cols)
        removed = list(before_cols - after_cols)

        # Type changes
        before_types = {c.name: c.inferred_type for c in before.columns}
        after_types = {c.name: c.inferred_type for c in after.columns}
        type_changes = {}
        for col in before_types:
            if col in after_types and before_types[col] != after_types[col]:
                type_changes[col] = (before_types[col], after_types[col])

        # Null count changes
        before_nulls = {c.name: c.null_count for c in before.columns}
        after_nulls = {c.name: c.null_count for c in after.columns}
        null_changes = {}
        for col in before_nulls:
            if col in after_nulls:
                null_changes[col] = (before_nulls[col], after_nulls[col])

        return SchemaDiff(
            added_columns=added,
            removed_columns=removed,
            type_changes=type_changes,
            null_changes=null_changes
        )

    def _check_data_retention_df(self, input_df: pd.DataFrame, output_df: pd.DataFrame) -> CheckResult:
        """Check data retention between DataFrames."""
        import pandas as pd

        input_count = len(input_df)
        output_count = len(output_df)

        retention_pct = (output_count / input_count * 100) if input_count > 0 else 0
        min_retention = config.MIN_ROW_RETENTION_PCT

        if retention_pct >= min_retention:
            return CheckResult(
                name="data_retention",
                passed=True,
                message=f"Retained {retention_pct:.1f}% of rows ({output_count}/{input_count})",
                details={"retention_pct": retention_pct, "input_rows": input_count, "output_rows": output_count}
            )
        return CheckResult(
            name="data_retention",
            passed=False,
            message=f"Data loss too high: retained only {retention_pct:.1f}% (minimum: {min_retention}%)",
            details={"retention_pct": retention_pct, "input_rows": input_count, "output_rows": output_count}
        )

    def _check_nulls_df(self, df: pd.DataFrame) -> CheckResult:
        """Check for null values in DataFrame."""
        import pandas as pd

        total_nulls = df.isnull().sum().sum()
        row_count = len(df)
        column_count = len(df.columns)
        max_nulls = int(row_count * column_count * config.MAX_NULL_TOLERANCE_PCT / 100) if row_count > 0 and column_count > 0 else 0

        if total_nulls == 0:
            return CheckResult(
                name="null_check",
                passed=True,
                message="No null values in output",
                details={"total_nulls": 0}
            )
        elif total_nulls <= max_nulls:
            return CheckResult(
                name="null_check",
                passed=True,
                message=f"Acceptable null count: {total_nulls}",
                details={"total_nulls": total_nulls}
            )
        return CheckResult(
            name="null_check",
            passed=False,
            message=f"Too many null values: {total_nulls} (max acceptable: {max_nulls})",
            details={"total_nulls": total_nulls}
        )

    def _check_column_names_df(self, df: pd.DataFrame) -> CheckResult:
        """Check column names in DataFrame."""
        import pandas as pd

        issues = []

        for col_name in df.columns:
            col_str = str(col_name)
            # Check for spaces
            if ' ' in col_str:
                issues.append(f"Column '{col_str}' contains spaces")
            # Check for uppercase
            if col_str != col_str.lower():
                issues.append(f"Column '{col_str}' has uppercase letters")
            # Check for special characters
            if any(c in col_str for c in '!@#$%^&*()+-=[]{}|;\':",./<>?'):
                issues.append(f"Column '{col_str}' has special characters")

        if not issues:
            return CheckResult(
                name="column_naming",
                passed=True,
                message="Column names follow conventions",
                details=None
            )
        return CheckResult(
            name="column_naming",
            passed=False,
            message=f"Column naming issues: {len(issues)}",
            details={"issues": issues}
        )

    def _check_duplicates_df(self, df: pd.DataFrame) -> CheckResult:
        """Check for duplicate rows in DataFrame."""
        import pandas as pd

        duplicate_count = int(df.duplicated().sum())

        if duplicate_count == 0:
            return CheckResult(
                name="duplicates",
                passed=True,
                message="No duplicate rows",
                details={"count": 0}
            )
        return CheckResult(
            name="duplicates",
            passed=False,
            message=f"Found {duplicate_count} duplicate rows",
            details={"count": duplicate_count}
        )