"""Dataset analysis service using SQL queries."""

import logging
from typing import Any, List, Optional
import pandas as pd

from src.models.dataset_info import ColumnInfo, DatasetInfo
from src.services.database import DatabaseService
from src.services.duckdb_service import DuckDBService
from src.utils.security import SecurityUtils

logger = logging.getLogger(__name__)


class Analyzer:
    """Analyzes datasets using SQL queries to extract metadata and detect issues."""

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

    def analyze_dataset(self, table_name: str) -> DatasetInfo:
        """
        Analyze dataset and return comprehensive information.

        Args:
            table_name: Name of the table to analyze

        Returns:
            DatasetInfo with analysis results
        """
        self.logger.info(f"Analyzing dataset table: {table_name}")

        columns_info = self._analyze_columns(table_name)
        sample_rows = self._get_sample_rows(table_name)
        detected_issues = self._detect_issues(table_name, columns_info)
        recommended_transformations = self._recommend_transformations(table_name, columns_info, detected_issues)

        # Get row count
        row_count = self._get_row_count(table_name)

        return DatasetInfo(
            columns=columns_info,
            row_count=row_count,
            sample_rows=sample_rows,
            detected_issues=detected_issues,
            recommended_transformations=recommended_transformations,
        )

    def analyze_dataframe(self, df: pd.DataFrame) -> DatasetInfo:
        """
        Analyze a pandas DataFrame directly and return comprehensive information.

        Args:
            df: Pandas DataFrame to analyze

        Returns:
            DatasetInfo with analysis results
        """
        self.logger.info("Analyzing dataset from DataFrame")

        columns_info = []
        for col_name in df.columns:
            col_info = self._analyze_column_df(df, col_name)
            columns_info.append(col_info)

        # Detect issues
        detected_issues = self._detect_issues_df(df, columns_info)

        # Get sample rows (first 5)
        sample_rows = []
        for _, row in df.head(5).iterrows():
            sample_rows.append(row.to_dict())

        # Count rows
        row_count = len(df)

        # Generate recommendations
        recommended_transformations = self._recommend_transformations_df(df, columns_info, detected_issues)

        return DatasetInfo(
            columns=columns_info,
            row_count=row_count,
            sample_rows=sample_rows,
            detected_issues=detected_issues,
            recommended_transformations=recommended_transformations,
        )

    def _analyze_column_df(self, df: pd.DataFrame, col_name: str) -> ColumnInfo:
        """Analyze a column from a DataFrame."""
        series = df[col_name]
        inferred_type = self._infer_type_from_series(series)

        null_count = int(series.isna().sum())
        total_rows = len(df)
        null_percentage = round((null_count / total_rows * 100) if total_rows > 0 else 0, 2)

        unique_count = int(series.nunique())

        # Sample values (first 5 non-null)
        sample_values = []
        non_null = series.dropna()
        for val in non_null.head(5):
            try:
                sample_values.append(val.item() if hasattr(val, 'item') else val)
            except Exception:
                sample_values.append(str(val))

        # Statistics for numeric columns
        statistics = None
        if inferred_type in ["int", "float"]:
            try:
                stats = series.describe()
                # Only include stats that are valid numbers
                stats_dict = {}
                for key in ["min", "max", "mean", "std", "25%", "50%", "75%"]:
                    val = stats.get(key)
                    if val is not None and pd.notna(val):
                        stats_dict[key] = float(val)
                if stats_dict:
                    statistics = stats_dict
            except Exception:
                statistics = None

        return ColumnInfo(
            name=str(col_name),
            inferred_type=inferred_type,
            null_count=null_count,
            null_percentage=null_percentage,
            unique_count=unique_count,
            sample_values=sample_values,
            statistics=statistics,
        )

    def _infer_type_from_series(self, series: pd.Series) -> str:
        """Infer pandas-like type from pandas series."""
        dtype = str(series.dtype)
        if 'int' in dtype:
            return "int"
        elif 'float' in dtype:
            return "float"
        elif 'bool' in dtype:
            return "bool"
        elif 'datetime' in dtype:
            return "datetime"
        else:
            return "object"

    def _get_row_count(self, table_name: str) -> int:
        """Get the row count of a table."""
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

    def _analyze_columns(self, table_name: str) -> List[ColumnInfo]:
        """Analyze each column in the table."""
        columns_info = []

        # Validate table name for SQL injection prevention
        if not SecurityUtils.is_valid_table_name(table_name):
            raise ValueError(f"Invalid table name: {table_name}")

        # Get column information from information_schema
        column_info_query = """
        SELECT column_name, data_type, is_nullable, column_default
        FROM information_schema.columns
        WHERE table_schema = 'public'
        AND table_name = %s
        ORDER BY ordinal_position;
        """
        # Note: Using %s for parameter placeholder, will be adapted based on DB driver

        try:
            # Get basic column info - use parameterized query
            columns_query = """
            SELECT column_name, data_type, is_nullable, column_default
            FROM information_schema.columns
            WHERE table_schema = 'public'
            AND table_name = %s
            ORDER BY ordinal_position;
            """
            columns_result = self.db_service.execute_query(columns_query, {"table_name": table_name})

            for col_name, data_type, is_nullable, column_default in columns_result:
                # Validate column name for SQL injection prevention
                if not SecurityUtils.is_valid_column_name(col_name):
                    self.logger.warning(f"Skipping invalid column name: {col_name}")
                    continue

                # Analyze each column individually
                col_info = self._analyze_column(table_name, col_name, data_type, is_nullable)
                columns_info.append(col_info)

        except Exception as e:
            self.logger.error(f"Error analyzing columns for table {table_name}: {e}")

        return columns_info

    def _analyze_column(self, table_name: str, col_name: str, data_type: str, is_nullable: str) -> ColumnInfo:
        """Analyze a specific column."""
        # Validate column name for SQL injection prevention
        if not SecurityUtils.is_valid_column_name(col_name):
            raise ValueError(f"Invalid column name: {col_name}")

        # Infer pandas-like type from SQL data type for consistency with existing models
        inferred_type = self._sql_type_to_pandas_type(data_type)

        # Null analysis
        null_count = self._get_null_count(table_name, col_name)
        total_rows = self._get_row_count(table_name)
        null_percentage = (null_count / total_rows * 100) if total_rows > 0 else 0

        # Unique values
        unique_count = self._get_unique_count(table_name, col_name)

        # Sample values (non-null)
        sample_values = self._get_sample_values(table_name, col_name)

        # Statistics for numeric columns
        statistics = None
        if inferred_type in ["int", "float"] and self._is_numeric_type(data_type):
            statistics = self._get_column_statistics(table_name, col_name)

        return ColumnInfo(
            name=str(col_name),
            inferred_type=inferred_type,
            null_count=int(null_count),
            null_percentage=round(null_percentage, 2),
            unique_count=int(unique_count),
            sample_values=sample_values,
            statistics=statistics,
        )

    def _sql_type_to_pandas_type(self, sql_type: str) -> str:
        """Convert SQL data type to pandas-like type for consistency."""
        sql_type_lower = sql_type.lower()
        if 'int' in sql_type_lower:
            return "int"
        elif 'float' in sql_type_lower or 'double' in sql_type_lower or 'real' in sql_type_lower or 'numeric' in sql_type_lower or 'decimal' in sql_type_lower:
            return "float"
        elif 'bool' in sql_type_lower:
            return "bool"
        elif 'date' in sql_type_lower or 'time' in sql_type_lower:
            return "datetime"
        else:
            # Default to object for text and other types
            return "object"

    def _is_numeric_type(self, sql_type: str) -> bool:
        """Check if SQL data type is numeric."""
        sql_type_lower = sql_type.lower()
        return any(t in sql_type_lower for t in ['int', 'float', 'double', 'real', 'numeric', 'decimal'])

    def _get_null_count(self, table_name: str, col_name: str) -> int:
        """Get null count for a column."""
        try:
            # Validate table and column names for SQL injection prevention
            if not SecurityUtils.is_valid_table_name(table_name):
                raise ValueError(f"Invalid table name: {table_name}")
            if not SecurityUtils.is_valid_column_name(col_name):
                raise ValueError(f"Invalid column name: {col_name}")

            query = f"SELECT COUNT(*) FROM {table_name} WHERE {col_name} IS NULL"
            result = self.db_service.execute_query(query)
            return result[0][0] if result else 0
        except Exception as e:
            self.logger.error(f"Error getting null count for {table_name}.{col_name}: {e}")
            return 0

    def _get_unique_count(self, table_name: str, col_name: str) -> int:
        """Get unique count for a column."""
        try:
            # Validate table and column names for SQL injection prevention
            if not SecurityUtils.is_valid_table_name(table_name):
                raise ValueError(f"Invalid table name: {table_name}")
            if not SecurityUtils.is_valid_column_name(col_name):
                raise ValueError(f"Invalid column name: {col_name}")

            query = f"SELECT COUNT(DISTINCT {col_name}) FROM {table_name} WHERE {col_name} IS NOT NULL"
            result = self.db_service.execute_query(query)
            return result[0][0] if result else 0
        except Exception as e:
            self.logger.error(f"Error getting unique count for {table_name}.{col_name}: {e}")
            return 0

    def _get_sample_values(self, table_name: str, col_name: str, limit: int = 5) -> List[Any]:
        """Get sample non-null values for a column."""
        try:
            # Validate table and column names for SQL injection prevention
            if not SecurityUtils.is_valid_table_name(table_name):
                raise ValueError(f"Invalid table name: {table_name}")
            if not SecurityUtils.is_valid_column_name(col_name):
                raise ValueError(f"Invalid column name: {col_name}")

            query = f"""
            SELECT {col_name} FROM {table_name}
            WHERE {col_name} IS NOT NULL
            LIMIT {limit}
            """
            result = self.db_service.execute_query(query)
            return [row[0] for row in result] if result else []
        except Exception as e:
            self.logger.error(f"Error getting sample values for {table_name}.{col_name}: {e}")
            return []

    def _get_column_statistics(self, table_name: str, col_name: str) -> Optional[dict]:
        """Get statistics for a numeric column (SQLite-compatible)."""
        try:
            # Validate table and column names for SQL injection prevention
            if not SecurityUtils.is_valid_table_name(table_name):
                raise ValueError(f"Invalid table name: {table_name}")
            if not SecurityUtils.is_valid_column_name(col_name):
                raise ValueError(f"Invalid column name: {col_name}")

            # Escape column name
            escaped_col = f'"{col_name}"' if ' ' in col_name or '-' in col_name else col_name

            # Use AVG instead of STDDEV for SQLite compatibility
            # SQLite doesn't have STDDEV, so we'll calculate it in Python or use VARIANCE
            query = f"""
            SELECT
                MIN({escaped_col}) as min_val,
                MAX({escaped_col}) as max_val,
                AVG({escaped_col}) as mean_val,
                COUNT({escaped_col}) as count_val
            FROM {table_name}
            WHERE {escaped_col} IS NOT NULL
            """
            result = self.db_service.execute_query(query)
            if result and result[0]:
                min_val, max_val, mean_val, count_val = result[0]

                # Calculate standard deviation if we have enough data points
                std_val = None
                if count_val and count_val > 1:
                    try:
                        # Get individual values to calculate std dev in Python
                        values_query = f"SELECT {escaped_col} FROM {table_name} WHERE {escaped_col} IS NOT NULL"
                        values_result = self.db_service.execute_query(values_query)
                        if values_result:
                            import math
                            values = [row[0] for row in values_result if row[0] is not None]
                            if len(values) > 1:
                                mean = mean_val or 0
                                variance = sum((x - mean) ** 2 for x in values) / len(values)
                                std_val = math.sqrt(variance)
                    except Exception:
                        std_val = None  # Fallback if calculation fails

                return {
                    "min": float(min_val) if min_val is not None else None,
                    "max": float(max_val) if max_val is not None else None,
                    "mean": float(mean_val) if mean_val is not None else None,
                    "std": std_val,
                    "count": int(count_val) if count_val is not None else 0,
                }
            return None
        except Exception as e:
            self.logger.error(f"Error getting statistics for {table_name}.{col_name}: {e}")
            return None

    def _get_sample_rows(self, table_name: str, n: int = 5) -> List[dict]:
        """Get sample rows from beginning, middle, and end."""
        samples = []

        try:
            # First n rows
            first_query = f"SELECT * FROM {table_name} LIMIT {n}"
            first_result = self.db_service.execute_query(first_query)
            if first_result:
                # Get column names
                columns_query = f"""
                SELECT column_name FROM information_schema.columns
                WHERE table_schema = 'public' AND table_name = '{table_name}'
                ORDER BY ordinal_position;
                """
                columns_result = self.db_service.execute_query(columns_query)
                column_names = [row[0] for row in columns_result] if columns_result else []

                # Convert first rows to dict
                for row in first_result:
                    samples.append(dict(zip(column_names, row)))

            # Get total row count for calculating middle and end samples
            total_rows = self._get_row_count(table_name)

            # Random sample (if enough rows)
            if total_rows > n * 3:
                random_sample_size = min(n, total_rows // 3)
                random_query = f"""
                SELECT * FROM {table_name}
                WHERE {table_name}.ctid IN (
                    SELECT ctid FROM {table_name}
                    ORDER BY RANDOM()
                    LIMIT {random_sample_size}
                )
                """
                random_result = self.db_service.execute_query(random_query)
                if random_result:
                    columns_query = f"""
                    SELECT column_name FROM information_schema.columns
                    WHERE table_schema = 'public' AND table_name = '{table_name}'
                    ORDER BY ordinal_position;
                    """
                    columns_result = self.db_service.execute_query(columns_query)
                    column_names = [row[0] for row in columns_result] if columns_result else []

                    for row in random_result:
                        samples.append(dict(zip(column_names, row)))

            # Last n rows (if different from first and we have enough rows)
            if total_rows > n:
                last_query = f"""
                SELECT * FROM {table_name}
                ORDER BY {table_name}.ctid DESC
                LIMIT {n}
                """
                last_result = self.db_service.execute_query(last_query)
                if last_result:
                    columns_query = f"""
                    SELECT column_name FROM information_schema.columns
                    WHERE table_schema = 'public' AND table_name = '{table_name}'
                    ORDER BY ordinal_position;
                    """
                    columns_result = self.db_service.execute_query(columns_query)
                    column_names = [row[0] for row in columns_result] if columns_result else []

                    for row in last_result:
                        samples.append(dict(zip(column_names, row)))

        except Exception as e:
            self.logger.error(f"Error getting sample rows for table {table_name}: {e}")

        # Convert any non-serializable values
        return self._serialize_samples(samples)

    def _serialize_samples(self, samples: List[dict]) -> List[dict]:
        """Convert sample values to JSON-serializable format."""
        serialized = []
        for sample in samples:
            serialized_sample = {}
            for key, value in sample.items():
                if value is None:
                    serialized_sample[key] = None
                elif isinstance(value, (int, float)):
                    serialized_sample[key] = value
                elif isinstance(value, str):
                    serialized_sample[key] = value
                else:
                    # For other types, convert to string
                    serialized_sample[key] = str(value)
            serialized.append(serialized_sample)
        return serialized

    def _detect_issues(self, table_name: str, columns_info: List[ColumnInfo]) -> List[str]:
        """Detect potential issues in the dataset using SQL queries."""
        issues = []

        try:
            for col_info in columns_info:
                col_name = col_info.name

                # High null percentage
                if col_info.null_percentage > 50:
                    issues.append(f"Column '{col_name}' has {col_info.null_percentage:.1f}% null values")
                elif col_info.null_percentage > 0:
                    issues.append(f"Column '{col_name}' has {col_info.null_percentage:.1f}% null values")

                # Constant column
                if col_info.unique_count == 1 and col_info.null_count == 0:
                    issues.append(f"Column '{col_name}' is constant (only 1 unique value)")

                # High cardinality for categorical (text-like columns)
                if col_info.inferred_type == "object" and col_info.unique_count > 0:
                    total_rows = self._get_row_count(table_name)
                    if total_rows > 0 and col_info.unique_count > total_rows * 0.5:
                        issues.append(f"Column '{col_name}' has high cardinality ({col_info.unique_count} unique values)")

                # Potential outliers for numeric
                if col_info.inferred_type in ["int", "float"] and col_info.statistics:
                    # Use IQR method from statistics (already computed from DataFrame)
                    # Check if we have Q1 and Q3 in statistics
                    q1 = col_info.statistics.get("25%", None)
                    q3 = col_info.statistics.get("75%", None)

                    if q1 is not None and q3 is not None:
                        iqr = q3 - q1
                        lower_bound = q1 - 1.5 * iqr
                        upper_bound = q3 + 1.5 * iqr

                        # For SQLite/PostgreSQL, check outliers in the data
                        # Use a simple query to count outliers
                        try:
                            # Validate column name for SQL injection prevention
                            if not SecurityUtils.is_valid_column_name(col_name):
                                raise ValueError(f"Invalid column name: {col_name}")

                            outlier_count_query = f"""
                            SELECT COUNT(*) FROM {table_name}
                            WHERE {col_name} IS NOT NULL
                            AND ({col_name} < {lower_bound} OR {col_name} > {upper_bound})
                            """
                            outlier_result = self.db_service.execute_query(outlier_count_query)
                            outlier_count = outlier_result[0][0] if outlier_result else 0
                            if outlier_count > 0:
                                issues.append(f"Column '{col_name}' has {outlier_count} potential outliers (IQR range: [{lower_bound:.2f}, {upper_bound:.2f}])")
                        except Exception as e:
                            self.logger.warning(f"Could not check outliers for {col_name}: {e}")

            # Check for duplicates - use a simpler approach that works with both SQLite and PostgreSQL
            try:
                total_rows = self._get_row_count(table_name)

                # Get a unique identifier if exists (id column)
                id_col = None
                for col_info in columns_info:
                    if 'id' in col_info.name.lower() or col_info.name == 'id':
                        id_col = col_info.name
                        break

                if id_col:
                    # If we have an ID column, we can check for duplicate IDs
                    duplicate_count_query = f"""
                    SELECT COUNT(*) FROM (
                        SELECT {id_col} FROM {table_name} GROUP BY {id_col} HAVING COUNT(*) > 1
                    ) t
                    """
                    dup_result = self.db_service.execute_query(duplicate_count_query)
                    duplicate_count = dup_result[0][0] if dup_result else 0
                else:
                    # For tables without ID, check for duplicate rows using all columns
                    # This is a simplified check that works for most cases
                    duplicate_check_query = f"""
                    SELECT COUNT(*) - COUNT(DISTINCT rowid) FROM {table_name}
                    """
                    try:
                        dup_result = self.db_service.execute_query(duplicate_check_query)
                        duplicate_count = dup_result[0][0] if dup_result else 0
                    except Exception:
                        # If the query fails (e.g., SQLite without rowid in some contexts), skip
                        duplicate_count = 0

                if duplicate_count > 0:
                    issues.append(f"Found {duplicate_count} duplicate row(s)")
            except Exception as e:
                self.logger.warning(f"Could not check for duplicates in {table_name}: {e}")

        except Exception as e:
            self.logger.error(f"Error detecting issues for table {table_name}: {e}")

        return issues

    def _recommend_transformations(self, table_name: str, columns_info: List[ColumnInfo], issues: List[str]) -> List[str]:
        """Recommend transformations based on analysis."""
        recommendations = []

        try:
            for col_info in columns_info:
                col_name = col_info.name

                # Null handling
                if col_info.null_percentage > 50:
                    recommendations.append(f"Drop column '{col_name}' (>50% null)")
                elif col_info.null_percentage > 0:
                    if col_info.inferred_type in ["int", "float"]:
                        recommendations.append(f"Fill nulls in '{col_name}' with median")
                    else:
                        recommendations.append(f"Fill nulls in '{col_name}' with mode")

                # Type conversion
                if col_info.inferred_type == "object":
                    recommendations.append(f"Encode categorical column '{col_name}'")

                # Standardization
                recommendations.append(f"Standardize column name '{col_name}'")

            # General recommendations
            # Note: Duplicate detection and outlier handling would be part of SQL generation
            recommendations.append("Remove duplicate rows")
            recommendations.append("Standardize all column names (lowercase, underscores)")
            recommendations.append("Handle outliers using IQR method")

        except Exception as e:
            self.logger.error(f"Error recommending transformations for table {table_name}: {e}")

        return recommendations

    def _detect_issues_df(self, df: pd.DataFrame, columns_info: List[ColumnInfo]) -> List[str]:
        """Detect potential issues in the dataset from DataFrame."""
        issues = []

        try:
            for col_info in columns_info:
                col_name = col_info.name

                # High null percentage
                if col_info.null_percentage > 50:
                    issues.append(f"Column '{col_name}' has {col_info.null_percentage:.1f}% null values")
                elif col_info.null_percentage > 0:
                    issues.append(f"Column '{col_name}' has {col_info.null_percentage:.1f}% null values")

                # Constant column
                if col_info.unique_count == 1 and col_info.null_count == 0:
                    issues.append(f"Column '{col_name}' is constant (only 1 unique value)")

                # High cardinality for categorical (text-like columns)
                if col_info.inferred_type == "object" and col_info.unique_count > 0:
                    total_rows = len(df)
                    if total_rows > 0 and col_info.unique_count > total_rows * 0.5:
                        issues.append(f"Column '{col_name}' has high cardinality ({col_info.unique_count} unique values)")

                # Potential outliers for numeric (using IQR method)
                if col_info.inferred_type in ["int", "float"] and col_info.statistics:
                    std = col_info.statistics.get("std", 0)
                    mean = col_info.statistics.get("mean", 0)
                    q1 = col_info.statistics.get("25%", 0)
                    q3 = col_info.statistics.get("75%", 0)
                    if pd.notna(q1) and pd.notna(q3):
                        iqr = q3 - q1
                        if iqr > 0:
                            series = df[col_name].dropna()
                            lower_bound = q1 - 1.5 * iqr
                            upper_bound = q3 + 1.5 * iqr
                            outlier_count = int(((series < lower_bound) | (series > upper_bound)).sum())
                            if outlier_count > 0:
                                issues.append(f"Column '{col_name}' has {outlier_count} potential outliers")

            # Check for duplicate rows
            duplicate_rows = df.duplicated().sum()
            if duplicate_rows > 0:
                issues.append(f"Found {duplicate_rows} duplicate row(s)")

        except Exception as e:
            self.logger.error(f"Error detecting issues from DataFrame: {e}")

        return issues

    def _recommend_transformations_df(self, df: pd.DataFrame, columns_info: List[ColumnInfo], issues: List[str]) -> List[str]:
        """Recommend transformations based on DataFrame analysis."""
        recommendations = []

        try:
            for col_info in columns_info:
                col_name = col_info.name

                # Null handling
                if col_info.null_percentage > 50:
                    recommendations.append(f"Drop column '{col_name}' (>50% null)")
                elif col_info.null_percentage > 0:
                    if col_info.inferred_type in ["int", "float"]:
                        recommendations.append(f"Fill nulls in '{col_name}' with median")
                    else:
                        recommendations.append(f"Fill nulls in '{col_name}' with mode")

                # Type conversion
                if col_info.inferred_type == "object":
                    recommendations.append(f"Encode categorical column '{col_name}'")

                # Standardization
                recommendations.append(f"Standardize column name '{col_name}'")

            # General recommendations
            recommendations.append("Remove duplicate rows")
            recommendations.append("Standardize all column names (lowercase, underscores)")
            recommendations.append("Handle outliers using IQR method")

        except Exception as e:
            self.logger.error(f"Error recommending transformations from DataFrame: {e}")

        return recommendations