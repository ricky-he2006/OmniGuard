"""
Transformation Registry for SQL Data Cleaning.

Provides a registry of SQL transformation templates for common fraud detection
data cleaning tasks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Callable
from enum import Enum


class TransformationType(Enum):
    """Types of SQL transformations."""

    NULL_HANDLING = "null_handling"
    TYPE_COERCION = "type_coercion"
    OUTLIER_REMOVAL = "outlier_removal"
    DUPLICATE_REMOVAL = "duplicate_removal"
    FEATURE_ENGINEERING = "feature_engineering"
    NORMALIZATION = "normalization"
    ENCODING = "encoding"
    TEMPORAL_FEATURES = "temporal_features"
    AGGREGATION = "aggregation"


@dataclass
class Transformation:
    """A single SQL transformation."""

    name: str
    transformation_type: TransformationType
    template: str  # SQL template with placeholders
    description: str
    requires_params: bool = False
    default_params: Dict[str, Any] = field(default_factory=dict)


class TransformationRegistry:
    """
    Registry of SQL transformations for fraud detection data cleaning.

    Provides pre-built transformation templates for common tasks:
    - Null value handling
    - Type coercion
    - Outlier detection and removal
    - Duplicate removal
    - Feature engineering
    - Normalization
    - Encoding
    """

    def __init__(self):
        """Initialize the transformation registry."""
        self._transformations: Dict[str, Transformation] = {}
        self._register_default_transformations()

    def _register_default_transformations(self) -> None:
        """Register all default transformations."""
        # Null value handling
        self._add_null_handling_transformations()
        # Type coercion
        self._add_type_coercion_transformations()
        # Outlier removal
        self._add_outlier_transformations()
        # Duplicate removal
        self._add_duplicate_transformations()
        # Feature engineering
        self._add_feature_engineering_transformations()
        # Normalization
        self._add_normalization_transformations()
        # Encoding
        self._add_encoding_transformations()
        # Temporal features
        self._add_temporal_transformations()

    def _add_null_handling_transformations(self) -> None:
        """Register null value handling transformations."""
        # Fill nulls with mean
        self._transformations["fill_null_mean"] = Transformation(
            name="fill_null_mean",
            transformation_type=TransformationType.NULL_HANDLING,
            template="""
                WITH null_stats AS (
                    SELECT
                        {columns}
                    FROM {table}
                )
                SELECT
                    {table}.*,
                    {fill_columns}
                FROM {table}
                LEFT JOIN null_stats ON 1=1
            """,
            description="Fill null values with column means",
            requires_params=True,
            default_params={"strategy": "mean"}
        )

        # Fill nulls with median
        self._transformations["fill_null_median"] = Transformation(
            name="fill_null_median",
            transformation_type=TransformationType.NULL_HANDLING,
            template="""
                WITH null_stats AS (
                    SELECT
                        {columns}
                    FROM {table}
                )
                SELECT
                    {table}.*,
                    {fill_columns}
                FROM {table}
                LEFT JOIN null_stats ON 1=1
            """,
            description="Fill null values with column medians",
            requires_params=True,
            default_params={"strategy": "median"}
        )

        # Fill nulls with mode
        self._transformations["fill_null_mode"] = Transformation(
            name="fill_null_mode",
            transformation_type=TransformationType.NULL_HANDLING,
            template="""
                WITH null_stats AS (
                    SELECT
                        {columns}
                    FROM {table}
                )
                SELECT
                    {table}.*,
                    {fill_columns}
                FROM {table}
                LEFT JOIN null_stats ON 1=1
            """,
            description="Fill null values with column modes",
            requires_params=True,
            default_params={"strategy": "mode"}
        )

        # Drop rows with nulls in specific columns
        self._transformations["drop_null_rows"] = Transformation(
            name="drop_null_rows",
            transformation_type=TransformationType.NULL_HANDLING,
            template="SELECT * FROM {table} WHERE {columns} IS NOT NULL",
            description="Drop rows where specified columns are null",
            requires_params=True,
            default_params={"columns": []}
        )

    def _add_type_coercion_transformations(self) -> None:
        """Register type coercion transformations."""
        # Convert to integer
        self._transformations["cast_to_int"] = Transformation(
            name="cast_to_int",
            transformation_type=TransformationType.TYPE_COERCION,
            template="SELECT CAST({column} AS INTEGER) AS {column} FROM {table}",
            description="Cast column to integer type",
            requires_params=True,
            default_params={"column": ""}
        )

        # Convert to float
        self._transformations["cast_to_float"] = Transformation(
            name="cast_to_float",
            transformation_type=TransformationType.TYPE_COERCION,
            template="SELECT CAST({column} AS FLOAT) AS {column} FROM {table}",
            description="Cast column to float type",
            requires_params=True,
            default_params={"column": ""}
        )

        # Convert to timestamp
        self._transformations["cast_to_timestamp"] = Transformation(
            name="cast_to_timestamp",
            transformation_type=TransformationType.TYPE_COERCION,
            template="""
                SELECT
                    CASE
                        WHEN {column} IS NULL THEN NULL
                        ELSE TO_TIMESTAMP({column})
                    END AS {column}
                FROM {table}
            """,
            description="Cast column to timestamp type",
            requires_params=True,
            default_params={"column": ""}
        )

        # Trim string
        self._transformations["trim_string"] = Transformation(
            name="trim_string",
            transformation_type=TransformationType.TYPE_COERCION,
            template="SELECT TRIM({column}) AS {column} FROM {table}",
            description="Trim whitespace from string column",
            requires_params=True,
            default_params={"column": ""}
        )

    def _add_outlier_transformations(self) -> None:
        """Register outlier detection and removal transformations."""
        # IQR-based outlier removal
        self._transformations["remove_outliers_iqr"] = Transformation(
            name="remove_outliers_iqr",
            transformation_type=TransformationType.OUTLIER_REMOVAL,
            template="""
                WITH quartiles AS (
                    SELECT
                        PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY {column}) AS q1,
                        PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY {column}) AS q3
                    FROM {table}
                ),
                iqr_calc AS (
                    SELECT
                        q1,
                        q3,
                        q3 - q1 AS iqr,
                        q1 - 1.5 * (q3 - q1) AS lower_bound,
                        q3 + 1.5 * (q3 - q1) AS upper_bound
                    FROM quartiles
                )
                SELECT {table}.*
                FROM {table}, iqr_calc
                WHERE {column} >= iqr_calc.lower_bound
                  AND {column} <= iqr_calc.upper_bound
            """,
            description="Remove outliers using IQR method",
            requires_params=True,
            default_params={"column": ""}
        )

        # Z-score based outlier removal
        self._transformations["remove_outliers_zscore"] = Transformation(
            name="remove_outliers_zscore",
            transformation_type=TransformationType.OUTLIER_REMOVAL,
            template="""
                WITH stats AS (
                    SELECT
                        AVG({column}) AS mean,
                        STDDEV({column}) AS std
                    FROM {table}
                )
                SELECT {table}.*
                FROM {table}, stats
                WHERE ABS({column} - stats.mean) <= {threshold} * stats.std
            """,
            description="Remove outliers using Z-score method",
            requires_params=True,
            default_params={"column": "", "threshold": 3.0}
        )

    def _add_duplicate_transformations(self) -> None:
        """Register duplicate removal transformations."""
        # Remove exact duplicates
        self._transformations["remove_duplicates"] = Transformation(
            name="remove_duplicates",
            transformation_type=TransformationType.DUPLICATE_REMOVAL,
            template="""
                WITH deduplicated AS (
                    SELECT DISTINCT ON ({keys}) *
                    FROM {table}
                    ORDER BY {keys}, {sort_column} DESC
                )
                SELECT * FROM deduplicated
            """,
            description="Remove duplicate rows",
            requires_params=True,
            default_params={"keys": [], "sort_column": "id"}
        )

        # Remove duplicates based on specific columns
        self._transformations["remove_duplicates_cols"] = Transformation(
            name="remove_duplicates_cols",
            transformation_type=TransformationType.DUPLICATE_REMOVAL,
            template="""
                WITH ranked AS (
                    SELECT *,
                           ROW_NUMBER() OVER (
                               PARTITION BY {columns} ORDER BY {order_by}
                           ) AS rn
                    FROM {table}
                )
                SELECT * FROM ranked WHERE rn = 1
            """,
            description="Remove duplicates based on specific columns",
            requires_params=True,
            default_params={"columns": [], "order_by": "id"}
        )

    def _add_feature_engineering_transformations(self) -> None:
        """Register feature engineering transformations."""
        # Time-based features
        self._transformations["time_features"] = Transformation(
            name="time_features",
            transformation_type=TransformationType.FEATURE_ENGINEERING,
            template="""
                SELECT
                    *,
                    EXTRACT(HOUR FROM {timestamp_column}) AS hour_of_day,
                    EXTRACT(DOW FROM {timestamp_column}) AS day_of_week,
                    EXTRACT(DOY FROM {timestamp_column}) AS day_of_year,
                    CASE
                        WHEN EXTRACT(HOUR FROM {timestamp_column}) BETWEEN 6 AND 18
                        THEN 'day' ELSE 'night'
                    END AS time_of_day
                FROM {table}
            """,
            description="Extract time-based features from timestamp",
            requires_params=True,
            default_params={"timestamp_column": "timestamp"}
        )

        # Lag features
        self._transformations["lag_features"] = Transformation(
            name="lag_features",
            transformation_type=TransformationType.FEATURE_ENGINEERING,
            template="""
                SELECT
                    *,
                    LAG({column}, 1) OVER (
                        PARTITION BY {partition_by} ORDER BY {order_by}
                    ) AS {column}_lag_1,
                    LAG({column}, 2) OVER (
                        PARTITION BY {partition_by} ORDER BY {order_by}
                    ) AS {column}_lag_2
                FROM {table}
            """,
            description="Create lag features for time series",
            requires_params=True,
            default_params={"column": "", "partition_by": "", "order_by": ""}
        )

        # Rolling window features
        self._transformations["rolling_features"] = Transformation(
            name="rolling_features",
            transformation_type=TransformationType.FEATURE_ENGINEERING,
            template="""
                SELECT
                    *,
                    AVG({column}) OVER (
                        PARTITION BY {partition_by} ORDER BY {order_by}
                        ROWS BETWEEN {window} PRECEDING AND CURRENT ROW
                    ) AS {column}_rolling_mean,
                    STDDEV({column}) OVER (
                        PARTITION BY {partition_by} ORDER BY {order_by}
                        ROWS BETWEEN {window} PRECEDING AND CURRENT ROW
                    ) AS {column}_rolling_std
                FROM {table}
            """,
            description="Create rolling window features",
            requires_params=True,
            default_params={"column": "", "partition_by": "", "order_by": "", "window": 3}
        )

        # Ratio features
        self._transformations["ratio_features"] = Transformation(
            name="ratio_features",
            transformation_type=TransformationType.FEATURE_ENGINEERING,
            template="""
                SELECT
                    *,
                    CASE
                        WHEN {denominator} = 0 OR {denominator} IS NULL THEN 0
                        ELSE {numerator} / {denominator}
                    END AS {new_column}
                FROM {table}
            """,
            description="Create ratio feature from two columns",
            requires_params=True,
            default_params={"numerator": "", "denominator": "", "new_column": ""}
        )

    def _add_normalization_transformations(self) -> None:
        """Register normalization transformations."""
        # Standard scaling (z-score)
        self._transformations["normalize_standard"] = Transformation(
            name="normalize_standard",
            transformation_type=TransformationType.NORMALIZATION,
            template="""
                WITH stats AS (
                    SELECT
                        AVG({column}) AS mean,
                        STDDEV({column}) AS std
                    FROM {table}
                )
                SELECT
                    ({table}.{column} - stats.mean) / NULLIF(stats.std, 0) AS {column}
                FROM {table}, stats
            """,
            description="Standardize column using z-score normalization",
            requires_params=True,
            default_params={"column": ""}
        )

        # Min-max scaling
        self._transformations["normalize_minmax"] = Transformation(
            name="normalize_minmax",
            transformation_type=TransformationType.NORMALIZATION,
            template="""
                WITH stats AS (
                    SELECT
                        MIN({column}) AS min_val,
                        MAX({column}) AS max_val
                    FROM {table}
                )
                SELECT
                    ({table}.{column} - stats.min_val) /
                    NULLIF(stats.max_val - stats.min_val, 0) AS {column}
                FROM {table}, stats
            """,
            description="Scale column to [0, 1] range",
            requires_params=True,
            default_params={"column": ""}
        )

    def _add_encoding_transformations(self) -> None:
        """Register encoding transformations."""
        # One-hot encoding (simplified)
        self._transformations["one_hot"] = Transformation(
            name="one_hot",
            transformation_type=TransformationType.ENCODING,
            template="""
                SELECT
                    *,
                    {column} = '{value}' AS {column}_{value}
                FROM {table}
            """,
            description="One-hot encode a categorical column for a specific value",
            requires_params=True,
            default_params={"column": "", "value": ""}
        )

        # Label encoding (using window function)
        self._transformations["label_encode"] = Transformation(
            name="label_encode",
            transformation_type=TransformationType.ENCODING,
            template="""
                WITH unique_values AS (
                    SELECT DISTINCT {column} AS value,
                           ROW_NUMBER() OVER (ORDER BY {column}) AS label
                    FROM {table}
                )
                SELECT {table}.*, unique_values.label
                FROM {table}
                LEFT JOIN unique_values ON {table}.{column} = unique_values.value
            """,
            description="Encode categorical values as integer labels",
            requires_params=True,
            default_params={"column": ""}
        )

    def _add_temporal_transformations(self) -> None:
        """Register temporal feature transformations."""
        # Time since last transaction
        self._transformations["time_since_last"] = Transformation(
            name="time_since_last",
            transformation_type=TransformationType.TEMPORAL_FEATURES,
            template="""
                SELECT
                    *,
                    EXTRACT(EPOCH FROM (
                        {timestamp_column} - LAG({timestamp_column}) OVER (
                            PARTITION BY {partition_by} ORDER BY {timestamp_column}
                        )
                    )) AS seconds_since_last
                FROM {table}
            """,
            description="Calculate time since last transaction",
            requires_params=True,
            default_params={"timestamp_column": "", "partition_by": ""}
        )

        # Is weekend/weekday
        self._transformations["is_weekend"] = Transformation(
            name="is_weekend",
            transformation_type=TransformationType.TEMPORAL_FEATURES,
            template="""
                SELECT
                    *,
                    CASE
                        WHEN EXTRACT(DOW FROM {timestamp_column}) IN (0, 6) THEN 1
                        ELSE 0
                    END AS is_weekend
                FROM {table}
            """,
            description="Mark weekend vs weekday",
            requires_params=True,
            default_params={"timestamp_column": ""}
        )

    def get_transformation(self, name: str) -> Optional[Transformation]:
        """Get a transformation by name."""
        return self._transformations.get(name)

    def get_all_transformations(self) -> List[Transformation]:
        """Get all registered transformations."""
        return list(self._transformations.values())

    def get_by_type(self, transformation_type: TransformationType) -> List[Transformation]:
        """Get transformations by type."""
        return [t for t in self._transformations.values()
                if t.transformation_type == transformation_type]

    def generate_fill_null_sql(
        self,
        table: str,
        columns: List[str],
        strategy: str = "mean"
    ) -> str:
        """
        Generate SQL to fill null values with a specified strategy.

        Args:
            table: Table name
            columns: List of columns to handle
            strategy: 'mean', 'median', or 'mode'

        Returns:
            SQL query string
        """
        if strategy == "mean":
            fills = [f"COALESCE({col}, AVG({col}) OVER ()) AS {col}" for col in columns]
        elif strategy == "median":
            fills = [f"COALESCE({col}, PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY {col}) OVER ()) AS {col}" for col in columns]
        elif strategy == "mode":
            fills = [f"COALESCE({col}, MODE() WITHIN GROUP (ORDER BY {col}) OVER ()) AS {col}" for col in columns]
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        return f"SELECT {', '.join(fills)} FROM {table}"

    def generate_outlier_removal_sql(
        self,
        table: str,
        column: str,
        method: str = "iqr"
    ) -> str:
        """
        Generate SQL to remove outliers from a column.

        Args:
            table: Table name
            column: Column to filter
            method: 'iqr' or 'zscore'

        Returns:
            SQL query string
        """
        if method == "iqr":
            return f"""
                WITH stats AS (
                    SELECT
                        PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY {column}) AS q1,
                        PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY {column}) AS q3
                    FROM {table}
                )
                SELECT {table}.*
                FROM {table}, stats
                WHERE {column} >= stats.q1 - 1.5 * (stats.q3 - stats.q1)
                  AND {column} <= stats.q3 + 1.5 * (stats.q3 - stats.q1)
            """
        elif method == "zscore":
            return f"""
                WITH stats AS (
                    SELECT AVG({column}) AS mean, STDDEV({column}) AS std
                    FROM {table}
                )
                SELECT {table}.*
                FROM {table}, stats
                WHERE ABS({column} - stats.mean) <= 3 * stats.std
            """
        else:
            raise ValueError(f"Unknown method: {method}")


# Global registry instance
registry = TransformationRegistry()
