"""
SQL Data Cleaner for OmniGuard Fraud Detection System.

Provides data cleaning functionality using SQL-based transformations.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .engine import SQLEngine, SQLEngineConfig
from .transformations import TransformationRegistry, TransformationType
from .validator import SQLDataValidator

logger = logging.getLogger(__name__)


@dataclass
class CleaningConfig:
    """Configuration for data cleaning."""

    fill_missing: bool = True
    fill_strategy: str = "mean"  # mean, median, mode
    handle_outliers: bool = True
    outlier_method: str = "iqr"  # iqr, zscore
    remove_duplicates: bool = True
    normalize: bool = True
    normalize_method: str = "standard"  # standard, minmax


class SQLDataCleaner:
    """
    Data cleaner using SQL transformations.

    Provides methods to clean datasets for fraud detection using SQL
    queries executed through the configured SQL engine.
    """

    def __init__(
        self,
        engine: Optional[SQLEngine] = None,
        config: Optional[CleaningConfig] = None,
        registry: Optional[TransformationRegistry] = None,
    ):
        """
        Initialize the SQL data cleaner.

        Args:
            engine: SQL engine for query execution
            config: Cleaning configuration
            registry: Transformation registry
        """
        self.engine = engine or SQLEngine()
        self.config = config or CleaningConfig()
        self.registry = registry or TransformationRegistry()
        self.validator = SQLDataValidator()
        self._table_name: Optional[str] = None

    def load_data(
        self,
        data: pd.DataFrame,
        table_name: str = "raw_data",
        replace: bool = True,
    ) -> None:
        """
        Load data into the SQL engine.

        Args:
            data: pandas DataFrame to load
            table_name: Name for the table
            replace: Whether to replace existing table
        """
        self.engine.load_dataframe(table_name, data, if_exists="replace" if replace else "append")
        self._table_name = table_name
        logger.info(f"Loaded data into table: {table_name}")

    def load_from_csv(
        self,
        filepath: str,
        table_name: str = "raw_data",
        **kwargs,
    ) -> None:
        """
        Load data from a CSV file.

        Args:
            filepath: Path to CSV file
            table_name: Name for the table
            **kwargs: Additional arguments passed to pandas.read_csv
        """
        df = pd.read_csv(filepath, **kwargs)
        self.load_data(df, table_name)

    def clean(
        self,
        input_table: Optional[str] = None,
        output_table: str = "cleaned_data",
        config: Optional[CleaningConfig] = None,
    ) -> pd.DataFrame:
        """
        Clean the data using configured transformations.

        Args:
            input_table: Source table (uses loaded table if None)
            output_table: Name for cleaned output table
            config: Optional cleaning configuration override

        Returns:
            Cleaned data as DataFrame
        """
        table = input_table or self._table_name
        if not table:
            raise ValueError("No input table specified and no data loaded")

        current_config = config or self.config
        temp_table = f"{output_table}_temp"

        # Step 1: Handle missing values
        if current_config.fill_missing:
            logger.info("Filling missing values...")
            null_columns = self._get_null_columns(table)
            if null_columns:
                sql = self.registry.generate_fill_null_sql(
                    table, null_columns, current_config.fill_strategy
                )
                sql = f"CREATE TABLE {temp_table} AS {sql}"
                self.engine.execute(sql)
                table = temp_table

        # Step 2: Remove outliers
        if current_config.handle_outliers:
            logger.info("Removing outliers...")
            numeric_columns = self._get_numeric_columns(table)
            for col in numeric_columns:
                sql = self.registry.generate_outlier_removal_sql(
                    table, col, current_config.outlier_method
                )
                sql = f"CREATE TABLE {temp_table} AS {sql}"
                self.engine.execute(sql)
                table = temp_table

        # Step 3: Remove duplicates
        if current_config.remove_duplicates:
            logger.info("Removing duplicates...")
            sql = f"""
                CREATE TABLE {temp_table} AS
                SELECT DISTINCT * FROM {table}
            """
            self.engine.execute(sql)
            table = temp_table

        # Step 4: Normalize data
        if current_config.normalize:
            logger.info("Normalizing data...")
            numeric_columns = self._get_numeric_columns(table)
            for col in numeric_columns:
                if current_config.normalize_method == "standard":
                    sql = f"""
                        CREATE TABLE {temp_table} AS
                        SELECT
                            *,
                            ({col} - AVG({col}) OVER ()) /
                            NULLIF(STDDEV({col}) OVER (), 0) AS {col}_normalized
                        FROM {table}
                    """
                elif current_config.normalize_method == "minmax":
                    sql = f"""
                        CREATE TABLE {temp_table} AS
                        SELECT
                            *,
                            ({col} - MIN({col}) OVER ()) /
                            NULLIF(MAX({col}) OVER () - MIN({col}) OVER (), 0) AS {col}_normalized
                        FROM {table}
                    """
                else:
                    continue
                self.engine.execute(sql)
                table = temp_table

        # Rename final table
        self.engine.execute(f"DROP TABLE IF EXISTS {output_table}")
        self.engine.execute(f"ALTER TABLE {table} RENAME TO {output_table}")

        # Return as DataFrame
        return self.engine.execute(f"SELECT * FROM {output_table}")

    def _get_null_columns(self, table: str) -> List[str]:
        """Get columns with null values."""
        schema = self.engine.get_table_schema(table)
        null_columns = []

        for col in schema["column_name"]:
            query = f"SELECT COUNT(*) FROM {table} WHERE {col} IS NULL"
            result = self.engine.execute(query)
            if result.iloc[0, 0] > 0:
                null_columns.append(col)

        return null_columns

    def _get_numeric_columns(self, table: str) -> List[str]:
        """Get numeric column names."""
        schema = self.engine.get_table_schema(table)
        numeric_types = {"INTEGER", "BIGINT", "SMALLINT", "FLOAT", "DOUBLE", "REAL", "DECIMAL"}

        return [
            col
            for col, dtype in zip(schema["column_name"], schema["data_type"])
            if str(dtype).upper() in numeric_types
        ]

    def generate_cleaning_report(
        self,
        input_table: Optional[str] = None,
        output_table: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Generate a cleaning report with statistics.

        Args:
            input_table: Source table
            output_table: Cleaned table

        Returns:
            Dictionary with cleaning statistics
        """
        input_table = input_table or self._table_name
        output_table = output_table or "cleaned_data"

        if not input_table:
            raise ValueError("No input table specified")

        report = {
            "input_rows": self._get_row_count(input_table),
            "output_rows": self._get_row_count(output_table),
            "rows_removed": 0,
            "null_columns_before": [],
            "numeric_columns": [],
        }

        # Get null columns
        report["null_columns_before"] = self._get_null_columns(input_table)

        # Get numeric columns
        report["numeric_columns"] = self._get_numeric_columns(input_table)

        # Calculate rows removed
        input_count = report["input_rows"]
        output_count = report["output_rows"]
        report["rows_removed"] = input_count - output_count

        return report

    def _get_row_count(self, table: str) -> int:
        """Get row count for a table."""
        result = self.engine.execute(f"SELECT COUNT(*) FROM {table}")
        return int(result.iloc[0, 0])

    def save_cleaned_data(self, table: str, filepath: str, format: str = "csv") -> None:
        """
        Save cleaned data to a file.

        Args:
            table: Table name to save
            filepath: Output file path
            format: Output format (csv, parquet, json)
        """
        self.engine.save_dataframe(f"SELECT * FROM {table}", filepath, format)
        logger.info(f"Saved cleaned data to {filepath}")
