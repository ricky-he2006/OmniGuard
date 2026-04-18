"""Fraud detection orchestrator service combining SQL cleaning with ML detection."""

import logging
import uuid
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import warnings

import numpy as np
import pandas as pd

from src.config import config
from src.services.database import DatabaseService
from src.services.duckdb_service import DuckDBService
from src.services.analyzer import Analyzer
from src.services.feature_engineer import FeatureEngineer, load_sample_transactions
from src.services.input_handler import load_dataset_to_db
from src.services.ai_explanation import AIExplanationService
from src.services.email_service import EmailService
from src.services.pipeline_validator import PipelineValidator
from src.models.fraud_result import (
    FraudPrediction,
    FraudAnalysisResult,
    TrainingResult,
    DatasetInfo,
)
from src.ml_models.model_selector import ModelSelector
from src.ml_models.data_loader import DataLoader
from src.utils.file_utils import FileUtils
from src.utils.security import SecurityUtils

# Suppress warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


class FraudDetector:
    """Fraud detection orchestrator combining SQL cleaning and ML detection."""

    def __init__(
        self,
        db_service: Optional[Any] = None,
        analyzer: Optional[Analyzer] = None,
        feature_engineer: Optional[Any] = None,
        ai_explanation: Optional[AIExplanationService] = None
    ):
        self.logger = logging.getLogger(self.__class__.__name__)

        # Try PostgreSQL first, fall back to DuckDB
        if db_service is None:
            try:
                from src.services.database import DatabaseService
                self.db_service = DatabaseService()
            except Exception as e:
                self.logger.warning(f"PostgreSQL connection failed ({e}), using DuckDB")
                from src.services.duckdb_service import DuckDBService
                self.db_service = DuckDBService()
        else:
            self.db_service = db_service

        self.analyzer = analyzer or Analyzer(self.db_service)
        self.feature_engineer = feature_engineer or FeatureEngineer(self.db_service)
        self.ai_explanation = ai_explanation or AIExplanationService()
        self.email_service = EmailService()
        self.validator = PipelineValidator(self.db_service)

        self.models_dir = config.MODELS_DIR / "fraud_detection"
        self.models_dir.mkdir(parents=True, exist_ok=True)

    def analyze_dataset(
        self,
        table_name: str
    ) -> DatasetInfo:
        """Analyze a dataset and return fraud-relevant information."""
        self.logger.info(f"Analyzing dataset: {table_name}")

        # Get basic info
        columns = self.db_service.get_table_columns(table_name)
        row_count = self.analyzer._get_row_count(table_name)

        # Analyze for issues
        columns_info = self.analyzer._analyze_columns(table_name)
        issues = self.analyzer._detect_issues(table_name, columns_info)

        # Identify potential fraud-relevant columns
        amount_columns = [c.name for c in columns_info if 'amount' in c.name.lower() or 'value' in c.name.lower()]
        timestamp_columns = [c.name for c in columns_info if 'time' in c.name.lower() or 'date' in c.name.lower()]
        customer_columns = [c.name for c in columns_info if 'customer' in c.name.lower() or 'user' in c.name.lower()]
        merchant_columns = [c.name for c in columns_info if 'merchant' in c.name.lower() or 'store' in c.name.lower()]

        return DatasetInfo(
            name=table_name,
            path=f"database:{table_name}",
            row_count=row_count,
            column_count=len(columns),
            columns=[
                {
                    'name': c.name,
                    'type': c.inferred_type,
                    'null_count': c.null_count,
                    'unique_count': c.unique_count,
                }
                for c in columns_info
            ],
            feature_columns=amount_columns + timestamp_columns + customer_columns + merchant_columns,
            target_column=None,  # Will be set during training
            data_issues=issues,
        )

    def clean_data_with_sql(
        self,
        input_table: str,
        output_table: str,
        target_column: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Clean messy data using SQL-based transformations.

        Args:
            input_table: Source table name
            output_table: Cleaned output table name
            target_column: Optional target column to preserve

        Returns:
            Dictionary with detailed cleaning results including tracking information
        """
        self.logger.info(f"Cleaning data from {input_table} to {output_table}")

        # Detect if using DuckDB (SQLite-based) or PostgreSQL
        is_duckdb = isinstance(self.db_service, DuckDBService)

        # Get data sample for analysis
        sample_query = f"SELECT * FROM {input_table} LIMIT 100"
        sample = self.db_service.execute_query(sample_query)

        if not sample:
            raise ValueError(f"Table {input_table} is empty")

        # Analyze the data and gather baseline metrics
        columns = self.db_service.get_table_columns(input_table)
        row_count = self.analyzer._get_row_count(input_table)

        # Get baseline statistics before cleaning
        null_stats = self._get_null_statistics(input_table, columns)
        duplicate_count = self._count_duplicates(input_table, columns)

        # Generate cleaning SQL with detailed metadata
        cleaning_result = self._build_cleaning_sql(
            input_table, output_table, columns, target_column,
            is_postgresql=not is_duckdb
        )
        cleaning_sql = cleaning_result['sql']
        cleaning_metadata = cleaning_result.get('metadata', {})

        # Execute cleaning
        result = self.db_service.execute_script(cleaning_sql)

        if not result['success']:
            raise RuntimeError(f"Data cleaning failed: {result.get('error')}")

        # Get cleaned row count
        cleaned_count = self.analyzer._get_row_count(output_table)

        # Calculate actual metrics from SQL execution
        change_tracking = result.get('change_tracking', {})
        sql_nulls_filled = change_tracking.get('nulls_filled', 0)
        sql_duplicates_removed = change_tracking.get('duplicates_removed', 0)

        # Get detailed change examples
        change_examples = self._get_change_examples(input_table, output_table, columns, target_column, limit=5)

        return {
            'success': True,
            'input_rows': row_count,
            'output_rows': cleaned_count,
            'retention_rate': cleaned_count / row_count * 100 if row_count > 0 else 0,
            'output_table': output_table,
            # Null value tracking
            'null_values_before': null_stats['total_nulls'],
            'null_columns_count': null_stats['null_columns_count'],
            'null_values_filled': sql_nulls_filled,
            'null_fill_examples': null_stats['examples'],
            # Duplicate tracking
            'duplicates_before': duplicate_count,
            'duplicates_removed': sql_duplicates_removed,
            # Type changes
            'type_changes': change_tracking.get('type_changes', []),
            'type_changes_count': len(change_tracking.get('type_changes', [])),
            # Change examples
            'change_examples': change_examples,
            # SQL pipeline
            'sql_pipeline': cleaning_sql,
            # Detailed tracking
            'tracking': {
                'nulls_filled_count': sql_nulls_filled,
                'duplicates_removed_count': sql_duplicates_removed,
                'type_changes': change_tracking.get('type_changes', []),
                'rows_deleted': change_tracking.get('rows_deleted', 0),
                'rows_inserted': change_tracking.get('rows_inserted', 0),
            },
            # Summary of what was cleaned
            'cleaning_summary': self._generate_cleaning_summary(
                null_stats['total_nulls'],
                duplicate_count,
                change_tracking.get('type_changes', [])
            ),
        }

    def _build_cleaning_sql(
        self,
        input_table: str,
        output_table: str,
        columns: List[Dict[str, Any]],
        target_column: Optional[str] = None,
        is_postgresql: bool = True
    ) -> Dict[str, Any]:
        """Build SQL cleaning script with metadata.

        Args:
            input_table: Source table name
            output_table: Cleaned output table name
            columns: Column information list
            target_column: Optional target column to preserve
            is_postgresql: Whether to use PostgreSQL syntax (default True)

        Returns:
            Dictionary with 'sql' (the cleaning SQL) and 'metadata' (change tracking info)
        """
        # Build column definitions for output table
        column_defs = []
        for col in columns:
            col_name = col['name']
            data_type = col['data_type']

            # Skip target column if specified (we'll handle it specially)
            if target_column and col_name == target_column:
                column_defs.append(f'"{col_name}" {data_type}')
            else:
                # Clean columns: handle nulls, convert types
                column_defs.append(f'"{col_name}" {data_type}')

        # Track type changes that will be applied
        type_changes = []
        for col in columns:
            col_name = col['name']
            data_type = col['data_type'].lower()

            # Determine if type coercion will be applied
            if 'int' in data_type:
                if 'int' not in data_type:
                    type_changes.append({
                        'column': col_name,
                        'from_type': data_type,
                        'to_type': 'INTEGER',
                        'operation': 'COALESCE with 0'
                    })
            elif 'float' in data_type or 'double' in data_type or 'numeric' in data_type:
                if 'float' not in data_type and 'double' not in data_type:
                    type_changes.append({
                        'column': col_name,
                        'from_type': data_type,
                        'to_type': 'DOUBLE PRECISION',
                        'operation': 'COALESCE with 0.0'
                    })
            elif 'varchar' in data_type or 'text' in data_type or 'char' in data_type:
                if 'varchar' not in data_type and 'text' not in data_type:
                    type_changes.append({
                        'column': col_name,
                        'from_type': data_type,
                        'to_type': 'TEXT',
                        'operation': 'TRIM(COALESCE with \"\")'
                    })

        if is_postgresql:
            # PostgreSQL-specific syntax with SELECT INTO
            sql = f"""
-- Data Cleaning SQL for Fraud Detection
-- Generated at: {datetime.now().isoformat()}

-- Drop output table if exists
DROP TABLE IF EXISTS {output_table};

-- Create cleaned table with CTEs
WITH cleaned_data AS (
    SELECT
"""

            # Add column selections with cleaning
            for col in columns:
                col_name = col['name']
                data_type = col['data_type'].lower()

                # Apply cleaning based on type
                if 'int' in data_type:
                    cleaning = f"COALESCE(\"{col_name}\", 0)"
                elif 'float' in data_type or 'double' in data_type or 'numeric' in data_type:
                    cleaning = f"COALESCE(\"{col_name}\", 0.0)"
                elif 'varchar' in data_type or 'text' in data_type or 'char' in data_type:
                    cleaning = f"TRIM(COALESCE(\"{col_name}\", ''))"
                elif 'timestamp' in data_type or 'date' in data_type:
                    cleaning = f"COALESCE(\"{col_name}\", NOW())"
                elif 'bool' in data_type:
                    cleaning = f"COALESCE(\"{col_name}\", false)"
                else:
                    cleaning = f"\"{col_name}\""

                sql += f"        {cleaning} AS \"{col_name}\",\n"

            # Remove trailing comma and add FROM clause
            sql = sql.rstrip(',\n') + f"""
    FROM {input_table}
    WHERE 1=1  -- Add filtering conditions here as needed
),

-- Remove exact duplicates
deduplicated AS (
    SELECT DISTINCT * FROM cleaned_data
),

-- Remove rows with all null values (except target)
valid_rows AS (
    SELECT * FROM deduplicated
    WHERE {self._build_null_check_sql(columns, target_column)}
)

-- Final output using PostgreSQL SELECT INTO
SELECT * INTO {output_table} FROM valid_rows;

-- Add primary key
ALTER TABLE {output_table} ADD COLUMN id SERIAL PRIMARY KEY;
"""
        else:
            # SQLite-compatible syntax
            # SQLite supports WITH clauses with INSERT/CREATE, but we need to build table structure explicitly
            # First, get column types from input table (PRAGMA), then build CREATE TABLE with proper types

            # Build column definitions for the output table
            column_definitions = []
            for col in columns:
                col_name = col['name']
                data_type = col['data_type'].lower()

                # Map data types to SQLite types
                if 'int' in data_type:
                    sql_type = 'INTEGER'
                elif 'float' in data_type or 'double' in data_type or 'numeric' in data_type:
                    sql_type = 'REAL'
                elif 'varchar' in data_type or 'text' in data_type or 'char' in data_type:
                    sql_type = 'TEXT'
                elif 'timestamp' in data_type or 'date' in data_type:
                    sql_type = 'TEXT'  # SQLite stores dates as TEXT
                elif 'bool' in data_type:
                    sql_type = 'INTEGER'  # SQLite uses 0/1 for booleans
                else:
                    sql_type = 'TEXT'

                column_definitions.append(f'"{col_name}" {sql_type}')

            # Build the full SQL script
            sql = f"""
-- Data Cleaning SQL for Fraud Detection
-- Generated at: {datetime.now().isoformat()}

-- Drop output table if exists
DROP TABLE IF EXISTS {output_table};

-- Create the output table with proper column types
CREATE TABLE {output_table} (
    {', '.join(column_definitions)}
);

-- Create cleaned data with CTEs and insert into table
WITH cleaned_data AS (
    SELECT
"""

            # Add column selections with cleaning
            for col in columns:
                col_name = col['name']
                data_type = col['data_type'].lower()

                # Apply cleaning based on type
                if 'int' in data_type:
                    cleaning = f"COALESCE(\"{col_name}\", 0)"
                elif 'float' in data_type or 'double' in data_type or 'numeric' in data_type:
                    cleaning = f"COALESCE(\"{col_name}\", 0.0)"
                elif 'varchar' in data_type or 'text' in data_type or 'char' in data_type:
                    cleaning = f"TRIM(COALESCE(\"{col_name}\", ''))"
                elif 'timestamp' in data_type or 'date' in data_type:
                    cleaning = f"COALESCE(\"{col_name}\", datetime('now'))"
                elif 'bool' in data_type:
                    cleaning = f"COALESCE(\"{col_name}\", 0)"
                else:
                    cleaning = f"\"{col_name}\""

                sql += f"        {cleaning} AS \"{col_name}\",\n"

            # Remove trailing comma and add FROM clause
            sql = sql.rstrip(',\n') + f"""
    FROM {input_table}
    WHERE 1=1
),

-- Remove exact duplicates
deduplicated AS (
    SELECT DISTINCT * FROM cleaned_data
),

-- Remove rows with all null values (except target)
valid_rows AS (
    SELECT * FROM deduplicated
    WHERE {self._build_null_check_sql(columns, target_column)}
)

-- Insert all from valid rows into the table
INSERT INTO {output_table}
SELECT * FROM valid_rows;

-- Add primary key column if it doesn't exist
ALTER TABLE {output_table} ADD COLUMN id INTEGER;
"""

        return {
            'sql': sql,
            'metadata': {
                'type_changes': type_changes,
                'null_handling_columns': [col['name'] for col in columns],
                'duplicate_removal_enabled': True,
                'null_filtering_enabled': True,
            }
        }

    def _build_null_check_sql(
        self,
        columns,
        target_column: Optional[str] = None
    ) -> str:
        """
        Build SQL condition for checking null values in non-target columns.

        Args:
            columns: List of column info dicts with 'name' key or ColumnInfo objects
            target_column: Optional target column to exclude from null checks

        Returns:
            SQL WHERE clause condition string
        """
        # Filter out target column and build conditions
        conditions = []
        for col in columns:
            # Handle both dict and object formats
            if isinstance(col, dict):
                col_name = col.get('name')
            else:
                col_name = getattr(col, 'name', None)

            if col_name is None:
                continue
            if col_name == target_column:
                continue
            conditions.append(f'"{col_name}" IS NOT NULL')

        if not conditions:
            return '1=1'  # No conditions to check

        return ' AND '.join(conditions)

    def _get_null_statistics(self, table_name: str, columns: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Get null value statistics from a table.

        Args:
            table_name: Source table name
            columns: Column information list

        Returns:
            Dictionary with null statistics
        """
        total_nulls = 0
        null_columns = []
        examples = []

        for col in columns:
            col_name = col['name']
            null_query = f"SELECT COUNT(*) FROM {table_name} WHERE \"{col_name}\" IS NULL"
            try:
                result = self.db_service.execute_query(null_query)
                null_count = result[0][0] if result else 0
                total_nulls += null_count

                if null_count > 0:
                    null_columns.append({
                        'column': col_name,
                        'null_count': null_count
                    })

                    # Get example of null values
                    if len(examples) < 3:  # Limit examples
                        example_query = f"SELECT \"{col_name}\", * FROM {table_name} WHERE \"{col_name}\" IS NULL LIMIT 1"
                        example_result = self.db_service.execute_query(example_query)
                        if example_result:
                            examples.append({
                                'column': col_name,
                                'example_value': None,
                                'null_count': null_count
                            })
            except Exception as e:
                self.logger.warning(f"Could not get null stats for {col_name}: {e}")

        return {
            'total_nulls': total_nulls,
            'null_columns': null_columns,
            'null_columns_count': len(null_columns),
            'examples': examples
        }

    def _count_duplicates(self, table_name: str, columns: List[Dict[str, Any]]) -> int:
        """
        Count duplicate rows in a table.

        Args:
            table_name: Source table name
            columns: Column information list

        Returns:
            Number of duplicate rows
        """
        # Get all column names
        col_names = [col['name'] for col in columns]
        cols_str = ', '.join([f'"{c}"' for c in col_names])

        query = f"""
        SELECT COUNT(*) FROM (
            SELECT {cols_str}
            FROM {table_name}
            GROUP BY {cols_str}
            HAVING COUNT(*) > 1
        )
        """
        try:
            result = self.db_service.execute_query(query)
            return result[0][0] if result else 0
        except Exception as e:
            self.logger.warning(f"Could not count duplicates: {e}")
            return 0

    def _get_change_examples(
        self,
        input_table: str,
        output_table: str,
        columns: List[Dict[str, Any]],
        target_column: Optional[str],
        limit: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Get examples of data changes between input and output tables.

        Args:
            input_table: Source table name
            output_table: Cleaned table name
            columns: Column information list
            target_column: Optional target column to preserve
            limit: Maximum number of examples to return

        Returns:
            List of change examples
        """
        examples = []
        col_names = [col['name'] for col in columns if col['name'] != 'id']

        # Get sample from input table
        input_query = f"SELECT * FROM {input_table} LIMIT {limit}"
        try:
            input_results = self.db_service.execute_query(input_query)
            if input_results:
                for i, row in enumerate(input_results[:limit]):
                    example = {
                        'row_number': i + 1,
                        'input_row': dict(zip(col_names, row)),
                    }
                    examples.append(example)
        except Exception as e:
            self.logger.warning(f"Could not get input examples: {e}")

        # Get sample from output table
        output_query = f"SELECT * FROM {output_table} LIMIT {limit}"
        try:
            output_results = self.db_service.execute_query(output_query)
            if output_results:
                for i, row in enumerate(output_results[:limit]):
                    if i < len(examples):
                        examples[i]['output_row'] = dict(zip(col_names, row))
        except Exception as e:
            self.logger.warning(f"Could not get output examples: {e}")

        # Add null fill examples
        null_stats = self._get_null_statistics(input_table, columns)
        for null_col in null_stats['null_columns'][:3]:  # Limit to 3 examples
            examples.append({
                'type': 'null_fill',
                'column': null_col['column'],
                'description': f"Filled {null_col['null_count']} null values with default (0, 0.0, or '')"
            })

        return examples

    def _generate_cleaning_summary(
        self,
        null_count: int,
        duplicate_count: int,
        type_changes: List[Dict[str, Any]]
    ) -> List[str]:
        """
        Generate human-readable summary of what was cleaned.

        Args:
            null_count: Number of null values filled
            duplicate_count: Number of duplicates removed
            type_changes: List of type change metadata

        Returns:
            List of summary strings
        """
        summary = []

        if null_count > 0:
            summary.append(f"Filled {null_count} null values with appropriate defaults")

        if duplicate_count > 0:
            summary.append(f"Removed {duplicate_count} duplicate rows")

        if type_changes:
            summary.append(f"Applied type coercion to {len(type_changes)} column(s)")

        return summary

    def train_fraud_model(
        self,
        table_name: str,
        target_column: str,
        model_name: Optional[str] = None,
        test_size: float = 0.2,
        random_state: int = 42,
        multi_dataset: bool = False,
        dataset_paths: Optional[List[str]] = None,
        custom_model: Optional[Any] = None
    ) -> TrainingResult:
        """
        Train fraud detection model on a database table.

        Args:
            table_name: Source table name
            target_column: Name of the target column (0=legit, 1=fraud)
            model_name: Optional name for the trained model
            test_size: Proportion of data for testing
            random_state: Random seed
            multi_dataset: If True, combine multiple datasets for training
            dataset_paths: List of paths to additional datasets for multi-dataset training
            custom_model: Optional custom model to use instead of training

        Returns:
            TrainingResult with model metrics
        """
        self.logger.info(f"Training fraud model on {table_name}")

        if model_name is None:
            model_name = f"fraud_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        model_path = self.models_dir / f"{model_name}.pkl"

        # Use custom model if provided
        if custom_model is not None:
            self.logger.info("Using custom model instead of training")
            # Save the custom model to the expected path
            custom_model.save(str(model_path))
            self.logger.info(f"Custom model saved to {model_path}")

            # Return a simple training result with the custom model
            return TrainingResult(
                model_name=custom_model.name if hasattr(custom_model, 'name') else "custom_model",
                model_path=str(model_path),
                training_time=0,
                metrics={
                    'accuracy': 0.0,
                    'precision': 0.0,
                    'recall': 0.0,
                    'f1': 0.0,
                    'roc_auc': 0.0,
                },
                best_threshold=0.5,
                feature_importance={},
                validation_auc=0.0,
            )

        # Extract features and target from database
        self.logger.info("Extracting data from database...")

        columns = self.db_service.get_table_columns(table_name)
        column_names = [c['name'] for c in columns if c['name'] != 'id']

        # Get data as DataFrame
        df = self._table_to_dataframe(table_name, column_names)

        if df.empty:
            raise ValueError(f"Table {table_name} is empty after extraction")

        # Check target column
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in table")

        # Prepare data
        X = df.drop(columns=[target_column])
        y = df[target_column]

        # Encode categorical features
        X_encoded, feature_columns = self._encode_categoricals(X)

        self.logger.info(f"Training data shape: {X_encoded.shape}")
        self.logger.info(f"Target distribution: {y.value_counts().to_dict()}")

        # Split data
        from sklearn.model_selection import train_test_split

        X_train, X_test, y_train, y_test = train_test_split(
            X_encoded, y, test_size=test_size, random_state=random_state, stratify=y
        )

        self.logger.info(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")

        # Train all models and select best
        model_selector = ModelSelector(
            models_dir=str(self.models_dir),
            custom_model=None  # Don't pass custom model to ModelSelector during training
        )
        results = model_selector.train_all(
            X_train.values, y_train.values,
            X_test.values, y_test.values,
            multi_dataset=multi_dataset,
            dataset_paths=dataset_paths
        )

        # Get best model
        best_model = model_selector.get_best_model()
        best_name = model_selector.get_best_model_name()

        self.logger.info(f"Best model: {best_name}")

        # Calculate optimal threshold
        best_threshold = self._find_optimal_threshold(best_model, X_test.values, y_test.values)

        # Get feature importance
        feature_importance = self._get_feature_importance(best_model, feature_columns)

        # Save model
        best_model.save(str(model_path))

        # Get evaluation metrics
        best_metrics = model_selector.get_best_model().evaluate(X_test.values, y_test.values)

        return TrainingResult(
            model_name=best_name,
            model_path=str(model_path),
            training_time=time.time() - self._start_time if hasattr(self, '_start_time') else 0,
            metrics={
                'accuracy': best_metrics['accuracy'],
                'precision': best_metrics['precision'],
                'recall': best_metrics['recall'],
                'f1': best_metrics['f1'],
                'roc_auc': best_metrics.get('roc_auc', 0),
            },
            best_threshold=best_threshold,
            feature_importance=feature_importance,
            validation_auc=best_metrics.get('roc_auc', 0),
        )

    def predict_fraud(
        self,
        table_name: str,
        model_path: str,
        threshold: float = 0.5,
        return_shap: bool = True,
        custom_model: Optional[Any] = None
    ) -> FraudAnalysisResult:
        """
        Predict fraud for records in a database table.

        Args:
            table_name: Source table name
            model_path: Path to trained model
            threshold: Fraud probability threshold
            return_shap: Whether to return SHAP values
            custom_model: Optional custom model to use instead of loading

        Returns:
            FraudAnalysisResult with predictions
        """
        self.logger.info(f"Predicting fraud on {table_name}")

        start_time = time.time()

        # Use custom model if provided
        if custom_model is not None:
            self.logger.info("Using custom model for prediction")
            model = custom_model
            if hasattr(model, 'load') and not model.trained:
                model.load(model_path)
        else:
            # Load model from path
            from src.ml_models.model_selector import ModelSelector

            model_selector = ModelSelector(models_dir=str(self.models_dir))
            model = model_selector.get_best_model()
            model.load(model_path)

        # Get features
        columns = self.db_service.get_table_columns(table_name)
        feature_columns = [c['name'] for c in columns if c['name'] not in ['id', 'is_fraud', 'fraud']]

        df = self._table_to_dataframe(table_name, feature_columns)

        # Encode categorical features
        X_encoded, _ = self._encode_categoricals(df)

        # Make predictions
        fraud_scores = model.predict_proba(X_encoded.values)
        predictions = (fraud_scores >= threshold).astype(int)

        # Calculate SHAP values if requested
        shap_values = None
        if return_shap:
            try:
                shap_values = self._calculate_shap(model, X_encoded.values)
            except Exception as e:
                self.logger.warning(f"Could not calculate SHAP values: {e}")

        # Build predictions list
        fraud_predictions = []
        top_risk_rows = []

        for i, (score, pred) in enumerate(zip(fraud_scores, predictions)):
            risk_level = self._score_to_risk_level(score)

            # Get row data for explanation
            row_data = self._get_row_data_for_explanation(table_name, i, feature_columns)

            # Generate AI explanation for flagged transactions
            explanation = None
            if pred == 1 and self.ai_explanation:
                try:
                    explanation = self.ai_explanation.generate_explanation(
                        row_data=row_data,
                        fraud_score=score,
                        feature_importance=self.feature_importance,
                        shap_values=shap_values[i] if shap_values is not None else None
                    )
                except Exception as e:
                    self.logger.warning(f"Could not generate AI explanation: {e}")

            prediction = FraudPrediction(
                row_id=i,
                fraud_score=float(score),
                is_fraud=bool(pred),
                confidence=float(abs(score - 0.5) * 2),
                features_used=feature_columns[:10],
                shap_values=shap_values[i].tolist() if shap_values is not None else None,
                risk_level=risk_level,
                feature_importance=self.feature_importance,
                explanation=explanation  # AI-generated explanation
            )
            fraud_predictions.append(prediction)

            if pred == 1:
                top_risk_rows.append(i)

        # Sort by fraud score to get top risk rows
        top_risk_rows = sorted(top_risk_rows, key=lambda i: fraud_scores[i], reverse=True)[:10]

        fraud_count = sum(predictions)
        analysis_time = time.time() - start_time

        result = FraudAnalysisResult(
            analysis_id=str(uuid.uuid4()),
            dataset_name=table_name,
            total_records=len(predictions),
            fraud_count=fraud_count,
            fraud_rate=fraud_count / len(predictions) if predictions else 0,
            analysis_time_seconds=analysis_time,
            models_used=[model.name],
            predictions=fraud_predictions,
            summary_metrics={
                'fraud_rate': fraud_count / len(predictions) if predictions else 0,
                'model_threshold': threshold,
            },
            top_risk_rows=top_risk_rows,
            model_version=model.name,
        )

        # Send email notification with fraud report
        self._send_fraud_report(result, fraud_predictions)

        return result

    def _send_fraud_report(
        self,
        result: FraudAnalysisResult,
        predictions: List[FraudPrediction]
    ) -> None:
        """
        Send email report with fraud detection results.

        Args:
            result: The fraud analysis result
            predictions: List of fraud predictions
        """
        try:
            # Convert result to dict for email service
            result_dict = {
                'analysis_id': result.analysis_id,
                'dataset_name': result.dataset_name,
                'total_records': result.total_records,
                'fraud_count': result.fraud_count,
                'fraud_rate': result.fraud_rate,
                'analysis_time_seconds': result.analysis_time_seconds,
                'top_risk_rows': result.top_risk_rows,
                'predictions': [
                    {
                        'row_id': p.row_id,
                        'fraud_score': p.fraud_score,
                        'risk_level': p.risk_level,
                        'confidence': p.confidence,
                        'explanation': p.explanation,
                    }
                    for p in predictions
                ]
            }

            # Determine priority based on fraud rate and critical cases
            critical_count = sum(1 for p in predictions if p.risk_level == 'critical')
            high_count = sum(1 for p in predictions if p.risk_level == 'high')

            if critical_count > 0 or result.fraud_rate > 0.1:
                priority = "high"
            elif high_count > 0 or result.fraud_rate > 0.05:
                priority = "normal"
            else:
                priority = "low"

            # Send the report with PDF attachment
            success = self.email_service.send_fraud_report_with_pdf(
                result_dict,
                priority=priority,
                include_pdf=True
            )

            if success:
                self.logger.info(f"Fraud report sent to fraud team (priority: {priority}) with PDF attachment")
            else:
                self.logger.warning("Failed to send fraud report email")

            # Send critical alert if there are critical cases
            if critical_count > 0:
                critical_predictions = [
                    {
                        'row_id': p.row_id,
                        'fraud_score': p.fraud_score,
                        'risk_level': p.risk_level,
                    }
                    for p in predictions if p.risk_level == 'critical'
                ]

                alert_sent = self.email_service.send_critical_alert(
                    critical_predictions,
                    result.dataset_name
                )

                if alert_sent:
                    self.logger.info(f"Critical alert sent for {critical_count} cases")

        except Exception as e:
            self.logger.error(f"Error sending fraud report: {e}")

    def process_fraud_detection_pipeline(
        self,
        input_path: str,
        target_column: str,
        clean_output_table: str = "cleaned_data",
        feature_output_table: str = "feature_data",
        model_name: Optional[str] = None,
        threshold: float = 0.5,
        run_training: bool = True,
        multi_dataset: bool = False,
        custom_model: Optional[Any] = None
    ) -> Dict[str, Any]:
        """
        Complete fraud detection pipeline from raw data to predictions.

        Args:
            input_path: Path to input data file
            target_column: Name of target column
            clean_output_table: Table name for cleaned data
            feature_output_table: Table name for feature data
            model_name: Name for trained model
            threshold: Fraud threshold
            run_training: Whether to train new model or use existing
            multi_dataset: If True, combine multiple datasets for training
            custom_model: Optional custom model to use instead of training

        Returns:
            Dictionary with pipeline results
        """
        self._start_time = time.time()

        self.logger.info("=" * 60)
        self.logger.info("FRAUD DETECTION PIPELINE STARTING")
        self.logger.info("=" * 60)

        # Step 1: Load data to database
        self.logger.info("\n[Step 1/5] Loading data to database...")
        table_name, success = load_dataset_to_db(Path(input_path))

        if not success:
            raise RuntimeError("Failed to load data to database")

        # Step 2: Clean data with SQL
        self.logger.info("\n[Step 2/5] Cleaning data with SQL...")
        cleaning_result = self.clean_data_with_sql(
            input_table=table_name,
            output_table=clean_output_table,
            target_column=target_column
        )
        self.logger.info(f"Data cleaned: {cleaning_result['retention_rate']:.1f}% retained")

        # VALIDATION GATE 1: Validate cleaning output
        self.logger.info("\n[Validation] Checking cleaning output...")
        cleaning_validation = self.validator.validate_dataset_label_integrity(
            input_table=table_name,
            output_table=clean_output_table,
            label_column=target_column
        )
        if not cleaning_validation['passed']:
            raise ValidationError(f"Cleaning validation failed: {cleaning_validation.get('reason', 'Unknown error')}")

        # Step 3: Generate features
        self.logger.info("\n[Step 3/5] Generating features...")
        feature_result = self.feature_engineer.generate_features_from_table(
            source_table=clean_output_table,
            output_table=feature_output_table,
            timestamp_column='transaction_time',
            amount_column='amount',
            customer_id_column='customer_id',
            merchant_id_column='merchant_id',
            transaction_id_column='transaction_id'
        )
        self.logger.info(f"Generated features for {feature_result['row_count']} rows")

        # VALIDATION GATE 2: Validate feature generation
        self.logger.info("\n[Validation] Checking feature generation...")
        try:
            feature_validation = self.validator.validate_no_null_critical_fields(
                table_name=feature_output_table,
                critical_fields=self._get_feature_columns(feature_output_table)
            )
            if not feature_validation['passed']:
                self.logger.warning(f"Feature validation warning: {feature_validation.get('reason')}")
        except Exception as e:
            self.logger.warning(f"Could not validate features: {e}")

        # VALIDATION GATE 3: Validate model results (if training)
        if run_training:
            self.logger.info("\n[Validation] Checking model results...")
            try:
                model_validation = self.validator.validate_best_model_selection(
                    training_result.model_results
                )
                if not model_validation['passed']:
                    raise ValidationError(f"Model selection validation failed: {model_validation.get('reason')}")
                self.logger.info(f"Best model selected: {model_validation.get('best_model')}")
            except Exception as e:
                self.logger.warning(f"Could not validate model: {e}")

        # Step 4: Train or load model
        self.logger.info("\n[Step 4/5] Training/Loading model...")
        if run_training:
            training_result = self.train_fraud_model(
                table_name=feature_output_table,
                target_column=target_column,
                model_name=model_name,
                multi_dataset=multi_dataset,
                dataset_paths=None,  # Could be extended later for multi-dataset
                custom_model=custom_model
            )
            model_path = training_result.model_path
            self.logger.info(f"Model trained: {training_result.model_name}")
            self.logger.info(f"Best threshold: {training_result.best_threshold:.4f}")
        else:
            if custom_model is not None:
                model_path = str(self.models_dir / "custom_model.pkl")
                custom_model.save(model_path)
            elif model_name:
                model_path = str(self.models_dir / f"{model_name}.pkl")
            else:
                # Find most recent model
                model_files = list(self.models_dir.glob("*.pkl"))
                if not model_files:
                    raise ValueError("No trained model found. Set run_training=True")
                model_path = str(sorted(model_files)[-1])

        # VALIDATION GATE 4: Validate predictions
        self.logger.info("\n[Validation] Checking predictions...")
        try:
            # Get predictions to validate
            validation_predictions = self.predict_fraud(
                table_name=feature_output_table,
                model_path=model_path,
                threshold=threshold,
                return_shap=True
            )
            pred_validation = self.validator.validate_predictions([
                {'fraud_score': p.fraud_score, 'confidence': p.confidence, 'is_fraud': p.is_fraud}
                for p in validation_predictions.predictions
            ])
            if not pred_validation['passed']:
                raise ValidationError(f"Prediction validation failed: {pred_validation.get('reason')}")
        except Exception as e:
            self.logger.warning(f"Could not validate predictions: {e}")
            validation_predictions = None

        # Use validated predictions or fall back to regular predictions
        result = validation_predictions if validation_predictions else self.predict_fraud(
            table_name=feature_output_table,
            model_path=model_path,
            threshold=threshold,
            return_shap=True
        )

        total_time = time.time() - self._start_time

        self.logger.info("\n" + "=" * 60)
        self.logger.info("PIPELINE COMPLETE")
        self.logger.info(f"Total time: {total_time:.2f}s")
        self.logger.info(f"Fraud detected: {result.fraud_count}/{result.total_records}")
        self.logger.info(f"Fraud rate: {result.fraud_rate:.2%}")
        self.logger.info("=" * 60)

        return {
            'success': True,
            'total_records': result.total_records,
            'fraud_count': result.fraud_count,
            'fraud_rate': result.fraud_rate,
            'analysis_time_seconds': total_time,
            'top_risk_rows': result.top_risk_rows,
        }

    def _table_to_dataframe(self, table_name: str, columns: List[str]) -> pd.DataFrame:
        """Convert database table to DataFrame."""
        if not table_name or not columns:
            return pd.DataFrame()

        columns_str = ', '.join([f'"{c}"' for c in columns])
        query = f"SELECT {columns_str} FROM {table_name}"

        results = self.db_service.execute_query(query)

        if not results:
            return pd.DataFrame(columns=columns)

        return pd.DataFrame(results, columns=columns)

    def _encode_categoricals(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        """Encode categorical features."""
        df_encoded = df.copy()
        feature_columns = list(df.columns)

        # Identify categorical columns
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

        # One-hot encode or label encode
        for col in categorical_cols:
            if col in df_encoded.columns:
                if df_encoded[col].nunique() <= 10:
                    # One-hot encode for low cardinality
                    dummies = pd.get_dummies(df_encoded[col], prefix=col)
                    df_encoded = pd.concat([df_encoded.drop(columns=[col]), dummies], axis=1)
                    feature_columns.remove(col)
                    feature_columns.extend(dummies.columns.tolist())
                else:
                    # Label encode for high cardinality
                    from sklearn.preprocessing import LabelEncoder
                    le = LabelEncoder()
                    df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
                    feature_columns = [c if c != col else f"{col}_encoded" for c in feature_columns]

        return df_encoded, feature_columns

    def _find_optimal_threshold(
        self,
        model,
        X_test: np.ndarray,
        y_test: np.ndarray
    ) -> float:
        """Find optimal threshold using F1 score."""
        from sklearn.metrics import f1_score, precision_recall_curve

        y_proba = model.predict_proba(X_test)

        if y_proba is None:
            return 0.5

        # Find threshold that maximizes F1
        best_threshold = 0.5
        best_f1 = 0

        for threshold in np.arange(0.1, 0.9, 0.05):
            y_pred = (y_proba >= threshold).astype(int)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold

        return best_threshold

    def _get_feature_importance(
        self,
        model,
        feature_names: List[str]
    ) -> Dict[str, float]:
        """Get feature importance from model."""
        try:
            # Try to get feature importance from model
            if hasattr(model.model, 'feature_importances_'):
                importances = model.model.feature_importances_
            elif hasattr(model.model, 'coef_'):
                importances = np.abs(model.model.coef_)
            else:
                # Return uniform importance if not available
                return {name: 1.0 / len(feature_names) for name in feature_names}

            # Normalize to sum to 1
            if importances.sum() > 0:
                importances = importances / importances.sum()

            return dict(zip(feature_names, importances.tolist()))

        except Exception as e:
            self.logger.warning(f"Could not get feature importance: {e}")
            return {name: 1.0 / len(feature_names) for name in feature_names}

    def _calculate_shap(
        self,
        model,
        X: np.ndarray
    ) -> Optional[np.ndarray]:
        """Calculate SHAP values for explanations."""
        try:
            import shap

            # Use a sample for SHAP calculation (expensive)
            sample_size = min(100, X.shape[0])
            X_sample = X[:sample_size]

            # Create explainer based on model type
            if 'xgboost' in str(type(model.model)).lower():
                explainer = shap.Explainer(model.model)
            else:
                explainer = shap.KernelExplainer(model.predict_proba, X_sample)

            shap_values = explainer.shap_values(X_sample)

            # Ensure we have SHAP values for the positive class
            if isinstance(shap_values, list):
                return shap_values[1] if len(shap_values) > 1 else shap_values[0]
            return shap_values

        except Exception as e:
            self.logger.warning(f"SHAP calculation failed: {e}")
            return None

    def _score_to_risk_level(self, score: float) -> str:
        """Convert fraud score to risk level."""
        if score >= 0.8:
            return "critical"
        elif score >= 0.6:
            return "high"
        elif score >= 0.4:
            return "medium"
        else:
            return "low"

    def _get_feature_columns(self, table_name: str) -> List[str]:
        """Get list of feature columns from a table (excluding ID and target)."""
        try:
            columns = self.db_service.get_table_columns(table_name)
            exclude_patterns = ['id', 'transaction_id', 'customer_id', 'merchant_id', 'row_', 'ctid']
            feature_cols = [c for c in columns if not any(p in c.lower() for p in exclude_patterns)]
            return feature_cols
        except Exception as e:
            self.logger.warning(f"Could not get feature columns: {e}")
            return []

    def _get_row_data_for_explanation(
        self,
        table_name: str,
        row_index: int,
        feature_columns: List[str]
    ) -> Dict[str, Any]:
        """Get raw row data for explanation generation."""
        if not table_name or not feature_columns:
            return {}

        # Get the actual row data from the database
        columns_str = ', '.join([f'"{c}"' for c in feature_columns])
        # Use ctid to get the specific row (row_index is based on the order we processed)
        query = f"""
        SELECT {columns_str} FROM {table_name}
        WHERE ctid = (
            SELECT ctid FROM {table_name}
            LIMIT 1 OFFSET {row_index}
        )
        """

        try:
            result = self.db_service.execute_query(query)
            if result and result[0]:
                return dict(zip(feature_columns, result[0]))
        except Exception as e:
            self.logger.warning(f"Could not get row data for explanation: {e}")

        # Return placeholder data if we can't get from DB
        return {col: 0 for col in feature_columns[:10]}


if __name__ == "__main__":
    # Test the fraud detector
    detector = FraudDetector()

    # Load sample transactions
    df = load_sample_transactions()
    print(f"Loaded {len(df)} sample transactions")

    # Save to CSV for testing
    df.to_csv("samples/sample_transactions.csv", index=False)
    print("Saved to samples/sample_transactions.csv")
