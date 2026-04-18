"""LLM-based SQL pipeline generator for data cleaning and feature engineering."""

import logging
import re
from typing import Any, Dict, List, Optional

from src.services.llm_client import LLMClient
from src.config import config

logger = logging.getLogger(__name__)


class SQLGenerationError(Exception):
    """Custom exception for SQL generation errors."""
    pass


class SQLGenerator:
    """
    Generate SQL pipelines using an LLM for data cleaning and feature engineering.

    The generator creates ANSI-compliant SQL (PostgreSQL-compatible) for:
    - Data type coercion
    - Null handling
    - Deduplication
    - Outlier filtering
    - Feature engineering
    """

    def __init__(self, llm_client: Optional[LLMClient] = None, use_finetuned: bool = True):
        """
        Initialize the SQL generator.

        Args:
            llm_client: LLM client for SQL generation
            use_finetuned: Use fine-tuned model if available
        """
        self.llm = llm_client or LLMClient()
        self.use_finetuned = use_finetuned
        self.model_path = config.FINETUNED_LLM_MODEL_PATH if use_finetuned else None

        self.logger = logging.getLogger(self.__class__.__name__)

        # Prompt templates
        self.cleaning_prompt_template = """You are an expert SQL data engineer. Generate a complete, production-ready SQL cleaning pipeline for the following dataset.

Dataset Information:
- Schema: {schema}
- Issues: {issues}
- Target Column: {target_column}

Requirements:
1. Handle data type coercion using CAST and TRY_CAST
2. Handle null values with COALESCE or filtering
3. Remove duplicates using window functions
4. Filter outliers using statistical methods (Z-score or IQR)
5. Normalize text fields (lowercase, strip whitespace)
6. Convert timestamps to consistent format
7. Ensure output is ML-ready (numeric features, no nulls in critical fields)

Output Format:
- Use CTEs (WITH clauses) for composable transformations
- Include comments explaining each step
- Use PostgreSQL-compatible syntax
- Final SELECT should output all columns

SQL Pipeline:
"""
        self.feature_prompt_template = """You are an expert SQL data engineer. Generate feature engineering SQL for fraud detection.

Source Table: {source_table}
Schema: {schema}
Target Column: {target_column}
Task: Generate features for fraud detection

Requirements:
1. Time-based features (hour, day_of_week, is_weekend)
2. Aggregation features (count, sum, avg by customer/merchant)
3. Ratio features (amount/avg_amount, velocity)
4. Risk score features based on categorical values
5. Window features (rolling averages, cumulative sums)

Output Format:
- Use CTEs for incremental feature building
- Include comments for each feature
- Output table with all original columns plus new features
- PostgreSQL-compatible syntax

SQL Pipeline:
"""
        self.validation_prompt_template = """You are an expert SQL validator. Generate SQL validation queries for the cleaned dataset.

Input Table: {input_table}
Output Table: {output_table}
Target Column: {target_column}

Validation Requirements:
1. Data retention (output should have at least 90% of input rows)
2. No nulls in critical columns (target, primary keys)
3. Type consistency (output types match expected)
4. No duplicates introduced

Generate validation SQL:
"""

    def generate_cleaning_sql(
        self,
        schema: Dict[str, str],
        issues: List[str],
        target_column: Optional[str] = None
    ) -> str:
        """
        Generate SQL cleaning pipeline.

        Args:
            schema: Column name to type mapping
            issues: List of data issues to address
            target_column: Optional target column name

        Returns:
            SQL cleaning pipeline
        """
        # Build schema description
        schema_desc = "\n".join([f"- {col}: {dtype}" for col, dtype in schema.items()])
        issues_desc = "\n".join([f"- {issue}" for issue in issues]) if issues else "No major issues"

        prompt = self.cleaning_prompt_template.format(
            schema=schema_desc,
            issues=issues_desc,
            target_column=target_column or "Not specified"
        )

        try:
            sql = self.llm.generate_sql(prompt)
            self.logger.info("SQL cleaning pipeline generated successfully")
            return self._extract_sql(sql)
        except Exception as e:
            self.logger.warning(f"LLM SQL generation failed: {e}, using rule-based fallback")
            return RuleBasedSQLGenerator.generate_cleaning_sql(schema, issues, target_column)

    def generate_feature_sql(
        self,
        source_table: str,
        schema: Dict[str, str],
        target_column: Optional[str] = None
    ) -> str:
        """
        Generate feature engineering SQL.

        Args:
            source_table: Source table name
            schema: Column types
            target_column: Optional target column

        Returns:
            Feature engineering SQL
        """
        schema_desc = "\n".join([f"- {col}: {dtype}" for col, dtype in schema.items()])

        prompt = self.feature_prompt_template.format(
            source_table=source_table,
            schema=schema_desc,
            target_column=target_column or "Not specified"
        )

        try:
            sql = self.llm.generate_sql(prompt)
            self.logger.info("Feature engineering SQL generated successfully")
            return self._extract_sql(sql)
        except Exception as e:
            self.logger.warning(f"LLM feature SQL generation failed: {e}, using rule-based fallback")
            return RuleBasedSQLGenerator.generate_feature_sql(source_table, schema, target_column)

    def generate_validation_sql(
        self,
        input_table: str,
        output_table: str,
        target_column: str
    ) -> str:
        """
        Generate validation SQL queries.

        Args:
            input_table: Input table name
            output_table: Output table name
            target_column: Target column name

        Returns:
            Validation SQL queries
        """
        prompt = self.validation_prompt_template.format(
            input_table=input_table,
            output_table=output_table,
            target_column=target_column
        )

        try:
            sql = self.llm.generate_sql(prompt)
            self.logger.info("Validation SQL generated successfully")
            return self._extract_sql(sql)
        except Exception as e:
            self.logger.warning(f"LLM validation SQL generation failed: {e}, using rule-based fallback")
            return self._generate_validation_rules(source_table, target_column)

    def _extract_sql(self, text: str) -> str:
        """
        Extract SQL code from LLM response.

        Args:
            text: LLM response text

        Returns:
            Extracted SQL code
        """
        # Try to find SQL in markdown code blocks
        sql_patterns = [
            r'```sql\s*\n(.*?)\n```',      # ```sql ... ```
            r'```postgres\s*\n(.*?)\n```', # ```postgres ... ```
            r'```\s*\n(.*?)\n```',          # ``` ... ```
        ]

        for pattern in sql_patterns:
            match = re.search(pattern, text, re.DOTALL)
            if match:
                return match.group(1).strip()

        # If no code blocks, try to find SQL-like text
        lines = text.split('\n')
        sql_lines = []
        for line in lines:
            stripped = line.strip()
            if stripped.upper().startswith(('SELECT', 'WITH', 'INSERT', 'UPDATE', 'DELETE', 'CREATE', 'DROP', 'ALTER')):
                sql_lines.append(stripped)
            elif stripped.startswith('--') or stripped.startswith('#'):
                # Keep comments
                sql_lines.append(stripped)
            elif stripped in ('', '\t'):
                continue
            elif sql_lines:
                # Continue adding lines that are part of a query
                sql_lines.append(stripped)

        if sql_lines:
            # Remove trailing comments that are on their own line
            while sql_lines and sql_lines[-1].strip().startswith('--'):
                sql_lines.pop()
            return '\n'.join(sql_lines)

        # Fallback: return the whole text
        return text

    def generate_pipeline(
        self,
        schema: Dict[str, str],
        issues: List[str],
        target_column: Optional[str] = None
    ) -> Dict[str, str]:
        """
        Generate a complete data cleaning and feature pipeline.

        Args:
            schema: Column types
            issues: Data issues
            target_column: Target column

        Returns:
            Dictionary with cleaning SQL and feature SQL
        """
        cleaning_sql = self.generate_cleaning_sql(schema, issues, target_column)
        feature_sql = self.generate_feature_sql("cleaned_data", schema, target_column)

        return {
            'cleaning': cleaning_sql,
            'features': feature_sql
        }

    def _generate_validation_rules(self, output_table: str, target_column: str) -> str:
        """Generate rule-based validation SQL."""
        return f"""
-- Validation queries for {output_table}
-- 1. Check data retention
SELECT 'retention_check' as check_name,
       (SELECT COUNT(*) FROM {output_table}) * 100.0 /
       NULLIF((SELECT COUNT(*) FROM {output_table}), 0) as retention_pct;

-- 2. Check for nulls in target column
SELECT 'null_check' as check_name,
       COUNT(*) as null_count
FROM {output_table}
WHERE {target_column} IS NULL;

-- 3. Check type consistency
SELECT 'type_check' as check_name,
       column_name, data_type
FROM information_schema.columns
WHERE table_name = '{output_table}';
"""


class RuleBasedSQLGenerator:
    """
    Fallback rule-based SQL generator when LLM is unavailable.
    Generates PostgreSQL-compatible SQL with CTEs, window functions, and IQR outlier handling.
    """

    @staticmethod
    def _escape_column_name(col: str) -> str:
        """Escape column name for SQL."""
        # Quote column names that might have issues
        if not col.isidentifier() or col.upper() in ('SELECT', 'FROM', 'WHERE', 'AND', 'OR', 'NOT', 'ORDER', 'BY', 'ASC', 'DESC', 'LIMIT', 'OFFSET'):
            return f'"{col}"'
        return col

    @staticmethod
    def _standardize_column_name(col: str) -> str:
        """Standardize column name to lowercase with underscores."""
        # Replace spaces and special chars with underscores
        standardized = re.sub(r'[\s\-\.]+', '_', col.strip())
        # Convert to lowercase
        standardized = standardized.lower()
        # Remove multiple underscores
        standardized = re.sub(r'_+', '_', standardized)
        # Remove leading/trailing underscores
        standardized = standardized.strip('_')
        # If empty or starts with number, prefix with underscore
        if not standardized or standardized[0].isdigit():
            standardized = f"_{standardized}"
        return standardized

    @staticmethod
    def generate_cleaning_sql(
        schema: Dict[str, str],
        issues: List[str],
        target_column: Optional[str] = None
    ) -> str:
        """
        Generate SQL cleaning pipeline using rules.

        Args:
            schema: Column types
            issues: Data issues
            target_column: Target column

        Returns:
            SQL cleaning pipeline with CTEs
        """
        sql_parts = []

        # Get column names (standardized)
        columns = list(schema.keys())
        escaped_columns = [RuleBasedSQLGenerator._escape_column_name(col) for col in columns]
        standardized_columns = [RuleBasedSQLGenerator._standardize_column_name(col) for col in columns]

        sql_parts.append("-- SQL Cleaning Pipeline (Rule-Based)")
        sql_parts.append("-- Generated for PostgreSQL-compatible database")
        sql_parts.append("")

        # CTE 1: Load and type-coerce data
        sql_parts.append("WITH source_data AS (")
        sql_parts.append("    SELECT")
        for i, (col, dtype) in enumerate(schema.items()):
            escaped_col = RuleBasedSQLGenerator._escape_column_name(col)
            standardized_col = RuleBasedSQLGenerator._standardize_column_name(col)
            if 'INT' in dtype.upper() or 'BIGINT' in dtype.upper():
                sql_parts.append(f"        TRY_CAST({escaped_col} AS BIGINT) AS {standardized_col}{',' if i < len(schema) - 1 else ''}")
            elif 'FLOAT' in dtype.upper() or 'DECIMAL' in dtype.upper() or 'REAL' in dtype.upper():
                sql_parts.append(f"        TRY_CAST({escaped_col} AS DOUBLE PRECISION) AS {standardized_col}{',' if i < len(schema) - 1 else ''}")
            elif 'VARCHAR' in dtype.upper() or 'TEXT' in dtype.upper() or 'CHAR' in dtype.upper():
                sql_parts.append(f"        TRIM(LOWER(CAST({escaped_col} AS TEXT))) AS {standardized_col}{',' if i < len(schema) - 1 else ''}")
            elif 'TIMESTAMP' in dtype.upper() or 'DATE' in dtype.upper() or 'TIME' in dtype.upper():
                sql_parts.append(f"        TRY_CAST({escaped_col} AS TIMESTAMP) AS {standardized_col}{',' if i < len(schema) - 1 else ''}")
            else:
                sql_parts.append(f"        CAST({escaped_col} AS TEXT) AS {standardized_col}{',' if i < len(schema) - 1 else ''}")
        sql_parts.append("    FROM raw_data")
        sql_parts.append("),")

        # CTE 2: Remove duplicates using window functions
        sql_parts.append("deduplicated AS (")
        sql_parts.append("    SELECT *,")
        sql_parts.append("           ROW_NUMBER() OVER (PARTITION BY " + ", ".join(standardized_columns) + " ORDER BY " + standardized_columns[0] + " ASC) AS row_num")
        sql_parts.append("    FROM source_data")
        sql_parts.append("),")

        # CTE 3: Handle nulls with COALESCE
        sql_parts.append("with_null_handling AS (")
        sql_parts.append("    SELECT")
        for i, (col, dtype) in enumerate(schema.items()):
            standardized_col = RuleBasedSQLGenerator._standardize_column_name(col)
            if 'INT' in dtype.upper() or 'BIGINT' in dtype.upper() or 'FLOAT' in dtype.upper() or 'DECIMAL' in dtype.upper():
                # For numeric columns, use COALESCE with 0 or median-like placeholder
                sql_parts.append(f"        COALESCE({standardized_col}, 0) AS {standardized_col}{',' if i < len(schema) - 1 else ''}")
            else:
                # For text columns, use empty string
                sql_parts.append(f"        COALESCE({standardized_col}, '') AS {standardized_col}{',' if i < len(schema) - 1 else ''}")
        sql_parts.append("    FROM deduplicated")
        sql_parts.append("    WHERE row_num = 1")
        sql_parts.append("),")

        # CTE 4: Handle outliers using IQR method for numeric columns
        sql_parts.append("outlier_stats AS (")
        sql_parts.append("    SELECT")
        numeric_cols = [RuleBasedSQLGenerator._standardize_column_name(col) for col, dtype in schema.items()
                       if 'INT' in dtype.upper() or 'BIGINT' in dtype.upper() or 'FLOAT' in dtype.upper() or 'DECIMAL' in dtype.upper() or 'REAL' in dtype.upper()]
        if numeric_cols:
            for i, col in enumerate(numeric_cols):
                sql_parts.append(f"        PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY {col}) AS {col}_q1,")
                sql_parts.append(f"        PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY {col}) AS {col}_q3")
                if i < len(numeric_cols) - 1:
                    sql_parts[-1] = sql_parts[-1].rstrip(',')  # Remove trailing comma for all but last
        else:
            sql_parts.append("        0 AS dummy_col")
        sql_parts.append("    FROM with_null_handling")
        sql_parts.append("),")

        sql_parts.append("with_outlier_filtering AS (")
        sql_parts.append("    SELECT w.*")
        sql_parts.append("    FROM with_null_handling w")
        if numeric_cols:
            sql_parts.append("    CROSS JOIN outlier_stats o")
            sql_parts.append("    WHERE")
            where_clauses = []
            for col in numeric_cols:
                where_clauses.append(f"    {col} >= (o.{col}_q1 - 1.5 * (o.{col}_q3 - o.{col}_q1))")
                where_clauses.append(f"    AND {col} <= (o.{col}_q3 + 1.5 * (o.{col}_q3 - o.{col}_q1))")
            # Join with AND for each column
            sql_parts.append("    " + " AND ".join([c.replace("    ", "") for c in where_clauses]))
        sql_parts.append(")")

        # Final SELECT
        sql_parts.append("")
        sql_parts.append("-- Final output with cleaned data")
        sql_parts.append("SELECT *")
        sql_parts.append("FROM with_outlier_filtering")

        return "\n".join(sql_parts)

    @staticmethod
    def generate_feature_sql(
        source_table: str,
        schema: Dict[str, str],
        target_column: Optional[str] = None
    ) -> str:
        """
        Generate feature engineering SQL using rules.

        Args:
            source_table: Source table
            schema: Column types
            target_column: Target column

        Returns:
            Feature engineering SQL
        """
        sql_parts = []

        columns = list(schema.keys())
        numeric_cols = [col for col, dtype in schema.items()
                       if 'INT' in dtype.upper() or 'BIGINT' in dtype.upper() or 'FLOAT' in dtype.upper() or 'DECIMAL' in dtype.upper() or 'REAL' in dtype.upper()]
        text_cols = [col for col, dtype in schema.items()
                    if 'VARCHAR' in dtype.upper() or 'TEXT' in dtype.upper() or 'CHAR' in dtype.upper()]

        sql_parts.append("-- Feature Engineering SQL")
        sql_parts.append(f"-- Source table: {source_table}")
        sql_parts.append("")

        # Get escaped column names
        escaped_cols = [RuleBasedSQLGenerator._escape_column_name(col) for col in columns]
        escaped_numeric = [RuleBasedSQLGenerator._escape_column_name(col) for col in numeric_cols]

        sql_parts.append(f"WITH base_features AS (")
        sql_parts.append(f"    SELECT")

        # Select all original columns
        for i, col in enumerate(columns):
            escaped_col = RuleBasedSQLGenerator._escape_column_name(col)
            sql_parts.append(f"        {escaped_col}{',' if i < len(columns) - 1 else ''}")

        # Time-based features (if timestamp column exists)
        timestamp_cols = [col for col in columns if 'timestamp' in col.lower() or 'time' in col.lower() or 'date' in col.lower()]
        if timestamp_cols:
            ts_col = RuleBasedSQLGenerator._escape_column_name(timestamp_cols[0])
            sql_parts.append(f"        EXTRACT(HOUR FROM {ts_col}) AS hour_of_day,")
            sql_parts.append(f"        EXTRACT(DOW FROM {ts_col}) AS day_of_week,")
            sql_parts.append(f"        CASE WHEN EXTRACT(DOW FROM {ts_col}) IN (0, 6) THEN 1 ELSE 0 END AS is_weekend,")
            sql_parts.append(f"        CASE WHEN EXTRACT(HOUR FROM {ts_col}) BETWEEN 6 AND 18 THEN 1 ELSE 0 END AS is_business_hours,")

        # Aggregation features for numeric columns
        for col in numeric_cols:
            escaped_col = RuleBasedSQLGenerator._escape_column_name(col)
            sql_parts.append(f"        {escaped_col} AS {col},")
            sql_parts.append(f"        {escaped_col} * {escaped_col} AS {col}_squared,")
            sql_parts.append(f"        CASE WHEN {escaped_col} > 0 THEN LOG({escaped_col} + 1) ELSE 0 END AS {col}_log,")
            sql_parts.append(f"        CASE WHEN {escaped_col} > 0 THEN 1.0 / ({escaped_col} + 1) ELSE 0 END AS {col}_inverse,")

        # Remove trailing commas and add FROM
        if timestamp_cols or numeric_cols:
            # Find the last SELECT line and remove trailing comma
            for i in range(len(sql_parts) - 1, -1, -1):
                if ',' in sql_parts[i]:
                    sql_parts[i] = sql_parts[i].rstrip(',')
                    break

        sql_parts.append(f"    FROM {source_table}")
        sql_parts.append(")")
        sql_parts.append("")
        sql_parts.append("SELECT * FROM base_features")

        return "\n".join(sql_parts)
