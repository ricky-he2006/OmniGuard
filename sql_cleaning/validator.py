"""
SQL Data Validator for OmniGuard Fraud Detection System.

Provides validation logic for SQL-cleaned data to ensure data quality
and consistency for machine learning pipelines.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Any, Optional, Tuple

import pandas as pd

from .engine import SQLEngine

logger = logging.getLogger(__name__)


@dataclass
class ValidationRule:
    """A validation rule for data quality."""

    name: str
    description: str
    check_sql: str  # SQL that returns 0 for pass, non-zero for fail
    threshold: float = 0.0  # Maximum allowed failure count/ratio
    is_critical: bool = True  # Whether failure stops processing


@dataclass
class ValidationResult:
    """Result of data validation."""

    passed: bool
    rule_name: str
    message: str
    actual_value: float
    threshold: float
    is_critical: bool


class SQLDataValidator:
    """
    Validator for SQL-cleaned data.

    Checks data quality rules after cleaning operations to ensure
    the data is suitable for machine learning.
    """

    def __init__(self, engine: Optional[SQLEngine] = None):
        """
        Initialize the validator.

        Args:
            engine: SQL engine for validation queries
        """
        self.engine = engine
        self._rules: Dict[str, ValidationRule] = {}
        self._register_default_rules()

    def _register_default_rules(self) -> None:
        """Register default validation rules."""
        # No null values in critical columns
        self._rules["no_nulls_critical"] = ValidationRule(
            name="no_nulls_critical",
            description="No null values in critical columns",
            check_sql="SELECT COUNT(*) FROM {table} WHERE {column} IS NULL",
            threshold=0.0,
            is_critical=True,
        )

        # No null values in any column
        self._rules["no_nulls_any"] = ValidationRule(
            name="no_nulls_any",
            description="No null values in any column",
            check_sql="SELECT COUNT(*) FROM {table} WHERE {column} IS NULL",
            threshold=0.0,
            is_critical=False,
        )

        # Valid data types
        self._rules["valid_types"] = ValidationRule(
            name="valid_types",
            description="All columns have valid data types",
            check_sql="SELECT COUNT(*) FROM {table} WHERE {column} IS NULL OR {column}::text !~ '^[0-9.+-]+$'",
            threshold=0.0,
            is_critical=True,
        )

        # No duplicate primary keys
        self._rules["no_duplicate_keys"] = ValidationRule(
            name="no_duplicate_keys",
            description="No duplicate primary key values",
            check_sql="SELECT COUNT(*) FROM (SELECT {column} FROM {table} GROUP BY {column} HAVING COUNT(*) > 1) t",
            threshold=0.0,
            is_critical=True,
        )

        # Reasonable range for values
        self._rules["reasonable_range"] = ValidationRule(
            name="reasonable_range",
            description="Values are within reasonable range",
            check_sql="SELECT COUNT(*) FROM {table} WHERE {column} < {min_value} OR {column} > {max_value}",
            threshold=0.0,
            is_critical=False,
        )

        # Not all zeros or same value
        self._rules["not_constant"] = ValidationRule(
            name="not_constant",
            description="Column has variation (not all same value)",
            check_sql="""
                SELECT CASE
                    WHEN COUNT(DISTINCT {column}) = 1 THEN 1
                    ELSE 0
                END
                FROM {table}
            """,
            threshold=0.0,
            is_critical=False,
        )

    def validate_table(
        self,
        table: str,
        rules: Optional[List[str]] = None,
        custom_rules: Optional[List[ValidationRule]] = None,
    ) -> Tuple[bool, List[ValidationResult]]:
        """
        Validate a table against specified rules.

        Args:
            table: Table name to validate
            rules: List of rule names to check (uses all if None)
            custom_rules: Additional custom validation rules

        Returns:
            Tuple of (passed, list of results)
        """
        if not self.engine:
            raise ValueError("SQL engine not configured")

        if rules is None:
            rules = list(self._rules.keys())

        results: List[ValidationResult] = []

        # Add custom rules
        if custom_rules:
            for rule in custom_rules:
                self._rules[rule.name] = rule

        # Get schema to iterate over columns
        schema = self.engine.get_table_schema(table)

        # Execute validation rules
        for rule_name in rules:
            rule = self._rules.get(rule_name)
            if not rule:
                logger.warning(f"Unknown validation rule: {rule_name}")
                continue

            result = self._execute_rule(table, rule, schema)
            results.append(result)

        # Determine overall pass/fail
        passed = all(r.passed for r in results if r.is_critical)

        return passed, results

    def _execute_rule(
        self,
        table: str,
        rule: ValidationRule,
        schema: pd.DataFrame,
    ) -> ValidationResult:
        """
        Execute a single validation rule.

        Args:
            table: Table name
            rule: Validation rule to execute
            schema: Table schema

        Returns:
            ValidationResult object
        """
        passed = True
        message = ""
        actual_value = 0.0

        try:
            # Handle column-specific rules
            if "{column}" in rule.check_sql:
                # Check each column
                for col in schema["column_name"]:
                    # Skip non-numeric columns for range checks
                    if rule.name == "reasonable_range" and "numeric" not in str(schema[schema["column_name"] == col]["data_type"].iloc[0]).lower():
                        continue

                    # Build SQL with column
                    sql = rule.check_sql.format(table=table, column=col)

                    # Execute query
                    result = self.engine.execute(sql)
                    actual_value = result.iloc[0, 0] if isinstance(result, pd.DataFrame) else result[0]

                    if actual_value > rule.threshold:
                        passed = False
                        message = f"Rule '{rule.name}' failed for column '{col}': {actual_value} > {rule.threshold}"
                        break
            else:
                # Simple rule without column substitution
                sql = rule.check_sql.format(table=table)
                result = self.engine.execute(sql)
                actual_value = result.iloc[0, 0] if isinstance(result, pd.DataFrame) else result[0]

                if actual_value > rule.threshold:
                    passed = False
                    message = f"Rule '{rule.name}' failed: {actual_value} > {rule.threshold}"

        except Exception as e:
            passed = False
            message = f"Error executing rule '{rule.name}': {str(e)}"

        return ValidationResult(
            passed=passed,
            rule_name=rule.name,
            message=message,
            actual_value=actual_value,
            threshold=rule.threshold,
            is_critical=rule.is_critical,
        )

    def validate_data_quality(
        self,
        table: str,
        target_column: str = "Class",
    ) -> Dict[str, Any]:
        """
        Perform comprehensive data quality validation.

        Args:
            table: Table name
            target_column: Name of the target/label column

        Returns:
            Dictionary with validation results
        """
        if not self.engine:
            raise ValueError("SQL engine not configured")

        results = {
            "passed": False,
            "table": table,
            "target_column": target_column,
            "row_count": 0,
            "column_count": 0,
            "null_counts": {},
            "class_distribution": {},
            "validations": [],
        }

        # Get row count
        count_result = self.engine.execute(f"SELECT COUNT(*) FROM {table}")
        results["row_count"] = int(count_result.iloc[0, 0])

        # Get schema
        schema = self.engine.get_table_schema(table)
        results["column_count"] = len(schema)

        # Check for null values per column
        for col in schema["column_name"]:
            query = f"SELECT COUNT(*) FROM {table} WHERE {col} IS NULL"
            result = self.engine.execute(query)
            null_count = int(result.iloc[0, 0])
            results["null_counts"][col] = null_count

        # Check target column distribution
        if target_column in schema["column_name"]:
            dist_query = f"""
                SELECT {target_column}, COUNT(*) as count
                FROM {table}
                GROUP BY {target_column}
                ORDER BY {target_column}
            """
            dist_result = self.engine.execute(dist_query)
            results["class_distribution"] = dict(
                zip(dist_result[target_column], dist_result["count"])
            )

        # Run validation rules
        passed, validation_results = self.validate_table(table)
        results["passed"] = passed
        results["validations"] = [
            {"rule": r.rule_name, "passed": r.passed, "message": r.message}
            for r in validation_results
        ]

        return results

    def check_imbalance(
        self,
        table: str,
        target_column: str = "Class",
        min_ratio: float = 0.05,
    ) -> Dict[str, Any]:
        """
        Check class imbalance in target column.

        Args:
            table: Table name
            target_column: Target column name
            min_ratio: Minimum acceptable ratio of minority to majority class

        Returns:
            Dictionary with imbalance analysis
        """
        dist_query = f"""
            SELECT {target_column}, COUNT(*) as count
            FROM {table}
            GROUP BY {target_column}
            ORDER BY count DESC
        """
        result = self.engine.execute(dist_query)

        counts = dict(zip(result[target_column], result["count"]))
        total = sum(counts.values())
        max_count = max(counts.values())
        min_count = min(counts.values())
        ratio = min_count / max_count if max_count > 0 else 0

        return {
            "class_counts": counts,
            "total_samples": total,
            "majority_class": max(counts, key=counts.get),
            "minority_class": min(counts, key=counts.get),
            "majority_count": max_count,
            "minority_count": min_count,
            "imbalance_ratio": ratio,
            "is_imbalanced": ratio < min_ratio,
            "recommended_weight": 1.0 / min_count if min_count > 0 else 1.0,
        }
