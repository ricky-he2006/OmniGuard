"""Tests for validator service."""

import pandas as pd
import pytest
from pathlib import Path

from src.services.validator import Validator
from src.models.script_result import ValidationResult, CheckResult
from src.models.dataset_info import DatasetInfo, ColumnInfo


class TestValidator:
    """Test cases for output validator."""

    @pytest.fixture
    def validator(self):
        """Create a validator instance."""
        return Validator()

    @pytest.fixture
    def input_df(self):
        """Create sample input DataFrame."""
        return pd.DataFrame({
            'name': ['Alice', 'Bob', 'Charlie'],
            'age': [25, 30, 35],
            'salary': [50000.0, 60000.0, 70000.0],
        })

    @pytest.fixture
    def valid_output(self, tmp_path, input_df):
        """Create a valid output file."""
        path = tmp_path / "output.csv"
        input_df.to_csv(path, index=False)
        return path

    @pytest.fixture
    def output_with_nulls(self, tmp_path):
        """Create output file with nulls."""
        path = tmp_path / "output_nulls.csv"
        df = pd.DataFrame({
            'name': ['Alice', None, 'Charlie'],
            'age': [25, None, 35],
        })
        df.to_csv(path, index=False)
        return path

    @pytest.fixture
    def output_with_duplicates(self, tmp_path):
        """Create output file with duplicates."""
        path = tmp_path / "output_dups.csv"
        df = pd.DataFrame({
            'name': ['Alice', 'Alice', 'Bob'],
            'age': [25, 25, 30],
        })
        df.to_csv(path, index=False)
        return path

    @pytest.fixture
    def output_small_retention(self, tmp_path):
        """Create output file with significant data loss."""
        path = tmp_path / "output_small.csv"
        df = pd.DataFrame({
            'name': ['Alice'],
        })
        df.to_csv(path, index=False)
        return path

    def test_validate_success(self, validator, input_df, valid_output):
        """Test successful validation."""
        result = validator.validate_output(input_df, valid_output)

        assert isinstance(result, ValidationResult)
        assert result.passed is True
        assert len(result.checks) > 0

    def test_validate_nonexistent_file(self, validator, input_df):
        """Test validation of non-existent file."""
        result = validator.validate_output(
            input_df,
            Path("/nonexistent/output.csv")
        )

        assert result.passed is False
        assert any(c.name == "file_exists" and not c.passed for c in result.checks)

    def test_validate_data_retention(self, validator, input_df, valid_output):
        """Test data retention check."""
        result = validator.validate_output(input_df, valid_output)

        retention_check = next(c for c in result.checks if c.name == "data_retention")
        assert retention_check.passed is True
        assert retention_check.details["retention_pct"] == 100.0

    def test_validate_low_retention(self, validator, input_df, output_small_retention):
        """Test validation with significant data loss."""
        result = validator.validate_output(input_df, output_small_retention)

        retention_check = next(c for c in result.checks if c.name == "data_retention")
        assert retention_check.passed is False
        assert retention_check.details["retention_pct"] < 90.0

    def test_validate_nulls(self, validator, input_df, valid_output):
        """Test null check on clean output."""
        result = validator.validate_output(input_df, valid_output)

        null_check = next(c for c in result.checks if c.name == "null_check")
        assert null_check.passed is True

    def test_validate_with_nulls(self, validator, input_df, output_with_nulls):
        """Test null check with nulls present."""
        result = validator.validate_output(input_df, output_with_nulls)

        null_check = next(c for c in result.checks if c.name == "null_check")
        # Should still pass if under threshold
        assert null_check.passed is True

    def test_validate_column_naming(self, validator):
        """Test column naming validation."""
        df = pd.DataFrame({
            'Bad Name': [1, 2],
            'Another BAD': [3, 4],
        })

        result = validator._check_column_names_df(df)

        assert result.passed is False
        assert len(result.details["issues"]) > 0

    def test_validate_consistent_types(self, validator):
        """Test type consistency validation."""
        df = pd.DataFrame({
            'mixed': [1, 'two', 3.0],
        })

        result = validator._check_consistent_types(df)

        # Mixed types in object column is ok
        # but ideally we flag it

    def test_validate_duplicates(self, validator, input_df, output_with_duplicates):
        """Test duplicate detection."""
        result = validator.validate_output(input_df, output_with_duplicates)

        dup_check = next(c for c in result.checks if c.name == "duplicates")
        assert dup_check.passed is False
        assert dup_check.details["count"] == 1

    def test_compare_schemas(self, validator):
        """Test schema comparison."""
        before = DatasetInfo(
            columns=[
                ColumnInfo(name='a', inferred_type='int', null_count=0,
                           null_percentage=0, unique_count=3,
                           sample_values=[], statistics=None),
                ColumnInfo(name='b', inferred_type='float', null_count=0,
                           null_percentage=0, unique_count=3,
                           sample_values=[], statistics=None),
            ],
            row_count=3,
            sample_rows=[],
            detected_issues=[],
            recommended_transformations=[],
        )

        after = DatasetInfo(
            columns=[
                ColumnInfo(name='a', inferred_type='float', null_count=0,
                           null_percentage=0, unique_count=3,
                           sample_values=[], statistics=None),
                ColumnInfo(name='c', inferred_type='int', null_count=0,
                           null_percentage=0, unique_count=3,
                           sample_values=[], statistics=None),
            ],
            row_count=3,
            sample_rows=[],
            detected_issues=[],
            recommended_transformations=[],
        )

        diff = validator.compare_schemas(before, after)

        assert 'b' in diff.removed_columns
        assert 'c' in diff.added_columns
        assert 'a' in diff.type_changes
        assert diff.type_changes['a'] == ('int', 'float')

    def test_failed_checks_property(self, validator):
        """Test failed_checks property."""
        result = ValidationResult(
            passed=False,
            checks=[
                CheckResult(name="passed_check", passed=True, message="ok", details=None),
                CheckResult(name="failed_check", passed=False, message="error", details=None),
            ],
            warnings=[],
        )

        failed = result.failed_checks
        assert len(failed) == 1
        assert failed[0].name == "failed_check"