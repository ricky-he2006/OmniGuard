"""Tests for executor service."""

import time
from pathlib import Path

import pandas as pd
import pytest

from src.services.executor import Executor
from src.models.script_result import ExecutionResult


class TestExecutor:
    """Test cases for script executor."""

    @pytest.fixture
    def executor(self):
        """Create an executor instance."""
        return Executor()

    @pytest.fixture
    def sample_data(self, tmp_path):
        """Create sample input data."""
        path = tmp_path / "input.csv"
        df = pd.DataFrame({
            'name': ['Alice', 'Bob', 'Charlie'],
            'age': [25, 30, 35],
        })
        df.to_csv(path, index=False)
        return path

    @pytest.fixture
    def valid_script(self):
        """Create a valid preprocessing script."""
        return '''
import pandas as pd
import logging

logger = logging.getLogger(__name__)
logger.info("Starting preprocessing")

df = pd.read_csv(input_path)
logger.info(f"Loaded {len(df)} rows")

# Remove duplicates
df = df.drop_duplicates()
logger.info("Removed duplicates")

# Standardize column names
df.columns = [c.lower().replace(' ', '_') for c in df.columns]
logger.info("Standardized column names")

df.to_csv(output_path, index=False)
logger.info(f"Saved {len(df)} rows")
'''

    @pytest.fixture
    def invalid_script(self):
        """Create an invalid Python script."""
        return 'def broken(:'

    @pytest.fixture
    def error_script(self):
        """Create a script that raises an error."""
        return 'raise ValueError("Test error")'

    def test_execute_valid_script(self, executor, sample_data, valid_script, tmp_path):
        """Test executing a valid script."""
        output_path = tmp_path / "output.csv"

        result = executor.execute_script(
            script=valid_script,
            input_path=sample_data,
            output_path=output_path
        )

        assert isinstance(result, ExecutionResult)
        assert result.success is True
        assert result.output_path == output_path
        assert output_path.exists()

    def test_execute_invalid_script(self, executor, sample_data, invalid_script, tmp_path):
        """Test executing invalid Python code."""
        output_path = tmp_path / "output.csv"

        result = executor.execute_script(
            script=invalid_script,
            input_path=sample_data,
            output_path=output_path
        )

        assert isinstance(result, ExecutionResult)
        assert result.success is False
        assert result.error_message is not None

    def test_execute_error_script(self, executor, sample_data, error_script, tmp_path):
        """Test executing a script that raises an error."""
        output_path = tmp_path / "output.csv"

        result = executor.execute_script(
            script=error_script,
            input_path=sample_data,
            output_path=output_path
        )

        assert isinstance(result, ExecutionResult)
        assert result.success is False

    def test_execution_logs(self, executor, sample_data, valid_script, tmp_path):
        """Test that execution logs are captured."""
        output_path = tmp_path / "output.csv"

        result = executor.execute_script(
            script=valid_script,
            input_path=sample_data,
            output_path=output_path
        )

        assert len(result.logs) > 0
        assert result.execution_time >= 0

    def test_output_file_created(self, executor, sample_data, valid_script, tmp_path):
        """Test that output file is created."""
        output_path = tmp_path / "output.csv"

        executor.execute_script(
            script=valid_script,
            input_path=sample_data,
            output_path=output_path
        )

        assert output_path.exists()
        output_df = pd.read_csv(output_path)
        assert len(output_df) == 3  # Same number of rows

    def test_extract_transformations(self, executor):
        """Test transformation extraction from logs."""
        logs = [
            "Started processing",
            "Dropped column with high nulls",
            "Filled null values",
            "Removed duplicates",
            "Standardized column names",
        ]

        transformations = executor._extract_transformations(logs)

        assert len(transformations) > 0
        assert any('dropped' in t.lower() for t in transformations)

    def test_backup_and_restore(self, executor, sample_data, tmp_path):
        """Test backup creation and restoration."""
        # Create backup
        backup_path = executor._create_backup(sample_data)

        assert backup_path is not None
        assert backup_path.exists()

        # Modify original
        modified_content = "modified"
        sample_data.write_text(modified_content)

        # Restore
        executor._restore_backup(backup_path, sample_data)

        # Verify restored
        restored_content = sample_data.read_text()
        assert "modified" not in restored_content

    def test_timeout_handling(self, executor, sample_data, tmp_path):
        """Test that execution respects timeout."""
        # Script with sleep
        slow_script = '''
import time
time.sleep(5)
df = pd.read_csv(input_path)
df.to_csv(output_path, index=False)
'''
        output_path = tmp_path / "output.csv"

        result = executor.execute_script(
            script=slow_script,
            input_path=sample_data,
            output_path=output_path,
            timeout=1  # 1 second timeout
        )

        assert isinstance(result, ExecutionResult)
        assert result.success is False
        assert "timed out" in result.error_message.lower() or "timeout" in result.error_message.lower()