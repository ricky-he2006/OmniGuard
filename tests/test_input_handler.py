"""Tests for input handler service."""

import json
from pathlib import Path

import pandas as pd
import pytest

from src.services.input_handler import (
    InputHandler,
    load_dataset,
    load_dataset_to_db,
    get_supported_formats,
)


class TestInputHandler:
    """Test cases for input handler."""

    @pytest.fixture
    def sample_csv(self, tmp_path):
        """Create a sample CSV file."""
        path = tmp_path / "test.csv"
        df = pd.DataFrame({
            'name': ['Alice', 'Bob', 'Charlie'],
            'age': [25, 30, 35],
            'salary': [50000.0, 60000.0, 70000.0]
        })
        df.to_csv(path, index=False)
        return path

    @pytest.fixture
    def sample_excel(self, tmp_path):
        """Create a sample Excel file."""
        path = tmp_path / "test.xlsx"
        df = pd.DataFrame({
            'name': ['Alice', 'Bob', 'Charlie'],
            'age': [25, 30, 35],
        })
        df.to_excel(path, index=False)
        return path

    @pytest.fixture
    def sample_json(self, tmp_path):
        """Create a sample JSON file."""
        path = tmp_path / "test.json"
        data = {
            'name': ['Alice', 'Bob', 'Charlie'],
            'age': [25, 30, 35],
        }
        path.write_text(json.dumps(data))
        return path

    def test_get_supported_formats(self):
        """Test getting supported formats."""
        formats = get_supported_formats()
        assert isinstance(formats, list)
        assert "csv" in formats
        assert "xlsx" in formats
        assert "json" in formats

    def test_load_dataset_csv(self, sample_csv):
        """Test loading CSV file."""
        df = load_dataset(sample_csv)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 3
        assert list(df.columns) == ['name', 'age', 'salary']

    def test_load_dataset_excel(self, sample_excel):
        """Test loading Excel file."""
        df = load_dataset(sample_excel)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 3

    def test_load_dataset_json(self, sample_json):
        """Test loading JSON file."""
        df = load_dataset(sample_json)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 3

    def test_load_dataset_nonexistent_file(self):
        """Test loading non-existent file raises error."""
        with pytest.raises(FileNotFoundError):
            load_dataset(Path("/nonexistent/file.csv"))

    def test_load_dataset_unsupported_format(self, tmp_path):
        """Test loading unsupported format raises error."""
        path = tmp_path / "test.txt"
        path.write_text("test")
        with pytest.raises(ValueError, match="Unsupported file format"):
            load_dataset(path)

    def test_input_handler_load_to_db(self, sample_csv, tmp_path):
        """Test InputHandler load method loads into database."""
        handler = InputHandler()
        table_name, success = handler.load(sample_csv)
        assert success is True
        assert table_name is not None
        assert isinstance(table_name, str)

    def test_load_dataset_to_db(self, sample_csv):
        """Test load_dataset_to_db function."""
        table_name, success = load_dataset_to_db(sample_csv)
        assert success is True
        assert table_name is not None
        assert isinstance(table_name, str)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
