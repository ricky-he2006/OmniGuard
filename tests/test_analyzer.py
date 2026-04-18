"""Tests for analyzer service."""

import numpy as np
import pandas as pd
import pytest

from src.services.analyzer import Analyzer
from src.models.dataset_info import DatasetInfo


class TestAnalyzer:
    """Test cases for dataset analyzer."""

    @pytest.fixture
    def analyzer(self):
        """Create an analyzer instance."""
        return Analyzer()

    @pytest.fixture
    def clean_df(self):
        """Create a clean test DataFrame."""
        return pd.DataFrame({
            'name': ['Alice', 'Bob', 'Charlie', 'Diana'],
            'age': [25, 30, 35, 40],
            'salary': [50000.0, 60000.0, 70000.0, 80000.0],
        })

    @pytest.fixture
    def messy_df(self):
        """Create a messy test DataFrame with various issues."""
        return pd.DataFrame({
            'Name': ['Alice', 'Bob', 'Charlie', 'Alice', 'Alice', 'Bob'],
            'Age': [25, 30, 35, 25, 25, 30],
            'CONSTANT': ['X', 'X', 'X', 'X', 'X', 'X'],
            'High_Nulls': [1, np.nan, np.nan, np.nan, np.nan, np.nan],
            'Outliers': [10, 20, 30, 1000, 10, 20],
        })

    def test_analyze_clean_dataset(self, analyzer, clean_df):
        """Test analyzing a clean dataset."""
        result = analyzer.analyze_dataframe(clean_df)

        assert isinstance(result, DatasetInfo)
        assert result.row_count == 4
        assert len(result.columns) == 3

    def test_column_info_structure(self, analyzer, clean_df):
        """Test that column info has correct structure."""
        result = analyzer.analyze_dataframe(clean_df)

        for col in result.columns:
            assert col.name in ['name', 'age', 'salary']
            assert col.inferred_type in ['object', 'int', 'float']
            assert col.null_count == 0
            assert col.null_percentage == 0.0
            assert col.unique_count > 0
            assert len(col.sample_values) > 0

    def test_numeric_statistics(self, analyzer, clean_df):
        """Test that numeric columns have statistics."""
        result = analyzer.analyze_dataframe(clean_df)

        salary_col = next(c for c in result.columns if c.name == 'salary')
        assert salary_col.statistics is not None
        assert 'min' in salary_col.statistics
        assert 'max' in salary_col.statistics
        assert 'mean' in salary_col.statistics
        assert 'std' in salary_col.statistics

    def test_detect_duplicates(self, analyzer, messy_df):
        """Test duplicate detection."""
        result = analyzer.analyze_dataframe(messy_df)

        duplicate_issues = [i for i in result.detected_issues if 'duplicate' in i.lower()]
        assert len(duplicate_issues) > 0

    def test_detect_constant_column(self, analyzer, messy_df):
        """Test constant column detection."""
        result = analyzer.analyze_dataframe(messy_df)

        constant_issues = [i for i in result.detected_issues if 'constant' in i.lower()]
        assert len(constant_issues) > 0

    def test_detect_high_nulls(self, analyzer, messy_df):
        """Test high null percentage detection."""
        result = analyzer.analyze_dataframe(messy_df)

        null_issues = [i for i in result.detected_issues if 'null' in i.lower()]
        assert len(null_issues) > 0

    def test_detect_outliers(self, analyzer, messy_df):
        """Test outlier detection."""
        result = analyzer.analyze_dataframe(messy_df)

        outlier_issues = [i for i in result.detected_issues if 'outlier' in i.lower()]
        assert len(outlier_issues) > 0

    def test_sample_rows(self, analyzer, clean_df):
        """Test sample rows extraction."""
        result = analyzer.analyze_dataframe(clean_df)

        assert len(result.sample_rows) > 0
        for sample in result.sample_rows:
            assert isinstance(sample, dict)
            assert 'name' in sample
            assert 'age' in sample

    def test_recommended_transformations(self, analyzer, messy_df):
        """Test that recommendations are generated."""
        result = analyzer.analyze_dataframe(messy_df)

        assert len(result.recommended_transformations) > 0

    def test_empty_dataframe(self, analyzer):
        """Test handling of empty DataFrame."""
        df = pd.DataFrame()
        result = analyzer.analyze_dataframe(df)

        assert result.row_count == 0
        assert len(result.columns) == 0

    def test_mixed_types_column(self, analyzer):
        """Test column with mixed types."""
        df = pd.DataFrame({
            'mixed': [1, 'two', 3.0, None],
        })
        result = analyzer.analyze_dataframe(df)

        mixed_col = result.columns[0]
        assert mixed_col.inferred_type == 'object'