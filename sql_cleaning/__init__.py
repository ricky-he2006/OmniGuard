"""
SQL Data Cleaning Module for OmniGuard Fraud Detection System.

This module provides SQL-based data cleaning capabilities using PostgreSQL-compatible
queries to clean and prepare fraud detection datasets for machine learning.

Key Features:
- Automated schema detection and normalization
- Missing value handling via SQL
- Outlier detection and removal using SQL window functions
- Data type coercion and standardization
- Consistent feature engineering via SQL
"""

from .cleaner import SQLDataCleaner
from .validator import SQLDataValidator
from .engine import SQLEngine
from .transformations import TransformationRegistry

__all__ = [
    "SQLDataCleaner",
    "SQLDataValidator",
    "SQLEngine",
    "TransformationRegistry",
]
