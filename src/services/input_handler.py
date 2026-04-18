"""Input handling service for loading datasets into SQL database."""

import json
import logging
from pathlib import Path
from typing import Any, Optional, Tuple
import uuid

import pandas as pd

from src.services.database import DatabaseService
from src.utils.file_utils import FileUtils
from src.utils.security import SecurityUtils

logger = logging.getLogger(__name__)

SUPPORTED_FORMATS = ["csv", "xlsx", "xls", "json", "jsonl"]


def get_supported_formats() -> list[str]:
    """Return list of supported file formats."""
    return SUPPORTED_FORMATS.copy()


def load_dataset(file_path: Path, **kwargs) -> pd.DataFrame:
    """
    Load dataset from file and return as pandas DataFrame.

    Args:
        file_path: Path to the data file
        **kwargs: Additional arguments to pass to pandas readers

    Returns:
        pandas DataFrame with the loaded data

    Raises:
        ValueError: If file format is not supported
        FileNotFoundError: If file doesn't exist
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    extension = file_path.suffix.lower().lstrip(".")

    # Load data based on extension
    if extension == "csv":
        df = pd.read_csv(file_path, **kwargs)
    elif extension in ["xlsx", "xls"]:
        df = pd.read_excel(file_path, **kwargs)
    elif extension == "json":
        df = pd.read_json(file_path, **kwargs)
    elif extension == "jsonl":
        df = pd.read_json(file_path, lines=True, **kwargs)
    else:
        raise ValueError(f"Unsupported file format: {extension}. "
                        f"Supported formats: {', '.join(SUPPORTED_FORMATS)}")

    return df


def load_dataset_to_db(file_path: Path, table_name: Optional[str] = None, db_service=None, **kwargs) -> Tuple[str, bool]:
    """
    Auto-detect format from extension and load dataset into SQL database.

    Args:
        file_path: Path to the data file
        table_name: Optional table name (if not provided, generates a UUID-based name)
        db_service: Optional database service instance (defaults to DatabaseService)
        **kwargs: Additional arguments to pass to pandas readers

    Returns:
        Tuple of (table_name, success_flag)

    Raises:
        ValueError: If file format is not supported
        FileNotFoundError: If file doesn't exist
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    # Generate table name if not provided
    if table_name is None:
        table_name = f"data_{uuid.uuid4().hex[:12]}"

    # Validate table name for security
    if not SecurityUtils.is_valid_table_name(table_name):
        raise ValueError(f"Invalid table name: {table_name}")

    extension = file_path.suffix.lower().lstrip(".")
    logger.info(f"Loading dataset from {file_path} into table {table_name} (format: {extension})")

    # Load data into pandas DataFrame first (for analysis and validation)
    if extension == "csv":
        df = pd.read_csv(file_path, **kwargs)
    elif extension in ["xlsx", "xls"]:
        df = pd.read_excel(file_path, **kwargs)
    elif extension == "json":
        df = pd.read_json(file_path, **kwargs)
    elif extension == "jsonl":
        df = pd.read_json(file_path, lines=True, **kwargs)
    else:
        raise ValueError(f"Unsupported file format: {extension}. "
                        f"Supported formats: {', '.join(SUPPORTED_FORMATS)}")

    # Validate the loaded data
    if df is None or df.empty:
        logger.error(f"Loaded dataset is empty or None: {file_path}")
        return table_name, False

    if len(df.columns) == 0:
        logger.error(f"Loaded dataset has no columns: {file_path}")
        return table_name, False

    # Use provided db_service or create new one
    if db_service is None:
        db_service = _get_db_service()

    try:
        success = db_service.create_table_from_df(table_name, df)
        if success:
            logger.info(f"Successfully loaded dataset into table {table_name}: {len(df)} rows, {len(df.columns)} columns")
            return table_name, True
        else:
            logger.error(f"Failed to load dataset into table {table_name}")
            return table_name, False
    except Exception as e:
        logger.error(f"Error loading dataset into table {table_name}: {e}")
        return table_name, False


def _get_db_service() -> Any:
    """Get database service with fallback to DuckDB."""
    try:
        from src.services.database import DatabaseService
        db = DatabaseService()
        # Test connection by trying a simple query
        db.execute_query("SELECT 1")
        return db
    except Exception as e:
        logger.warning(f"PostgreSQL not available ({e}), using DuckDB fallback")
        from src.services.duckdb_service import DuckDBService
        return DuckDBService()


def validate_input(table_name: str) -> bool:
    """
    Validate that the loaded table in database is usable.

    Args:
        table_name: Name of the table to validate

    Returns:
        True if valid, False otherwise
    """
    if not table_name:
        logger.error("Table name is None or empty")
        return False

    # Try PostgreSQL first, fall back to DuckDB
    try:
        from src.services.database import DatabaseService
        db_service = DatabaseService()
    except Exception:
        from src.services.duckdb_service import DuckDBService
        db_service = DuckDBService()

    try:
        # Check if table exists
        if not db_service.table_exists(table_name):
            logger.error(f"Table does not exist: {table_name}")
            return False

        # Get row count
        # Validate table name for SQL injection prevention
        if not SecurityUtils.is_valid_table_name(table_name):
            raise ValueError(f"Invalid table name: {table_name}")
        row_count_query = f"SELECT COUNT(*) FROM {table_name}"
        row_count_result = db_service.execute_query(row_count_query)
        row_count = row_count_result[0][0] if row_count_result else 0

        if row_count == 0:
            logger.error(f"Table is empty: {table_name}")
            return False

        # Validate table name for SQL injection prevention
        if not SecurityUtils.is_valid_table_name(table_name):
            raise ValueError(f"Invalid table name: {table_name}")

        # Get column count
        column_count_query = f"SELECT COUNT(*) FROM information_schema.columns WHERE table_schema = 'public' AND table_name = '{table_name}'"
        column_count_result = db_service.execute_query(column_count_query)
        column_count = column_count_result[0][0] if column_count_result else 0

        if column_count == 0:
            logger.error(f"Table has no columns: {table_name}")
            return False

        logger.info(f"Validated table {table_name}: {row_count} rows, {column_count} columns")
        return True
    except Exception as e:
        logger.error(f"Error validating table {table_name}: {e}")
        return False


class InputHandler:
    """Handler for loading and validating input datasets."""

    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)

    def load(self, path: Path, table_name: Optional[str] = None, **kwargs) -> Tuple[str, bool]:
        """Load dataset from file into SQL database."""
        return load_dataset_to_db(path, table_name, **kwargs)

    def validate(self, table_name: str) -> bool:
        """Validate loaded table in database."""
        return validate_input(table_name)

    def load_and_validate(self, path: Path, table_name: Optional[str] = None, **kwargs) -> Tuple[str, bool]:
        """Load and validate in one step."""
        return load_dataset_to_db(path, table_name, **kwargs)

    def load_to_dataframe(self, path: Path, **kwargs) -> Optional[pd.DataFrame]:
        """Load dataset from file to pandas DataFrame directly (for local processing)."""
        try:
            path = Path(path)

            if not path.exists():
                raise FileNotFoundError(f"File not found: {path}")

            extension = path.suffix.lower().lstrip(".")
            logger.info(f"Loading dataset from {path} (format: {extension})")

            if extension == "csv":
                df = pd.read_csv(path, **kwargs)
            elif extension in ["xlsx", "xls"]:
                df = pd.read_excel(path, **kwargs)
            elif extension == "json":
                df = pd.read_json(path, **kwargs)
            elif extension == "jsonl":
                df = pd.read_json(path, lines=True, **kwargs)
            else:
                raise ValueError(f"Unsupported file format: {extension}.")

            if df is None or df.empty:
                logger.error(f"Loaded dataset is empty or None: {path}")
                return None

            if len(df.columns) == 0:
                logger.error(f"Loaded dataset has no columns: {path}")
                return None

            logger.info(f"Loaded dataset: {len(df)} rows, {len(df.columns)} columns")
            return df
        except Exception as e:
            logger.error(f"Error loading dataset from {path}: {e}")
            return None