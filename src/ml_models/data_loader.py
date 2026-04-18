"""Data loader utility for flexible dataset handling."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder


class DataLoader:
    """Flexible data loader for ML models."""

    def __init__(self):
        """Initialize the data loader."""
        self.data = None
        self.features = None
        self.target = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_columns = None
        self.target_column = None

    def load_csv(self, filepath: str) -> pd.DataFrame:
        """
        Load data from CSV file.

        Args:
            filepath: Path to CSV file

        Returns:
            DataFrame with loaded data
        """
        self.data = pd.read_csv(filepath)
        return self.data

    def load_excel(self, filepath: str, sheet_name: Optional[str] = None) -> pd.DataFrame:
        """
        Load data from Excel file.

        Args:
            filepath: Path to Excel file
            sheet_name: Sheet name to load (None for first sheet)

        Returns:
            DataFrame with loaded data
        """
        self.data = pd.read_excel(filepath, sheet_name=sheet_name)
        return self.data

    def load_json(self, filepath: str) -> pd.DataFrame:
        """
        Load data from JSON file.

        Args:
            filepath: Path to JSON file

        Returns:
            DataFrame with loaded data
        """
        self.data = pd.read_json(filepath)
        return self.data

    def load_from_dict(self, data: Dict[str, Any]) -> pd.DataFrame:
        """
        Load data from dictionary.

        Args:
            data: Dictionary with column names as keys

        Returns:
            DataFrame with loaded data
        """
        self.data = pd.DataFrame(data)
        return self.data

    def load_from_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Load data from existing DataFrame.

        Args:
            df: DataFrame to load

        Returns:
            The input DataFrame
        """
        self.data = df.copy()
        return self.data

    def set_target(self, target_column: str) -> None:
        """
        Set the target column for supervised learning.

        Args:
            target_column: Name of the target column
        """
        self.target_column = target_column

    def prepare_features(self, 
                        feature_columns: Optional[List[str]] = None,
                        drop_columns: Optional[List[str]] = None,
                        categorical_columns: Optional[List[str]] = None,
                        normalize: bool = True) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Prepare features for training.

        Args:
            feature_columns: List of feature column names (None for all except target)
            drop_columns: List of columns to drop
            categorical_columns: List of categorical columns to encode
            normalize: Whether to normalize features

        Returns:
            Tuple of (features, target) arrays
        """
        if self.data is None:
            raise ValueError("No data loaded. Call load_* method first.")

        df = self.data.copy()

        # Drop columns
        if drop_columns:
            df = df.drop(columns=drop_columns, errors='ignore')

        # Select feature columns
        if feature_columns is None:
            if self.target_column:
                feature_columns = [col for col in df.columns if col != self.target_column]
            else:
                feature_columns = list(df.columns)

        # Encode categorical columns
        if categorical_columns:
            for col in categorical_columns:
                if col in df.columns:
                    df[col] = self.label_encoder.fit_transform(df[col].astype(str))

        # Extract features
        X = df[feature_columns].values

        # Handle missing values
        X = np.nan_to_num(X, nan=0.0)

        # Normalize features
        if normalize:
            X = self.scaler.fit_transform(X)

        # Store feature columns
        self.feature_columns = feature_columns

        # Extract target if available
        y = None
        if self.target_column and self.target_column in df.columns:
            y = df[self.target_column].values
            # Encode target if categorical
            if y.dtype == 'object':
                y = self.label_encoder.fit_transform(y)

        return X, y

    def split_data(self, 
                   test_size: float = 0.2,
                   random_state: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Split data into train and test sets.

        Args:
            test_size: Proportion of data for testing
            random_state: Random seed

        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        if self.data is None:
            raise ValueError("No data loaded. Call load_* method first.")

        X, y = self.prepare_features()

        return train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y if y is not None else None
        )

    def get_shape(self) -> Tuple[int, int]:
        """Get data shape."""
        if self.data is None:
            raise ValueError("No data loaded.")
        return self.data.shape

    def get_columns(self) -> List[str]:
        """Get column names."""
        if self.data is None:
            raise ValueError("No data loaded.")
        return list(self.data.columns)

    def get_summary(self) -> Dict[str, Any]:
        """Get data summary."""
        if self.data is None:
            raise ValueError("No data loaded.")

        numeric_cols = self.data.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = self.data.select_dtypes(include=['object']).columns.tolist()

        return {
            'rows': len(self.data),
            'columns': len(self.data.columns),
            'numeric_columns': numeric_cols,
            'categorical_columns': categorical_cols,
            'missing_values': self.data.isnull().sum().to_dict(),
        }
