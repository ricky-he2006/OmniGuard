"""
Preprocessing Module for OmniGuard Fraud Detection System.

Provides data preprocessing utilities with GPU acceleration support
via cuDF (RAPIDS) for large-scale fraud detection datasets.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any, Union
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    LabelEncoder,
    OneHotEncoder,
)
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)

# Try to import cuDF for GPU acceleration
try:
    import cudf
    import cupy as cp
    CUDF_AVAILABLE = True
    logger.info("cuDF available - GPU acceleration enabled")
except ImportError:
    CUDF_AVAILABLE = False
    logger.info("cuDF not available - using CPU processing")


@dataclass
class PreprocessingConfig:
    """Configuration for data preprocessing."""

    # Scaling
    scale_numeric: bool = True
    scaler_type: str = "standard"  # standard, minmax, robust

    # Missing value handling
    handle_missing: bool = True
    missing_strategy: str = "mean"  # mean, median, most_frequent, constant

    # Categorical encoding
    encode_categorical: bool = True
    categorical_strategy: str = "onehot"  # onehot, label, frequency

    # Feature engineering
    create_interactions: bool = False
    polynomial_degree: int = 2

    # Outlier handling
    handle_outliers: bool = True
    outlier_method: str = "iqr"  # iqr, zscore, clipping

    # Target encoding
    target_column: Optional[str] = None

    # Random state
    random_state: int = 42


class BasePreprocessor:
    """Base preprocessing class with both CPU and GPU support."""

    def __init__(self, config: Optional[PreprocessingConfig] = None):
        """Initialize the preprocessor."""
        self.config = config or PreprocessingConfig()
        self.rng = np.random.default_rng(self.config.random_state)

        self._scaler: Optional[Union[StandardScaler, MinMaxScaler]] = None
        self._imputer: Optional[SimpleImputer] = None
        self._label_encoders: Dict[str, LabelEncoder] = {}
        self._onehot_encoders: Dict[str, OneHotEncoder] = {}
        self._feature_names: Optional[List[str]] = None
        self._numeric_features: Optional[List[str]] = None
        self._categorical_features: Optional[List[str]] = None
        self._fitted = False

    def fit(self, X: pd.DataFrame) -> "BasePreprocessor":
        """Fit the preprocessor to the data."""
        X = X.copy()

        # Identify feature types
        self._numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
        self._categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()

        logger.info(f"Numeric features: {len(self._numeric_features)}")
        logger.info(f"Categorical features: {len(self._categorical_features)}")

        # Fit scaler for numeric features
        if self.config.scale_numeric and self._numeric_features:
            scaler_type = self.config.scaler_type
            if scaler_type == "minmax":
                self._scaler = MinMaxScaler()
            else:
                self._scaler = StandardScaler()
            self._scaler.fit(X[self._numeric_features])

        # Fit imputer
        if self.config.handle_missing:
            self._imputer = SimpleImputer(strategy=self.config.missing_strategy)
            self._imputer.fit(X[self._numeric_features])

        # Fit label encoders for categorical features
        for col in self._categorical_features:
            self._label_encoders[col] = LabelEncoder()
            self._label_encoders[col].fit(X[col].astype(str))

        self._fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform the data."""
        if not self._fitted:
            raise ValueError("Preprocessor must be fitted before transform")

        X = X.copy()

        # Handle missing values
        if self.config.handle_missing and self._numeric_features:
            X_num = pd.DataFrame(
                self._imputer.transform(X[self._numeric_features]),
                columns=self._numeric_features,
                index=X.index,
            )
        else:
            X_num = X[self._numeric_features].copy()

        # Scale numeric features
        if self.config.scale_numeric and self._scaler:
            X_num = pd.DataFrame(
                self._scaler.transform(X_num),
                columns=self._numeric_features,
                index=X.index,
            )

        # Encode categorical features
        if self.config.encode_categorical and self._categorical_features:
            for col in self._categorical_features:
                # Handle unseen categories
                labels = X[col].astype(str).map(
                    lambda x: x if x in self._label_encoders[col].classes_ else "unknown"
                )
                labels = labels.fillna("unknown")
                X[col + "_encoded"] = self._label_encoders[col].transform(labels)

            # Drop original categorical columns
            X = X.drop(columns=self._categorical_features)

        # Combine numeric and encoded categorical
        if self._categorical_features:
            X = pd.concat([X_num, X[[col + "_encoded" for col in self._categorical_features]]], axis=1)

        self._feature_names = list(X.columns)
        return X

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform the data."""
        self.fit(X)
        return self.transform(X)

    def inverse_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Inverse transform the data."""
        if not self._fitted:
            raise ValueError("Preprocessor must be fitted before inverse_transform")

        X = X.copy()

        # Reverse scaling
        if self.config.scale_numeric and self._scaler:
            X[self._numeric_features] = self._scaler.inverse_transform(X[self._numeric_features])

        # Reverse label encoding
        if self.config.encode_categorical:
            for col, encoder in self._label_encoders.items():
                if col + "_encoded" in X.columns:
                    X[col] = encoder.inverse_transform(X[col + "_encoded"].astype(int))
                    X = X.drop(columns=[col + "_encoded"])

        return X

    def get_feature_names(self) -> List[str]:
        """Get the feature names after preprocessing."""
        return self._feature_names or []

    def save(self, filepath: str) -> None:
        """Save the preprocessor to a file."""
        import joblib
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, filepath)
        logger.info(f"Preprocessor saved to {filepath}")

    @classmethod
    def load(cls, filepath: str) -> "BasePreprocessor":
        """Load a preprocessor from a file."""
        import joblib
        return joblib.load(filepath)


class GPUPreprocessor(BasePreprocessor):
    """GPU-accelerated preprocessor using cuDF."""

    def __init__(self, config: Optional[PreprocessingConfig] = None):
        """Initialize the GPU preprocessor."""
        if not CUDF_AVAILABLE:
            raise ImportError("cuDF is not available for GPU preprocessing")
        super().__init__(config)
        self._cudf_numeric_features: Optional[List[str]] = None

    def fit(self, X: Union[pd.DataFrame, cudf.DataFrame]) -> "GPUPreprocessor":
        """Fit the GPU preprocessor."""
        # Convert to cuDF if needed
        if isinstance(X, pd.DataFrame):
            X = cudf.from_pandas(X)

        self._cudf_numeric_features = [
            col for col in X.columns if X[col].dtype.kind in "iufc"
        ]
        self._categorical_features = [
            col for col in X.columns if X[col].dtype.kind not in "iufc"
        ]

        logger.info(f"GPU Numeric features: {len(self._cudf_numeric_features)}")

        # Fit scaler
        if self.config.scale_numeric and self._cudf_numeric_features:
            self._scaler = StandardScaler()
            self._scaler.fit(X[self._cudf_numeric_features].to_pandas())

        # Fit imputer
        if self.config.handle_missing:
            self._imputer = SimpleImputer(strategy=self.config.missing_strategy)
            self._imputer.fit(X[self._cudf_numeric_features].to_pandas())

        # Fit label encoders
        for col in self._categorical_features:
            self._label_encoders[col] = LabelEncoder()
            self._label_encoders[col].fit(X[col].str.lower().to_pandas())

        self._fitted = True
        return self

    def transform(self, X: Union[pd.DataFrame, cudf.DataFrame]) -> cudf.DataFrame:
        """Transform data using GPU."""
        if not self._fitted:
            raise ValueError("Preprocessor must be fitted before transform")

        # Convert to cuDF if needed
        if isinstance(X, pd.DataFrame):
            X = cudf.from_pandas(X)

        # Handle missing values
        if self.config.handle_missing:
            X_num = cudf.from_pandas(
                pd.DataFrame(
                    self._imputer.transform(X[self._cudf_numeric_features].to_pandas()),
                    columns=self._cudf_numeric_features,
                )
            )
        else:
            X_num = X[self._cudf_numeric_features].copy()

        # Scale numeric features
        if self.config.scale_numeric and self._scaler:
            X_num = cudf.from_pandas(
                pd.DataFrame(
                    self._scaler.transform(X_num.to_pandas()),
                    columns=self._cudf_numeric_features,
                )
            )

        # Encode categorical features
        for col in self._categorical_features:
            labels = X[col].str.lower().to_pandas().map(
                lambda x: x if x in self._label_encoders[col].classes_ else "unknown"
            ).fillna("unknown")
            X[col + "_encoded"] = cudf.Series(
                self._label_encoders[col].transform(labels), index=X.index
            )

        # Drop original categorical columns
        X = cudf.concat(
            [
                X_num,
                X[[col + "_encoded" for col in self._categorical_features]],
            ],
            axis=1,
        )

        self._feature_names = list(X.columns)
        return X


class FeatureEngineer:
    """Feature engineering utilities for fraud detection."""

    def __init__(self, config: Optional[PreprocessingConfig] = None):
        """Initialize the feature engineer."""
        self.config = config or PreprocessingConfig()
        self.rng = np.random.default_rng(self.config.random_state)

    def create_time_features(self, df: pd.DataFrame, timestamp_col: str) -> pd.DataFrame:
        """Create time-based features from a timestamp column."""
        df = df.copy()

        if timestamp_col not in df.columns:
            return df

        # Try to parse timestamp
        try:
            ts = pd.to_datetime(df[timestamp_col])

            df["hour_of_day"] = ts.dt.hour
            df["day_of_week"] = ts.dt.dayofweek
            df["day_of_month"] = ts.dt.day
            df["month"] = ts.dt.month
            df["is_weekend"] = (ts.dt.dayofweek >= 5).astype(int)
            df["is_business_hours"] = ((ts.dt.hour >= 9) & (ts.dt.hour <= 17)).astype(int)

            # Cyclical encoding for hour
            df["hour_sin"] = np.sin(2 * np.pi * df["hour_of_day"] / 24)
            df["hour_cos"] = np.cos(2 * np.pi * df["hour_of_day"] / 24)

            # Cyclical encoding for day of week
            df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
            df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

        except Exception as e:
            logger.warning(f"Could not create time features: {e}")

        return df

    def create_ratio_features(
        self, df: pd.DataFrame, columns: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """Create ratio features between numeric columns."""
        df = df.copy()

        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()

        for i, col1 in enumerate(columns):
            for col2 in columns[i + 1 :]:
                if col1 != col2:
                    # Create ratio features
                    new_col = f"{col1}_to_{col2}_ratio"
                    df[new_col] = df[col1] / (df[col2] + 1e-8)

                    # Create difference features
                    diff_col = f"{col1}_minus_{col2}"
                    df[diff_col] = df[col1] - df[col2]

        return df

    def create_interaction_features(
        self, df: pd.DataFrame, degree: int = 2
    ) -> pd.DataFrame:
        """Create polynomial interaction features."""
        df = df.copy()
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        if len(numeric_cols) < 2:
            return df

        # Create interaction terms
        for i, col1 in enumerate(numeric_cols):
            for col2 in numeric_cols[i + 1 :]:
                df[f"{col1}_x_{col2}"] = df[col1] * df[col2]

        # Add squared terms
        for col in numeric_cols:
            df[f"{col}_squared"] = df[col] ** 2

        return df

    def handle_outliers(
        self, df: pd.DataFrame, method: str = "iqr", threshold: float = 1.5
    ) -> pd.DataFrame:
        """Handle outliers in numeric columns."""
        df = df.copy()
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        for col in numeric_cols:
            if method == "iqr":
                q1 = df[col].quantile(0.25)
                q3 = df[col].quantile(0.75)
                iqr = q3 - q1
                lower = q1 - threshold * iqr
                upper = q3 + threshold * iqr
            elif method == "zscore":
                mean = df[col].mean()
                std = df[col].std()
                lower = mean - threshold * std
                upper = mean + threshold * std
            else:
                continue

            # Clip values
            df[col] = df[col].clip(lower=lower, upper=upper)

        return df

    def reduce_dimensions(
        self, X: np.ndarray, n_components: int = 20, method: str = "pca"
    ) -> np.ndarray:
        """Reduce feature dimensions using PCA or UMAP."""
        try:
            from sklearn.decomposition import PCA
        except ImportError:
            return X

        if method == "pca":
            pca = PCA(n_components=n_components, random_state=self.config.random_state)
            return pca.fit_transform(X)
        else:
            return X


def get_preprocessor(use_gpu: bool = False, **kwargs) -> BasePreprocessor:
    """
    Get the appropriate preprocessor based on configuration.

    Args:
        use_gpu: Whether to use GPU acceleration
        **kwargs: Additional configuration parameters

    Returns:
        Preprocessor instance
    """
    config = PreprocessingConfig(**kwargs)

    if use_gpu and CUDF_AVAILABLE:
        return GPUPreprocessor(config)
    else:
        return BasePreprocessor(config)
