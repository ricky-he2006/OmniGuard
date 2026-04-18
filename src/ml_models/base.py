"""Base class for all ML models in OmniGuard."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union
import pickle
import numpy as np
import pandas as pd


class BaseModel(ABC):
    """Abstract base class for all ML models."""

    def __init__(self, name: str, model_path: Optional[str] = None):
        """
        Initialize the model.

        Args:
            name: Name of the model
            model_path: Path to save/load model
        """
        self.name = name
        self.model_path = Path(model_path) if model_path else None
        self.model = None
        self.trained = False
        self.training_metrics = {}
        self.feature_columns = None

    @abstractmethod
    def train(self, X: Union[pd.DataFrame, np.ndarray], y: Optional[Union[pd.Series, np.ndarray]] = None) -> Dict[str, Any]:
        """
        Train the model on the data.

        Args:
            X: Feature matrix
            y: Target labels (optional for unsupervised models)

        Returns:
            Dictionary of training metrics
        """
        pass

    @abstractmethod
    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """
        Make predictions on new data.

        Args:
            X: Feature matrix

        Returns:
            Predictions array
        """
        pass

    @abstractmethod
    def predict_proba(self, X: Union[pd.DataFrame, np.ndarray]) -> Optional[np.ndarray]:
        """
        Get prediction probabilities if available.

        Args:
            X: Feature matrix

        Returns:
            Probability array or None if not supported
        """
        pass

    def save(self, path: Optional[str] = None) -> None:
        """
        Save the model to disk.

        Args:
            path: Path to save the model (uses model_path if not specified)
        """
        save_path = Path(path) if path else self.model_path
        if not save_path:
            raise ValueError("No path specified for saving model")

        save_path.parent.mkdir(parents=True, exist_ok=True)

        model_data = {
            'name': self.name,
            'model': self.model,
            'trained': self.trained,
            'training_metrics': self.training_metrics,
            'feature_columns': self.feature_columns,
        }

        with open(save_path, 'wb') as f:
            pickle.dump(model_data, f)

    def load(self, path: Optional[str] = None) -> None:
        """
        Load a model from disk.

        Args:
            path: Path to load the model from (uses model_path if not specified)
        """
        load_path = Path(path) if path else self.model_path
        if not load_path or not load_path.exists():
            raise FileNotFoundError(f"Model file not found: {load_path}")

        with open(load_path, 'rb') as f:
            model_data = pickle.load(f)

        self.name = model_data['name']
        self.model = model_data['model']
        self.trained = model_data['trained']
        self.training_metrics = model_data['training_metrics']
        self.feature_columns = model_data['feature_columns']

    def evaluate(self, X: Union[pd.DataFrame, np.ndarray],
                 y: Union[pd.Series, np.ndarray]) -> Dict[str, Any]:
        """
        Evaluate the model on test data.

        Args:
            X: Feature matrix
            y: True labels

        Returns:
            Dictionary of evaluation metrics
        """
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, f1_score,
            roc_auc_score, classification_report, confusion_matrix
        )

        y_pred = self.predict(X)
        y_proba = self.predict_proba(X)

        metrics = {
            'accuracy': accuracy_score(y, y_pred),
            'precision': precision_score(y, y_pred, zero_division=0),
            'recall': recall_score(y, y_pred, zero_division=0),
            'f1': f1_score(y, y_pred, zero_division=0),
        }

        if y_proba is not None:
            try:
                metrics['roc_auc'] = roc_auc_score(y, y_proba)
            except ValueError:
                pass

        metrics['classification_report'] = classification_report(y, y_pred, output_dict=True, zero_division=0)
        metrics['confusion_matrix'] = confusion_matrix(y, y_pred).tolist()

        return metrics

    def get_training_metrics(self) -> Dict[str, Any]:
        """Return training metrics."""
        return self.training_metrics.copy()

    def set_feature_columns(self, columns: list) -> None:
        """Set the feature column names."""
        self.feature_columns = columns
