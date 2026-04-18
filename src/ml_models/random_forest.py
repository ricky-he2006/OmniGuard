"""Random Forest model for fraud detection."""

from typing import Any, Dict, Optional, Union
import numpy as np
import pandas as pd

from .base import BaseModel


class RandomForestModel(BaseModel):
    """Random Forest for fraud classification."""

    def __init__(self, 
                 name: str = "random_forest",
                 model_path: Optional[str] = None,
                 n_estimators: int = 100,
                 max_depth: Optional[int] = None,
                 min_samples_split: int = 2,
                 min_samples_leaf: int = 1,
                 class_weight: str = 'balanced',
                 random_state: int = 42):
        """
        Initialize Random Forest model.

        Args:
            name: Model name
            model_path: Path to save/load model
            n_estimators: Number of trees
            max_depth: Maximum tree depth (None for unlimited)
            min_samples_split: Minimum samples to split a node
            min_samples_leaf: Minimum samples in a leaf
            class_weight: Class weight balancing ('balanced' or None)
            random_state: Random seed
        """
        super().__init__(name, model_path)
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.class_weight = class_weight
        self.random_state = random_state

    def _init_model(self):
        """Initialize the underlying model."""
        from sklearn.ensemble import RandomForestClassifier
        self.model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            class_weight=self.class_weight,
            random_state=self.random_state,
            n_jobs=-1,
            oob_score=True
        )

    def train(self, X: Union[pd.DataFrame, np.ndarray], 
              y: Optional[Union[pd.Series, np.ndarray]] = None) -> Dict[str, Any]:
        """
        Train the Random Forest model.

        Args:
            X: Feature matrix
            y: Target labels (required)

        Returns:
            Dictionary of training metrics
        """
        if y is None:
            raise ValueError("Target labels (y) are required for Random Forest training")

        self._init_model()
        self.model.fit(X, y)
        self.trained = True

        # Generate training predictions
        train_pred = self.model.predict(X)
        train_proba = self.predict_proba(X)

        # Calculate metrics
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, f1_score
        )

        self.training_metrics = {
            'n_estimators': self.n_estimators,
            'max_depth': self.max_depth,
            'min_samples_split': self.min_samples_split,
            'min_samples_leaf': self.min_samples_leaf,
            'n_samples': X.shape[0],
            'n_features': X.shape[1],
            'oob_score': float(self.model.oob_score_),
            'accuracy': float(accuracy_score(y, train_pred)),
            'precision': float(precision_score(y, train_pred, zero_division=0)),
            'recall': float(recall_score(y, train_pred, zero_division=0)),
            'f1': float(f1_score(y, train_pred, zero_division=0)),
            'feature_importance': self.model.feature_importances_.tolist(),
        }

        return self.training_metrics.copy()

    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """
        Predict class labels.

        Args:
            X: Feature matrix

        Returns:
            Predictions (0 = normal, 1 = fraud)
        """
        if not self.trained:
            raise ValueError("Model not trained. Call train() first.")
        return self.model.predict(X)

    def predict_proba(self, X: Union[pd.DataFrame, np.ndarray]) -> Optional[np.ndarray]:
        """
        Get prediction probabilities.

        Args:
            X: Feature matrix

        Returns:
            Probability of fraud class
        """
        if not self.trained:
            raise ValueError("Model not trained. Call train() first.")
        proba = self.model.predict_proba(X)
        return proba[:, 1]  # Probability of positive class

    def get_feature_importance(self) -> Optional[np.ndarray]:
        """
        Get feature importance scores.

        Returns:
            Feature importance array
        """
        if self.model is not None and hasattr(self.model, 'feature_importances_'):
            return self.model.feature_importances_
        return None
