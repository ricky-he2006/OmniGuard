"""Isolation Forest model for fraud detection."""

from typing import Any, Dict, Optional, Union
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .base import BaseModel


class IsolationForestModel(BaseModel):
    """Isolation Forest for anomaly detection in fraud detection."""

    def __init__(self, 
                 name: str = "isolation_forest",
                 model_path: Optional[str] = None,
                 n_estimators: int = 100,
                 contamination: float = 'auto',
                 max_samples: Union[int, float, str] = 'auto',
                 max_features: float = 1.0,
                 random_state: int = 42):
        """
        Initialize Isolation Forest model.

        Args:
            name: Model name
            model_path: Path to save/load model
            n_estimators: Number of base estimators
            contamination: Proportion of outliers in the dataset
            max_samples: Number of samples to draw for each estimator
            max_features: Number of features to draw for each estimator
            random_state: Random seed
        """
        super().__init__(name, model_path)
        self.n_estimators = n_estimators
        self.contamination = contamination
        self.max_samples = max_samples
        self.max_features = max_features
        self.random_state = random_state

    def train(self, X: Union[pd.DataFrame, np.ndarray], 
              y: Optional[Union[pd.Series, np.ndarray]] = None) -> Dict[str, Any]:
        """
        Train the Isolation Forest model.

        Args:
            X: Feature matrix
            y: Target labels (not used, kept for interface)

        Returns:
            Dictionary of training metrics
        """
        self.model = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            max_samples=self.max_samples,
            max_features=self.max_features,
            random_state=self.random_state,
            n_jobs=-1
        )

        self.model.fit(X)
        self.trained = True

        # Generate training predictions
        train_predictions = self.model.predict(X)
        train_scores = self.model.score_samples(X)

        # Convert predictions: 1 = normal, -1 = anomaly
        # Convert to 0 = normal, 1 = anomaly for metrics
        train_pred_binary = (train_predictions == -1).astype(int)

        self.training_metrics = {
            'n_estimators': self.n_estimators,
            'contamination': self.contamination,
            'n_samples': X.shape[0],
            'n_features': X.shape[1],
            'anomalies_detected': int(train_pred_binary.sum()),
            'anomaly_ratio': float(train_pred_binary.mean()),
        }

        return self.training_metrics.copy()

    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """
        Predict outliers.

        Args:
            X: Feature matrix

        Returns:
            Predictions (0 = normal, 1 = fraud)
        """
        if not self.trained:
            raise ValueError("Model not trained. Call train() first.")

        predictions = self.model.predict(X)
        # Convert: 1 = normal, -1 = anomaly -> 0 = normal, 1 = fraud
        return (predictions == -1).astype(int)

    def predict_proba(self, X: Union[pd.DataFrame, np.ndarray]) -> Optional[np.ndarray]:
        """
        Get anomaly scores (inverse of decision function).

        Args:
            X: Feature matrix

        Returns:
            Anomaly scores
        """
        if not self.trained:
            raise ValueError("Model not trained. Call train() first.")

        # Decision function: higher = more normal, lower = more anomalous
        decision_scores = self.model.decision_function(X)

        # Convert to anomaly probability (higher = more likely fraud)
        # Normalize to [0, 1] range
        min_score = decision_scores.min()
        max_score = decision_scores.max()
        if max_score - min_score > 0:
            anomaly_scores = (max_score - decision_scores) / (max_score - min_score)
        else:
            anomaly_scores = np.ones(len(decision_scores))

        return anomaly_scores

    def get_feature_importance(self) -> Optional[np.ndarray]:
        """
        Get feature importance scores.

        Returns:
            Feature importance array
        """
        # Isolation Forest doesn't have direct feature importance
        # We can use the variance of paths as a proxy
        if self.model is not None:
            return np.ones(self.model.n_features_in_) / self.model.n_features_in_
        return None
