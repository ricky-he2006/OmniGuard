"""One-Class SVM model for fraud detection."""

from typing import Any, Dict, Optional, Union
import numpy as np
import pandas as pd

from .base import BaseModel


class OneClassSVMModel(BaseModel):
    """One-Class SVM for anomaly detection in fraud detection."""

    def __init__(self, 
                 name: str = "one_class_svm",
                 model_path: Optional[str] = None,
                 kernel: str = 'rbf',
                 gamma: Union[str, float] = 'scale',
                 nu: float = 0.5,
                 cache_size: float = 200):
        """
        Initialize One-Class SVM model.

        Args:
            name: Model name
            model_path: Path to save/load model
            kernel: Kernel type ('rbf', 'linear', 'poly', 'sigmoid')
            gamma: Kernel coefficient ('scale', 'auto', or float)
            nu: Upper bound on fraction of training errors
            cache_size: Kernel cache size in MB
        """
        super().__init__(name, model_path)
        self.kernel = kernel
        self.gamma = gamma
        self.nu = nu
        self.cache_size = cache_size

    def train(self, X: Union[pd.DataFrame, np.ndarray], 
              y: Optional[Union[pd.Series, np.ndarray]] = None) -> Dict[str, Any]:
        """
        Train the One-Class SVM model.

        Args:
            X: Feature matrix
            y: Target labels (not used, kept for interface)

        Returns:
            Dictionary of training metrics
        """
        from sklearn.svm import OneClassSVM
        self.model = OneClassSVM(
            kernel=self.kernel,
            gamma=self.gamma,
            nu=self.nu,
            cache_size=self.cache_size
        )

        self.model.fit(X)
        self.trained = True

        # Generate training predictions
        train_predictions = self.model.predict(X)
        train_scores = self.model.score_samples(X)

        # Convert predictions: 1 = normal, -1 = anomaly
        train_pred_binary = (train_predictions == -1).astype(int)

        self.training_metrics = {
            'kernel': self.kernel,
            'gamma': self.gamma,
            'nu': self.nu,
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
        Get anomaly scores.

        Args:
            X: Feature matrix

        Returns:
            Anomaly scores
        """
        if not self.trained:
            raise ValueError("Model not trained. Call train() first.")

        # Decision function: higher = more normal, lower = more anomalous
        decision_scores = self.model.decision_function(X)

        # Convert to anomaly probability
        min_score = decision_scores.min()
        max_score = decision_scores.max()
        if max_score - min_score > 0:
            anomaly_scores = (max_score - decision_scores) / (max_score - min_score)
        else:
            anomaly_scores = np.ones(len(decision_scores))

        return anomaly_scores

    def get_decision_function(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """
        Get decision function scores.

        Args:
            X: Feature matrix

        Returns:
            Decision function scores
        """
        if not self.trained:
            raise ValueError("Model not trained. Call train() first.")
        return self.model.decision_function(X)
