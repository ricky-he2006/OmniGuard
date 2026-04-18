"""XGBoost model for fraud detection."""

from typing import Any, Dict, Optional, Union
import numpy as np
import pandas as pd
import warnings

from .base import BaseModel

# Try to import xgboost, fall back to sklearn if not available
try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    warnings.warn("xgboost not available, will use sklearn GradientBoosting instead")


class XGBoostModel(BaseModel):
    """XGBoost (or GradientBoosting fallback) for fraud classification."""

    def __init__(self, 
                 name: str = "xgboost",
                 model_path: Optional[str] = None,
                 n_estimators: int = 100,
                 max_depth: int = 6,
                 learning_rate: float = 0.1,
                 scale_pos_weight: float = 1.0,
                 random_state: int = 42,
                 use_xgboost: bool = True):
        """
        Initialize XGBoost model.

        Args:
            name: Model name
            model_path: Path to save/load model
            n_estimators: Number of trees
            max_depth: Maximum tree depth
            learning_rate: Learning rate
            scale_pos_weight: Weight of positive class (fraud)
            random_state: Random seed
            use_xgboost: Whether to use xgboost (fallback to sklearn if False)
        """
        super().__init__(name, model_path)
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.scale_pos_weight = scale_pos_weight
        self.random_state = random_state
        self.use_xgboost = use_xgboost and XGB_AVAILABLE

        self._init_model()

    def _init_model(self) -> None:
        """Initialize the underlying model."""
        if self.use_xgboost and XGB_AVAILABLE:
            self.model = xgb.XGBClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                scale_pos_weight=self.scale_pos_weight,
                random_state=self.random_state,
                use_label_encoder=False,
                eval_metric='logloss',
                n_jobs=-1
            )
        else:
            from sklearn.ensemble import GradientBoostingClassifier
            self.model = GradientBoostingClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                random_state=self.random_state
            )

    def train(self, X: Union[pd.DataFrame, np.ndarray], 
              y: Optional[Union[pd.Series, np.ndarray]] = None) -> Dict[str, Any]:
        """
        Train the XGBoost model.

        Args:
            X: Feature matrix
            y: Target labels (required)

        Returns:
            Dictionary of training metrics
        """
        if y is None:
            raise ValueError("Target labels (y) are required for XGBoost training")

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
            'learning_rate': self.learning_rate,
            'n_samples': X.shape[0],
            'n_features': X.shape[1],
            'accuracy': float(accuracy_score(y, train_pred)),
            'precision': float(precision_score(y, train_pred, zero_division=0)),
            'recall': float(recall_score(y, train_pred, zero_division=0)),
            'f1': float(f1_score(y, train_pred, zero_division=0)),
            'feature_importance': self.model.feature_importances_.tolist() if hasattr(self.model, 'feature_importances_') else None,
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

        if hasattr(self.model, 'predict_proba'):
            proba = self.model.predict_proba(X)
            return proba[:, 1]  # Probability of positive class
        else:
            # For models without predict_proba, use decision function
            decision = self.model.decision_function(X)
            # Sigmoid to convert to probability
            return 1 / (1 + np.exp(-decision))

    def get_feature_importance(self) -> Optional[np.ndarray]:
        """
        Get feature importance scores.

        Returns:
            Feature importance array
        """
        if self.model is not None and hasattr(self.model, 'feature_importances_'):
            return self.model.feature_importances_
        return None
