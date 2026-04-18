"""
Training Pipeline for OmniGuard Fraud Detection System.

Provides a unified training pipeline that supports:
- Multiple model types (XGBoost, cuML, PyTorch, GNN)
- GPU/CPU training with automatic device detection
- Imbalanced data handling (SMOTE, class weights)
- Early stopping and checkpointing
- Model selection and ensemble training
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
from imblearn.over_sampling import SMOTE

logger = logging.getLogger(__name__)

# Try to import optional dependencies
try:
    import torch
    PYTORCH_AVAILABLE = True
except ImportError:
    PYTORCH_AVAILABLE = False

try:
    import cuml
    from cuml.ensemble import RandomForestClassifier as cuRF
    from cuml.linear_model import LogisticRegression as cuLR
    CUMOL_AVAILABLE = True
except ImportError:
    CUMOL_AVAILABLE = False

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    from torch_geometric.data import Data
    PYG_AVAILABLE = True
except ImportError:
    PYG_AVAILABLE = False

from models.registry import registry, BaseModel, ModelConfig
from pipelines.preprocessing import BasePreprocessor, PreprocessingConfig


@dataclass
class TrainingConfig:
    """Configuration for model training."""

    # Data split
    test_size: float = 0.2
    val_size: float = 0.1
    random_state: int = 42
    stratify: bool = True

    # Training
    epochs: int = 100
    batch_size: int = 256
    learning_rate: float = 0.001

    # Imbalanced data handling
    use_smote: bool = False
    use_class_weighting: bool = True
    smote_ratio: float = 0.5

    # Early stopping
    early_stopping_patience: int = 10
    early_stopping_min_delta: float = 0.0001

    # Checkpointing
    save_best_only: bool = True
    checkpoint_dir: str = "models/checkpoints"

    # GPU
    gpu_enabled: bool = True

    # Metrics
    primary_metric: str = "roc_auc"
    metrics: List[str] = field(default_factory=lambda: [
        "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"
    ])


class TrainingPipeline:
    """Training pipeline for fraud detection models."""

    def __init__(
        self,
        model: BaseModel,
        config: Optional[TrainingConfig] = None,
        preprocessor: Optional[BasePreprocessor] = None,
    ):
        """
        Initialize the training pipeline.

        Args:
            model: Model instance to train
            config: Training configuration
            preprocessor: Preprocessor for feature engineering
        """
        self.model = model
        self.config = config or TrainingConfig()
        self.preprocessor = preprocessor
        self._train_history: Dict[str, List[float]] = {}
        self._best_model: Optional[BaseModel] = None
        self._best_score: float = 0.0

    def prepare_data(
        self,
        X: pd.DataFrame,
        y: pd.Series,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Prepare data for training.

        Args:
            X: Features DataFrame
            y: Target Series

        Returns:
            Tuple of (X_train, y_train, X_val, y_val)
        """
        # Fit preprocessor if provided
        if self.preprocessor:
            X = self.preprocessor.fit_transform(X)

        # Split data
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X,
            y,
            test_size=self.config.test_size,
            random_state=self.config.random_state,
            stratify=y if self.config.stratify else None,
        )

        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val,
            y_train_val,
            test_size=self.config.val_size,
            random_state=self.config.random_state,
            stratify=y_train_val if self.config.stratify else None,
        )

        logger.info(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
        logger.info(f"Train fraud ratio: {y_train.mean():.2%}")

        return X_train.values, y_train.values, X_val.values, y_val.values

    def handle_imbalanced_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Handle imbalanced data using SMOTE or class weighting.

        Args:
            X: Features
            y: Target

        Returns:
            Balanced or weighted data
        """
        if self.config.use_smote:
            smote = SMOTE(sampling_strategy=self.config.smote_ratio)
            X_resampled, y_resampled = smote.fit_resample(X, y)
            logger.info(f"SMOTE: {len(X)} -> {len(X_resampled)} samples")
            return X_resampled, y_resampled

        if self.config.use_class_weighting:
            # Calculate class weights
            n_samples = len(y)
            n_fraud = np.sum(y)
            n_normal = n_samples - n_fraud

            # Weight fraud samples higher
            weights = np.where(y == 1, n_samples / (2 * n_fraud), n_samples / (2 * n_normal))
            return X, y, weights

        return X, y

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Train the model.

        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features (optional)
            y_val: Validation labels (optional)

        Returns:
            Training history dictionary
        """
        # Handle imbalanced data
        if len(np.unique(y_train)) == 2:
            result = self.handle_imbalanced_data(X_train, y_train)
            if len(result) == 3:
                X_train, y_train, sample_weights = result
                self._sample_weights = sample_weights
            else:
                X_train, y_train = result
        else:
            self._sample_weights = None

        # Train the model
        start_time = datetime.now()
        self.model.fit(X_train, y_train)
        train_time = (datetime.now() - start_time).total_seconds()

        # Evaluate
        history = {
            "train_time_seconds": train_time,
        }

        # Calculate metrics
        for metric in self.config.metrics:
            score = self._calculate_metric(metric, X_train, y_train, X_val, y_val)
            history[f"train_{metric}"] = score

        self._train_history = history

        logger.info(f"Training completed in {train_time:.2f} seconds")
        logger.info(f"Final metrics: {history}")

        return history

    def _calculate_metric(
        self,
        metric: str,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray],
        y_val: Optional[np.ndarray],
    ) -> float:
        """Calculate a single metric."""
        if metric == "accuracy":
            from sklearn.metrics import accuracy_score
            pred = self.model.predict(X_train)
            return accuracy_score(y_train, pred)

        elif metric == "precision":
            from sklearn.metrics import precision_score
            pred = self.model.predict(X_train)
            return precision_score(y_train, pred, zero_division=0)

        elif metric == "recall":
            from sklearn.metrics import recall_score
            pred = self.model.predict(X_train)
            return recall_score(y_train, pred, zero_division=0)

        elif metric == "f1":
            from sklearn.metrics import f1_score
            pred = self.model.predict(X_train)
            return f1_score(y_train, pred, zero_division=0)

        elif metric == "roc_auc":
            if hasattr(self.model, "predict_proba"):
                proba = self.model.predict_proba(X_train)[:, 1]
                return roc_auc_score(y_train, proba)
            else:
                return 0.5

        elif metric == "pr_auc":
            if hasattr(self.model, "predict_proba"):
                proba = self.model.predict_proba(X_train)[:, 1]
                precision, recall, _ = precision_recall_curve(y_train, proba)
                return auc(recall, precision)
            else:
                return 0.5

        return 0.0

    def kfold_train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_folds: int = 5,
    ) -> Dict[str, Any]:
        """
        Train using k-fold cross-validation.

        Args:
            X: Features
            y: Target
            n_folds: Number of folds

        Returns:
            Cross-validation results
        """
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=self.config.random_state)

        fold_results = []
        fold_times = []

        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            logger.info(f"Fold {fold + 1}/{n_folds}")

            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            # Create new model instance for this fold
            model = registry.create(self.model.config)

            pipeline = TrainingPipeline(
                model=model,
                config=self.config,
                preprocessor=self.preprocessor,
            )

            history = pipeline.train(X_train, y_train, X_val, y_val)
            fold_results.append(history)
            fold_times.append(history["train_time_seconds"])

        # Aggregate results
        avg_time = np.mean(fold_times)
        avg_metrics = {}
        for metric in self.config.metrics:
            scores = [r.get(f"train_{metric}", 0) for r in fold_results]
            avg_metrics[metric] = np.mean(scores)
            avg_metrics[f"{metric}_std"] = np.std(scores)

        return {
            "avg_train_time_seconds": avg_time,
            "metrics": avg_metrics,
            "n_folds": n_folds,
            "fold_results": fold_results,
        }

    def save_checkpoint(self, filepath: str, is_best: bool = False) -> None:
        """Save a model checkpoint."""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        self.model.save(filepath)

        if is_best:
            # Save best model separately
            best_path = Path(filepath).parent / "best_model.pt"
            self.model.save(str(best_path))
            logger.info(f"Best model saved to {best_path}")

    def get_best_model(self) -> BaseModel:
        """Get the best model from training."""
        return self._best_model or self.model
