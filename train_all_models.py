#!/usr/bin/env python3
"""
Comprehensive Training Script for OmniGuard Fraud Detection System.

This script trains ML models on all predefined datasets with the following features:
- Supports all model types: xgboost, random_forest, lstm, autoencoder, isolation_forest
- Handles imbalanced data with SMOTE
- Saves models to models/ with naming: {dataset_id}_{model_type}.pt
- Saves model metadata to models/model_index.json
- Includes progress reporting and error handling

Usage:
    python train_all_models.py [--dataset <dataset_id>] [--model <model_type>]
    python train_all_models.py --all-models --all-datasets
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
import traceback
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("train_all_models")


# Try to import optional dependencies
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    PYTORCH_AVAILABLE = True
except ImportError:
    PYTORCH_AVAILABLE = False
    logger.warning("PyTorch not available - LSTM and Autoencoder models disabled")

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    logger.warning("XGBoost not available")

try:
    from sklearn.ensemble import RandomForestClassifier, IsolationForest
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        roc_auc_score,
    )
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    logger.warning("scikit-learn not available")

try:
    from imblearn.over_sampling import SMOTE
    SMOTE_AVAILABLE = True
except ImportError:
    SMOTE_AVAILABLE = False
    logger.warning("SMOTE not available - imbalanced data handling will use class weighting")

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False
    logger.warning("tqdm not available - progress bars will be simplified")

# Project modules
sys.path.insert(0, str(Path(__file__).parent))
from data.loaders import (
    PREDEFINED_DATASETS,
    get_loader,
    BaseDatasetLoader,
    DatasetInfo,
)
from models.registry import (
    ModelRegistry,
    BaseModel,
    ModelConfig,
    XGBoostModel,
    LSTMModel,
    AutoencoderModel,
)


@dataclass
class TrainingResult:
    """Result of training a single model."""
    dataset_id: str
    model_type: str
    success: bool
    message: str = ""
    metrics: Dict[str, float] = field(default_factory=dict)
    training_time_seconds: float = 0.0
    model_path: str = ""
    n_samples: int = 0
    n_features: int = 0
    fraud_count: int = 0
    normal_count: int = 0
    timestamp: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)


@dataclass
class ModelIndex:
    """Index of all trained models."""
    models: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    total_models: int = 0
    successful: int = 0
    failed: int = 0
    generated_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "models": self.models,
            "total_models": self.total_models,
            "successful": self.successful,
            "failed": self.failed,
            "generated_at": self.generated_at,
        }

    def save(self, filepath: str) -> None:
        """Save index to JSON file."""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=2)


class TrainingPipeline:
    """Training pipeline for fraud detection models."""

    def __init__(
        self,
        dataset_id: str,
        model_type: str,
        data_dir: str = "data",
        output_dir: str = "models",
        test_size: float = 0.2,
        random_state: int = 42,
        use_smote: bool = True,
    ):
        """
        Initialize the training pipeline.

        Args:
            dataset_id: ID of the dataset to train on
            model_type: Type of model to train
            data_dir: Directory containing datasets
            output_dir: Directory to save models
            test_size: Test set size ratio
            random_state: Random seed for reproducibility
            use_smote: Whether to use SMOTE for imbalanced data
        """
        self.dataset_id = dataset_id
        self.model_type = model_type
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.test_size = test_size
        self.random_state = random_state
        self.use_smote = use_smote

        # Results
        self.result = TrainingResult(
            dataset_id=dataset_id,
            model_type=model_type,
            success=False,
            timestamp=datetime.now().isoformat(),
        )

        # Data
        self.X_train: Optional[np.ndarray] = None
        self.X_test: Optional[np.ndarray] = None
        self.y_train: Optional[np.ndarray] = None
        self.y_test: Optional[np.ndarray] = None
        self.scaler: Optional[StandardScaler] = None

        # Model
        self.model: Optional[BaseModel] = None
        self._sklearn_model: Optional[Any] = None

    def load_data(self) -> bool:
        """Load and prepare data from the specified dataset."""
        try:
            loader = get_loader(self.dataset_id, str(self.data_dir))
            if not loader:
                self.result.message = f"Unknown dataset: {self.dataset_id}"
                return False

            X, y = loader.load()

            if X.empty or y.empty:
                self.result.message = f"Failed to load data for {self.dataset_id}"
                return False

            self.result.n_samples = len(X)
            self.result.n_features = len(X.columns)
            self.result.fraud_count = int(y.sum())
            self.result.normal_count = int(len(y) - y.sum())

            logger.info(
                f"Loaded {self.dataset_id}: {self.result.n_samples} samples, "
                f"{self.result.n_features} features, fraud rate: {y.mean():.2%}"
            )

            # Store original column names for feature importance
            self._feature_names = list(X.columns)

            # Split data
            from sklearn.model_selection import train_test_split
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                X.values,
                y.values,
                test_size=self.test_size,
                random_state=self.random_state,
                stratify=y if len(y.unique()) > 1 else None,
            )

            # Scale features
            self.scaler = StandardScaler()
            self.X_train = self.scaler.fit_transform(self.X_train)
            self.X_test = self.scaler.transform(self.X_test)

            return True

        except Exception as e:
            self.result.message = f"Error loading data: {str(e)}"
            logger.error(self.result.message)
            return False

    def handle_imbalanced_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Handle imbalanced data using SMOTE or class weighting.

        Returns:
            Tuple of (X_resampled, y_resampled)
        """
        if not SMOTE_AVAILABLE:
            logger.warning("SMOTE not available, using class weighting")
            return self.X_train, self.y_train

        if self.use_smote:
            try:
                smote = SMOTE(random_state=self.random_state)
                X_resampled, y_resampled = smote.fit_resample(self.X_train, self.y_train)
                logger.info(
                    f"SMOTE: {len(self.X_train)} -> {len(X_resampled)} samples"
                )
                return X_resampled, y_resampled
            except Exception as e:
                logger.warning(f"SMOTE failed: {e}, using original data")
                return self.X_train, self.y_train

        return self.X_train, self.y_train

    def train_xgboost(self) -> bool:
        """Train XGBoost model."""
        if not XGBOOST_AVAILABLE:
            self.result.message = "XGBoost not available"
            return False

        try:
            X_train, y_train = self.handle_imbalanced_data()

            # Calculate scale_pos_weight for imbalanced data
            n_negative = np.sum(y_train == 0)
            n_positive = np.sum(y_train == 1)
            scale_pos_weight = n_negative / max(n_positive, 1)

            params = {
                "objective": "binary:logistic",
                "eval_metric": "auc",
                "max_depth": 6,
                "learning_rate": 0.1,
                "n_estimators": 100,
                "scale_pos_weight": scale_pos_weight,
                "random_state": self.random_state,
                "use_label_encoder": False,
            }

            start_time = time.time()
            self._sklearn_model = xgb.XGBClassifier(**params)
            self._sklearn_model.fit(X_train, y_train)
            self.result.training_time_seconds = time.time() - start_time

            # Predict and calculate metrics
            y_pred = self._sklearn_model.predict(self.X_test)
            y_proba = self._sklearn_model.predict_proba(self.X_test)[:, 1]

            self.result.metrics = self._calculate_metrics(self.y_test, y_pred, y_proba)

            # Save model
            self._save_sklearn_model()
            return True

        except Exception as e:
            self.result.message = f"XGBoost training failed: {str(e)}"
            logger.error(self.result.message)
            return False

    def train_random_forest(self) -> bool:
        """Train Random Forest model."""
        if not SKLEARN_AVAILABLE:
            self.result.message = "scikit-learn not available"
            return False

        try:
            X_train, y_train = self.handle_imbalanced_data()

            # Calculate class weights
            n_samples = len(y_train)
            n_fraud = np.sum(y_train)
            n_normal = n_samples - n_fraud

            class_weight = {
                0: n_samples / (2 * n_normal),
                1: n_samples / (2 * n_fraud),
            }

            start_time = time.time()
            self._sklearn_model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                class_weight=class_weight,
                random_state=self.random_state,
                n_jobs=-1,
            )
            self._sklearn_model.fit(X_train, y_train)
            self.result.training_time_seconds = time.time() - start_time

            # Predict and calculate metrics
            y_pred = self._sklearn_model.predict(self.X_test)
            y_proba = self._sklearn_model.predict_proba(self.X_test)[:, 1]

            self.result.metrics = self._calculate_metrics(self.y_test, y_pred, y_proba)

            # Save model
            self._save_sklearn_model()
            return True

        except Exception as e:
            self.result.message = f"Random Forest training failed: {str(e)}"
            logger.error(self.result.message)
            return False

    def train_isolation_forest(self) -> bool:
        """Train Isolation Forest model for anomaly detection."""
        if not SKLEARN_AVAILABLE:
            self.result.message = "scikit-learn not available"
            return False

        try:
            # For anomaly detection, we train on mostly normal data
            # but include some fraud for evaluation
            X_train, y_train = self.X_train, self.y_test

            start_time = time.time()
            self._sklearn_model = IsolationForest(
                n_estimators=100,
                contamination=float(y_train.mean()),
                random_state=self.random_state,
                n_jobs=-1,
            )
            self._sklearn_model.fit(X_train)
            self.result.training_time_seconds = time.time() - start_time

            # Predict and calculate metrics
            # Isolation Forest returns -1 for anomalies, 1 for normal
            y_pred_raw = self._sklearn_model.predict(self.X_test)
            y_pred = (y_pred_raw == -1).astype(int)  # Convert to 1=fraud, 0=normal

            # For isolation forest, use decision_function for probabilities
            scores = self._sklearn_model.decision_function(self.X_test)
            # Normalize to [0, 1] where higher = more likely to be fraud
            y_proba = 1 - (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)

            self.result.metrics = self._calculate_metrics(self.y_test, y_pred, y_proba)

            # Save model
            self._save_sklearn_model()
            return True

        except Exception as e:
            self.result.message = f"Isolation Forest training failed: {str(e)}"
            logger.error(self.result.message)
            return False

    def train_lstm(self) -> bool:
        """Train LSTM model using PyTorch."""
        if not PYTORCH_AVAILABLE:
            self.result.message = "PyTorch not available"
            return False

        try:
            X_train, y_train = self.handle_imbalanced_data()

            # For LSTM, reshape to (samples, seq_len=1, features)
            X_train_lstm = X_train.reshape(-1, 1, X_train.shape[1])
            X_test_lstm = self.X_test.reshape(-1, 1, self.X_test.shape[1])

            # Convert to tensors
            X_train_tensor = torch.FloatTensor(X_train_lstm)
            y_train_tensor = torch.FloatTensor(y_train)
            X_test_tensor = torch.FloatTensor(X_test_lstm)
            y_test_tensor = torch.FloatTensor(self.y_test)

            # Build model
            input_dim = X_train_lstm.shape[2]
            hidden_dim = 64
            num_layers = 2
            dropout = 0.3

            class LSTMClassifier(nn.Module):
                def __init__(self, input_dim, hidden_dim, num_layers, dropout):
                    super().__init__()
                    self.hidden_dim = hidden_dim
                    self.num_layers = num_layers

                    self.lstm = nn.LSTM(
                        input_dim, hidden_dim, num_layers,
                        batch_first=True, dropout=dropout if num_layers > 1 else 0
                    )
                    self.dropout = nn.Dropout(dropout)
                    self.fc = nn.Linear(hidden_dim, 1)
                    self.sigmoid = nn.Sigmoid()

                def forward(self, x):
                    if x.dim() == 2:
                        x = x.unsqueeze(1)
                    lstm_out, _ = self.lstm(x)
                    out = self.dropout(lstm_out[:, -1, :])
                    out = self.fc(out)
                    out = self.sigmoid(out)
                    return out.squeeze()

            self._model = LSTMClassifier(input_dim, hidden_dim, num_layers, dropout)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self._model.to(device)
            X_train_tensor = X_train_tensor.to(device)
            y_train_tensor = y_train_tensor.to(device)

            # Calculate class weights for imbalanced data
            n_samples = len(y_train_tensor)
            n_fraud = y_train_tensor.sum()
            n_normal = n_samples - n_fraud
            weights = torch.tensor([
                n_samples / (2 * n_normal),
                n_samples / (2 * n_fraud),
            ], dtype=torch.float32).to(device)

            loss_fn = nn.BCELoss(weight=weights[y_train_tensor.long()])
            optimizer = optim.Adam(self._model.parameters(), lr=0.001)

            # Training loop
            batch_size = 256
            epochs = 50
            start_time = time.time()

            dataset = torch.utils.data.TensorDataset(X_train_tensor, y_train_tensor)
            dataloader = torch.utils.data.DataLoader(
                dataset, batch_size=batch_size, shuffle=True
            )

            for epoch in range(epochs):
                self._model.train()
                total_loss = 0
                for batch_X, batch_y in dataloader:
                    optimizer.zero_grad()
                    outputs = self._model(batch_X)
                    loss = loss_fn(outputs, batch_y)
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()

                if epoch % 10 == 0:
                    logger.info(f"LSTM Epoch {epoch}: Loss = {total_loss / len(dataloader):.4f}")

            self.result.training_time_seconds = time.time() - start_time

            # Evaluate
            self._model.eval()
            with torch.no_grad():
                X_test_tensor = X_test_tensor.to(device)
                outputs = self._model(X_test_tensor)
                y_proba = outputs.cpu().numpy()

            y_pred = (y_proba >= 0.5).astype(int)

            self.result.metrics = self._calculate_metrics(
                self.y_test, y_pred, y_proba
            )

            # Save model
            self._save_pytorch_model()
            return True

        except Exception as e:
            self.result.message = f"LSTM training failed: {str(e)}"
            logger.error(self.result.message)
            return False

    def train_autoencoder(self) -> bool:
        """Train Autoencoder model for anomaly detection."""
        if not PYTORCH_AVAILABLE:
            self.result.message = "PyTorch not available"
            return False

        try:
            X_train, y_train = self.X_train, self.y_train

            # Build autoencoder
            input_dim = X_train.shape[1]
            encoding_dims = [input_dim, 30, 15, 7]

            class Autoencoder(nn.Module):
                def __init__(self, encoding_dims):
                    super().__init__()
                    self.encoding_dims = encoding_dims

                    # Encoder
                    encoder_layers = []
                    for i in range(len(encoding_dims) - 1):
                        encoder_layers.extend([
                            nn.Linear(encoding_dims[i], encoding_dims[i + 1]),
                            nn.ReLU(),
                        ])
                    self.encoder = nn.Sequential(*encoder_layers)

                    # Decoder
                    decoder_layers = []
                    for i in range(len(encoding_dims) - 1, 0, -1):
                        is_last = (i == 1)
                        decoder_layers.extend([
                            nn.Linear(encoding_dims[i], encoding_dims[i - 1]),
                            nn.ReLU() if not is_last else nn.Sigmoid(),
                        ])
                    self.decoder = nn.Sequential(*decoder_layers)

                def forward(self, x):
                    encoded = self.encoder(x)
                    decoded = self.decoder(encoded)
                    return decoded

                def get_reconstruction_error(self, x):
                    decoded = self.forward(x)
                    return torch.mean((x - decoded) ** 2, dim=1)

            self._model = Autoencoder(encoding_dims)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self._model.to(device)

            X_train_tensor = torch.FloatTensor(X_train).to(device)

            # Create data loader (unsupervised)
            dataset = torch.utils.data.TensorDataset(X_train_tensor, X_train_tensor)
            dataloader = torch.utils.data.DataLoader(
                dataset, batch_size=256, shuffle=True
            )

            # Training
            loss_fn = nn.MSELoss()
            optimizer = optim.Adam(self._model.parameters(), lr=0.001)

            epochs = 100
            start_time = time.time()

            for epoch in range(epochs):
                self._model.train()
                total_loss = 0
                for batch_X, _ in dataloader:
                    optimizer.zero_grad()
                    outputs = self._model(batch_X)
                    loss = loss_fn(outputs, batch_X)
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()

                if epoch % 20 == 0:
                    logger.info(
                        f"Autoencoder Epoch {epoch}: Loss = {total_loss / len(dataloader):.4f}"
                    )

            self.result.training_time_seconds = time.time() - start_time

            # Evaluate on test set
            self._model.eval()
            with torch.no_grad():
                X_test_tensor = torch.FloatTensor(self.X_test).to(device)
                reconstruction_errors = self._model.get_reconstruction_error(X_test_tensor)
                errors = reconstruction_errors.cpu().numpy()

            # Use error threshold for predictions
            threshold = np.percentile(errors, (1 - self.y_test.mean()) * 100)
            y_pred = (errors > threshold).astype(int)
            y_proba = errors / (errors.max() + 1e-8)

            self.result.metrics = self._calculate_metrics(
                self.y_test, y_pred, y_proba
            )

            # Save model
            self._save_pytorch_model()
            return True

        except Exception as e:
            self.result.message = f"Autoencoder training failed: {str(e)}"
            logger.error(self.result.message)
            return False

    def train(self) -> bool:
        """Train the model based on model type."""
        logger.info(f"Training {self.model_type} on {self.dataset_id}")

        if not self.load_data():
            return False

        train_methods = {
            "xgboost": self.train_xgboost,
            "random_forest": self.train_random_forest,
            "isolation_forest": self.train_isolation_forest,
            "lstm": self.train_lstm,
            "autoencoder": self.train_autoencoder,
        }

        train_method = train_methods.get(self.model_type)
        if not train_method:
            self.result.message = f"Unknown model type: {self.model_type}"
            return False

        success = train_method()
        self.result.success = success
        if success:
            self.result.message = "Training completed successfully"
        return success

    def _calculate_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: np.ndarray,
    ) -> Dict[str, float]:
        """Calculate evaluation metrics."""
        metrics = {}

        try:
            metrics["accuracy"] = accuracy_score(y_true, y_pred)
            metrics["precision"] = precision_score(y_true, y_pred, zero_division=0)
            metrics["recall"] = recall_score(y_true, y_pred, zero_division=0)
            metrics["f1"] = f1_score(y_true, y_pred, zero_division=0)
            metrics["roc_auc"] = roc_auc_score(y_true, y_proba)
        except Exception as e:
            logger.warning(f"Error calculating metrics: {e}")

        return metrics

    def _save_sklearn_model(self) -> None:
        """Save scikit-learn model."""
        try:
            import joblib

            model_path = self.output_dir / f"{self.dataset_id}_{self.model_type}.pt"
            model_path.parent.mkdir(parents=True, exist_ok=True)

            # Save model and metadata
            model_info = {
                "model": self._sklearn_model,
                "scaler": self.scaler,
                "feature_names": self._feature_names,
                "dataset_id": self.dataset_id,
                "model_type": self.model_type,
            }

            joblib.dump(model_info, model_path)
            self.result.model_path = str(model_path)
            logger.info(f"Model saved to {model_path}")

        except Exception as e:
            logger.error(f"Error saving model: {e}")

    def _save_pytorch_model(self) -> None:
        """Save PyTorch model."""
        try:
            model_path = self.output_dir / f"{self.dataset_id}_{self.model_type}.pt"
            model_path.parent.mkdir(parents=True, exist_ok=True)

            # Save model state dict and metadata
            model_info = {
                "model_state_dict": self._model.state_dict(),
                "input_dim": getattr(self._model, "input_dim", None),
                "encoding_dims": getattr(self._model, "encoding_dims", None),
                "hidden_dim": getattr(self._model, "hidden_dim", None),
                "num_layers": getattr(self._model, "num_layers", None),
                "scaler_mean": self.scaler.mean_ if self.scaler else None,
                "scaler_scale": self.scaler.scale_ if self.scaler else None,
                "feature_names": self._feature_names,
                "dataset_id": self.dataset_id,
                "model_type": self.model_type,
            }

            torch.save(model_info, model_path)
            self.result.model_path = str(model_path)
            logger.info(f"Model saved to {model_path}")

        except Exception as e:
            logger.error(f"Error saving model: {e}")

    def get_result(self) -> TrainingResult:
        """Get training result."""
        return self.result


def get_available_models() -> List[str]:
    """Get list of available model types based on dependencies."""
    models = ["xgboost", "random_forest"]

    if XGBOOST_AVAILABLE:
        models.append("xgboost")

    if SKLEARN_AVAILABLE:
        models.extend(["random_forest", "isolation_forest"])

    if PYTORCH_AVAILABLE:
        models.extend(["lstm", "autoencoder"])

    # Remove duplicates and return
    return list(dict.fromkeys(models))


def get_all_model_types() -> List[str]:
    """Get all model types to train (including those that may not be available)."""
    return ["xgboost", "random_forest", "isolation_forest", "lstm", "autoencoder"]


def get_dataset_by_id(dataset_id: str) -> Optional[Dict[str, Any]]:
    """Get dataset information by ID."""
    return PREDEFINED_DATASETS.get(dataset_id)


def train_single_model(
    dataset_id: str,
    model_type: str,
    data_dir: str,
    output_dir: str,
) -> TrainingResult:
    """
    Train a single model on a dataset.

    Args:
        dataset_id: ID of the dataset
        model_type: Type of model to train
        data_dir: Directory containing datasets
        output_dir: Directory to save models

    Returns:
        TrainingResult with training details
    """
    pipeline = TrainingPipeline(
        dataset_id=dataset_id,
        model_type=model_type,
        data_dir=data_dir,
        output_dir=output_dir,
    )

    success = pipeline.train()
    result = pipeline.get_result()

    status = "SUCCESS" if success else "FAILED"
    logger.info(f"[{status}] {dataset_id} + {model_type}")

    return result


def train_all_models(
    dataset_ids: Optional[List[str]] = None,
    model_types: Optional[List[str]] = None,
    data_dir: str = "data",
    output_dir: str = "models",
    max_workers: int = 4,
) -> Tuple[List[TrainingResult], ModelIndex]:
    """
    Train all models on all datasets.

    Args:
        dataset_ids: List of dataset IDs to train on. If None, train on all.
        model_types: List of model types to train. If None, train all available.
        data_dir: Directory containing datasets
        output_dir: Directory to save models
        max_workers: Maximum parallel workers

    Returns:
        Tuple of (results list, model index)
    """
    # Get dataset IDs
    if dataset_ids is None:
        dataset_ids = list(PREDEFINED_DATASETS.keys())

    # Get model types
    if model_types is None:
        model_types = get_available_models()

    logger.info(f"Training on datasets: {dataset_ids}")
    logger.info(f"Model types: {model_types}")

    # Prepare model index
    model_index = ModelIndex(
        models={},
        generated_at=datetime.now().isoformat(),
    )

    # Collect results
    results: List[TrainingResult] = []

    # Train models
    if TQDM_AVAILABLE:
        pbar = tqdm(
            total=len(dataset_ids) * len(model_types),
            desc="Training models",
            unit="model",
        )

    for dataset_id in dataset_ids:
        dataset_info = get_dataset_by_id(dataset_id)
        if not dataset_info:
            logger.warning(f"Unknown dataset: {dataset_id}")
            continue

        for model_type in model_types:
            if TQDM_AVAILABLE:
                pbar.set_postfix({"dataset": dataset_id, "model": model_type})

            result = train_single_model(dataset_id, model_type, data_dir, output_dir)
            results.append(result)

            # Update model index
            model_key = f"{dataset_id}_{model_type}"
            model_index.models[model_key] = result.to_dict()

            if TQDM_AVAILABLE:
                pbar.update(1)

    if TQDM_AVAILABLE:
        pbar.close()

    # Update index counts
    model_index.total_models = len(results)
    model_index.successful = sum(1 for r in results if r.success)
    model_index.failed = model_index.total_models - model_index.successful

    # Save model index
    model_index_path = Path(output_dir) / "model_index.json"
    model_index.save(str(model_index_path))
    logger.info(f"Model index saved to {model_index_path}")

    return results, model_index


def print_summary(results: List[TrainingResult], model_index: ModelIndex) -> None:
    """Print training summary."""
    print("\n" + "=" * 70)
    print("TRAINING SUMMARY")
    print("=" * 70)

    print(f"\nTotal models trained: {model_index.total_models}")
    print(f"Successful: {model_index.successful}")
    print(f"Failed: {model_index.failed}")

    # Group by dataset
    print("\n--- Results by Dataset ---")
    dataset_results: Dict[str, List[TrainingResult]] = {}
    for r in results:
        if r.dataset_id not in dataset_results:
            dataset_results[r.dataset_id] = []
        dataset_results[r.dataset_id].append(r)

    for dataset_id, dataset_res in sorted(dataset_results.items()):
        print(f"\n{dataset_id}:")
        for r in dataset_res:
            status = "✓" if r.success else "✗"
            metrics = r.metrics
            auc = metrics.get("roc_auc", 0)
            f1 = metrics.get("f1", 0)
            acc = metrics.get("accuracy", 0)
            print(
                f"  {status} {r.model_type}: "
                f"AUC={auc:.4f}, F1={f1:.4f}, Acc={acc:.4f}"
            )

    # Group by model type
    print("\n--- Results by Model Type ---")
    model_results: Dict[str, List[TrainingResult]] = {}
    for r in results:
        if r.model_type not in model_results:
            model_results[r.model_type] = []
        model_results[r.model_type].append(r)

    for model_type, model_res in sorted(model_results.items()):
        successful = sum(1 for r in model_res if r.success)
        print(f"{model_type}: {successful}/{len(model_res)} successful")

    # List saved models
    print("\n--- Saved Models ---")
    for model_key in sorted(model_index.models.keys()):
        model_info = model_index.models[model_key]
        if model_info["success"]:
            print(f"  {model_key}: {model_info['model_path']}")

    print("\n" + "=" * 70)


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Train OmniGuard fraud detection models on all predefined datasets"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Train only on specific dataset ID",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Train only specific model type",
    )
    parser.add_argument(
        "--all-models",
        action="store_true",
        help="Train all available model types",
    )
    parser.add_argument(
        "--all-datasets",
        action="store_true",
        help="Train on all predefined datasets",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Directory containing datasets",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="models",
        help="Directory to save models",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=4,
        help="Maximum parallel workers for training",
    )

    args = parser.parse_args()

    # Determine datasets to train
    if args.dataset:
        dataset_ids = [args.dataset]
        if dataset_ids[0] not in PREDEFINED_DATASETS:
            logger.error(f"Unknown dataset: {dataset_ids[0]}")
            logger.info(f"Available datasets: {list(PREDEFINED_DATASETS.keys())}")
            sys.exit(1)
    else:
        dataset_ids = list(PREDEFINED_DATASETS.keys()) if args.all_datasets else None

    # Determine model types to train
    if args.model:
        model_types = [args.model]
        available = get_available_models()
        if model_types[0] not in available:
            logger.error(f"Model type not available: {model_types[0]}")
            logger.info(f"Available model types: {available}")
            sys.exit(1)
    else:
        model_types = get_available_models() if args.all_models else None

    # Train models
    logger.info("Starting model training...")
    start_time = time.time()

    results, model_index = train_all_models(
        dataset_ids=dataset_ids,
        model_types=model_types,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        max_workers=args.max_workers,
    )

    elapsed_time = time.time() - start_time
    print_summary(results, model_index)

    print(f"\nTotal training time: {elapsed_time:.2f} seconds")
    print(f"Model index saved to: {args.output_dir}/model_index.json")

    # Exit with error code if any failures
    if model_index.failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
