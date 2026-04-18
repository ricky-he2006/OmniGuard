"""Neural Network model for fraud detection."""

from typing import Any, Dict, Optional, Union
import numpy as np
import pandas as pd
import warnings

from .base import BaseModel

# Try to import PyTorch, fall back to sklearn if not available
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    warnings.warn("PyTorch not available, will use sklearn MLP instead")


class FraudNet(nn.Module):
    """PyTorch neural network model for fraud detection."""

    def __init__(self, input_size: int, hidden_layers: list, dropout: float):
        super().__init__()
        layers = []
        prev_size = input_size

        for hidden_size in hidden_layers:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_size = hidden_size

        layers.append(nn.Linear(prev_size, 1))
        layers.append(nn.Sigmoid())

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class NeuralNetworkModel(BaseModel):
    """Neural Network for fraud classification."""

    def __init__(self, 
                 name: str = "neural_network",
                 model_path: Optional[str] = None,
                 hidden_layers: list = [64, 32],
                 dropout: float = 0.3,
                 learning_rate: float = 0.001,
                 batch_size: int = 32,
                 epochs: int = 50,
                 random_state: int = 42,
                 use_pytorch: bool = True):
        """
        Initialize Neural Network model.

        Args:
            name: Model name
            model_path: Path to save/load model
            hidden_layers: List of hidden layer sizes
            dropout: Dropout rate
            learning_rate: Learning rate
            batch_size: Batch size for training
            epochs: Number of training epochs
            random_state: Random seed
            use_pytorch: Whether to use PyTorch (fallback to sklearn if False)
        """
        super().__init__(name, model_path)
        self.hidden_layers = hidden_layers
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.random_state = random_state
        self.use_pytorch = use_pytorch and TORCH_AVAILABLE

        self.model = None
        self.input_size = None
        self.scaler = None
        self._model_class_name = "FraudNet"  # For pickling

    def _create_pytorch_model(self, input_size: int) -> None:
        """Create PyTorch neural network model."""
        self.model = FraudNet(input_size, self.hidden_layers, self.dropout)

    def _create_sklearn_model(self, input_size: int) -> None:
        """Create sklearn MLP model."""
        from sklearn.neural_network import MLPClassifier
        self.model = MLPClassifier(
            hidden_layer_sizes=self.hidden_layers,
            max_iter=self.epochs,
            learning_rate_init=self.learning_rate,
            random_state=self.random_state,
            early_stopping=True,
            n_iter_no_change=10
        )

    def _prepare_data_pytorch(self, X: np.ndarray, y: np.ndarray) -> tuple:
        """Prepare data for PyTorch training."""
        X_tensor = torch.FloatTensor(X)
        y_tensor = torch.FloatTensor(y).unsqueeze(1)
        return X_tensor, y_tensor

    def train(self, X: Union[pd.DataFrame, np.ndarray], 
              y: Optional[Union[pd.Series, np.ndarray]] = None) -> Dict[str, Any]:
        """
        Train the Neural Network model.

        Args:
            X: Feature matrix
            y: Target labels (required)

        Returns:
            Dictionary of training metrics
        """
        if y is None:
            raise ValueError("Target labels (y) are required for Neural Network training")

        if isinstance(X, pd.DataFrame):
            X = X.values

        # Initialize scaler
        from sklearn.preprocessing import StandardScaler
        self.scaler = StandardScaler()
        X = self.scaler.fit_transform(X)

        self.input_size = X.shape[1]

        if self.use_pytorch:
            self._create_pytorch_model(self.input_size)
            self._train_pytorch(X, y)
        else:
            self._create_sklearn_model(self.input_size)
            self._train_sklearn(X, y)

        self.trained = True

        # Generate training predictions
        train_pred = self.predict(X)
        train_proba = self.predict_proba(X)

        # Calculate metrics
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, f1_score
        )

        self.training_metrics = {
            'hidden_layers': self.hidden_layers,
            'dropout': self.dropout,
            'learning_rate': self.learning_rate,
            'batch_size': self.batch_size,
            'epochs': self.epochs,
            'n_samples': X.shape[0],
            'n_features': X.shape[1],
            'accuracy': float(accuracy_score(y, train_pred)),
            'precision': float(precision_score(y, train_pred, zero_division=0)),
            'recall': float(recall_score(y, train_pred, zero_division=0)),
            'f1': float(f1_score(y, train_pred, zero_division=0)),
        }

        return self.training_metrics.copy()

    def _train_pytorch(self, X: np.ndarray, y: np.ndarray) -> None:
        """Train using PyTorch."""
        X_tensor, y_tensor = self._prepare_data_pytorch(X, y)

        criterion = nn.BCELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)

        # Create data loader
        dataset = torch.utils.data.TensorDataset(X_tensor, y_tensor)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        self.model.train()
        for epoch in range(self.epochs):
            total_loss = 0
            for batch_X, batch_y in dataloader:
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            avg_loss = total_loss / len(dataloader)
            if (epoch + 1) % 10 == 0:
                print(f"Epoch [{epoch+1}/{self.epochs}], Loss: {avg_loss:.4f}")

    def _train_sklearn(self, X: np.ndarray, y: np.ndarray) -> None:
        """Train using sklearn MLP."""
        self.model.fit(X, y)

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

        if isinstance(X, pd.DataFrame):
            X = X.values

        X = self.scaler.transform(X)

        if self.use_pytorch:
            self.model.eval()
            with torch.no_grad():
                X_tensor = torch.FloatTensor(X)
                outputs = self.model(X_tensor)
                predictions = (outputs > 0.5).squeeze().numpy()
        else:
            predictions = self.model.predict(X)

        return predictions.astype(int)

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

        if isinstance(X, pd.DataFrame):
            X = X.values

        X = self.scaler.transform(X)

        if self.use_pytorch:
            self.model.eval()
            with torch.no_grad():
                X_tensor = torch.FloatTensor(X)
                outputs = self.model(X_tensor)
                return outputs.squeeze().numpy()
        else:
            proba = self.model.predict_proba(X)
            return proba[:, 1]
