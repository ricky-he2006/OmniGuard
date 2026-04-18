"""Autoencoder model for fraud detection."""

from typing import Any, Dict, Optional, Union
import numpy as np
import pandas as pd
import warnings

from .base import BaseModel

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    warnings.warn("PyTorch not available, autoencoder will not be available")


class Encoder(nn.Module):
    """Encoder for the autoencoder."""

    def __init__(self, input_size: int, hidden_sizes: list):
        super().__init__()
        layers = []
        prev_size = input_size

        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            prev_size = hidden_size

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class Decoder(nn.Module):
    """Decoder for the autoencoder."""

    def __init__(self, output_size: int, hidden_sizes: list):
        super().__init__()
        layers = []
        prev_size = hidden_sizes[-1]

        for hidden_size in reversed(hidden_sizes[:-1]):
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            prev_size = hidden_size

        layers.append(nn.Linear(prev_size, output_size))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class Autoencoder(nn.Module):
    """Full autoencoder model."""

    def __init__(self, input_size: int, hidden_sizes: list):
        super().__init__()
        self.encoder = Encoder(input_size, hidden_sizes)
        self.decoder = Decoder(input_size, hidden_sizes)

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


class AutoencoderModel(BaseModel):
    """Autoencoder for anomaly detection in fraud detection."""

    def __init__(self, 
                 name: str = "autoencoder",
                 model_path: Optional[str] = None,
                 hidden_layers: list = [32, 16, 8],
                 learning_rate: float = 0.001,
                 batch_size: int = 32,
                 epochs: int = 50,
                 contamination: float = 0.1,
                 random_state: int = 42):
        """
        Initialize Autoencoder model.

        Args:
            name: Model name
            model_path: Path to save/load model
            hidden_layers: List of hidden layer sizes
            learning_rate: Learning rate
            batch_size: Batch size for training
            epochs: Number of training epochs
            contamination: Expected proportion of anomalies
            random_state: Random seed
        """
        super().__init__(name, model_path)
        self.hidden_layers = hidden_layers
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.contamination = contamination
        self.random_state = random_state

        self.model = None
        self.input_size = None
        self.threshold = None
        self.scaler = None

    def _init_model(self, input_size: int) -> None:
        """Initialize the autoencoder model."""
        self.model = Autoencoder(input_size, self.hidden_layers)

    def _prepare_data(self, X: np.ndarray) -> torch.Tensor:
        """Prepare data for PyTorch training."""
        return torch.FloatTensor(X)

    def train(self, X: Union[pd.DataFrame, np.ndarray], 
              y: Optional[Union[pd.Series, np.ndarray]] = None) -> Dict[str, Any]:
        """
        Train the Autoencoder model.

        Args:
            X: Feature matrix (unsupervised - no labels needed)
            y: Target labels (not used, kept for interface)

        Returns:
            Dictionary of training metrics
        """
        if isinstance(X, pd.DataFrame):
            X = X.values

        # Initialize scaler
        from sklearn.preprocessing import StandardScaler
        self.scaler = StandardScaler()
        X = self.scaler.fit_transform(X)

        self.input_size = X.shape[1]
        self._init_model(self.input_size)

        X_tensor = self._prepare_data(X)

        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)

        # Create data loader
        dataset = torch.utils.data.TensorDataset(X_tensor, X_tensor)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        self.model.train()
        for epoch in range(self.epochs):
            total_loss = 0
            for batch_X, _ in dataloader:
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_X)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            avg_loss = total_loss / len(dataloader)

        # Calculate reconstruction errors for threshold
        self.model.eval()
        with torch.no_grad():
            reconstructed = self.model(X_tensor)
            errors = torch.mean((X_tensor - reconstructed) ** 2, dim=1).numpy()

        # Set threshold based on contamination
        self.threshold = np.percentile(errors, (1 - self.contamination) * 100)

        # Generate training predictions
        train_pred = (errors > self.threshold).astype(int)

        self.trained = True

        self.training_metrics = {
            'hidden_layers': self.hidden_layers,
            'learning_rate': self.learning_rate,
            'batch_size': self.batch_size,
            'epochs': self.epochs,
            'contamination': self.contamination,
            'threshold': float(self.threshold),
            'n_samples': X.shape[0],
            'n_features': X.shape[1],
            'anomalies_detected': int(train_pred.sum()),
            'anomaly_ratio': float(train_pred.mean()),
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

        if isinstance(X, pd.DataFrame):
            X = X.values

        X = self.scaler.transform(X)
        X_tensor = self._prepare_data(X)

        self.model.eval()
        with torch.no_grad():
            reconstructed = self.model(X_tensor)
            errors = torch.mean((X_tensor - reconstructed) ** 2, dim=1).numpy()

        return (errors > self.threshold).astype(int)

    def predict_proba(self, X: Union[pd.DataFrame, np.ndarray]) -> Optional[np.ndarray]:
        """
        Get anomaly scores.

        Args:
            X: Feature matrix

        Returns:
            Anomaly scores (reconstruction error)
        """
        if not self.trained:
            raise ValueError("Model not trained. Call train() first.")

        if isinstance(X, pd.DataFrame):
            X = X.values

        X = self.scaler.transform(X)
        X_tensor = self._prepare_data(X)

        self.model.eval()
        with torch.no_grad():
            reconstructed = self.model(X_tensor)
            errors = torch.mean((X_tensor - reconstructed) ** 2, dim=1).numpy()

        # Normalize errors to [0, 1]
        min_error = errors.min()
        max_error = errors.max()
        if max_error - min_error > 0:
            normalized_errors = (errors - min_error) / (max_error - min_error)
        else:
            normalized_errors = np.zeros(len(errors))

        return normalized_errors
