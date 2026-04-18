"""Hidden Markov Model for fraud detection."""

from typing import Any, Dict, List, Optional, Union
import numpy as np
import pandas as pd
import warnings

from .base import BaseModel

try:
    from hmmlearn import hmm
    HMMLEARN_AVAILABLE = True
except ImportError:
    HMMLEARN_AVAILABLE = False
    warnings.warn("hmmlearn not available, HMM will not be available")


class HMMModel(BaseModel):
    """Hidden Markov Model for sequence-based fraud detection."""

    def __init__(self, 
                 name: str = "hmm",
                 model_path: Optional[str] = None,
                 n_components: int = 3,
                 covariance_type: str = 'diag',
                 n_iter: int = 100,
                 random_state: int = 42):
        """
        Initialize Hidden Markov Model.

        Args:
            name: Model name
            model_path: Path to save/load model
            n_components: Number of hidden states
            covariance_type: Covariance type ('diag', 'full', 'tied', 'spherical')
            n_iter: Maximum number of iterations
            random_state: Random seed
        """
        super().__init__(name, model_path)
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.n_iter = n_iter
        self.random_state = random_state

        self.model = None
        self.scaler = None
        self.threshold = None

    def _prepare_sequences(self, X: np.ndarray, sequence_lengths: Optional[List[int]] = None) -> tuple:
        """
        Prepare sequences for HMM training.

        Args:
            X: Feature matrix
            sequence_lengths: Lengths of each sequence (None for single sequence)

        Returns:
            Tuple of (sequences, lengths)
        """
        if sequence_lengths is None:
            # Treat entire dataset as one sequence
            return X, [len(X)]

        # Verify sequence lengths match
        total_length = sum(sequence_lengths)
        if total_length != len(X):
            raise ValueError(f"Sum of sequence lengths ({total_length}) does not match data length ({len(X)})")

        return X, sequence_lengths

    def train(self, X: Union[pd.DataFrame, np.ndarray], 
              y: Optional[Union[pd.Series, np.ndarray]] = None,
              sequence_lengths: Optional[List[int]] = None) -> Dict[str, Any]:
        """
        Train the Hidden Markov Model.

        Args:
            X: Feature matrix (sequences of observations)
            y: Target labels (not used, kept for interface)
            sequence_lengths: Lengths of each sequence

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

        sequences, lengths = self._prepare_sequences(X, sequence_lengths)

        # Initialize HMM model
        self.model = hmm.GaussianHMM(
            n_components=self.n_components,
            covariance_type=self.covariance_type,
            n_iter=self.n_iter,
            random_state=self.random_state,
            verbose=False
        )

        self.model.fit(sequences, lengths)
        self.trained = True

        # Calculate log probabilities for each sample
        log_probs = self.model.score_samples(sequences)

        # Set threshold based on log probability distribution
        self.threshold = np.percentile(log_probs, 10)  # Bottom 10% are anomalies

        # Generate predictions
        hidden_states = self.model.predict(sequences)
        train_pred = (log_probs < self.threshold).astype(int)

        self.training_metrics = {
            'n_components': self.n_components,
            'covariance_type': self.covariance_type,
            'n_iter': self.n_iter,
            'threshold': float(self.threshold),
            'n_samples': X.shape[0],
            'n_features': X.shape[1],
            'n_sequences': len(lengths),
            'anomalies_detected': int(train_pred.sum()),
            'anomaly_ratio': float(train_pred.mean()),
        }

        return self.training_metrics.copy()

    def predict(self, X: Union[pd.DataFrame, np.ndarray], 
                sequence_lengths: Optional[List[int]] = None) -> np.ndarray:
        """
        Predict outliers.

        Args:
            X: Feature matrix
            sequence_lengths: Lengths of each sequence

        Returns:
            Predictions (0 = normal, 1 = fraud)
        """
        if not self.trained:
            raise ValueError("Model not trained. Call train() first.")

        if isinstance(X, pd.DataFrame):
            X = X.values

        X = self.scaler.transform(X)
        sequences, lengths = self._prepare_sequences(X, sequence_lengths)

        # Calculate log probabilities
        log_probs = self.model.score_samples(sequences)

        return (log_probs < self.threshold).astype(int)

    def predict_proba(self, X: Union[pd.DataFrame, np.ndarray], 
                      sequence_lengths: Optional[List[int]] = None) -> Optional[np.ndarray]:
        """
        Get anomaly scores.

        Args:
            X: Feature matrix
            sequence_lengths: Lengths of each sequence

        Returns:
            Anomaly scores (negative log probability)
        """
        if not self.trained:
            raise ValueError("Model not trained. Call train() first.")

        if isinstance(X, pd.DataFrame):
            X = X.values

        X = self.scaler.transform(X)
        sequences, lengths = self._prepare_sequences(X, sequence_lengths)

        log_probs = self.model.score_samples(sequences)

        # Convert to anomaly probability (higher = more likely fraud)
        # Negate and normalize
        neg_log_probs = -log_probs
        min_prob = neg_log_probs.min()
        max_prob = neg_log_probs.max()
        if max_prob - min_prob > 0:
            anomaly_scores = (neg_log_probs - min_prob) / (max_prob - min_prob)
        else:
            anomaly_scores = np.ones(len(log_probs))

        return anomaly_scores

    def get_state_transitions(self) -> Optional[np.ndarray]:
        """
        Get transition probability matrix.

        Returns:
            Transition probability matrix
        """
        if self.model is not None:
            return self.model.transmat_
        return None
