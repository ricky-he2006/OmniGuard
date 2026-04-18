"""
Synthetic Data Generation for OmniGuard Fraud Detection System.

Generates synthetic fraud detection datasets for training and testing
when real data is not available.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class SyntheticConfig:
    """Configuration for synthetic data generation."""

    n_samples: int = 10000
    n_features: int = 30
    fraud_ratio: float = 0.01  # 1% fraud
    signal_strength: float = 2.0  # Strength of fraud signals
    random_state: int = 42


class SyntheticFraudGenerator:
    """
    Generator for synthetic fraud detection datasets.

    Creates realistic fraud patterns with:
    - Normal transactions with some noise
    - Fraud transactions with distinct patterns
    - Realistic feature correlations
    """

    def __init__(self, config: Optional[SyntheticConfig] = None):
        """
        Initialize the generator.

        Args:
            config: Synthetic data configuration
        """
        self.config = config or SyntheticConfig()
        self.rng = np.random.default_rng(self.config.random_state)
        self._feature_names: List[str] = []

    def generate(self) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Generate a synthetic fraud dataset.

        Returns:
            Tuple of (features DataFrame, target Series)
        """
        n_normal = int(self.config.n_samples * (1 - self.config.fraud_ratio))
        n_fraud = self.config.n_samples - n_normal

        # Generate normal transactions
        X_normal, features_normal = self._generate_normal_transactions(n_normal)

        # Generate fraud transactions
        X_fraud, features_fraud = self._generate_fraud_transactions(n_fraud)

        # Combine
        X = pd.concat([X_normal, X_fraud], ignore_index=True)
        y = pd.Series([0] * n_normal + [1] * n_fraud, name="Class")

        # Shuffle
        idx = self.rng.permutation(len(X))
        X = X.iloc[idx].reset_index(drop=True)
        y = y.iloc[idx].reset_index(drop=True)

        self._feature_names = list(X.columns)

        logger.info(f"Generated {len(X)} samples: {n_normal} normal, {n_fraud} fraud")
        logger.info(f"Fraud ratio: {self.config.fraud_ratio:.2%}")

        return X, y

    def _generate_normal_transactions(self, n: int) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Generate normal transaction patterns."""
        # Time features
        hour = self.rng.integers(0, 24, n)
        day_of_week = self.rng.integers(0, 7, n)

        # Amount features (right-skewed like real transactions)
        amount = self.rng.lognormal(mean=5.5, sigma=1.5, size=n)

        # V1-V28 style features (PCA-like)
        v_features = self.rng.normal(0, 1, (n, 28))

        # Other features
        transaction_type = self.rng.choice([0, 1, 2], n, p=[0.5, 0.3, 0.2])
        merchant_category = self.rng.integers(0, 20, n)
        distance_from_home = self.rng.exponential(100, n)
        distance_from_last = self.rng.exponential(50, n)

        # Create DataFrame
        data = {
            "Time": self.rng.integers(0, 86400, n),  # Seconds in day
            "Amount": amount,
            "Hour": hour,
            "DayOfWeek": day_of_week,
            "TransactionType": transaction_type,
            "MerchantCategory": merchant_category,
            "DistanceFromHome": distance_from_home,
            "DistanceFromLast": distance_from_last,
        }

        # Add V features
        for i in range(28):
            data[f"V{i+1}"] = v_features[:, i]

        X = pd.DataFrame(data)

        return X, data

    def _generate_fraud_transactions(self, n: int) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Generate fraudulent transaction patterns."""
        # Time features - fraud often at unusual hours
        hour = self.rng.integers(0, 24, n)
        hour[self.rng.random(n) > 0.5] = self.rng.choice([0, 1, 2, 3, 4, 22, 23], n // 2)

        # Amount - fraud often has higher amounts
        amount = self.rng.lognormal(mean=7.0, sigma=1.8, size=n) * self.rng.uniform(1.5, 3.0, n)

        # V features - shifted to distinct patterns
        v_features = self.rng.normal(2, 1.5, (n, 28))
        v_features[self.rng.random((n, 28)) > 0.8] = self.rng.normal(-2, 1, np.sum(self.rng.random((n, 28)) > 0.8))

        # Other fraud patterns
        transaction_type = self.rng.choice([0, 1, 2], n, p=[0.2, 0.3, 0.5])
        merchant_category = self.rng.choice(range(20), n, p=[0.05] * 20)
        distance_from_home = self.rng.exponential(500, n)  # Much farther
        distance_from_last = self.rng.exponential(1000, n)  # Very far from last

        # Create DataFrame
        data = {
            "Time": self.rng.integers(0, 86400, n),
            "Amount": amount,
            "Hour": hour,
            "DayOfWeek": day_of_week,
            "TransactionType": transaction_type,
            "MerchantCategory": merchant_category,
            "DistanceFromHome": distance_from_home,
            "DistanceFromLast": distance_from_last,
        }

        # Add V features
        for i in range(28):
            data[f"V{i+1}"] = v_features[:, i]

        X = pd.DataFrame(data)

        return X, data

    def add_noise(self, X: pd.DataFrame, noise_level: float = 0.01) -> pd.DataFrame:
        """Add noise to features."""
        X_noisy = X.copy()
        numeric_cols = X_noisy.select_dtypes(include=[np.number]).columns

        for col in numeric_cols:
            noise = self.rng.normal(0, noise_level * X_noisy[col].std(), len(X_noisy))
            X_noisy[col] = X_noisy[col] + noise

        return X_noisy


class SyntheticTimeSeriesFraudGenerator:
    """
    Generator for synthetic time-series fraud detection datasets.

    Creates sequences of transactions with fraud patterns.
    """

    def __init__(self, config: Optional[SyntheticConfig] = None):
        """Initialize the generator."""
        self.config = config or SyntheticConfig()
        self.rng = np.random.default_rng(self.config.random_state)

    def generate_sequences(
        self,
        n_sequences: int = 1000,
        sequence_length: int = 10,
        seq_feature_size: int = 10,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate sequence data for RNN/LSTM training.

        Args:
            n_sequences: Number of sequences to generate
            sequence_length: Length of each sequence
            seq_feature_size: Number of features per timestep

        Returns:
            Tuple of (X, y) arrays
            X: (n_sequences, sequence_length, seq_feature_size)
            y: (n_sequences,) - labels for each sequence
        """
        X = []
        y = []

        for _ in range(n_sequences):
            # Random sequence length
            seq_len = self.rng.integers(sequence_length // 2, sequence_length + 5)
            seq = self._generate_sequence(seq_len, seq_feature_size)
            X.append(seq)

            # Sequence label (1 if any fraud in sequence)
            has_fraud = np.any(seq[:, -1] == 1)
            y.append(1 if has_fraud else 0)

        X = np.array(X)
        y = np.array(y)

        logger.info(f"Generated {len(X)} sequences: {np.sum(y)} with fraud")

        return X, y

    def _generate_sequence(
        self,
        length: int,
        feature_size: int,
    ) -> np.ndarray:
        """Generate a single sequence."""
        seq = np.zeros((length, feature_size))

        # Normal pattern
        seq[:, 0] = np.arange(length)  # Time
        seq[:, 1] = self.rng.lognormal(5, 1, length)  # Amount
        seq[:, 2] = self.rng.integers(0, 24, length)  # Hour
        seq[:, 3] = self.rng.integers(0, 7, length)  # Day of week

        # Features 4+ are numeric patterns
        for i in range(4, feature_size - 1):
            seq[:, i] = self.rng.normal(0, 1, length)

        # Fraud flag (last column) - sparse fraud events
        fraud_positions = self.rng.random(length) < (self.config.fraud_ratio / length)
        seq[:, -1] = fraud_positions.astype(int)

        return seq


class SyntheticGraphFraudGenerator:
    """
    Generator for synthetic graph-based fraud detection datasets.

    Creates graphs where nodes represent entities (users, transactions)
    and edges represent relationships.
    """

    def __init__(self, config: Optional[SyntheticConfig] = None):
        """Initialize the generator."""
        self.config = config or SyntheticConfig()
        self.rng = np.random.default_rng(self.config.random_state)

    def generate_graph(
        self,
        n_users: int = 1000,
        n_transactions: int = 5000,
        avg_connections: int = 5,
    ) -> Dict[str, Any]:
        """
        Generate a synthetic fraud graph.

        Args:
            n_users: Number of user nodes
            n_transactions: Number of transaction nodes
            avg_connections: Average edges per node

        Returns:
            Dictionary with graph data
        """
        # Create users
        users = []
        for i in range(n_users):
            is_fraud_user = self.rng.random() < self.config.fraud_ratio
            users.append({
                "id": f"user_{i}",
                "type": "user",
                "is_fraud": is_fraud_user,
                "score": self.rng.uniform(0, 1),
            })

        # Create transactions
        transactions = []
        for i in range(n_transactions):
            is_fraud = self.rng.random() < self.config.fraud_ratio
            user_idx = self.rng.integers(0, n_users)
            transactions.append({
                "id": f"tx_{i}",
                "type": "transaction",
                "is_fraud": is_fraud,
                "amount": self.rng.lognormal(5, 1) if not is_fraud else self.rng.lognormal(7, 1.5),
                "user_id": f"user_{user_idx}",
                "score": self.rng.uniform(0, 1),
            })

        # Create edges
        edges = []
        for tx in transactions:
            # Connect to user
            edges.append({
                "source": tx["user_id"],
                "target": tx["id"],
                "type": "transaction_for",
            })

            # Create some cross-transaction edges (network fraud patterns)
            if self.rng.random() < (avg_connections / n_transactions):
                other_tx = self.rng.choice(transactions)
                if other_tx["id"] != tx["id"]:
                    edges.append({
                        "source": tx["id"],
                        "target": other_tx["id"],
                        "type": "related_transaction",
                    })

        return {
            "users": users,
            "transactions": transactions,
            "edges": edges,
            "config": {
                "n_users": n_users,
                "n_transactions": n_transactions,
                "avg_connections": avg_connections,
            },
        }

    def generate_pyg_data(self, **kwargs) -> Any:
        """Generate data in PyTorch Geometric format."""
        try:
            import torch
            from torch_geometric.data import Data
        except ImportError:
            raise ImportError("torch_geometric is required for graph generation")

        graph_data = self.generate_graph(**kwargs)

        # Node features
        all_nodes = graph_data["users"] + graph_data["transactions"]
        n_nodes = len(all_nodes)

        # Feature matrix: [is_fraud, score, amount (if tx)]
        feature_size = 3
        x = torch.zeros(n_nodes, feature_size)

        for i, node in enumerate(all_nodes):
            if node["type"] == "user":
                x[i, 0] = node["is_fraud"]
                x[i, 1] = node["score"]
            else:  # transaction
                x[i, 0] = node["is_fraud"]
                x[i, 1] = node["score"]
                x[i, 2] = np.log1p(node["amount"])

        # Edge index
        edge_index = []
        for edge in graph_data["edges"]:
            src_idx = next((i for i, n in enumerate(all_nodes) if n["id"] == edge["source"]), None)
            tgt_idx = next((i for i, n in enumerate(all_nodes) if n["id"] == edge["target"]), None)
            if src_idx is not None and tgt_idx is not None:
                edge_index.append([src_idx, tgt_idx])

        edge_index = torch.tensor(edge_index, dtype=torch.long).t() if edge_index else torch.empty((2, 0), dtype=torch.long)

        # Labels
        y = torch.tensor([n["is_fraud"] for n in all_nodes], dtype=torch.long)

        return Data(x=x, edge_index=edge_index, y=y)
