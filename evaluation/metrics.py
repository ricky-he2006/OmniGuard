"""
Evaluation Metrics for OmniGuard Fraud Detection System.

Provides comprehensive evaluation metrics for fraud detection models,
with special handling for imbalanced datasets.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    pr_auc_score,
    confusion_matrix,
    classification_report,
    precision_recall_curve,
    roc_curve,
    average_precision_score,
)

logger = logging.getLogger(__name__)


@dataclass
class EvaluationConfig:
    """Configuration for model evaluation."""

    primary_metric: str = "roc_auc"
    threshold_tuning: bool = True
    threshold_method: str = "youden_j"  # youden_j, max_f1, max_recall
    target_recall: float = 0.95

    metrics: List[str] = field(default_factory=lambda: [
        "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc",
        "precision_at_k", "recall_at_k", "fpr_at_tpr"
    ])

    plots: List[str] = field(default_factory=lambda: [
        "confusion_matrix", "roc_curve", "pr_curve", "precision_recall_vs_threshold"
    ])

    output_dir: str = "evaluation"


class FraudDetectionMetrics:
    """Comprehensive metrics for fraud detection evaluation."""

    def __init__(self, config: Optional[EvaluationConfig] = None):
        """Initialize the metrics calculator."""
        self.config = config or EvaluationConfig()
        self._threshold: float = 0.5

    def calculate_all(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """
        Calculate all evaluation metrics.

        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            y_proba: Predicted probabilities (optional)

        Returns:
            Dictionary of metric names to values
        """
        metrics = {}

        # Basic metrics
        metrics["accuracy"] = accuracy_score(y_true, y_pred)
        metrics["precision"] = precision_score(y_true, y_pred, zero_division=0)
        metrics["recall"] = recall_score(y_true, y_pred, zero_division=0)
        metrics["f1"] = f1_score(y_true, y_pred, zero_division=0)

        # ROC-AUC if probabilities available
        if y_proba is not None:
            if len(y_proba.shape) > 1:
                y_proba = y_proba[:, 1]
            try:
                metrics["roc_auc"] = roc_auc_score(y_true, y_proba)
                metrics["pr_auc"] = pr_auc_score(y_true, y_proba)
            except ValueError:
                metrics["roc_auc"] = 0.5
                metrics["pr_auc"] = 0.5
        else:
            metrics["roc_auc"] = 0.5
            metrics["pr_auc"] = 0.5

        # Imbalanced-specific metrics
        metrics["precision_at_k"] = self._precision_at_k(y_true, y_proba, k=100)
        metrics["recall_at_k"] = self._recall_at_k(y_true, y_proba, k=100)

        # False positive rate at target recall
        if y_proba is not None:
            metrics["fpr_at_tpr"] = self._fpr_at_target_recall(y_true, y_proba, self.config.target_recall)

        # Imbalance ratio
        n_fraud = np.sum(y_true)
        n_total = len(y_true)
        metrics["fraud_ratio"] = n_fraud / n_total if n_total > 0 else 0

        # Class balance metrics
        metrics["balanced_accuracy"] = (metrics["recall"] + (1 - self._fpr(y_true, y_pred))) / 2

        return metrics

    def _precision_at_k(self, y_true: np.ndarray, y_proba: Optional[np.ndarray], k: int = 100) -> float:
        """Calculate precision at k (top k predictions)."""
        if y_proba is None:
            return 0.0

        if len(y_proba.shape) > 1:
            y_proba = y_proba[:, 1]

        # Get indices of top k predictions
        top_k_indices = np.argsort(y_proba)[-k:]

        # Calculate precision
        tp = np.sum(y_true[top_k_indices])
        return tp / k if k > 0 else 0.0

    def _recall_at_k(self, y_true: np.ndarray, y_proba: Optional[np.ndarray], k: int = 100) -> float:
        """Calculate recall at k (top k predictions)."""
        if y_proba is None:
            return 0.0

        if len(y_proba.shape) > 1:
            y_proba = y_proba[:, 1]

        # Get indices of top k predictions
        top_k_indices = np.argsort(y_proba)[-k:]

        # Calculate recall
        tp = np.sum(y_true[top_k_indices])
        n_fraud = np.sum(y_true)

        return tp / n_fraud if n_fraud > 0 else 0.0

    def _fpr(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate false positive rate."""
        tn = np.sum((y_true == 0) & (y_pred == 0))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        return fp / (fp + tn) if (fp + tn) > 0 else 0.0

    def _fpr_at_target_recall(self, y_true: np.ndarray, y_proba: np.ndarray, target_recall: float) -> float:
        """Calculate FPR at target TPR (recall)."""
        if len(y_proba.shape) > 1:
            y_proba = y_proba[:, 1]

        fpr, tpr, thresholds = roc_curve(y_true, y_proba)

        # Find threshold that gives target recall
        valid_idx = np.where(tpr >= target_recall)[0]
        if len(valid_idx) > 0:
            idx = valid_idx[0]
            return float(fpr[idx])
        return 0.0

    def find_optimal_threshold(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        method: str = "youden_j",
    ) -> Tuple[float, Dict[str, float]]:
        """
        Find the optimal decision threshold.

        Args:
            y_true: Ground truth labels
            y_proba: Predicted probabilities
            method: Optimization method

        Returns:
            Tuple of (optimal threshold, metrics at threshold)
        """
        if len(y_proba.shape) > 1:
            y_proba = y_proba[:, 1]

        fpr, tpr, thresholds = roc_curve(y_true, y_proba)

        if method == "youden_j":
            # Maximize Youden's J statistic
            youden_j = tpr - fpr
            optimal_idx = np.argmax(youden_j)
        elif method == "max_f1":
            # Maximize F1 score
            precision_vals = tpr / (tpr + fpr + 1e-8)
            f1_vals = 2 * precision_vals * tpr / (precision_vals + tpr + 1e-8)
            optimal_idx = np.argmax(f1_vals)
        elif method == "max_recall":
            # Maximize recall while maintaining precision
            precision_vals = tpr / (tpr + fpr + 1e-8)
            valid_idx = np.where(precision_vals >= 0.5)[0]
            optimal_idx = valid_idx[-1] if len(valid_idx) > 0 else 0
        else:
            optimal_idx = len(thresholds) // 2

        optimal_threshold = thresholds[optimal_idx]
        optimal_fpr = fpr[optimal_idx]
        optimal_tpr = tpr[optimal_idx]

        # Calculate precision at this threshold
        y_pred = (y_proba >= optimal_threshold).astype(int)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        return optimal_threshold, {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "fpr": optimal_fpr,
            "tpr": optimal_tpr,
        }

    def generate_report(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None,
        output_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Generate a comprehensive evaluation report.

        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            y_proba: Predicted probabilities (optional)
            output_dir: Directory to save plots

        Returns:
            Report dictionary with metrics and plots
        """
        # Calculate metrics
        metrics = self.calculate_all(y_true, y_pred, y_proba)

        # Find optimal threshold if probabilities available
        threshold_info = {}
        if y_proba is not None:
            optimal_threshold, threshold_metrics = self.find_optimal_threshold(y_true, y_proba)
            threshold_info = {
                "optimal_threshold": optimal_threshold,
                "metrics_at_optimal": threshold_metrics,
            }

        # Generate plots
        plots = {}
        output_path = Path(output_dir or self.config.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        if y_proba is not None:
            if "roc_curve" in self.config.plots:
                plots["roc_curve"] = self._plot_roc_curve(y_true, y_proba, output_path)

            if "pr_curve" in self.config.plots:
                plots["pr_curve"] = self._plot_pr_curve(y_true, y_proba, output_path)

            if "precision_recall_vs_threshold" in self.config.plots:
                plots["pr_vs_threshold"] = self._plot_pr_vs_threshold(y_true, y_proba, output_path)

        if "confusion_matrix" in self.config.plots:
            plots["confusion_matrix"] = self._plot_confusion_matrix(
                y_true, y_pred, output_path
            )

        return {
            "metrics": metrics,
            "threshold_info": threshold_info,
            "plots": plots,
            "report_path": str(output_path),
        }

    def _plot_roc_curve(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        output_path: Path,
    ) -> str:
        """Plot and save ROC curve."""
        if len(y_proba.shape) > 1:
            y_proba = y_proba[:, 1]

        fpr, tpr, thresholds = roc_curve(y_true, y_proba)
        roc_auc = roc_auc_score(y_true, y_proba)

        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.3f})")
        plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--", label="Random")
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("Receiver Operating Characteristic (ROC) Curve")
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)

        filepath = output_path / "roc_curve.png"
        plt.savefig(filepath, dpi=150, bbox_inches="tight")
        plt.close()

        return str(filepath)

    def _plot_pr_curve(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        output_path: Path,
    ) -> str:
        """Plot and save Precision-Recall curve."""
        if len(y_proba.shape) > 1:
            y_proba = y_proba[:, 1]

        precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
        pr_auc = auc(recall, precision)

        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, color="darkorange", lw=2, label=f"PR curve (AUC = {pr_auc:.3f})")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Precision-Recall Curve")
        plt.legend(loc="lower left")
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.grid(True, alpha=0.3)

        filepath = output_path / "pr_curve.png"
        plt.savefig(filepath, dpi=150, bbox_inches="tight")
        plt.close()

        return str(filepath)

    def _plot_pr_vs_threshold(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        output_path: Path,
    ) -> str:
        """Plot precision and recall vs threshold."""
        if len(y_proba.shape) > 1:
            y_proba = y_proba[:, 1]

        precision, recall, thresholds = precision_recall_curve(y_true, y_proba)

        # Remove last threshold (infinite)
        thresholds = thresholds[:-1]

        plt.figure(figsize=(8, 6))
        plt.plot(thresholds, precision[:-1], color="blue", label="Precision")
        plt.plot(thresholds, recall[:-1], color="red", label="Recall")
        plt.xlabel("Threshold")
        plt.ylabel("Score")
        plt.title("Precision and Recall vs Threshold")
        plt.legend(loc="lower left")
        plt.xlim([0.0, 1.0])
        plt.grid(True, alpha=0.3)

        filepath = output_path / "pr_vs_threshold.png"
        plt.savefig(filepath, dpi=150, bbox_inches="tight")
        plt.close()

        return str(filepath)

    def _plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        output_path: Path,
    ) -> str:
        """Plot and save confusion matrix."""
        cm = confusion_matrix(y_true, y_pred)

        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Normal", "Fraud"],
            yticklabels=["Normal", "Fraud"],
        )
        plt.xlabel("Predicted Label")
        plt.ylabel("True Label")
        plt.title("Confusion Matrix")

        filepath = output_path / "confusion_matrix.png"
        plt.savefig(filepath, dpi=150, bbox_inches="tight")
        plt.close()

        return str(filepath)


class ModelComparison:
    """Compare multiple models."""

    def __init__(self, config: Optional[EvaluationConfig] = None):
        """Initialize the model comparator."""
        self.config = config or EvaluationConfig()
        self._metrics: Dict[str, Dict[str, float]] = {}

    def add_model(
        self,
        name: str,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None,
    ) -> None:
        """Add model results for comparison."""
        metrics = FraudDetectionMetrics(self.config).calculate_all(y_true, y_pred, y_proba)
        self._metrics[name] = metrics

    def compare(self) -> pd.DataFrame:
        """Get comparison as DataFrame."""
        df = pd.DataFrame(self._metrics).T
        return df.sort_values(by=self.config.primary_metric, ascending=False)

    def plot_comparison(self, metric: Optional[str] = None) -> plt.Figure:
        """Create comparison plot."""
        df = self.compare()

        metric = metric or self.config.primary_metric
        if metric not in df.columns:
            metric = df.columns[0]

        fig, ax = plt.subplots(figsize=(10, 6))
        df[metric].plot(kind="bar", ax=ax, color="steelblue")
        ax.set_ylabel(metric)
        ax.set_title(f"Model Comparison by {metric}")
        ax.tick_params(axis="x", rotation=45)
        ax.grid(True, alpha=0.3)

        # Add value labels on bars
        for i, v in enumerate(df[metric]):
            ax.text(i, v + 0.01, f"{v:.3f}", ha="center", va="bottom")

        return fig
