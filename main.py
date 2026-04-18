#!/usr/bin/env python3
"""
OmniGuard - Fraud Detection System Main Entry Point

A production-ready fraud detection system supporting:
- Multiple model types (XGBoost, cuML, PyTorch, GNN)
- GPU acceleration via RAPIDS cuML
- SQL-based data cleaning
- Comprehensive evaluation with imbalanced data metrics
- REST API for predictions

Usage:
    # Train and evaluate a model
    python main.py train --dataset credit_card_fraud --model xgboost

    # Run predictions
    python main.py predict --model model_id --data data.json

    # Start the API server
    python main.py serve --port 8000

    # Evaluate a trained model
    python main.py evaluate --model model_id
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime

import pandas as pd
import numpy as np

# Import core components
from data.loaders import (
    CreditCardFraudLoader,
    VehicleInsuranceFraudLoader,
    get_loader,
    load_base_dataset,
    PREDEFINED_DATASETS,
    get_predefined_datasets,
    get_dataset_by_id,
)
from data.synthetic import SyntheticFraudGenerator, SyntheticTimeSeriesFraudGenerator
from pipelines.preprocessing import BasePreprocessor, PreprocessingConfig
from models.registry import registry, ModelConfig, BaseModel
from training.pipeline import TrainingPipeline, TrainingConfig
from evaluation.metrics import FraudDetectionMetrics, EvaluationConfig, ModelComparison
from sql_cleaning.cleaner import SQLDataCleaner, CleaningConfig

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("omniguard")


@dataclass
class AppState:
    """Application state."""
    preprocessor: BasePreprocessor = None
    model: BaseModel = None
    metrics_calculator: FraudDetectionMetrics = None

    def __post_init__(self):
        self.preprocessor = BasePreprocessor(PreprocessingConfig())
        self.metrics_calculator = FraudDetectionMetrics(EvaluationConfig())


class FraudDetectionApp:
    """Main application for fraud detection."""

    def __init__(self, data_dir: str = "data", models_dir: str = "models"):
        """Initialize the application."""
        self.data_dir = Path(data_dir)
        self.models_dir = Path(models_dir)
        self.state = AppState()
        self._trained_models: Dict[str, BaseModel] = {}
        self._predefined_datasets = PREDEFINED_DATASETS

        # Create directories
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)

    def list_predefined_datasets(self) -> List[Dict[str, Any]]:
        """List all predefined datasets with metadata."""
        return list(self._predefined_datasets.values())

    def get_predefined_dataset(self, dataset_id: str) -> Optional[Dict[str, Any]]:
        """Get a predefined dataset by ID."""
        return self._predefined_datasets.get(dataset_id)

    def load_dataset(self, dataset_name: str, use_synthetic: bool = False) -> tuple:
        """
        Load a dataset.

        Args:
            dataset_name: Name of the dataset
            use_synthetic: Use synthetic data instead of real data

        Returns:
            Tuple of (X, y, dataset_info)
        """
        if use_synthetic:
            generator = SyntheticFraudGenerator()
            X, y = generator.generate()
            return X, y, type("DatasetInfo", (), {"name": "synthetic"})()

        # Try to load base dataset
        loader = get_loader(dataset_name, str(self.data_dir))
        if loader:
            X, y = loader.load()
            return X, y, loader.info()

        raise ValueError(f"Unknown dataset: {dataset_name}")

    def train_model(
        self,
        dataset_name: str,
        model_type: str,
        model_name: Optional[str] = None,
        gpu_enabled: bool = True,
        use_smote: bool = False,
        use_class_weighting: bool = True,
        output_dir: Optional[str] = None,
    ) -> BaseModel:
        """
        Train a fraud detection model.

        Args:
            dataset_name: Name of the dataset
            model_type: Type of model (xgboost, random_forest, lstm, etc.)
            model_name: Name for the saved model
            gpu_enabled: Enable GPU acceleration
            use_smote: Use SMOTE for imbalanced data
            use_class_weighting: Use class weighting
            output_dir: Directory to save the model

        Returns:
            Trained model
        """
        logger.info(f"Loading dataset: {dataset_name}")
        X, y, _ = self.load_dataset(dataset_name)

        logger.info(f"Training data: {X.shape[0]} samples, {X.shape[1]} features")
        logger.info(f"Fraud ratio: {y.mean():.2%}")

        # Prepare data
        X_preprocessed = self.state.preprocessor.fit_transform(X)

        # Create model
        model_config = ModelConfig(
            name=model_name or f"{model_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            model_type=model_type,
            gpu_enabled=gpu_enabled,
            parameters={
                "use_smote": use_smote,
                "use_class_weighting": use_class_weighting,
            },
        )

        model = registry.create(model_config)

        # Train
        training_config = TrainingConfig(
            random_state=42,
            use_smote=use_smote,
            use_class_weighting=use_class_weighting,
            gpu_enabled=gpu_enabled,
        )

        pipeline = TrainingPipeline(
            model=model,
            config=training_config,
            preprocessor=self.state.preprocessor,
        )

        history = pipeline.train(
            X_preprocessed.values,
            y.values,
        )

        # Evaluate
        y_pred = model.predict(X_preprocessed.values)
        metrics = self.state.metrics_calculator.calculate_all(
            y.values,
            y_pred,
            model.predict_proba(X_preprocessed.values) if hasattr(model, "predict_proba") else None,
        )

        logger.info(f"Training completed. Metrics: {metrics}")

        # Save model
        model_path = output_dir or str(self.models_dir / model_config.name)
        model.save(f"{model_path}.pt")

        # Store for later use
        self._trained_models[model_config.name] = model

        return model

    def predict(self, model_id: str, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions using a trained model.

        Args:
            model_id: ID of the trained model
            X: Features to predict

        Returns:
            Predictions array
        """
        model = self._trained_models.get(model_id)
        if not model:
            raise ValueError(f"Model not found: {model_id}")

        X_preprocessed = self.state.preprocessor.transform(X)
        return model.predict(X_preprocessed.values)

    def evaluate(
        self,
        model_id: str,
        X: pd.DataFrame,
        y: pd.Series,
    ) -> Dict[str, Any]:
        """
        Evaluate a trained model.

        Args:
            model_id: ID of the trained model
            X: Features
            y: Ground truth

        Returns:
            Evaluation metrics
        """
        model = self._trained_models.get(model_id)
        if not model:
            raise ValueError(f"Model not found: {model_id}")

        X_preprocessed = self.state.preprocessor.transform(X)

        y_pred = model.predict(X_preprocessed.values)
        y_proba = model.predict_proba(X_preprocessed.values) if hasattr(model, "predict_proba") else None

        # Calculate metrics
        metrics = self.state.metrics_calculator.calculate_all(
            y.values,
            y_pred,
            y_proba,
        )

        # Find optimal threshold
        if y_proba is not None:
            optimal_threshold, threshold_metrics = self.state.metrics_calculator.find_optimal_threshold(
                y.values,
                y_proba,
            )
            metrics["optimal_threshold"] = optimal_threshold
            metrics.update({f"threshold_{k}": v for k, v in threshold_metrics.items()})

        logger.info(f"Evaluation metrics: {metrics}")

        return metrics

    def compare_models(
        self,
        model_types: List[str],
        dataset_name: str,
    ) -> pd.DataFrame:
        """
        Compare multiple models on a dataset.

        Args:
            model_types: List of model types to compare
            dataset_name: Name of the dataset

        Returns:
            DataFrame with comparison results
        """
        X, y, _ = self.load_dataset(dataset_name)
        X_preprocessed = self.state.preprocessor.fit_transform(X)

        comparison = ModelComparison()

        for model_type in model_types:
            logger.info(f"Training {model_type}...")
            try:
                model_config = ModelConfig(
                    name=f"compare_{model_type}",
                    model_type=model_type,
                    gpu_enabled=False,
                )

                model = registry.create(model_config)
                model.fit(X_preprocessed.values, y.values)

                y_pred = model.predict(X_preprocessed.values)
                y_proba = model.predict_proba(X_preprocessed.values) if hasattr(model, "predict_proba") else None

                comparison.add_model(model_type, y.values, y_pred, y_proba)

            except Exception as e:
                logger.error(f"Error training {model_type}: {e}")
                comparison.add_model(model_type, y.values, np.zeros_like(y.values))

        return comparison.compare()


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="OmniGuard - Fraud Detection System"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging",
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Train command
    train_parser = subparsers.add_parser("train", help="Train a fraud detection model")
    train_parser.add_argument("--dataset", "-d", default="credit_card_fraud", help="Dataset to use")
    train_parser.add_argument("--model", "-m", default="xgboost", help="Model type")
    train_parser.add_argument("--name", "-n", help="Model name")
    train_parser.add_argument("--no-gpu", action="store_true", help="Disable GPU")
    train_parser.add_argument("--smote", action="store_true", help="Use SMOTE")
    train_parser.add_argument("--no-weights", action="store_true", help="Disable class weighting")
    train_parser.add_argument("--output", "-o", help="Output directory")

    # Predict command
    predict_parser = subparsers.add_parser("predict", help="Make predictions")
    predict_parser.add_argument("--model", "-m", required=True, help="Model ID")
    predict_parser.add_argument("--data", "-f", required=True, help="Data file (CSV)")
    predict_parser.add_argument("--output", "-o", help="Output file")

    # Evaluate command
    eval_parser = subparsers.add_parser("evaluate", help="Evaluate a model")
    eval_parser.add_argument("--model", "-m", required=True, help="Model ID")
    eval_parser.add_argument("--dataset", "-d", help="Dataset to evaluate on")

    # Compare command
    compare_parser = subparsers.add_parser("compare", help="Compare multiple models")
    compare_parser.add_argument("--models", "-m", nargs="+", required=True, help="Model types to compare")
    compare_parser.add_argument("--dataset", "-d", default="credit_card_fraud", help="Dataset")

    # Serve command
    serve_parser = subparsers.add_parser("serve", help="Start the API server")
    serve_parser.add_argument("--port", "-p", type=int, default=8000, help="Port to serve on")

    # Synthetic data command
    synth_parser = subparsers.add_parser("synthetic", help="Generate synthetic data")
    synth_parser.add_argument("--output", "-o", default="data/synthetic.csv", help="Output file")
    synth_parser.add_argument("--n-samples", type=int, default=10000, help="Number of samples")

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    if not args.command:
        parser.print_help()
        sys.exit(0)

    app = FraudDetectionApp()

    if args.command == "train":
        model = app.train_model(
            dataset_name=args.dataset,
            model_type=args.model,
            model_name=args.name,
            gpu_enabled=not args.no_gpu,
            use_smote=args.smote,
            use_class_weighting=not args.no_weights,
            output_dir=args.output,
        )
        logger.info(f"Model trained and saved: {model.config.name}")

    elif args.command == "predict":
        df = pd.read_csv(args.data)
        predictions = app.predict(args.model, df)

        if args.output:
            result = df.copy()
            result["prediction"] = predictions
            result.to_csv(args.output, index=False)
            logger.info(f"Results saved to {args.output}")
        else:
            print(predictions)

    elif args.command == "evaluate":
        X, y, _ = app.load_dataset(args.dataset or args.model)
        metrics = app.evaluate(args.model, X, y)
        print("\nEvaluation Results:")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.4f}")

    elif args.command == "compare":
        results = app.compare_models(args.models, args.dataset)
        print("\nModel Comparison:")
        print(results)

    elif args.command == "serve":
        # Start the API server
        from api.main import app as api_app
        import uvicorn
        logger.info(f"Starting API server on port {args.port}")
        uvicorn.run(api_app, host="0.0.0.0", port=args.port)

    elif args.command == "synthetic":
        generator = SyntheticFraudGenerator()
        X, y = generator.generate(n_samples=args.n_samples)
        df = pd.concat([X, y], axis=1)
        df.to_csv(args.output, index=False)
        logger.info(f"Synthetic data saved to {args.output}")


if __name__ == "__main__":
    main()
