"""Model selector that compares multiple models and selects the best one."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.model_selection import KFold, cross_val_score
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, accuracy_score

from .base import BaseModel
from .isolation_forest import IsolationForestModel
from .xgboost_model import XGBoostModel
from .random_forest import RandomForestModel
from .neural_network import NeuralNetworkModel
from .one_class_svm import OneClassSVMModel
from .autoencoder import AutoencoderModel
from .hmm import HMMModel


class ModelSelector:
    """Selects the best model based on evaluation metrics."""

    def __init__(
        self,
        models_dir: Optional[str] = None,
        use_cross_validation: bool = True,
        n_folds: int = 5,
        custom_model: Optional[Any] = None
    ):
        """
        Initialize the model selector.

        Args:
            models_dir: Directory to save models
            use_cross_validation: Use K-fold CV when no test set provided
            n_folds: Number of folds for cross-validation
            custom_model: Optional custom model to use instead of training
        """
        self.models_dir = Path(models_dir) if models_dir else Path('./models/ml_models')
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.use_cross_validation = use_cross_validation
        self.n_folds = n_folds
        self.custom_model = custom_model  # User-provided custom model

        self.models: Dict[str, BaseModel] = {}
        self.results: Dict[str, Dict[str, Any]] = {}
        self.best_model_name: Optional[str] = None
        self.best_model: Optional[BaseModel] = None

        # Initialize all models (unless using custom model)
        if self.custom_model is None:
            self._initialize_models()

    def _initialize_models(self) -> None:
        """Initialize all available models."""
        model_configs = [
            ('isolation_forest', IsolationForestModel, {}),
            ('xgboost', XGBoostModel, {}),
            ('random_forest', RandomForestModel, {}),
            ('neural_network', NeuralNetworkModel, {}),
            ('one_class_svm', OneClassSVMModel, {}),
            ('autoencoder', AutoencoderModel, {}),
            ('hmm', HMMModel, {}),
        ]

        for name, model_class, kwargs in model_configs:
            model_path = self.models_dir / f"{name}.pkl"
            self.models[name] = model_class(name=name, model_path=str(model_path), **kwargs)

    def _perform_cross_validation(self, model: BaseModel, X: np.ndarray, y: np.ndarray, n_folds: int = 5) -> Dict[str, float]:
        """
        Perform K-fold cross-validation on a model.

        Args:
            model: The model to evaluate
            X: Features
            y: Labels
            n_folds: Number of folds

        Returns:
            Dictionary of cross-validation metrics
        """
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)

        f1_scores = []
        precision_scores = []
        recall_scores = []
        accuracy_scores = []
        auc_scores = []

        for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
            X_train_fold = X[train_idx]
            y_train_fold = y[train_idx]
            X_val_fold = X[val_idx]
            y_val_fold = y[val_idx]

            # Train fold model
            model_copy = self._clone_model(model)
            model_copy.train(X_train_fold, y_train_fold)

            # Evaluate fold model
            y_pred = model_copy.predict(X_val_fold)
            y_proba = model_copy.predict_proba(X_val_fold) if hasattr(model_copy, 'predict_proba') else None

            f1_scores.append(f1_score(y_val_fold, y_pred))
            precision_scores.append(precision_score(y_val_fold, y_pred, zero_division=0))
            recall_scores.append(recall_score(y_val_fold, y_pred, zero_division=0))
            accuracy_scores.append(accuracy_score(y_val_fold, y_pred))

            if y_proba is not None and len(np.unique(y)) > 1:
                try:
                    auc_scores.append(roc_auc_score(y_val_fold, y_proba[:, 1] if y_proba.ndim > 1 else y_proba))
                except:
                    auc_scores.append(0.5)
            else:
                auc_scores.append(0.5)

        return {
            'f1': np.mean(f1_scores),
            'f1_std': np.std(f1_scores),
            'precision': np.mean(precision_scores),
            'precision_std': np.std(precision_scores),
            'recall': np.mean(recall_scores),
            'recall_std': np.std(recall_scores),
            'accuracy': np.mean(accuracy_scores),
            'accuracy_std': np.std(accuracy_scores),
            'roc_auc': np.mean(auc_scores),
            'roc_auc_std': np.std(auc_scores),
            'n_folds': n_folds,
            'fold_f1_scores': f1_scores
        }

    def _clone_model(self, model: BaseModel) -> BaseModel:
        """
        Create a fresh clone of a model for cross-validation.

        Args:
            model: The model to clone

        Returns:
            New model instance with same configuration
        """
        model_class = model.__class__
        # Create new instance with same parameters
        return model_class(
            name=f"{model.name}_cv",
            model_path=str(self.models_dir / f"{model.name}_cv_fold.pkl")
        )

    def train_all(self,
                  X_train: np.ndarray,
                  y_train: np.ndarray,
                  X_test: Optional[np.ndarray] = None,
                  y_test: Optional[np.ndarray] = None,
                  multi_dataset: bool = False,
                  dataset_paths: Optional[List[str]] = None) -> Dict[str, Dict[str, Any]]:
        """
        Train all models and evaluate them.

        Args:
            X_train: Training features
            y_train: Training labels
            X_test: Optional test features
            y_test: Optional test labels
            multi_dataset: If True, combine multiple datasets for training
            dataset_paths: List of paths to additional dataset files for multi-dataset training

        Returns:
            Dictionary of results for each model
        """
        # Handle custom model - use it directly without training
        if self.custom_model is not None:
            print("Using custom model (skipping training)")
            if hasattr(self.custom_model, 'load') and not self.custom_model.trained:
                self.custom_model.load()
            self.best_model = self.custom_model
            self.best_model_name = "custom_model"
            print(f"Custom model loaded: {self.custom_model.name}")
            return {}

        # Handle multi-dataset training
        if multi_dataset and dataset_paths:
            print(f"Loading {len(dataset_paths)} additional datasets for multi-dataset training...")
            X_train_full = X_train.copy()
            y_train_full = y_train.copy()

            try:
                import pandas as pd
                for dataset_path in dataset_paths:
                    try:
                        df = pd.read_csv(dataset_path)
                        X_additional = df.drop(columns=[df.columns[-1]]) if len(df.columns) > 1 else df.values
                        y_additional = df.iloc[:, -1].values if len(df.columns) > 1 else np.zeros(len(df))
                        X_train_full = np.vstack([X_train_full, X_additional])
                        y_train_full = np.concatenate([y_train_full, y_additional])
                        print(f"  Loaded {dataset_path}: {len(df)} rows")
                    except Exception as e:
                        print(f"  Warning: Could not load {dataset_path}: {e}")

                X_train = X_train_full
                y_train = y_train_full
                print(f"Combined dataset: {len(X_train)} total rows")
            except ImportError:
                print("Warning: pandas not available for multi-dataset training")

        # Handle test set - use cross-validation if not provided
        if X_test is None or y_test is None:
            if self.use_cross_validation:
                print(f"Using {self.n_folds}-fold cross-validation (no test set provided)")
                X_test_cv, y_test_cv = X_train, y_train
            else:
                # Fallback: use training data but warn
                print("WARNING: No test set provided. Using training data for evaluation (data leakage risk)")
                X_test_cv, y_test_cv = X_train, y_train
        else:
            X_test_cv, y_test_cv = X_test, y_test

        print(f"Training {len(self.models)} models...")

        for name, model in self.models.items():
            print(f"  Training {name}...")
            try:
                # Train model
                training_metrics = model.train(X_train, y_train)

                # Evaluate model
                if self.use_cross_validation:
                    # Use cross-validation metrics
                    cv_metrics = self._perform_cross_validation(model, X_train, y_train, self.n_folds)
                    evaluation_metrics = {
                        'f1': cv_metrics['f1'],
                        'precision': cv_metrics['precision'],
                        'recall': cv_metrics['recall'],
                        'accuracy': cv_metrics['accuracy'],
                        'roc_auc': cv_metrics['roc_auc'],
                        'f1_std': cv_metrics['f1_std'],
                        'recall_std': cv_metrics['recall_std'],
                        'cv_n_folds': cv_metrics['n_folds'],
                    }
                else:
                    # Regular evaluation
                    evaluation_metrics = model.evaluate(X_test_cv, y_test_cv)

                # Store results
                self.results[name] = {
                    'training_metrics': training_metrics,
                    'evaluation_metrics': evaluation_metrics,
                    'trained': model.trained,
                    'timestamp': datetime.now().isoformat(),
                }

                print(f"    F1: {evaluation_metrics['f1']:.4f}, "
                      f"Recall: {evaluation_metrics.get('recall', 0):.4f}, "
                      f"Precision: {evaluation_metrics.get('precision', 0):.4f}, "
                      f"ROC-AUC: {evaluation_metrics.get('roc_auc', 0):.4f}")

            except Exception as e:
                print(f"    Error training {name}: {str(e)}")
                self.results[name] = {
                    'error': str(e),
                    'timestamp': datetime.now().isoformat(),
                }

        # Select best model based on F1 > Recall > Precision > ROC-AUC
        self._select_best_model()

        return self.results

    def _select_best_model(self) -> None:
        """Select the best model based on evaluation metrics with comprehensive logging."""
        valid_models = {
            name: result for name, result in self.results.items()
            if 'error' not in result and 'evaluation_metrics' in result
        }

        if not valid_models:
            raise ValueError("No models trained successfully")

        # Sort by F1 (primary), Recall (secondary), Precision (tertiary), ROC-AUC (quaternary)
        sorted_models = sorted(
            valid_models.items(),
            key=lambda x: (
                x[1]['evaluation_metrics']['f1'],
                x[1]['evaluation_metrics'].get('recall', 0),
                x[1]['evaluation_metrics'].get('precision', 0),
                x[1]['evaluation_metrics'].get('roc_auc', 0)
            ),
            reverse=True
        )

        self.best_model_name = sorted_models[0][0]
        self.best_model = self.models[self.best_model_name]

        # Comprehensive best model selection log
        best_metrics = self.results[self.best_model_name]['evaluation_metrics']
        print(f"\n{'='*70}")
        print("MODEL COMPARISON SUMMARY")
        print(f"{'='*70}")
        print(f"{'Model':<20} {'F1':<10} {'Precision':<10} {'Recall':<10} {'ROC-AUC':<10} {'Accuracy':<10}")
        print(f"{'-'*70}")
        for name, result in sorted_models:
            m = result['evaluation_metrics']
            print(f"{name:<20} {m['f1']:<10.4f} {m.get('precision', 0):<10.4f} "
                  f"{m.get('recall', 0):<10.4f} {m.get('roc_auc', 0):<10.4f} {m.get('accuracy', 0):<10.4f}")

        print(f"{'='*70}")
        print(f"\nBEST MODEL SELECTED: {self.best_model_name}")
        print(f"  F1 Score: {best_metrics['f1']:.4f}")
        print(f"  Precision: {best_metrics.get('precision', 0):.4f}")
        print(f"  Recall: {best_metrics.get('recall', 0):.4f}")
        print(f"  ROC-AUC: {best_metrics.get('roc_auc', 0):.4f}")
        print(f"  Accuracy: {best_metrics.get('accuracy', 0):.4f}")
        if 'f1_std' in best_metrics:
            print(f"  F1 Std (CV): {best_metrics['f1_std']:.4f}")
        print(f"\nSelection Rationale:")
        print(f"  - Primary: Highest F1 Score")
        print(f"  - Secondary: Highest Recall (fraud sensitivity)")
        print(f"  - Tertiary: Highest Precision")
        print(f"  - Quaternary: Highest ROC-AUC")

        # Save best model
        best_path = self.models_dir / "best_model.pkl"
        self.best_model.save(best_path)
        print(f"\nBest model saved to: {best_path}")

    def get_best_model(self) -> BaseModel:
        """
        Get the best model.

        Returns:
            The best model instance
        """
        if self.best_model is None:
            raise ValueError("No best model selected. Run train_all() first.")
        return self.best_model

    def get_best_model_name(self) -> str:
        """
        Get the name of the best model.

        Returns:
            Name of the best model
        """
        if self.best_model_name is None:
            raise ValueError("No best model selected. Run train_all() first.")
        return self.best_model_name

    def get_all_results(self) -> Dict[str, Dict[str, Any]]:
        """
        Get results for all models.

        Returns:
            Dictionary of results for each model
        """
        return self.results.copy()

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions using the best model.

        Args:
            X: Features to predict

        Returns:
            Predictions array
        """
        if self.best_model is None:
            raise ValueError("No best model selected. Run train_all() first.")
        return self.best_model.predict(X)

    def get_model(self, name: str) -> Optional[BaseModel]:
        """
        Get a specific model by name.

        Args:
            name: Model name

        Returns:
            Model instance or None if not found
        """
        return self.models.get(name)

    def validate_best_model(self) -> Dict[str, Any]:
        """
        Validate the best model selection.

        Returns:
            Validation result with pass/fail status and details
        """
        if self.best_model is None:
            return {
                'passed': False,
                'reason': 'No best model selected'
            }

        best_metrics = self.results[self.best_model_name]['evaluation_metrics']

        # Check all required metrics exist and are valid
        validation_checks = []

        # F1 score check
        f1 = best_metrics.get('f1', 0)
        f1_check = 0 < f1 <= 1
        validation_checks.append({
            'name': 'f1_score_valid',
            'passed': f1_check,
            'value': f1,
            'min': 0,
            'max': 1
        })

        # Recall check
        recall = best_metrics.get('recall', 0)
        recall_check = 0 <= recall <= 1
        validation_checks.append({
            'name': 'recall_valid',
            'passed': recall_check,
            'value': recall,
            'min': 0,
            'max': 1
        })

        # Precision check
        precision = best_metrics.get('precision', 0)
        precision_check = 0 <= precision <= 1
        validation_checks.append({
            'name': 'precision_valid',
            'passed': precision_check,
            'value': precision,
            'min': 0,
            'max': 1
        })

        # All checks passed
        all_passed = all(c['passed'] for c in validation_checks)

        return {
            'passed': all_passed,
            'best_model': self.best_model_name,
            'metrics': best_metrics,
            'validation_checks': validation_checks
        }
