"""
OmniGuard Fraud Detection System - Examples

This module provides examples for using the fraud detection system.
"""

import pandas as pd
import numpy as np
from pathlib import Path

# Example 1: Basic training
def example_basic_training():
    """Example: Train a basic XGBoost model."""
    from main import FraudDetectionApp

    app = FraudDetectionApp()

    # Train on credit card fraud dataset with SMOTE
    model = app.train_model(
        dataset_name="credit_card_fraud",
        model_type="xgboost",
        gpu_enabled=True,
        use_smote=True,
    )

    print(f"Trained model: {model.config.name}")


# Example 2: Using synthetic data
def example_synthetic_data():
    """Example: Generate and use synthetic data."""
    from data.synthetic import SyntheticFraudGenerator

    generator = SyntheticFraudGenerator()
    X, y = generator.generate(n_samples=5000)

    print(f"Generated {len(X)} samples")
    print(f"Fraud ratio: {y.mean():.2%}")
    print(f"Features: {X.columns.tolist()}")


# Example 3: SQL-based data cleaning
def example_sql_cleaning():
    """Example: Use SQL-based data cleaning."""
    from sql_cleaning.cleaner import SQLDataCleaner, CleaningConfig
    from sql_cleaning.engine import SQLEngine

    # Create sample data
    df = pd.DataFrame({
        "amount": [100, 200, None, 300, 10000],
        "time": [1, 2, 3, None, 5],
        "category": ["A", "B", None, "A", "C"],
    })

    # Use DuckDB engine for local SQL processing
    engine = SQLEngine()
    engine.connect()

    # Load data
    cleaner = SQLDataCleaner(engine=engine)
    cleaner.load_data(df, "raw_data")

    # Clean data
    cleaned = cleaner.clean(
        input_table="raw_data",
        config=CleaningConfig(fill_missing=True, handle_outliers=True)
    )

    print(f"Cleaned data shape: {cleaned.shape}")


# Example 4: Making predictions
def example_predictions():
    """Example: Make predictions with a trained model."""
    from main import FraudDetectionApp

    app = FraudDetectionApp()

    # First train a model
    model = app.train_model(
        dataset_name="credit_card_fraud",
        model_type="xgboost",
        gpu_enabled=False,  # Use CPU for demo
    )

    # Prepare sample data for prediction
    sample_data = {
        "V1": [-0.5],
        "V2": [0.3],
        "Amount": [100.0],
    }

    # Make prediction
    predictions = app.predict(model.config.name, pd.DataFrame(sample_data))
    print(f"Prediction: {predictions}")


# Example 5: Model comparison
def example_model_comparison():
    """Example: Compare multiple models."""
    from main import FraudDetectionApp

    app = FraudDetectionApp()

    # Compare different model types
    results = app.compare_models(
        model_types=["xgboost", "random_forest", "logistic_regression"],
        dataset_name="credit_card_fraud",
    )

    print("Model Comparison Results:")
    print(results)


# Example 6: Using the API
def example_api_usage():
    """Example: Using the FastAPI endpoints."""
    import requests

    # Start the API server
    # python main.py serve --port 8000

    # Upload dataset
    response = requests.post(
        "http://localhost:8000/upload_dataset",
        files={"file": open("data.csv", "rb")},
    )
    dataset_id = response.json()["dataset_id"]
    print(f"Dataset uploaded: {dataset_id}")

    # Train model
    response = requests.post(
        "http://localhost:8000/train_model",
        json={
            "dataset_id": dataset_id,
            "model_type": "xgboost",
            "gpu_enabled": False,
        },
    )
    model_id = response.json()["model_id"]
    print(f"Model trained: {model_id}")

    # Make prediction
    response = requests.post(
        "http://localhost:8000/predict",
        json={
            "model_id": model_id,
            "data": [{"feature1": 1.0, "feature2": 2.0}],
        },
    )
    predictions = response.json()
    print(f"Predictions: {predictions}")


# Example 7: Custom preprocessing pipeline
def example_custom_preprocessing():
    """Example: Custom preprocessing configuration."""
    from pipelines.preprocessing import PreprocessingConfig, BasePreprocessor

    # Create custom preprocessing config
    config = PreprocessingConfig(
        scale_numeric=True,
        scaler_type="standard",  # standard, minmax, robust
        handle_missing=True,
        missing_strategy="mean",  # mean, median, most_frequent
        encode_categorical=True,
        categorical_strategy="onehot",  # onehot, label, frequency
        handle_outliers=True,
        outlier_method="iqr",  # iqr, zscore
    )

    preprocessor = BasePreprocessor(config)

    # Fit and transform
    df = pd.DataFrame({
        "feature1": [1, 2, None, 4, 100],
        "feature2": ["A", "B", "A", "C", "B"],
        "target": [0, 1, 0, 1, 0],
    })

    X = df.drop("target", axis=1)
    y = df["target"]

    X_transformed = preprocessor.fit_transform(X)

    print(f"Original shape: {X.shape}")
    print(f"Transformed shape: {X_transformed.shape}")


# Example 8: Evaluation with imbalanced data
def example_evaluation():
    """Example: Evaluate with imbalanced data metrics."""
    from evaluation.metrics import FraudDetectionMetrics, EvaluationConfig
    import numpy as np

    # Create imbalanced data
    y_true = np.array([0] * 950 + [1] * 50)  # 95% normal, 5% fraud
    y_pred = np.array([0] * 900 + [1] * 50 + [0] * 50 + [1] * 50)

    # Configure evaluation
    config = EvaluationConfig(
        primary_metric="roc_auc",
        threshold_tuning=True,
        target_recall=0.90,  # Want to catch 90% of frauds
    )

    metrics = FraudDetectionMetrics(config)

    # Calculate metrics
    results = metrics.calculate_all(y_true, y_pred)
    print("Evaluation Metrics:")
    for metric, value in results.items():
        print(f"  {metric}: {value:.4f}")

    # Find optimal threshold
    y_proba = np.random.random(len(y_true))
    optimal_threshold, threshold_metrics = metrics.find_optimal_threshold(
        y_true,
        y_proba,
    )
    print(f"\nOptimal threshold: {optimal_threshold:.4f}")
    print(f"Metrics at optimal threshold: {threshold_metrics}")


# Run examples
if __name__ == "__main__":
    print("OmniGuard Fraud Detection Examples")
    print("=" * 50)

    print("\n1. Basic Training:")
    example_basic_training()

    print("\n2. Synthetic Data:")
    example_synthetic_data()

    print("\n3. SQL Cleaning:")
    example_sql_cleaning()

    print("\n4. Predictions:")
    example_predictions()

    print("\n5. Model Comparison:")
    example_model_comparison()

    print("\n6. Custom Preprocessing:")
    example_custom_preprocessing()

    print("\n7. Evaluation:")
    example_evaluation()

    print("\nExamples completed!")
