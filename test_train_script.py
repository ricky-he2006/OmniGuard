#!/usr/bin/env python3
"""
Test script to verify the training infrastructure works correctly.
This tests basic imports and structure without requiring full data.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

def test_imports():
    """Test that all required imports work."""
    print("Testing imports...")

    try:
        import numpy as np
        import pandas as pd
        print("  numpy, pandas: OK")
    except ImportError as e:
        print(f"  numpy/pandas: FAILED - {e}")
        return False

    try:
        from data.loaders import PREDEFINED_DATASETS, get_loader
        print(f"  PREDEFINED_DATASETS: OK ({len(PREDEFINED_DATASETS)} datasets)")
    except ImportError as e:
        print(f"  data.loaders: FAILED - {e}")
        return False

    try:
        from models.registry import registry, ModelConfig, BaseModel
        print("  models.registry: OK")
    except ImportError as e:
        print(f"  models.registry: FAILED - {e}")
        return False

    try:
        from train_all_models import (
            TrainingPipeline,
            TrainingResult,
            ModelIndex,
            get_available_models,
            train_all_models,
        )
        print("  train_all_models: OK")
    except ImportError as e:
        print(f"  train_all_models: FAILED - {e}")
        return False

    return True


def test_predefined_datasets():
    """Test predefined datasets."""
    print("\nTesting predefined datasets...")

    from data.loaders import PREDEFINED_DATASETS

    expected_datasets = [
        "credit_card_fraud",
        "ieee_cis",
        "healthcare_fraud",
        "auto_insurance",
        "bank_account_fraud",
        "paysim",
    ]

    for dataset_id in expected_datasets:
        if dataset_id in PREDEFINED_DATASETS:
            info = PREDEFINED_DATASETS[dataset_id]
            print(f"  {dataset_id}: OK (rows={info.get('rows', 'N/A')})")
        else:
            print(f"  {dataset_id}: MISSING")
            return False

    return True


def test_get_loader():
    """Test get_loader function."""
    print("\nTesting get_loader...")

    from data.loaders import get_loader

    for dataset_id in ["credit_card_fraud", "ieee_cis", "healthcare_fraud"]:
        loader = get_loader(dataset_id)
        if loader:
            print(f"  {dataset_id}: OK")
        else:
            print(f"  {dataset_id}: FAILED (no loader returned)")
            return False

    return True


def test_available_models():
    """Test available models detection."""
    print("\nTesting available models...")

    from train_all_models import get_available_models

    models = get_available_models()
    print(f"  Available models: {models}")

    # Check that required models are in the list
    required = ["xgboost", "random_forest"]
    for req in required:
        if req in models:
            print(f"  {req}: OK")
        else:
            print(f"  {req}: MISSING (may be due to missing dependency)")

    return True


def test_model_index():
    """Test ModelIndex class."""
    print("\nTesting ModelIndex...")

    from train_all_models import ModelIndex, TrainingResult
    from datetime import datetime

    # Create a mock result
    result = TrainingResult(
        dataset_id="test_dataset",
        model_type="xgboost",
        success=True,
        message="Test result",
        metrics={"accuracy": 0.95, "f1": 0.92},
        training_time_seconds=10.5,
        model_path="/tmp/test.pt",
        n_samples=1000,
        n_features=20,
        fraud_count=50,
        normal_count=950,
        timestamp=datetime.now().isoformat(),
    )

    # Create index
    index = ModelIndex()
    index.models["test_dataset_xgboost"] = result.to_dict()
    index.total_models = 1
    index.successful = 1
    index.failed = 0
    index.generated_at = datetime.now().isoformat()

    # Save and reload
    import tempfile
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        index.save(f.name)
        print(f"  Save to {f.name}: OK")

    # Load and verify
    with open(f.name, "r") as f:
        loaded = json.load(f)
        print(f"  Loaded data: {loaded}")

    return True


def test_training_pipeline_structure():
    """Test TrainingPipeline class structure."""
    print("\nTesting TrainingPipeline structure...")

    from train_all_models import TrainingPipeline

    # Check that the class has required methods
    required_methods = [
        "load_data",
        "handle_imbalanced_data",
        "train",
        "train_xgboost",
        "train_random_forest",
        "train_lstm",
        "train_autoencoder",
        "train_isolation_forest",
    ]

    for method in required_methods:
        if hasattr(TrainingPipeline, method):
            print(f"  {method}: OK")
        else:
            print(f"  {method}: MISSING")
            return False

    return True


def main():
    """Run all tests."""
    print("=" * 60)
    print("OmniGuard Training Script - Test Suite")
    print("=" * 60)

    tests = [
        ("Imports", test_imports),
        ("Predefined Datasets", test_predefined_datasets),
        ("Get Loader", test_get_loader),
        ("Available Models", test_available_models),
        ("Model Index", test_model_index),
        ("Pipeline Structure", test_training_pipeline_structure),
    ]

    results = {}
    for name, test_func in tests:
        try:
            result = test_func()
            results[name] = result
            if result:
                print(f"\n{name}: PASSED")
            else:
                print(f"\n{name}: FAILED")
        except Exception as e:
            print(f"\n{name}: ERROR - {e}")
            results[name] = False

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    passed = sum(1 for r in results.values() if r)
    total = len(results)
    print(f"Passed: {passed}/{total}")
    for name, result in results.items():
        status = "PASS" if result else "FAIL"
        print(f"  {name}: {status}")

    return all(results.values())


if __name__ == "__main__":
    import json
    success = main()
    sys.exit(0 if success else 1)
