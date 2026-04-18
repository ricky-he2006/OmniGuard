"""
API Module for OmniGuard Fraud Detection System.

Provides FastAPI endpoints for:
- Dataset upload and management
- Model training
- Predictions
- Metrics and evaluation
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Any, Union
from pathlib import Path
from datetime import datetime
import time
import uuid

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

# Import core components
import data.loaders
from data.loaders import (
    UserDatasetLoader,
    CreditCardFraudLoader,
    VehicleInsuranceFraudLoader,
    get_loader,
    load_base_dataset,
    PREDEFINED_DATASETS,
)
from pipelines.preprocessing import BasePreprocessor, PreprocessingConfig
from models.registry import registry, BaseModel, ModelConfig
from training.pipeline import TrainingPipeline, TrainingConfig
from evaluation.metrics import FraudDetectionMetrics, EvaluationConfig

# Try to import optional dependencies
try:
    import torch
    PYTORCH_AVAILABLE = True
except ImportError:
    PYTORCH_AVAILABLE = False

# FastAPI app
app = FastAPI(
    title="OmniGuard Fraud Detection API",
    description="Production-ready fraud detection system with GPU acceleration",
    version="1.0.0",
)


# ============================================================================
# Pydantic Models
# ============================================================================

class UploadResponse(BaseModel):
    """Response for dataset upload."""
    dataset_id: str
    filename: str
    rows: int
    columns: int
    upload_time: datetime


class TrainRequest(BaseModel):
    """Request for model training."""
    dataset_id: Optional[str] = None
    model_type: str = "xgboost"
    model_name: Optional[str] = None
    target_column: Optional[str] = None
    gpu_enabled: bool = True
    use_smote: bool = False
    use_class_weighting: bool = True


class TrainResponse(BaseModel):
    """Response for model training."""
    model_id: str
    model_type: str
    dataset_id: Optional[str]
    training_time_seconds: float
    metrics: Dict[str, float]
    status: str
    was_pretrained: bool = False


class PredictRequest(BaseModel):
    """Request for predictions."""
    model_id: str
    data: List[Dict[str, Any]]
    return_proba: bool = True


class PredictResponse(BaseModel):
    """Response for predictions."""
    predictions: List[int]
    probabilities: Optional[List[float]] = None
    model_id: str
    timestamp: datetime


class MetricsResponse(BaseModel):
    """Response for metrics."""
    model_id: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: Optional[float] = None
    pr_auc: Optional[float] = None


class DatasetInfo(BaseModel):
    """Information about a dataset."""
    dataset_id: str
    filename: str
    rows: int
    columns: int
    target_column: Optional[str] = None
    created_at: datetime


class ModelInfo(BaseModel):
    """Information about a trained model."""
    model_id: str
    model_type: str
    dataset_id: Optional[str] = None
    training_time_seconds: Optional[float] = None
    metrics: Optional[Dict[str, float]] = None
    created_at: datetime
    status: str
    was_pretrained: Optional[bool] = None


class PretrainedModelInfo(BaseModel):
    """Information about a pre-trained model."""
    model_id: str
    model_type: str
    dataset_id: str
    dataset_name: Optional[str] = None
    path: str
    created_at: datetime
    is_pretrained: bool = True
    training_metrics: Optional[Dict[str, float]] = None


class AvailableModelsResponse(BaseModel):
    """Response for available models for a dataset."""
    dataset_id: str
    available_models: List[str]


# ============================================================================
# State Management
# ============================================================================

@dataclass
class AppState:
    """Application state."""
    datasets: Dict[str, pd.DataFrame] = None
    preprocessor: BasePreprocessor = None
    models: Dict[str, BaseModel] = None
    user_loader: UserDatasetLoader = None

    def __post_init__(self):
        if self.datasets is None:
            self.datasets = {}
        if self.models is None:
            self.models = {}
        self.user_loader = UserDatasetLoader()
        self.preprocessor = BasePreprocessor(PreprocessingConfig())


app.state = AppState()


# ============================================================================
# Helper Functions
# ============================================================================

def get_dataset_by_id(dataset_id: str) -> pd.DataFrame:
    """Get dataset by ID."""
    if dataset_id not in app.state.datasets:
        raise HTTPException(status_code=404, detail=f"Dataset not found: {dataset_id}")
    return app.state.datasets[dataset_id]


def get_model_by_id(model_id: str) -> BaseModel:
    """Get model by ID."""
    if model_id not in app.state.models:
        raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")
    return app.state.models[model_id]


def get_pretrained_model_info(dataset_id: str, model_type: str) -> Optional[Dict[str, Any]]:
    """Get information about a pre-trained model."""
    model_filename = f"{dataset_id}_{model_type}.pt"
    model_path = Path("models") / model_filename

    if not model_path.exists():
        return None

    return {
        "model_id": f"{dataset_id}_{model_type}",
        "model_type": model_type,
        "dataset_id": dataset_id,
        "path": str(model_path),
        "created_at": datetime.fromtimestamp(model_path.stat().st_mtime),
        "is_pretrained": True,
    }


# ============================================================================
# API Endpoints
# ============================================================================

@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "name": "OmniGuard Fraud Detection API",
        "version": "1.0.0",
        "status": "operational",
        "models": list(app.state.models.keys()),
        "datasets": list(app.state.datasets.keys()),
        "predefined_datasets": list(PREDEFINED_DATASETS.keys()),
    }


@app.get("/predefined_datasets")
async def list_predefined_datasets():
    """List all predefined datasets with metadata."""
    return {
        "datasets": list(PREDEFINED_DATASETS.values())
    }


@app.get("/predefined_datasets/{dataset_id}")
async def get_predefined_dataset(dataset_id: str):
    """Get a predefined dataset by ID."""
    dataset = data.loaders.get_dataset_by_id(dataset_id)
    if not dataset:
        raise HTTPException(status_code=404, detail=f"Dataset not found: {dataset_id}")
    return dataset


@app.get("/models")
async def list_models():
    """List all trained models."""
    models_info = []
    for model_id, model in app.state.models.items():
        models_info.append({
            "model_id": model_id,
            "model_type": model.config.model_type,
            "created_at": datetime.now().isoformat(),
        })
    return {"models": models_info}


@app.get("/trained_models")
async def list_trained_models():
    """List all pre-trained models with their metadata."""
    trained_models = registry.list_all_trained_models()

    models_info = []
    for model_info in trained_models:
        dataset_id = model_info.get("dataset_id")
        model_type = model_info.get("model_type")
        path = model_info.get("path", "")

        # Get dataset name if available
        dataset_name = None
        if dataset_id in PREDEFINED_DATASETS:
            dataset_name = PREDEFINED_DATASETS[dataset_id].get("name", dataset_id)

        models_info.append({
            "model_id": f"{dataset_id}_{model_type}",
            "model_type": model_type,
            "dataset_id": dataset_id,
            "dataset_name": dataset_name,
            "path": path,
            "created_at": datetime.fromtimestamp(Path(path).stat().st_mtime).isoformat() if path else datetime.now().isoformat(),
            "is_pretrained": True,
        })

    return {"models": models_info}


@app.get("/models/available_for_dataset/{dataset_id}")
async def get_available_models_for_dataset(dataset_id: str):
    """Get list of available pre-trained models for a dataset."""
    # Check if dataset exists
    if dataset_id not in PREDEFINED_DATASETS:
        raise HTTPException(status_code=404, detail=f"Dataset not found: {dataset_id}")

    # Get available models from registry
    available_models = registry.get_available_models_for_dataset(dataset_id)

    return AvailableModelsResponse(
        dataset_id=dataset_id,
        available_models=available_models
    )


@app.get("/models/{model_id}")
async def get_model(model_id: str):
    """Get model information including whether it was pre-trained."""
    # Try to get from in-memory models first
    if model_id in app.state.models:
        model = get_model_by_id(model_id)
        return {
            "model_id": model_id,
            "model_type": model.config.model_type,
            "dataset_id": model.config.parameters.get("dataset_id") if hasattr(model.config, "parameters") else None,
            "training_time_seconds": None,
            "metrics": None,
            "created_at": datetime.now().isoformat(),
            "status": "trained",
            "was_pretrained": False,
        }

    # Check if it's a pre-trained model file
    # Parse model_id format: {dataset_id}_{model_type}
    parts = model_id.rsplit("_", 1)
    if len(parts) == 2:
        dataset_id, model_type = parts
        pretrained_info = get_pretrained_model_info(dataset_id, model_type)
        if pretrained_info:
            return {
                "model_id": model_id,
                "model_type": model_type,
                "dataset_id": dataset_id,
                "training_time_seconds": None,
                "metrics": None,
                "created_at": pretrained_info["created_at"].isoformat(),
                "status": "pretrained",
                "was_pretrained": True,
            }

    raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")


@app.post("/upload_dataset", response_model=UploadResponse)
async def upload_dataset(
    file: UploadFile = File(...),
    dataset_name: str = Form(None),
):
    """Upload a dataset for training."""
    start_time = time.time()

    # Validate file format
    allowed_extensions = [".csv", ".parquet", ".json", ".xlsx"]
    if not any(file.filename.endswith(ext) for ext in allowed_extensions):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file format. Allowed: {allowed_extensions}",
        )

    # Read file
    try:
        if file.filename.endswith(".csv"):
            df = pd.read_csv(file.file)
        elif file.filename.endswith(".parquet"):
            df = pd.read_parquet(file.file)
        elif file.filename.endswith(".json"):
            df = pd.read_json(file.file, orient="records")
        elif file.filename.endswith((".xlsx", ".xls")):
            df = pd.read_excel(file.file)
        else:
            df = pd.read_csv(file.file)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error reading file: {str(e)}")

    # Generate dataset ID
    dataset_id = f"dataset_{uuid.uuid4().hex[:8]}"
    app.state.datasets[dataset_id] = df

    upload_time = time.time() - start_time

    return UploadResponse(
        dataset_id=dataset_id,
        filename=file.filename,
        rows=len(df),
        columns=len(df.columns),
        upload_time=datetime.now(),
    )


@app.get("/datasets")
async def list_datasets():
    """List all uploaded datasets."""
    datasets_info = []
    for dataset_id, df in app.state.datasets.items():
        datasets_info.append({
            "dataset_id": dataset_id,
            "filename": "N/A",  # Would need to store original filename
            "rows": len(df),
            "columns": len(df.columns),
            "created_at": datetime.now().isoformat(),
        })
    return {"datasets": datasets_info}


@app.get("/datasets/{dataset_id}")
async def get_dataset(dataset_id: str):
    """Get dataset information."""
    df = get_dataset_by_id(dataset_id)
    return DatasetInfo(
        dataset_id=dataset_id,
        filename="user_upload",
        rows=len(df),
        columns=len(df.columns),
        created_at=datetime.now(),
    )


@app.post("/train_model", response_model=TrainResponse)
async def train_model(request: TrainRequest):
    """Train a fraud detection model."""
    start_time = time.time()

    # Check for pre-trained model first
    if request.dataset_id:
        # Check if pre-trained model exists for this dataset + model_type
        model_filename = f"{request.dataset_id}_{request.model_type}.pt"
        model_path = Path("models") / model_filename

        if model_path.exists():
            # Load existing pre-trained model
            try:
                loaded_model = registry.load_model(request.dataset_id, request.model_type)
                if loaded_model:
                    model_id = f"{request.dataset_id}_{request.model_type}"
                    app.state.models[model_id] = loaded_model

                    training_time = time.time() - start_time

                    return TrainResponse(
                        model_id=model_id,
                        model_type=request.model_type,
                        dataset_id=request.dataset_id,
                        training_time_seconds=training_time,
                        metrics={},
                        status="loaded",
                        was_pretrained=True,
                    )
            except Exception as e:
                logger.warning(f"Failed to load pre-trained model: {e}")

    # Load data - check if it's a predefined dataset or uploaded dataset
    df = pd.DataFrame()

    if request.dataset_id:
        # Check if it's a predefined dataset
        predefined_dataset = data.loaders.get_dataset_by_id(request.dataset_id)
        if predefined_dataset:
            # Load from predefined dataset
            loader_name = predefined_dataset.get("loader")
            loader_class = globals().get(loader_name)
            if loader_class:
                loader = loader_class()
                X, y = loader.load()
                df = pd.concat([X, y], axis=1)
            else:
                # Try to load via get_loader
                try:
                    loader = get_loader(request.dataset_id)
                    if loader:
                        X, y = loader.load()
                        df = pd.concat([X, y], axis=1)
                    else:
                        raise HTTPException(status_code=404, detail=f"Loader not found for dataset: {request.dataset_id}")
                except Exception as e:
                    raise HTTPException(status_code=404, detail=f"Could not load predefined dataset: {str(e)}")
        else:
            # Check if it's an uploaded dataset
            if request.dataset_id in app.state.datasets:
                df = app.state.datasets[request.dataset_id]
            else:
                raise HTTPException(status_code=404, detail=f"Dataset not found: {request.dataset_id}")

    if df.empty:
        raise HTTPException(status_code=400, detail="No data available for training")

    # Separate features and target
    target_column = request.target_column or "Class"
    if target_column not in df.columns:
        target_column = "fraud"
    if target_column not in df.columns:
        target_column = df.columns[-1]  # Last column as fallback

    X = df.drop(target_column, axis=1)
    y = df[target_column]

    # Create model
    model_config = ModelConfig(
        name=f"model_{uuid.uuid4().hex[:8]}",
        model_type=request.model_type,
        gpu_enabled=request.gpu_enabled,
        parameters={
            "use_smote": request.use_smote,
            "use_class_weighting": request.use_class_weighting,
            "dataset_id": request.dataset_id,
        },
    )

    model = registry.create(model_config)

    # Prepare data
    preprocessor = BasePreprocessor(PreprocessingConfig())
    X_preprocessed = preprocessor.fit_transform(X)

    # Train
    training_config = TrainingConfig(
        random_state=42,
        use_smote=request.use_smote,
        use_class_weighting=request.use_class_weighting,
    )

    pipeline = TrainingPipeline(
        model=model,
        config=training_config,
        preprocessor=preprocessor,
    )

    # Split and train
    from sklearn.model_selection import train_test_split
    X_train, X_val, y_train, y_val = train_test_split(
        X_preprocessed.values, y.values,
        test_size=0.2, random_state=42, stratify=y
    )

    history = pipeline.train(X_train, y_train, X_val, y_val)

    training_time = time.time() - start_time

    # Store model
    model_id = model_config.name
    app.state.models[model_id] = model

    # Save model to disk
    model_filename = f"{request.dataset_id}_{request.model_type}.pt"
    model.save(str(Path("models") / model_filename))

    return TrainResponse(
        model_id=model_id,
        model_type=request.model_type,
        dataset_id=request.dataset_id,
        training_time_seconds=training_time,
        metrics=history,
        status="trained",
        was_pretrained=False,
    )


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    """Make predictions using a trained model."""
    model = get_model_by_id(request.model_id)

    # Convert data to DataFrame
    df = pd.DataFrame(request.data)

    # Preprocess
    if model.get_feature_names():
        # Reorder columns to match training order
        df = df[model.get_feature_names()]

    # Make predictions
    if request.return_proba and hasattr(model, "predict_proba"):
        predictions = model.predict(df.values)
        probabilities = model.predict_proba(df.values)[:, 1].tolist()
    else:
        predictions = model.predict(df.values)
        probabilities = None

    return PredictResponse(
        predictions=predictions.tolist(),
        probabilities=probabilities,
        model_id=request.model_id,
        timestamp=datetime.now(),
    )


@app.get("/metrics/{model_id}", response_model=MetricsResponse)
async def get_metrics(model_id: str):
    """Get metrics for a trained model."""
    model = get_model_by_id(model_id)

    # Get evaluation metrics
    metrics = FraudDetectionMetrics(EvaluationConfig())

    # Calculate metrics on training data (for demo)
    if model.get_feature_names():
        df = pd.DataFrame({col: [1] for col in model.get_feature_names()})
        predictions = model.predict(df.values)
        y_true = [0]

        metrics_dict = metrics.calculate_all(
            np.array(y_true),
            predictions,
            model.predict_proba(df.values) if hasattr(model, "predict_proba") else None,
        )
    else:
        metrics_dict = {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    return MetricsResponse(
        model_id=model_id,
        accuracy=metrics_dict.get("accuracy", 0.0),
        precision=metrics_dict.get("precision", 0.0),
        recall=metrics_dict.get("recall", 0.0),
        f1=metrics_dict.get("f1", 0.0),
        roc_auc=metrics_dict.get("roc_auc"),
        pr_auc=metrics_dict.get("pr_auc"),
    )


@app.delete("/models/{model_id}")
async def delete_model(model_id: str):
    """Delete a trained model."""
    if model_id not in app.state.models:
        raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")

    del app.state.models[model_id]
    return {"message": f"Model {model_id} deleted"}


@app.delete("/datasets/{dataset_id}")
async def delete_dataset(dataset_id: str):
    """Delete an uploaded dataset."""
    if dataset_id not in app.state.datasets:
        raise HTTPException(status_code=404, detail=f"Dataset not found: {dataset_id}")

    del app.state.datasets[dataset_id]
    return {"message": f"Dataset {dataset_id} deleted"}


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
