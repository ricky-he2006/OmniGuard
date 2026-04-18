# OmniGuard - Production-Ready Fraud Detection System

A comprehensive fraud detection system supporting multiple machine learning models, GPU acceleration, SQL-based data cleaning, and flexible data workflows.

## Features

- **Multiple Model Types**: XGBoost (GPU), cuML Random Forest/Logistic Regression, Isolation Forest, LSTM, Autoencoders, GNNs
- **GPU Acceleration**: RAPIDS cuML for fast training and inference
- **SQL Data Cleaning**: PostgreSQL-compatible SQL for data preprocessing
- **Imbalanced Data Handling**: SMOTE, class weighting, threshold tuning
- **Comprehensive Evaluation**: ROC-AUC, PR-AUC, confusion matrix, precision-recall curves
- **REST API**: FastAPI endpoints for predictions
- **CLI Interface**: Simple command-line tools for training and evaluation

## Installation

### Using pip

```bash
pip install -r requirements_fraud_detection.txt
```

### With Conda (for RAPIDS)

```bash
conda create -n omniguard python=3.10
conda activate omniguard
conda install -c rapidsai -c nvidia -c conda-forge \
    cuml=24.02 python=3.10 cudatoolkit=11.8
pip install -r requirements_fraud_detection.txt
```

## Project Structure

```
OmniGuard/
├── data/                          # Dataset storage
│   ├── credit_card_fraud/        # Base dataset 1
│   ├── vehicle_insurance_fraud/  # Base dataset 2
│   └── user_data/                # User-uploaded data
├── models/                        # Saved models
├── pipelines/                     # ML pipelines
│   └── preprocessing.py
├── sql_cleaning/                  # SQL-based data cleaning
│   ├── engine.py
│   ├── cleaner.py
│   ├── transformations.py
│   └── validator.py
├── training/                      # Training pipeline
│   └── pipeline.py
├── evaluation/                    # Evaluation metrics
│   └── metrics.py
├── api/                           # REST API
│   └── main.py
├── configs/                       # Configuration files
│   ├── default_config.yaml
│   └── fraud_detection_config.json
├── utils/                         # Utilities
├── main.py                        # Main entry point
└── requirements_fraud_detection.txt
```

## Quick Start

### 1. Train a Model

```bash
python main.py train --dataset credit_card_fraud --model xgboost --smote
```

### 2. Make Predictions

```bash
python main.py predict --model model_id --data new_data.csv
```

### 3. Evaluate a Model

```bash
python main.py evaluate --model model_id --dataset credit_card_fraud
```

### 4. Start API Server

```bash
python main.py serve --port 8000
```

### 5. Compare Models

```bash
python main.py compare --models xgboost random_forest lstm --dataset credit_card_fraud
```

## Configuration

Edit `configs/default_config.yaml` to customize:

- Model parameters
- Training settings
- Evaluation metrics
- API settings
- GPU/CPU preferences

## Dataset Formats

### Supported Formats
- CSV
- Parquet
- JSON
- Excel (.xlsx, .xls)

### Expected Structure
- Features as columns
- Target column (default: "Class" or "fraud")

## Model Types

| Model | Type | GPU | Description |
|-------|------|-----|-------------|
| xgboost | Gradient Boosting | Yes | XGBoost with GPU acceleration |
| random_forest | Ensemble | Yes | cuML Random Forest |
| logistic_regression | Linear | Yes | cuML Logistic Regression |
| isolation_forest | Anomaly Detection | No | Isolation Forest |
| lstm | Deep Learning | Yes | LSTM for sequential data |
| autoencoder | Deep Learning | Yes | Autoencoder for anomaly detection |
| gcn | Graph Neural Network | Yes | Graph Convolutional Network |

## Metrics

- **Accuracy**: Overall correctness
- **Precision**: Proportion of true positives among predictions
- **Recall (TPR)**: Proportion of frauds detected
- **F1**: Harmonic mean of precision and recall
- **ROC-AUC**: Area under ROC curve (primary metric)
- **PR-AUC**: Area under Precision-Recall curve
- **Balanced Accuracy**: Average of recall per class

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Health check |
| `/models` | GET | List trained models |
| `/models/{id}` | GET | Get model info |
| `/upload_dataset` | POST | Upload dataset |
| `/datasets` | GET | List datasets |
| `/train_model` | POST | Train a model |
| `/predict` | POST | Make predictions |
| `/metrics/{id}` | GET | Get model metrics |

## Example: Using the API

```python
import requests

# Upload dataset
with open("data.csv", "rb") as f:
    response = requests.post("http://localhost:8000/upload_dataset", files={"file": f})

# Train model
payload = {
    "dataset_id": response.json()["dataset_id"],
    "model_type": "xgboost",
    "gpu_enabled": True,
    "use_smote": True,
}
response = requests.post("http://localhost:8000/train_model", json=payload)
model_id = response.json()["model_id"]

# Make prediction
data = [{"feature1": 1.0, "feature2": 2.0, ...}]
response = requests.post(
    f"http://localhost:8000/predict",
    json={"model_id": model_id, "data": data}
)
predictions = response.json()
```

## Development

```bash
# Install dependencies
pip install -r requirements_fraud_detection.txt

# Run tests
pytest tests/ -v

# Lint
flake8 .
```

## License

MIT License
