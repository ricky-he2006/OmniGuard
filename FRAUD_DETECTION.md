# OmniGuard Fraud Detection

AI-powered fraud detection with SQL-Native data preprocessing and ML models.

## Overview

OmniGuard combines **LLM-generated SQL cleaning** with **machine learning fraud detection** to transform messy real-world data into ML-ready datasets and identify fraudulent patterns.

### Pipeline Flow

```
┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│   INPUT      │    │   CLEANING   │    │   FEATURES   │    │    ML        │
│  (Raw Data)  │ →  │   (SQL+LLM)  │ →  │  (SQL)       │ →  │  DETECTION   │
│  CSV/JSON    │    │              │    │              │    │              │
└──────────────┘    └──────────────┘    └──────────────┘    └──────────────┘
```

## Quick Start

### 1. Using Pre-built Sample Datasets

```bash
# Transaction fraud detection
python -m src.main fraud --dataset transaction --train

# Credit card fraud detection
python -m src.main fraud --dataset credit_card --train

# Insurance fraud detection
python -m src.main fraud --dataset insurance --train
```

### 2. Using Your Own Data

```bash
# Train a new model on your data
python -m src.main fraud --input my_data.csv --target is_fraud --train

# Run fraud detection with an existing model
python -m src.main fraud --input new_data.csv --model fraud_model_v1.pkl --threshold 0.5
```

## Features

### SQL-Native Data Cleaning
- **Type coercion**: Automatic data type detection and conversion
- **Null handling**: Smart null value imputation and filtering
- **Deduplication**: Remove duplicate records
- **Outlier detection**: Identify and handle outliers using IQR method
- **Schema standardization**: Normalize column names and formats

### Feature Engineering
- **Temporal features**: Hour of day, day of week, weekend indicator
- **Velocity features**: Transaction frequency, time-based aggregates
- **Behavioral features**: Customer patterns, merchant risk scores
- **Statistical features**: Z-scores, log transforms, ratios

### ML Fraud Detection
- **Multiple models**: XGBoost, Random Forest, Isolation Forest, Neural Networks
- **Auto-optimization**: Automatic threshold optimization
- **Feature importance**: Built-in explainability
- **Model persistence**: Save and load trained models

## API Endpoints

### Upload Data
```
POST /fraud/upload
- Upload CSV/Excel/JSON files to database
```

### Train Model
```
POST /fraud/train
- Train fraud detection model on database table
```

### Predict Fraud
```
POST /fraud/predict
- Run fraud detection on database table
```

### Health Check
```
GET /fraud/health
- Check system status
```

## Web Interface

Run the API server:
```bash
python -m src.api.main
```

Then open `http://localhost:8000` in your browser.

## Configuration

```python
# src/config.py
config.FINETUNED_LLM_MODEL_PATH = "./models/omniguard-coder"
config.MODELS_DIR = Path("./models")
config.DATABASE_URL = "postgresql://..."
```

## Sample Datasets

### Transactions (`samples/transactions.csv`)
- 15 transactions with fraud labels
- Columns: transaction_id, customer_id, merchant_id, amount, transaction_time, card_number, card_type, country, device_id, is_fraud

### Credit Card (`samples/credit_card_fraud.csv`)
- PCA-transformed features (V1-V28)
- Amount and Time columns
- Class column (0=legit, 1=fraud)

### Insurance (`samples/insurance_fraud.csv`)
- Policy and claim data
- Columns: policy_id, age, claim_amount, num_claims, region, claim_type, vehicle_age, police_reported, fraud

## Project Structure

```
OmniGuard/
├── src/
│   ├── models/
│   │   └── fraud_result.py      # Pydantic models
│   ├── services/
│   │   ├── fraud_detector.py    # Main orchestrator
│   │   ├── feature_engineer.py  # SQL-based features
│   │   └── ...
│   ├── api/
│   │   └── fraud_endpoints.py   # FastAPI endpoints
│   └── frontend/
│       ├── index.html           # Web UI
│       ├── style.css
│       └── app.js
└── samples/                     # Sample datasets
```

## Requirements

```
scikit-learn>=1.3.0
xgboost>=2.0.0
pandas>=2.0.0
sqlalchemy>=2.0.0
fastapi>=0.100.0
uvicorn>=0.25.0
```

Install:
```bash
pip install -r requirements.txt
```

## Example Usage

```python
from src.services.fraud_detector import FraudDetector

# Initialize detector
detector = FraudDetector()

# Process pipeline
result = detector.process_fraud_detection_pipeline(
    input_path="data/transactions.csv",
    target_column="is_fraud",
    run_training=True,
    threshold=0.5
)

print(f"Fraud detected: {result['fraud_count']} out of {result['total_records']}")
```

## License

MIT License
