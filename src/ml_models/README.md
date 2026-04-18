# OmniGuard ML Models for Fraud Detection

This directory contains 7 machine learning models for fraud detection, each implemented as a Python class with a standardized interface.

## Models

1. **Isolation Forest** - Anomaly detection for structured transaction data
2. **XGBoost** - Gradient boosting for imbalanced classification
3. **Random Forest** - Ensemble decision tree classifier
4. **Neural Network** - Deep learning for complex patterns
5. **One-Class SVM** - Outlier detection when only normal data is available
6. **Autoencoder** - Unsupervised anomaly detection using reconstruction error
7. **Hidden Markov Model (HMM)** - Sequence-based fraud detection

## Usage

### Using the Model Selector (Recommended)

The `ModelSelector` automatically trains all models and selects the best one:

```python
from src.ml_models.data_loader import DataLoader
from src.ml_models.model_selector import ModelSelector

# Load your data
loader = DataLoader()
loader.load_csv('path/to/data.csv')
loader.set_target('fraud_label')

X, y = loader.prepare_features()

# Train all models and select the best
selector = ModelSelector(models_dir='./models')
selector.train_all(X, y, X_test, y_test)

# Get the best model
best_model = selector.get_best_model()
predictions = best_model.predict(X_test)
```

### Using Individual Models

```python
from src.ml_models.xgboost_model import XGBoostModel

# Initialize model
model = XGBoostModel(name='xgboost', model_path='./models/xgboost.pkl')

# Train
model.train(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Save/Load
model.save('./models/xgboost.pkl')
model.load('./models/xgboost.pkl')
```

## Command Line Interface

```bash
# Train all models on a dataset
python -m src.ml_models.train \
    --input data/transactions.csv \
    --target is_fraud \
    --output ./models/ml_models \
    --test-size 0.2
```

## Model Comparison

All models are evaluated using:
- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC (when available)

The best model is selected based on F1 score (primary) and accuracy (secondary).

## Data Requirements

- **Features**: Numeric or categorical columns (automatically encoded)
- **Target**: Binary label (0 = normal, 1 = fraud)
- **Missing values**: Automatically handled
- **Normalization**: Automatically applied

## Output

Results are saved to the specified output directory:
- `best_model.pkl` - The best performing model
- `training_results.json` - Complete results summary
- Individual model files: `isolation_forest.pkl`, `xgboost.pkl`, etc.

## Installation

```bash
pip install -r requirements.txt
```
