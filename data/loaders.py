"""
Data Loaders for OmniGuard Fraud Detection System.

Provides loaders for base fraud detection datasets (Credit Card Fraud,
Vehicle Insurance Fraud) and utilities for loading user-provided datasets.
"""

from __future__ import annotations

import os
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
from abc import ABC, abstractmethod
import json

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class DatasetInfo:
    """Information about a dataset."""

    name: str
    description: str
    source: str  # kaggle, local, url
    url: Optional[str] = None
    target_column: str = "Class"
    sample_path: Optional[str] = None
    # Additional metadata
    icon: str = ""
    domain: str = ""
    rows: int = 0
    cols: int = 0
    fraud_rate: float = 0.0
    features: List[str] = field(default_factory=list)
    difficulty: str = ""
    sample_data: List[Dict[str, Any]] = field(default_factory=list)


class BaseDatasetLoader(ABC):
    """Abstract base class for dataset loaders."""

    @abstractmethod
    def load(self) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Load the dataset.

        Returns:
            Tuple of (features DataFrame, target Series)
        """
        pass

    @abstractmethod
    def info(self) -> DatasetInfo:
        """Return dataset information."""
        pass


class CreditCardFraudLoader(BaseDatasetLoader):
    """
    Loader for the Credit Card Fraud dataset.

    Kaggle: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

    Features:
    - Time: Seconds elapsed between each transaction and first transaction
    - V1-V28: Anonymized features (PCA transformed)
    - Amount: Transaction amount
    - Class: Target variable (0 = normal, 1 = fraud)
    """

    def __init__(self, data_dir: str = "data"):
        """Initialize the loader."""
        self.data_dir = Path(data_dir) / "credit_card_fraud"
        self.dataset_info = DatasetInfo(
            name="credit_card_fraud",
            description="Credit Card Fraud Detection Dataset from Kaggle",
            source="kaggle",
            target_column="Class",
        )
        self._data_path = self.data_dir / "creditcard.csv"

    def info(self) -> DatasetInfo:
        """Return dataset information."""
        return self.dataset_info

    def download(self) -> None:
        """Download the dataset from Kaggle."""
        logger.warning(
            "Kaggle download not implemented. Please download manually from: "
            "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"
        )
        # Note: Kaggle API requires authentication
        # Alternatively, users can download and place in data directory

    def load(self) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Load the dataset.

        Returns:
            Tuple of (features DataFrame, target Series)
        """
        if not self._data_path.exists():
            logger.warning(
                f"Data not found at {self._data_path}. "
                "Please download from Kaggle and place in the data directory."
            )
            # Return empty data with expected columns
            return pd.DataFrame(), pd.Series()

        df = pd.read_csv(self._data_path)
        X = df.drop("Class", axis=1)
        y = df["Class"]

        logger.info(f"Loaded {len(df)} samples with {len(X.columns)} features")
        logger.info(f"Class distribution: {y.value_counts().to_dict()}")

        return X, y

    def load_with_paths(self) -> pd.DataFrame:
        """Load with file paths preserved (for reference)."""
        if not self._data_path.exists():
            return pd.DataFrame()
        return pd.read_csv(self._data_path)


class VehicleInsuranceFraudLoader(BaseDatasetLoader):
    """
    Loader for the Vehicle Insurance Claim Fraud dataset.

    Kaggle: https://www.kaggle.com/datasets/shivamb/vehicle-claim-fraud-detection

    Features include:
    - policy_number, policy_bind_date, policy_state
    - person_name, address, city, state, zipcode
    - policy_file, policy_deductable, policy_annual_premium
    - umbrella_limit, insured_zip, insured_age, insured_education_level
    - insured_occupation, insured_hobbies, insured_relationship
    - incident_date, incident_type, incident_location
    - incident_hour_of_the_day, number_of_vehicles, bodily_injuries
    - witnesses, police_report, police_report_file
    - vehicle_age, vehicle_insurance
    - total_claim_amount, injury_claim, property_claim, vehicle_claim
    - auto_make, auto_model, fraud
    """

    def __init__(self, data_dir: str = "data"):
        """Initialize the loader."""
        self.data_dir = Path(data_dir) / "vehicle_insurance_fraud"
        self.dataset_info = DatasetInfo(
            name="vehicle_insurance_fraud",
            description="Vehicle Insurance Claim Fraud Detection Dataset",
            source="kaggle",
            target_column="fraud",
        )
        self._data_path = self.data_dir / "fraud_oracle.csv"

    def info(self) -> DatasetInfo:
        """Return dataset information."""
        return self.dataset_info

    def load(self) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Load the dataset.

        Returns:
            Tuple of (features DataFrame, target Series)
        """
        if not self._data_path.exists():
            logger.warning(
                f"Data not found at {self._data_path}. "
                "Please download from Kaggle and place in the data directory."
            )
            return pd.DataFrame(), pd.Series()

        df = pd.read_csv(self._data_path)

        # Drop identifier columns
        drop_cols = [
            "policy_number",
            "policy_bind_date",
            "policy_state",
            "person_name",
            "address",
            "city",
            "state",
            "zipcode",
            "policy_file",
            "incident_date",
            "incident_location",
            "incident_hour_of_the_day",
            "police_report_file",
            "total_claim_amount",
        ]

        # Keep only relevant columns for initial model
        feature_cols = [col for col in df.columns if col not in drop_cols and col != "fraud"]

        X = df[feature_cols]
        y = df["fraud"]

        logger.info(f"Loaded {len(df)} samples with {len(X.columns)} features")
        logger.info(f"Class distribution: {y.value_counts().to_dict()}")

        return X, y


class UserDatasetLoader:
    """
    Loader for user-provided datasets.

    Handles CSV, Parquet, JSON, and Excel files.
    """

    def __init__(
        self,
        data_dir: str = "data",
        allowed_formats: List[str] = None,
        max_file_size_mb: int = 1000,
    ):
        """
        Initialize the loader.

        Args:
            data_dir: Directory for user data
            allowed_formats: List of allowed file extensions
            max_file_size_mb: Maximum file size in MB
        """
        self.data_dir = Path(data_dir) / "user_data"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.allowed_formats = allowed_formats or ["csv", "parquet", "json", "xlsx"]
        self.max_file_size_mb = max_file_size_mb

    def validate_file(self, filepath: str) -> Tuple[bool, str]:
        """
        Validate a user-uploaded file.

        Args:
            filepath: Path to the file

        Returns:
            Tuple of (is_valid, error_message)
        """
        path = Path(filepath)

        if not path.exists():
            return False, f"File not found: {filepath}"

        if path.stat().st_size > self.max_file_size_mb * 1024 * 1024:
            return False, f"File too large (max {self.max_file_size_mb} MB)"

        if path.suffix[1:] not in self.allowed_formats:
            return False, f"Invalid format. Allowed: {self.allowed_formats}"

        return True, ""

    def load(self, filepath: str) -> pd.DataFrame:
        """
        Load a user-uploaded dataset.

        Args:
            filepath: Path to the data file

        Returns:
            DataFrame with the loaded data

        Raises:
            ValueError: If file format is not supported
        """
        valid, error = self.validate_file(filepath)
        if not valid:
            raise ValueError(error)

        path = Path(filepath)
        suffix = path.suffix.lower()

        try:
            if suffix == ".csv":
                df = pd.read_csv(filepath)
            elif suffix == ".parquet":
                df = pd.read_parquet(filepath)
            elif suffix == ".json":
                df = pd.read_json(filepath, orient="records")
            elif suffix in [".xlsx", ".xls"]:
                df = pd.read_excel(filepath)
            else:
                raise ValueError(f"Unsupported format: {suffix}")

            logger.info(f"Loaded user dataset: {len(df)} rows, {len(df.columns)} columns")
            return df

        except Exception as e:
            logger.error(f"Error loading user dataset: {e}")
            raise

    def load_target_columns(
        self, filepath: str, target_column: Optional[str] = None
    ) -> Tuple[pd.DataFrame, pd.Series, str]:
        """
        Load user data and separate features from target.

        Args:
            filepath: Path to the data file
            target_column: Name of target column (auto-detected if None)

        Returns:
            Tuple of (features, target, detected_target_column)
        """
        df = self.load(filepath)

        # Auto-detect target column if not provided
        if target_column is None:
            target_column = self._detect_target_column(df)

        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in data")

        # Separate features and target
        X = df.drop(target_column, axis=1)
        y = df[target_column]

        return X, y, target_column

    def _detect_target_column(self, df: pd.DataFrame) -> str:
        """
        Try to auto-detect the target column.

        Looks for common target column names.
        """
        target_candidates = [
            "fraud", " Fraud", "fraudulent", " Fraudulent",
            "Class", "class", "target", "label", "is_fraud"
        ]

        for col in df.columns:
            if col in target_candidates:
                return col

        # If no match, try to find a binary column
        for col in df.columns:
            unique_vals = df[col].dropna().unique()
            if len(unique_vals) <= 2:
                return col

        # Fallback: first column
        return df.columns[0]

    def save_user_data(self, df: pd.DataFrame, user_id: str, filename: str) -> str:
        """
        Save user data to storage.

        Args:
            df: DataFrame to save
            user_id: User identifier
            filename: Output filename

        Returns:
            Path to saved file
        """
        user_dir = self.data_dir / user_id
        user_dir.mkdir(parents=True, exist_ok=True)

        filepath = user_dir / filename
        suffix = Path(filename).suffix.lower()

        if suffix == ".csv":
            df.to_csv(filepath, index=False)
        elif suffix == ".parquet":
            df.to_parquet(filepath, index=False)
        elif suffix == ".json":
            df.to_json(filepath, orient="records")
        elif suffix in [".xlsx", ".xls"]:
            df.to_excel(filepath, index=False)
        else:
            # Default to CSV
            df.to_csv(filepath, index=False)

        return str(filepath)


def get_loader(dataset_name: str, data_dir: str = "data") -> Optional[BaseDatasetLoader]:
    """
    Get a dataset loader by name.

    Args:
        dataset_name: Name of the dataset
        data_dir: Data directory path

    Returns:
        DatasetLoader instance or None if not found
    """
    loaders = {
        "credit_card_fraud": CreditCardFraudLoader,
        "vehicle_insurance_fraud": VehicleInsuranceFraudLoader,
        "ieee_cis": IEEECISLoader,
        "healthcare_fraud": HealthcareFraudLoader,
        "auto_insurance": AutoInsuranceFraudLoader,
        "bank_account_fraud": BankAccountFraudLoader,
        "paysim": PaySimLoader,
    }

    loader_class = loaders.get(dataset_name)
    if loader_class:
        return loader_class(data_dir)
    return None


def load_base_dataset(
    dataset_name: str,
    data_dir: str = "data",
) -> Tuple[pd.DataFrame, pd.Series, DatasetInfo]:
    """
    Load a base dataset by name.

    Args:
        dataset_name: Name of the dataset
        data_dir: Data directory path

    Returns:
        Tuple of (features, target, dataset_info)

    Raises:
        ValueError: If dataset not found
    """
    loader = get_loader(dataset_name, data_dir)
    if not loader:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    X, y = loader.load()
    return X, y, loader.info()


# ============================================================================
# Dataset Registry - Pre-configured datasets for selection
# ============================================================================

PREDEFINED_DATASETS = {
    "credit_card_fraud": {
        "id": "credit_card_fraud",
        "name": "Credit Card Fraud",
        "icon": "💳",
        "domain": "Credit Card",
        "rows": 284807,
        "cols": 31,
        "fraud_rate": 0.17,
        "url": "https://www.kaggle.com/mlg-ulb/creditcardfraud",
        "description": "European cardholder transactions over 2 days. Features are PCA-transformed (V1-V28) for privacy.",
        "features": ["Time", "V1-V28 (PCA)", "Amount", "Class"],
        "difficulty": "Beginner",
        "sample_data": [
            {"Time": 0, "V1": -1.36, "V2": -0.07, "V3": 2.54, "Amount": 149.62, "Class": 0},
            {"Time": 406, "V1": 1.19, "V2": 0.27, "V3": 0.17, "Amount": 2.69, "Class": 0},
            {"Time": 472, "V1": -1.16, "V2": 0.88, "V3": 1.55, "Amount": 378.66, "Class": 0},
            {"Time": 43093, "V1": -2.31, "V2": 1.76, "V3": -0.36, "Amount": 1239.00, "Class": 1},
            {"Time": 43261, "V1": 1.78, "V2": -0.35, "V3": -0.51, "Amount": 0.89, "Class": 0},
        ],
        "loader": "CreditCardFraudLoader",
    },
    "ieee_cis": {
        "id": "ieee_cis",
        "name": "IEEE-CIS E-Commerce",
        "icon": "🛒",
        "domain": "E-Commerce",
        "rows": 590540,
        "cols": 434,
        "fraud_rate": 3.5,
        "url": "https://www.kaggle.com/c/ieee-fraud-detection",
        "description": "Vesta Corporation e-commerce transactions with device, identity, and transaction features.",
        "features": ["TransactionAmt", "ProductCD", "card1-6", "addr1-2", "P_emaildomain", "DeviceType"],
        "difficulty": "Advanced",
        "sample_data": [
            {"TransactionID": 2987000, "TransactionAmt": 68.50, "ProductCD": "W", "card4": "visa", "P_emaildomain": "gmail.com", "isFraud": 0},
            {"TransactionID": 2987001, "TransactionAmt": 29.00, "ProductCD": "W", "card4": "mastercard", "P_emaildomain": "outlook.com", "isFraud": 0},
            {"TransactionID": 2987002, "TransactionAmt": 59.00, "ProductCD": "W", "card4": "visa", "P_emaildomain": "yahoo.com", "isFraud": 0},
            {"TransactionID": 2987003, "TransactionAmt": 1150.00, "ProductCD": "H", "card4": "visa", "P_emaildomain": "anonymous.com", "isFraud": 1},
            {"TransactionID": 2987004, "TransactionAmt": 117.00, "ProductCD": "C", "card4": "discover", "P_emaildomain": "gmail.com", "isFraud": 0},
        ],
        "loader": "IEEECISLoader",
    },
    "healthcare_fraud": {
        "id": "healthcare_fraud",
        "name": "Healthcare Provider Fraud",
        "icon": "🏥",
        "domain": "Healthcare",
        "rows": 558211,
        "cols": 53,
        "fraud_rate": 9.3,
        "url": "https://www.kaggle.com/rohitrox/healthcare-provider-fraud-detection-analysis",
        "description": "Medicare provider fraud with claims, beneficiary demographics, and provider data.",
        "features": ["InscClaimAmtReimbursed", "DeductibleAmtPaid", "ClmDiagnosisCode", "Provider", "AttendingPhysician"],
        "difficulty": "Intermediate",
        "sample_data": [
            {"Provider": "PRV51001", "ClaimAmt": 3280, "Deductible": 1068, "NumPhysicians": 3, "ChronicConditions": 2, "PotentialFraud": "No"},
            {"Provider": "PRV51002", "ClaimAmt": 12450, "Deductible": 0, "NumPhysicians": 7, "ChronicConditions": 5, "PotentialFraud": "Yes"},
            {"Provider": "PRV51003", "ClaimAmt": 890, "Deductible": 626, "NumPhysicians": 1, "ChronicConditions": 1, "PotentialFraud": "No"},
            {"Provider": "PRV51004", "ClaimAmt": 45200, "Deductible": 0, "NumPhysicians": 12, "ChronicConditions": 8, "PotentialFraud": "Yes"},
            {"Provider": "PRV51005", "ClaimAmt": 1560, "Deductible": 1068, "NumPhysicians": 2, "ChronicConditions": 3, "PotentialFraud": "No"},
        ],
        "loader": "HealthcareFraudLoader",
    },
    "auto_insurance": {
        "id": "auto_insurance",
        "name": "Auto Insurance Claims",
        "icon": "🚗",
        "domain": "Auto Insurance",
        "rows": 1000,
        "cols": 39,
        "fraud_rate": 24.7,
        "url": "https://www.kaggle.com/buntyshah/auto-insurance-claims-data",
        "description": "Vehicle insurance claims with policy, incident, and customer details.",
        "features": ["policy_annual_premium", "incident_severity", "total_claim_amount", "insured_sex", "insured_age"],
        "difficulty": "Beginner",
        "sample_data": [
            {"policy_number": 1234, "insured_sex": "MALE", "insured_age": 36, "incident_type": "Single Vehicle Collision", "total_claim_amount": 71610, "fraud_reported": "Y"},
            {"policy_number": 1235, "insured_sex": "FEMALE", "insured_age": 42, "incident_type": "Multi-vehicle Collision", "total_claim_amount": 5070, "fraud_reported": "N"},
            {"policy_number": 1236, "insured_sex": "MALE", "insured_age": 29, "incident_type": "Vehicle Theft", "total_claim_amount": 34650, "fraud_reported": "N"},
            {"policy_number": 1237, "insured_sex": "FEMALE", "insured_age": 55, "incident_type": "Multi-vehicle Collision", "total_claim_amount": 63400, "fraud_reported": "Y"},
            {"policy_number": 1238, "insured_sex": "MALE", "insured_age": 31, "incident_type": "Parked Car", "total_claim_amount": 6510, "fraud_reported": "N"},
        ],
        "loader": "AutoInsuranceFraudLoader",
    },
    "bank_account_fraud": {
        "id": "bank_account_fraud",
        "name": "Bank Account Fraud",
        "icon": "🏦",
        "domain": "Banking",
        "rows": 1000000,
        "cols": 32,
        "fraud_rate": 1.0,
        "url": "https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022",
        "description": "NeurIPS 2022 competition dataset with synthetic but realistic bank fraud scenarios.",
        "features": ["income", "name_email_similarity", "credit_risk_score", "payment_type", "session_length_in_minutes"],
        "difficulty": "Advanced",
        "sample_data": [
            {"income": 0.4, "name_email_similarity": 0.75, "credit_risk_score": 300, "payment_type": "AB", "session_length": 12.5, "fraud_bool": 0},
            {"income": 0.9, "name_email_similarity": 0.12, "credit_risk_score": 150, "payment_type": "AA", "session_length": 2.1, "fraud_bool": 1},
            {"income": 0.3, "name_email_similarity": 0.88, "credit_risk_score": 450, "payment_type": "AB", "session_length": 8.3, "fraud_bool": 0},
            {"income": 0.1, "name_email_similarity": 0.05, "credit_risk_score": 90, "payment_type": "AC", "session_length": 0.5, "fraud_bool": 1},
            {"income": 0.7, "name_email_similarity": 0.92, "credit_risk_score": 520, "payment_type": "AB", "session_length": 15.7, "fraud_bool": 0},
        ],
        "loader": "BankAccountFraudLoader",
    },
    "paysim": {
        "id": "paysim",
        "name": "PaySim Mobile Money",
        "icon": "📱",
        "domain": "Mobile Payments",
        "rows": 6362620,
        "cols": 11,
        "fraud_rate": 0.13,
        "url": "https://www.kaggle.com/datasets/ealaxi/paysim1",
        "description": "Simulated mobile money transactions based on real African financial network.",
        "features": ["type", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"],
        "difficulty": "Intermediate",
        "sample_data": [
            {"step": 1, "type": "PAYMENT", "amount": 9839.64, "oldbalanceOrg": 170136.0, "newbalanceOrig": 160296.36, "isFraud": 0},
            {"step": 1, "type": "TRANSFER", "amount": 181000.0, "oldbalanceOrg": 181000.0, "newbalanceOrig": 0.0, "isFraud": 1},
            {"step": 1, "type": "CASH_OUT", "amount": 181000.0, "oldbalanceOrg": 21182.0, "newbalanceOrig": 0.0, "isFraud": 1},
            {"step": 2, "type": "PAYMENT", "amount": 1864.28, "oldbalanceOrg": 21182.0, "newbalanceOrig": 19317.72, "isFraud": 0},
            {"step": 3, "type": "DEBIT", "amount": 339.64, "oldbalanceOrg": 12356.0, "newbalanceOrig": 12016.36, "isFraud": 0},
        ],
        "loader": "PaySimLoader",
    },
}


def get_predefined_datasets() -> Dict[str, Dict[str, Any]]:
    """Get all predefined datasets."""
    return PREDEFINED_DATASETS


def get_dataset_by_id(dataset_id: str) -> Optional[Dict[str, Any]]:
    """Get a predefined dataset by its ID."""
    return PREDEFINED_DATASETS.get(dataset_id)


# ============================================================================
# Dataset Loaders for Predefined Datasets
# ============================================================================

class IEEECISLoader(BaseDatasetLoader):
    """Loader for IEEE-CIS E-Commerce Fraud dataset."""

    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir) / "ieee_cis"
        self.dataset_info = DatasetInfo(
            name="ieee_cis",
            description="IEEE-CIS E-Commerce Fraud Detection Dataset",
            source="kaggle",
            target_column="isFraud",
            domain="E-Commerce",
        )
        self._data_path = self.data_dir / "train_transaction.csv"

    def info(self) -> DatasetInfo:
        return self.dataset_info

    def download(self) -> None:
        """Download the dataset from Kaggle."""
        logger.warning(
            "Kaggle download not implemented. Please download manually from: "
            "https://www.kaggle.com/c/ieee-fraud-detection"
        )

    def load(self) -> Tuple[pd.DataFrame, pd.Series]:
        if not self._data_path.exists():
            logger.warning(f"Data not found at {self._data_path}. Please download from Kaggle.")
            return pd.DataFrame(), pd.Series()

        df = pd.read_csv(self._data_path, nrows=10000)  # Sample for performance
        X = df.drop(["isFraud", "TransactionID"], axis=1, errors="ignore")
        y = df.get("isFraud", pd.Series())

        logger.info(f"Loaded {len(df)} samples with {len(X.columns)} features")
        return X, y


class HealthcareFraudLoader(BaseDatasetLoader):
    """Loader for Healthcare Provider Fraud dataset."""

    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir) / "healthcare_fraud"
        self.dataset_info = DatasetInfo(
            name="healthcare_fraud",
            description="Healthcare Provider Fraud Detection Dataset",
            source="kaggle",
            target_column="PotentialFraud",
            domain="Healthcare",
        )
        self._data_path = self.data_dir / "fraud_detection.csv"

    def info(self) -> DatasetInfo:
        return self.dataset_info

    def download(self) -> None:
        """Download the dataset from Kaggle."""
        logger.warning(
            "Kaggle download not implemented. Please download manually from: "
            "https://www.kaggle.com/rohitrox/healthcare-provider-fraud-detection-analysis"
        )

    def load(self) -> Tuple[pd.DataFrame, pd.Series]:
        if not self._data_path.exists():
            logger.warning(f"Data not found at {self._data_path}. Please download from Kaggle.")
            return pd.DataFrame(), pd.Series()

        df = pd.read_csv(self._data_path, nrows=10000)
        X = df.drop("PotentialFraud", axis=1, errors="ignore")
        y = df.get("PotentialFraud", pd.Series())

        logger.info(f"Loaded {len(df)} samples with {len(X.columns)} features")
        return X, y


class AutoInsuranceFraudLoader(BaseDatasetLoader):
    """Loader for Auto Insurance Claims Fraud dataset."""

    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir) / "auto_insurance_fraud"
        self.dataset_info = DatasetInfo(
            name="auto_insurance",
            description="Auto Insurance Claims Fraud Detection Dataset",
            source="kaggle",
            target_column="fraud_reported",
            domain="Auto Insurance",
        )
        self._data_path = self.data_dir / "insurance_claims.csv"

    def info(self) -> DatasetInfo:
        return self.dataset_info

    def download(self) -> None:
        """Download the dataset from Kaggle."""
        logger.warning(
            "Kaggle download not implemented. Please download manually from: "
            "https://www.kaggle.com/buntyshah/auto-insurance-claims-data"
        )

    def load(self) -> Tuple[pd.DataFrame, pd.Series]:
        if not self._data_path.exists():
            logger.warning(f"Data not found at {self._data_path}. Please download from Kaggle.")
            return pd.DataFrame(), pd.Series()

        df = pd.read_csv(self._data_path, nrows=10000)
        X = df.drop("fraud_reported", axis=1, errors="ignore")
        y = df.get("fraud_reported", pd.Series())

        logger.info(f"Loaded {len(df)} samples with {len(X.columns)} features")
        return X, y


class BankAccountFraudLoader(BaseDatasetLoader):
    """Loader for Bank Account Fraud dataset (NeurIPS 2022)."""

    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir) / "bank_account_fraud"
        self.dataset_info = DatasetInfo(
            name="bank_account_fraud",
            description="Bank Account Fraud Detection Dataset (NeurIPS 2022)",
            source="kaggle",
            target_column="fraud_bool",
            domain="Banking",
        )
        self._data_path = self.data_dir / "bank_fraud.csv"

    def info(self) -> DatasetInfo:
        return self.dataset_info

    def download(self) -> None:
        """Download the dataset from Kaggle."""
        logger.warning(
            "Kaggle download not implemented. Please download manually from: "
            "https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022"
        )

    def load(self) -> Tuple[pd.DataFrame, pd.Series]:
        if not self._data_path.exists():
            logger.warning(f"Data not found at {self._data_path}. Please download from Kaggle.")
            return pd.DataFrame(), pd.Series()

        df = pd.read_csv(self._data_path, nrows=10000)
        X = df.drop("fraud_bool", axis=1, errors="ignore")
        y = df.get("fraud_bool", pd.Series())

        logger.info(f"Loaded {len(df)} samples with {len(X.columns)} features")
        return X, y


class PaySimLoader(BaseDatasetLoader):
    """Loader for PaySim Mobile Money dataset."""

    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir) / "paysim"
        self.dataset_info = DatasetInfo(
            name="paysim",
            description="PaySim Mobile Money Fraud Detection Dataset",
            source="kaggle",
            target_column="isFraud",
            domain="Mobile Payments",
        )
        self._data_path = self.data_dir / "PS_20174392719_1491204439457_log.csv"

    def info(self) -> DatasetInfo:
        return self.dataset_info

    def download(self) -> None:
        """Download the dataset from Kaggle."""
        logger.warning(
            "Kaggle download not implemented. Please download manually from: "
            "https://www.kaggle.com/datasets/ealaxi/paysim1"
        )

    def load(self) -> Tuple[pd.DataFrame, pd.Series]:
        if not self._data_path.exists():
            logger.warning(f"Data not found at {self._data_path}. Please download from Kaggle.")
            return pd.DataFrame(), pd.Series()

        df = pd.read_csv(self._data_path, nrows=10000)
        X = df.drop("isFraud", axis=1, errors="ignore")
        y = df.get("isFraud", pd.Series())

        logger.info(f"Loaded {len(df)} samples with {len(X.columns)} features")
        return X, y