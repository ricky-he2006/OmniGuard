"""Pipeline validation service for fraud detection pipelines.

Validates both custom training and pretrained model pipelines,
including cross-agent checks for data schema consistency,
null handling, and pipeline integrity.
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from src.config import config
from src.services.database import DatabaseService
from src.services.feature_engineer import FeatureEngineer
from src.ml_models.base import BaseModel
from src.ml_models.model_selector import ModelSelector
from src.models.fraud_result import TrainingResult, FraudAnalysisResult, FraudPrediction
from src.utils.security import SecurityUtils

logger = logging.getLogger(__name__)


class PipelineValidator:
    """Validates fraud detection pipeline components and checks."""

    # Pipeline step ordering for integrity validation
    PIPELINE_STEPS = [
        "data_load",
        "data_clean",
        "feature_engineer",
        "model_train_or_load",
        "prediction",
        "validation_report"
    ]

    def __init__(self, db_service: Optional[Any] = None):
        """
        Initialize the pipeline validator.

        Args:
            db_service: Optional database service instance (DatabaseService or DuckDBService)
        """
        if db_service is None:
            try:
                from src.services.database import DatabaseService
                self.db_service = DatabaseService()
            except Exception as e:
                from src.services.duckdb_service import DuckDBService
                self.logger.warning(f"PostgreSQL not available ({e}), using DuckDB fallback")
                self.db_service = DuckDBService()
        else:
            self.db_service = db_service
        self.logger = logging.getLogger(self.__class__.__name__)

        # Track pipeline state for cross-agent checks
        self._pipeline_state: Dict[str, Any] = {}
        self._validation_results: List[Dict[str, Any]] = []

    def _log_validation(self, check_name: str, passed: bool, message: str,
                        details: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Log and record a validation result.

        Args:
            check_name: Name of the validation check
            passed: Whether the check passed
            message: Description of the check result
            details: Additional details about the check

        Returns:
            Dictionary with validation result
        """
        result = {
            "timestamp": datetime.now().isoformat(),
            "check_name": check_name,
            "passed": passed,
            "message": message,
            "details": details or {}
        }
        self._validation_results.append(result)

        log_func = self.logger.info if passed else self.logger.warning
        log_func(f"[PIPELINE VALIDATOR] {check_name}: {'PASS' if passed else 'FAIL'} - {message}")

        return result

    # ============================================================================
    # PIPELINE 1: Custom Training Validation
    # ============================================================================

    def validate_dataset_label_integrity(
        self,
        input_table: str,
        output_table: str,
        target_column: str
    ) -> Tuple[bool, str]:
        """
        Validate that dataset cleaning does NOT alter labels incorrectly.

        Pipeline 1 Check 1: Labels must be preserved exactly during SQL cleaning.

        Args:
            input_table: Original input table
            output_table: Cleaned output table
            target_column: Target/label column name

        Returns:
            Tuple of (passed, error_message)
        """
        try:
            # Validate table names
            if not SecurityUtils.is_valid_table_name(input_table):
                return False, f"Invalid input table name: {input_table}"
            if not SecurityUtils.is_valid_table_name(output_table):
                return False, f"Invalid output table name: {output_table}"

            # Get label counts from input
            input_query = f"""
            SELECT {target_column}, COUNT(*) as count
            FROM {input_table}
            GROUP BY {target_column}
            ORDER BY {target_column}
            """
            input_labels = self.db_service.execute_query(input_query)

            # Get label counts from output
            output_query = f"""
            SELECT {target_column}, COUNT(*) as count
            FROM {output_table}
            GROUP BY {target_column}
            ORDER BY {target_column}
            """
            output_labels = self.db_service.execute_query(output_query)

            if not input_labels:
                return False, f"Input table {input_table} has no rows"

            if not output_labels:
                return False, f"Output table {output_table} has no rows"

            input_dict = {row[0]: row[1] for row in input_labels}
            output_dict = {row[0]: row[1] for row in output_labels}

            # Check for label changes (values that exist in input but not output, or vice versa)
            input_keys = set(input_dict.keys())
            output_keys = set(output_dict.keys())

            if input_keys != output_keys:
                missing_labels = input_keys - output_keys
                extra_labels = output_keys - input_keys
                return False, (
                    f"Label mismatch: "
                    f"Missing in output: {missing_labels}, "
                    f"Extra in output: {extra_labels}"
                )

            # Check for count changes (labels should have same or fewer rows, not more)
            for label_value, input_count in input_dict.items():
                output_count = output_dict.get(label_value, 0)
                if output_count > input_count:
                    return False, (
                        f"Label count increased for value {label_value}: "
                        f"input={input_count}, output={output_count} (sanitization should only remove rows)"
                    )

            # Verify no new label values were introduced
            # (SQL transformations shouldn't create new label values)
            all_valid = all(
                input_dict.get(k) == output_dict.get(k)
                for k in input_dict
            )

            if all_valid:
                return True, (
                    f"Labels preserved correctly: "
                    f"{len(input_dict)} unique label values, "
                    f"row counts maintained or reduced"
                )
            else:
                return False, "Label distribution changed unexpectedly"

        except Exception as e:
            self.logger.error(f"Error validating label integrity: {e}")
            return False, f"Error validating label integrity: {str(e)}"

    def validate_feature_leakage(
        self,
        train_table: str,
        test_table: str,
        feature_columns: List[str],
        target_column: str
    ) -> Tuple[bool, str]:
        """
        Validate that no feature leakage is detected in train/test split.

        Pipeline 1 Check 2: Train and test sets must be properly isolated.

        Args:
            train_table: Training data table
            test_table: Test data table
            feature_columns: List of feature column names
            target_column: Target column name

        Returns:
            Tuple of (passed, error_message)
        """
        try:
            # Validate table names
            if not SecurityUtils.is_valid_table_name(train_table):
                return False, f"Invalid train table name: {train_table}"
            if not SecurityUtils.is_valid_table_name(test_table):
                return False, f"Invalid test table name: {test_table}"

            # Get unique row counts
            train_count_query = f"SELECT COUNT(*) FROM {train_table}"
            test_count_query = f"SELECT COUNT(*) FROM {test_table}"

            train_count = self.db_service.execute_query(train_count_query)[0][0]
            test_count = self.db_service.execute_query(test_count_query)[0][0]

            if train_count == 0:
                return False, "Training set is empty"
            if test_count == 0:
                return False, "Test set is empty"

            # Check for data leakage: identical rows between train and test
            # Build a composite key from all feature + target columns
            feature_cols_str = ", ".join(feature_columns + [target_column])

            leakage_check = f"""
            SELECT COUNT(*)
            FROM {train_table} t1
            INNER JOIN {test_table} t2
            ON {' AND '.join([f't1."{c}" = t2."{c}"' for c in feature_columns + [target_column]])}
            """

            leakage_count = self.db_service.execute_query(leakage_check)[0][0]

            if leakage_count > 0:
                return False, (
                    f"Data leakage detected: {leakage_count} identical rows "
                    f"found in both train and test sets"
                )

            # Verify target distribution is different (should not be identical)
            train_dist_query = f"""
            SELECT {target_column}, COUNT(*) as count
            FROM {train_table}
            GROUP BY {target_column}
            ORDER BY {target_column}
            """
            test_dist_query = f"""
            SELECT {target_column}, COUNT(*) as count
            FROM {test_table}
            GROUP BY {target_column}
            ORDER BY {target_column}
            """

            train_dist = self.db_service.execute_query(train_dist_query)
            test_dist = self.db_service.execute_query(test_dist_query)

            if train_dist and test_dist:
                train_ratios = [row[1] / train_count for row in train_dist]
                test_ratios = [row[1] / test_count for row in test_dist]

                # Check if distributions are suspiciously similar (possible leakage)
                if len(train_ratios) == len(test_ratios):
                    similarity = sum(
                        abs(tr - te) for tr, te in zip(train_ratios, test_ratios)
                    )
                    if similarity < 0.01:  # Very similar distributions
                        self.logger.warning(
                            "Train/test distributions are suspiciously similar - possible leakage"
                        )

            # Check for column consistency
            train_cols_query = f"""
            SELECT column_name FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = '{train_table}'
            """
            test_cols_query = f"""
            SELECT column_name FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = '{test_table}'
            """

            train_cols = {row[0] for row in self.db_service.execute_query(train_cols_query)}
            test_cols = {row[0] for row in self.db_service.execute_query(test_cols_query)}

            if train_cols != test_cols:
                return False, (
                    f"Schema mismatch between train and test: "
                    f"train columns: {train_cols}, test columns: {test_cols}"
                )

            return True, (
                f"Train/test split validated: train={train_count}, test={test_count}, "
                f"no data leakage detected"
            )

        except Exception as e:
            self.logger.error(f"Error validating feature leakage: {e}")
            return False, f"Error validating feature leakage: {str(e)}"

    def validate_schema_consistency(
        self,
        tables: List[str]
    ) -> Tuple[bool, str]:
        """
        Validate that models are trained on consistent schema.

        Pipeline 1 Check 3: All tables used in pipeline must have consistent schema.

        Args:
            tables: List of table names to compare

        Returns:
            Tuple of (passed, error_message)
        """
        try:
            if len(tables) < 2:
                return True, "Single table - no schema comparison needed"

            # Get schema for first table as reference
            first_table = tables[0]
            first_schema_query = f"""
            SELECT column_name, data_type
            FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = '{first_table}'
            ORDER BY ordinal_position
            """
            first_schema = self.db_service.execute_query(first_schema_query)

            if not first_schema:
                return False, f"Table {first_table} not found or empty"

            reference_schema = {row[0]: row[1] for row in first_schema}

            # Compare each subsequent table
            for table in tables[1:]:
                schema_query = f"""
                SELECT column_name, data_type
                FROM information_schema.columns
                WHERE table_schema = 'public' AND table_name = '{table}'
                ORDER BY ordinal_position
                """
                table_schema = self.db_service.execute_query(schema_query)

                if not table_schema:
                    return False, f"Table {table} not found or empty"

                table_schema_dict = {row[0]: row[1] for row in table_schema}

                # Check for missing columns
                missing_cols = set(reference_schema.keys()) - set(table_schema_dict.keys())
                if missing_cols:
                    return False, (
                        f"Table {table} missing columns: {missing_cols}"
                    )

                # Check for type mismatches
                type_mismatches = []
                for col, ref_type in reference_schema.items():
                    if col in table_schema_dict:
                        table_type = table_schema_dict[col]
                        # Normalize type names for comparison
                        ref_type_norm = ref_type.lower().replace(' ', '').replace('(', '').replace(')', '')
                        table_type_norm = table_type.lower().replace(' ', '').replace('(', '').replace(')', '')

                        if ref_type_norm != table_type_norm:
                            type_mismatches.append((col, ref_type, table_type))

                if type_mismatches:
                    return False, (
                        f"Table {table} has type mismatches: "
                        f"{type_mismatches}"
                    )

            return True, (
                f"Schema consistency validated across {len(tables)} tables"
            )

        except Exception as e:
            self.logger.error(f"Error validating schema consistency: {e}")
            return False, f"Error validating schema consistency: {str(e)}"

    def validate_best_model_selection(
        self,
        model_selector: ModelSelector
    ) -> Tuple[bool, str]:
        """
        Validate that best model selection uses correct metrics.

        Pipeline 1 Check 4: Best model should be selected using F1 > Recall > Precision ordering.

        Args:
            model_selector: ModelSelector instance with trained models

        Returns:
            Tuple of (passed, error_message)
        """
        try:
            results = model_selector.get_all_results()

            if not results:
                return False, "No model results available for validation"

            valid_results = {
                name: result for name, result in results.items()
                if 'error' not in result and 'evaluation_metrics' in result
            }

            if not valid_results:
                return False, "No models trained successfully"

            # Extract metrics for all models
            metrics_by_model = {}
            for name, result in valid_results.items():
                metrics = result['evaluation_metrics']
                metrics_by_model[name] = {
                    'f1': metrics.get('f1', 0),
                    'recall': metrics.get('recall', 0),
                    'precision': metrics.get('precision', 0),
                    'accuracy': metrics.get('accuracy', 0),
                }

            # Get best model from selector
            try:
                best_name = model_selector.get_best_model_name()
            except ValueError:
                return False, "Best model not selected"

            best_metrics = metrics_by_model.get(best_name, {})

            # Verify selection criteria: F1 > Recall > Precision
            # The best model should have the highest F1 score
            f1_scores = [(name, m['f1']) for name, m in metrics_by_model.items()]
            sorted_by_f1 = sorted(f1_scores, key=lambda x: x[1], reverse=True)

            if sorted_by_f1[0][0] != best_name:
                return False, (
                    f"Best model selection incorrect: "
                    f"{sorted_by_f1[0][0]} has highest F1 ({sorted_by_f1[0][1]:.4f}), "
                    f"but {best_name} was selected ({best_metrics.get('f1', 0):.4f})"
                )

            # Verify metric ordering is correct
            if best_metrics.get('f1', 0) < best_metrics.get('recall', 0):
                return False, (
                    f"F1 score ({best_metrics['f1']:.4f}) < Recall ({best_metrics['recall']:.4f}) - "
                    f"metric calculation may be incorrect"
                )

            if best_metrics.get('recall', 0) < best_metrics.get('precision', 0):
                return False, (
                    f"Recall ({best_metrics['recall']:.4f}) < Precision ({best_metrics['precision']:.4f}) - "
                    f"model may be too permissive"
                )

            # Log detailed metrics
            self.logger.info(f"Model selection validation passed for {best_name}:")
            for name, metrics in metrics_by_model.items():
                self.logger.info(
                    f"  {name}: F1={metrics['f1']:.4f}, "
                    f"Recall={metrics['recall']:.4f}, "
                    f"Precision={metrics['precision']:.4f}, "
                    f"Accuracy={metrics['accuracy']:.4f}"
                )

            return True, (
                f"Best model '{best_name}' correctly selected using F1 > Recall > Precision ordering"
            )

        except Exception as e:
            self.logger.error(f"Error validating best model selection: {e}")
            return False, f"Error validating best model selection: {str(e)}"

    def validate_all_models_train(
        self,
        model_selector: ModelSelector,
        min_models: int = 7
    ) -> Tuple[bool, str]:
        """
        Validate that all models train without failure.

        Pipeline 1 Check 5: All 7+ models must train successfully.

        Args:
            model_selector: ModelSelector instance
            min_models: Minimum number of models required to train

        Returns:
            Tuple of (passed, error_message)
        """
        try:
            results = model_selector.get_all_results()

            if not results:
                return False, "No model results available"

            successful_models = []
            failed_models = []

            for name, result in results.items():
                if 'error' in result:
                    failed_models.append((name, result['error']))
                elif 'evaluation_metrics' in result:
                    successful_models.append(name)
                else:
                    failed_models.append((name, "No evaluation metrics available"))

            # Check minimum models trained
            if len(successful_models) < min_models:
                return False, (
                    f"Only {len(successful_models)} models trained successfully "
                    f"(minimum required: {min_models})"
                )

            # Report any failures
            if failed_models:
                failure_details = "; ".join(
                    f"{name}: {error}" for name, error in failed_models
                )
                return False, f"Model training failures: {failure_details}"

            return True, (
                f"All {len(successful_models)} models trained successfully"
            )

        except Exception as e:
            self.logger.error(f"Error validating model training: {e}")
            return False, f"Error validating model training: {str(e)}"

    # ============================================================================
    # PIPELINE 2: Pretrained Model Validation
    # ============================================================================

    def validate_input_schema_match(
        self,
        input_table: str,
        training_schema: Dict[str, str]
    ) -> Tuple[bool, str]:
        """
        Validate that input schema matches training schema.

        Pipeline 2 Check 1: Input data schema must match training schema.

        Args:
            input_table: Input data table
            training_schema: Dictionary of {column_name: data_type} from training

        Returns:
            Tuple of (passed, error_message)
        """
        try:
            # Validate table name
            if not SecurityUtils.is_valid_table_name(input_table):
                return False, f"Invalid input table name: {input_table}"

            # Get current table schema
            schema_query = f"""
            SELECT column_name, data_type
            FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = '{input_table}'
            ORDER BY ordinal_position
            """
            table_schema_rows = self.db_service.execute_query(schema_query)

            if not table_schema_rows:
                return False, f"Table {input_table} not found or empty"

            table_schema = {row[0]: row[1] for row in table_schema_rows}

            # Check for required columns
            missing_columns = set(training_schema.keys()) - set(table_schema.keys())
            if missing_columns:
                return False, (
                    f"Missing required columns: {missing_columns}"
                )

            # Check for extra columns (these are okay if they don't affect prediction)
            extra_columns = set(table_schema.keys()) - set(training_schema.keys())
            if extra_columns:
                self.logger.warning(f"Extra columns in input (may be ignored): {extra_columns}")

            # Check type compatibility
            type_mismatches = []
            for col, expected_type in training_schema.items():
                if col in table_schema:
                    actual_type = table_schema[col]
                    # Normalize type names
                    expected_norm = expected_type.lower().replace(' ', '').replace('(', '').replace(')', '')
                    actual_norm = actual_type.lower().replace(' ', '').replace('(', '').replace(')', '')

                    # Check for incompatible types
                    if expected_norm != actual_norm:
                        # Check if they're compatible (int/float, varchar/text, etc.)
                        compatible_pairs = [
                            ('varchar', 'text'), ('text', 'varchar'),
                            ('int', 'bigint'), ('bigint', 'int'),
                            ('int', 'numeric'), ('numeric', 'int'),
                            ('float', 'double'), ('double', 'float'),
                        ]
                        if (expected_norm, actual_norm) not in compatible_pairs:
                            type_mismatches.append((col, expected_type, actual_type))

            if type_mismatches:
                return False, (
                    f"Type mismatches with training schema: {type_mismatches}"
                )

            return True, (
                f"Input schema matches training schema ({len(training_schema)} columns)"
            )

        except Exception as e:
            self.logger.error(f"Error validating input schema match: {e}")
            return False, f"Error validating input schema match: {str(e)}"

    def validate_transformation_consistency(
        self,
        input_table: str,
        feature_table: str,
        feature_columns: List[str]
    ) -> Tuple[bool, str]:
        """
        Validate no transformation mismatch between train and inference.

        Pipeline 2 Check 2: Transformations must be consistent across train/inference.

        Args:
            input_table: Input data table
            feature_table: Feature-engineered table
            feature_columns: List of expected feature column names

        Returns:
            Tuple of (passed, error_message)
        """
        try:
            # Validate table names
            if not SecurityUtils.is_valid_table_name(input_table):
                return False, f"Invalid input table name: {input_table}"
            if not SecurityUtils.is_valid_table_name(feature_table):
                return False, f"Invalid feature table name: {feature_table}"

            # Get feature column types from feature table
            feature_schema_query = f"""
            SELECT column_name, data_type
            FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = '{feature_table}'
            ORDER BY ordinal_position
            """
            feature_schema_rows = self.db_service.execute_query(feature_schema_query)

            if not feature_schema_rows:
                return False, f"Feature table {feature_table} not found or empty"

            feature_schema = {row[0]: row[1] for row in feature_schema_rows}

            # Check all expected feature columns exist
            missing_features = set(feature_columns) - set(feature_schema.keys())
            if missing_features:
                return False, (
                    f"Missing feature columns: {missing_features}"
                )

            # Check numeric types for features (ML models expect numeric)
            numeric_types = {'integer', 'bigint', 'smallint', 'numeric', 'real', 'double precision', 'float'}
            non_numeric_features = []

            for col in feature_columns:
                if col in feature_schema:
                    data_type = feature_schema[col].lower().replace(' ', '')
                    if data_type not in numeric_types:
                        non_numeric_features.append((col, feature_schema[col]))

            if non_numeric_features:
                return False, (
                    f"Non-numeric feature columns (ML models expect numeric): {non_numeric_features}"
                )

            # Verify row counts match (no rows dropped during transformation)
            input_count = self.db_service.execute_query(
                f"SELECT COUNT(*) FROM {input_table}"
            )[0][0]
            feature_count = self.db_service.execute_query(
                f"SELECT COUNT(*) FROM {feature_table}"
            )[0][0]

            if feature_count < input_count * 0.9:  # Allow 10% loss
                return False, (
                    f"Excessive row loss during feature engineering: "
                    f"input={input_count}, output={feature_count}"
                )

            return True, (
                f"Transformation consistency validated: "
                f"{len(feature_columns)} features, {feature_count} rows"
            )

        except Exception as e:
            self.logger.error(f"Error validating transformation consistency: {e}")
            return False, f"Error validating transformation consistency: {str(e)}"

    def validate_prediction_confidence(
        self,
        result: FraudAnalysisResult
    ) -> Tuple[bool, str]:
        """
        Validate that model prediction confidence is within valid range [0,1].

        Pipeline 2 Check 3: Prediction confidence must be in [0,1].

        Args:
            result: FraudAnalysisResult from prediction

        Returns:
            Tuple of (passed, error_message)
        """
        try:
            predictions = result.predictions

            if not predictions:
                return False, "No predictions to validate"

            invalid_scores = []
            invalid_confidences = []

            for pred in predictions:
                # Validate fraud_score is in [0, 1]
                if not (0.0 <= pred.fraud_score <= 1.0):
                    invalid_scores.append((pred.row_id, pred.fraud_score))

                # Validate confidence is in [0, 1]
                if not (0.0 <= pred.confidence <= 1.0):
                    invalid_confidences.append((pred.row_id, pred.confidence))

            if invalid_scores:
                sample = invalid_scores[:5]
                return False, (
                    f"Invalid fraud scores (must be [0,1]): {len(invalid_scores)} rows, "
                    f"sample: {sample}"
                )

            if invalid_confidences:
                sample = invalid_confidences[:5]
                return False, (
                    f"Invalid confidence values (must be [0,1]): {len(invalid_confidences)} rows, "
                    f"sample: {sample}"
                )

            # Check fraud_rate is consistent
            fraud_count = sum(1 for p in predictions if p.is_fraud)
            expected_rate = fraud_count / len(predictions) if predictions else 0

            # Allow small tolerance for floating point
            if abs(expected_rate - result.fraud_rate) > 0.001:
                return False, (
                    f"Fraud rate mismatch: calculated={expected_rate:.6f}, "
                    f"reported={result.fraud_rate:.6f}"
                )

            return True, (
                f"All {len(predictions)} predictions have valid confidence [0,1]"
            )

        except Exception as e:
            self.logger.error(f"Error validating prediction confidence: {e}")
            return False, f"Error validating prediction confidence: {str(e)}"

    def validate_report_consistency(
        self,
        result: FraudAnalysisResult,
        predictions: List[FraudPrediction]
    ) -> Tuple[bool, str]:
        """
        Validate that report matches predictions (not hallucinated).

        Pipeline 2 Check 4: Report metrics must match actual predictions.

        Args:
            result: FraudAnalysisResult from prediction
            predictions: List of FraudPrediction objects

        Returns:
            Tuple of (passed, error_message)
        """
        try:
            if not predictions:
                return False, "No predictions to validate"

            # Validate fraud_count matches predictions
            actual_fraud_count = sum(1 for p in predictions if p.is_fraud)
            if actual_fraud_count != result.fraud_count:
                return False, (
                    f"Fraud count mismatch: predictions={actual_fraud_count}, "
                    f"result.fraud_count={result.fraud_count}"
                )

            # Validate total_records matches predictions
            if len(predictions) != result.total_records:
                return False, (
                    f"Record count mismatch: predictions={len(predictions)}, "
                    f"result.total_records={result.total_records}"
                )

            # Validate fraud_rate calculation
            expected_rate = actual_fraud_count / len(predictions) if predictions else 0
            if abs(expected_rate - result.fraud_rate) > 0.001:
                return False, (
                    f"Fraud rate mismatch: calculated={expected_rate:.6f}, "
                    f"reported={result.fraud_rate:.6f}"
                )

            # Validate top_risk_rows are actually the highest fraud scores
            sorted_indices = sorted(
                range(len(predictions)),
                key=lambda i: predictions[i].fraud_score,
                reverse=True
            )
            expected_top_risk = sorted_indices[:min(10, len(sorted_indices))]

            if set(result.top_risk_rows) != set(expected_top_risk):
                return False, (
                    f"Top risk rows don't match highest fraud scores: "
                    f"reported={result.top_risk_rows}, "
                    f"expected={expected_top_risk}"
                )

            # Validate model_version is set
            if not result.model_version:
                return False, "model_version not set in result"

            # Validate models_used list is not empty
            if not result.models_used:
                return False, "models_used list is empty"

            return True, (
                f"Report consistency validated: "
                f"fraud_count={result.fraud_count}, "
                f"total_records={result.total_records}, "
                f"fraud_rate={result.fraud_rate:.4f}"
            )

        except Exception as e:
            self.logger.error(f"Error validating report consistency: {e}")
            return False, f"Error validating report consistency: {str(e)}"

    # ============================================================================
    # Cross-Agent Checks
    # ============================================================================

    def validate_schema_consistency_across_agents(
        self,
        tables: Dict[str, str]
    ) -> Tuple[bool, str]:
        """
        Validate data schema consistency between all pipeline agents.

        Cross-Agent Check 1: Schema must be consistent across all steps.

        Args:
            tables: Dictionary of {agent_name: table_name}

        Returns:
            Tuple of (passed, error_message)
        """
        try:
            if len(tables) < 2:
                return True, "Single table - no cross-agent comparison needed"

            schemas = {}
            for agent_name, table_name in tables.items():
                if not SecurityUtils.is_valid_table_name(table_name):
                    return False, f"Invalid table name for {agent_name}: {table_name}"

                schema_query = f"""
                SELECT column_name, data_type
                FROM information_schema.columns
                WHERE table_schema = 'public' AND table_name = '{table_name}'
                ORDER BY ordinal_position
                """
                schema_rows = self.db_service.execute_query(schema_query)

                if not schema_rows:
                    return False, f"Table {table_name} (agent: {agent_name}) not found"

                schemas[agent_name] = {row[0]: row[1] for row in schema_rows}

            # Compare all pairs
            agent_names = list(schemas.keys())
            for i, agent1 in enumerate(agent_names):
                for agent2 in agent_names[i + 1:]:
                    schema1 = schemas[agent1]
                    schema2 = schemas[agent2]

                    # Check for missing columns
                    missing_in_2 = set(schema1.keys()) - set(schema2.keys())
                    missing_in_1 = set(schema2.keys()) - set(schema1.keys())

                    if missing_in_2 or missing_in_1:
                        return False, (
                            f"Schema mismatch between {agent1} and {agent2}: "
                            f"missing in {agent2}: {missing_in_2}, "
                            f"missing in {agent1}: {missing_in_1}"
                        )

                    # Check type consistency
                    type_mismatches = []
                    for col in schema1.keys():
                        type1 = schema1[col].lower().replace(' ', '')
                        type2 = schema2[col].lower().replace(' ', '')

                        if type1 != type2:
                            type_mismatches.append((col, type1, type2))

                    if type_mismatches:
                        return False, (
                            f"Type mismatches between {agent1} and {agent2}: "
                            f"{type_mismatches}"
                        )

            return True, (
                f"Schema consistency validated across {len(tables)} agents"
            )

        except Exception as e:
            self.logger.error(f"Error validating cross-agent schema consistency: {e}")
            return False, f"Error validating cross-agent schema consistency: {str(e)}"

    def validate_no_null_critical_fields(
        self,
        table_name: str,
        critical_fields: List[str]
    ) -> Tuple[bool, str]:
        """
        Validate no null/invalid critical fields.

        Cross-Agent Check 2: Critical fields must not have null values.

        Args:
            table_name: Table to check
            critical_fields: List of critical field names

        Returns:
            Tuple of (passed, error_message)
        """
        try:
            if not SecurityUtils.is_valid_table_name(table_name):
                return False, f"Invalid table name: {table_name}"

            null_checks = []
            for field in critical_fields:
                if not SecurityUtils.is_valid_column_name(field):
                    return False, f"Invalid column name: {field}"

                query = f"""
                SELECT COUNT(*) FROM {table_name}
                WHERE "{field}" IS NULL OR "{field}" = 'NULL'
                """
                result = self.db_service.execute_query(query)
                null_count = result[0][0] if result else 0

                if null_count > 0:
                    null_checks.append((field, null_count))

            if null_checks:
                sample = null_checks[:5]
                return False, (
                    f"Null values in critical fields: {len(null_checks)} fields, "
                    f"sample: {sample}"
                )

            return True, (
                f"No null values in {len(critical_fields)} critical fields"
            )

        except Exception as e:
            self.logger.error(f"Error validating critical fields: {e}")
            return False, f"Error validating critical fields: {str(e)}"

    def validate_pipeline_step_ordering(
        self,
        executed_steps: List[str]
    ) -> Tuple[bool, str]:
        """
        Validate pipeline step ordering integrity.

        Cross-Agent Check 3: Pipeline steps must execute in correct order.

        Args:
            executed_steps: List of executed step names

        Returns:
            Tuple of (passed, error_message)
        """
        try:
            # Map executed steps to our defined pipeline steps
            valid_steps = set(self.PIPELINE_STEPS)

            # Check if all executed steps are valid
            invalid_steps = [s for s in executed_steps if s not in valid_steps]
            if invalid_steps:
                return False, f"Invalid pipeline steps: {invalid_steps}"

            # Validate ordering
            if not executed_steps:
                return False, "No pipeline steps executed"

            # Get positions in pipeline
            step_positions = {step: i for i, step in enumerate(self.PIPELINE_STEPS)}

            # Check if steps are in correct order
            positions = [step_positions[step] for step in executed_steps if step in step_positions]

            if positions != sorted(positions):
                return False, (
                    f"Pipeline steps not in correct order: {executed_steps}"
                )

            # Check for missing intermediate steps
            min_pos = min(positions)
            max_pos = max(positions)

            missing_steps = [
                step for i, step in enumerate(self.PIPELINE_STEPS)
                if min_pos <= i <= max_pos and step not in executed_steps
            ]

            if missing_steps:
                return False, (
                    f"Missing pipeline steps: {missing_steps}"
                )

            return True, (
                f"Pipeline step ordering validated: {len(executed_steps)} steps executed in order"
            )

        except Exception as e:
            self.logger.error(f"Error validating pipeline ordering: {e}")
            return False, f"Error validating pipeline ordering: {str(e)}"

    def validate_agent_input_output_consistency(
        self,
        output_table: str,
        next_agent_input: str
    ) -> Tuple[bool, str]:
        """
        Validate that output from one agent validates as input to next.

        Cross-Agent Check 4: Output from one agent must be valid input to next.

        Args:
            output_table: Output table from current agent
            next_agent_input: Input table expected by next agent

        Returns:
            Tuple of (passed, error_message)
        """
        try:
            # Validate table names
            if not SecurityUtils.is_valid_table_name(output_table):
                return False, f"Invalid output table name: {output_table}"
            if not SecurityUtils.is_valid_table_name(next_agent_input):
                return False, f"Invalid next agent input table name: {next_agent_input}"

            # Check output table exists and has data
            output_count = self.db_service.execute_query(
                f"SELECT COUNT(*) FROM {output_table}"
            )[0][0]

            if output_count == 0:
                return False, (
                    f"Output table {output_table} is empty - cannot be input to next agent"
                )

            # Check input table exists
            input_count = self.db_service.execute_query(
                f"SELECT COUNT(*) FROM {next_agent_input}"
            )[0][0]

            if input_count == 0:
                return False, (
                    f"Input table {next_agent_input} is empty"
                )

            # Get schemas
            output_schema_query = f"""
            SELECT column_name, data_type
            FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = '{output_table}'
            ORDER BY ordinal_position
            """
            input_schema_query = f"""
            SELECT column_name, data_type
            FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = '{next_agent_input}'
            ORDER BY ordinal_position
            """

            output_schema = {row[0]: row[1] for row in self.db_service.execute_query(output_schema_query)}
            input_schema = {row[0]: row[1] for row in self.db_service.execute_query(input_schema_query)}

            # Input should have all output columns (may have additional)
            missing_in_input = set(output_schema.keys()) - set(input_schema.keys())
            if missing_in_input:
                return False, (
                    f"Output columns missing in input: {missing_in_input}"
                )

            # Check type compatibility
            type_mismatches = []
            for col in output_schema.keys():
                if col in input_schema:
                    out_type = output_schema[col].lower().replace(' ', '')
                    in_type = input_schema[col].lower().replace(' ', '')

                    # Check if types are compatible
                    if out_type != in_type:
                        # Allow some compatible pairs
                        compatible = [
                            ('text', 'varchar'), ('varchar', 'text'),
                            ('numeric', 'doubleprecision'), ('doubleprecision', 'numeric'),
                            ('bigint', 'integer'), ('integer', 'bigint'),
                        ]
                        if (out_type, in_type) not in compatible:
                            type_mismatches.append((col, out_type, in_type))

            if type_mismatches:
                return False, (
                    f"Type incompatibilities between output and input: {type_mismatches}"
                )

            return True, (
                f"Agent input/output consistency validated: "
                f"{output_table} -> {next_agent_input}"
            )

        except Exception as e:
            self.logger.error(f"Error validating agent consistency: {e}")
            return False, f"Error validating agent consistency: {str(e)}"

    # ============================================================================
    # Comprehensive Pipeline Validation
    # ============================================================================

    def validate_custom_training_pipeline(
        self,
        input_table: str,
        cleaned_table: str,
        feature_table: str,
        target_column: str,
        model_selector: ModelSelector,
        train_table: Optional[str] = None,
        test_table: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Run comprehensive validation for custom training pipeline.

        Args:
            input_table: Original input table
            cleaned_table: Cleaned data table
            feature_table: Feature-engineered table
            target_column: Target column name
            model_selector: ModelSelector with trained models
            train_table: Training split table (optional)
            test_table: Test split table (optional)

        Returns:
            Dictionary with all validation results
        """
        self.logger.info("Starting custom training pipeline validation")

        results = {
            "timestamp": datetime.now().isoformat(),
            "pipeline_type": "custom_training",
            "checks_passed": [],
            "checks_failed": [],
            "overall_passed": True,
            "details": {}
        }

        # Check 1: Dataset cleaning label integrity
        passed, message = self.validate_dataset_label_integrity(
            input_table, cleaned_table, target_column
        )
        result = self._log_validation("dataset_label_integrity", passed, message)
        if passed:
            results["checks_passed"].append(result)
        else:
            results["checks_failed"].append(result)
            results["overall_passed"] = False
        results["details"]["dataset_label_integrity"] = result

        # Check 2: Feature leakage
        if train_table and test_table:
            feature_columns = [c['name'] for c in self.db_service.get_table_columns(feature_table)
                              if c['name'] not in ['id', target_column]]
            passed, message = self.validate_feature_leakage(
                train_table, test_table, feature_columns, target_column
            )
            result = self._log_validation("feature_leakage", passed, message)
            if passed:
                results["checks_passed"].append(result)
            else:
                results["checks_failed"].append(result)
                results["overall_passed"] = False
            results["details"]["feature_leakage"] = result

        # Check 3: Schema consistency
        tables_to_check = [cleaned_table, feature_table]
        if train_table:
            tables_to_check.append(train_table)
        if test_table:
            tables_to_check.append(test_table)

        passed, message = self.validate_schema_consistency(tables_to_check)
        result = self._log_validation("schema_consistency", passed, message)
        if passed:
            results["checks_passed"].append(result)
        else:
            results["checks_failed"].append(result)
            results["overall_passed"] = False
        results["details"]["schema_consistency"] = result

        # Check 4: Best model selection
        passed, message = self.validate_best_model_selection(model_selector)
        result = self._log_validation("best_model_selection", passed, message)
        if passed:
            results["checks_passed"].append(result)
        else:
            results["checks_failed"].append(result)
            results["overall_passed"] = False
        results["details"]["best_model_selection"] = result

        # Check 5: All models train
        passed, message = self.validate_all_models_train(model_selector)
        result = self._log_validation("all_models_train", passed, message)
        if passed:
            results["checks_passed"].append(result)
        else:
            results["checks_failed"].append(result)
            results["overall_passed"] = False
        results["details"]["all_models_train"] = result

        self.logger.info(
            f"Custom training pipeline validation complete: "
            f"{len(results['checks_passed'])} passed, "
            f"{len(results['checks_failed'])} failed"
        )

        return results

    def validate_pretrained_pipeline(
        self,
        input_table: str,
        feature_table: str,
        feature_columns: List[str],
        model_path: str,
        result: FraudAnalysisResult,
        predictions: List[FraudPrediction],
        training_schema: Optional[Dict[str, str]] = None
    ) -> Dict[str, Any]:
        """
        Run comprehensive validation for pretrained model pipeline.

        Args:
            input_table: Input data table
            feature_table: Feature-engineered table
            feature_columns: List of feature column names
            model_path: Path to trained model
            result: FraudAnalysisResult from prediction
            predictions: List of FraudPrediction objects
            training_schema: Training schema for schema comparison

        Returns:
            Dictionary with all validation results
        """
        self.logger.info("Starting pretrained pipeline validation")

        results = {
            "timestamp": datetime.now().isoformat(),
            "pipeline_type": "pretrained",
            "checks_passed": [],
            "checks_failed": [],
            "overall_passed": True,
            "details": {}
        }

        # Check 1: Input schema match
        if training_schema:
            passed, message = self.validate_input_schema_match(input_table, training_schema)
        else:
            # Use feature table columns as training schema
            feature_schema = self.db_service.get_table_columns(feature_table)
            training_schema = {c['name']: c['data_type'] for c in feature_schema if c['name'] != 'id'}
            passed, message = self.validate_input_schema_match(input_table, training_schema)

        result_entry = self._log_validation("input_schema_match", passed, message)
        if passed:
            results["checks_passed"].append(result_entry)
        else:
            results["checks_failed"].append(result_entry)
            results["overall_passed"] = False
        results["details"]["input_schema_match"] = result_entry

        # Check 2: Transformation consistency
        passed, message = self.validate_transformation_consistency(
            input_table, feature_table, feature_columns
        )
        result_entry = self._log_validation("transformation_consistency", passed, message)
        if passed:
            results["checks_passed"].append(result_entry)
        else:
            results["checks_failed"].append(result_entry)
            results["overall_passed"] = False
        results["details"]["transformation_consistency"] = result_entry

        # Check 3: Prediction confidence
        passed, message = self.validate_prediction_confidence(result)
        result_entry = self._log_validation("prediction_confidence", passed, message)
        if passed:
            results["checks_passed"].append(result_entry)
        else:
            results["checks_failed"].append(result_entry)
            results["overall_passed"] = False
        results["details"]["prediction_confidence"] = result_entry

        # Check 4: Report consistency
        passed, message = self.validate_report_consistency(result, predictions)
        result_entry = self._log_validation("report_consistency", passed, message)
        if passed:
            results["checks_passed"].append(result_entry)
        else:
            results["checks_failed"].append(result_entry)
            results["overall_passed"] = False
        results["details"]["report_consistency"] = result_entry

        self.logger.info(
            f"Pretrained pipeline validation complete: "
            f"{len(results['checks_passed'])} passed, "
            f"{len(results['checks_failed'])} failed"
        )

        return results

    def validate_cross_agent_pipeline(
        self,
        tables: Dict[str, str],
        executed_steps: List[str],
        critical_fields: List[str] = None
    ) -> Dict[str, Any]:
        """
        Run cross-agent validation checks.

        Args:
            tables: Dictionary of {agent_name: table_name}
            executed_steps: List of executed pipeline steps
            critical_fields: List of critical field names

        Returns:
            Dictionary with cross-agent validation results
        """
        self.logger.info("Starting cross-agent validation")

        results = {
            "timestamp": datetime.now().isoformat(),
            "pipeline_type": "cross_agent",
            "checks_passed": [],
            "checks_failed": [],
            "overall_passed": True,
            "details": {}
        }

        # Check 1: Schema consistency across agents
        passed, message = self.validate_schema_consistency_across_agents(tables)
        result = self._log_validation("schema_consistency_across_agents", passed, message)
        if passed:
            results["checks_passed"].append(result)
        else:
            results["checks_failed"].append(result)
            results["overall_passed"] = False
        results["details"]["schema_consistency_across_agents"] = result

        # Check 2: Critical fields null check
        if critical_fields:
            # Check the first table for critical fields
            first_table = list(tables.values())[0] if tables else None
            if first_table:
                passed, message = self.validate_no_null_critical_fields(first_table, critical_fields)
                result = self._log_validation("no_null_critical_fields", passed, message)
                if passed:
                    results["checks_passed"].append(result)
                else:
                    results["checks_failed"].append(result)
                    results["overall_passed"] = False
                results["details"]["no_null_critical_fields"] = result

        # Check 3: Pipeline step ordering
        passed, message = self.validate_pipeline_step_ordering(executed_steps)
        result = self._log_validation("pipeline_step_ordering", passed, message)
        if passed:
            results["checks_passed"].append(result)
        else:
            results["checks_failed"].append(result)
            results["overall_passed"] = False
        results["details"]["pipeline_step_ordering"] = result

        # Check 4: Agent input/output consistency (for consecutive tables)
        table_names = list(tables.values())
        for i in range(len(table_names) - 1):
            passed, message = self.validate_agent_input_output_consistency(
                table_names[i], table_names[i + 1]
            )
            result = self._log_validation(
                f"agent_consistency_{i}_{i+1}", passed, message
            )
            if passed:
                results["checks_passed"].append(result)
            else:
                results["checks_failed"].append(result)
                results["overall_passed"] = False
            results["details"][f"agent_consistency_{i}_{i+1}"] = result

        self.logger.info(
            f"Cross-agent validation complete: "
            f"{len(results['checks_passed'])} passed, "
            f"{len(results['checks_failed'])} failed"
        )

        return results

    def get_validation_summary(self) -> Dict[str, Any]:
        """
        Get summary of all validation results.

        Returns:
            Dictionary with validation summary
        """
        passed = sum(1 for r in self._validation_results if r['passed'])
        failed = sum(1 for r in self._validation_results if not r['passed'])

        return {
            "timestamp": datetime.now().isoformat(),
            "total_checks": len(self._validation_results),
            "passed": passed,
            "failed": failed,
            "pass_rate": passed / len(self._validation_results) if self._validation_results else 0,
            "validation_results": self._validation_results.copy()
        }


# Convenience functions for direct use
def validate_training_pipeline(
    input_table: str,
    cleaned_table: str,
    feature_table: str,
    target_column: str,
    model_selector: ModelSelector,
    db_service: Optional[DatabaseService] = None
) -> Dict[str, Any]:
    """
    Validate a custom training pipeline.

    Args:
        input_table: Original input table
        cleaned_table: Cleaned data table
        feature_table: Feature-engineered table
        target_column: Target column name
        model_selector: ModelSelector with trained models
        db_service: Optional database service

    Returns:
        Validation results dictionary
    """
    validator = PipelineValidator(db_service)
    return validator.validate_custom_training_pipeline(
        input_table=input_table,
        cleaned_table=cleaned_table,
        feature_table=feature_table,
        target_column=target_column,
        model_selector=model_selector
    )


def validate_pretrained_pipeline(
    input_table: str,
    feature_table: str,
    feature_columns: List[str],
    model_path: str,
    result: FraudAnalysisResult,
    predictions: List[FraudPrediction],
    db_service: Optional[DatabaseService] = None,
    training_schema: Optional[Dict[str, str]] = None
) -> Dict[str, Any]:
    """
    Validate a pretrained model pipeline.

    Args:
        input_table: Input data table
        feature_table: Feature-engineered table
        feature_columns: List of feature column names
        model_path: Path to trained model
        result: FraudAnalysisResult from prediction
        predictions: List of FraudPrediction objects
        db_service: Optional database service
        training_schema: Training schema for schema comparison

    Returns:
        Validation results dictionary
    """
    validator = PipelineValidator(db_service)
    return validator.validate_pretrained_pipeline(
        input_table=input_table,
        feature_table=feature_table,
        feature_columns=feature_columns,
        model_path=model_path,
        result=result,
        predictions=predictions,
        training_schema=training_schema
    )


if __name__ == "__main__":
    # Example usage
    import sys
    from pathlib import Path

    # Setup logging
    from src.utils.logging_utils import setup_logging
    setup_logging()

    validator = PipelineValidator()

    # Example: Validate training pipeline
    print("Example: Validating custom training pipeline")
    print("=" * 60)

    # This would be used in actual pipeline integration:
    # results = validator.validate_custom_training_pipeline(
    #     input_table="raw_data",
    #     cleaned_table="cleaned_data",
    #     feature_table="feature_data",
    #     target_column="is_fraud",
    #     model_selector=model_selector_instance
    # )
    #
    # print(json.dumps(results, indent=2, default=str))

    # Example: Cross-agent validation
    print("\nExample: Validating cross-agent pipeline")
    print("=" * 60)

    tables = {
        "input_agent": "raw_data",
        "clean_agent": "cleaned_data",
        "feature_agent": "feature_data"
    }

    steps = ["data_load", "data_clean", "feature_engineer", "prediction"]

    results = validator.validate_cross_agent_pipeline(
        tables=tables,
        executed_steps=steps,
        critical_fields=["is_fraud", "amount"]
    )

    print(f"Overall passed: {results['overall_passed']}")
    print(f"Checks passed: {len(results['checks_passed'])}")
    print(f"Checks failed: {len(results['checks_failed'])}")

    # Print summary
    summary = validator.get_validation_summary()
    print(f"\nValidation Summary:")
    print(f"  Total checks: {summary['total_checks']}")
    print(f"  Pass rate: {summary['pass_rate']:.2%}")
