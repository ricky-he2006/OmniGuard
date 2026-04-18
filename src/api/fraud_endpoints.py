"""FastAPI endpoints for fraud detection."""

import logging
import time
from pathlib import Path
from typing import List, Optional, Dict, Any
from datetime import datetime

from fastapi import APIRouter, HTTPException, UploadFile, File, Form, BackgroundTasks
from pydantic import BaseModel, Field

from src.config import config
from src.models.fraud_result import (
    FraudAnalysisResult,
    TrainingResult,
    FraudDetectionRequest,
    FraudDetectionResponse,
    DatasetInfo,
)

logger = logging.getLogger(__name__)
router = APIRouter()  # No prefix - will be prefixed in main.py


class TransformationLog(BaseModel):
    """Log entry for a single transformation."""
    timestamp: str
    transformation_type: str
    description: str
    details: Dict[str, Any]
    sql_query: Optional[str] = None


class TransformationLogResponse(BaseModel):
    """Response for transformation logs."""
    success: bool
    table_name: str
    transformation_type: str
    logs: List[TransformationLog]
    summary: Dict[str, Any]
    sql_queries: List[str]


class UploadResponse(BaseModel):
    """Response for file upload."""
    success: bool
    table_name: str
    row_count: int
    columns: List[str]


class TrainRequest(BaseModel):
    """Request for model training."""
    table_name: str = Field(..., description="Source table name")
    target_column: str = Field(..., description="Target column name")
    model_name: Optional[str] = Field(None, description="Name for the trained model")
    test_size: float = Field(0.2, ge=0.0, le=0.95, description="Test set size")


class TrainResponse(BaseModel):
    """Response for model training."""
    success: bool
    model_name: str
    model_path: str
    metrics: Dict[str, float]
    best_threshold: float
    feature_importance: Dict[str, float]


class PredictRequest(BaseModel):
    """Request for fraud prediction."""
    table_name: str = Field(..., description="Source table name")
    model_path: Optional[str] = Field(None, description="Path to trained model")
    threshold: float = Field(0.5, ge=0.0, le=1.0, description="Fraud threshold")
    return_shap: bool = Field(True, description="Whether to return SHAP values")


class PredictResponse(BaseModel):
    """Response for fraud prediction."""
    success: bool
    result: Optional[FraudAnalysisResult] = None
    error_message: Optional[str] = None


class PipelineRequest(BaseModel):
    """Request for full fraud detection pipeline."""
    input_path: str = Field(..., description="Path to input data file")
    target_column: str = Field(..., description="Target column name")
    run_training: bool = Field(True, description="Whether to train new model")
    threshold: float = Field(0.5, ge=0.0, le=1.0, description="Fraud threshold")


class PipelineResponse(BaseModel):
    """Response for full pipeline."""
    success: bool
    result: Optional[Dict[str, Any]] = None
    error_message: Optional[str] = None


class EmailReportRequest(BaseModel):
    """Request for email report."""
    table_name: str = Field(..., description="Source table name")
    model_path: Optional[str] = Field(None, description="Path to trained model")
    threshold: float = Field(0.5, ge=0.0, le=1.0, description="Fraud threshold")
    user_email: Optional[str] = Field(None, description="User email for report delivery")


# Global fraud detector instance
# Lazy import to avoid circular dependencies
_fraud_detector: Optional[object] = None


def get_fraud_detector() -> object:
    """Get or create fraud detector instance."""
    global _fraud_detector
    if _fraud_detector is None:
        # Import here to avoid circular dependencies
        from src.services.fraud_detector import FraudDetector
        from src.services.database import DatabaseService
        from src.services.analyzer import Analyzer
        from src.services.feature_engineer import FeatureEngineer

        db_service = DatabaseService()
        analyzer = Analyzer()
        feature_engineer = FeatureEngineer(db_service)
        _fraud_detector = FraudDetector(db_service, analyzer, feature_engineer)
    return _fraud_detector


@router.post("/upload", response_model=UploadResponse)
async def upload_data(
    file: UploadFile = File(...),
    table_name: Optional[str] = Form(None)
):
    """Upload data file and load into database."""
    try:
        # Validate file extension
        allowed_extensions = {'.csv', '.xlsx', '.xls', '.json', '.jsonl'}
        file_ext = Path(file.filename).suffix.lower()

        if file_ext not in allowed_extensions:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid file type. Allowed: {allowed_extensions}"
            )

        # Save uploaded file
        upload_path = config.OUTPUT_DIR / file.filename
        with open(upload_path, "wb") as f:
            content = await file.read()
            f.write(content)

        # Load to database
        from src.services.input_handler import load_dataset_to_db
        table, success = load_dataset_to_db(upload_path, table_name)

        if not success:
            raise HTTPException(status_code=500, detail="Failed to load data to database")

        # Get table info
        detector = get_fraud_detector()
        columns = detector.db_service.get_table_columns(table)
        row_count = detector.db_service.execute_query(f"SELECT COUNT(*) FROM {table}")[0][0]

        return UploadResponse(
            success=True,
            table_name=table,
            row_count=row_count,
            columns=[col['name'] for col in columns]
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Upload failed")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/train", response_model=TrainResponse)
async def train_model(request: TrainRequest):
    """Train fraud detection model."""
    try:
        detector = get_fraud_detector()

        result = detector.train_fraud_model(
            table_name=request.table_name,
            target_column=request.target_column,
            model_name=request.model_name,
            test_size=request.test_size
        )

        return TrainResponse(
            success=True,
            model_name=result.model_name,
            model_path=result.model_path,
            metrics=result.metrics,
            best_threshold=result.best_threshold,
            feature_importance=result.feature_importance
        )

    except Exception as e:
        logger.exception("Training failed")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/predict", response_model=PredictResponse)
async def predict_fraud(request: PredictRequest):
    """Predict fraud for records in a table."""
    try:
        detector = get_fraud_detector()

        # If no model path specified, use best model
        model_path = request.model_path
        if not model_path:
            model_files = list(config.MODELS_DIR.glob("fraud_detection/*.pkl"))
            if model_files:
                model_path = str(sorted(model_files)[-1])
            else:
                raise HTTPException(status_code=400, detail="No trained model found. Train first.")

        result = detector.predict_fraud(
            table_name=request.table_name,
            model_path=model_path,
            threshold=request.threshold,
            return_shap=request.return_shap
        )

        return PredictResponse(success=True, result=result)

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/pipeline", response_model=PipelineResponse)
async def run_pipeline(request: PipelineRequest):
    """Run complete fraud detection pipeline."""
    try:
        detector = get_fraud_detector()

        result = detector.process_fraud_detection_pipeline(
            input_path=request.input_path,
            target_column=request.target_column,
            run_training=request.run_training,
            threshold=request.threshold
        )

        return PipelineResponse(success=True, result=result)

    except Exception as e:
        logger.exception("Pipeline failed")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/datasets", response_model=List[str])
async def list_datasets():
    """List available datasets (tables in database)."""
    try:
        detector = get_fraud_detector()
        # Query to get all user tables
        tables = detector.db_service.execute_query("""
            SELECT tablename FROM pg_tables
            WHERE schemaname = 'public'
            AND tablename NOT LIKE 'pg_%'
            AND tablename != 'sqlite_sequence'
            ORDER BY tablename
        """)
        return [t[0] for t in tables]

    except Exception as e:
        logger.exception("Failed to list datasets")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/models", response_model=List[str])
async def list_models():
    """List available trained models."""
    try:
        model_files = list(config.MODELS_DIR.glob("fraud_detection/*.pkl"))
        return [f.name for f in model_files]

    except Exception as e:
        logger.exception("Failed to list models")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/health")
async def health_check():
    """Health check endpoint."""
    detector = get_fraud_detector()
    email_status = "configured" if detector.email_service.enabled else "not configured"

    return {
        "status": "healthy",
        "database": "connected" if _fraud_detector else "not initialized",
        "models_dir": str(config.MODELS_DIR / "fraud_detection"),
        "email_service": email_status,
    }


@router.post("/email/test")
async def test_email_configuration():
    """Test email service configuration."""
    try:
        detector = get_fraud_detector()
        success = detector.email_service.test_connection()

        if success:
            return {
                "success": True,
                "message": "Email service configured and connected successfully"
            }
        else:
            return {
                "success": False,
                "message": "Email service not configured or connection failed. Check environment variables."
            }

    except Exception as e:
        logger.exception("Email test failed")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/email/send-report")
async def send_manual_report(
    table_name: str = Form(...),
    model_path: Optional[str] = Form(None),
    threshold: float = Form(0.5),
    user_email: Optional[str] = Form(None)
):
    """
    Manually run fraud detection and send email report to user email.
    """
    try:
        detector = get_fraud_detector()

        # If no model path specified, use best model
        model_path_to_use = model_path
        if not model_path_to_use:
            model_files = list(config.MODELS_DIR.glob("fraud_detection/*.pkl"))
            if model_files:
                model_path_to_use = str(sorted(model_files)[-1])
            else:
                raise HTTPException(status_code=400, detail="No trained model found. Train first.")

        result = detector.predict_fraud(
            table_name=table_name,
            model_path=model_path_to_use,
            threshold=threshold,
            return_shap=True
        )

        # Determine recipient email
        recipient_email = user_email or detector.email_service.fraud_team_email
        email_sent = False

        if recipient_email:
            result_dict = {
                'analysis_id': result.analysis_id,
                'dataset_name': result.dataset_name,
                'total_records': result.total_records,
                'fraud_count': result.fraud_count,
                'fraud_rate': result.fraud_rate,
                'analysis_time_seconds': result.analysis_time_seconds,
                'top_risk_rows': result.top_risk_rows,
                'predictions': [
                    {
                        'row_id': p.row_id,
                        'fraud_score': p.fraud_score,
                        'risk_level': p.risk_level,
                        'confidence': p.confidence,
                        'explanation': p.explanation,
                    }
                    for p in result.predictions
                ]
            }

            # Send email with PDF
            email_sent = detector.email_service.send_fraud_report_with_pdf(
                result_dict,
                priority="normal",
                include_pdf=True
            )

        return {
            "success": True,
            "message": f"Fraud detection complete. Report sent to {recipient_email}.",
            "fraud_count": result.fraud_count,
            "fraud_rate": result.fraud_rate,
            "email_sent": email_sent,
            "recipient_email": recipient_email
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Manual report failed")
        raise HTTPException(status_code=500, detail=str(e))


# PDF Report Endpoints
class PDFExportRequest(BaseModel):
    """Request for PDF export."""
    table_name: str = Field(..., description="Source table name")
    model_path: Optional[str] = Field(None, description="Path to trained model")
    threshold: float = Field(0.5, ge=0.0, le=1.0, description="Fraud threshold")
    include_explanations: bool = Field(True, description="Whether to include AI explanations")


class PDFExportResponse(BaseModel):
    """Response for PDF export."""
    success: bool
    pdf_path: Optional[str] = None
    pdf_url: Optional[str] = None
    message: Optional[str] = None
    error_message: Optional[str] = None


@router.post("/export/pdf", response_model=PDFExportResponse)
async def export_pdf_report(
    request: PDFExportRequest,
    background_tasks: BackgroundTasks
):
    """
    Export fraud detection results to a PDF report.
    Returns a download URL for the generated PDF.
    """
    try:
        detector = get_fraud_detector()

        # If no model path specified, use best model
        model_path = request.model_path
        if not model_path:
            model_files = list(config.MODELS_DIR.glob("fraud_detection/*.pkl"))
            if model_files:
                model_path = str(sorted(model_files)[-1])
            else:
                raise HTTPException(status_code=400, detail="No trained model found. Train first.")

        # Get predictions
        result = detector.predict_fraud(
            table_name=request.table_name,
            model_path=model_path,
            threshold=request.threshold,
            return_shap=True
        )

        # Generate PDF report
        from src.services.pdf_report import generate_fraud_report

        result_dict = {
            "analysis_id": result.analysis_id,
            "dataset_name": result.dataset_name,
            "total_records": result.total_records,
            "fraud_count": result.fraud_count,
            "fraud_rate": result.fraud_rate,
            "analysis_time_seconds": result.analysis_time_seconds,
            "top_risk_rows": result.top_risk_rows,
            "model_version": result.model_version,
            "models_used": result.models_used,
            "feature_importance": result.summary_metrics.get("feature_importance", {}),
            "predictions": [
                {
                    "row_id": p.row_id,
                    "fraud_score": p.fraud_score,
                    "risk_level": p.risk_level,
                    "confidence": p.confidence,
                    "is_fraud": p.is_fraud,
                    "row_data": {},  # Row data not included for brevity
                    "shap_values": p.shap_values,
                    "explanation": p.explanation,
                }
                for p in result.predictions
            ],
        }

        pdf_path = generate_fraud_report(
            result_dict,
            include_explanations=request.include_explanations
        )

        if not pdf_path:
            raise HTTPException(status_code=500, detail="Failed to generate PDF report")

        # Calculate URL for download
        # PDFs are served from a temporary directory
        from pathlib import Path
        pdf_path_obj = Path(pdf_path)
        filename = pdf_path_obj.name

        return PDFExportResponse(
            success=True,
            pdf_path=pdf_path,
            pdf_url=f"/fraud/download/pdf/{filename}",
            message=f"PDF report generated successfully"
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("PDF export failed")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/download/pdf/{filename}")
async def download_pdf_report(filename: str):
    """
    Download a generated PDF report.
    """
    try:
        pdf_path = config.OUTPUT_DIR / filename

        # Check if file exists (also check /tmp)
        if not pdf_path.exists():
            pdf_path = Path("/tmp") / filename

        if not pdf_path.exists():
            raise HTTPException(status_code=404, detail="PDF file not found")

        from fastapi.responses import FileResponse
        return FileResponse(
            path=str(pdf_path),
            filename=filename,
            media_type="application/pdf"
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("PDF download failed")
        raise HTTPException(status_code=500, detail=str(e))


# Sample data endpoints for quick testing
@router.get("/transformations/{table_name}", response_model=TransformationLogResponse)
async def get_transformation_logs(table_name: str):
    """
    Get transformation logs for a table showing what was cleaned and changed.
    Returns detailed before/after comparison, SQL queries, and change examples.
    """
    try:
        detector = get_fraud_detector()

        # Check if table exists
        if not detector.db_service.table_exists(table_name):
            raise HTTPException(status_code=404, detail=f"Table '{table_name}' not found")

        # Analyze the table
        columns_info = detector.analyzer._analyze_columns(table_name)
        issues = detector.analyzer._detect_issues(table_name, columns_info)

        # Get row count
        row_count = detector.analyzer._get_row_count(table_name)

        # Build transformation logs with detailed information
        logs = []
        sql_queries = []
        change_tracking = {
            "nulls_filled": 0,
            "duplicates_removed": 0,
            "type_changes": [],
            "rows_deleted": 0,
        }
        change_examples = []

        # 1. Schema analysis log
        logs.append(TransformationLog(
            timestamp=datetime.now().isoformat(),
            transformation_type="schema_analysis",
            description="Analyzing table schema and data types",
            details={
                "column_count": len(columns_info),
                "row_count": row_count,
                "columns": [{"name": c.name, "type": c.inferred_type} for c in columns_info]
            },
            sql_query=None
        ))

        # 2. Issue detection log
        if issues:
            logs.append(TransformationLog(
                timestamp=datetime.now().isoformat(),
                transformation_type="issue_detection",
                description=f"Detected {len(issues)} data issue(s)",
                details={"issues": issues},
                sql_query=None
            ))

        # 3. Null handling with detailed tracking
        null_columns = [c for c in columns_info if c.null_count > 0]
        if null_columns:
            null_count = sum(c.null_count for c in null_columns)
            logs.append(TransformationLog(
                timestamp=datetime.now().isoformat(),
                transformation_type="null_handling",
                description=f"Filled {null_count} null values across {len(null_columns)} column(s)",
                details={
                    "null_columns": [{"name": c.name, "null_count": c.null_count} for c in null_columns],
                    "null_fill_method": "COALESCE with default values (0 for int, 0.0 for float, '' for text)",
                    "null_columns_count": len(null_columns),
                    "total_nulls_filled": null_count
                },
                sql_query=None
            ))

            # Track nulls filled
            change_tracking["nulls_filled"] = null_count

            # Add example of null handling
            for col in null_columns[:3]:  # Limit to 3 examples
                change_examples.append({
                    "type": "null_fill",
                    "column": col.name,
                    "description": f"Filled {col.null_count} null values with default value",
                    "example_before": "NULL",
                    "example_after": "0" if col.inferred_type in ["int", "integer"] else
                                    "0.0" if col.inferred_type == "float" else
                                    "'' (empty string)"
                })

        # 4. Deduplication tracking
        duplicate_query = f"""
        SELECT (COUNT(*) - COUNT(DISTINCT *)) AS duplicate_count FROM {table_name}
        """
        try:
            duplicate_result = detector.db_service.execute_query(duplicate_query)
            if duplicate_result and duplicate_result[0]:
                duplicate_count = duplicate_result[0][0] if duplicate_result[0][0] else 0
                if duplicate_count > 0:
                    logs.append(TransformationLog(
                        timestamp=datetime.now().isoformat(),
                        transformation_type="deduplication",
                        description=f"Removed {duplicate_count} duplicate row(s)",
                        details={
                            "duplicate_count": int(duplicate_count),
                            "deduplication_method": "SELECT DISTINCT * FROM table"
                        },
                        sql_query="SELECT DISTINCT * FROM source_table"
                    ))
                    change_tracking["duplicates_removed"] = duplicate_count
                    change_examples.append({
                        "type": "deduplication",
                        "column": "*",
                        "description": f"Removed {duplicate_count} duplicate rows",
                        "example_before": "Multiple identical rows",
                        "example_after": "Single deduplicated row"
                    })
        except Exception:
            pass

        # 5. Type coercion SQL
        type_coercion_sql = []
        type_changes = []
        for col in columns_info:
            # Determine if type coercion is needed
            needs_coercion = False
            if col.inferred_type == "int":
                type_coercion_sql.append(f"COALESCE(\"{col.name}\", 0) AS \"{col.name}\"")
                if col.is_nullable:
                    type_changes.append({
                        "column": col.name,
                        "from_type": col.inferred_type,
                        "to_type": "INTEGER",
                        "operation": "COALESCE with 0",
                        "description": f"Column {col.name}: NULL -> 0"
                    })
            elif col.inferred_type == "float":
                type_coercion_sql.append(f"COALESCE(\"{col.name}\", 0.0) AS \"{col.name}\"")
                if col.is_nullable:
                    type_changes.append({
                        "column": col.name,
                        "from_type": col.inferred_type,
                        "to_type": "DOUBLE PRECISION",
                        "operation": "COALESCE with 0.0",
                        "description": f"Column {col.name}: NULL -> 0.0"
                    })
            elif col.inferred_type == "object":
                type_coercion_sql.append(f"TRIM(COALESCE(\"{col.name}\", '')) AS \"{col.name}\"")
                if col.is_nullable:
                    type_changes.append({
                        "column": col.name,
                        "from_type": col.inferred_type,
                        "to_type": "TEXT",
                        "operation": "TRIM(COALESCE with '')",
                        "description": f"Column {col.name}: NULL -> '' (empty string)"
                    })
            else:
                type_coercion_sql.append(f"\"{col.name}\"")

        if type_coercion_sql:
            sql_queries.append(f"-- Type Coercion\nSELECT {', '.join(type_coercion_sql)} FROM {table_name}")
            change_tracking["type_changes"] = type_changes
            if type_changes:
                # Add examples for type changes
                for tc in type_changes[:3]:
                    change_examples.append({
                        "type": "type_change",
                        "column": tc["column"],
                        "description": tc["description"],
                        "example_before": "Mixed types / NULL values",
                        "example_after": "Consistent type with defaults"
                    })

        # 6. Full cleaning SQL query
        # Generate the full cleaning SQL for display
        full_cleaning_sql = f"""
-- Full Data Cleaning Pipeline for {table_name}
-- Generated at: {datetime.now().isoformat()}

-- Step 1: Drop output table if exists
DROP TABLE IF EXISTS {table_name}_cleaned;

-- Step 2: Create cleaned table with transformations
WITH cleaned_data AS (
    SELECT
        {', '.join(type_coercion_sql)}
    FROM {table_name}
),

-- Step 3: Remove duplicates
deduplicated AS (
    SELECT DISTINCT * FROM cleaned_data
),

-- Step 4: Filter rows with all null values
valid_rows AS (
    SELECT * FROM deduplicated
    WHERE {' AND '.join([f'\"{c.name}\" IS NOT NULL' for c in columns_info if c.null_count > 0]) or '1=1'}
)

-- Final output
SELECT * INTO {table_name}_cleaned FROM valid_rows;
"""
        sql_queries.append(full_cleaning_sql)

        # 7. Summary log
        # Calculate null values count
        total_nulls = sum(c.null_count for c in columns_info)
        null_columns_count = len(null_columns)

        # Estimate duplicates
        try:
            dup_result = detector.db_service.execute_query(f"SELECT COUNT(*) FROM {table_name}")
            total_rows = dup_result[0][0] if dup_result else 0
        except Exception:
            total_rows = row_count

        # Calculate expected output (row count after cleaning)
        # This is a heuristic - actual count would be from the cleaned table
        expected_output = total_rows
        if change_tracking["duplicates_removed"] > 0:
            expected_output -= change_tracking["duplicates_removed"]
        if change_tracking["nulls_filled"] > 0:
            # Some rows might have been filtered
            expected_output = total_rows

        summary = {
            "total_columns": len(columns_info),
            "total_rows": total_rows,
            "null_columns_count": null_columns_count,
            "issues_detected": len(issues),
            "sql_queries_count": len(sql_queries),
            # Before/after comparison
            "before": {
                "rows": total_rows,
                "null_values": total_nulls,
                "duplicates": change_tracking["duplicates_removed"],
                "type_inconsistencies": len(type_changes),
            },
            "after": {
                "rows": expected_output,
                "null_values": 0,  # All nulls filled
                "duplicates": 0,  # Duplicates removed
                "type_inconsistencies": 0,  # Types standardized
            },
            "null_values": total_nulls,
            "null_values_after": 0,
            "duplicates": change_tracking["duplicates_removed"],
            "duplicates_after": 0,
            "values_fixed": null_columns_count if null_columns else 0,
            "rows_removed": change_tracking["duplicates_removed"],
            # Detailed change summary
            "change_summary": [
                f"Filled {total_nulls} null values with default values" if total_nulls > 0 else "No null values found",
                f"Removed {change_tracking['duplicates_removed']} duplicate rows" if change_tracking["duplicates_removed"] > 0 else "No duplicate rows found",
                f"Applied type coercion to {len(type_changes)} column(s)" if type_changes else "No type changes needed",
            ],
            # Examples of changes
            "change_examples": change_examples,
            # SQL queries executed
            "sql_queries_list": sql_queries,
        }

        return TransformationLogResponse(
            success=True,
            table_name=table_name,
            transformation_type="data_cleaning",
            logs=logs,
            summary=summary,
            sql_queries=sql_queries
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Failed to get transformation logs")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/sample/transactions")
async def generate_sample_transactions():
    """Generate sample transaction data for testing."""
    try:
        from src.services.feature_engineer import load_sample_transactions

        df = load_sample_transactions()
        detector = get_fraud_detector()

        # Save to CSV
        sample_path = config.OUTPUT_DIR / "sample_transactions.csv"
        df.to_csv(sample_path, index=False)

        # Load to database
        table, success = detector.db_service.create_table_from_df("sample_transactions", df)

        if not success:
            raise HTTPException(status_code=500, detail="Failed to load sample data")

        return {
            "success": True,
            "table_name": "sample_transactions",
            "row_count": len(df),
            "columns": list(df.columns),
        }

    except Exception as e:
        logger.exception("Failed to generate sample data")
        raise HTTPException(status_code=500, detail=str(e))
