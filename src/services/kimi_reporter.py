"""Kimi AI PDF Report Generator for Fraud Detection.

This module provides comprehensive PDF report generation for fraud analysis results,
integrating with Kimi AI for detailed explanations and actionable recommendations.
"""

import logging
import os
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

# Try to import reportlab for PDF generation
try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter, A4
    from reportlab.platypus import (
        SimpleDocTemplate,
        Table,
        TableStyle,
        Paragraph,
        Spacer,
        PageBreak,
        Flowable,
        Image as ReportLabImage,
    )
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch, cm
    from reportlab.graphics.shapes import Drawing, Line, Rect, Circle
    from reportlab.graphics.charts.barcharts import VerticalBarChart
    from reportlab.graphics.charts.piecharts import Pie
    from reportlab.graphics.charts.legends import Legend
    from reportlab.graphics.widgets.grids import Grid

    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False
    logging.warning("reportlab not installed. PDF reports will not be available.")

from src.config import config
from src.utils.security import SecurityUtils

logger = logging.getLogger(__name__)

# Kimi AI API Configuration
KIMI_API_URL = "https://api.moonshot.cn/v1/chat/completions"
KIMI_MODEL = "moonshotai/kimi-k2.5"

# Rate limiting: max 60 requests per minute
RATE_LIMIT_RPM = 60
RATE_LIMIT_WINDOW = 60  # seconds


class RateLimiter:
    """Simple rate limiter to ensure we don't exceed API limits."""

    def __init__(self, max_requests: int = RATE_LIMIT_RPM, window_seconds: int = RATE_LIMIT_WINDOW):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.request_times: List[float] = []

    def _cleanup_old_requests(self) -> None:
        """Remove requests outside the current window."""
        current_time = time.time()
        cutoff = current_time - self.window_seconds
        self.request_times = [t for t in self.request_times if t > cutoff]

    def wait_if_needed(self) -> None:
        """Wait if we need to respect rate limits."""
        self._cleanup_old_requests()

        if len(self.request_times) >= self.max_requests:
            oldest_request = min(self.request_times)
            wait_time = self.window_seconds - (time.time() - oldest_request)
            if wait_time > 0:
                logger.info(f"Rate limiting: waiting {wait_time:.2f}s")
                time.sleep(wait_time)
                self._cleanup_old_requests()

    def record_request(self) -> None:
        """Record that a request was made."""
        self._cleanup_old_requests()
        self.request_times.append(time.time())


class KimiReportGenerator:
    """Generate PDF fraud detection reports using Kimi AI for detailed explanations.

    This class integrates with Kimi AI to generate detailed, human-readable explanations
    for fraud predictions and produces professional PDF reports with:
    - Executive summary (total cases, fraud count, fraud rate)
    - Per-case analysis with Why flagged, confidence score, key indicators
    - Model performance metrics
    - Actionable recommendations
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        output_dir: Optional[str] = None,
        use_mock: bool = False
    ):
        """
        Initialize the Kimi Report Generator.

        Args:
            api_key: Kimi AI API key (uses environment variable if not provided)
            output_dir: Directory to save generated PDFs (default: config.OUTPUT_DIR)
            use_mock: Use mock responses for testing (no API calls)
        """
        self.api_key = api_key or os.environ.get("KIMI_API_KEY", "")
        self.output_dir = Path(output_dir) if output_dir else config.OUTPUT_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.use_mock = use_mock

        self.rate_limiter = RateLimiter()
        self.logger = logging.getLogger(self.__class__.__name__)

        if not self.api_key:
            self.logger.warning("Kimi AI API key not configured. Using fallback explanations.")

        # Predefined color scheme for fraud detection
        self.colors = {
            "critical": colors.HexColor("#dc3545"),
            "high": colors.HexColor("#fd7e14"),
            "medium": colors.HexColor("#ffc107"),
            "low": colors.HexColor("#28a745"),
            "primary": colors.HexColor("#dc3545"),
            "secondary": colors.HexColor("#6c757d"),
            "success": colors.HexColor("#28a745"),
            "warning": colors.HexColor("#ffc107"),
            "info": colors.HexColor("#17a2b8"),
        }

        # Style definitions
        self.styles = getSampleStyleSheet()
        self._setup_custom_styles()

        # Prompt cache to avoid redundant API calls
        self._prompt_cache: Dict[str, str] = {}

    def _setup_custom_styles(self) -> None:
        """Setup custom paragraph styles for the report."""
        # Title style
        self.styles.add(
            ParagraphStyle(
                "CustomTitle",
                parent=self.styles["Heading1"],
                fontSize=20,
                textColor=self.colors["primary"],
                spaceAfter=30,
                alignment=1,
                fontName="Helvetica-Bold",
            )
        )

        # Section heading
        self.styles.add(
            ParagraphStyle(
                "SectionHeading",
                parent=self.styles["Heading2"],
                fontSize=14,
                textColor=self.colors["secondary"],
                spaceAfter=12,
                spaceBefore=20,
                fontName="Helvetica-Bold",
                leading=18,
            )
        )

        # Subheading
        self.styles.add(
            ParagraphStyle(
                "SubHeading",
                parent=self.styles["Heading3"],
                fontSize=12,
                textColor=self.colors["secondary"],
                spaceAfter=8,
                spaceBefore=15,
                fontName="Helvetica-Bold",
            )
        )

        # Summary tile style (for executive summary cards)
        self.styles.add(
            ParagraphStyle(
                "SummaryTile",
                parent=self.styles["Normal"],
                fontSize=10,
                textColor=colors.black,
                alignment=1,
                spaceBefore=4,
                spaceAfter=4,
            )
        )
        self.styles.add(
            ParagraphStyle(
                "SummaryValue",
                parent=self.styles["Normal"],
                fontSize=16,
                textColor=self.colors["primary"],
                fontName="Helvetica-Bold",
                alignment=1,
            )
        )
        self.styles.add(
            ParagraphStyle(
                "SummaryLabel",
                parent=self.styles["Normal"],
                fontSize=9,
                textColor=self.colors["secondary"],
                alignment=1,
            )
        )

        # Risk level styles
        self.styles.add(
            ParagraphStyle(
                "RiskCritical",
                parent=self.styles["Normal"],
                textColor=self.colors["critical"],
                fontSize=11,
                fontName="Helvetica-Bold",
            )
        )
        self.styles.add(
            ParagraphStyle(
                "RiskHigh",
                parent=self.styles["Normal"],
                textColor=self.colors["high"],
                fontSize=11,
                fontName="Helvetica-Bold",
            )
        )
        self.styles.add(
            ParagraphStyle(
                "RiskMedium",
                parent=self.styles["Normal"],
                textColor=self.colors["medium"],
                fontSize=11,
                fontName="Helvetica-Bold",
            )
        )
        self.styles.add(
            ParagraphStyle(
                "RiskLow",
                parent=self.styles["Normal"],
                textColor=self.colors["low"],
                fontSize=11,
                fontName="Helvetica-Bold",
            )
        )

        # Recommendation style
        self.styles.add(
            ParagraphStyle(
                "Recommendation",
                parent=self.styles["Normal"],
                textColor=self.colors["success"],
                fontSize=10,
                leftIndent=20,
                spaceBefore=6,
                leading=14,
            )
        )

        # SHAP value style
        self.styles.add(
            ParagraphStyle(
                "SHAPPositive",
                parent=self.styles["Normal"],
                textColor=self.colors["success"],
                fontSize=10,
                fontName="Helvetica",
            )
        )
        self.styles.add(
            ParagraphStyle(
                "SHAPNegative",
                parent=self.styles["Normal"],
                textColor=self.colors["critical"],
                fontSize=10,
                fontName="Helvetica",
            )
        )

        # Explanation detail style
        self.styles.add(
            ParagraphStyle(
                "ExplanationDetail",
                parent=self.styles["Normal"],
                fontSize=10,
                textColor=colors.black,
                leading=14,
                leftIndent=20,
            )
        )

        # Feature contribution style
        self.styles.add(
            ParagraphStyle(
                "FeatureContribution",
                parent=self.styles["Normal"],
                fontSize=9,
                textColor=colors.black,
                leading=12,
            )
        )
        self.styles.add(
            ParagraphStyle(
                "FeaturePositive",
                parent=self.styles["Normal"],
                fontSize=9,
                textColor=self.colors["success"],
                fontName="Helvetica-Bold",
            )
        )
        self.styles.add(
            ParagraphStyle(
                "FeatureNegative",
                parent=self.styles["Normal"],
                fontSize=9,
                textColor=self.colors["critical"],
                fontName="Helvetica-Bold",
            )
        )

    def _call_kimi_api(
        self,
        prompt: str,
        max_tokens: int = 2048,
        temperature: float = 0.7
    ) -> Optional[str]:
        """
        Call Kimi AI API with retry logic and rate limiting.

        Args:
            prompt: The prompt to send
            max_tokens: Maximum tokens in response
            temperature: Sampling temperature

        Returns:
            Generated explanation text or None if failed
        """
        if self.use_mock:
            self.logger.debug("Using mock response for Kimi AI")
            return self._mock_kimi_response(prompt)

        if not self.api_key:
            self.logger.warning("Kimi AI API key not configured")
            return None

        # Rate limiting
        self.rate_limiter.wait_if_needed()

        payload = {
            "model": KIMI_MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": 1.0,
            "stream": False,
        }

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        try:
            response = requests.post(
                KIMI_API_URL,
                headers=headers,
                json=payload,
                timeout=120
            )

            if response.status_code == 200:
                result = response.json()
                self.rate_limiter.record_request()
                return result.get("choices", [{}])[0].get("message", {}).get("content", "")

            self.logger.error(f"Kimi API error: {response.status_code} - {response.text}")
            return None

        except requests.exceptions.Timeout:
            self.logger.error("Kimi API request timed out")
            raise
        except Exception as e:
            self.logger.error(f"Kimi API call failed: {e}")
            raise

    def _mock_kimi_response(self, prompt: str) -> str:
        """Generate a mock response for testing."""
        if "fraud" in prompt.lower() or "flagged" in prompt.lower():
            return """## Why This is Flagged as Fraud

This transaction has been flagged as potentially fraudulent based on several key indicators detected by the ML model.

### Key Indicators

1. **Amount Anomaly** - The transaction amount significantly deviates from the customer's typical spending pattern
2. **Unusual Timing** - Transaction occurred during atypical hours for this customer
3. **Location Risk** - Transaction originated from a high-risk geographic region

### Confidence Assessment

The model is highly confident (95%+) in this prediction based on multiple corroborating risk factors.

### Recommendations

1. Immediately review the transaction details
2. Contact the customer to verify authorization
3. Freeze the account pending investigation
4. Check for related suspicious transactions
"""
        return """## Analysis Summary

This transaction shows normal patterns with no significant red flags.

### Key Indicators

1. **Amount** - Within normal range for this customer
2. **Timing** - Consistent with typical transaction patterns
3. **Location** - Located in usual geographic area

### Confidence Assessment

The model is confident (90%+) this transaction is legitimate.

### Recommendations

No action required - transaction appears legitimate.
"""

    def generate_explanation(
        self,
        row_data: Dict[str, Any],
        fraud_score: float,
        feature_importance: Dict[str, float],
        shap_values: Optional[Dict[str, float]] = None,
        model_version: Optional[str] = None
    ) -> str:
        """
        Generate an AI explanation for why a row is flagged as fraud using Kimi AI.

        Args:
            row_data: The row data that was flagged
            fraud_score: The fraud probability score (0-1)
            feature_importance: Feature importance scores
            shap_values: SHAP values for explanation
            model_version: Version of the ML model used

        Returns:
            AI-generated explanation text
        """
        # Create cache key based on key features
        cache_key = f"{fraud_score:.2f}_{sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:5]}"
        if cache_key in self._prompt_cache:
            return self._prompt_cache[cache_key]

        # Build the explanation prompt
        prompt = self._build_explanation_prompt(
            row_data, fraud_score, feature_importance, shap_values, model_version
        )

        # Generate explanation
        explanation = self._call_kimi_api(prompt)

        # Cache the result
        if explanation:
            self._prompt_cache[cache_key] = explanation

        return explanation or self._default_explanation(row_data, fraud_score, feature_importance, model_version)

    def generate_batch_explanations(
        self,
        predictions: List[Dict[str, Any]],
        model_version: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Generate explanations for multiple predictions.

        Args:
            predictions: List of prediction results
            model_version: Version of the ML model used

        Returns:
            List of predictions with explanations added
        """
        results = []

        for pred in predictions:
            row_data = pred.get('row_data', {})
            fraud_score = pred.get('fraud_score', 0)
            feature_importance = pred.get('feature_importance', {})
            shap_values = pred.get('shap_values', {})

            explanation = self.generate_explanation(
                row_data=row_data,
                fraud_score=fraud_score,
                feature_importance=feature_importance,
                shap_values=shap_values,
                model_version=model_version
            )

            result = pred.copy()
            result['explanation'] = explanation
            results.append(result)

        return results

    def _build_explanation_prompt(
        self,
        row_data: Dict[str, Any],
        fraud_score: float,
        feature_importance: Dict[str, float],
        shap_values: Optional[Dict[str, float]],
        model_version: Optional[str]
    ) -> str:
        """Build the explanation prompt for Kimi AI."""

        # Get top contributing features
        sorted_features = sorted(
            feature_importance.items(),
            key=lambda x: x[1],
            reverse=True
        )[:5]

        # Format SHAP values if available
        shap_text = ""
        if shap_values:
            sorted_shap = sorted(
                shap_values.items(),
                key=lambda x: abs(x[1]),
                reverse=True
            )[:5]
            shap_text = "\nKey SHAP Values:\n"
            for feature, value in sorted_shap:
                direction = "increases" if value > 0 else "decreases"
                shap_text += f"- {feature}: {value:+.4f} ({direction} fraud risk)\n"

        prompt = f"""You are a fraud detection expert AI assistant. Analyze this fraud prediction and explain WHY this transaction is flagged as suspicious.

Transaction Data:
{self._format_row_data(row_data)}

Fraud Score: {fraud_score:.2%}
Risk Level: {"CRITICAL" if fraud_score >= 0.8 else "HIGH" if fraud_score >= 0.6 else "MEDIUM" if fraud_score >= 0.4 else "LOW"}
Model Version: {model_version or "Unknown"}

Most Important Features (by importance):
{self._format_feature_importance(sorted_features)}

{shap_text}

Please provide a clear, concise explanation in the following format:

## Why This is Flagged as Fraud

[Brief summary of the main red flags]

### Key Indicators

1. **[Indicator 1]** - [Explanation]
2. **[Indicator 2]** - [Explanation]
3. **[Indicator 3]** - [Explanation]

### Confidence Assessment

[Assessment of how confident the model is in this prediction]

### Recommendations

1. [Recommendation 1]
2. [Recommendation 2]
"""

        return prompt

    def _format_row_data(self, row_data: Dict[str, Any]) -> str:
        """Format row data for the prompt."""
        # Limit to 10 key fields to avoid token limits
        formatted = []
        for key, value in list(row_data.items())[:10]:
            if isinstance(value, float):
                value = f"{value:.2f}"
            formatted.append(f"- {key}: {value}")
        return "\n".join(formatted) if formatted else "No data available"

    def _format_feature_importance(self, features: List[tuple]) -> str:
        """Format feature importance for the prompt."""
        formatted = []
        for feature, importance in features:
            formatted.append(f"- {feature}: {importance:.4f}")
        return "\n".join(formatted) if features else "No feature importance available"

    def _default_explanation(
        self,
        row_data: Dict[str, Any],
        fraud_score: float,
        feature_importance: Dict[str, float],
        model_version: Optional[str]
    ) -> str:
        """Generate a default explanation if AI is unavailable."""
        sorted_features = sorted(
            feature_importance.items(),
            key=lambda x: x[1],
            reverse=True
        )[:3]

        features_text = "\n".join([f"- {f}: {v:.4f}" for f, v in sorted_features])
        model_info = f"Model: {model_version}" if model_version else "Model: Unknown"

        risk_level = "CRITICAL" if fraud_score >= 0.8 else "HIGH" if fraud_score >= 0.6 else "MEDIUM"

        return f"""## Why This is Flagged as Fraud

Based on the ML model analysis ({model_info}), this transaction has a {fraud_score:.2%} probability of being fraudulent.

### Risk Level: {risk_level}

### Key Contributing Features

{features_text}

### Confidence Assessment

The model's confidence in this prediction is {int(fraud_score * 100)}% for fraud detection.

### Recommendations

1. Review the transaction details for inconsistencies
2. Verify customer identity if this is unusual behavior
3. Check for related suspicious transactions

Note: For detailed explanation, ensure Kimi AI API key is configured.
"""

    def generate_report(
        self,
        analysis_result: Dict[str, Any],
        output_path: Optional[str] = None,
        include_explanations: bool = True,
        include_recommendations: bool = True
    ) -> Optional[str]:
        """
        Generate a comprehensive PDF fraud detection report.

        Args:
            analysis_result: The fraud analysis result dictionary
            output_path: Optional path for the PDF file
            include_explanations: Whether to include AI explanations
            include_recommendations: Whether to include recommendations

        Returns:
            Path to generated PDF file or None if generation failed
        """
        if not REPORTLAB_AVAILABLE:
            self.logger.error("reportlab is not installed. Cannot generate PDF.")
            return None

        try:
            # Generate default path if not provided
            if output_path is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                output_path = str(self.output_dir / f"kimi_fraud_report_{timestamp}.pdf")

            # Create PDF document
            doc = SimpleDocTemplate(
                output_path,
                pagesize=letter,
                rightMargin=0.5 * inch,
                leftMargin=0.5 * inch,
                topMargin=0.75 * inch,
                bottomMargin=0.75 * inch,
            )

            # Container for elements
            elements: List[Flowable] = []

            # ========== COVER PAGE ==========
            elements.append(Spacer(1, 1.5 * inch))
            elements.append(
                Paragraph("Fraud Detection Report", self.styles["CustomTitle"])
            )
            elements.append(Spacer(1, 10))

            # Report metadata
            dataset_name = analysis_result.get("dataset_name", "Unknown")
            analysis_id = analysis_result.get("analysis_id", "N/A")
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            metadata_data = [
                ["Dataset:", dataset_name],
                ["Analysis ID:", analysis_id],
                ["Generated:", timestamp],
                ["Model:", analysis_result.get("model_version", "N/A")],
            ]

            metadata_table = Table(metadata_data, colWidths=[100, 350])
            metadata_table.setStyle(
                TableStyle(
                    [
                        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                        ("FONTSIZE", (0, 0), (-1, -1), 11),
                        ("PADDING", (0, 0), (-1, -1), 5),
                    ]
                )
            )
            elements.append(metadata_table)
            elements.append(Spacer(1, 30))

            # Add cover page graphic
            elements.append(
                Drawing(400, 10).add(Line(0, 0, 400, 0, strokeWidth=2, strokeColor=self.colors["primary"]))
            )
            elements.append(PageBreak())

            # ========== EXECUTIVE SUMMARY ==========
            elements.append(Paragraph("Executive Summary", self.styles["SectionHeading"]))
            elements.extend(self._create_summary_metrics(analysis_result))

            # ========== RISK BREAKDOWN ==========
            predictions = analysis_result.get("predictions", [])
            elements.extend(self._create_risk_breakdown(predictions))

            # ========== FRAUDULENT TRANSACTIONS ==========
            elements.extend(self._create_fraudulent_transactions_table(predictions))

            # ========== FEATURE IMPORTANCE ==========
            feature_importance = analysis_result.get("feature_importance", {})
            if feature_importance:
                elements.extend(self._create_feature_importance_section(feature_importance))

            # ========== DETAILED ANALYSIS WITH AI EXPLANATIONS ==========
            if include_explanations and predictions:
                elements.append(PageBreak())
                elements.append(
                    Paragraph("Detailed Transaction Analysis", self.styles["SectionHeading"])
                )
                elements.append(Spacer(1, 10))

                # Process top flagged transactions
                sorted_predictions = sorted(
                    predictions, key=lambda x: x.get("fraud_score", 0), reverse=True
                )[:10]

                for i, pred in enumerate(sorted_predictions, 1):
                    # Transaction details
                    elements.append(
                        Paragraph(
                            f"<b>Analysis #{i}: Row {pred.get('row_id', 'N/A')}</b>",
                            self.styles["SubHeading"],
                        )
                    )
                    elements.append(Spacer(1, 8))

                    row_data = pred.get("row_data", {})
                    fraud_score = pred.get("fraud_score", 0)
                    risk_level = pred.get("risk_level", "unknown")

                    elements.extend(
                        self._create_transaction_details(row_data, fraud_score, risk_level)
                    )

                    explanation = pred.get("explanation")
                    shap_values = pred.get("shap_values", {})
                    feature_importance = pred.get("feature_importance", {})

                    if explanation:
                        elements.extend(
                            self._create_explanation_section(explanation, shap_values, feature_importance, fraud_score)
                        )
                    else:
                        elements.append(Spacer(1, 10))

            # ========== MODEL PERFORMANCE METRICS ==========
            elements.append(PageBreak())
            elements.append(Paragraph("Model Performance Metrics", self.styles["SectionHeading"]))
            elements.append(Spacer(1, 10))

            summary_metrics = analysis_result.get("summary_metrics", {})
            if summary_metrics:
                elements.extend(self._create_model_metrics_table(summary_metrics))
            else:
                elements.append(
                    Paragraph("Model performance metrics not available.", self.styles["Normal"])
                )

            # ========== RECOMMENDATIONS ==========
            if include_recommendations:
                elements.append(PageBreak())
                elements.append(Paragraph("Recommendations", self.styles["SectionHeading"]))
                elements.append(Spacer(1, 10))

                elements.extend(self._create_recommendations(predictions))

            # ========== FOOTER ==========
            elements.append(PageBreak())
            elements.append(
                Paragraph(
                    "<br/><br/><br/><br/>"
                    "Kimi AI - OmniGuard Fraud Detection System<br/>"
                    "Automated Report Generation<br/>"
                    f"Report ID: {analysis_id}<br/>"
                    f"Generated: {timestamp}",
                    ParagraphStyle(
                        "Footer",
                        parent=self.styles["Normal"],
                        alignment=1,
                        textColor=self.colors["secondary"],
                        fontSize=9,
                    ),
                )
            )

            # Build PDF
            doc.build(elements)

            self.logger.info(f"Kimi PDF report generated: {output_path}")
            return output_path

        except Exception as e:
            self.logger.error(f"Failed to generate PDF report: {e}")
            import traceback
            self.logger.debug(traceback.format_exc())
            return None

    def _create_summary_metrics(self, result: Dict[str, Any]) -> List[Flowable]:
        """Create summary metrics section with overall findings."""
        elements = []

        total_records = result.get("total_records", 0)
        fraud_count = result.get("fraud_count", 0)
        fraud_rate = result.get("fraud_rate", 0)
        analysis_time = result.get("analysis_time_seconds", 0)
        fraud_rate_str = f"{fraud_rate:.2%}"

        # Determine risk level color based on fraud rate
        if fraud_rate >= 0.1:
            risk_color = self.colors["critical"]
            risk_level = "CRITICAL"
        elif fraud_rate >= 0.05:
            risk_color = self.colors["high"]
            risk_level = "HIGH"
        elif fraud_rate >= 0.02:
            risk_color = self.colors["medium"]
            risk_level = "MEDIUM"
        else:
            risk_color = self.colors["low"]
            risk_level = "LOW"

        # Create a visual summary card with 4 metrics
        summary_data = [
            [
                f"<b><font color='white'>Total Records</font></b><br/><font color='white' size='12'>{total_records:,}</font>",
                f"<b><font color='white'>Fraud Detected</font></b><br/><font color='{risk_color}' size='12'>{fraud_count:,}</font>",
                f"<b><font color='white'>Fraud Rate</font></b><br/><font color='{risk_color}' size='14'>{fraud_rate_str}</font>",
                f"<b><font color='white'>Analysis Time</font></b><br/><font color='white' size='10'>{analysis_time:.2f}s</font>",
            ]
        ]

        summary_table = Table(summary_data, colWidths=[100, 100, 100, 80])
        summary_table.setStyle(
            TableStyle(
                [
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.white),
                    ("BACKGROUND", (0, 0), (-1, -1), self.colors["primary"]),
                    ("PADDING", (0, 0), (-1, -1), 8),
                    ("BOX", (0, 0), (-1, -1), 2, colors.white),
                ]
            )
        )
        elements.append(summary_table)
        elements.append(Spacer(1, 20))

        # Overall findings summary
        elements.append(Paragraph("<b>Overall Findings Summary</b>", self.styles["SubHeading"]))
        elements.append(Spacer(1, 8))

        # Determine findings based on analysis
        predictions = result.get("predictions", [])
        critical_count = sum(1 for p in predictions if p.get("risk_level") == "critical")
        high_count = sum(1 for p in predictions if p.get("risk_level") == "high")
        medium_count = sum(1 for p in predictions if p.get("risk_level") == "medium")
        low_count = sum(1 for p in predictions if p.get("risk_level") == "low")

        # Build summary text
        summary_text = f"""
This fraud detection analysis processed <b>{total_records:,} transactions</b> and identified <b>{fraud_count:,} fraudulent cases</b> ({fraud_rate_str} fraud rate). The overall risk assessment is: <font color='{risk_color.hexval()}'>{risk_level}</font>.

<font color='{risk_color.hexval()}'>
<font size='11'><b>CRITICAL ({critical_count})</b></font>: Immediate action required for {critical_count} transactions with >80% fraud probability.
<font size='11'><b>HIGH ({high_count})</b></font>: Priority review for {high_count} transactions with 60-80% fraud probability.
<font size='11'><b>MEDIUM ({medium_count})</b></font>: Routine review for {medium_count} transactions with 40-60% fraud probability.
<font size='11'><b>LOW ({low_count})</b></font>: Monitor {low_count} transactions with <40% fraud probability.
</font>
"""
        elements.append(Paragraph(summary_text, self.styles["Normal"]))
        elements.append(Spacer(1, 20))

        # Add fraud distribution chart (text-based visualization)
        elements.append(Paragraph("<b>Fraud Distribution by Risk Level</b>", self.styles["SubHeading"]))
        elements.append(Spacer(1, 8))

        # Create a visual bar chart using text and colored cells
        max_count = max(risk_counts.values()) if (risk_counts := {"critical": critical_count, "high": high_count, "medium": medium_count, "low": low_count}) else 1

        bar_chart = Table(
            [
                [
                    Paragraph("<b>Risk Level</b>", self.styles["SummaryLabel"]),
                    Paragraph("<b>Count</b>", self.styles["SummaryLabel"]),
                    Paragraph("<b>Distribution</b>", self.styles["SummaryLabel"]),
                ],
                [
                    Paragraph("<font color='{}'>CRITICAL</font>".format(self.colors['critical'].hexval()), self.styles["Normal"]),
                    Paragraph(str(critical_count), self.styles["Normal"]),
                    self._create_bar(critical_count, max_count, self.colors['critical']),
                ],
                [
                    Paragraph("<font color='{}'>HIGH</font>".format(self.colors['high'].hexval()), self.styles["Normal"]),
                    Paragraph(str(high_count), self.styles["Normal"]),
                    self._create_bar(high_count, max_count, self.colors['high']),
                ],
                [
                    Paragraph("<font color='{}'>MEDIUM</font>".format(self.colors['medium'].hexval()), self.styles["Normal"]),
                    Paragraph(str(medium_count), self.styles["Normal"]),
                    self._create_bar(medium_count, max_count, self.colors['medium']),
                ],
                [
                    Paragraph("<font color='{}'>LOW</font>".format(self.colors['low'].hexval()), self.styles["Normal"]),
                    Paragraph(str(low_count), self.styles["Normal"]),
                    self._create_bar(low_count, max_count, self.colors['low']),
                ],
            ],
            colWidths=[80, 50, 200]
        )

        bar_chart.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), self.colors["secondary"]),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, 0), 10),
                    ("BOTTOMPADDING", (0, 0), (-1, 0), 8),
                    ("GRID", (0, 0), (-1, -1), 0.5, self.colors["secondary"]),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.lightgrey]),
                    ("ALIGN", (1, 1), (1, -1), "CENTER"),
                    ("ALIGN", (2, 1), (2, -1), "LEFT"),
                ]
            )
        )
        elements.append(bar_chart)
        elements.append(Spacer(1, 20))

        return elements

    def _create_bar(self, value: int, max_value: int, color: colors.Color) -> Flowable:
        """Create a horizontal bar for distribution visualization."""
        if max_value == 0:
            max_value = 1

        bar_width = 200
        filled_width = int((value / max_value) * bar_width)

        # Create a simple bar using Drawing
        drawing = Drawing(bar_width, 20)
        drawing.add(Rect(0, 0, bar_width, 20, fillColor=colors.whitesmoke, strokeColor=colors.grey))
        drawing.add(Rect(0, 0, filled_width, 20, fillColor=color, strokeColor=color))
        drawing.add(Line(0, 0, bar_width, 0, strokeWidth=0.5, strokeColor=colors.black))
        drawing.add(Line(bar_width, 0, bar_width, 20, strokeWidth=0.5, strokeColor=colors.black))
        drawing.add(Line(0, 0, 0, 20, strokeWidth=0.5, strokeColor=colors.black))
        drawing.add(Line(0, 20, bar_width, 20, strokeWidth=0.5, strokeColor=colors.black))

        return drawing

    def _create_risk_breakdown(self, predictions: List[Dict[str, Any]]) -> List[Flowable]:
        """Create risk level breakdown section."""
        elements = []

        # Count by risk level
        risk_counts = {"critical": 0, "high": 0, "medium": 0, "low": 0}
        for pred in predictions:
            risk = pred.get("risk_level", "low")
            if risk in risk_counts:
                risk_counts[risk] += 1

        # Risk breakdown table
        risk_data = [
            ["Risk Level", "Count", "Percentage", "Action Required"],
        ]

        total = len(predictions) if predictions else 1
        for level in ["critical", "high", "medium", "low"]:
            count = risk_counts[level]
            percentage = (count / total * 100) if total > 0 else 0
            action = {
                "critical": "Immediate action required",
                "high": "Review within 24 hours",
                "medium": "Routine review",
                "low": "Monitor",
            }[level]

            level_label = level.upper()
            if level == "critical":
                level_label = f"<font color='{self.colors['critical']}'>CRITICAL</font>"
            elif level == "high":
                level_label = f"<font color='{self.colors['high']}'>HIGH</font>"
            elif level == "medium":
                level_label = f"<font color='{self.colors['medium']}'>MEDIUM</font>"
            else:
                level_label = f"<font color='{self.colors['low']}'>LOW</font>"

            risk_data.append(
                [
                    level_label,
                    str(count),
                    f"{percentage:.1f}%",
                    action,
                ]
            )

        risk_table = Table(risk_data, colWidths=[100, 60, 80, 80])
        risk_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), self.colors["secondary"]),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, 0), 11),
                    ("BOTTOMPADDING", (0, 0), (-1, 0), 10),
                    ("GRID", (0, 0), (-1, -1), 0.5, self.colors["secondary"]),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.lightgrey]),
                ]
            )
        )
        elements.append(risk_table)
        elements.append(Spacer(1, 15))

        # Add visual bar chart
        elements.append(Paragraph("<b>Risk Distribution Chart</b>", self.styles["SubHeading"]))
        elements.append(Spacer(1, 8))

        max_count = max(risk_counts.values()) if risk_counts else 1

        for level in ["critical", "high", "medium", "low"]:
            count = risk_counts[level]
            percentage = (count / total * 100) if total > 0 else 0
            bar_width = int((count / max_count) * 100) if max_count > 0 else 0

            color = self.colors.get(level, self.colors["low"])
            bar = "[" + "=" * bar_width + " " * (100 - bar_width) + "]"

            elements.append(
                Paragraph(
                    f"<font color='{color.hexval()}'>{level.upper():10}</font> | {count:5} ({percentage:5.1f}%) | {bar}",
                    self.styles["Normal"],
                )
            )

        elements.append(Spacer(1, 20))

        return elements

    def _create_fraudulent_transactions_table(
        self, predictions: List[Dict[str, Any]]
    ) -> List[Flowable]:
        """Create detailed table of fraudulent transactions."""
        elements = []

        elements.append(Paragraph("<b>Fraudulent Transactions Summary</b>", self.styles["SectionHeading"]))
        elements.append(Spacer(1, 10))

        # Filter to fraudulent cases only
        fraud_predictions = [p for p in predictions if p.get("is_fraud", False)]

        if not fraud_predictions:
            elements.append(
                Paragraph("No fraudulent transactions detected.", self.styles["Normal"])
            )
            return elements

        # Sort by fraud score
        sorted_fraud = sorted(
            fraud_predictions, key=lambda x: x.get("fraud_score", 0), reverse=True
        )[:20]

        # Table header
        table_data = [
            [
                "Row ID",
                "Score",
                "Risk Level",
                "Confidence",
                "Key Indicators",
            ]
        ]

        for pred in sorted_fraud:
            row_id = str(pred.get("row_id", "N/A"))
            score = f"{pred.get('fraud_score', 0):.2%}"
            risk = pred.get("risk_level", "unknown").upper()

            # Risk level with color
            if risk == "CRITICAL":
                risk = f"<font color='{self.colors['critical']}'>CRITICAL</font>"
            elif risk == "HIGH":
                risk = f"<font color='{self.colors['high']}'>HIGH</font>"
            elif risk == "MEDIUM":
                risk = f"<font color='{self.colors['medium']}'>MEDIUM</font>"
            else:
                risk = f"<font color='{self.colors['low']}'>LOW</font>"

            confidence = f"{pred.get('confidence', 0):.1%}"

            # Get top features from SHAP values if available
            top_features = "N/A"
            shap_values = pred.get("shap_values", {})
            if shap_values:
                sorted_shap = sorted(
                    shap_values.items(), key=lambda x: abs(x[1]), reverse=True
                )[:3]
                top_features = ", ".join([f[0] for f in sorted_shap])[:50]

            table_data.append([row_id, score, risk, confidence, top_features])

        fraud_table = Table(
            table_data, colWidths=[70, 80, 90, 80, 150]
        )
        fraud_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), self.colors["critical"]),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, 0), 11),
                    ("BOTTOMPADDING", (0, 0), (-1, 0), 10),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.lightgrey]),
                    ("PADDING", (0, 0), (-1, -1), 6),
                    ("ALIGN", (0, 0), (-1, 0), "CENTER"),
                    ("ALIGN", (1, 1), (1, -1), "CENTER"),
                    ("ALIGN", (3, 1), (3, -1), "CENTER"),
                ]
            )
        )
        elements.append(fraud_table)
        elements.append(Spacer(1, 20))

        return elements

    def _create_feature_importance_section(
        self, feature_importance: Dict[str, float]
    ) -> List[Flowable]:
        """Create feature importance contribution section."""
        elements = []

        if not feature_importance:
            elements.append(
                Paragraph(
                    "No feature importance data available for this model.",
                    self.styles["Normal"],
                )
            )
            return elements

        # Get top contributing features
        sorted_features = sorted(
            feature_importance.items(), key=lambda x: x[1], reverse=True
        )[:10]

        # Create a simple bar visualization using text
        elements.append(Paragraph("<b>Feature Importance Contribution</b>", self.styles["SubHeading"]))
        elements.append(Spacer(1, 10))

        max_importance = max(feature_importance.values()) if feature_importance else 1

        for feature, importance in sorted_features:
            bar_length = int((importance / max_importance) * 40)
            bar = "#" * bar_length

            elements.append(
                Paragraph(
                    f"{feature[:30]:<30} <font color='blue'>[{bar:<40}] {importance:.2%}</font>",
                    self.styles["Normal"],
                )
            )

        elements.append(Spacer(1, 15))

        return elements

    def _create_transaction_details(
        self, row_data: Dict[str, Any], fraud_score: float, risk_level: str
    ) -> List[Flowable]:
        """Create transaction details section for a flagged transaction."""
        elements = []

        # Header with risk level and score
        risk_color = self.colors.get(risk_level, self.colors["low"])
        elements.append(
            Paragraph(
                f"<b>Transaction Details</b> | "
                f"<font color='{risk_color}'>Score: {fraud_score:.2%}</font> | "
                f"<font color='{risk_color}'>Risk: {risk_level.upper()}</font>",
                self.styles["SubHeading"],
            )
        )
        elements.append(Spacer(1, 8))

        # Transaction data table
        if row_data:
            data = [["Field", "Value"]]
            for key, value in list(row_data.items())[:10]:
                # Format value for display
                if isinstance(value, float):
                    value = f"{value:.2f}"
                elif isinstance(value, int):
                    value = f"{value:,}"
                elif value is None:
                    value = "N/A"

                data.append([key, str(value)])

            table = Table(data, colWidths=[120, 250])
            table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), self.colors["secondary"]),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("FONTSIZE", (0, 0), (-1, 0), 10),
                        ("BOTTOMPADDING", (0, 0), (-1, 0), 8),
                        ("GRID", (0, 0), (-1, -1), 0.5, self.colors["secondary"]),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.lightgrey]),
                        ("PADDING", (0, 0), (-1, -1), 5),
                    ]
                )
            )
            elements.append(table)

        elements.append(Spacer(1, 20))

        return elements

    def _create_explanation_section(
        self, explanation: str, shap_values: Optional[Dict[str, float]] = None,
        feature_importance: Optional[Dict[str, float]] = None, fraud_score: float = 0.0
    ) -> List[Flowable]:
        """Create explanation section with AI-generated explanation, feature importance, and risk assessment."""
        elements = []

        # Determine risk level based on fraud score
        if fraud_score >= 0.8:
            risk_level = "CRITICAL"
            risk_color = self.colors["critical"]
        elif fraud_score >= 0.6:
            risk_level = "HIGH"
            risk_color = self.colors["high"]
        elif fraud_score >= 0.4:
            risk_level = "MEDIUM"
            risk_color = self.colors["medium"]
        else:
            risk_level = "LOW"
            risk_color = self.colors["low"]

        # Header with risk level
        elements.append(
            Paragraph(
                f"<b>Fraud Risk Assessment & Explanation</b> | "
                f"<font color='{risk_color}'>Risk Level: {risk_level}</font> | "
                f"<font color='{risk_color}'>Fraud Score: {fraud_score:.2%}</font>",
                self.styles["SubHeading"],
            )
        )
        elements.append(Spacer(1, 8))

        # AI Explanation
        elements.append(Paragraph("<b>AI-Generated Explanation</b>", self.styles["SubHeading"]))
        elements.append(Spacer(1, 8))

        # Clean and format explanation
        if explanation:
            # Remove markdown headers for PDF
            clean_explanation = explanation
            for header in ["## ", "# ", "#### "]:
                clean_explanation = clean_explanation.replace(header, "")
            clean_explanation = clean_explanation.replace("**", "")

            elements.append(Paragraph(clean_explanation, self.styles["Normal"]))
        else:
            elements.append(
                Paragraph(
                    "AI explanation not available. Ensure Kimi AI API key is configured for detailed explanations.",
                    self.styles["Normal"],
                )
            )

        elements.append(Spacer(1, 15))

        # Risk Level Assessment with Color Coding
        elements.append(Paragraph("<b>Risk Level Assessment</b>", self.styles["SubHeading"]))
        elements.append(Spacer(1, 8))

        risk_assessment_text = f"""
<font color='{risk_color.hexval()}'>
<font size='12'><b>ASSessment Summary:</b></font><br/>
This transaction has been flagged with a <b>{fraud_score:.2%} fraud probability</b> ({risk_level} risk level). The model's confidence in this assessment is based on multiple corroborating indicators.
</font>
"""
        elements.append(Paragraph(risk_assessment_text, self.styles["Normal"]))
        elements.append(Spacer(1, 10))

        # Feature Importance Contribution Section
        if feature_importance:
            elements.append(Paragraph("<b>Feature Importance Contribution</b>", self.styles["SubHeading"]))
            elements.append(Spacer(1, 8))

            sorted_features = sorted(
                feature_importance.items(), key=lambda x: x[1], reverse=True
            )[:8]

            max_importance = max(feature_importance.values()) if feature_importance else 1

            for feature, importance in sorted_features:
                bar_length = int((importance / max_importance) * 50)
                bar = "=" * bar_length

                # Determine if this feature increases or decreases risk
                contribution_color = self.colors["critical"] if importance > 0.3 else self.colors["high"] if importance > 0.2 else self.colors["medium"]

                elements.append(
                    Paragraph(
                        f"<b>{feature[:30]}</b><br/>"
                        f"<font color='{contribution_color.hexval()}'>[{bar:<50}] {importance:.2%} contribution</font>",
                        self.styles["FeatureContribution"],
                    )
                )
                elements.append(Spacer(1, 4))

            elements.append(Spacer(1, 10))

        # SHAP Values if available - Enhanced visualization
        if shap_values:
            elements.append(Paragraph("<b>Detailed Feature Impact (SHAP Analysis)</b>", self.styles["SubHeading"]))
            elements.append(Spacer(1, 8))

            sorted_features = sorted(
                shap_values.items(), key=lambda x: abs(x[1]), reverse=True
            )[:5]

            shap_data = [["Feature", "Impact", "Direction"]]
            for feature, value in sorted_features:
                direction = "Increases Risk" if value > 0 else "Decreases Risk"
                color = self.colors["success"] if value > 0 else self.colors["critical"]

                # Visual bar for SHAP value
                bar_width = min(abs(value) * 15, 30)
                bar = "[" + "=" * int(bar_width) + "]"
                if value > 0:
                    bar_text = f"+{value:.4f} {bar}"
                else:
                    bar_text = f"{value:.4f} {bar}"

                shap_data.append([
                    Paragraph(feature[:20], self.styles["Normal"]),
                    Paragraph(f"<font color='{color.hexval()}'>{bar_text}</font>", self.styles["Normal"]),
                    Paragraph(f"<font color='{color.hexval()}'>{direction}</font>", self.styles["Normal"]),
                ])

            shap_table = Table(shap_data, colWidths=[120, 120, 80])
            shap_table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), self.colors["secondary"]),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("FONTSIZE", (0, 0), (-1, 0), 10),
                        ("BOTTOMPADDING", (0, 0), (-1, 0), 8),
                        ("GRID", (0, 0), (-1, -1), 0.5, self.colors["secondary"]),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.lightgrey]),
                        ("ALIGN", (1, 0), (1, -1), "LEFT"),
                        ("ALIGN", (2, 0), (2, -1), "CENTER"),
                    ]
                )
            )
            elements.append(shap_table)

        elements.append(PageBreak())

        return elements

    def _create_shap_chart(
        self, shap_values: Dict[str, float], feature_name: str = "Top Features"
    ) -> Optional[Flowable]:
        """Create a horizontal bar chart for SHAP values."""
        if not shap_values:
            return None

        elements = []

        # Get top features by absolute SHAP value
        sorted_features = sorted(
            shap_values.items(), key=lambda x: abs(x[1]), reverse=True
        )[:5]

        if not sorted_features:
            return None

        # Create a simple text-based bar chart for readability
        chart_data = [
            ["Feature", "SHAP Value", "Impact"],
        ]

        for feature, value in sorted_features:
            impact = "Increases Fraud Risk" if value > 0 else "Decreases Fraud Risk"
            bar_width = min(abs(value) * 10, 30)

            bar = "[" + "=" * int(bar_width) + "]"
            if value > 0:
                bar += f" +{value:.4f}"
            else:
                bar = f"{value:.4f}" + bar

            feature_short = feature[:20] + "..." if len(feature) > 20 else feature
            chart_data.append(
                [
                    feature_short,
                    f"{value:.4f}",
                    impact,
                ]
            )

        chart_table = Table(chart_data, colWidths=[100, 80, 150])
        chart_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), self.colors["secondary"]),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, 0), 10),
                    ("BOTTOMPADDING", (0, 0), (-1, 0), 8),
                    ("GRID", (0, 0), (-1, -1), 0.5, self.colors["secondary"]),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.lightgrey]),
                    ("ALIGN", (1, 0), (1, -1), "CENTER"),
                ]
            )
        )
        elements.append(Paragraph(f"<b>{feature_name}</b>", self.styles["SubHeading"]))
        elements.append(chart_table)
        elements.append(Spacer(1, 15))

        return elements if elements else None

    def _create_model_metrics_table(self, metrics: Dict[str, Any]) -> List[Flowable]:
        """Create model performance metrics table."""
        elements = []

        if not metrics:
            elements.append(
                Paragraph("No model metrics available.", self.styles["Normal"])
            )
            return elements

        # Create metrics table
        metrics_data = [
            ["Metric", "Value"],
        ]

        for key, value in metrics.items():
            if isinstance(value, float):
                value_str = f"{value:.4f}"
            else:
                value_str = str(value)
            metrics_data.append([key.replace("_", " ").title(), value_str])

        metrics_table = Table(metrics_data, colWidths=[200, 100])
        metrics_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), self.colors["secondary"]),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, 0), 11),
                    ("BOTTOMPADDING", (0, 0), (-1, 0), 10),
                    ("GRID", (0, 0), (-1, -1), 1, self.colors["secondary"]),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.lightgrey]),
                ]
            )
        )
        elements.append(metrics_table)
        elements.append(Spacer(1, 20))

        return elements

    def _create_recommendations(self, predictions: List[Dict[str, Any]]) -> List[Flowable]:
        """Create recommendations section based on analysis."""
        elements = []

        # Count by risk level
        risk_counts = {"critical": 0, "high": 0, "medium": 0, "low": 0}
        for pred in predictions:
            risk = pred.get("risk_level", "low")
            if risk in risk_counts:
                risk_counts[risk] += 1

        fraud_rate = sum(1 for p in predictions if p.get("is_fraud", False)) / max(len(predictions), 1)

        elements.append(Paragraph("<b>Summary of Recommendations</b>", self.styles["SubHeading"]))
        elements.append(Spacer(1, 10))

        # Generate recommendations based on analysis
        recommendations = []

        if risk_counts["critical"] > 0:
            recommendations.append(
                f"<b>1. IMMEDIATE ACTION - {risk_counts['critical']} CRITICAL Cases:</b> "
                "All critical-risk transactions require immediate investigation and potential account freeze."
            )

        if risk_counts["high"] > 0:
            recommendations.append(
                f"<b>2. URGENT REVIEW - {risk_counts['high']} HIGH-Risk Cases:</b> "
                "Prioritize review of high-risk transactions within 24 hours."
            )

        if fraud_rate > 0.05:
            recommendations.append(
                "<b>3. HIGH FRAUD RATE DETECTED:</b> "
                "Fraud rate exceeds 5%. Consider tightening fraud detection rules and "
                "reviewing historical patterns for new fraud vectors."
            )
        elif fraud_rate > 0.02:
            recommendations.append(
                "<b>4. MODERATE FRAUD RATE:</b> "
                "Fraud rate is 2-5%. Continue monitoring and consider pattern analysis."
            )
        else:
            recommendations.append(
                "<b>5. LOW FRAUD RATE:</b> "
                "Fraud rate is below 2%. Current detection parameters are effective."
            )

        # Add general recommendations based on feature importance
        recommendations.append(
            "<b>6. GENERAL RECOMMENDATIONS:</b>"
        )
        recommendations.append(
            "<font color='green'>1.**Verify** all flagged transactions with customers</font>"
        )
        recommendations.append(
            "<font color='green'>2.**Update** fraud rules based on detected patterns</font>"
        )
        recommendations.append(
            "<font color='green'>3.**Monitor** accounts showing repeated suspicious behavior</font>"
        )
        recommendations.append(
            "<font color='green'>4.**Report** confirmed fraud to relevant authorities</font>"
        )

        for rec in recommendations:
            elements.append(Paragraph(rec, self.styles["Recommendation"]))
            elements.append(Spacer(1, 6))

        elements.append(Spacer(1, 20))

        return elements

    def clear_cache(self) -> None:
        """Clear the prompt cache."""
        self._prompt_cache.clear()


# Global instance for convenience
_kimi_reporter: Optional[KimiReportGenerator] = None


def get_kimi_reporter(use_mock: bool = False) -> KimiReportGenerator:
    """Get or create KimiReportGenerator instance.

    Args:
        use_mock: Use mock responses for testing (no API calls)
    """
    global _kimi_reporter
    if _kimi_reporter is None or use_mock:
        _kimi_reporter = KimiReportGenerator(use_mock=use_mock)
    return _kimi_reporter


def generate_kimi_report(
    analysis_result: Dict[str, Any],
    output_path: Optional[str] = None,
    include_explanations: bool = True,
    include_recommendations: bool = True,
    use_mock: bool = False
) -> Optional[str]:
    """
    Convenience function to generate a Kimi AI fraud detection PDF report.

    Args:
        analysis_result: The fraud analysis result dictionary
        output_path: Optional path for the PDF file
        include_explanations: Whether to include AI explanations
        include_recommendations: Whether to include recommendations
        use_mock: Use mock responses for testing (no API calls)

    Returns:
        Path to generated PDF file or None if generation failed
    """
    generator = get_kimi_reporter(use_mock=use_mock)
    return generator.generate_report(
        analysis_result=analysis_result,
        output_path=output_path,
        include_explanations=include_explanations,
        include_recommendations=include_recommendations,
    )


if __name__ == "__main__":
    # Test the Kimi Report Generator
    test_result = {
        "analysis_id": "TEST-001",
        "dataset_name": "test_transactions",
        "total_records": 1000,
        "fraud_count": 45,
        "fraud_rate": 0.045,
        "analysis_time_seconds": 2.5,
        "top_risk_rows": [123, 456, 789],
        "model_version": "XGBoost_v1.0",
        "models_used": ["XGBoost"],
        "feature_importance": {
            "amount": 0.35,
            "country": 0.25,
            "hour_of_day": 0.20,
            "merchant_risk_score": 0.10,
            "velocity_score": 0.10,
        },
        "predictions": [
            {
                "row_id": 123,
                "fraud_score": 0.95,
                "risk_level": "critical",
                "confidence": 0.92,
                "is_fraud": True,
                "row_data": {
                    "transaction_id": "TXN_00000123",
                    "amount": 9999.99,
                    "country": "RU",
                    "transaction_time": "2024-01-02 02:30:00",
                    "merchant_id": "MERCH_00005",
                    "customer_id": "CUST_00004",
                },
                "shap_values": {
                    "amount": 0.45,
                    "country_RU": 0.25,
                    "hour_of_day": -0.15,
                    "merchant_risk_score": 0.15,
                    "velocity_score": 0.10,
                },
            },
            {
                "row_id": 456,
                "fraud_score": 0.87,
                "risk_level": "high",
                "confidence": 0.85,
                "is_fraud": True,
                "row_data": {
                    "transaction_id": "TXN_00000456",
                    "amount": 5500.00,
                    "country": "NG",
                    "transaction_time": "2024-01-02 03:15:00",
                    "merchant_id": "MERCH_00012",
                    "customer_id": "CUST_00015",
                },
                "shap_values": {
                    "amount": 0.38,
                    "country_NG": 0.28,
                    "merchant_risk_score": 0.18,
                    "amount_std_score": 0.10,
                    "velocity_score": 0.06,
                },
            },
        ],
    }

    print("Testing Kimi Report Generator...")
    output = generate_kimi_report(test_result, use_mock=True)
    if output:
        print(f"PDF generated successfully: {output}")
        print(f"  File size: {Path(output).stat().st_size / 1024:.2f} KB")
    else:
        print("Failed to generate PDF")
