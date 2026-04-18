"""PDF Report Generation Service for Fraud Detection Explanations.

This module provides professional PDF report generation for fraud analysis results,
including detailed explanations using SHAP values and feature importance.
"""

import logging
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any

import numpy as np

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
        Image,
        Flowable,
    )
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch, cm
    from reportlab.graphics.shapes import Drawing, Rect, Line
    from reportlab.graphics.charts.barcharts import VerticalBarChart
    from reportlab.graphics.charts.piecharts import Pie
    from reportlab.graphics.charts.legends import Legend
    from reportlab.graphics.widgets.markers import makeMarker

    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False
    logging.warning("reportlab not installed. PDF reports will not be available.")

logger = logging.getLogger(__name__)


class FraudExplanationReport:
    """Generate comprehensive PDF fraud detection reports with AI explanations."""

    def __init__(self, output_dir: Optional[str] = None):
        """
        Initialize the PDF report generator.

        Args:
            output_dir: Directory to save generated PDFs (default: /tmp)
        """
        self.output_dir = Path(output_dir) if output_dir else Path("/tmp")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.logger = logging.getLogger(self.__class__.__name__)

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

        # SHAP value style
        self.styles.add(
            ParagraphStyle(
                "SHAPPositive",
                parent=self.styles["Normal"],
                textColor=self.colors["success"],
                fontSize=10,
            )
        )
        self.styles.add(
            ParagraphStyle(
                "SHAPNegative",
                parent=self.styles["Normal"],
                textColor=self.colors["critical"],
                fontSize=10,
            )
        )

        # Model info style
        self.styles.add(
            ParagraphStyle(
                "ModelInfo",
                parent=self.styles["Normal"],
                textColor=self.colors["info"],
                fontSize=10,
                fontName="Helvetica",
            )
        )

    def _create_summary_metrics(
        self, result: Dict[str, Any]
    ) -> List[Flowable]:
        """Create summary metrics section."""
        elements = []

        # Summary metrics table
        total_records = result.get("total_records", 0)
        fraud_count = result.get("fraud_count", 0)
        fraud_rate = result.get("fraud_rate", 0)
        analysis_time = result.get("analysis_time_seconds", 0)
        fraud_rate_str = f"{fraud_rate:.2%}"

        # Determine risk level color based on fraud rate
        if fraud_rate >= 0.1:
            risk_color = self.colors["critical"]
        elif fraud_rate >= 0.05:
            risk_color = self.colors["high"]
        elif fraud_rate >= 0.02:
            risk_color = self.colors["medium"]
        else:
            risk_color = self.colors["low"]

        summary_data = [
            [
                f"<b>Total Records</b><br/><font size='10'>{total_records:,}</font>",
                f"<b>Fraud Detected</b><br/><font color='{risk_color}' size='12'>{fraud_count:,}</font>",
                f"<b>Fraud Rate</b><br/><font color='{risk_color}' size='14'>{fraud_rate_str}</font>",
                f"<b>Analysis Time</b><br/><font size='10'>{analysis_time:.2f}s</font>",
            ]
        ]

        summary_table = Table(summary_data, colWidths=[120, 100, 100, 80])
        summary_table.setStyle(
            TableStyle(
                [
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("GRID", (0, 0), (-1, -1), 1, self.colors["secondary"]),
                    ("BACKGROUND", (0, 0), (-1, -1), self.colors["info"]),
                    ("TEXTCOLOR", (0, 0), (-1, -1), colors.white),
                    ("PADDING", (0, 0), (-1, -1), 8),
                ]
            )
        )
        elements.append(summary_table)
        elements.append(Spacer(1, 20))

        return elements

    def _create_risk_breakdown(
        self, predictions: List[Dict[str, Any]]
    ) -> List[Flowable]:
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

        risk_table = Table(risk_data, colWidths=[100, 60, 80, 180])
        risk_table.setStyle(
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
        elements.append(risk_table)
        elements.append(Spacer(1, 20))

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
            bar_width = min(abs(value) * 10, 30)  # Scale for display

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
                elif isinstance(value, (int, np.integer)):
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
        self, explanation: str, shap_values: Optional[Dict[str, float]] = None
    ) -> List[Flowable]:
        """Create explanation section with AI-generated explanation and SHAP values."""
        elements = []

        # AI Explanation
        elements.append(Paragraph("<b>AI-Generated Explanation</b>", self.styles["SubHeading"]))
        elements.append(Spacer(1, 8))

        # Clean and format explanation
        if explanation:
            # Extract key sections from explanation
            clean_explanation = self._parse_explanation(explanation)

            elements.append(Paragraph(clean_explanation, self.styles["Normal"]))
        else:
            elements.append(
                Paragraph(
                    "AI explanation not available. Ensure NVIDIA API key is configured for detailed explanations.",
                    self.styles["Normal"],
                )
            )

        elements.append(Spacer(1, 20))

        # SHAP Values if available
        if shap_values:
            shap_elements = self._create_shap_chart(
                shap_values, "Key SHAP Values (Feature Impact on Prediction)"
            )
            if shap_elements:
                elements.extend(shap_elements)

        elements.append(PageBreak())

        return elements

    def _parse_explanation(self, explanation: str) -> str:
        """
        Parse markdown explanation and format for PDF display.

        Extracts key indicators as bullet points and formats the explanation.

        Args:
            explanation: Raw markdown explanation text

        Returns:
            Formatted explanation string for PDF
        """
        import re

        # Clean up markdown headers
        clean_text = explanation

        # Convert ## headers to bold with appropriate spacing
        clean_text = re.sub(r'^## (.*$)', r'\n<b>\1</b>\n', clean_text, flags=re.MULTILINE)
        clean_text = re.sub(r'^# (.*$)', r'\n<b>\1</b>\n', clean_text, flags=re.MULTILINE)

        # Convert **bold** text
        clean_text = re.sub(r'\*\*(.*?)\*\*', r'<b>\1</b>', clean_text)

        # Convert numbered lists to HTML-style
        lines = clean_text.split('\n')
        result_lines = []
        in_list = False
        list_items = []

        for line in lines:
            stripped = line.strip()

            # Check for numbered list item (1., 2., etc.)
            num_match = re.match(r'^(\d+)\.\s+(.*)$', stripped)
            # Check for bullet point (- or *)
            bullet_match = re.match(r'^[-*]\s+(.*)$', stripped)

            if num_match:
                if not in_list:
                    in_list = True
                    list_items = []
                # Add number as bullet point for PDF
                list_items.append(f"<bullet>&bull;</bullet> {num_match.group(2)}")
            elif bullet_match:
                if not in_list:
                    in_list = True
                    list_items = []
                list_items.append(f"<bullet>&bull;</bullet> {bullet_match.group(1)}")
            else:
                if in_list:
                    # End of list - add to result
                    result_lines.append('<br/>'.join(list_items))
                    in_list = False
                    list_items = []
                result_lines.append(stripped)

        # Handle end of text with list
        if in_list:
            result_lines.append('<br/>'.join(list_items))

        clean_text = '\n'.join(result_lines)

        # Convert paragraphs (separated by blank lines)
        clean_text = clean_text.replace('\n\n', '</p><p>')

        # Wrap in paragraph tags
        clean_text = f"<p>{clean_text}</p>"

        # Clean up empty paragraph tags
        clean_text = re.sub(r'<p></p>', '', clean_text)

        return clean_text

    def _create_fraudulent_transactions_table(
        self, predictions: List[Dict[str, Any]]
    ) -> List[Flowable]:
        """Create detailed table of fraudulent transactions with explanations."""
        elements = []

        elements.append(Paragraph("<b>Detailed Fraud Analysis</b>", self.styles["SectionHeading"]))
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
        )[:20]  # Limit to top 20

        # Table header
        table_data = [
            [
                "Row ID",
                "Score",
                "Risk Level",
                "Confidence",
                "Top Features",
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

    def generate_report(
        self,
        analysis_result: Dict[str, Any],
        output_path: Optional[str] = None,
        include_explanations: bool = True,
    ) -> Optional[str]:
        """
        Generate a comprehensive PDF fraud detection report.

        Args:
            analysis_result: The fraud analysis result dictionary
            output_path: Optional path for the PDF file
            include_explanations: Whether to include AI explanations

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
                output_path = str(self.output_dir / f"fraud_report_{timestamp}.pdf")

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

            # Add cover page graphic (simple border)
            elements.append(
                Drawing(
                    400,
                    10,
                    [
                        Line(0, 0, 400, 0, strokeWidth=2, strokeColor=self.colors["primary"]),
                    ],
                )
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

            # ========== DETAILED ANALYSIS ==========
            if include_explanations:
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

                    if explanation:
                        elements.extend(
                            self._create_explanation_section(explanation, shap_values)
                        )
                    else:
                        elements.append(Spacer(1, 10))

            # ========== MODEL DETAILS ==========
            elements.append(PageBreak())
            elements.append(Paragraph("Model Information", self.styles["SectionHeading"]))
            elements.append(Spacer(1, 10))

            model_info = analysis_result.get("models_used", [])
            if model_info:
                for model in model_info:
                    elements.append(
                        Paragraph(
                            f"<b>Model:</b> {model}",
                            self.styles["ModelInfo"],
                        )
                    )

            elements.append(Spacer(1, 10))
            elements.append(
                Paragraph(
                    "Fraud scores were calculated using the trained ML model. "
                    "Features contributing to the prediction are shown with SHAP values.",
                    self.styles["Normal"],
                )
            )

            # ========== FOOTER ==========
            elements.append(PageBreak())
            elements.append(
                Paragraph(
                    "<br/><br/><br/><br/>"
                    "OmniGuard Fraud Detection System<br/>"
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

            self.logger.info(f"PDF report generated: {output_path}")
            return output_path

        except Exception as e:
            self.logger.error(f"Failed to generate PDF report: {e}")
            import traceback

            self.logger.debug(traceback.format_exc())
            return None


# Global instance for convenience
_pdf_generator: Optional[FraudExplanationReport] = None


def get_pdf_generator() -> FraudExplanationReport:
    """Get or create PDF generator instance."""
    global _pdf_generator
    if _pdf_generator is None:
        _pdf_generator = FraudExplanationReport()
    return _pdf_generator


def generate_fraud_report(
    analysis_result: Dict[str, Any],
    output_path: Optional[str] = None,
    include_explanations: bool = True,
) -> Optional[str]:
    """
    Convenience function to generate a fraud detection PDF report.

    Args:
        analysis_result: The fraud analysis result dictionary
        output_path: Optional path for the PDF file
        include_explanations: Whether to include AI explanations

    Returns:
        Path to generated PDF file or None if generation failed
    """
    generator = get_pdf_generator()
    return generator.generate_report(
        analysis_result=analysis_result,
        output_path=output_path,
        include_explanations=include_explanations,
    )


if __name__ == "__main__":
    # Test the PDF report generator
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
                "explanation": """
## Why This is Flagged as Fraud

Based on the ML model analysis, this transaction has a 95% probability of being fraudulent.

### Key Indicators

1. **Amount** - The transaction amount of $9,999.99 is unusually high and exceeds 99% of normal transactions
2. **Country** - Transaction originated from Russia (RU), a country with high fraud rates in our database
3. **Time** - Transaction occurred at 2:30 AM, outside normal business hours
4. **Velocity** - Multiple rapid transactions detected in the last hour

### Confidence Assessment

The model is 92% confident in this prediction based on multiple corroborating risk factors.

### Recommendations

1. Immediately review and verify the transaction
2. Contact the customer to confirm authorization
3. Freeze the account if fraud is confirmed
4. Check for related suspicious transactions
""",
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
                "explanation": """
## Why This is Flagged as Fraud

The transaction shows multiple red flags consistent with fraud patterns.

### Key Indicators

1. **Amount** - $5,500 transaction is 4x the customer's typical spending
2. **Country** - Nigeria (NG) has the highest fraud rate in our database
3. **Pattern** - First transaction from this customer, sudden high value

### Confidence Assessment

85% confidence based on country risk and amount anomaly.

### Recommendations

1. Verify customer identity and transaction authorization
2. Place hold on transaction pending verification
3. Monitor for additional transactions from this account
""",
            },
        ],
    }

    print("Testing PDF Report Generator...")
    output = generate_fraud_report(test_result)
    if output:
        print(f"PDF generated successfully: {output}")
        print(f"  File size: {Path(output).stat().st_size / 1024:.2f} KB")
    else:
        print("Failed to generate PDF")
