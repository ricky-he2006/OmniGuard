"""Email notification service for sending fraud detection reports."""

import logging
import os
import smtplib
import ssl
import tempfile
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.base import MIMEBase
from email import encoders
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any

from src.config import config

# Try to import reportlab for PDF generation
try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter, A4
    from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image, PageBreak
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.graphics.shapes import Drawing
    from reportlab.graphics.charts.piecharts import Pie
    from reportlab.graphics.charts.barcharts import VerticalBarChart
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False
    logging.warning("reportlab not installed. PDF reports will not be available.")

logger = logging.getLogger(__name__)


class EmailService:
    """Service for sending email notifications with fraud detection reports."""

    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)

        # Load configuration from environment variables
        self.smtp_server = os.environ.get('SMTP_SERVER', 'smtp.gmail.com')
        self.smtp_port = int(os.environ.get('SMTP_PORT', '587'))
        self.smtp_username = os.environ.get('SMTP_USERNAME', '')
        self.smtp_password = os.environ.get('SMTP_PASSWORD', '')
        self.sender_email = os.environ.get('SENDER_EMAIL', self.smtp_username)
        self.fraud_team_email = os.environ.get('FRAUD_TEAM_EMAIL', '')

        self.enabled = all([
            self.smtp_username,
            self.smtp_password,
            self.fraud_team_email
        ])

        if not self.enabled:
            self.logger.warning("Email service not fully configured. Set SMTP_USERNAME, SMTP_PASSWORD, and FRAUD_TEAM_EMAIL environment variables.")

    def _create_smtp_connection(self) -> smtplib.SMTP:
        """Create a secure SMTP connection."""
        context = ssl.create_default_context()
        server = smtplib.SMTP(self.smtp_server, self.smtp_port)
        server.starttls(context=context)
        server.login(self.smtp_username, self.smtp_password)
        return server

    def send_fraud_report(
        self,
        analysis_result: Dict[str, Any],
        attachment_path: Optional[str] = None,
        priority: str = "high"
    ) -> bool:
        """
        Send fraud detection report to the fraud team.

        Args:
            analysis_result: The fraud analysis result dictionary
            attachment_path: Optional path to a file attachment (CSV/PDF report)
            priority: Email priority (high/normal/low)

        Returns:
            True if email sent successfully, False otherwise
        """
        if not self.enabled:
            self.logger.warning("Email service not configured. Cannot send report.")
            return False

        try:
            msg = MIMEMultipart('mixed')
            msg['Subject'] = self._build_subject(analysis_result, priority)
            msg['From'] = self.sender_email
            msg['To'] = self.fraud_team_email
            msg['X-Priority'] = '1' if priority == 'high' else '3'

            # Create HTML body
            html_body = self._build_html_report(analysis_result)
            msg.attach(MIMEText(html_body, 'html'))

            # Add attachment if provided
            if attachment_path and Path(attachment_path).exists():
                self._attach_file(msg, attachment_path)

            # Send email
            with self._create_smtp_connection() as server:
                server.sendmail(
                    self.sender_email,
                    self.fraud_team_email,
                    msg.as_string()
                )

            self.logger.info(f"Fraud report sent to {self.fraud_team_email}")
            return True

        except Exception as e:
            self.logger.error(f"Failed to send email: {e}")
            return False

    def send_critical_alert(
        self,
        predictions: List[Dict[str, Any]],
        dataset_name: str
    ) -> bool:
        """
        Send immediate alert for critical fraud cases.

        Args:
            predictions: List of high-risk fraud predictions
            dataset_name: Name of the analyzed dataset

        Returns:
            True if email sent successfully, False otherwise
        """
        if not self.enabled:
            return False

        try:
            critical_count = len(predictions)

            msg = MIMEMultipart('mixed')
            msg['Subject'] = f"🚨 CRITICAL: {critical_count} High-Risk Fraud Cases Detected - {dataset_name}"
            msg['From'] = self.sender_email
            msg['To'] = self.fraud_team_email
            msg['X-Priority'] = '1'  # Highest priority

            html_body = self._build_critical_alert_html(predictions, dataset_name)
            msg.attach(MIMEText(html_body, 'html'))

            with self._create_smtp_connection() as server:
                server.sendmail(
                    self.sender_email,
                    self.fraud_team_email,
                    msg.as_string()
                )

            self.logger.info(f"Critical alert sent for {critical_count} fraud cases")
            return True

        except Exception as e:
            self.logger.error(f"Failed to send critical alert: {e}")
            return False

    def _build_subject(self, result: Dict[str, Any], priority: str) -> str:
        """Build email subject line."""
        fraud_count = result.get('fraud_count', 0)
        fraud_rate = result.get('fraud_rate', 0)
        dataset_name = result.get('dataset_name', 'Unknown')

        priority_emoji = {
            'high': '🔴',
            'normal': '🟡',
            'low': '🟢'
        }.get(priority, '🟡')

        return f"{priority_emoji} Fraud Detection Report: {fraud_count} cases ({fraud_rate:.1%}) - {dataset_name}"

    def _format_explanation_for_html(self, explanation: str) -> str:
        """
        Convert markdown-style explanation to HTML.

        Args:
            explanation: Raw markdown explanation text

        Returns:
            HTML-formatted explanation
        """
        if not explanation:
            return "<p>No explanation available.</p>"

        import re

        # Convert markdown headers to HTML
        html = explanation

        # Convert ## headers to <h3>
        html = re.sub(r'^## (.*$)', r'<h3>\1</h3>', html, flags=re.MULTILINE)

        # Convert # headers to <h2>
        html = re.sub(r'^# (.*$)', r'<h2>\1</h2>', html, flags=re.MULTILINE)

        # Convert bold text
        html = re.sub(r'\*\*(.*?)\*\*', r'<strong>\1</strong>', html)

        # Convert numbered lists
        html = re.sub(r'^(\d+)\. (.*)$', r'<li>\2</li>', html, flags=re.MULTILINE)

        # Convert bullet points (- or *)
        html = re.sub(r'^[-*] (.*)$', r'<li>\1</li>', html, flags=re.MULTILINE)

        # Wrap consecutive <li> elements in <ul>
        lines = html.split('\n')
        result_lines = []
        in_list = False

        for line in lines:
            if line.strip().startswith('<li>'):
                if not in_list:
                    result_lines.append('<ul>')
                    in_list = True
                result_lines.append(line)
            else:
                if in_list:
                    result_lines.append('</ul>')
                    in_list = False
                result_lines.append(line)

        if in_list:
            result_lines.append('</ul>')

        html = '\n'.join(result_lines)

        # Convert paragraphs (lines separated by blank lines)
        html = html.replace('\n\n', '</p><p>')

        # Add paragraph tags around text
        html = re.sub(r'<li>(.*?)</li>', r'<li>\1</li>', html)

        # Clean up empty lines
        html = re.sub(r'<p></p>', '', html)

        return html

    def _build_html_report(self, result: Dict[str, Any]) -> str:
        """Build HTML report body."""
        fraud_count = result.get('fraud_count', 0)
        total_records = result.get('total_records', 0)
        fraud_rate = result.get('fraud_rate', 0)
        analysis_time = result.get('analysis_time_seconds', 0)
        dataset_name = result.get('dataset_name', 'Unknown')
        top_risk_rows = result.get('top_risk_rows', [])

        # Get predictions by risk level
        predictions = result.get('predictions', [])
        critical_count = sum(1 for p in predictions if p.get('risk_level') == 'critical')
        high_count = sum(1 for p in predictions if p.get('risk_level') == 'high')
        medium_count = sum(1 for p in predictions if p.get('risk_level') == 'medium')

        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; background-color: #f5f5f5; }}
                .container {{ background-color: white; padding: 30px; border-radius: 8px; max-width: 800px; margin: 0 auto; }}
                .header {{ border-bottom: 3px solid #dc3545; padding-bottom: 15px; margin-bottom: 25px; }}
                .header h1 {{ color: #dc3545; margin: 0; }}
                .summary {{ display: flex; gap: 20px; margin-bottom: 25px; flex-wrap: wrap; }}
                .metric-box {{ background-color: #f8f9fa; padding: 15px; border-radius: 6px; text-align: center; min-width: 120px; }}
                .metric-value {{ font-size: 28px; font-weight: bold; color: #dc3545; }}
                .metric-label {{ font-size: 12px; color: #6c757d; margin-top: 5px; }}
                .risk-section {{ margin: 20px 0; }}
                .risk-critical {{ background-color: #ffebee; border-left: 4px solid #dc3545; padding: 10px; margin: 5px 0; }}
                .risk-high {{ background-color: #fff3e0; border-left: 4px solid #fd7e14; padding: 10px; margin: 5px 0; }}
                .risk-medium {{ background-color: #fff8e1; border-left: 4px solid #ffc107; padding: 10px; margin: 5px 0; }}
                table {{ width: 100%; border-collapse: collapse; margin-top: 20px; }}
                th {{ background-color: #343a40; color: white; padding: 12px; text-align: left; }}
                td {{ padding: 10px; border-bottom: 1px solid #dee2e6; }}
                tr:hover {{ background-color: #f8f9fa; }}
                .footer {{ margin-top: 30px; padding-top: 20px; border-top: 1px solid #dee2e6; color: #6c757d; font-size: 12px; }}
                .explanation-section {{ background-color: #f8f9fa; border: 1px solid #dee2e6; border-radius: 6px; padding: 20px; margin: 20px 0; }}
                .explanation-title {{ font-weight: bold; color: #dc3545; margin-bottom: 10px; font-size: 16px; }}
                .explanation-content {{ font-size: 14px; line-height: 1.6; }}
                .explanation-content h3 {{ color: #333; margin: 12px 0 8px 0; }}
                .explanation-content li {{ margin: 6px 0; }}
                .risk-badge {{ display: inline-block; padding: 4px 10px; border-radius: 4px; color: white; font-weight: bold; }}
                .risk-critical {{ background-color: #dc3545; }}
                .risk-high {{ background-color: #fd7e14; }}
                .risk-medium {{ background-color: #ffc107; }}
                .risk-low {{ background-color: #28a745; }}
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <h1>Fraud Detection Report</h1>
                    <p>Dataset: <strong>{dataset_name}</strong> | Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
                </div>

                <div class="summary">
                    <div class="metric-box">
                        <div class="metric-value">{total_records:,}</div>
                        <div class="metric-label">Total Records</div>
                    </div>
                    <div class="metric-box">
                        <div class="metric-value" style="color: #dc3545;">{fraud_count:,}</div>
                        <div class="metric-label">Fraud Detected</div>
                    </div>
                    <div class="metric-box">
                        <div class="metric-value" style="color: {'#dc3545' if fraud_rate > 0.1 else '#fd7e14' if fraud_rate > 0.05 else '#28a745'};">{fraud_rate:.1%}</div>
                        <div class="metric-label">Fraud Rate</div>
                    </div>
                    <div class="metric-box">
                        <div class="metric-value">{analysis_time:.2f}s</div>
                        <div class="metric-label">Analysis Time</div>
                    </div>
                </div>

                <h3>🎯 Risk Level Breakdown</h3>
                <div class="risk-section">
                    <div class="risk-critical">
                        <strong>🔴 CRITICAL:</strong> {critical_count} cases requiring immediate attention
                    </div>
                    <div class="risk-high">
                        <strong>🟠 HIGH:</strong> {high_count} cases need review within 24 hours
                    </div>
                    <div class="risk-medium">
                        <strong>🟡 MEDIUM:</strong> {medium_count} cases for routine review
                    </div>
                </div>
        """

        # Add top risk transactions table if available
        if predictions:
            html += """
                <h3>Top Risk Transactions</h3>
                <table>
                    <thead>
                        <tr>
                            <th>Row ID</th>
                            <th>Risk Level</th>
                            <th>Fraud Score</th>
                            <th>Confidence</th>
                        </tr>
                    </thead>
                    <tbody>
            """

            # Sort by fraud score and take top 10
            sorted_preds = sorted(
                predictions,
                key=lambda x: x.get('fraud_score', 0),
                reverse=True
            )[:10]

            for pred in sorted_preds:
                row_id = pred.get('row_id', 'N/A')
                risk = pred.get('risk_level', 'unknown').upper()
                score = pred.get('fraud_score', 0)
                confidence = pred.get('confidence', 0)

                # Get risk badge class
                risk_class = {
                    'CRITICAL': 'risk-critical',
                    'HIGH': 'risk-high',
                    'MEDIUM': 'risk-medium',
                    'LOW': 'risk-low'
                }.get(risk, 'risk-low')

                html += f"""
                        <tr>
                            <td>{row_id}</td>
                            <td><span class="risk-badge {risk_class}">{risk}</span></td>
                            <td>{score:.2%}</td>
                            <td>{confidence:.1%}</td>
                        </tr>
                """

            html += """
                    </tbody>
                </table>
            """

        # Add AI Explanations section
        if predictions:
            html += """
                <h3>AI-Generated Fraud Explanations</h3>
            """

            # Process flagged transactions with explanations
            flagged_predictions = [p for p in predictions if p.get('is_fraud', False) and p.get('explanation')]

            if flagged_predictions:
                for i, pred in enumerate(flagged_predictions[:5], 1):
                    row_id = pred.get('row_id', 'N/A')
                    score = pred.get('fraud_score', 0)
                    confidence = pred.get('confidence', 0)
                    explanation = pred.get('explanation', '')

                    # Clean and format explanation for HTML
                    explanation_html = self._format_explanation_for_html(explanation)

                    html += f"""
                        <div class="explanation-section">
                            <div class="explanation-title">
                                <strong>Case #{i} - Row ID: {row_id}</strong>
                                <span style="margin-left: 15px; font-size: 14px;">
                                    Fraud Score: <strong>{score:.2%}</strong> |
                                    Confidence: <strong>{confidence:.1%}</strong>
                                </span>
                            </div>
                            <div class="explanation-content">
                                {explanation_html}
                            </div>
                        </div>
                    """
            else:
                html += """
                    <div class="explanation-section">
                        <div class="explanation-title">
                            No AI explanations available for flagged transactions.
                        </div>
                        <p style="color: #666; font-style: italic;">
                            AI explanations require NVIDIA API key configuration. The system is using default explanations based on model feature importance.
                        </p>
                    </div>
                """

        html += f"""
                <div class="footer">
                    <p><strong>OmniGuard Fraud Detection System</strong></p>
                    <p>This is an automated report. Please review flagged transactions promptly.</p>
                    <p>Analysis ID: {result.get('analysis_id', 'N/A')}</p>
                </div>
            </div>
        </body>
        </html>
        """

        return html

    def _build_critical_alert_html(self, predictions: List[Dict[str, Any]], dataset_name: str) -> str:
        """Build HTML for critical fraud alert."""
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; background-color: #ffebee; }}
                .container {{ background-color: white; padding: 30px; border-radius: 8px; max-width: 700px; margin: 0 auto; border: 3px solid #dc3545; }}
                .alert-header {{ background-color: #dc3545; color: white; padding: 20px; margin: -30px -30px 20px -30px; border-radius: 5px 5px 0 0; text-align: center; }}
                .alert-header h1 {{ margin: 0; font-size: 24px; }}
                .case-list {{ margin: 20px 0; }}
                .case-item {{ background-color: #ffebee; border-left: 4px solid #dc3545; padding: 15px; margin: 10px 0; border-radius: 4px; }}
                .action-required {{ background-color: #fff3e0; padding: 20px; border-radius: 6px; margin: 20px 0; text-align: center; }}
                .btn {{ display: inline-block; padding: 12px 24px; background-color: #dc3545; color: white; text-decoration: none; border-radius: 6px; margin-top: 10px; }}
            </style>
        </head>
        <body>
            <div class="container">
                <div class="alert-header">
                    <h1>🚨 CRITICAL FRAUD ALERT</h1>
                    <p>Immediate Action Required</p>
                </div>

                <h2>Summary</h2>
                <p><strong>{len(predictions)}</strong> critical-risk fraud cases have been detected in dataset <strong>{dataset_name}</strong>.</p>
                <p>These cases require <strong>immediate investigation</strong> and potential account freezing.</p>

                <div class="case-list">
                    <h3>Flagged Cases:</h3>
        """

        for i, pred in enumerate(predictions[:5], 1):
            score = pred.get('fraud_score', 0)
            row_id = pred.get('row_id', 'N/A')
            html += f"""
                    <div class="case-item">
                        <strong>Case #{i}</strong> - Row ID: {row_id}<br>
                        Fraud Probability: <strong>{score:.1%}</strong>
                    </div>
            """

        if len(predictions) > 5:
            html += f"""
                    <p style="text-align: center; color: #6c757d;">... and {len(predictions) - 5} more critical cases</p>
            """

        html += """
                </div>

                <div class="action-required">
                    <h3>Immediate Actions Required:</h3>
                    <ol style="text-align: left; display: inline-block;">
                        <li>Review and verify flagged transactions</li>
                        <li>Freeze suspicious accounts if confirmed</li>
                        <li>Contact customers for verification</li>
                        <li>Update fraud rules if patterns identified</li>
                    </ol>
                </div>

                <h3>AI-Generated Explanations</h3>
        """

        # Process critical transactions with explanations
        flagged_predictions = [p for p in predictions if p.get('explanation')]

        if flagged_predictions:
            for i, pred in enumerate(flagged_predictions[:3], 1):
                row_id = pred.get('row_id', 'N/A')
                score = pred.get('fraud_score', 0)
                explanation = pred.get('explanation', '')

                # Clean and format explanation for HTML
                explanation_html = self._format_explanation_for_html(explanation)

                html += f"""
                    <div class="explanation-section">
                        <div class="explanation-title">
                            <strong>Case #{i} - Row ID: {row_id}</strong>
                            <span style="margin-left: 15px; font-size: 14px;">
                                Fraud Score: <strong>{score:.2%}</strong>
                            </span>
                        </div>
                        <div class="explanation-content">
                            {explanation_html}
                        </div>
                    </div>
                """
        else:
            html += """
                <div class="explanation-section">
                    <div class="explanation-title">
                        No AI explanations available for critical cases.
                    </div>
                    <p style="color: #666; font-style: italic;">
                        AI explanations require NVIDIA API key configuration.
                    </p>
                </div>
            """

        html += """
            </div>
        </body>
        </html>
        """

        return html

    def _attach_file(self, msg: MIMEMultipart, filepath: str) -> None:
        """Attach a file to the email message."""
        try:
            with open(filepath, 'rb') as f:
                attachment = MIMEBase('application', 'octet-stream')
                attachment.set_payload(f.read())

            encoders.encode_base64(attachment)

            filename = Path(filepath).name
            attachment.add_header(
                'Content-Disposition',
                f'attachment; filename= {filename}'
            )

            msg.attach(attachment)
            self.logger.debug(f"Attached file: {filename}")

        except Exception as e:
            self.logger.error(f"Failed to attach file {filepath}: {e}")

    def test_connection(self) -> bool:
        """Test SMTP connection."""
        if not self.enabled:
            return False

        try:
            with self._create_smtp_connection() as server:
                self.logger.info("SMTP connection test successful")
                return True
        except Exception as e:
            self.logger.error(f"SMTP connection test failed: {e}")
            return False

    def generate_pdf_report(
        self,
        analysis_result: Dict[str, Any],
        output_path: Optional[str] = None
    ) -> Optional[str]:
        """
        Generate a PDF fraud detection report.

        Args:
            analysis_result: The fraud analysis result dictionary
            output_path: Optional path for the PDF file (auto-generated if not provided)

        Returns:
            Path to generated PDF file or None if generation failed
        """
        # Use the new pdf_report service
        try:
            from src.services.pdf_report import generate_fraud_report

            pdf_path = generate_fraud_report(
                analysis_result=analysis_result,
                output_path=output_path
            )

            if pdf_path:
                self.logger.info(f"PDF report generated: {pdf_path}")
            else:
                self.logger.warning("Failed to generate PDF report using pdf_report service")

            return pdf_path

        except ImportError:
            # Fallback to old implementation if pdf_report module is not available
            return self._generate_pdf_report_fallback(analysis_result, output_path)
        except Exception as e:
            self.logger.error(f"Failed to generate PDF report: {e}")
            return None

    def _generate_pdf_report_fallback(
        self,
        analysis_result: Dict[str, Any],
        output_path: Optional[str] = None
    ) -> Optional[str]:
        """
        Fallback PDF generation (used if reportlab is unavailable or pdf_report fails).
        """
        if not REPORTLAB_AVAILABLE:
            self.logger.warning("reportlab not installed. Cannot generate PDF report.")
            return None

        try:
            # Generate default path if not provided
            if output_path is None:
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                output_path = f"/tmp/fraud_report_{timestamp}.pdf"

            # Create PDF document
            doc = SimpleDocTemplate(
                output_path,
                pagesize=letter,
                rightMargin=72,
                leftMargin=72,
                topMargin=72,
                bottomMargin=18
            )

            # Container for elements
            elements = []

            # Styles
            styles = getSampleStyleSheet()
            title_style = ParagraphStyle(
                'CustomTitle',
                parent=styles['Heading1'],
                fontSize=24,
                textColor=colors.HexColor('#dc3545'),
                spaceAfter=30,
                alignment=1  # Center alignment
            )
            heading_style = ParagraphStyle(
                'CustomHeading',
                parent=styles['Heading2'],
                fontSize=16,
                textColor=colors.HexColor('#495057'),
                spaceAfter=12
            )
            normal_style = styles["Normal"]
            warning_style = ParagraphStyle(
                'Warning',
                parent=styles['Normal'],
                textColor=colors.HexColor('#dc3545'),
                fontSize=12
            )

            # Title
            elements.append(Paragraph("Fraud Detection Report", title_style))
            elements.append(Spacer(1, 12))

            # Report metadata
            dataset_name = analysis_result.get('dataset_name', 'Unknown')
            analysis_id = analysis_result.get('analysis_id', 'N/A')
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

            elements.append(Paragraph(f"<b>Dataset:</b> {dataset_name}", normal_style))
            elements.append(Paragraph(f"<b>Generated:</b> {timestamp}", normal_style))
            elements.append(Paragraph(f"<b>Analysis ID:</b> {analysis_id}", normal_style))
            elements.append(Spacer(1, 20))

            # Summary metrics
            elements.append(Paragraph("Summary Metrics", heading_style))

            total_records = analysis_result.get('total_records', 0)
            fraud_count = analysis_result.get('fraud_count', 0)
            fraud_rate = analysis_result.get('fraud_rate', 0)
            analysis_time = analysis_result.get('analysis_time_seconds', 0)

            # Create summary table
            summary_data = [
                ['Metric', 'Value'],
                ['Total Records', f"{total_records:,}"],
                ['Fraud Detected', f"{fraud_count:,}"],
                ['Fraud Rate', f"{fraud_rate:.1%}"],
                ['Analysis Time', f"{analysis_time:.2f}s"],
            ]

            summary_table = Table(summary_data, colWidths=[200, 200])
            summary_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#495057')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 14),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#f8f9fa')),
                ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#dee2e6')),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f8f9fa')]),
            ]))
            elements.append(summary_table)
            elements.append(Spacer(1, 20))

            # Risk breakdown
            elements.append(Paragraph("Risk Level Breakdown", heading_style))

            predictions = analysis_result.get('predictions', [])
            critical_count = sum(1 for p in predictions if p.get('risk_level') == 'critical')
            high_count = sum(1 for p in predictions if p.get('risk_level') == 'high')
            medium_count = sum(1 for p in predictions if p.get('risk_level') == 'medium')

            risk_data = [
                ['Risk Level', 'Count', 'Action Required'],
                ['CRITICAL', str(critical_count), 'Immediate attention'],
                ['HIGH', str(high_count), 'Review within 24 hours'],
                ['MEDIUM', str(medium_count), 'Routine review'],
            ]

            risk_table = Table(risk_data, colWidths=[120, 80, 200])
            risk_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#495057')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 12),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('BACKGROUND', (0, 1), (0, 1), colors.HexColor('#ffebee')),
                ('BACKGROUND', (0, 2), (0, 2), colors.HexColor('#fff3e0')),
                ('BACKGROUND', (0, 3), (0, 3), colors.HexColor('#fff8e1')),
                ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#dee2e6')),
            ]))
            elements.append(risk_table)
            elements.append(Spacer(1, 20))

            # Critical alert if needed
            if critical_count > 0:
                elements.append(Paragraph(
                    f"WARNING: {critical_count} CRITICAL risk cases detected requiring immediate attention!",
                    warning_style
                ))
                elements.append(Spacer(1, 12))

            # Top risk transactions
            if predictions:
                elements.append(PageBreak())
                elements.append(Paragraph("Top Risk Transactions", heading_style))
                elements.append(Spacer(1, 12))

                # Sort by fraud score
                sorted_preds = sorted(
                    predictions,
                    key=lambda x: x.get('fraud_score', 0),
                    reverse=True
                )[:10]

                # Table header
                transactions_data = [
                    ['Row ID', 'Risk Level', 'Fraud Score', 'Confidence', 'Status']
                ]

                for pred in sorted_preds:
                    row_id = str(pred.get('row_id', 'N/A'))
                    risk = pred.get('risk_level', 'unknown').upper()
                    score = f"{pred.get('fraud_score', 0):.1%}"
                    confidence = f"{pred.get('confidence', 0):.1%}"
                    status = 'FRAUD' if pred.get('is_fraud') else 'Legit'
                    transactions_data.append([row_id, risk, score, confidence, status])

                transactions_table = Table(transactions_data, colWidths=[80, 80, 90, 90, 100])
                transactions_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#343a40')),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 0), (-1, 0), 12),
                    ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                    ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#dee2e6')),
                    ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f8f9fa')]),
                ]))
                elements.append(transactions_table)
                elements.append(Spacer(1, 20))

                # AI Explanations
                elements.append(Paragraph("AI Explanations", heading_style))
                elements.append(Spacer(1, 12))

                for i, pred in enumerate(sorted_preds[:3], 1):
                    explanation = pred.get('explanation', '')
                    if explanation:
                        # Clean up markdown for PDF
                        explanation_clean = explanation.replace('**', '<b>').replace('**', '</b>')
                        explanation_clean = explanation_clean.replace('#', '').replace('•', '-')

                        elements.append(Paragraph(
                            f"Case {i} - Row {pred['row_id']} (Score: {pred['fraud_score']:.1%})",
                            styles['Heading4']
                        ))
                        elements.append(Paragraph(explanation_clean[:500], normal_style))
                        elements.append(Spacer(1, 12))

            # Footer
            elements.append(Spacer(1, 30))
            elements.append(Paragraph(
                "OmniGuard Fraud Detection System - Automated Report",
                ParagraphStyle('Footer', parent=styles['Normal'], textColor=colors.grey, alignment=1)
            ))
            elements.append(Paragraph(
                "Please review flagged transactions promptly.",
                ParagraphStyle('Footer2', parent=styles['Normal'], textColor=colors.grey, alignment=1)
            ))

            # Build PDF
            doc.build(elements)

            self.logger.info(f"PDF report generated: {output_path}")
            return output_path

        except Exception as e:
            self.logger.error(f"Failed to generate PDF report: {e}")
            return None

    def send_fraud_report_with_pdf(
        self,
        analysis_result: Dict[str, Any],
        priority: str = "high",
        include_pdf: bool = True
    ) -> bool:
        """
        Send fraud detection report with PDF attachment.

        Args:
            analysis_result: The fraud analysis result dictionary
            priority: Email priority (high/normal/low)
            include_pdf: Whether to generate and attach PDF report

        Returns:
            True if email sent successfully, False otherwise
        """
        if not self.enabled:
            self.logger.warning("Email service not configured. Cannot send report.")
            return False

        try:
            # Generate PDF report
            pdf_path = None
            if include_pdf and REPORTLAB_AVAILABLE:
                pdf_path = self.generate_pdf_report(analysis_result)

            # Send email with PDF attachment
            return self.send_fraud_report(
                analysis_result=analysis_result,
                attachment_path=pdf_path,
                priority=priority
            )

        except Exception as e:
            self.logger.error(f"Failed to send report with PDF: {e}")
            return False


# Global email service instance
email_service = EmailService()


if __name__ == "__main__":
    # Test the email service
    import os

    # Set test environment variables if not set
    if not os.environ.get('SMTP_USERNAME'):
        print("Set SMTP_USERNAME, SMTP_PASSWORD, and FRAUD_TEAM_EMAIL to test")
        exit(1)

    service = EmailService()

    # Test connection
    if service.test_connection():
        print("✓ SMTP connection successful")

        # Send test report
        test_result = {
            'analysis_id': 'TEST-001',
            'dataset_name': 'test_transactions',
            'total_records': 1000,
            'fraud_count': 45,
            'fraud_rate': 0.045,
            'analysis_time_seconds': 2.5,
            'top_risk_rows': [123, 456, 789],
            'predictions': [
                {
                    'row_id': 123,
                    'fraud_score': 0.95,
                    'risk_level': 'critical',
                    'confidence': 0.92,
                    'explanation': '## Why This is Flagged\n\n### Key Indicators\n1. **Amount** - Unusually high transaction\n2. **Location** - Suspicious country'
                },
                {
                    'row_id': 456,
                    'fraud_score': 0.87,
                    'risk_level': 'high',
                    'confidence': 0.85,
                    'explanation': 'Multiple rapid transactions detected'
                },
            ]
        }

        success = service.send_fraud_report(test_result, priority="high")
        if success:
            print("✓ Test report sent successfully")
        else:
            print("✗ Failed to send test report")
    else:
        print("✗ SMTP connection failed")
