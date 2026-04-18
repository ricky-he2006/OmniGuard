"""Tests for Kimi AI PDF report generator."""

import os
import sys
import tempfile
from pathlib import Path

import pytest

# Use the real reportlab if available for actual tests
# Otherwise use the mock
try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.platypus import SimpleDocTemplate, Table, Paragraph, Spacer, PageBreak, Flowable
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.graphics.shapes import Drawing, Line
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False

# Import kimi_reporter
sys.path.insert(0, '/home/rickyhe2006/Documents/codingProject/OmniGuard')

from src.services.kimi_reporter import (
    KimiReportGenerator,
    generate_kimi_report,
    get_kimi_reporter,
    RateLimiter,
)


class TestKimiReportGenerator:
    """Test cases for KimiReportGenerator."""

    @pytest.fixture
    def reporter(self, tmp_path):
        """Create a KimiReportGenerator instance."""
        return KimiReportGenerator(use_mock=True, output_dir=str(tmp_path))

    @pytest.fixture
    def sample_analysis_result(self):
        """Create a sample analysis result."""
        return {
            'analysis_id': 'TEST-001',
            'dataset_name': 'test_transactions',
            'total_records': 1000,
            'fraud_count': 45,
            'fraud_rate': 0.045,
            'analysis_time_seconds': 2.5,
            'top_risk_rows': [123, 456, 789],
            'model_version': 'XGBoost_v1.0',
            'models_used': ['XGBoost'],
            'feature_importance': {
                'amount': 0.35,
                'country': 0.25,
                'hour_of_day': 0.20,
                'merchant_risk_score': 0.10,
                'velocity_score': 0.10,
            },
            'predictions': [
                {
                    'row_id': 123,
                    'fraud_score': 0.95,
                    'risk_level': 'critical',
                    'confidence': 0.92,
                    'is_fraud': True,
                    'row_data': {
                        'transaction_id': 'TXN_00000123',
                        'amount': 9999.99,
                        'country': 'RU',
                        'transaction_time': '2024-01-02 02:30:00',
                        'merchant_id': 'MERCH_00005',
                        'customer_id': 'CUST_00004',
                    },
                    'shap_values': {
                        'amount': 0.45,
                        'country_RU': 0.25,
                        'hour_of_day': -0.15,
                        'merchant_risk_score': 0.15,
                        'velocity_score': 0.10,
                    },
                },
                {
                    'row_id': 456,
                    'fraud_score': 0.87,
                    'risk_level': 'high',
                    'confidence': 0.85,
                    'is_fraud': True,
                    'row_data': {
                        'transaction_id': 'TXN_00000456',
                        'amount': 5500.00,
                        'country': 'NG',
                        'transaction_time': '2024-01-02 03:15:00',
                        'merchant_id': 'MERCH_00012',
                        'customer_id': 'CUST_00015',
                    },
                    'shap_values': {
                        'amount': 0.38,
                        'country_NG': 0.28,
                        'merchant_risk_score': 0.18,
                        'amount_std_score': 0.10,
                        'velocity_score': 0.06,
                    },
                },
            ],
        }

    def test_instantiation(self, tmp_path):
        """Test KimiReportGenerator instantiation."""
        reporter = KimiReportGenerator(use_mock=True, output_dir=str(tmp_path))
        assert reporter is not None
        assert reporter.use_mock is True
        assert Path(reporter.output_dir).exists()
        assert reporter.api_key == ""
        assert reporter.use_mock is True

    def test_report_generation(self, reporter, sample_analysis_result, tmp_path):
        """Test PDF report generation."""
        if not REPORTLAB_AVAILABLE:
            pytest.skip("reportlab not installed")

        output_path = reporter.generate_report(
            sample_analysis_result,
            output_path=str(tmp_path / "test_report.pdf")
        )

        assert output_path is not None
        assert Path(output_path).exists()
        assert Path(output_path).suffix == '.pdf'

        # Verify PDF content
        with open(output_path, 'rb') as f:
            content = f.read()
            assert b'%PDF' in content

    def test_report_with_mock_explanations(self, reporter, sample_analysis_result, tmp_path):
        """Test that mock explanations are generated when AI is unavailable."""
        if not REPORTLAB_AVAILABLE:
            pytest.skip("reportlab not installed")

        output_path = reporter.generate_report(
            sample_analysis_result,
            output_path=str(tmp_path / "test_mock_report.pdf"),
            include_explanations=True
        )

        assert output_path is not None
        assert Path(output_path).exists()

    def test_report_without_explanations(self, reporter, sample_analysis_result, tmp_path):
        """Test report generation without explanations."""
        if not REPORTLAB_AVAILABLE:
            pytest.skip("reportlab not installed")

        output_path = reporter.generate_report(
            sample_analysis_result,
            output_path=str(tmp_path / "test_no_explanations.pdf"),
            include_explanations=False
        )

        assert output_path is not None
        assert Path(output_path).exists()

    def test_report_without_recommendations(self, reporter, sample_analysis_result, tmp_path):
        """Test report generation without recommendations."""
        if not REPORTLAB_AVAILABLE:
            pytest.skip("reportlab not installed")

        output_path = reporter.generate_report(
            sample_analysis_result,
            output_path=str(tmp_path / "test_no_recommendations.pdf"),
            include_recommendations=False
        )

        assert output_path is not None
        assert Path(output_path).exists()

    def test_explanation_generation(self, reporter):
        """Test AI explanation generation."""
        explanation = reporter.generate_explanation(
            row_data={'amount': 9999.99, 'country': 'RU'},
            fraud_score=0.95,
            feature_importance={'amount': 0.45, 'country': 0.25},
            model_version='XGBoost_v1.0'
        )

        assert explanation is not None
        # Check for expected sections in the explanation
        assert 'Why This is Flagged as Fraud' in explanation
        assert 'Key Indicators' in explanation
        assert 'Recommendations' in explanation

    def test_explanation_with_shap_values(self, reporter):
        """Test explanation generation with SHAP values."""
        explanation = reporter.generate_explanation(
            row_data={'amount': 9999.99, 'country': 'RU'},
            fraud_score=0.95,
            feature_importance={'amount': 0.45, 'country': 0.25},
            shap_values={'amount': 0.45, 'country_RU': 0.25},
            model_version='XGBoost_v1.0'
        )

        assert explanation is not None

    def test_batch_explanation_generation(self, reporter):
        """Test batch explanation generation."""
        predictions = [
            {
                'row_data': {'amount': 9999.99, 'country': 'RU'},
                'fraud_score': 0.95,
                'feature_importance': {'amount': 0.45, 'country': 0.25},
                'shap_values': {'amount': 0.45, 'country_RU': 0.25},
            },
            {
                'row_data': {'amount': 5500.00, 'country': 'NG'},
                'fraud_score': 0.87,
                'feature_importance': {'amount': 0.38, 'country': 0.28},
                'shap_values': {'amount': 0.38, 'country_NG': 0.28},
            },
        ]

        results = reporter.generate_batch_explanations(predictions)

        assert len(results) == 2
        assert all('explanation' in result for result in results)

    def test_convenience_function(self, sample_analysis_result, tmp_path):
        """Test the convenience generate_kimi_report function."""
        if not REPORTLAB_AVAILABLE:
            pytest.skip("reportlab not installed")

        output = generate_kimi_report(
            sample_analysis_result,
            output_path=str(tmp_path / "test_convenience.pdf"),
            use_mock=True
        )

        assert output is not None
        assert Path(output).exists()

    def test_rate_limiter(self, reporter):
        """Test rate limiter functionality."""
        rate_limiter = RateLimiter(max_requests=5, window_seconds=2)

        # Record requests
        for _ in range(5):
            rate_limiter.record_request()

        # Should not need to wait initially
        rate_limiter.wait_if_needed()

        # Record one more to exceed limit
        rate_limiter.record_request()

        # Should need to wait now
        rate_limiter.wait_if_needed()

    def test_cache_functionality(self, reporter):
        """Test explanation caching."""
        # First call
        explanation1 = reporter.generate_explanation(
            row_data={'amount': 9999.99, 'country': 'RU'},
            fraud_score=0.95,
            feature_importance={'amount': 0.45, 'country': 0.25}
        )

        # Second call with same data (should use cache)
        explanation2 = reporter.generate_explanation(
            row_data={'amount': 9999.99, 'country': 'RU'},
            fraud_score=0.95,
            feature_importance={'amount': 0.45, 'country': 0.25}
        )

        # Cached explanations should be identical
        assert explanation1 == explanation2

    def test_cache_clear(self, reporter):
        """Test cache clearing."""
        # Add some items to cache
        reporter._prompt_cache['test_key'] = 'test_value'
        assert len(reporter._prompt_cache) == 1

        # Clear cache
        reporter.clear_cache()
        assert len(reporter._prompt_cache) == 0

    def test_global_instance(self, reporter):
        """Test global instance creation."""
        reporter_instance = get_kimi_reporter(use_mock=True)
        assert reporter_instance is not None

    def test_report_output_paths(self, reporter, sample_analysis_result):
        """Test that report is saved to correct output path."""
        if not REPORTLAB_AVAILABLE:
            pytest.skip("reportlab not installed")

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = reporter.generate_report(
                sample_analysis_result,
                output_path=os.path.join(tmpdir, "custom_path.pdf")
            )

            assert output_path is not None
            assert os.path.exists(output_path)

    def test_empty_predictions(self, reporter, tmp_path):
        """Test report generation with no predictions."""
        if not REPORTLAB_AVAILABLE:
            pytest.skip("reportlab not installed")

        result = {
            'analysis_id': 'TEST-002',
            'dataset_name': 'test_transactions',
            'total_records': 1000,
            'fraud_count': 0,
            'fraud_rate': 0.0,
            'analysis_time_seconds': 2.5,
            'top_risk_rows': [],
            'model_version': 'XGBoost_v1.0',
            'models_used': ['XGBoost'],
            'feature_importance': {},
            'predictions': [],
        }

        output_path = reporter.generate_report(result, output_path=str(tmp_path / "empty_report.pdf"))

        assert output_path is not None
        assert Path(output_path).exists()

    def test_high_fraud_rate(self, reporter, tmp_path):
        """Test report generation with high fraud rate."""
        if not REPORTLAB_AVAILABLE:
            pytest.skip("reportlab not installed")

        result = {
            'analysis_id': 'TEST-003',
            'dataset_name': 'test_transactions',
            'total_records': 1000,
            'fraud_count': 200,  # 20% fraud rate
            'fraud_rate': 0.20,
            'analysis_time_seconds': 2.5,
            'top_risk_rows': list(range(200)),
            'model_version': 'XGBoost_v1.0',
            'models_used': ['XGBoost'],
            'feature_importance': {},
            'predictions': [
                {'row_id': i, 'fraud_score': 0.8, 'risk_level': 'critical', 'is_fraud': True}
                for i in range(200)
            ],
        }

        output_path = reporter.generate_report(result, output_path=str(tmp_path / "high_fraud_report.pdf"))

        assert output_path is not None
        assert Path(output_path).exists()
