"""AI Explanation Service using NVIDIA API for fraud detection explanations."""

import logging
import os
import time
from typing import Dict, List, Optional, Any

import requests
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from src.config import config
from src.utils.security import SecurityUtils

logger = logging.getLogger(__name__)

# NVIDIA API Configuration
NVIDIA_API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
NVIDIA_MODEL = "moonshotai/kimi-k2.5"

# Rate limiting: max 40 requests per minute
RATE_LIMIT_RPM = 40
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
            # Calculate how long to wait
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


class AIExplanationService:
    """Service for generating AI explanations for fraud detection using NVIDIA API."""

    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize the AI explanation service.

        Args:
            api_key: NVIDIA API key (uses environment variable if not provided)
        """
        # Priority: explicit api_key > environment variable > config
        self.api_key = api_key or os.environ.get("NVIDIA_API_KEY", "") or config.NVIDIA_API_KEY
        self.rate_limiter = RateLimiter()

        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "application/json",
        }

        self.logger = logging.getLogger(self.__class__.__name__)

        # Simple prompt cache to avoid redundant calls
        self._prompt_cache: Dict[str, str] = {}

    @retry(
        retry=retry_if_exception_type((requests.exceptions.RequestException, TimeoutError)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10)
    )
    def _call_nvidia_api(
        self,
        prompt: str,
        max_tokens: int = 2048,
        temperature: float = 0.7
    ) -> Optional[str]:
        """
        Call NVIDIA API with retry logic.

        Args:
            prompt: The prompt to send
            max_tokens: Maximum tokens in response
            temperature: Sampling temperature

        Returns:
            Generated explanation text or None if failed
        """
        if not self.api_key:
            self.logger.warning("NVIDIA API key not configured")
            return None

        # Rate limiting
        self.rate_limiter.wait_if_needed()

        payload = {
            "model": NVIDIA_MODEL,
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

        try:
            response = requests.post(
                NVIDIA_API_URL,
                headers=self.headers,
                json=payload,
                timeout=60
            )

            if response.status_code == 200:
                result = response.json()
                self.rate_limiter.record_request()
                return result.get("choices", [{}])[0].get("message", {}).get("content", "")

            self.logger.error(f"API error: {response.status_code} - {response.text}")
            return None

        except requests.exceptions.Timeout:
            self.logger.error("API request timed out")
            raise
        except Exception as e:
            self.logger.error(f"API call failed: {e}")
            raise

    def generate_explanation(
        self,
        row_data: Dict[str, Any],
        fraud_score: float,
        feature_importance: Dict[str, float],
        shap_values: Optional[Dict[str, float]] = None
    ) -> str:
        """
        Generate an AI explanation for why a row is flagged as fraud.

        Args:
            row_data: The row data that was flagged
            fraud_score: The fraud probability score (0-1)
            feature_importance: Feature importance scores
            shap_values: SHAP values for explanation

        Returns:
            AI-generated explanation text
        """
        # Create cache key based on key features
        cache_key = f"{fraud_score:.2f}_{sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:5]}"
        if cache_key in self._prompt_cache:
            return self._prompt_cache[cache_key]

        # Build the explanation prompt
        prompt = self._build_explanation_prompt(row_data, fraud_score, feature_importance, shap_values)

        # Generate explanation
        explanation = self._call_nvidia_api(prompt)

        # Cache the result
        if explanation:
            self._prompt_cache[cache_key] = explanation

        return explanation or self._default_explanation(row_data, fraud_score, feature_importance)

    def generate_batch_explanations(
        self,
        predictions: List[Dict[str, Any]],
        top_n: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Generate explanations for multiple predictions.

        Args:
            predictions: List of prediction results
            top_n: Number of top explanations to return

        Returns:
            List of predictions with explanations added
        """
        results = []

        # Sort by fraud score (descending)
        sorted_predictions = sorted(
            predictions,
            key=lambda x: x.get('fraud_score', 0),
            reverse=True
        )[:top_n]

        for pred in sorted_predictions:
            row_data = pred.get('row_data', {})
            fraud_score = pred.get('fraud_score', 0)
            feature_importance = pred.get('feature_importance', {})
            shap_values = pred.get('shap_values', {})

            explanation = self.generate_explanation(
                row_data=row_data,
                fraud_score=fraud_score,
                feature_importance=feature_importance,
                shap_values=shap_values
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
        shap_values: Optional[Dict[str, float]]
    ) -> str:
        """Build the explanation prompt for the AI."""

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
            formatted.append(f"- {key}: {value}")
        return "\n".join(formatted)

    def _format_feature_importance(self, features: List[tuple]) -> str:
        """Format feature importance for the prompt."""
        formatted = []
        for feature, importance in features:
            formatted.append(f"- {feature}: {importance:.4f}")
        return "\n".join(formatted)

    def _default_explanation(
        self,
        row_data: Dict[str, Any],
        fraud_score: float,
        feature_importance: Dict[str, float]
    ) -> str:
        """Generate a default explanation if AI is unavailable."""
        sorted_features = sorted(
            feature_importance.items(),
            key=lambda x: x[1],
            reverse=True
        )[:3]

        features_text = "\n".join([f"- {f}: {v:.4f}" for f, v in sorted_features])

        risk_level = "CRITICAL" if fraud_score >= 0.8 else "HIGH" if fraud_score >= 0.6 else "MEDIUM"

        return f"""## Why This is Flagged as Fraud

Based on the ML model analysis, this transaction has a {fraud_score:.2%} probability of being fraudulent.

### Risk Level: {risk_level}

### Key Contributing Features

{features_text}

### Recommended Actions

1. Review the transaction details for inconsistencies
2. Verify customer identity if this is unusual behavior
3. Check for related suspicious transactions

Note: For detailed explanation, ensure NVIDIA API key is configured.
"""

    def clear_cache(self) -> None:
        """Clear the prompt cache."""
        self._prompt_cache.clear()


if __name__ == "__main__":
    # Test the explanation service
    import os
    import json

    # Test data
    test_data = {
        "transaction_id": "TXN_00000005",
        "amount": 9999.99,
        "country": "RU",
        "transaction_time": "2024-01-02 02:30:00",
        "merchant_id": "MERCH_00005",
        "customer_id": "CUST_00004",
        "device_id": "DEV_m3n4o5p6",
    }

    feature_importance = {
        "amount": 0.35,
        "country": 0.25,
        "hour_of_day": 0.20,
        "merchant_risk_score": 0.10,
        "velocity_score": 0.10,
    }

    service = AIExplanationService()

    explanation = service.generate_explanation(
        row_data=test_data,
        fraud_score=0.92,
        feature_importance=feature_importance,
        shap_values={
            "amount": 0.45,
            "country_RU": 0.25,
            "hour_of_day": -0.15,
            "merchant_risk_score": 0.15,
            "velocity_score": 0.10,
        }
    )

    print("\n" + "=" * 60)
    print("AI FRAUD EXPLANATION")
    print("=" * 60)
    print(explanation)
    print("=" * 60)
