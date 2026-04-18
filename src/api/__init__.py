"""API package for OmniGuard."""

# Import only what we need - avoid circular dependencies
# from src.services import FraudDetector
# from src.services.fraud_detector import FraudDetector

from src.api.fraud_endpoints import router as fraud_router

__all__ = ['fraud_router']
