"""Core offline phishing URL detection and opt-in passive enrichment package.

Zero streamlit, pandas, or scikit-learn imports are permitted inside core/.
"""

from core.contracts import (
    EnrichmentResult,
    EnrichmentStatus,
    RiskIndicator,
    UrlDetectionResult,
    UrlInput,
    map_status_to_ui_state,
)
from core.detector import ModelCompatibilityError, UrlDetector
from core.enrichment import PassiveEnricher
from core.ngram import CharNgramScorer, NgramArtifactError

__all__ = [
    "CharNgramScorer",
    "EnrichmentResult",
    "EnrichmentStatus",
    "ModelCompatibilityError",
    "NgramArtifactError",
    "PassiveEnricher",
    "RiskIndicator",
    "UrlDetectionResult",
    "UrlInput",
    "UrlDetector",
    "map_status_to_ui_state",
]
