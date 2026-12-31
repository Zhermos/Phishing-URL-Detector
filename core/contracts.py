"""Typed domain contracts and canonical enrichment status mapping."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal

InputSource = Literal["user", "sample"]
Verdict = Literal["benign", "phishing"]
RiskTier = Literal["low", "medium", "high"]
IndicatorDirection = Literal["risk", "protective"]
EnrichmentUiState = Literal["disabled", "succeeded", "not_found", "unavailable"]


@dataclass(frozen=True)
class UrlInput:
    """Typed input submitted to UrlDetector."""

    raw_url: str
    source: InputSource = "user"


@dataclass(frozen=True)
class RiskIndicator:
    """Model-aligned grouped TreeSHAP contribution translated to Thai and English."""

    feature_group: str
    direction: IndicatorDirection
    contribution_log_odds: float
    label_th: str
    label_en: str
    detail_th: str
    detail_en: str


@dataclass(frozen=True)
class UrlDetectionResult:
    """Result returned by offline UrlDetector inference."""

    verdict: Verdict
    risk_tier: RiskTier
    probability: float
    raw_margin: float
    defanged_url: str
    normalized_host: str
    indicators: list[RiskIndicator] = field(default_factory=list)
    inference_ms: float = 0.0
    model_version: str = ""
    error_code: str | None = None
    error_message_th: str | None = None
    error_message_en: str | None = None


class EnrichmentStatus(StrEnum):
    """Canonical passive DNS/RDAP enrichment outcome statuses."""

    DISABLED = "disabled"
    OK = "ok"
    NXDOMAIN = "nxdomain"
    UNSUPPORTED_TLD = "unsupported_tld"
    SSRF_BLOCKED = "ssrf_blocked"
    INVALID_INPUT = "invalid_input"
    TIMEOUT = "timeout"
    RATE_LIMITED = "rate_limited"
    ERROR = "error"


_STATUS_TO_UI_STATE: dict[EnrichmentStatus, EnrichmentUiState] = {
    EnrichmentStatus.DISABLED: "disabled",
    EnrichmentStatus.OK: "succeeded",
    EnrichmentStatus.NXDOMAIN: "not_found",
    EnrichmentStatus.UNSUPPORTED_TLD: "not_found",
    EnrichmentStatus.SSRF_BLOCKED: "unavailable",
    EnrichmentStatus.INVALID_INPUT: "unavailable",
    EnrichmentStatus.TIMEOUT: "unavailable",
    EnrichmentStatus.RATE_LIMITED: "unavailable",
    EnrichmentStatus.ERROR: "unavailable",
}


def map_status_to_ui_state(status: EnrichmentStatus) -> EnrichmentUiState:
    """Map every canonical EnrichmentStatus 1-to-1 into 4 UI display buckets."""
    return _STATUS_TO_UI_STATE[status]


@dataclass(frozen=True)
class EnrichmentResult:
    """Result returned by opt-in passive DNS and allowlisted HTTPS RDAP enrichment."""

    status: EnrichmentStatus
    ui_state: EnrichmentUiState
    dns_records: dict[str, list[str]] = field(default_factory=dict)
    domain_created_at: str | None = None
    registrar: str | None = None
    cached: bool = False
    elapsed_ms: float = 0.0
    note_th: str | None = None
    note_en: str | None = None
