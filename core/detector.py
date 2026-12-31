"""Offline LightGBM URL phishing detector with strict schema verification and non-pickle n-grams."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb

from core.contracts import RiskTier, UrlDetectionResult, UrlInput, Verdict
from core.explain import build_risk_indicators
from core.features import (
    ALL_FEATURE_GROUPS,
    EXTRACTOR_VERSION,
    LexicalFeatureExtractor,
    compute_feature_schema_hash,
)
from core.logging_utils import log_scan_event
from core.ngram import NGRAM_VERSION, CharNgramScorer, NgramArtifactError
from core.normalizer import (
    NORMALIZER_VERSION,
    PSL_SNAPSHOT_VERSION,
    URLNormalizer,
    ValidationError,
)


class ModelCompatibilityError(RuntimeError):
    """Raised when model_meta.json or n-gram weights do not match the active runtime schema."""


def sigmoid(x: float) -> float:
    """Numerically stable logistic sigmoid."""
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class UrlDetector:
    """Concrete typed offline URL phishing detector (UrlInput -> UrlDetectionResult)."""

    def __init__(
        self,
        *,
        booster: lgb.Booster,
        meta: dict[str, Any],
        normalizer: URLNormalizer,
        extractor: LexicalFeatureExtractor,
        ngram_scorer: CharNgramScorer | None = None,
    ) -> None:
        self._booster = booster
        self._meta = meta
        self._normalizer = normalizer
        self._extractor = extractor
        self._ngram_scorer = ngram_scorer
        self.model_version: str = str(meta.get("model_version", "unknown"))
        self.decision_threshold: float = float(meta["decision_threshold"])
        risk_tiers = meta["risk_tiers"]
        self.low_max: float = float(risk_tiers["low_max"])
        self.medium_max: float = float(risk_tiers["medium_max"])
        calibration = meta.get("calibration", {})
        self.platt_a: float = float(calibration.get("a", 1.0))
        self.platt_b: float = float(calibration.get("b", 0.0))

    @classmethod
    def load(
        cls,
        model_path: str | Path,
        meta_path: str | Path,
        ngram_path: str | Path | None = None,
    ) -> UrlDetector:
        """Load native LightGBM Booster + non-pickle n-gram weights + JSON metadata (fail-closed)."""
        model_file = Path(model_path)
        meta_file = Path(meta_path)
        if not meta_file.is_file():
            raise ModelCompatibilityError(f"Model metadata file not found: {meta_file}")
        if not model_file.is_file():
            raise ModelCompatibilityError(f"LightGBM model file not found: {model_file}")

        try:
            meta: dict[str, Any] = json.loads(meta_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ModelCompatibilityError(f"Failed to parse model_meta.json: {exc}") from exc

        required_keys = (
            "model_version",
            "feature_names",
            "feature_schema_hash",
            "decision_threshold",
            "risk_tiers",
            "calibration",
        )
        missing = [k for k in required_keys if k not in meta]
        if missing:
            raise ModelCompatibilityError(f"model_meta.json missing required keys: {missing}")

        enabled_groups = meta.get("enabled_groups", list(ALL_FEATURE_GROUPS))
        extractor = LexicalFeatureExtractor(enabled_groups=enabled_groups)

        meta_features = list(meta["feature_names"])
        if meta_features != list(extractor.feature_names):
            raise ModelCompatibilityError(
                "Feature ordering mismatch between model_meta.json and LexicalFeatureExtractor."
            )

        expected_hash = compute_feature_schema_hash(
            extractor.feature_names,
            normalizer_version=NORMALIZER_VERSION,
            extractor_version=EXTRACTOR_VERSION,
            psl_version=PSL_SNAPSHOT_VERSION,
            ngram_version=NGRAM_VERSION,
        )
        actual_hash = str(meta["feature_schema_hash"])
        if actual_hash != expected_hash:
            raise ModelCompatibilityError(
                "Feature schema fingerprint mismatch: "
                f"artifact={actual_hash[:12]} vs runtime={expected_hash[:12]}. "
                "Re-run pipeline/train.py to regenerate compatible artifacts."
            )

        platt_a = float(meta["calibration"].get("a", 1.0))
        if platt_a <= 0.0:
            raise ModelCompatibilityError(f"Invalid Platt slope a={platt_a}; must be > 0.")

        ngram_scorer: CharNgramScorer | None = None
        if extractor.uses_char_ngram:
            if ngram_path is not None:
                resolved_ngram = Path(ngram_path)
            else:
                ngram_filename = str(meta.get("ngram_weights_file", "ngram_weights.npz"))
                resolved_ngram = meta_file.parent / Path(ngram_filename).name
            expected_ngram_sha = meta.get("ngram_weights_sha256")
            try:
                ngram_scorer = CharNgramScorer.load(
                    resolved_ngram,
                    expected_sha256=str(expected_ngram_sha) if expected_ngram_sha else None,
                )
            except NgramArtifactError as exc:
                raise ModelCompatibilityError(str(exc)) from exc

        booster = lgb.Booster(model_file=str(model_file))
        if booster.num_feature() != len(extractor.feature_names):
            raise ModelCompatibilityError(
                f"Booster expects {booster.num_feature()} features, "
                f"extractor produces {len(extractor.feature_names)}."
            )

        return cls(
            booster=booster,
            meta=meta,
            normalizer=URLNormalizer(),
            extractor=extractor,
            ngram_scorer=ngram_scorer,
        )

    @property
    def metadata(self) -> dict[str, Any]:
        """Read-only copy of loaded model metadata."""
        return dict(self._meta)

    def _assign_risk_tier(self, probability: float) -> RiskTier:
        if probability < self.low_max:
            return "low"
        if probability < self.medium_max:
            return "medium"
        return "high"

    def analyze(self, url_input: UrlInput) -> UrlDetectionResult:
        """Validate, normalize, score, and explain a single URL completely offline."""
        t0 = time.perf_counter()
        normalized_host = ""
        try:
            norm = self._normalizer.validate_and_normalize(
                url_input.raw_url,
                source=url_input.source,
            )
            if isinstance(norm, ValidationError):
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                log_scan_event(
                    normalized_host="",
                    latency_ms=elapsed_ms,
                    status="validation_error",
                    model_version=self.model_version,
                    error_code=norm.error_code,
                )
                return UrlDetectionResult(
                    verdict="benign",
                    risk_tier="low",
                    probability=0.0,
                    raw_margin=0.0,
                    defanged_url="",
                    normalized_host="",
                    indicators=[],
                    inference_ms=round(elapsed_ms, 3),
                    model_version=self.model_version,
                    error_code=norm.error_code,
                    error_message_th=norm.message_th,
                    error_message_en=norm.message_en,
                )

            normalized_host = norm.host
            ngram_scores: tuple[float, float] | None = None
            if self._extractor.uses_char_ngram and self._ngram_scorer is not None:
                ngram_scores = self._ngram_scorer.score_pair(norm.host, norm.canonical_url)

            feat_dict = self._extractor.extract_dict(norm, ngram_scores=ngram_scores)
            vec = self._extractor.extract_vector(norm, ngram_scores=ngram_scores).reshape(1, -1)

            # Single-threaded native Booster scoring + exact C++ TreeSHAP contributions.
            raw_margin = float(self._booster.predict(vec, raw_score=True, num_threads=1)[0])
            contrib_row = self._booster.predict(vec, pred_contrib=True, num_threads=1)[0]
            feature_contribs = [float(v) for v in contrib_row[:-1]]

            calibrated_margin = self.platt_a * raw_margin + self.platt_b
            probability = sigmoid(calibrated_margin)
            verdict: Verdict = "phishing" if probability >= self.decision_threshold else "benign"
            risk_tier = self._assign_risk_tier(probability)

            indicators = build_risk_indicators(
                feature_values=feat_dict,
                contrib_log_odds=feature_contribs,
                feature_names=self._extractor.feature_names,
                platt_slope=self.platt_a,
                top_k=3,
            )

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            log_scan_event(
                normalized_host=normalized_host,
                latency_ms=elapsed_ms,
                status=verdict,
                model_version=self.model_version,
            )
            return UrlDetectionResult(
                verdict=verdict,
                risk_tier=risk_tier,
                probability=round(probability, 6),
                raw_margin=round(raw_margin, 6),
                defanged_url=norm.defanged_url,
                normalized_host=normalized_host,
                indicators=indicators,
                inference_ms=round(elapsed_ms, 3),
                model_version=self.model_version,
            )
        except Exception:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            log_scan_event(
                normalized_host=normalized_host,
                latency_ms=elapsed_ms,
                status="internal_error",
                model_version=self.model_version,
                error_code="internal_error",
            )
            return UrlDetectionResult(
                verdict="benign",
                risk_tier="low",
                probability=0.0,
                raw_margin=0.0,
                defanged_url="",
                normalized_host=normalized_host,
                indicators=[],
                inference_ms=round(elapsed_ms, 3),
                model_version=self.model_version,
                error_code="internal_error",
                error_message_th="เกิดข้อผิดพลาดภายในระหว่างวิเคราะห์ URL กรุณาลองใหม่อีกครั้ง",
                error_message_en="An internal error occurred while analyzing the URL. Please try again.",
            )
