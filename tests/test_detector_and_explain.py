"""Tests for core.detector, core.explain, logging privacy, and core/ import boundaries."""

from __future__ import annotations

import ast
import json
import logging
import math
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pytest

from core.contracts import UrlInput
from core.detector import ModelCompatibilityError, UrlDetector, sigmoid
from core.features import ALL_FEATURE_GROUPS, LexicalFeatureExtractor
from core.ngram import CharNgramScorer, NgramArtifactError, hash_char_wb_features


def _build_tiny_artifact(
    tmp_path: Path,
    *,
    platt_a: float = 1.25,
    platt_b: float = -0.35,
) -> tuple[Path, Path]:
    """Train a tiny deterministic LightGBM Booster + non-pickle n-gram weights for unit testing."""
    ext = LexicalFeatureExtractor(enabled_groups=ALL_FEATURE_GROUPS)
    rng = np.random.default_rng(7)
    X = rng.normal(size=(200, len(ext.feature_names))).astype(np.float32)
    y = (X[:, 0] + 0.8 * X[:, -1] > 0.2).astype(int)
    dtrain = lgb.Dataset(X, label=y, feature_name=list(ext.feature_names))
    booster = lgb.train(
        {"objective": "binary", "num_leaves": 7, "max_depth": 3, "verbose": -1, "num_threads": 1},
        dtrain,
        num_boost_round=15,
    )
    model_path = tmp_path / "model.txt"
    ngram_path = tmp_path / "ngram_weights.npz"
    meta_path = tmp_path / "model_meta.json"
    booster.save_model(str(model_path))

    scorer = CharNgramScorer(
        host_weights=rng.normal(scale=0.1, size=1024).astype(np.float32),
        host_bias=-0.2,
        url_weights=rng.normal(scale=0.1, size=1024).astype(np.float32),
        url_bias=-0.1,
        n_buckets=1024,
    )
    ngram_sha = scorer.save(ngram_path)

    meta: dict[str, Any] = {
        "model_version": "test-1.2.0",
        "enabled_groups": list(ALL_FEATURE_GROUPS),
        "feature_names": list(ext.feature_names),
        "feature_schema_hash": ext.schema_hash,
        "ngram_weights_file": "ngram_weights.npz",
        "ngram_weights_sha256": ngram_sha,
        "calibration": {"method": "platt", "a": platt_a, "b": platt_b},
        "decision_threshold": 0.5,
        "risk_tiers": {"low_max": 0.3, "medium_max": 0.75},
    }
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    return model_path, meta_path


def test_schema_hash_mismatch_fails_closed(tmp_path: Path) -> None:
    model_path, meta_path = _build_tiny_artifact(tmp_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["feature_schema_hash"] = "0" * 64
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(ModelCompatibilityError, match="fingerprint mismatch"):
        UrlDetector.load(model_path, meta_path)


def test_platt_calibration_and_treeshap_additivity(tmp_path: Path) -> None:
    platt_a, platt_b = 1.35, -0.42
    model_path, meta_path = _build_tiny_artifact(tmp_path, platt_a=platt_a, platt_b=platt_b)
    detector = UrlDetector.load(model_path, meta_path)

    url = "https://scb-verify.account-alert.xyz/login/confirm.php?token=secret123"
    result = detector.analyze(UrlInput(raw_url=url, source="user"))
    assert result.error_code is None
    assert result.defanged_url.startswith("hxxps://")
    assert "[.]" in result.defanged_url

    # Exact additivity check: sigmoid(a * (bias + sum(c_i)) + b) == probability
    norm = detector._normalizer.validate_and_normalize(url, source="user")
    assert detector._ngram_scorer is not None
    ngram_pair = detector._ngram_scorer.score_pair(norm.host, norm.canonical_url)  # type: ignore[union-attr]
    vec = detector._extractor.extract_vector(norm, ngram_scores=ngram_pair).reshape(1, -1)  # type: ignore[arg-type]
    contrib = detector._booster.predict(vec, pred_contrib=True, num_threads=1)[0]
    reconstructed_margin = float(np.sum(contrib))
    reconstructed_prob = sigmoid(platt_a * reconstructed_margin + platt_b)
    assert math.isclose(reconstructed_prob, result.probability, abs_tol=1e-5)

    # Top-3 cap per direction and bilingual labels present
    risk_count = sum(1 for ind in result.indicators if ind.direction == "risk")
    prot_count = sum(1 for ind in result.indicators if ind.direction == "protective")
    assert risk_count <= 3
    assert prot_count <= 3
    for ind in result.indicators:
        assert ind.label_th and ind.label_en
        assert ind.detail_th and ind.detail_en


def test_structured_error_and_privacy_safe_logging(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    model_path, meta_path = _build_tiny_artifact(tmp_path)
    detector = UrlDetector.load(model_path, meta_path)

    logger = logging.getLogger("phishing_url_detector")
    logger.propagate = True
    try:
        with caplog.at_level(logging.INFO, logger="phishing_url_detector"):
            secret_url = "https://alice:SuperSecretPass@example.com/private/path?api_key=XYZ999#frag"
            res = detector.analyze(UrlInput(raw_url=secret_url, source="user"))
            assert res.error_code is None

            bad_res = detector.analyze(UrlInput(raw_url="https://example.com/" + ("a" * 2100)))
            assert bad_res.error_code == "url_too_long"
            assert bad_res.error_message_th and bad_res.error_message_en
    finally:
        logger.propagate = False

    combined_logs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "SuperSecretPass" not in combined_logs
    assert "alice" not in combined_logs
    assert "api_key=XYZ999" not in combined_logs
    assert "/private/path" not in combined_logs
    assert "example.com" in combined_logs


def test_detector_load_errors_and_internal_error_handling(tmp_path: Path) -> None:
    model_path, meta_path = _build_tiny_artifact(tmp_path)

    with pytest.raises(ModelCompatibilityError, match="metadata file not found"):
        UrlDetector.load(model_path, tmp_path / "missing.json")
    with pytest.raises(ModelCompatibilityError, match="model file not found"):
        UrlDetector.load(tmp_path / "missing.txt", meta_path)

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not-json", encoding="utf-8")
    with pytest.raises(ModelCompatibilityError, match="Failed to parse"):
        UrlDetector.load(model_path, bad_json)

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["calibration"]["a"] = -1.0
    neg_meta = tmp_path / "neg.json"
    neg_meta.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ModelCompatibilityError, match="Invalid Platt slope"):
        UrlDetector.load(model_path, neg_meta)

    # Simulate unexpected runtime exception inside analyze -> structured Thai/EN error without crash
    detector = UrlDetector.load(model_path, meta_path)
    assert detector.metadata["model_version"] == "test-1.2.0"

    def _boom(*args: object, **kwargs: object) -> object:
        raise RuntimeError("sensitive internal detail")

    detector._booster.predict = _boom  # type: ignore[method-assign]
    err = detector.analyze(UrlInput(raw_url="https://example.com/secret?pw=123"))
    assert err.error_code == "internal_error"
    assert err.error_message_th and err.error_message_en
    assert "sensitive internal detail" not in err.error_message_en
    assert "pw=123" not in err.error_message_en


def test_explain_contextual_details_and_validation() -> None:
    from core.explain import build_risk_indicators

    fv = {
        "host_length": 42.0,
        "subdomain_depth": 3.0,
        "host_entropy": 4.25,
        "host_digit_count": 7.0,
        "host_hyphen_count": 3.0,
        "host_keyword_count": 2.0,
        "path_query_keyword_count": 1.0,
        "path_length": 55.0,
        "query_length": 30.0,
    }
    names = list(fv.keys())
    contribs = [0.6, 0.3, 0.5, 0.2, 0.1, 0.4, 0.2, 0.35, 0.15]
    indicators = build_risk_indicators(
        feature_values=fv,
        contrib_log_odds=contribs,
        feature_names=names,
        platt_slope=1.1,
        top_k=4,
    )
    groups = {ind.feature_group for ind in indicators}
    assert {"domain_structure", "host_randomness", "credential_keywords", "path_query_structure"} <= groups

    with pytest.raises(ValueError, match="Contribution length"):
        build_risk_indicators(
            feature_values=fv,
            contrib_log_odds=[0.1],
            feature_names=names,
        )


def test_ngram_scorer_non_pickle_sha256_and_determinism(tmp_path: Path) -> None:
    v1 = hash_char_wb_features("example.com/login", n_buckets=1024)
    v2 = hash_char_wb_features("example.com/login", n_buckets=1024)
    assert v1 == v2
    assert math.isclose(sum(val * val for val in v1.values()), 1.0, abs_tol=1e-6)

    model_path, meta_path = _build_tiny_artifact(tmp_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["ngram_weights_sha256"] = "f" * 64
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(ModelCompatibilityError, match="SHA-256 mismatch"):
        UrlDetector.load(model_path, meta_path)

    with pytest.raises(NgramArtifactError, match="not found"):
        CharNgramScorer.load(tmp_path / "missing_ngram.npz")


def test_core_package_has_zero_streamlit_pandas_or_sklearn_imports() -> None:
    core_dir = Path(__file__).resolve().parent.parent / "core"
    forbidden = {"streamlit", "pandas", "sklearn"}
    for py_file in core_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".", 1)[0]
                    assert root_mod not in forbidden, f"{py_file.name} imports forbidden '{root_mod}'"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_mod = node.module.split(".", 1)[0]
                assert root_mod not in forbidden, f"{py_file.name} imports forbidden '{root_mod}'"
