"""Unit tests for core.features (ordering, linear-time safety, ablation, schema hash, brand logic)."""

from __future__ import annotations

import time

import numpy as np
import pytest

from core.features import (
    ALL_FEATURE_GROUPS,
    EXTRACTOR_VERSION,
    FEATURE_GROUPS,
    FEATURE_NAMES,
    LexicalFeatureExtractor,
    compute_feature_schema_hash,
)
from core.normalizer import MAX_URL_LENGTH, NormalizedUrl, URLNormalizer


def _norm(url: str) -> NormalizedUrl:
    res = URLNormalizer().validate_and_normalize(url)
    assert isinstance(res, NormalizedUrl)
    return res


def test_deterministic_feature_ordering_and_scheme_invariance() -> None:
    ext = LexicalFeatureExtractor()
    assert ext.feature_names == FEATURE_NAMES

    v_http = ext.extract_vector(_norm("http://www.example.com/Path/Item?Id=123"))
    v_https = ext.extract_vector(_norm("https://example.com/Path/Item?Id=123"))
    v_bare = ext.extract_vector(_norm("example.com/Path/Item?Id=123"))

    assert v_http.dtype == np.float32
    assert v_http.shape == (len(FEATURE_NAMES),)
    # Scheme is excluded from ML features to eliminate Kaggle scheme collection bias.
    assert np.allclose(v_http, v_https)
    assert np.allclose(v_http, v_bare)


def test_linear_time_on_max_length_hostile_input() -> None:
    ext = LexicalFeatureExtractor()
    hostile_path = "/a-login-verify-paypal-" + ("%2f" * 600) + ("x" * 180)
    url = ("https://a.b.c.d.e.f.g.example.xyz" + hostile_path)[:MAX_URL_LENGTH]
    norm = _norm(url)

    t0 = time.perf_counter()
    for _ in range(50):
        vec = ext.extract_vector(norm)
    elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / 50.0
    assert vec.shape == (len(FEATURE_NAMES),)
    assert elapsed_ms < 25.0, f"Per-URL extraction took {elapsed_ms:.2f} ms (expected linear time)"


def test_enabled_groups_ablation_toggle() -> None:
    host_only = LexicalFeatureExtractor(enabled_groups=("host_domain", "char_entropy", "keyword_brand"))
    expected = (
        FEATURE_GROUPS["host_domain"]
        + FEATURE_GROUPS["char_entropy"]
        + FEATURE_GROUPS["keyword_brand"]
    )
    assert host_only.feature_names == expected
    assert "path_length" not in host_only.feature_names

    vec = host_only.extract_vector(_norm("https://example.com/very/long/path?a=1&b=2"))
    assert vec.shape == (len(expected),)

    with pytest.raises(ValueError, match="Unknown feature groups"):
        LexicalFeatureExtractor(enabled_groups=("nonexistent_group",))


def test_feature_schema_hash_sensitivity() -> None:
    base = compute_feature_schema_hash(
        FEATURE_NAMES,
        normalizer_version="1.0.0",
        extractor_version=EXTRACTOR_VERSION,
        psl_version="psl-1",
    )
    diff_norm = compute_feature_schema_hash(
        FEATURE_NAMES,
        normalizer_version="1.0.1",
        extractor_version=EXTRACTOR_VERSION,
        psl_version="psl-1",
    )
    diff_ext = compute_feature_schema_hash(
        FEATURE_NAMES,
        normalizer_version="1.0.0",
        extractor_version="9.9.9",
        psl_version="psl-1",
    )
    diff_psl = compute_feature_schema_hash(
        FEATURE_NAMES,
        normalizer_version="1.0.0",
        extractor_version=EXTRACTOR_VERSION,
        psl_version="psl-2",
    )
    diff_order = compute_feature_schema_hash(
        list(reversed(FEATURE_NAMES)),
        normalizer_version="1.0.0",
        extractor_version=EXTRACTOR_VERSION,
        psl_version="psl-1",
    )
    diff_ngram = compute_feature_schema_hash(
        FEATURE_NAMES,
        normalizer_version="1.0.0",
        extractor_version=EXTRACTOR_VERSION,
        psl_version="psl-1",
        ngram_version="2.0.0",
    )
    assert len({base, diff_norm, diff_ext, diff_psl, diff_order, diff_ngram}) == 6


def test_brand_outside_etld1_vs_official_thai_and_global_domains() -> None:
    ext = LexicalFeatureExtractor(enabled_groups=ALL_FEATURE_GROUPS)

    # Official domains must NOT trigger off-domain brand impersonation.
    official_scb = ext.extract_dict(_norm("https://www.scb.co.th/th/personal-banking/scb-easy.html"))
    assert official_scb["brand_in_subdomain"] == 0.0
    assert official_scb["brand_typosquat_etld1"] == 0.0
    assert official_scb["brand_in_path_outside_etld1"] == 0.0

    official_kbank = ext.extract_dict(_norm("https://www.kasikornbank.com/th/personal"))
    assert official_kbank["brand_typosquat_etld1"] == 0.0

    # Spoofed Thai bank typosquat / subdomain MUST trigger.
    spoof_sub = ext.extract_dict(_norm("https://scb-verify.account-alert.xyz/login"))
    assert spoof_sub["brand_in_subdomain"] == 1.0
    assert spoof_sub["has_suspicious_tld"] == 1.0

    spoof_sld = ext.extract_dict(_norm("https://paypal-secure-verify.com/signin"))
    assert spoof_sld["brand_typosquat_etld1"] == 1.0

    spoof_path = ext.extract_dict(_norm("https://evil-portal.top/kbank/otp"))
    assert spoof_path["brand_in_path_outside_etld1"] == 1.0
    assert spoof_path["has_brand_plus_risk_signal"] == 1.0


def test_institutional_tld_and_cloud_resource_path_and_char_ngram_features() -> None:
    ext = LexicalFeatureExtractor(enabled_groups=ALL_FEATURE_GROUPS)

    bu = ext.extract_dict(_norm("https://www.bu.ac.th/th/curriculum"))
    assert bu["is_institutional_tld"] == 1.0

    rd = ext.extract_dict(_norm("https://www.rd.go.th/272.html"))
    assert rd["is_institutional_tld"] == 1.0

    gdoc = ext.extract_dict(
        _norm("https://docs.google.com/document/d/1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgvE2upms/edit"),
        ngram_scores=(-1.25, -0.85),
    )
    assert gdoc["has_opaque_resource_id_path"] == 1.0
    assert gdoc["is_official_brand_root"] == 1.0
    assert gdoc["is_clean_docs_subdomain"] == 1.0
    assert gdoc["ngram_host_logit"] == pytest.approx(-1.25)
    assert gdoc["ngram_url_logit"] == pytest.approx(-0.85)

    # GitHub official Microsoft repo must NOT trigger off-domain brand impersonation.
    gh_ms = ext.extract_dict(
        _norm("https://github.com/microsoft/LightGBM/blob/master/python-package/lightgbm/basic.py")
    )
    assert gh_ms["is_official_brand_root"] == 1.0
    assert gh_ms["brand_in_path_outside_etld1"] == 0.0

    # Google Forms viewform or phishing login path must NOT qualify as clean cloud resource ID.
    gform = ext.extract_dict(
        _norm("https://docs.google.com/forms/d/1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgvE2upms/viewform")
    )
    assert gform["has_opaque_resource_id_path"] == 0.0
    assert gform["is_clean_docs_subdomain"] == 0.0

    phish = ext.extract_dict(
        _norm("https://scb-verify.account-alert.xyz/document/1BxiMVs0XRA5nFMdKvBdBZjgmUUqpt/login.php")
    )
    assert phish["has_opaque_resource_id_path"] == 0.0
    assert phish["has_brand_plus_risk_signal"] == 1.0
