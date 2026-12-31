"""Unit tests for core.normalizer (validation, RFC 3986, defang/re-fang, IP, and PSL grouping)."""

from __future__ import annotations

import pytest

from core.normalizer import (
    MAX_URL_LENGTH,
    NormalizedUrl,
    URLNormalizer,
    ValidationError,
    defang_url,
)


def test_bare_domain_and_missing_scheme() -> None:
    norm = URLNormalizer().validate_and_normalize("www.BU.ac.th/th/Admission?Faculty=ITI")
    assert isinstance(norm, NormalizedUrl)
    assert norm.original_scheme is None
    assert norm.host == "bu.ac.th"
    assert norm.raw_host == "www.bu.ac.th"
    assert norm.etld_plus_one == "bu.ac.th"
    # RFC 3986: path and query case MUST be preserved!
    assert norm.path == "/th/Admission"
    assert norm.query == "Faculty=ITI"


def test_rfc3986_host_only_lowercasing_preserves_path_and_query_case() -> None:
    url = "HTTPS://Docs.Google.COM/document/d/1BxiMVs0XRA5nFMd/edit?Usp=Sharing"
    norm = URLNormalizer().validate_and_normalize(url)
    assert isinstance(norm, NormalizedUrl)
    assert norm.original_scheme == "https"
    assert norm.host == "docs.google.com"
    assert norm.path == "/document/d/1BxiMVs0XRA5nFMd/edit"
    assert norm.query == "Usp=Sharing"
    assert norm.canonical_url == "docs.google.com/document/d/1BxiMVs0XRA5nFMd/edit?Usp=Sharing"


def test_rejects_overlong_url_without_truncating() -> None:
    exact = "https://example.com/" + ("a" * (MAX_URL_LENGTH - len("https://example.com/")))
    assert len(exact) == MAX_URL_LENGTH
    ok_res = URLNormalizer().validate_and_normalize(exact)
    assert isinstance(ok_res, NormalizedUrl)

    over = exact + "b"
    assert len(over) == MAX_URL_LENGTH + 1
    err_res = URLNormalizer().validate_and_normalize(over)
    assert isinstance(err_res, ValidationError)
    assert err_res.error_code == "url_too_long"


@pytest.mark.parametrize(
    "bad_url",
    [
        "https://example.com/\u202elogin",
        "https://example.com/\u200bverify",
        "https://example.com/path\r\nHeader: injected",
        "https://example.com/path\tlogin",
        "https://example.com/null\x00byte",
    ],
)
def test_rejects_control_and_bidi_characters(bad_url: str) -> None:
    res = URLNormalizer().validate_and_normalize(bad_url)
    assert isinstance(res, ValidationError)
    assert res.error_code == "disallowed_chars"


@pytest.mark.parametrize(
    "bad_url,expected_code",
    [
        ("", "empty_input"),
        ("   ", "empty_input"),
        ("javascript:alert(1)", "unsupported_scheme"),
        ("ftp://files.example.com/a.zip", "unsupported_scheme"),
        ("https://example.com:99999/login", "invalid_port"),
        ("https://localhost/admin", "invalid_host"),
        ("https://bad..example.com/a", "malformed_host"),
    ],
)
def test_rejects_malformed_and_unsupported_inputs(bad_url: str, expected_code: str) -> None:
    res = URLNormalizer().validate_and_normalize(bad_url)
    assert isinstance(res, ValidationError)
    assert res.error_code == expected_code


def test_preserves_raw_punycode_and_detects_userinfo() -> None:
    url = "https://accounts.google.com@xn--pple-43d.com/signin"
    norm = URLNormalizer().validate_and_normalize(url)
    assert isinstance(norm, NormalizedUrl)
    assert norm.has_punycode is True
    assert norm.has_userinfo is True
    assert norm.host == "xn--pple-43d.com"
    assert norm.etld_plus_one == "xn--pple-43d.com"


@pytest.mark.parametrize(
    "raw_url,expected_ip,expected_ver,expected_shorthand",
    [
        ("http://203.0.113.55:8080/login", "203.0.113.55", 4, False),
        ("http://0x7f000001/login", "127.0.0.1", 4, True),
        ("http://2130706433/login", "127.0.0.1", 4, True),
        ("http://0177.0.0.1/login", "127.0.0.1", 4, True),
        ("http://127.1/login", "127.0.0.1", 4, True),
        ("http://[2001:db8::1]:8443/verify", "2001:db8::1", 6, False),
    ],
)
def test_ip_literal_and_shorthand_detection(
    raw_url: str,
    expected_ip: str,
    expected_ver: int,
    expected_shorthand: bool,
) -> None:
    norm = URLNormalizer().validate_and_normalize(raw_url)
    assert isinstance(norm, NormalizedUrl)
    assert norm.is_ip_literal is True
    assert norm.ip_version == expected_ver
    assert norm.is_shorthand_ip is expected_shorthand
    assert norm.canonical_ip == expected_ip
    assert norm.etld_plus_one == expected_ip


def test_defang_and_sample_only_refang_adapter() -> None:
    defanged = defang_url("https://www.bu.ac.th/th")
    assert defanged == "hxxps://www[.]bu[.]ac[.]th/th"
    # Idempotence: already-defanged URL is not double-wrapped.
    assert defang_url(defanged) == "hxxps://www[.]bu[.]ac[.]th/th"

    # Re-fanging works when source == "sample"
    sample_norm = URLNormalizer().validate_and_normalize(defanged, source="sample")
    assert isinstance(sample_norm, NormalizedUrl)
    assert sample_norm.host == "bu.ac.th"
    assert sample_norm.defanged_url == "hxxps://www[.]bu[.]ac[.]th/th"

    # User input is NOT silently re-fanged (hxxps is rejected as unsupported scheme)
    user_res = URLNormalizer().validate_and_normalize(defanged, source="user")
    assert isinstance(user_res, ValidationError)
    assert user_res.error_code == "unsupported_scheme"


def test_psl_private_domains_separate_shared_hosting_tenants() -> None:
    normalizer = URLNormalizer()
    assert normalizer.extract_etld_plus_one("alpha-app.vercel.app") == "alpha-app.vercel.app"
    assert normalizer.extract_etld_plus_one("beta-phish.vercel.app") == "beta-phish.vercel.app"
    assert normalizer.extract_etld_plus_one("user1.github.io") == "user1.github.io"
    assert normalizer.extract_etld_plus_one("user2.github.io") == "user2.github.io"
    assert normalizer.extract_etld_plus_one("203.0.113.10") == "203.0.113.10"
