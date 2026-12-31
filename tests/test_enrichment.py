"""Unit and mocked integration tests for core.enrichment (all 9 statuses, SSRF, RDAP safety, cache, CB)."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from typing import Any

import httpx
import pytest

from core.contracts import EnrichmentStatus, map_status_to_ui_state
from core.enrichment import (
    HostCircuitBreaker,
    LRUTTLCache,
    PassiveEnricher,
    is_public_global_ip,
    parse_enable_flag,
)


class _FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _MockStreamResponse:
    def __init__(self, status_code: int, chunks: list[bytes]) -> None:
        self.status_code = status_code
        self._chunks = chunks

    def iter_bytes(self) -> Iterator[bytes]:
        yield from self._chunks

    def __enter__(self) -> _MockStreamResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


class _MockHttpClient:
    def __init__(self, responder: Any) -> None:
        self._responder = responder

    def stream(self, method: str, url: str) -> _MockStreamResponse:
        result = self._responder(method, url)
        if isinstance(result, Exception):
            raise result
        return result

    def __enter__(self) -> _MockHttpClient:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_all_nine_statuses_map_to_four_ui_buckets() -> None:
    expected = {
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
    assert set(EnrichmentStatus) == set(expected.keys())
    for status, bucket in expected.items():
        assert map_status_to_ui_state(status) == bucket


@pytest.mark.parametrize(
    "ip_str,expected",
    [
        ("8.8.8.8", True),
        ("1.1.1.1", True),
        ("2606:4700:4700::1111", True),
        ("127.0.0.1", False),
        ("10.0.0.1", False),
        ("192.168.1.1", False),
        ("169.254.169.254", False),
        ("::1", False),
        ("::ffff:127.0.0.1", False),
        ("::ffff:10.20.30.40", False),
        ("not-an-ip", False),
    ],
)
def test_is_public_global_ip_with_ipv4_mapped_unwrap(ip_str: str, expected: bool) -> None:
    assert is_public_global_ip(ip_str) is expected


def test_disabled_and_invalid_input_and_ip_literal_ssrf_blocked() -> None:
    enricher = PassiveEnricher(enabled=True)

    # Off by default when user has not opted in
    r_disabled = enricher.lookup("https://example.com", user_opted_in=False)
    assert r_disabled.status == EnrichmentStatus.DISABLED
    assert r_disabled.ui_state == "disabled"

    # Global master switch off
    disabled_enricher = PassiveEnricher(enabled=False)
    assert disabled_enricher.lookup("https://example.com", user_opted_in=True).status == EnrichmentStatus.DISABLED

    # Malformed input
    r_invalid = enricher.lookup("https://localhost/admin", user_opted_in=True)
    assert r_invalid.status == EnrichmentStatus.INVALID_INPUT
    assert r_invalid.ui_state == "unavailable"

    # Raw IP literal skipped to avoid SSRF / PTR beacons
    r_ip = enricher.lookup("http://203.0.113.55/login", user_opted_in=True)
    assert r_ip.status == EnrichmentStatus.SSRF_BLOCKED
    assert r_ip.ui_state == "unavailable"


def test_dns_resolving_to_private_or_mapped_ip_is_ssrf_blocked() -> None:
    def fake_dns(domain: str, lifetime: float) -> tuple[dict[str, list[str]], bool, bool]:
        return {"AAAA": ["::ffff:127.0.0.1"]}, False, False

    enricher = PassiveEnricher(enabled=True, dns_query_fn=fake_dns)
    res = enricher.lookup("https://rebind.example.com/path", user_opted_in=True)
    assert res.status == EnrichmentStatus.SSRF_BLOCKED
    assert res.ui_state == "unavailable"


def test_ok_nxdomain_and_th_unsupported_tld() -> None:
    rdap_body = json.dumps(
        {
            "events": [{"eventAction": "registration", "eventDate": "1995-08-14T04:00:00Z"}],
            "entities": [
                {
                    "roles": ["registrar"],
                    "vcardArray": ["vcard", [["fn", {}, "text", "Example Registrar Inc."]]],
                }
            ],
        }
    ).encode("utf-8")

    # 1) OK
    enricher_ok = PassiveEnricher(
        enabled=True,
        dns_query_fn=lambda d, t: ({"A": ["93.184.216.34"], "NS": ["a.iana-servers.net"]}, False, False),
        http_client_factory=lambda t: _MockHttpClient(lambda m, u: _MockStreamResponse(200, [rdap_body])),  # type: ignore[arg-type, return-value]
    )
    res_ok = enricher_ok.lookup("https://sub.example.com/deep/path", user_opted_in=True)
    assert res_ok.status == EnrichmentStatus.OK
    assert res_ok.ui_state == "succeeded"
    assert res_ok.domain_created_at == "1995-08-14T04:00:00Z"
    assert res_ok.registrar == "Example Registrar Inc."
    assert res_ok.cached is False

    # Second call hits LRU cache
    res_cached = enricher_ok.lookup("https://other.example.com/x", user_opted_in=True)
    assert res_cached.status == EnrichmentStatus.OK
    assert res_cached.cached is True

    # 2) NXDOMAIN
    enricher_nx = PassiveEnricher(
        enabled=True,
        dns_query_fn=lambda d, t: ({}, True, False),
    )
    res_nx = enricher_nx.lookup("https://nonexistent-xyz-9999.com", user_opted_in=True)
    assert res_nx.status == EnrichmentStatus.NXDOMAIN
    assert res_nx.ui_state == "not_found"

    # 3) .th / .co.th -> unsupported_tld (preserving safe DNS records)
    enricher_th = PassiveEnricher(
        enabled=True,
        dns_query_fn=lambda d, t: ({"A": ["203.151.16.10"]}, False, False),
    )
    res_th = enricher_th.lookup("https://www.scb.co.th/th", user_opted_in=True)
    assert res_th.status == EnrichmentStatus.UNSUPPORTED_TLD
    assert res_th.ui_state == "not_found"
    assert "A" in res_th.dns_records


def test_redirect_oversize_timeout_and_rate_limit_circuit_breaker() -> None:
    clock = _FakeClock(2000.0)

    def ok_dns(d: str, t: float) -> tuple[dict[str, list[str]], bool, bool]:
        return {"A": ["93.184.216.34"]}, False, False

    # 1) Redirect blocked -> ERROR
    enricher_redir = PassiveEnricher(
        enabled=True,
        dns_query_fn=ok_dns,
        http_client_factory=lambda t: _MockHttpClient(lambda m, u: _MockStreamResponse(302, [b""])),  # type: ignore[arg-type, return-value]
    )
    res_redir = enricher_redir.lookup("https://example.com", user_opted_in=True)
    assert res_redir.status == EnrichmentStatus.ERROR
    assert res_redir.ui_state == "unavailable"

    # 2) Oversize (>64 KB) blocked -> ERROR
    enricher_big = PassiveEnricher(
        enabled=True,
        dns_query_fn=ok_dns,
        http_client_factory=lambda t: _MockHttpClient(
            lambda m, u: _MockStreamResponse(200, [b"x" * 40_000, b"y" * 30_000])
        ),  # type: ignore[arg-type, return-value]
    )
    res_big = enricher_big.lookup("https://example.org", user_opted_in=True)
    assert res_big.status == EnrichmentStatus.ERROR

    # 3) Timeout -> TIMEOUT
    enricher_to = PassiveEnricher(
        enabled=True,
        dns_query_fn=ok_dns,
        http_client_factory=lambda t: _MockHttpClient(
            lambda m, u: httpx.ReadTimeout("timed out")
        ),  # type: ignore[arg-type, return-value]
    )
    res_to = enricher_to.lookup("https://example.net", user_opted_in=True)
    assert res_to.status == EnrichmentStatus.TIMEOUT
    assert res_to.ui_state == "unavailable"

    # 4) Rate limit (429) triggers circuit breaker after 3 failures, fails fast, then recovers after cooldown
    http_calls = {"count": 0}
    status_to_return = {"code": 429}
    cb = HostCircuitBreaker(failure_threshold=3, cooldown_s=120.0, clock=clock)
    cache = LRUTTLCache(maxsize=16, positive_ttl_s=1800.0, negative_ttl_s=120.0, clock=clock)

    def responder(m: str, u: str) -> _MockStreamResponse:
        http_calls["count"] += 1
        if status_to_return["code"] == 200:
            return _MockStreamResponse(200, [b'{"events": [], "entities": []}'])
        return _MockStreamResponse(status_to_return["code"], [b""])

    enricher_cb = PassiveEnricher(
        enabled=True,
        dns_query_fn=ok_dns,
        http_client_factory=lambda t: _MockHttpClient(responder),  # type: ignore[arg-type, return-value]
        cache=cache,
        circuit_breaker=cb,
        clock=clock,
    )
    # 3 distinct .com domains trip the Verisign RDAP host circuit breaker
    for idx in range(3):
        r = enricher_cb.lookup(f"https://trip-{idx}.com", user_opted_in=True)
        assert r.status == EnrichmentStatus.RATE_LIMITED
    assert http_calls["count"] == 3

    # 4th domain fails fast WITHOUT calling HTTP client while breaker is open
    r_fast = enricher_cb.lookup("https://trip-4.com", user_opted_in=True)
    assert r_fast.status == EnrichmentStatus.RATE_LIMITED
    assert http_calls["count"] == 3

    # Advance past 120s cooldown: breaker closes and allows recovery
    clock.advance(121.0)
    status_to_return["code"] = 200
    r_rec = enricher_cb.lookup("https://trip-5.com", user_opted_in=True)
    assert r_rec.status == EnrichmentStatus.OK
    assert http_calls["count"] == 4


def test_lru_ttl_cache_eviction_and_expiry_and_semaphore_limit() -> None:
    clock = _FakeClock(500.0)
    cache = LRUTTLCache(maxsize=2, positive_ttl_s=1800.0, negative_ttl_s=120.0, clock=clock)
    enricher_a = PassiveEnricher(
        enabled=True,
        dns_query_fn=lambda d, t: ({}, True, False),
        cache=cache,
        clock=clock,
    )
    enricher_a.lookup("https://first.com", user_opted_in=True)
    enricher_a.lookup("https://second.com", user_opted_in=True)
    # Touch first.com so second.com becomes LRU
    assert cache.get("first.com") is not None
    enricher_a.lookup("https://third.com", user_opted_in=True)
    assert len(cache) == 2
    assert cache.get("second.com") is None
    assert cache.get("first.com") is not None

    # Expiry after positive TTL
    clock.advance(1801.0)
    assert cache.get("first.com") is None

    # Semaphore concurrency cap
    gate = threading.Event()

    def slow_dns(domain: str, lifetime: float) -> tuple[dict[str, list[str]], bool, bool]:
        gate.wait(timeout=1.5)
        return ({}, True, False)

    conc_enricher = PassiveEnricher(
        enabled=True,
        dns_query_fn=slow_dns,
        max_concurrency=1,
        total_budget_s=1.0,
    )
    holder: list[Any] = []
    t = threading.Thread(
        target=lambda: holder.append(conc_enricher.lookup("https://hold-slot.com", user_opted_in=True))
    )
    t.start()
    time.sleep(0.05)
    try:
        saturated = conc_enricher.lookup("https://second-slot.com", user_opted_in=True)
        assert saturated.status == EnrichmentStatus.RATE_LIMITED
    finally:
        gate.set()
        t.join(timeout=2.0)


def test_parse_enable_flag_and_rdap_404_and_500_paths() -> None:
    assert parse_enable_flag(None, default=True) is True
    assert parse_enable_flag(True) is True
    assert parse_enable_flag("false") is False
    assert parse_enable_flag("0") is False
    assert parse_enable_flag("yes") is True
    assert parse_enable_flag("unexpected", default=False) is False

    # RDAP 404 with DNS records -> OK with note; RDAP 404 with no DNS -> NXDOMAIN
    e_404_with_dns = PassiveEnricher(
        enabled=True,
        dns_query_fn=lambda d, t: ({"A": ["93.184.216.34"]}, False, False),
        http_client_factory=lambda t: _MockHttpClient(lambda m, u: _MockStreamResponse(404, [b""])),  # type: ignore[arg-type, return-value]
    )
    r1 = e_404_with_dns.lookup("https://example.com", user_opted_in=True)
    assert r1.status == EnrichmentStatus.OK

    e_404_no_dns = PassiveEnricher(
        enabled=True,
        dns_query_fn=lambda d, t: ({}, False, False),
        http_client_factory=lambda t: _MockHttpClient(lambda m, u: _MockStreamResponse(404, [b""])),  # type: ignore[arg-type, return-value]
    )
    r2 = e_404_no_dns.lookup("https://missing-rdap.com", user_opted_in=True)
    assert r2.status == EnrichmentStatus.NXDOMAIN

    # RDAP 500 -> ERROR
    e_500 = PassiveEnricher(
        enabled=True,
        dns_query_fn=lambda d, t: ({"A": ["93.184.216.34"]}, False, False),
        http_client_factory=lambda t: _MockHttpClient(lambda m, u: _MockStreamResponse(500, [b""])),  # type: ignore[arg-type, return-value]
    )
    r3 = e_500.lookup("https://err-500.com", user_opted_in=True)
    assert r3.status == EnrichmentStatus.ERROR
