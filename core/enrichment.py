"""Opt-in hardened passive eTLD+1 DNS + allowlisted HTTPS RDAP enricher."""

from __future__ import annotations

import ipaddress
import json
import os
import threading
import time
import urllib.parse
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import replace
from typing import Any

import dns.exception
import dns.resolver
import httpx

from core.contracts import (
    EnrichmentResult,
    EnrichmentStatus,
    InputSource,
    map_status_to_ui_state,
)
from core.logging_utils import log_enrichment_event
from core.normalizer import URLNormalizer, ValidationError

# Static, version-controlled IANA-derived HTTPS RDAP base URL allowlist (no runtime bootstrap fetch).
# Note: .th / .co.th / .ac.th / .go.th are intentionally absent -> explicit unsupported_tld.
RDAP_ALLOWLIST: dict[str, str] = {
    "com": "https://rdap.verisign.com/com/v1/domain/",
    "net": "https://rdap.verisign.com/net/v1/domain/",
    "org": "https://rdap.publicinterestregistry.org/rdap/domain/",
    "app": "https://pubapi.registry.google/rdap/domain/",
    "dev": "https://pubapi.registry.google/rdap/domain/",
    "page": "https://pubapi.registry.google/rdap/domain/",
    "io": "https://rdap.identitydigital.services/rdap/domain/",
    "info": "https://rdap.identitydigital.services/rdap/domain/",
    "co": "https://rdap.registry.co/rdap/domain/",
    "me": "https://rdap.identitydigital.services/rdap/domain/",
    "xyz": "https://rdap.centralnic.com/xyz/domain/",
    "online": "https://rdap.centralnic.com/online/domain/",
    "site": "https://rdap.centralnic.com/site/domain/",
    "shop": "https://rdap.centralnic.com/shop/domain/",
    "icu": "https://rdap.centralnic.com/icu/domain/",
    "club": "https://rdap.nic.club/domain/",
    "top": "https://rdap.zdnsgtld.com/top/domain/",
    "uk": "https://rdap.nominet.uk/uk/domain/",
    "co.uk": "https://rdap.nominet.uk/uk/domain/",
    "au": "https://rdap.auda.org.au/domain/",
    "com.au": "https://rdap.auda.org.au/domain/",
    "ca": "https://rdap.ca.fury.ca/rdap/domain/",
    "fr": "https://rdap.nic.fr/domain/",
    "nl": "https://rdap.sidn.nl/domain/",
    "ch": "https://rdap.nic.ch/domain/",
    "edu": "https://rdap.educause.edu/domain/",
    "gov": "https://rdap.nic.gov/domain/",
}

DEFAULT_MAX_CONCURRENCY = 4
DEFAULT_TOTAL_BUDGET_S = 2.5
DEFAULT_DNS_LIFETIME_S = 1.5
DEFAULT_MAX_RDAP_BYTES = 65_536  # 64 KB hard response cap
DEFAULT_CACHE_MAXSIZE = 512
DEFAULT_POSITIVE_TTL_S = 1800.0
DEFAULT_NEGATIVE_TTL_S = 120.0
DEFAULT_CB_FAILURE_THRESHOLD = 3
DEFAULT_CB_COOLDOWN_S = 120.0

_POSITIVE_CACHE_STATUSES: frozenset[EnrichmentStatus] = frozenset(
    {
        EnrichmentStatus.OK,
        EnrichmentStatus.NXDOMAIN,
        EnrichmentStatus.UNSUPPORTED_TLD,
    }
)
_NEGATIVE_CACHE_STATUSES: frozenset[EnrichmentStatus] = frozenset(
    {
        EnrichmentStatus.RATE_LIMITED,
        EnrichmentStatus.TIMEOUT,
    }
)


def is_public_global_ip(raw_ip: str) -> bool:
    """Validate an IP string using ipaddress.is_global, unwrapping IPv4-mapped IPv6 addresses."""
    try:
        ip_obj = ipaddress.ip_address(raw_ip.strip())
    except ValueError:
        return False
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped
    return bool(ip_obj.is_global)


def parse_enable_flag(raw_value: object, default: bool = True) -> bool:
    """Parse boolean feature flag from secrets or environment variables."""
    if raw_value is None:
        return default
    if isinstance(raw_value, bool):
        return raw_value
    text = str(raw_value).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off"):
        return False
    return default


class LRUTTLCache:
    """Thread-safe bounded LRU cache with distinct positive and negative TTLs."""

    def __init__(
        self,
        *,
        maxsize: int = DEFAULT_CACHE_MAXSIZE,
        positive_ttl_s: float = DEFAULT_POSITIVE_TTL_S,
        negative_ttl_s: float = DEFAULT_NEGATIVE_TTL_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._maxsize = max(1, int(maxsize))
        self._positive_ttl_s = float(positive_ttl_s)
        self._negative_ttl_s = float(negative_ttl_s)
        self._clock = clock
        self._lock = threading.Lock()
        self._store: OrderedDict[str, tuple[float, EnrichmentResult]] = OrderedDict()

    def get(self, key: str) -> EnrichmentResult | None:
        now = self._clock()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if now >= expires_at:
                del self._store[key]
                return None
            self._store.move_to_end(key)
            return value

    def set(self, key: str, value: EnrichmentResult) -> None:
        if value.status in _POSITIVE_CACHE_STATUSES:
            ttl = self._positive_ttl_s
        elif value.status in _NEGATIVE_CACHE_STATUSES:
            ttl = self._negative_ttl_s
        else:
            return
        expires_at = self._clock() + ttl
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = (expires_at, value)
            while len(self._store) > self._maxsize:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)


class HostCircuitBreaker:
    """Thread-safe per-RDAP-host circuit breaker failing fast during upstream cooldown."""

    def __init__(
        self,
        *,
        failure_threshold: int = DEFAULT_CB_FAILURE_THRESHOLD,
        cooldown_s: float = DEFAULT_CB_COOLDOWN_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._threshold = max(1, int(failure_threshold))
        self._cooldown_s = float(cooldown_s)
        self._clock = clock
        self._lock = threading.Lock()
        self._failures: dict[str, int] = {}
        self._open_until: dict[str, float] = {}

    def is_open(self, host: str) -> bool:
        now = self._clock()
        with self._lock:
            until = self._open_until.get(host)
            if until is None:
                return False
            if now < until:
                return True
            # Cooldown expired: close breaker and allow half-open probe.
            del self._open_until[host]
            self._failures[host] = 0
            return False

    def record_success(self, host: str) -> None:
        with self._lock:
            self._failures[host] = 0
            self._open_until.pop(host, None)

    def record_failure(self, host: str) -> None:
        now = self._clock()
        with self._lock:
            count = self._failures.get(host, 0) + 1
            self._failures[host] = count
            if count >= self._threshold:
                self._open_until[host] = now + self._cooldown_s


def _extract_rdap_fields(payload: dict[str, Any]) -> tuple[str | None, str | None]:
    """Extract registration creation timestamp and registrar name from RDAP JSON."""
    created_at: str | None = None
    events = payload.get("events")
    if isinstance(events, list):
        for event in events:
            if not isinstance(event, dict):
                continue
            action = str(event.get("eventAction", "")).lower()
            if action in ("registration", "registered"):
                date_val = event.get("eventDate")
                if isinstance(date_val, str) and date_val.strip():
                    created_at = date_val.strip()[:64]
                    break

    registrar: str | None = None
    entities = payload.get("entities")
    if isinstance(entities, list):
        for entity in entities:
            if not isinstance(entity, dict):
                continue
            roles = entity.get("roles")
            if not isinstance(roles, list) or "registrar" not in [str(r).lower() for r in roles]:
                continue
            vcard = entity.get("vcardArray")
            if isinstance(vcard, list) and len(vcard) >= 2 and isinstance(vcard[1], list):
                for item in vcard[1]:
                    if isinstance(item, list) and len(item) >= 4 and str(item[0]).lower() == "fn":
                        val = item[3]
                        if isinstance(val, str) and val.strip():
                            registrar = val.strip()[:120]
                            break
            if registrar:
                break
            handle = entity.get("handle")
            if isinstance(handle, str) and handle.strip():
                registrar = handle.strip()[:120]
                break

    return created_at, registrar


def _default_dns_query(domain: str, lifetime_s: float) -> tuple[dict[str, list[str]], bool, bool]:
    """Resolve A/AAAA/NS/MX/TXT records for eTLD+1 via dnspython.

    Returns (records_by_type, saw_nxdomain, saw_timeout).
    """
    resolver = dns.resolver.Resolver()
    resolver.timeout = min(1.0, max(0.2, lifetime_s))
    resolver.lifetime = max(0.2, lifetime_s)

    records: dict[str, list[str]] = {}
    saw_nxdomain = False
    saw_timeout = False
    deadline = time.monotonic() + lifetime_s

    for rtype in ("A", "AAAA", "NS", "MX", "TXT"):
        remaining = deadline - time.monotonic()
        if remaining <= 0.05:
            saw_timeout = True
            break
        try:
            answer = resolver.resolve(domain, rtype, lifetime=remaining)
            items = [rdata.to_text().strip('"')[:200] for rdata in answer][:10]
            if items:
                records[rtype] = items
        except dns.resolver.NXDOMAIN:
            saw_nxdomain = True
            break
        except (dns.resolver.NoAnswer, dns.resolver.NoNameservers):
            continue
        except (dns.resolver.LifetimeTimeout, dns.exception.Timeout):
            saw_timeout = True
            break
        except dns.exception.DNSException:
            continue

    return records, saw_nxdomain, saw_timeout


def _make_result(
    status: EnrichmentStatus,
    *,
    dns_records: dict[str, list[str]] | None = None,
    domain_created_at: str | None = None,
    registrar: str | None = None,
    cached: bool = False,
    elapsed_ms: float = 0.0,
    note_th: str | None = None,
    note_en: str | None = None,
) -> EnrichmentResult:
    return EnrichmentResult(
        status=status,
        ui_state=map_status_to_ui_state(status),
        dns_records=dns_records or {},
        domain_created_at=domain_created_at,
        registrar=registrar,
        cached=cached,
        elapsed_ms=round(float(elapsed_ms), 3),
        note_th=note_th,
        note_en=note_en,
    )


class PassiveEnricher:
    """Opt-in passive eTLD+1 DNS + allowlisted HTTPS RDAP enricher with SSRF & availability controls."""

    def __init__(
        self,
        *,
        enabled: bool | None = None,
        normalizer: URLNormalizer | None = None,
        dns_query_fn: Callable[[str, float], tuple[dict[str, list[str]], bool, bool]] | None = None,
        http_client_factory: Callable[[float], httpx.Client] | None = None,
        cache: LRUTTLCache | None = None,
        circuit_breaker: HostCircuitBreaker | None = None,
        clock: Callable[[], float] = time.monotonic,
        max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
        total_budget_s: float = DEFAULT_TOTAL_BUDGET_S,
        dns_lifetime_s: float = DEFAULT_DNS_LIFETIME_S,
        max_rdap_bytes: int = DEFAULT_MAX_RDAP_BYTES,
    ) -> None:
        if enabled is None:
            enabled = parse_enable_flag(os.environ.get("ENABLE_PASSIVE_ENRICHMENT"), default=True)
        self._enabled = bool(enabled)
        self._normalizer = normalizer or URLNormalizer()
        self._dns_query_fn = dns_query_fn or _default_dns_query
        self._http_client_factory = http_client_factory or self._default_http_client
        self._clock = clock
        self._cache = cache if cache is not None else LRUTTLCache(clock=clock)
        self._circuit_breaker = (
            circuit_breaker if circuit_breaker is not None else HostCircuitBreaker(clock=clock)
        )
        self._max_concurrency = max(1, int(max_concurrency))
        self._total_budget_s = float(total_budget_s)
        self._dns_lifetime_s = float(dns_lifetime_s)
        self._max_rdap_bytes = int(max_rdap_bytes)
        self._semaphore = threading.BoundedSemaphore(self._max_concurrency)
        self._executor = ThreadPoolExecutor(
            max_workers=self._max_concurrency,
            thread_name_prefix="passive_enrich",
        )

    @staticmethod
    def _default_http_client(timeout_s: float) -> httpx.Client:
        return httpx.Client(
            follow_redirects=False,
            verify=True,
            timeout=httpx.Timeout(timeout_s),
            headers={
                "Accept": "application/rdap+json, application/json",
                "User-Agent": "PhishingURLDetector-PassiveRDAP/1.0",
            },
        )

    def is_enabled(self) -> bool:
        """Return whether passive enrichment is globally allowed."""
        return self._enabled

    def lookup(
        self,
        raw_url: str,
        *,
        source: InputSource = "user",
        user_opted_in: bool = False,
    ) -> EnrichmentResult:
        """Perform opt-in eTLD+1 passive DNS + allowlisted HTTPS RDAP lookup."""
        t0 = self._clock()
        if not self._enabled or not user_opted_in:
            return _make_result(
                EnrichmentStatus.DISABLED,
                elapsed_ms=(self._clock() - t0) * 1000.0,
                note_th="ปิดการค้นหา DNS/RDAP อยู่ (จะไม่มีการเชื่อมต่อเครือข่ายจนกว่าจะกดเปิด)",
                note_en="Passive DNS/RDAP lookup is disabled (zero network calls until opted in).",
            )

        norm = self._normalizer.validate_and_normalize(raw_url, source=source)
        if isinstance(norm, ValidationError):
            return _make_result(
                EnrichmentStatus.INVALID_INPUT,
                elapsed_ms=(self._clock() - t0) * 1000.0,
                note_th="ไม่สามารถตรวจสอบข้อมูลโดเมนได้เนื่องจากรูปแบบ URL ไม่ถูกต้อง",
                note_en="Cannot enrich malformed URL input.",
            )

        if norm.is_ip_literal:
            res = _make_result(
                EnrichmentStatus.SSRF_BLOCKED,
                elapsed_ms=(self._clock() - t0) * 1000.0,
                note_th="ข้ามการค้นหา DNS/RDAP สำหรับ IP โดยตรงเพื่อป้องกัน SSRF และ PTR beacon",
                note_en="Skipped DNS/RDAP lookup for raw IP literal to prevent SSRF/PTR beacons.",
            )
            log_enrichment_event(
                etld_plus_one=norm.etld_plus_one,
                status=res.status.value,
                cached=False,
                elapsed_ms=res.elapsed_ms,
            )
            return res

        domain = norm.etld_plus_one
        suffix = norm.suffix.lower()

        cached_result = self._cache.get(domain)
        if cached_result is not None:
            elapsed_ms = (self._clock() - t0) * 1000.0
            hit = replace(cached_result, cached=True, elapsed_ms=round(elapsed_ms, 3))
            log_enrichment_event(
                etld_plus_one=domain,
                status=hit.status.value,
                cached=True,
                elapsed_ms=hit.elapsed_ms,
            )
            return hit

        acquired = self._semaphore.acquire(timeout=min(0.25, self._total_budget_s))
        if not acquired:
            elapsed_ms = (self._clock() - t0) * 1000.0
            res = _make_result(
                EnrichmentStatus.RATE_LIMITED,
                elapsed_ms=elapsed_ms,
                note_th="ระบบมีคำขอค้นหา DNS/RDAP พร้อมกันเกินขีดจำกัด กรุณาลองใหม่ภายหลัง",
                note_en="Passive lookup concurrency limit reached; please retry shortly.",
            )
            log_enrichment_event(
                etld_plus_one=domain,
                status=res.status.value,
                cached=False,
                elapsed_ms=res.elapsed_ms,
            )
            return res

        try:
            future = self._executor.submit(self._run_lookup_worker, domain, suffix, t0)
            remaining = max(0.05, self._total_budget_s - (self._clock() - t0))
            try:
                result = future.result(timeout=remaining)
            except FuturesTimeoutError:
                elapsed_ms = (self._clock() - t0) * 1000.0
                result = _make_result(
                    EnrichmentStatus.TIMEOUT,
                    elapsed_ms=elapsed_ms,
                    note_th="การค้นหา DNS/RDAP เกินเวลาที่กำหนด (2.5 วินาที)",
                    note_en="Passive DNS/RDAP lookup exceeded the 2.5s combined timeout budget.",
                )
        finally:
            self._semaphore.release()

        self._cache.set(domain, result)
        log_enrichment_event(
            etld_plus_one=domain,
            status=result.status.value,
            cached=False,
            elapsed_ms=result.elapsed_ms,
        )
        return result

    def _run_lookup_worker(self, domain: str, suffix: str, t0: float) -> EnrichmentResult:
        # 1) Passive eTLD+1 DNS lookup
        dns_budget = min(self._dns_lifetime_s, max(0.1, self._total_budget_s - (self._clock() - t0)))
        dns_records, saw_nxdomain, dns_timeout = self._dns_query_fn(domain, dns_budget)

        # SSRF defense: validate every resolved A / AAAA IP address with ipaddress.is_global.
        for rtype in ("A", "AAAA"):
            for ip_str in dns_records.get(rtype, []):
                if not is_public_global_ip(ip_str):
                    return _make_result(
                        EnrichmentStatus.SSRF_BLOCKED,
                        elapsed_ms=(self._clock() - t0) * 1000.0,
                        note_th=(
                            "บล็อกผลลัพธ์เนื่องจากโดเมนชี้ไปยัง IP ภายใน/ไม่เป็นสาธารณะ (non-global IP)"
                        ),
                        note_en=(
                            "Blocked enrichment because resolved DNS IP failed public is_global check."
                        ),
                    )

        if saw_nxdomain and not dns_records:
            return _make_result(
                EnrichmentStatus.NXDOMAIN,
                elapsed_ms=(self._clock() - t0) * 1000.0,
                note_th="ไม่พบระเบียน DNS ของโดเมนนี้ (NXDOMAIN)",
                note_en="Domain does not exist in DNS (NXDOMAIN).",
            )

        # 2) Allowlisted HTTPS RDAP lookup (no runtime IANA bootstrap fetch)
        rdap_base = RDAP_ALLOWLIST.get(suffix)
        if rdap_base is None:
            return _make_result(
                EnrichmentStatus.UNSUPPORTED_TLD,
                dns_records=dns_records,
                elapsed_ms=(self._clock() - t0) * 1000.0,
                note_th=(
                    f"นามสกุลโดเมน .{suffix or 'unknown'} (เช่น .th/.co.th) "
                    "ไม่มีปลายทาง HTTPS RDAP มาตรฐานในรายการอนุญาต จึงไม่สามารถดึงวันจดทะเบียนโดเมนได้"
                ),
                note_en=(
                    f"TLD '.{suffix or 'unknown'}' has no allowlisted IANA HTTPS RDAP endpoint "
                    "(e.g., .th/.co.th); domain registration age is unavailable."
                ),
            )

        remaining = self._total_budget_s - (self._clock() - t0)
        if remaining <= 0.1:
            if dns_records:
                return _make_result(
                    EnrichmentStatus.OK,
                    dns_records=dns_records,
                    elapsed_ms=(self._clock() - t0) * 1000.0,
                    note_th="ได้ข้อมูล DNS แล้ว แต่เวลาไม่เพียงพอสำหรับการค้นหา RDAP",
                    note_en="DNS records retrieved, but combined budget elapsed before RDAP.",
                )
            return _make_result(
                EnrichmentStatus.TIMEOUT,
                elapsed_ms=(self._clock() - t0) * 1000.0,
                note_th="การค้นหา DNS/RDAP เกินเวลาที่กำหนด (2.5 วินาที)",
                note_en="Passive DNS/RDAP lookup exceeded the 2.5s budget.",
            )

        rdap_host = urllib.parse.urlsplit(rdap_base).hostname or ""
        if self._circuit_breaker.is_open(rdap_host):
            return _make_result(
                EnrichmentStatus.RATE_LIMITED,
                dns_records=dns_records,
                elapsed_ms=(self._clock() - t0) * 1000.0,
                note_th="เซิร์ฟเวอร์ RDAP ปลายทางอยู่ในช่วงพักชั่วคราว (Circuit Breaker Open)",
                note_en="Upstream RDAP host circuit breaker is open; failing fast during cooldown.",
            )

        rdap_url = f"{rdap_base}{urllib.parse.quote(domain, safe='')}"
        return self._query_rdap(
            rdap_url=rdap_url,
            rdap_host=rdap_host,
            dns_records=dns_records,
            dns_timeout=dns_timeout,
            timeout_s=remaining,
            t0=t0,
        )

    def _query_rdap(
        self,
        *,
        rdap_url: str,
        rdap_host: str,
        dns_records: dict[str, list[str]],
        dns_timeout: bool,
        timeout_s: float,
        t0: float,
    ) -> EnrichmentResult:
        try:
            with self._http_client_factory(timeout_s) as client, client.stream(
                "GET", rdap_url
            ) as resp:
                status_code = resp.status_code

                # Reject all HTTP redirects (follow_redirects=False) to prevent pivoting.
                if 300 <= status_code < 400:
                    self._circuit_breaker.record_failure(rdap_host)
                    return _make_result(
                        EnrichmentStatus.ERROR,
                        dns_records=dns_records,
                        elapsed_ms=(self._clock() - t0) * 1000.0,
                        note_th="ปฏิเสธคำตอบ RDAP ที่พยายามเปลี่ยนเส้นทาง (Redirect blocked)",
                        note_en="Rejected RDAP HTTP redirect to prevent arbitrary host pivoting.",
                    )

                if status_code == 429:
                    self._circuit_breaker.record_failure(rdap_host)
                    return _make_result(
                        EnrichmentStatus.RATE_LIMITED,
                        dns_records=dns_records,
                        elapsed_ms=(self._clock() - t0) * 1000.0,
                        note_th="เซิร์ฟเวอร์ RDAP จำกัดอัตราการเรียกใช้งานชั่วคราว (HTTP 429)",
                        note_en="Upstream RDAP server rate-limited the request (HTTP 429).",
                    )

                if status_code == 404:
                    self._circuit_breaker.record_success(rdap_host)
                    if not dns_records:
                        return _make_result(
                            EnrichmentStatus.NXDOMAIN,
                            elapsed_ms=(self._clock() - t0) * 1000.0,
                            note_th="ไม่พบข้อมูลโดเมนในระบบ RDAP (HTTP 404)",
                            note_en="Domain not found in RDAP registry (HTTP 404).",
                        )
                    return _make_result(
                        EnrichmentStatus.OK,
                        dns_records=dns_records,
                        elapsed_ms=(self._clock() - t0) * 1000.0,
                        note_th="พบระเบียน DNS แต่ไม่พบข้อมูลจดทะเบียนใน RDAP (HTTP 404)",
                        note_en="DNS records found, but RDAP returned 404 for registration metadata.",
                    )

                if status_code != 200:
                    self._circuit_breaker.record_failure(rdap_host)
                    return _make_result(
                        EnrichmentStatus.ERROR,
                        dns_records=dns_records,
                        elapsed_ms=(self._clock() - t0) * 1000.0,
                        note_th=f"เซิร์ฟเวอร์ RDAP ตอบกลับสถานะผิดปกติ (HTTP {status_code})",
                        note_en=f"Upstream RDAP returned unexpected HTTP {status_code}.",
                    )

                # Enforce strict 64 KB streaming byte cap.
                chunks: list[bytes] = []
                total_bytes = 0
                for chunk in resp.iter_bytes():
                    total_bytes += len(chunk)
                    if total_bytes > self._max_rdap_bytes:
                        self._circuit_breaker.record_failure(rdap_host)
                        return _make_result(
                            EnrichmentStatus.ERROR,
                            dns_records=dns_records,
                            elapsed_ms=(self._clock() - t0) * 1000.0,
                            note_th="ปฏิเสธข้อมูล RDAP เนื่องจากขนาดเกิน 64 KB",
                            note_en="Rejected oversized RDAP response exceeding the 64 KB limit.",
                        )
                    chunks.append(chunk)

                raw_body = b"".join(chunks)
                payload = json.loads(raw_body.decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("RDAP JSON root is not an object")

                created_at, registrar = _extract_rdap_fields(payload)
                self._circuit_breaker.record_success(rdap_host)
                return _make_result(
                    EnrichmentStatus.OK,
                    dns_records=dns_records,
                    domain_created_at=created_at,
                    registrar=registrar,
                    elapsed_ms=(self._clock() - t0) * 1000.0,
                    note_th="ดึงข้อมูล DNS และ RDAP ของโดเมนหลัก (eTLD+1) สำเร็จ",
                    note_en="Passive eTLD+1 DNS and allowlisted HTTPS RDAP lookup succeeded.",
                )
        except httpx.TimeoutException:
            self._circuit_breaker.record_failure(rdap_host)
            return _make_result(
                EnrichmentStatus.TIMEOUT,
                dns_records=dns_records,
                elapsed_ms=(self._clock() - t0) * 1000.0,
                note_th="การเชื่อมต่อ RDAP หมดเวลาก่อนได้รับคำตอบ",
                note_en="HTTPS RDAP request timed out.",
            )
        except (httpx.HTTPError, ValueError, UnicodeDecodeError):
            self._circuit_breaker.record_failure(rdap_host)
            if dns_timeout and not dns_records:
                return _make_result(
                    EnrichmentStatus.TIMEOUT,
                    elapsed_ms=(self._clock() - t0) * 1000.0,
                    note_th="การค้นหา DNS และ RDAP หมดเวลา",
                    note_en="Both DNS and RDAP lookups timed out.",
                )
            return _make_result(
                EnrichmentStatus.ERROR,
                dns_records=dns_records,
                elapsed_ms=(self._clock() - t0) * 1000.0,
                note_th="เกิดข้อผิดพลาดระหว่างเชื่อมต่อ HTTPS RDAP (เช่น TLS หรือรูปแบบข้อมูล)",
                note_en="HTTPS RDAP lookup failed (TLS, network, or malformed JSON error).",
            )
