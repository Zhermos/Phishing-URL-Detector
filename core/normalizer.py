"""Shared URL validation, RFC 3986 normalization, defang/re-fang, and offline eTLD+1 extraction."""

from __future__ import annotations

import ipaddress
import urllib.parse
from dataclasses import dataclass

import tldextract

from core.contracts import InputSource

MAX_URL_LENGTH = 2048
NORMALIZER_VERSION = "1.0.0"
PSL_SNAPSHOT_VERSION = f"bundled-psl-{getattr(tldextract, '__version__', 'unknown')}"

# Control characters, tabs/newlines, zero-width characters, and Unicode bidi overrides.
_DISALLOWED_UNICODE_POINTS: frozenset[int] = frozenset(
    list(range(0x00, 0x20))
    + [
        0x7F,
        0x200B,
        0x200C,
        0x200D,
        0x200E,
        0x200F,
        0x202A,
        0x202B,
        0x202C,
        0x202D,
        0x202E,
        0x2066,
        0x2067,
        0x2068,
        0x2069,
        0xFEFF,
    ]
)

_DISALLOWED_NON_HTTP_SCHEMES: frozenset[str] = frozenset(
    {
        "javascript",
        "data",
        "vbscript",
        "file",
        "mailto",
        "tel",
        "blob",
        "about",
        "ftp",
        "ftps",
        "ssh",
        "ws",
        "wss",
    }
)

# Offline-only TLD extractor using the bundled Public Suffix List (no network fetch).
_TLD_EXTRACTOR = tldextract.TLDExtract(
    suffix_list_urls=(),
    include_psl_private_domains=True,
)


@dataclass(frozen=True)
class ValidationError:
    """Structured validation error returned without echoing untrusted raw input."""

    error_code: str
    message_th: str
    message_en: str


@dataclass(frozen=True)
class NormalizedUrl:
    """Canonicalized representation of a validated URL."""

    original_scheme: str | None
    canonical_url: str
    host: str
    raw_host: str
    etld_plus_one: str
    subdomain: str
    suffix: str
    port: int | None
    has_userinfo: bool
    path: str
    query: str
    fragment: str
    has_punycode: bool
    has_non_ascii_host: bool
    is_ip_literal: bool
    ip_version: int | None
    is_shorthand_ip: bool
    canonical_ip: str | None
    defanged_url: str


def _contains_disallowed_chars(text: str) -> bool:
    return any(ord(ch) in _DISALLOWED_UNICODE_POINTS for ch in text)


def _refang_sample_url(raw_url: str) -> str:
    """Re-fang curated sample URLs solely inside the sample input adapter."""
    url = raw_url
    lower = url.lower()
    if lower.startswith("hxxps://"):
        url = "https://" + url[8:]
    elif lower.startswith("hxxp://"):
        url = "http://" + url[7:]
    elif lower.startswith("hxxps[:]//"):
        url = "https://" + url[10:]
    elif lower.startswith("hxxp[:]//"):
        url = "http://" + url[9:]
    url = url.replace("[.]", ".")
    return url


def defang_url(url: str) -> str:
    """Defang a URL into non-clickable text (hxxp://, hxxps://, [.]) in linear time."""
    if not url:
        return ""
    out = url
    lower = out.lower()
    if lower.startswith("https://"):
        out = "hxxps://" + out[8:]
    elif lower.startswith("http://"):
        out = "hxxp://" + out[7:]
    # Avoid double-wrapping already-defanged [.] sequences.
    parts = out.split("[.]")
    defanged_parts = [part.replace(".", "[.]") for part in parts]
    return "[.]".join(defanged_parts)


def _parse_shorthand_ipv4(host: str) -> tuple[str | None, bool]:
    """Detect standard or shorthand (decimal/hex/octal/1-3 part) IPv4 literals in linear time.

    Returns (canonical_ipv4, is_shorthand).
    """
    if not host or len(host) > 64:
        return None, False
    # Fast check: standard IPv4 via ipaddress first.
    try:
        ip_obj = ipaddress.IPv4Address(host)
        return str(ip_obj), False
    except ValueError:
        pass

    parts = host.split(".")
    if not (1 <= len(parts) <= 4):
        return None, False

    values: list[int] = []
    for part in parts:
        if not part:
            return None, False
        # Reject signs or underscores accepted by Python int().
        if part[0] in "+-" or "_" in part:
            return None, False
        try:
            if part.startswith(("0x", "0X")):
                if len(part) == 2:
                    return None, False
                val = int(part, 16)
            elif len(part) > 1 and part.startswith("0"):
                # Octal notation in inet_aton (all digits must be 0-7).
                if any(ch not in "01234567" for ch in part):
                    return None, False
                val = int(part, 8)
            else:
                if not part.isdigit():
                    return None, False
                val = int(part, 10)
        except ValueError:
            return None, False
        if val < 0:
            return None, False
        values.append(val)

    # POSIX inet_aton packing rules for 1, 2, 3, or 4 parts.
    num_parts = len(values)
    if num_parts == 1:
        packed = values[0]
        if packed > 0xFFFFFFFF:
            return None, False
    elif num_parts == 2:
        if values[0] > 0xFF or values[1] > 0xFFFFFF:
            return None, False
        packed = (values[0] << 24) | values[1]
    elif num_parts == 3:
        if values[0] > 0xFF or values[1] > 0xFF or values[2] > 0xFFFF:
            return None, False
        packed = (values[0] << 24) | (values[1] << 16) | values[2]
    else:
        if any(v > 0xFF for v in values):
            return None, False
        packed = (values[0] << 24) | (values[1] << 16) | (values[2] << 8) | values[3]

    return str(ipaddress.IPv4Address(packed)), True


def _detect_ip_literal(host: str) -> tuple[bool, int | None, bool, str | None]:
    """Return (is_ip_literal, ip_version, is_shorthand_ip, canonical_ip)."""
    if not host:
        return False, None, False, None

    # IPv6 literal (with or without brackets).
    candidate = host[1:-1] if (host.startswith("[") and host.endswith("]")) else host
    if ":" in candidate:
        try:
            ip6 = ipaddress.IPv6Address(candidate)
            return True, 6, False, str(ip6)
        except ValueError:
            return False, None, False, None

    canonical_v4, is_shorthand = _parse_shorthand_ipv4(candidate)
    if canonical_v4 is not None:
        return True, 4, is_shorthand, canonical_v4

    return False, None, False, None


class URLNormalizer:
    """Linear-time URL validator, RFC 3986 canonicalizer, and offline eTLD+1 extractor."""

    def extract_etld_plus_one(self, host: str) -> str:
        """Extract registrable domain (eTLD+1) using bundled PSL with private domains enabled.

        IP literals are returned as their canonical IP string.
        """
        cleaned = host.strip().lower().rstrip(".")
        if cleaned.startswith("www.") and cleaned.count(".") >= 2:
            cleaned = cleaned[4:]
        is_ip, _, _, canonical_ip = _detect_ip_literal(cleaned)
        if is_ip and canonical_ip is not None:
            return canonical_ip
        ext = _TLD_EXTRACTOR(cleaned)
        if ext.domain and ext.suffix:
            return f"{ext.domain}.{ext.suffix}"
        return cleaned

    def defang_url(self, url: str) -> str:
        """Defang a URL for safe non-clickable display."""
        return defang_url(url)

    def validate_and_normalize(
        self,
        raw_url: str,
        source: InputSource = "user",
    ) -> NormalizedUrl | ValidationError:
        """Validate and canonicalize a URL without ever truncating overlong input."""
        if not isinstance(raw_url, str):
            return ValidationError(
                error_code="invalid_type",
                message_th="รูปแบบข้อมูล URL ไม่ถูกต้อง กรุณากรอกข้อความ",
                message_en="Invalid URL input type; expected a string.",
            )

        if len(raw_url) > MAX_URL_LENGTH:
            return ValidationError(
                error_code="url_too_long",
                message_th=(
                    f"URL ยาวเกินกำหนด ({len(raw_url):,} ตัวอักษร) ระบบจำกัดไม่เกิน "
                    f"{MAX_URL_LENGTH:,} ตัวอักษรและไม่ตัดข้อความอัตโนมัติ"
                ),
                message_en=(
                    f"URL exceeds maximum length ({len(raw_url):,} chars). "
                    f"Inputs over {MAX_URL_LENGTH:,} chars are rejected and never truncated."
                ),
            )

        if _contains_disallowed_chars(raw_url):
            return ValidationError(
                error_code="disallowed_chars",
                message_th=(
                    "URL มีอักขระควบคุมหรืออักขระกำหนดทิศทางข้อความ (control/bidi) ที่ไม่อนุญาต"
                ),
                message_en=(
                    "URL contains disallowed control, zero-width, or bidirectional override characters."
                ),
            )

        stripped = raw_url.strip(" ")
        if not stripped:
            return ValidationError(
                error_code="empty_input",
                message_th="กรุณากรอก URL ก่อนเริ่มการวิเคราะห์",
                message_en="Please enter a URL before running analysis.",
            )

        working = _refang_sample_url(stripped) if source == "sample" else stripped
        if len(working) > MAX_URL_LENGTH:
            return ValidationError(
                error_code="url_too_long",
                message_th=f"URL ยาวเกินกำหนด ({MAX_URL_LENGTH:,} ตัวอักษร)",
                message_en=f"URL exceeds maximum length ({MAX_URL_LENGTH:,} chars).",
            )

        # Detect explicit scheme vs. scheme-less input (avoiding host:port ambiguity).
        original_scheme: str | None = None
        parse_target = working
        scheme_sep_idx = working.find("://")
        colon_idx = working.find(":")
        slash_idx = working.find("/")

        if scheme_sep_idx > 0:
            candidate_scheme = working[:scheme_sep_idx].lower()
            if all(ch.isalnum() or ch in "+-." for ch in candidate_scheme):
                if candidate_scheme not in ("http", "https"):
                    return ValidationError(
                        error_code="unsupported_scheme",
                        message_th="รองรับเฉพาะลิงก์ประเภท http:// และ https:// เท่านั้น",
                        message_en="Only http:// and https:// URLs are supported.",
                    )
                original_scheme = candidate_scheme
                parse_target = candidate_scheme + working[scheme_sep_idx:]
            else:
                return ValidationError(
                    error_code="malformed_url",
                    message_th="โครงสร้าง scheme ของ URL ไม่ถูกต้อง",
                    message_en="Malformed URL scheme.",
                )
        else:
            if colon_idx > 0 and (slash_idx == -1 or colon_idx < slash_idx):
                prefix = working[:colon_idx].lower()
                if prefix in _DISALLOWED_NON_HTTP_SCHEMES:
                    return ValidationError(
                        error_code="unsupported_scheme",
                        message_th="ไม่รองรับโปรโตคอลประเภทนี้ รองรับเฉพาะ http/https เท่านั้น",
                        message_en=f"Unsupported URL scheme '{prefix}:'. Only http/https URLs are supported.",
                    )
            # Prefix canonical placeholder strictly for structural parsing (excluded from ML features).
            parse_target = "http://" + working

        try:
            split = urllib.parse.urlsplit(parse_target)
        except ValueError:
            return ValidationError(
                error_code="malformed_url",
                message_th="ไม่สามารถแยกโครงสร้าง URL ได้ กรุณาตรวจสอบความถูกต้อง",
                message_en="Unable to parse URL structure.",
            )

        # Validate port cleanly (urlsplit.port raises ValueError on invalid port syntax/range).
        try:
            port = split.port
        except ValueError:
            return ValidationError(
                error_code="invalid_port",
                message_th="หมายเลขพอร์ตใน URL ไม่ถูกต้อง",
                message_en="Invalid port number in URL.",
            )

        if port is not None and not (1 <= port <= 65535):
            return ValidationError(
                error_code="invalid_port",
                message_th="หมายเลขพอร์ตใน URL อยู่นอกช่วง 1-65535",
                message_en="URL port number is out of valid range (1-65535).",
            )

        raw_hostname = split.hostname
        if not raw_hostname:
            return ValidationError(
                error_code="missing_host",
                message_th="ไม่พบชื่อโดเมนหรือโฮสต์ใน URL",
                message_en="Missing hostname in URL.",
            )

        # Reject whitespace or backslashes inside authority/host.
        if any(ch in split.netloc for ch in (" ", "\\")):
            return ValidationError(
                error_code="malformed_host",
                message_th="ชื่อโฮสต์มีอักขระที่ไม่ถูกต้อง (ช่องว่างหรือ backslash)",
                message_en="Hostname contains invalid characters (whitespace or backslash).",
            )

        # RFC 3986: lowercase hostname only; preserve path, query, and fragment case.
        raw_host = raw_hostname.lower().rstrip(".")
        if not raw_host:
            return ValidationError(
                error_code="missing_host",
                message_th="ไม่พบชื่อโดเมนที่ถูกต้องใน URL",
                message_en="Missing valid hostname in URL.",
            )

        # Capture raw Punycode / IDN markers BEFORE any IDNA decoding.
        labels = raw_host.split(".")
        has_punycode = any(label.startswith("xn--") for label in labels)
        has_non_ascii_host = any(ord(ch) > 127 for ch in raw_host)

        # Uniformly strip leading www. when there are at least 3 labels (preserve www.com).
        host = raw_host[4:] if (raw_host.startswith("www.") and len(labels) >= 3) else raw_host

        is_ip, ip_version, is_shorthand_ip, canonical_ip = _detect_ip_literal(host)

        if not is_ip:
            # Validate basic hostname syntax: must contain a dot or be a valid domain label.
            if ".." in host or host.startswith("."):
                return ValidationError(
                    error_code="malformed_host",
                    message_th="รูปแบบชื่อโดเมนไม่ถูกต้อง (มีจุดซ้อนกัน)",
                    message_en="Malformed hostname (empty or consecutive dot labels).",
                )
            if "." not in host:
                return ValidationError(
                    error_code="invalid_host",
                    message_th="กรุณาระบุชื่อโดเมนที่สมบูรณ์พร้อมส่วนขยาย (เช่น example.com)",
                    message_en="Please provide a complete hostname with a domain suffix (e.g., example.com).",
                )

        if is_ip and canonical_ip is not None:
            etld_plus_one = canonical_ip
            subdomain = ""
            suffix = ""
        else:
            ext = _TLD_EXTRACTOR(host)
            if ext.domain and ext.suffix:
                etld_plus_one = f"{ext.domain}.{ext.suffix}"
                subdomain = ext.subdomain
                suffix = ext.suffix
            else:
                etld_plus_one = host
                subdomain = ""
                suffix = ext.suffix

        has_userinfo = "@" in split.netloc
        path = split.path or ""
        query = split.query or ""
        fragment = split.fragment or ""

        # Scheme-free canonical URL for deduplication (host lowercased, path/query case preserved).
        host_for_canonical = f"[{canonical_ip}]" if (is_ip and ip_version == 6) else (
            canonical_ip if (is_ip and canonical_ip is not None) else host
        )
        port_part = f":{port}" if port is not None else ""
        query_part = f"?{query}" if query else ""
        canonical_url = f"{host_for_canonical}{port_part}{path}{query_part}"

        display_url = working
        return NormalizedUrl(
            original_scheme=original_scheme,
            canonical_url=canonical_url,
            host=canonical_ip if (is_ip and canonical_ip is not None) else host,
            raw_host=raw_host,
            etld_plus_one=etld_plus_one,
            subdomain=subdomain,
            suffix=suffix,
            port=port,
            has_userinfo=has_userinfo,
            path=path,
            query=query,
            fragment=fragment,
            has_punycode=has_punycode,
            has_non_ascii_host=has_non_ascii_host,
            is_ip_literal=is_ip,
            ip_version=ip_version,
            is_shorthand_ip=is_shorthand_ip,
            canonical_ip=canonical_ip,
            defanged_url=defang_url(display_url),
        )
