"""Shared linear-time lexical, structural, and char n-gram URL feature extractor."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Sequence

import numpy as np

from core.ngram import NGRAM_VERSION
from core.normalizer import NORMALIZER_VERSION, PSL_SNAPSHOT_VERSION, NormalizedUrl

EXTRACTOR_VERSION = "1.3.0"
FEATURE_SCHEMA_VERSION = "1.3.0"

ALL_FEATURE_GROUPS: tuple[str, ...] = (
    "host_domain",
    "char_entropy",
    "keyword_brand",
    "path_security",
    "path_query",
    "char_ngram",
)

FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "host_domain": (
        "host_length",
        "etld1_length",
        "subdomain_length",
        "subdomain_depth",
        "host_label_count",
        "max_label_length",
        "tld_length",
        "is_institutional_tld",
        "is_official_brand_root",
        "is_clean_docs_subdomain",
        "is_ip_literal",
        "is_shorthand_ip",
        "has_non_standard_port",
        "has_userinfo",
        "has_punycode_or_idn",
        "has_suspicious_tld",
        "is_free_hosting_suffix",
    ),
    "char_entropy": (
        "host_entropy",
        "host_digit_ratio",
        "host_hyphen_count",
        "host_digit_count",
        "host_max_char_run",
        "host_vowel_ratio",
        "host_max_consonant_run",
        "host_hex_token_ratio",
    ),
    "keyword_brand": (
        "host_keyword_count",
        "brand_in_subdomain",
        "brand_typosquat_etld1",
        "has_brand_plus_risk_signal",
    ),
    "path_security": (
        "path_query_keyword_count",
        "path_query_percent_encoding_ratio",
        "path_uppercase_ratio",
        "path_digit_ratio",
        "path_max_segment_length",
        "has_suspicious_file_ext",
        "has_redirect_or_obfuscation",
        "has_wp_or_cms_path",
        "has_tilde_in_path",
        "brand_in_path_outside_etld1",
        "has_opaque_resource_id_path",
    ),
    "path_query": (
        "path_length",
        "path_depth",
        "query_length",
        "query_param_count",
        "path_query_entropy",
    ),
    "char_ngram": (
        "ngram_host_logit",
        "ngram_url_logit",
    ),
}

FEATURE_NAMES: tuple[str, ...] = tuple(
    name for group in ALL_FEATURE_GROUPS for name in FEATURE_GROUPS[group]
)

# Trusted institutional, academic, and government suffixes (strictly gated registries).
_INSTITUTIONAL_TLDS: frozenset[str] = frozenset(
    {
        "gov",
        "edu",
        "mil",
        "int",
        "ac.th",
        "go.th",
        "or.th",
        "ac.uk",
        "gov.uk",
        "edu.au",
        "gov.au",
        "ac.jp",
        "go.jp",
        "edu.sg",
        "gov.sg",
    }
)

_SUSPICIOUS_TLDS: frozenset[str] = frozenset(
    {
        "tk",
        "ml",
        "ga",
        "cf",
        "gq",
        "xyz",
        "top",
        "club",
        "work",
        "click",
        "link",
        "buzz",
        "icu",
        "monster",
        "rest",
        "cfd",
        "sbs",
        "pw",
        "cc",
        "ru",
        "cn",
        "info",
        "online",
        "site",
        "live",
        "vip",
        "shop",
        "cyou",
        "loan",
        "win",
        "bid",
        "stream",
    }
)

# Frequently abused app/dynamic-DNS free-hosting suffixes.
# Legacy blogging platforms (blogspot.com, wordpress.com, weebly.com, wixsite.com) are intentionally
# excluded because historical Kaggle datasets contain overwhelmingly benign blogs on those suffixes.
_FREE_HOSTING_SUFFIXES: frozenset[str] = frozenset(
    {
        "vercel.app",
        "pages.dev",
        "github.io",
        "netlify.app",
        "web.app",
        "firebaseapp.com",
        "herokuapp.com",
        "duckdns.org",
        "ngrok.io",
        "ngrok-free.app",
        "000webhostapp.com",
        "glitch.me",
        "replit.dev",
        "workers.dev",
        "azurewebsites.net",
        "surge.sh",
    }
)

_CREDENTIAL_KEYWORDS: tuple[str, ...] = (
    "login",
    "signin",
    "verify",
    "verification",
    "secure",
    "security",
    "account",
    "update",
    "confirm",
    "banking",
    "bank",
    "wallet",
    "password",
    "passwd",
    "support",
    "recover",
    "recovery",
    "unlock",
    "suspend",
    "alert",
    "billing",
    "invoice",
    "auth",
    "oauth",
    "sso",
    "webscr",
    "bonus",
    "claim",
    "reward",
)

# Global and Thai banking, e-wallet, delivery, telecom, and public-service brand tokens.
_BRAND_TOKENS: dict[str, frozenset[str]] = {
    "paypal": frozenset({"paypal"}),
    "apple": frozenset({"apple", "icloud"}),
    "icloud": frozenset({"icloud", "apple"}),
    "microsoft": frozenset({"microsoft", "microsoftonline", "live", "office", "outlook"}),
    "office365": frozenset({"office", "office365", "microsoft"}),
    "outlook": frozenset({"outlook", "live", "microsoft"}),
    "onedrive": frozenset({"onedrive", "live", "microsoft"}),
    "google": frozenset({"google", "googleapis", "googleusercontent"}),
    "gmail": frozenset({"gmail", "google"}),
    "amazon": frozenset({"amazon", "amazonaws"}),
    "netflix": frozenset({"netflix"}),
    "facebook": frozenset({"facebook", "fb", "meta"}),
    "instagram": frozenset({"instagram"}),
    "whatsapp": frozenset({"whatsapp"}),
    "linkedin": frozenset({"linkedin"}),
    "dropbox": frozenset({"dropbox"}),
    "dhl": frozenset({"dhl"}),
    "fedex": frozenset({"fedex"}),
    "usps": frozenset({"usps"}),
    "chase": frozenset({"chase"}),
    "wellsfargo": frozenset({"wellsfargo"}),
    "citibank": frozenset({"citibank", "citi"}),
    "hsbc": frozenset({"hsbc"}),
    "binance": frozenset({"binance"}),
    "coinbase": frozenset({"coinbase"}),
    "metamask": frozenset({"metamask"}),
    "steam": frozenset({"steampowered", "steamcommunity"}),
    "adobe": frozenset({"adobe"}),
    "docusign": frozenset({"docusign"}),
    "github": frozenset({"github"}),
    # Thai banking, e-wallet, delivery, telecom, and government portals
    "kbank": frozenset({"kasikornbank", "kbank"}),
    "kasikorn": frozenset({"kasikornbank"}),
    "kasikornbank": frozenset({"kasikornbank"}),
    "scb": frozenset({"scb", "scbeasy", "scbtechx"}),
    "scbeasy": frozenset({"scbeasy", "scb"}),
    "bangkokbank": frozenset({"bangkokbank"}),
    "bualuang": frozenset({"bangkokbank", "bualuang"}),
    "krungthai": frozenset({"krungthai", "ktb"}),
    "ktb": frozenset({"ktb", "krungthai"}),
    "krungsri": frozenset({"krungsri"}),
    "ttbbank": frozenset({"ttbbank"}),
    "gsb": frozenset({"gsb"}),
    "baac": frozenset({"baac"}),
    "truemoney": frozenset({"truemoney"}),
    "promptpay": frozenset({"promptpay"}),
    "thaipost": frozenset({"thailandpost", "thaipost"}),
    "thailandpost": frozenset({"thailandpost"}),
    "kerryexpress": frozenset({"kerryexpress"}),
    "flashexpress": frozenset({"flashexpress"}),
    "shopee": frozenset({"shopee"}),
    "lazada": frozenset({"lazada"}),
    "linepay": frozenset({"line"}),
    "paotang": frozenset({"krungthai", "paotang"}),
}

_SUSPICIOUS_EXTENSIONS: tuple[str, ...] = (
    ".php",
    ".exe",
    ".zip",
    ".rar",
    ".apk",
    ".scr",
    ".cgi",
    ".asp",
    ".aspx",
    ".jsp",
)

_CMS_COMPROMISE_MARKERS: tuple[str, ...] = (
    "wp-content/",
    "wp-includes/",
    "wp-admin/",
    "components/com_",
    "modules/mod_",
)

_REDIRECT_MARKERS: tuple[str, ...] = (
    "redirect=",
    "url=",
    "next=",
    "goto=",
    "return=",
    "redir=",
    "continue=",
    "target=",
    "dest=",
)

# Common path prefixes for cloud document / workspace / media resource IDs (excluding form lures).
_CLOUD_RESOURCE_PREFIXES: frozenset[str] = frozenset(
    {
        "document",
        "spreadsheets",
        "presentation",
        "folders",
        "file",
        "files",
        "drive",
        "blob",
        "tree",
        "commit",
        "pull",
        "issues",
        "watch",
        "abs",
        "wiki",
    }
)

# Public code/wiki/Q&A/package platforms where brand names legitimately appear in paths.
_OPEN_PLATFORM_HOSTS: frozenset[str] = frozenset(
    {
        "github.com",
        "gitlab.com",
        "bitbucket.org",
        "stackoverflow.com",
        "wikipedia.org",
        "arxiv.org",
        "kaggle.com",
        "pypi.org",
        "npmjs.com",
    }
)

# Documentation/developer/support subdomains (only credited when zero credential lures exist).
_CLEAN_DOCS_SUBDOMAINS: frozenset[str] = frozenset(
    {
        "docs",
        "doc",
        "developer",
        "developers",
        "dev",
        "learn",
        "support",
        "help",
        "wiki",
        "status",
    }
)

_ALL_OFFICIAL_BRAND_SLDS: frozenset[str] = frozenset(
    sld for slds in _BRAND_TOKENS.values() for sld in slds
)

_HEX_CHARS: frozenset[str] = frozenset("0123456789abcdefABCDEF")
_VOWELS: frozenset[str] = frozenset("aeiou")


def shannon_entropy(text: str) -> float:
    """Compute Shannon entropy in bits per character in O(n) time."""
    length = len(text)
    if length <= 1:
        return 0.0
    counts = Counter(text)
    entropy = 0.0
    for count in counts.values():
        p = count / length
        entropy -= p * math.log2(p)
    return entropy


def _max_char_run(text: str) -> int:
    if not text:
        return 0
    best = 1
    current = 1
    prev = text[0]
    for ch in text[1:]:
        if ch == prev:
            current += 1
            if current > best:
                best = current
        else:
            prev = ch
            current = 1
    return best


def _max_consonant_run(text: str) -> int:
    best = 0
    current = 0
    for ch in text.lower():
        if ch.isalpha() and ch not in _VOWELS:
            current += 1
            if current > best:
                best = current
        else:
            current = 0
    return best


def _tokenize_alnum(text: str) -> list[str]:
    """Split text into lowercase alphanumeric tokens in linear time (no regex)."""
    tokens: list[str] = []
    buf: list[str] = []
    for ch in text.lower():
        if ch.isalnum():
            buf.append(ch)
        elif buf:
            tokens.append("".join(buf))
            buf.clear()
    if buf:
        tokens.append("".join(buf))
    return tokens


def _count_keywords(text: str) -> int:
    if not text:
        return 0
    lower = text.lower()
    tokens = set(_tokenize_alnum(lower))
    count = 0
    for kw in _CREDENTIAL_KEYWORDS:
        if len(kw) <= 4:
            if kw in tokens:
                count += 1
        elif kw in lower:
            count += 1
    return count


def _extract_sld(normalized: NormalizedUrl) -> str:
    """Return the second-level domain label of eTLD+1 (empty for IP literals)."""
    if normalized.is_ip_literal or not normalized.etld_plus_one:
        return ""
    if normalized.suffix and normalized.etld_plus_one.endswith("." + normalized.suffix):
        return normalized.etld_plus_one[: -(len(normalized.suffix) + 1)]
    return normalized.etld_plus_one.split(".", 1)[0]


def _text_matches_brand(text: str, sld: str) -> bool:
    """Return True if any brand token appears in text while the SLD does not belong to that brand."""
    if not text:
        return False
    lower = text.lower()
    tokens = set(_tokenize_alnum(lower))
    for brand, legit_slds in _BRAND_TOKENS.items():
        if sld in legit_slds:
            continue
        if len(brand) <= 4:
            if brand in tokens:
                return True
        elif brand in lower:
            return True
    return False


def _sld_has_brand_typosquat(sld: str) -> bool:
    """Return True if a brand token is embedded in the SLD alongside extra text (e.g. paypal-secure)."""
    if not sld:
        return False
    tokens = set(_tokenize_alnum(sld))
    for brand, legit_slds in _BRAND_TOKENS.items():
        if sld in legit_slds:
            continue
        if len(brand) <= 4:
            if brand in tokens and sld != brand:
                return True
        elif brand in sld and sld != brand:
            return True
    return False


def _percent_encoding_ratio(text: str) -> float:
    length = len(text)
    if length < 3:
        return 0.0
    encoded_chars = 0
    i = 0
    while i < length - 2:
        if text[i] == "%" and text[i + 1] in _HEX_CHARS and text[i + 2] in _HEX_CHARS:
            encoded_chars += 3
            i += 3
        else:
            i += 1
    return encoded_chars / length


def _hex_token_ratio(labels: list[str]) -> float:
    if not labels:
        return 0.0
    suspicious = 0
    for label in labels:
        if len(label) >= 6:
            digit_count = sum(1 for ch in label if ch.isdigit())
            is_hex = all(ch in _HEX_CHARS for ch in label) and digit_count >= 2
            mostly_digits = (digit_count / len(label)) >= 0.5
            if is_hex or mostly_digits:
                suspicious += 1
    return suspicious / len(labels)


def _is_opaque_resource_id_path(
    path_segments: list[str],
    *,
    has_risk_keywords: bool,
    has_suspicious_ext: bool,
    has_brand_spoof: bool,
    has_suspicious_tld: bool,
) -> bool:
    """Distinguish cloud/document opaque ID paths (e.g., /document/d/<id>/edit) from credential lures."""
    if has_risk_keywords or has_suspicious_ext or has_brand_spoof or has_suspicious_tld:
        return False
    if not path_segments:
        return False
    lower_segs = {seg.lower() for seg in path_segments}
    if "viewform" in lower_segs or "forms" in lower_segs:
        return False
    has_cloud_prefix = bool(lower_segs & _CLOUD_RESOURCE_PREFIXES)
    has_long_opaque_id = any(
        len(seg) >= 20
        and any(c.isdigit() for c in seg)
        and any(c.isalpha() for c in seg)
        and "." not in seg
        and all(c.isalnum() or c in "-_" for c in seg)
        for seg in path_segments
    )
    return has_cloud_prefix and has_long_opaque_id


def compute_feature_schema_hash(
    feature_names: Sequence[str],
    normalizer_version: str = NORMALIZER_VERSION,
    extractor_version: str = EXTRACTOR_VERSION,
    psl_version: str = PSL_SNAPSHOT_VERSION,
    ngram_version: str = NGRAM_VERSION,
) -> str:
    """Compute a deterministic SHA-256 fingerprint covering feature ordering and component versions."""
    payload = {
        "feature_names": list(feature_names),
        "normalizer_version": normalizer_version,
        "extractor_version": extractor_version,
        "psl_version": psl_version,
        "ngram_version": ngram_version,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class LexicalFeatureExtractor:
    """Linear-time feature extractor shared identically by pipeline/ and core/detector.py."""

    def __init__(self, enabled_groups: Sequence[str] | None = None) -> None:
        if enabled_groups is None:
            self.enabled_groups: tuple[str, ...] = ALL_FEATURE_GROUPS
        else:
            unknown = [g for g in enabled_groups if g not in FEATURE_GROUPS]
            if unknown:
                raise ValueError(f"Unknown feature groups: {unknown}")
            requested = set(enabled_groups)
            self.enabled_groups = tuple(g for g in ALL_FEATURE_GROUPS if g in requested)

        self.feature_names: tuple[str, ...] = tuple(
            name for group in self.enabled_groups for name in FEATURE_GROUPS[group]
        )

    @property
    def uses_char_ngram(self) -> bool:
        """Return True if the char_ngram feature group is enabled."""
        return "char_ngram" in self.enabled_groups

    @property
    def schema_hash(self) -> str:
        """Schema fingerprint matching model_meta.json."""
        return compute_feature_schema_hash(
            self.feature_names,
            normalizer_version=NORMALIZER_VERSION,
            extractor_version=EXTRACTOR_VERSION,
            psl_version=PSL_SNAPSHOT_VERSION,
            ngram_version=NGRAM_VERSION,
        )

    def extract_dict(
        self,
        normalized: NormalizedUrl,
        *,
        ngram_scores: tuple[float, float] | None = None,
    ) -> dict[str, float]:
        """Extract all active features as a mapping of feature_name -> float."""
        values: dict[str, float] = {}
        host = normalized.host
        host_labels = [lbl for lbl in host.split(".") if lbl]
        subdomain = normalized.subdomain
        subdomain_labels = [lbl for lbl in subdomain.split(".") if lbl]
        sld = _extract_sld(normalized)
        suffix_lower = normalized.suffix.lower()
        last_tld = suffix_lower.rsplit(".", 1)[-1] if suffix_lower else ""

        is_suspicious_tld = suffix_lower in _SUSPICIOUS_TLDS or last_tld in _SUSPICIOUS_TLDS
        is_free_hosting = suffix_lower in _FREE_HOSTING_SUFFIXES
        host_kw_count = _count_keywords(host)
        brand_sub = _text_matches_brand(subdomain, sld)
        brand_typo = _sld_has_brand_typosquat(sld)

        trimmed_path = normalized.path.lstrip("/")
        query = normalized.query
        path_segments = [seg for seg in trimmed_path.split("/") if seg]
        path_query = f"{trimmed_path}?{query}" if query else trimmed_path
        lower_path = trimmed_path.lower()
        lower_query = query.lower()
        path_kw_count = _count_keywords(path_query)
        has_ext = any(lower_path.endswith(ext) for ext in _SUSPICIOUS_EXTENSIONS)
        is_open_platform = normalized.etld_plus_one in _OPEN_PLATFORM_HOSTS
        brand_path = False if is_open_platform else _text_matches_brand(trimmed_path, sld)
        has_form_lure = ("viewform" in lower_path) or ("/forms/" in f"/{lower_path}/")

        if "host_domain" in self.enabled_groups:
            is_inst = suffix_lower in _INSTITUTIONAL_TLDS or last_tld in ("gov", "edu", "mil", "int")
            is_official_brand = (
                (not normalized.is_ip_literal)
                and (not normalized.has_userinfo)
                and (not is_suspicious_tld)
                and (not is_free_hosting)
                and (not has_form_lure)
                and (sld in _ALL_OFFICIAL_BRAND_SLDS)
            )
            sub_first = subdomain_labels[0].lower() if subdomain_labels else ""
            is_clean_docs = (
                (sub_first in _CLEAN_DOCS_SUBDOMAINS)
                and (not normalized.is_ip_literal)
                and (not normalized.has_userinfo)
                and (not is_suspicious_tld)
                and (not is_free_hosting)
                and (not brand_sub)
                and (not brand_typo)
                and (not has_ext)
                and (not has_form_lure)
                and (host_kw_count == 0)
                and (path_kw_count == 0)
            )
            values["host_length"] = float(len(host))
            values["etld1_length"] = float(len(normalized.etld_plus_one))
            values["subdomain_length"] = float(len(subdomain))
            values["subdomain_depth"] = float(len(subdomain_labels))
            values["host_label_count"] = float(len(host_labels))
            values["max_label_length"] = float(max((len(lbl) for lbl in host_labels), default=0))
            values["tld_length"] = float(len(suffix_lower))
            values["is_institutional_tld"] = 1.0 if is_inst else 0.0
            values["is_official_brand_root"] = 1.0 if is_official_brand else 0.0
            values["is_clean_docs_subdomain"] = 1.0 if is_clean_docs else 0.0
            values["is_ip_literal"] = 1.0 if normalized.is_ip_literal else 0.0
            values["is_shorthand_ip"] = 1.0 if normalized.is_shorthand_ip else 0.0
            values["has_non_standard_port"] = (
                1.0 if (normalized.port is not None and normalized.port not in (80, 443)) else 0.0
            )
            values["has_userinfo"] = 1.0 if normalized.has_userinfo else 0.0
            values["has_punycode_or_idn"] = (
                1.0 if (normalized.has_punycode or normalized.has_non_ascii_host) else 0.0
            )
            values["has_suspicious_tld"] = 1.0 if is_suspicious_tld else 0.0
            values["is_free_hosting_suffix"] = 1.0 if is_free_hosting else 0.0

        if "char_entropy" in self.enabled_groups:
            host_len = len(host)
            digit_count = sum(1 for ch in host if ch.isdigit())
            alpha_count = sum(1 for ch in host if ch.isalpha())
            vowel_count = sum(1 for ch in host if ch in _VOWELS)
            values["host_entropy"] = shannon_entropy(host)
            values["host_digit_ratio"] = (digit_count / host_len) if host_len > 0 else 0.0
            values["host_hyphen_count"] = float(host.count("-"))
            values["host_digit_count"] = float(digit_count)
            values["host_max_char_run"] = float(_max_char_run(host))
            values["host_vowel_ratio"] = (vowel_count / alpha_count) if alpha_count > 0 else 0.0
            values["host_max_consonant_run"] = float(_max_consonant_run(host))
            values["host_hex_token_ratio"] = _hex_token_ratio(host_labels)

        if "keyword_brand" in self.enabled_groups:
            has_brand = brand_sub or brand_typo or brand_path
            has_risk_companion = (
                is_suspicious_tld
                or is_free_hosting
                or host_kw_count >= 1
                or path_kw_count >= 1
                or has_ext
            )
            values["host_keyword_count"] = float(host_kw_count)
            values["brand_in_subdomain"] = 1.0 if brand_sub else 0.0
            values["brand_typosquat_etld1"] = 1.0 if brand_typo else 0.0
            values["has_brand_plus_risk_signal"] = 1.0 if (has_brand and has_risk_companion) else 0.0

        if "path_security" in self.enabled_groups:
            path_len = len(trimmed_path)
            upper_count = sum(1 for ch in trimmed_path if ch.isupper())
            path_digit_count = sum(1 for ch in trimmed_path if ch.isdigit())
            has_obf = (
                "//" in trimmed_path
                or "@" in trimmed_path
                or any(marker in lower_query for marker in _REDIRECT_MARKERS)
            )
            has_cms = any(marker in lower_path for marker in _CMS_COMPROMISE_MARKERS)
            opaque_cloud = _is_opaque_resource_id_path(
                path_segments,
                has_risk_keywords=(host_kw_count > 0 or path_kw_count > 0),
                has_suspicious_ext=has_ext,
                has_brand_spoof=(brand_sub or brand_typo or brand_path),
                has_suspicious_tld=(is_suspicious_tld or is_free_hosting),
            )

            values["path_query_keyword_count"] = float(path_kw_count)
            values["path_query_percent_encoding_ratio"] = _percent_encoding_ratio(path_query)
            values["path_uppercase_ratio"] = (upper_count / path_len) if path_len > 0 else 0.0
            values["path_digit_ratio"] = (path_digit_count / path_len) if path_len > 0 else 0.0
            values["path_max_segment_length"] = float(
                max((len(seg) for seg in path_segments), default=0)
            )
            values["has_suspicious_file_ext"] = 1.0 if has_ext else 0.0
            values["has_redirect_or_obfuscation"] = 1.0 if has_obf else 0.0
            values["has_wp_or_cms_path"] = 1.0 if has_cms else 0.0
            values["has_tilde_in_path"] = 1.0 if "~" in trimmed_path else 0.0
            values["brand_in_path_outside_etld1"] = 1.0 if brand_path else 0.0
            values["has_opaque_resource_id_path"] = 1.0 if opaque_cloud else 0.0

        if "path_query" in self.enabled_groups:
            query_params = [p for p in query.split("&") if p]
            values["path_length"] = float(len(trimmed_path))
            values["path_depth"] = float(len(path_segments))
            values["query_length"] = float(len(query))
            values["query_param_count"] = float(len(query_params))
            values["path_query_entropy"] = shannon_entropy(path_query)

        if "char_ngram" in self.enabled_groups:
            host_logit, url_logit = ngram_scores if ngram_scores is not None else (0.0, 0.0)
            values["ngram_host_logit"] = float(host_logit)
            values["ngram_url_logit"] = float(url_logit)

        return values

    def extract_vector(
        self,
        normalized: NormalizedUrl,
        *,
        ngram_scores: tuple[float, float] | None = None,
    ) -> np.ndarray:
        """Return a 1D float32 numpy vector ordered strictly by self.feature_names."""
        feat_dict = self.extract_dict(normalized, ngram_scores=ngram_scores)
        return np.array([feat_dict[name] for name in self.feature_names], dtype=np.float32)
