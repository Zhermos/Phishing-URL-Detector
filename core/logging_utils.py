"""Privacy-safe stdlib logging wrapper stripping raw URLs, userinfo, paths, queries, and fragments."""

from __future__ import annotations

import json
import logging
import sys

_LOGGER_NAME = "phishing_url_detector"


def _get_logger() -> logging.Logger:
    logger = logging.getLogger(_LOGGER_NAME)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def _sanitize_host(host: str) -> str:
    """Ensure only a safe host label is ever written to logs."""
    if not host:
        return ""
    # Strip any accidental userinfo, path, query, fragment, or control characters.
    cleaned = host.split("@")[-1]
    for sep in ("/", "?", "#"):
        cleaned = cleaned.split(sep, 1)[0]
    cleaned = "".join(ch for ch in cleaned if 32 <= ord(ch) < 127)
    return cleaned[:255]


def log_scan_event(
    *,
    normalized_host: str,
    latency_ms: float,
    status: str,
    model_version: str,
    error_code: str | None = None,
) -> None:
    """Emit a structured scan log record without raw URLs, credentials, paths, or queries."""
    payload: dict[str, object] = {
        "event": "url_scan",
        "normalized_host": _sanitize_host(normalized_host),
        "latency_ms": round(float(latency_ms), 3),
        "status": status,
        "model_version": model_version,
    }
    if error_code is not None:
        payload["error_code"] = error_code
    _get_logger().info(json.dumps(payload, ensure_ascii=True, sort_keys=True))


def log_enrichment_event(
    *,
    etld_plus_one: str,
    status: str,
    cached: bool,
    elapsed_ms: float,
) -> None:
    """Emit a structured passive enrichment log record containing only the eTLD+1 domain."""
    payload = {
        "event": "passive_enrichment",
        "etld_plus_one": _sanitize_host(etld_plus_one),
        "status": status,
        "cached": cached,
        "elapsed_ms": round(float(elapsed_ms), 3),
    }
    _get_logger().info(json.dumps(payload, ensure_ascii=True, sort_keys=True))
