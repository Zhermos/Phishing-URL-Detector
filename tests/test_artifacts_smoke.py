"""Artifact size, latency, domain-isolation, and RSS memory budget smoke tests."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import psutil

from core.contracts import UrlInput
from core.detector import UrlDetector

_REPO_ROOT = Path(__file__).resolve().parent.parent
_ARTIFACTS_DIR = _REPO_ROOT / "artifacts"
_MODEL_PATH = _ARTIFACTS_DIR / "model.txt"
_NGRAM_PATH = _ARTIFACTS_DIR / "ngram_weights.npz"
_META_PATH = _ARTIFACTS_DIR / "model_meta.json"
_EVAL_PATH = _ARTIFACTS_DIR / "eval_report.json"


def test_artifact_size_and_non_pickle_format() -> None:
    assert _MODEL_PATH.is_file(), "artifacts/model.txt missing; run pipeline/train.py first"
    assert _META_PATH.is_file(), "artifacts/model_meta.json missing; run pipeline/train.py first"

    meta = json.loads(_META_PATH.read_text(encoding="utf-8"))
    total_bytes = _MODEL_PATH.stat().st_size
    if "char_ngram" in meta.get("enabled_groups", []):
        assert _NGRAM_PATH.is_file(), "artifacts/ngram_weights.npz missing"
        total_bytes += _NGRAM_PATH.stat().st_size
        # Verify strictly non-pickle .npz loading
        with np.load(_NGRAM_PATH, allow_pickle=False) as data:
            assert {"host_weights", "url_weights", "biases", "params"} <= set(data.files)

    total_mb = total_bytes / (1024.0 * 1024.0)
    # Hard gate: combined artifacts <25 MB (stretch goal <10 MB; compact goal <5 MB)
    assert total_bytes < 25 * 1024 * 1024, f"Combined artifacts too large: {total_mb:.2f} MB"
    assert total_bytes < 10 * 1024 * 1024, f"Combined artifacts exceeded 10 MB goal: {total_mb:.2f} MB"
    # Verify native LightGBM text INI format (not pickle binary)
    header = _MODEL_PATH.read_text(encoding="utf-8", errors="strict")[:200]
    assert "tree" in header.lower()


def test_eval_report_zero_domain_overlap_assertions() -> None:
    assert _EVAL_PATH.is_file(), "artifacts/eval_report.json missing; run pipeline/evaluate.py first"
    report = json.loads(_EVAL_PATH.read_text(encoding="utf-8"))
    overlaps = report["split_integrity"]["grouped_split_overlap_assertions"]
    assert overlaps["train_val_overlap_groups"] == 0
    assert overlaps["train_test_overlap_groups"] == 0
    assert overlaps["val_test_overlap_groups"] == 0
    assert overlaps["all_zero"] is True
    assert report["sanity_benchmark"]["n_benign"] == 50
    assert report["sanity_benchmark"]["n_phishing"] == 25


def test_warm_single_url_p95_latency_and_rss_budget() -> None:
    detector = UrlDetector.load(_MODEL_PATH, _META_PATH)
    sample_urls = [
        "https://www.bu.ac.th/th/curriculum/bachelors-degree/information-technology-and-innovation",
        "https://docs.google.com/document/d/1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgvE2upms/edit",
        "https://scb-easy-verify.account-alert-th.xyz/login/confirm.php?session=893412",
        "http://203.0.113.55:8080/microsoft/login/verify.php?user=victim",
        "https://kbank-verify-session-291.vercel.app/login/otp.html",
    ]
    # Warm-up calls
    for u in sample_urls:
        res = detector.analyze(UrlInput(raw_url=u, source="user"))
        assert res.error_code is None

    latencies_ms: list[float] = []
    for i in range(200):
        u = sample_urls[i % len(sample_urls)]
        t0 = time.perf_counter()
        res = detector.analyze(UrlInput(raw_url=u, source="user"))
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        assert res.error_code is None

    p95_ms = float(np.percentile(latencies_ms, 95))
    assert p95_ms < 50.0, f"Warm single-URL p95 latency was {p95_ms:.2f} ms (budget < 50 ms)"

    rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)
    assert rss_mb < 400.0, f"Process RSS was {rss_mb:.1f} MB (budget < 400 MB)"
