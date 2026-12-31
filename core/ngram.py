"""Pure Python + NumPy non-pickle hashed character n-gram scorer (zero sklearn/pickle)."""

from __future__ import annotations

import hashlib
import math
import zlib
from pathlib import Path

import numpy as np

NGRAM_VERSION = "1.1.0"
DEFAULT_N_BUCKETS = 65_536  # 2^16 buckets -> ~256 KB float32 per view
DEFAULT_NGRAM_MIN = 3
DEFAULT_NGRAM_MAX = 5


def sha256_bytes_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_char_wb_features(
    text: str,
    *,
    n_buckets: int = DEFAULT_N_BUCKETS,
    ngram_min: int = DEFAULT_NGRAM_MIN,
    ngram_max: int = DEFAULT_NGRAM_MAX,
) -> dict[int, float]:
    """Extract L2-normalized, sublinear-TF signed hashed char_wb n-grams in linear time.

    Uses deterministic C-accelerated zlib.crc32 over padded tokens so training
    (pipeline/train.py) and serving (core/detector.py) share 100% identical hashing
    with zero scikit-learn or pickle dependency.
    """
    if not text:
        return {}
    if n_buckets <= 0 or (n_buckets & (n_buckets - 1)) != 0:
        raise ValueError(f"n_buckets must be a positive power of two; got {n_buckets}")

    mask = n_buckets - 1
    signed_counts: dict[int, float] = {}
    crc32 = zlib.crc32

    for token in text.split():
        padded = f" {token} ".encode("utf-8", errors="ignore")
        mv = memoryview(padded)
        plen = len(padded)
        max_n = min(ngram_max, plen)
        for n in range(ngram_min, max_n + 1):
            limit = plen - n + 1
            for i in range(limit):
                h = crc32(mv[i : i + n])
                bucket = h & mask
                sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
                signed_counts[bucket] = signed_counts.get(bucket, 0.0) + sign

    if not signed_counts:
        return {}

    # Sublinear TF scaling preserving sign, followed by L2 normalization.
    norm_sq = 0.0
    scaled: dict[int, float] = {}
    for bucket, raw_val in signed_counts.items():
        if raw_val == 0.0:
            continue
        mag = 1.0 + math.log(abs(raw_val))
        val = mag if raw_val > 0.0 else -mag
        scaled[bucket] = val
        norm_sq += val * val

    if norm_sq <= 0.0:
        return {}

    inv_norm = 1.0 / math.sqrt(norm_sq)
    return {bucket: val * inv_norm for bucket, val in scaled.items()}


class NgramArtifactError(RuntimeError):
    """Raised when non-pickle n-gram weight artifacts are missing, corrupted, or mismatched."""


class CharNgramScorer:
    """Two-view (host-only + full-URL) non-pickle character n-gram linear scorer."""

    def __init__(
        self,
        *,
        host_weights: np.ndarray,
        host_bias: float,
        url_weights: np.ndarray,
        url_bias: float,
        n_buckets: int = DEFAULT_N_BUCKETS,
        ngram_min: int = DEFAULT_NGRAM_MIN,
        ngram_max: int = DEFAULT_NGRAM_MAX,
    ) -> None:
        hw = np.asarray(host_weights, dtype=np.float32).reshape(-1)
        uw = np.asarray(url_weights, dtype=np.float32).reshape(-1)
        if hw.shape != (n_buckets,) or uw.shape != (n_buckets,):
            raise NgramArtifactError(
                f"Expected weight shape ({n_buckets},); got host={hw.shape}, url={uw.shape}"
            )
        self.host_weights = hw
        self.host_bias = float(host_bias)
        self.url_weights = uw
        self.url_bias = float(url_bias)
        self.n_buckets = int(n_buckets)
        self.ngram_min = int(ngram_min)
        self.ngram_max = int(ngram_max)

    def _dot(self, text: str, weights: np.ndarray, bias: float) -> float:
        feats = hash_char_wb_features(
            text,
            n_buckets=self.n_buckets,
            ngram_min=self.ngram_min,
            ngram_max=self.ngram_max,
        )
        total = bias
        for bucket, val in feats.items():
            total += float(weights[bucket]) * val
        return float(total)

    def score_host(self, host: str) -> float:
        """Compute host-only character n-gram log-odds score."""
        return self._dot(host.lower(), self.host_weights, self.host_bias)

    def score_url(self, canonical_url: str) -> float:
        """Compute full-URL character n-gram log-odds score (lowercased for case invariance)."""
        return self._dot(canonical_url.lower(), self.url_weights, self.url_bias)

    def score_pair(self, host: str, canonical_url: str) -> tuple[float, float]:
        """Return (ngram_host_logit, ngram_url_logit)."""
        return self.score_host(host), self.score_url(canonical_url)

    def save(self, path: str | Path) -> str:
        """Save non-pickle compressed .npz weights and return its SHA-256 digest."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        params = np.array([self.n_buckets, self.ngram_min, self.ngram_max], dtype=np.int32)
        biases = np.array([self.host_bias, self.url_bias], dtype=np.float64)
        np.savez_compressed(
            out_path,
            host_weights=self.host_weights.astype(np.float32),
            url_weights=self.url_weights.astype(np.float32),
            biases=biases,
            params=params,
        )
        return sha256_bytes_file(out_path)

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        expected_sha256: str | None = None,
    ) -> CharNgramScorer:
        """Load non-pickle .npz weights strictly with allow_pickle=False and optional SHA-256 check."""
        file_path = Path(path)
        if not file_path.is_file():
            raise NgramArtifactError(f"N-gram weights file not found: {file_path}")

        if expected_sha256 is not None:
            actual = sha256_bytes_file(file_path)
            if actual != expected_sha256:
                raise NgramArtifactError(
                    "N-gram weights SHA-256 mismatch: "
                    f"expected={expected_sha256[:12]} actual={actual[:12]}"
                )

        try:
            with np.load(file_path, allow_pickle=False) as data:
                required = ("host_weights", "url_weights", "biases", "params")
                missing = [k for k in required if k not in data]
                if missing:
                    raise NgramArtifactError(f"N-gram .npz missing arrays: {missing}")
                host_weights = np.asarray(data["host_weights"], dtype=np.float32)
                url_weights = np.asarray(data["url_weights"], dtype=np.float32)
                biases = np.asarray(data["biases"], dtype=np.float64).reshape(-1)
                params = np.asarray(data["params"], dtype=np.int32).reshape(-1)
        except NgramArtifactError:
            raise
        except Exception as exc:
            raise NgramArtifactError(f"Failed to load non-pickle n-gram weights: {exc}") from exc

        if len(biases) != 2 or len(params) != 3:
            raise NgramArtifactError("Malformed biases/params shapes in n-gram weights file.")

        return cls(
            host_weights=host_weights,
            host_bias=float(biases[0]),
            url_weights=url_weights,
            url_bias=float(biases[1]),
            n_buckets=int(params[0]),
            ngram_min=int(params[1]),
            ngram_max=int(params[2]),
        )
