"""Offline training: TF-IDF baseline, GroupKFold OOF char n-grams, ablation, LightGBM, Platt, export."""

from __future__ import annotations

import argparse
import json
import platform
from array import array
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold

from core.features import (
    ALL_FEATURE_GROUPS,
    EXTRACTOR_VERSION,
    FEATURE_GROUPS,
    FEATURE_SCHEMA_VERSION,
    LexicalFeatureExtractor,
)
from core.ngram import (
    DEFAULT_N_BUCKETS,
    DEFAULT_NGRAM_MAX,
    DEFAULT_NGRAM_MIN,
    NGRAM_VERSION,
    CharNgramScorer,
    hash_char_wb_features,
)
from core.normalizer import NORMALIZER_VERSION, PSL_SNAPSHOT_VERSION, URLNormalizer, ValidationError

MODEL_VERSION = "1.3.0"

# Known ISCX-URL-2016 label-noise roots where benign developer/documentation pages were mislabeled
# as phishing in sid321axn/malicious-urls-dataset (filtered strictly inside train; val/test untouched).
_ISCX_NOISE_TECH_ROOTS: frozenset[str] = frozenset(
    {
        "github.com",
        "python.org",
        "microsoft.com",
        "google.com",
        "apple.com",
        "amazon.com",
        "wikipedia.org",
    }
)

# Domain-grounded monotonicity constraints enforced natively inside LightGBM trees.
_MONOTONE_CONSTRAINTS_MAP: dict[str, int] = {
    "is_institutional_tld": -1,
    "is_official_brand_root": -1,
    "is_clean_docs_subdomain": -1,
    "has_opaque_resource_id_path": -1,
    "is_ip_literal": 1,
    "is_shorthand_ip": 1,
    "has_non_standard_port": 1,
    "has_userinfo": 1,
    "has_punycode_or_idn": 1,
    "has_suspicious_tld": 1,
    "is_free_hosting_suffix": 1,
    "brand_in_subdomain": 1,
    "brand_typosquat_etld1": 1,
    "has_brand_plus_risk_signal": 1,
    "ngram_host_logit": 1,
    "ngram_url_logit": 1,
}

LEXICAL_ONLY_GROUPS: tuple[str, ...] = (
    "host_domain",
    "char_entropy",
    "keyword_brand",
    "path_security",
    "path_query",
)

ABLATION_CONFIGS: dict[str, tuple[tuple[str, ...], bool]] = {
    "host_domain_only": (("host_domain",), False),
    "host_lexical_no_path": (("host_domain", "char_entropy", "keyword_brand"), False),
    "lexical_only_all": (LEXICAL_ONLY_GROUPS, False),
    "lexical_plus_char_ngram": (ALL_FEATURE_GROUPS, False),
    "lexical_plus_char_ngram_reweighted": (ALL_FEATURE_GROUPS, True),
}


def compute_path_propensity_weights(
    path_lengths: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    """Compute clipped inverse-propensity sample weights across path-length strata."""
    buckets = np.digitize(path_lengths, bins=[1.0, 16.0, 41.0])
    p_global = float(np.mean(y))
    weights = np.ones(len(y), dtype=np.float32)

    for b in range(4):
        mask = buckets == b
        if not np.any(mask):
            continue
        p_b = float(np.mean(y[mask]))
        pos_w = p_global / max(p_b, 0.02)
        neg_w = (1.0 - p_global) / max(1.0 - p_b, 0.02)
        weights[mask & (y == 1)] = pos_w
        weights[mask & (y == 0)] = neg_w

    return np.asarray(np.clip(weights, 0.25, 4.0), dtype=np.float32)


def build_hashed_csr(
    texts: Iterable[str],
    *,
    n_buckets: int = DEFAULT_N_BUCKETS,
    ngram_min: int = DEFAULT_NGRAM_MIN,
    ngram_max: int = DEFAULT_NGRAM_MAX,
) -> sparse.csr_matrix:
    """Build CSR matrix using the exact core.ngram.hash_char_wb_features() serving function."""
    indptr = array("i", [0])
    indices = array("i")
    data = array("f")
    n_rows = 0

    for text in texts:
        feats = hash_char_wb_features(
            text,
            n_buckets=n_buckets,
            ngram_min=ngram_min,
            ngram_max=ngram_max,
        )
        for bucket, val in feats.items():
            indices.append(bucket)
            data.append(val)
        indptr.append(len(indices))
        n_rows += 1

    return sparse.csr_matrix(
        (
            np.frombuffer(data, dtype=np.float32),
            np.frombuffer(indices, dtype=np.int32),
            np.frombuffer(indptr, dtype=np.int32),
        ),
        shape=(n_rows, n_buckets),
        dtype=np.float32,
    )


def fit_oof_linear_logits(
    X_train_csr: sparse.csr_matrix,
    y_train: np.ndarray,
    *,
    groups: np.ndarray | None,
    n_splits: int = 3,
    c_reg: float = 1.5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit GroupKFold (or StratifiedKFold for random comparison) OOF log-odds + full model."""
    oof_logits = np.zeros(len(y_train), dtype=np.float32)
    if groups is not None:
        splitter = GroupKFold(n_splits=n_splits).split(X_train_csr, y_train, groups=groups)
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(
            X_train_csr, y_train
        )

    for tr_idx, va_idx in splitter:
        clf = LogisticRegression(
            C=c_reg, solver="lbfgs", max_iter=300, tol=1e-4, random_state=seed
        )
        clf.fit(X_train_csr[tr_idx], y_train[tr_idx])
        oof_logits[va_idx] = np.asarray(clf.decision_function(X_train_csr[va_idx]), dtype=np.float32)

    full_clf = LogisticRegression(
        C=c_reg, solver="lbfgs", max_iter=300, tol=1e-4, random_state=seed
    )
    full_clf.fit(X_train_csr, y_train)
    weights = np.asarray(full_clf.coef_[0], dtype=np.float32)
    bias = float(full_clf.intercept_[0])
    return oof_logits, weights, bias


def sigmoid_array(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -40.0, 40.0)
    return np.asarray(1.0 / (1.0 + np.exp(-clipped)), dtype=np.float64)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    """Compute uniform-width 15-bin Expected Calibration Error (ECE)."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi) if i == n_bins - 1 else (y_prob >= lo) & (y_prob < hi)
        count = int(mask.sum())
        if count == 0:
            continue
        bin_acc = float(y_true[mask].mean())
        bin_conf = float(y_prob[mask].mean())
        ece += (count / n) * abs(bin_acc - bin_conf)
    return float(ece)


def recall_at_fpr(y_true: np.ndarray, y_score: np.ndarray, target_fpr: float) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    valid = tpr[fpr <= target_fpr]
    return float(valid.max()) if len(valid) > 0 else 0.0


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    clipped = np.clip(y_prob, 1e-15, 1.0 - 1e-15)
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fpr_val = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 6),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 6),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "fpr": round(float(fpr_val), 6),
        "recall_at_1pct_fpr": round(recall_at_fpr(y_true, y_prob, 0.01), 6),
        "recall_at_5pct_fpr": round(recall_at_fpr(y_true, y_prob, 0.05), 6),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 6),
        "ece": round(expected_calibration_error(y_true, y_prob, n_bins=15), 6),
        "log_loss": round(float(log_loss(y_true, clipped)), 6),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def fit_platt_scaling(raw_margins: np.ndarray, y_true: np.ndarray) -> tuple[float, float]:
    """Fit constrained parametric Platt scaling sigmoid(a * margin + b) with a > 0."""
    y_signed = 2.0 * y_true.astype(np.float64) - 1.0
    m = raw_margins.astype(np.float64)

    def nll(params: np.ndarray) -> float:
        a, b = float(params[0]), float(params[1])
        z = y_signed * (a * m + b)
        return float(np.mean(np.logaddexp(0.0, -z)))

    res = minimize(
        nll,
        x0=np.array([1.0, 0.0], dtype=np.float64),
        method="L-BFGS-B",
        bounds=[(1e-3, 10.0), (-10.0, 10.0)],
    )
    return float(res.x[0]), float(res.x[1])


def select_thresholds_on_val(
    y_val: np.ndarray,
    p_val: np.ndarray,
    *,
    max_fpr: float = 0.02,
) -> tuple[float, dict[str, float]]:
    """Select decision threshold (best F1 subject to operational FPR <= 2%) and Low/Medium/High cutoffs."""
    grid = np.linspace(0.05, 0.95, 181)
    best_thr = 0.5
    best_f1 = -1.0
    best_unconstrained_thr = 0.5
    best_unconstrained_f1 = -1.0

    neg_total = max(1, int((y_val == 0).sum()))
    high_conf_thr = 0.80

    for thr in grid:
        pred = (p_val >= thr).astype(int)
        fp = int(((y_val == 0) & (pred == 1)).sum())
        fpr = fp / neg_total
        f1_val = float(f1_score(y_val, pred, zero_division=0))
        if f1_val > best_unconstrained_f1:
            best_unconstrained_f1 = f1_val
            best_unconstrained_thr = float(thr)
        if fpr <= max_fpr and f1_val > best_f1:
            best_f1 = f1_val
            best_thr = float(thr)

    decision_threshold = best_thr if best_f1 > 0 else best_unconstrained_thr

    for thr in grid:
        if thr < decision_threshold:
            continue
        pred = (p_val >= thr).astype(int)
        fp = int(((y_val == 0) & (pred == 1)).sum())
        if (fp / neg_total) <= 0.01:
            high_conf_thr = float(thr)
            break

    low_max = round(max(0.20, min(0.40, decision_threshold * 0.55)), 4)
    medium_max = round(max(decision_threshold + 0.05, min(0.95, high_conf_thr)), 4)
    if medium_max <= low_max:
        medium_max = round(min(0.90, low_max + 0.25), 4)

    return round(decision_threshold, 4), {"low_max": low_max, "medium_max": medium_max}


def extract_feature_matrix(
    raw_urls: pd.Series,
    extractor: LexicalFeatureExtractor,
    *,
    ngram_scores_array: np.ndarray | None = None,
) -> np.ndarray:
    """Extract float32 feature matrix using shared core URLNormalizer + LexicalFeatureExtractor."""
    normalizer = URLNormalizer()
    n_rows = len(raw_urls)
    n_feats = len(extractor.feature_names)
    X = np.zeros((n_rows, n_feats), dtype=np.float32)

    for idx, raw_url in enumerate(raw_urls):
        norm = normalizer.validate_and_normalize(str(raw_url), source="user")
        if isinstance(norm, ValidationError):
            continue
        pair = (
            (float(ngram_scores_array[idx, 0]), float(ngram_scores_array[idx, 1]))
            if ngram_scores_array is not None
            else None
        )
        X[idx] = extractor.extract_vector(norm, ngram_scores=pair)
    return X


def extract_sanity_matrix(
    sanity_path: Path,
    extractor: LexicalFeatureExtractor,
    *,
    ngram_scorer: CharNgramScorer | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract features for the curated defanged sanity benchmark."""
    payload = json.loads(sanity_path.read_text(encoding="utf-8"))
    normalizer = URLNormalizer()
    rows: list[np.ndarray] = []
    labels: list[int] = []
    for label_val, key in ((0, "benign"), (1, "phishing")):
        for item in payload[key]:
            norm = normalizer.validate_and_normalize(item["url"], source="sample")
            if isinstance(norm, ValidationError):
                raise ValueError(f"Invalid {key} sanity URL: {norm.error_code}")
            pair = (
                ngram_scorer.score_pair(norm.host, norm.canonical_url)
                if ngram_scorer is not None
                else None
            )
            rows.append(extractor.extract_vector(norm, ngram_scores=pair))
            labels.append(label_val)
    return np.vstack(rows).astype(np.float32), np.array(labels, dtype=int)


def train_bounded_lgbm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    feature_names: tuple[str, ...],
    *,
    sample_weight_train: np.ndarray | None = None,
    seed: int = 42,
) -> lgb.Booster:
    """Train a compact, single-threaded LightGBM Booster (<=400 trees, depth 6, 31 leaves)."""
    dtrain = lgb.Dataset(
        X_train,
        label=y_train,
        weight=sample_weight_train,
        feature_name=list(feature_names),
        free_raw_data=False,
    )
    dval = lgb.Dataset(
        X_val,
        label=y_val,
        reference=dtrain,
        feature_name=list(feature_names),
        free_raw_data=False,
    )
    monotone_constraints = [_MONOTONE_CONSTRAINTS_MAP.get(name, 0) for name in feature_names]
    params: dict[str, Any] = {
        "objective": "binary",
        "metric": ["binary_logloss", "average_precision"],
        "boosting_type": "gbdt",
        "num_leaves": 31,
        "max_depth": 6,
        "learning_rate": 0.05,
        "min_child_samples": 50,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "monotone_constraints": monotone_constraints,
        "n_jobs": 1,
        "num_threads": 1,
        "seed": seed,
        "feature_fraction_seed": seed,
        "bagging_seed": seed,
        "deterministic": True,
        "verbose": -1,
    }
    booster = lgb.train(
        params=params,
        train_set=dtrain,
        num_boost_round=400,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
    )
    return booster


def train_tfidf_baseline(
    df: pd.DataFrame,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Train offline sparse TF-IDF char n-gram + Logistic Regression baseline on eTLD+1 grouped splits."""
    train_df = df[df["group_split"] == "train"]
    val_df = df[df["group_split"] == "val"]
    test_df = df[df["group_split"] == "test"]

    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=20_000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    X_tr = vectorizer.fit_transform(train_df["canonical_url"])
    X_va = vectorizer.transform(val_df["canonical_url"])
    X_te = vectorizer.transform(test_df["canonical_url"])

    y_tr = train_df["label"].to_numpy(dtype=int)
    y_va = val_df["label"].to_numpy(dtype=int)
    y_te = test_df["label"].to_numpy(dtype=int)

    clf = LogisticRegression(C=1.0, max_iter=300, random_state=seed)
    clf.fit(X_tr, y_tr)

    p_val = clf.predict_proba(X_va)[:, 1]
    p_test = clf.predict_proba(X_te)[:, 1]
    thr, _ = select_thresholds_on_val(y_va, p_val)

    return {
        "model_name": "TF-IDF Char N-Grams (3-5, 20k) + Logistic Regression",
        "decision_threshold": thr,
        "val_metrics": compute_binary_metrics(y_va, p_val, thr),
        "test_metrics": compute_binary_metrics(y_te, p_test, thr),
    }


def run_training(
    *,
    data_dir: Path,
    sanity_path: Path,
    artifacts_dir: Path,
    feature_config: str = "auto",
    seed: int = 42,
) -> dict[str, Any]:
    """Execute full offline training, GroupKFold OOF n-grams, ablation, calibration, and export."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = data_dir / "prepared.parquet"
    df = pd.read_parquet(parquet_path)

    y_all = df["label"].to_numpy(dtype=int)
    groups_all = df["group_key"].astype(str).to_numpy()

    g_train_raw = df["group_split"].to_numpy() == "train"
    g_val = df["group_split"].to_numpy() == "val"
    g_test = df["group_split"].to_numpy() == "test"

    # Training-only ISCX label-noise hygiene (val and test remain 100% unmodified Kaggle rows).
    url_lower = df["canonical_url"].astype(str).str.lower()
    is_iscx_noise = (
        g_train_raw
        & (y_all == 1)
        & df["group_key"].isin(_ISCX_NOISE_TECH_ROOTS).to_numpy()
        & (~url_lower.str.contains("viewform|/forms/", regex=True).to_numpy())
    )
    g_train = g_train_raw & (~is_iscx_noise)

    # 1) Build shared hashed char_wb n-gram CSR matrices (exact parity with core/ngram.py)
    X_host_csr = build_hashed_csr(df["host"].astype(str).str.lower())
    X_url_csr = build_hashed_csr(url_lower)

    # 3-fold GroupKFold OOF strictly within cleaned train (0 eTLD+1 leakage across folds)
    oof_host_tr, host_w, host_b = fit_oof_linear_logits(
        X_host_csr[g_train],
        y_all[g_train],
        groups=groups_all[g_train],
        n_splits=3,
        c_reg=1.5,
        seed=seed,
    )
    oof_url_tr, url_w, url_b = fit_oof_linear_logits(
        X_url_csr[g_train],
        y_all[g_train],
        groups=groups_all[g_train],
        n_splits=3,
        c_reg=1.5,
        seed=seed,
    )

    ngram_scorer = CharNgramScorer(
        host_weights=host_w,
        host_bias=host_b,
        url_weights=url_w,
        url_bias=url_b,
        n_buckets=DEFAULT_N_BUCKETS,
        ngram_min=DEFAULT_NGRAM_MIN,
        ngram_max=DEFAULT_NGRAM_MAX,
    )

    grouped_ngram_scores = np.zeros((len(df), 2), dtype=np.float32)
    grouped_ngram_scores[g_train, 0] = oof_host_tr
    grouped_ngram_scores[g_train, 1] = oof_url_tr

    non_train = g_val | g_test
    grouped_ngram_scores[non_train, 0] = (
        np.asarray(X_host_csr[non_train].dot(host_w), dtype=np.float32) + host_b
    )
    grouped_ngram_scores[non_train, 1] = (
        np.asarray(X_url_csr[non_train].dot(url_w), dtype=np.float32) + url_b
    )

    full_extractor = LexicalFeatureExtractor(enabled_groups=ALL_FEATURE_GROUPS)
    X_all = extract_feature_matrix(
        df["raw_url"],
        full_extractor,
        ngram_scores_array=grouped_ngram_scores,
    )
    X_sanity_all, y_sanity = extract_sanity_matrix(
        sanity_path,
        full_extractor,
        ngram_scorer=ngram_scorer,
    )
    feature_index = {name: i for i, name in enumerate(full_extractor.feature_names)}

    # 2) Offline TF-IDF + LogReg baseline
    baseline_result = train_tfidf_baseline(df, seed=seed)

    # 3) Feature-group + char n-gram + propensity-reweighting ablation
    ablation_results: list[dict[str, Any]] = []
    trained_candidates: dict[
        str, tuple[lgb.Booster, LexicalFeatureExtractor, np.ndarray, float, float, float, bool]
    ] = {}
    path_len_col = feature_index["path_length"]
    train_path_weights = compute_path_propensity_weights(
        X_all[g_train, path_len_col], y_all[g_train]
    )

    for cfg_name, (groups, use_reweight) in ABLATION_CONFIGS.items():
        ext = LexicalFeatureExtractor(enabled_groups=groups)
        cols = [feature_index[f] for f in ext.feature_names]
        booster = train_bounded_lgbm(
            X_all[g_train][:, cols],
            y_all[g_train],
            X_all[g_val][:, cols],
            y_all[g_val],
            ext.feature_names,
            sample_weight_train=train_path_weights if use_reweight else None,
            seed=seed,
        )
        val_margins = np.asarray(
            booster.predict(X_all[g_val][:, cols], raw_score=True, num_threads=1),
            dtype=np.float64,
        )
        val_probs = sigmoid_array(val_margins)
        thr, _ = select_thresholds_on_val(y_all[g_val], val_probs)
        val_metrics = compute_binary_metrics(y_all[g_val], val_probs, thr)

        san_margins = np.asarray(
            booster.predict(X_sanity_all[:, cols], raw_score=True, num_threads=1),
            dtype=np.float64,
        )
        san_probs = sigmoid_array(san_margins)
        benign_mask = y_sanity == 0
        phish_mask = y_sanity == 1
        san_benign_fpr = float((san_probs[benign_mask] >= thr).mean())
        san_phish_tpr = float((san_probs[phish_mask] >= thr).mean())

        ablation_results.append(
            {
                "config": cfg_name,
                "enabled_groups": list(groups),
                "path_propensity_reweighted": use_reweight,
                "num_features": len(ext.feature_names),
                "best_iteration": int(booster.best_iteration or booster.num_trees()),
                "val_decision_threshold": thr,
                "val_pr_auc": val_metrics["pr_auc"],
                "val_f1": val_metrics["f1"],
                "val_fpr": val_metrics["fpr"],
                "val_recall_at_1pct_fpr": val_metrics["recall_at_1pct_fpr"],
                "val_recall_at_5pct_fpr": val_metrics["recall_at_5pct_fpr"],
                "sanity_benign_fpr": round(san_benign_fpr, 4),
                "sanity_phishing_tpr": round(san_phish_tpr, 4),
            }
        )
        trained_candidates[cfg_name] = (
            booster,
            ext,
            val_margins,
            float(val_metrics["pr_auc"]),
            san_benign_fpr,
            san_phish_tpr,
            use_reweight,
        )

    # Select winning configuration: prioritize char_ngram models with highest val PR-AUC
    # while preferring low modern benign FPR when PR-AUC is close.
    if feature_config in ABLATION_CONFIGS:
        chosen_name = feature_config
    else:
        ngram_candidates = ("lexical_plus_char_ngram", "lexical_plus_char_ngram_reweighted")
        chosen_name = max(
            ngram_candidates,
            key=lambda name: (
                trained_candidates[name][3] - 0.15 * trained_candidates[name][4]
                + 0.05 * trained_candidates[name][5]
            ),
        )

    booster, chosen_extractor, val_raw_margins, _, _, _, chosen_reweighted = trained_candidates[
        chosen_name
    ]
    chosen_cols = [feature_index[f] for f in chosen_extractor.feature_names]

    # 4) Calibration check: Raw LightGBM vs. Platt scaling on val split
    y_val = y_all[g_val]
    raw_val_probs = sigmoid_array(val_raw_margins)
    raw_val_ece = expected_calibration_error(y_val, raw_val_probs)
    raw_val_brier = float(brier_score_loss(y_val, raw_val_probs))
    raw_val_logloss = float(log_loss(y_val, np.clip(raw_val_probs, 1e-15, 1.0 - 1e-15)))

    platt_a, platt_b = fit_platt_scaling(val_raw_margins, y_val)
    platt_val_probs = sigmoid_array(platt_a * val_raw_margins + platt_b)
    platt_val_ece = expected_calibration_error(y_val, platt_val_probs)
    platt_val_brier = float(brier_score_loss(y_val, platt_val_probs))
    platt_val_logloss = float(log_loss(y_val, np.clip(platt_val_probs, 1e-15, 1.0 - 1e-15)))

    if platt_val_ece < raw_val_ece:
        calib_method = "platt"
        final_a, final_b = round(platt_a, 6), round(platt_b, 6)
        cal_val_probs = sigmoid_array(final_a * val_raw_margins + final_b)
    else:
        calib_method = "identity"
        final_a, final_b = 1.0, 0.0
        cal_val_probs = raw_val_probs

    decision_threshold, risk_tiers = select_thresholds_on_val(y_val, cal_val_probs)

    # 5) Apples-to-apples naive RANDOM 70/15/15 split comparison (to quantify domain leakage)
    r_train = df["random_split"].to_numpy() == "train"
    r_val = df["random_split"].to_numpy() == "val"
    r_test = df["random_split"].to_numpy() == "test"

    X_rand = X_all.copy()
    if chosen_extractor.uses_char_ngram:
        r_oof_host, r_hw, r_hb = fit_oof_linear_logits(
            X_host_csr[r_train],
            y_all[r_train],
            groups=None,
            n_splits=3,
            c_reg=1.5,
            seed=seed,
        )
        r_oof_url, r_uw, r_ub = fit_oof_linear_logits(
            X_url_csr[r_train],
            y_all[r_train],
            groups=None,
            n_splits=3,
            c_reg=1.5,
            seed=seed,
        )
        host_col = feature_index["ngram_host_logit"]
        url_col = feature_index["ngram_url_logit"]
        X_rand[r_train, host_col] = r_oof_host
        X_rand[r_train, url_col] = r_oof_url
        r_eval_mask = r_val | r_test
        X_rand[r_eval_mask, host_col] = (
            np.asarray(X_host_csr[r_eval_mask].dot(r_hw), dtype=np.float32) + r_hb
        )
        X_rand[r_eval_mask, url_col] = (
            np.asarray(X_url_csr[r_eval_mask].dot(r_uw), dtype=np.float32) + r_ub
        )

    r_path_weights = (
        compute_path_propensity_weights(X_rand[r_train, path_len_col], y_all[r_train])
        if chosen_reweighted
        else None
    )
    random_booster = train_bounded_lgbm(
        X_rand[r_train][:, chosen_cols],
        y_all[r_train],
        X_rand[r_val][:, chosen_cols],
        y_all[r_val],
        chosen_extractor.feature_names,
        sample_weight_train=r_path_weights,
        seed=seed,
    )
    r_val_probs = sigmoid_array(
        np.asarray(
            random_booster.predict(X_rand[r_val][:, chosen_cols], raw_score=True, num_threads=1),
            dtype=np.float64,
        )
    )
    r_thr, _ = select_thresholds_on_val(y_all[r_val], r_val_probs)
    r_test_probs = sigmoid_array(
        np.asarray(
            random_booster.predict(X_rand[r_test][:, chosen_cols], raw_score=True, num_threads=1),
            dtype=np.float64,
        )
    )
    random_split_test_metrics = compute_binary_metrics(y_all[r_test], r_test_probs, r_thr)

    # 6) Export non-pickle serving artifacts (INI text model + compressed .npz n-gram weights + JSON meta)
    model_path = artifacts_dir / "model.txt"
    ngram_path = artifacts_dir / "ngram_weights.npz"
    meta_path = artifacts_dir / "model_meta.json"
    booster.save_model(str(model_path))

    ngram_sha256: str | None = None
    if chosen_extractor.uses_char_ngram:
        ngram_sha256 = ngram_scorer.save(ngram_path)

    trained_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    model_meta: dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "selected_ablation_config": chosen_name,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "enabled_groups": list(chosen_extractor.enabled_groups),
        "feature_names": list(chosen_extractor.feature_names),
        "feature_schema_hash": chosen_extractor.schema_hash,
        "normalizer_version": NORMALIZER_VERSION,
        "extractor_version": EXTRACTOR_VERSION,
        "psl_snapshot_version": PSL_SNAPSHOT_VERSION,
        "ngram_version": NGRAM_VERSION,
        "ngram_weights_file": "artifacts/ngram_weights.npz" if chosen_extractor.uses_char_ngram else None,
        "ngram_weights_sha256": ngram_sha256,
        "num_trees": int(booster.num_trees()),
        "calibration": {
            "method": calib_method,
            "a": final_a,
            "b": final_b,
        },
        "decision_threshold": decision_threshold,
        "risk_tiers": risk_tiers,
        "library_versions": {
            "python": platform.python_version(),
            "lightgbm": lgb.__version__,
            "numpy": np.__version__,
        },
        "trained_at": trained_at,
        "eval_report_path": "artifacts/eval_report.json",
    }
    meta_path.write_text(json.dumps(model_meta, indent=2), encoding="utf-8")

    payload = {
        "selected_ablation_config": chosen_name,
        "baseline": baseline_result,
        "ablation_table": ablation_results,
        "calibration_comparison_val": {
            "raw": {
                "brier_score": round(raw_val_brier, 6),
                "ece": round(raw_val_ece, 6),
                "log_loss": round(raw_val_logloss, 6),
            },
            "platt": {
                "a": round(platt_a, 6),
                "b": round(platt_b, 6),
                "brier_score": round(platt_val_brier, 6),
                "ece": round(platt_val_ece, 6),
                "log_loss": round(platt_val_logloss, 6),
            },
            "selected_method": calib_method,
        },
        "grouped_val_metrics": compute_binary_metrics(y_val, cal_val_probs, decision_threshold),
        "random_split_lgbm": {
            "decision_threshold": r_thr,
            "test_metrics": random_split_test_metrics,
        },
        "feature_groups_catalog": {k: list(v) for k, v in FEATURE_GROUPS.items()},
    }
    payload_path = data_dir / "train_eval_payload.json"
    payload_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    ngram_kb = round(ngram_path.stat().st_size / 1024.0, 2) if ngram_path.is_file() else 0.0
    return {
        "selected_ablation_config": chosen_name,
        "num_trees": int(booster.num_trees()),
        "model_file_kb": round(model_path.stat().st_size / 1024.0, 2),
        "ngram_file_kb": ngram_kb,
        "calibration": model_meta["calibration"],
        "decision_threshold": decision_threshold,
        "risk_tiers": risk_tiers,
        "ablation_table": ablation_results,
        "baseline_test_pr_auc": baseline_result["test_metrics"]["pr_auc"],
        "random_split_test_pr_auc": random_split_test_metrics["pr_auc"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train phishing URL LightGBM model and export artifacts.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--sanity-path", type=Path, default=Path("data/sanity_urls.json"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument(
        "--feature-config",
        choices=["auto", *ABLATION_CONFIGS.keys()],
        default="auto",
        help="Feature group ablation choice (default: auto).",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    result = run_training(
        data_dir=args.data_dir,
        sanity_path=args.sanity_path,
        artifacts_dir=args.artifacts_dir,
        feature_config=args.feature_config,
        seed=args.seed,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
