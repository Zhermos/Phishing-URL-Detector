"""Comprehensive domain-grouped, calibration, and sanity-benchmark evaluation report generator."""

from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from core.contracts import UrlInput
from core.detector import UrlDetector
from core.features import LexicalFeatureExtractor
from pipeline.train import (
    build_hashed_csr,
    compute_binary_metrics,
    extract_feature_matrix,
    sigmoid_array,
)

_Z_95 = 1.959963984540054


def wilson_ci(successes: int, total: int, z: float = _Z_95) -> dict[str, float]:
    """Compute exact 95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return {"rate": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / total) + (z2 / (4.0 * total * total)))
    return {
        "rate": round(p, 4),
        "ci_low": round(max(0.0, center - half), 4),
        "ci_high": round(min(1.0, center + half), 4),
    }


def _downsample_pr_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    max_points: int = 60,
) -> list[dict[str, float]]:
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    n = len(precision)
    indices = np.linspace(0, n - 1, min(n, max_points), dtype=int)
    points: list[dict[str, float]] = []
    for idx in indices:
        thr = float(thresholds[idx]) if idx < len(thresholds) else 1.0
        points.append(
            {
                "recall": round(float(recall[idx]), 4),
                "precision": round(float(precision[idx]), 4),
                "threshold": round(thr, 4),
            }
        )
    return points


def _reliability_bins(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> list[dict[str, Any]]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (y_prob >= lo) & (y_prob <= hi) if i == n_bins - 1 else (y_prob >= lo) & (y_prob < hi)
        count = int(mask.sum())
        if count == 0:
            continue
        bins.append(
            {
                "bin_label": f"{lo:.1f}-{hi:.1f}",
                "mean_predicted": round(float(y_prob[mask].mean()), 4),
                "fraction_positive": round(float(y_true[mask].mean()), 4),
                "count": count,
            }
        )
    return bins


def evaluate_sanity_benchmark(
    detector: UrlDetector,
    sanity_path: Path,
) -> dict[str, Any]:
    """Score curated defanged sanity benchmark end-to-end through UrlDetector."""
    payload = json.loads(sanity_path.read_text(encoding="utf-8"))
    benign_items = payload["benign"]
    phishing_items = payload["phishing"]

    benign_fp = 0
    phishing_tp = 0
    category_stats: dict[str, dict[str, int]] = {}
    misclassified: list[dict[str, Any]] = []

    for expected_label, items in (("benign", benign_items), ("phishing", phishing_items)):
        for item in items:
            cat = str(item["category"])
            if cat not in category_stats:
                category_stats[cat] = {"total": 0, "correct": 0}
            category_stats[cat]["total"] += 1

            res = detector.analyze(UrlInput(raw_url=item["url"], source="sample"))
            if res.error_code is not None:
                raise RuntimeError(
                    f"Sanity benchmark URL failed validation ({res.error_code}): {item['note']}"
                )

            is_correct = res.verdict == expected_label
            if is_correct:
                category_stats[cat]["correct"] += 1
            else:
                misclassified.append(
                    {
                        "defanged_url": res.defanged_url,
                        "expected": expected_label,
                        "predicted": res.verdict,
                        "probability": res.probability,
                        "category": cat,
                        "note": item["note"],
                    }
                )

            if expected_label == "benign" and res.verdict == "phishing":
                benign_fp += 1
            if expected_label == "phishing" and res.verdict == "phishing":
                phishing_tp += 1

    n_benign = len(benign_items)
    n_phishing = len(phishing_items)
    benign_fpr_ci = wilson_ci(benign_fp, n_benign)
    phishing_tpr_ci = wilson_ci(phishing_tp, n_phishing)

    return {
        "n_benign": n_benign,
        "n_phishing": n_phishing,
        "benign_false_positives": benign_fp,
        "benign_fpr": benign_fpr_ci,
        "phishing_true_positives": phishing_tp,
        "phishing_tpr": phishing_tpr_ci,
        "category_breakdown": [
            {
                "category": cat,
                "total": stats["total"],
                "correct": stats["correct"],
                "accuracy": round(stats["correct"] / stats["total"], 4),
            }
            for cat, stats in sorted(category_stats.items())
        ],
        "misclassified_samples": misclassified,
    }


def run_evaluation(
    *,
    data_dir: Path,
    sanity_path: Path,
    artifacts_dir: Path,
) -> dict[str, Any]:
    """Verify exported artifacts end-to-end and write artifacts/eval_report.json."""
    model_path = artifacts_dir / "model.txt"
    meta_path = artifacts_dir / "model_meta.json"
    ngram_path = artifacts_dir / "ngram_weights.npz"
    report_path = artifacts_dir / "eval_report.json"

    prep_summary = json.loads((data_dir / "prep_summary.json").read_text(encoding="utf-8"))
    train_payload = json.loads((data_dir / "train_eval_payload.json").read_text(encoding="utf-8"))
    model_meta = json.loads(meta_path.read_text(encoding="utf-8"))

    # End-to-end artifact verification via UrlDetector.load()
    detector = UrlDetector.load(model_path, meta_path)

    df = pd.read_parquet(data_dir / "prepared.parquet")
    test_df = df[df["group_split"] == "test"].reset_index(drop=True)
    y_test = test_df["label"].to_numpy(dtype=int)

    extractor = LexicalFeatureExtractor(enabled_groups=model_meta["enabled_groups"])
    ngram_scores_test: np.ndarray | None = None
    if extractor.uses_char_ngram and detector._ngram_scorer is not None:
        scorer = detector._ngram_scorer
        X_host_te = build_hashed_csr(
            test_df["host"].astype(str).str.lower(),
            n_buckets=scorer.n_buckets,
            ngram_min=scorer.ngram_min,
            ngram_max=scorer.ngram_max,
        )
        X_url_te = build_hashed_csr(
            test_df["canonical_url"].astype(str).str.lower(),
            n_buckets=scorer.n_buckets,
            ngram_min=scorer.ngram_min,
            ngram_max=scorer.ngram_max,
        )
        ngram_scores_test = np.column_stack(
            [
                np.asarray(X_host_te.dot(scorer.host_weights), dtype=np.float32) + scorer.host_bias,
                np.asarray(X_url_te.dot(scorer.url_weights), dtype=np.float32) + scorer.url_bias,
            ]
        )

    X_test = extract_feature_matrix(
        test_df["raw_url"],
        extractor,
        ngram_scores_array=ngram_scores_test,
    )

    raw_margins = np.asarray(
        detector._booster.predict(X_test, raw_score=True, num_threads=1),
        dtype=np.float64,
    )
    cal_probs = sigmoid_array(detector.platt_a * raw_margins + detector.platt_b)
    grouped_test_metrics = compute_binary_metrics(y_test, cal_probs, detector.decision_threshold)

    sanity_results = evaluate_sanity_benchmark(detector, sanity_path)

    model_size_bytes = model_path.stat().st_size
    ngram_size_bytes = ngram_path.stat().st_size if (extractor.uses_char_ngram and ngram_path.is_file()) else 0
    total_size_bytes = model_size_bytes + ngram_size_bytes
    model_size_mb = round(model_size_bytes / (1024.0 * 1024.0), 4)
    ngram_size_mb = round(ngram_size_bytes / (1024.0 * 1024.0), 4)
    total_size_mb = round(total_size_bytes / (1024.0 * 1024.0), 4)

    baseline_pr_auc = float(train_payload["baseline"]["test_metrics"]["pr_auc"])

    report: dict[str, Any] = {
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_version": model_meta["model_version"],
        "selected_ablation_config": model_meta["selected_ablation_config"],
        "enabled_groups": model_meta["enabled_groups"],
        "feature_count": len(model_meta["feature_names"]),
        "feature_schema_hash": model_meta["feature_schema_hash"],
        "decision_threshold": detector.decision_threshold,
        "risk_tiers": model_meta["risk_tiers"],
        "calibration": model_meta["calibration"],
        "artifact_metrics": {
            "model_file": "artifacts/model.txt",
            "ngram_weights_file": "artifacts/ngram_weights.npz" if extractor.uses_char_ngram else None,
            "model_size_bytes": model_size_bytes,
            "model_size_mb": model_size_mb,
            "ngram_size_bytes": ngram_size_bytes,
            "ngram_size_mb": ngram_size_mb,
            "total_artifact_size_bytes": total_size_bytes,
            "total_artifact_size_mb": total_size_mb,
            "meets_25mb_gate": total_size_bytes < 25 * 1024 * 1024,
            "meets_10mb_stretch_goal": total_size_bytes < 10 * 1024 * 1024,
            "meets_5mb_compact_goal": total_size_bytes < 5 * 1024 * 1024,
            "num_trees": model_meta["num_trees"],
        },
        "dataset_provenance": {
            "source": prep_summary["dataset_source"],
            "license": prep_summary["dataset_license"],
            "input_filename": prep_summary["input_filename"],
            "input_sha256": prep_summary["input_sha256"],
            "raw_total_rows": prep_summary["raw_total_rows"],
            "raw_type_counts": prep_summary["raw_type_counts"],
            "excluded_classes": prep_summary["excluded_classes"],
            "post_filter_rows": prep_summary["post_filter_rows"],
            "invalid_rows_dropped": prep_summary["invalid_rows_dropped"],
            "conflict_urls_dropped": prep_summary["conflict_urls_dropped"],
            "conflict_rows_dropped": prep_summary["conflict_rows_dropped"],
            "duplicate_rows_dropped": prep_summary["duplicate_rows_dropped"],
            "final_unique_rows": prep_summary["final_unique_rows"],
            "final_unique_groups": prep_summary["final_unique_groups"],
        },
        "split_integrity": {
            "grouped_split_overlap_assertions": prep_summary["grouped_split_overlap_assertions"],
            "random_split_leakage_stats": prep_summary["random_split_leakage_stats"],
            "grouped_splits": prep_summary["grouped_splits"],
        },
        "grouped_test_metrics": grouped_test_metrics,
        "grouped_val_metrics": train_payload["grouped_val_metrics"],
        "random_split_comparison": {
            "lgbm_random_test": train_payload["random_split_lgbm"]["test_metrics"],
            "lgbm_grouped_test": grouped_test_metrics,
            "pr_auc_inflation_delta": round(
                train_payload["random_split_lgbm"]["test_metrics"]["pr_auc"]
                - grouped_test_metrics["pr_auc"],
                6,
            ),
            "f1_inflation_delta": round(
                train_payload["random_split_lgbm"]["test_metrics"]["f1"]
                - grouped_test_metrics["f1"],
                6,
            ),
        },
        "baseline_comparison": {
            "tfidf_logreg_grouped_test": train_payload["baseline"]["test_metrics"],
            "lgbm_grouped_test": grouped_test_metrics,
            "baseline_model_name": train_payload["baseline"]["model_name"],
        },
        "ablation_table": train_payload["ablation_table"],
        "calibration_comparison_val": train_payload["calibration_comparison_val"],
        "pr_curve_grouped_test": _downsample_pr_curve(y_test, cal_probs),
        "reliability_bins_grouped_test": _reliability_bins(y_test, cal_probs),
        "sanity_benchmark": sanity_results,
        "acceptance_gates": {
            "zero_domain_overlap": bool(
                prep_summary["grouped_split_overlap_assertions"]["all_zero"]
            ),
            "beats_tfidf_baseline_pr_auc": grouped_test_metrics["pr_auc"] > baseline_pr_auc,
            "pr_auc_target_0_90": grouped_test_metrics["pr_auc"] >= 0.90,
            "artifact_under_25mb": total_size_bytes < 25 * 1024 * 1024,
            "artifact_under_10mb_stretch": total_size_bytes < 10 * 1024 * 1024,
            "artifact_under_5mb_compact": total_size_bytes < 5 * 1024 * 1024,
        },
        "caveats_and_limitations": {
            "base_rate_shift": (
                "Calibrated probabilities reflect the binary phishing prevalence in the "
                "historical Kaggle dataset (~17%), not live enterprise email or web traffic."
            ),
            "url_only_blind_spots": (
                "URL-only lexical models cannot inspect rendered HTML/DOM, credential forms, "
                "or compromised legitimate websites/SaaS links (e.g., Google Forms or Notion)."
            ),
            "th_rdap_coverage": (
                "Thai ccTLDs (.th, .co.th, .ac.th, .go.th) lack standard IANA HTTPS RDAP "
                "endpoints and are reported explicitly as unsupported_tld."
            ),
        },
    }

    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate eval_report.json from trained artifacts.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--sanity-path", type=Path, default=Path("data/sanity_urls.json"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()

    report = run_evaluation(
        data_dir=args.data_dir,
        sanity_path=args.sanity_path,
        artifacts_dir=args.artifacts_dir,
    )
    summary_out = {
        "selected_ablation_config": report["selected_ablation_config"],
        "artifact_metrics": report["artifact_metrics"],
        "grouped_test_metrics": report["grouped_test_metrics"],
        "random_vs_grouped_delta": {
            "pr_auc_delta": report["random_split_comparison"]["pr_auc_inflation_delta"],
            "f1_delta": report["random_split_comparison"]["f1_inflation_delta"],
            "random_leaked_test_row_pct": report["split_integrity"]["random_split_leakage_stats"][
                "leaked_test_row_pct"
            ],
        },
        "baseline_test_pr_auc": report["baseline_comparison"]["tfidf_logreg_grouped_test"][
            "pr_auc"
        ],
        "sanity_benchmark": {
            "benign_fpr": report["sanity_benchmark"]["benign_fpr"],
            "phishing_tpr": report["sanity_benchmark"]["phishing_tpr"],
            "misclassified_count": len(report["sanity_benchmark"]["misclassified_samples"]),
            "misclassified_samples": report["sanity_benchmark"]["misclassified_samples"],
        },
        "acceptance_gates": report["acceptance_gates"],
    }
    print(json.dumps(summary_out, indent=2))


if __name__ == "__main__":
    main()
