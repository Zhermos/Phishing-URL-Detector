"""Reproducible dataset filtering, normalization, conflict removal, and eTLD+1 70/15/15 split."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from core.normalizer import URLNormalizer, ValidationError

ALLOWED_TYPES = ("phishing", "benign")


def sha256_file(path: Path) -> str:
    """Stream SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _deterministic_group_hash(group_key: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{group_key}".encode()).hexdigest()


def assign_stratified_group_splits(
    df: pd.DataFrame,
    *,
    group_col: str = "group_key",
    label_col: str = "label",
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> pd.Series:
    """Assign deterministic stratified 70/15/15 splits with ZERO group overlap.

    Groups are stratified by majority class label and packed by descending size
    with a seeded hash tie-breaker to match target row ratios accurately even
    when high-volume domains exist.
    """
    train_ratio, val_ratio, test_ratio = ratios
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")

    group_stats = (
        df.groupby(group_col, sort=False)[label_col]
        .agg(size="size", pos_rate="mean")
        .reset_index()
    )
    group_stats["stratum"] = (group_stats["pos_rate"] >= 0.5).astype(int)
    group_stats["tie_hash"] = [
        _deterministic_group_hash(str(k), seed) for k in group_stats[group_col]
    ]

    split_names = ("train", "val", "test")
    target_fracs = (train_ratio, val_ratio, test_ratio)
    group_to_split: dict[str, str] = {}

    for stratum_val in (1, 0):
        subset = group_stats[group_stats["stratum"] == stratum_val].sort_values(
            by=["size", "tie_hash"], ascending=[False, True]
        )
        total_rows = int(subset["size"].sum())
        if total_rows == 0:
            continue
        targets = [frac * total_rows for frac in target_fracs]
        counts = [0, 0, 0]

        for row in subset.itertuples(index=False):
            # Choose the split furthest below its target proportion.
            deficits = [(targets[i] - counts[i]) / max(targets[i], 1.0) for i in range(3)]
            best_idx = max(range(3), key=lambda i: deficits[i])
            group_to_split[str(getattr(row, group_col))] = split_names[best_idx]
            counts[best_idx] += int(row.size)

    return df[group_col].map(group_to_split)


def assign_stratified_random_splits(
    df: pd.DataFrame,
    *,
    label_col: str = "label",
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> pd.Series:
    """Assign a naive stratified random 70/15/15 split purely for leakage comparison."""
    rng = np.random.default_rng(seed)
    splits = np.empty(len(df), dtype=object)
    train_ratio, val_ratio, _ = ratios

    for label_val in (0, 1):
        idx = np.flatnonzero(df[label_col].to_numpy() == label_val)
        perm = rng.permutation(idx)
        n = len(perm)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))
        splits[perm[:n_train]] = "train"
        splits[perm[n_train : n_train + n_val]] = "val"
        splits[perm[n_train + n_val :]] = "test"

    return pd.Series(splits, index=df.index)


def prepare_dataset(
    input_csv: Path,
    output_dir: Path,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Run full deterministic data preparation and assert zero eTLD+1/IP overlap across splits."""
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_sha256 = sha256_file(input_csv)

    raw_df = pd.read_csv(input_csv, dtype={"url": str, "type": str})
    if not {"url", "type"}.issubset(raw_df.columns):
        raise ValueError(f"Input CSV must contain 'url' and 'type' columns; got {list(raw_df.columns)}")

    raw_type_counts = {str(k): int(v) for k, v in raw_df["type"].value_counts(dropna=False).items()}
    total_raw_rows = int(len(raw_df))

    # Filter strictly to binary phishing vs. benign (explicitly exclude defacement and malware).
    filtered_df = raw_df[raw_df["type"].isin(ALLOWED_TYPES)].copy()
    filtered_df = filtered_df.dropna(subset=["url", "type"])
    post_filter_rows = int(len(filtered_df))

    normalizer = URLNormalizer()
    records: list[dict[str, Any]] = []
    invalid_counts: dict[str, int] = {}

    for url_val, type_val in zip(filtered_df["url"], filtered_df["type"], strict=True):
        norm = normalizer.validate_and_normalize(str(url_val), source="user")
        if isinstance(norm, ValidationError):
            invalid_counts[norm.error_code] = invalid_counts.get(norm.error_code, 0) + 1
            continue
        records.append(
            {
                "raw_url": str(url_val).strip(" "),
                "canonical_url": norm.canonical_url,
                "host": norm.host,
                "group_key": norm.etld_plus_one,
                "is_ip_literal": norm.is_ip_literal,
                "label": 1 if type_val == "phishing" else 0,
            }
        )

    norm_df = pd.DataFrame(records)
    valid_rows = int(len(norm_df))

    # Conflict resolution: drop ALL rows for any canonical_url carrying opposing labels.
    label_nunique = norm_df.groupby("canonical_url", sort=False)["label"].nunique()
    conflict_urls = set(label_nunique[label_nunique > 1].index)
    conflict_mask = norm_df["canonical_url"].isin(conflict_urls)
    conflict_rows_dropped = int(conflict_mask.sum())
    conflict_urls_dropped = int(len(conflict_urls))

    clean_df = norm_df[~conflict_mask].copy()
    pre_dedup_rows = int(len(clean_df))
    clean_df = clean_df.drop_duplicates(subset=["canonical_url"], keep="first").reset_index(drop=True)
    duplicate_rows_dropped = pre_dedup_rows - int(len(clean_df))

    # Assign eTLD+1/IP grouped 70/15/15 splits and random 70/15/15 comparison splits.
    clean_df["group_split"] = assign_stratified_group_splits(clean_df, seed=seed)
    clean_df["random_split"] = assign_stratified_random_splits(clean_df, seed=seed)

    # Hard assertion: ZERO overlapping group keys across all 3 split pairs.
    train_groups = set(clean_df.loc[clean_df["group_split"] == "train", "group_key"])
    val_groups = set(clean_df.loc[clean_df["group_split"] == "val", "group_key"])
    test_groups = set(clean_df.loc[clean_df["group_split"] == "test", "group_key"])

    overlap_train_val = len(train_groups & val_groups)
    overlap_train_test = len(train_groups & test_groups)
    overlap_val_test = len(val_groups & test_groups)
    assert overlap_train_val == 0, f"Domain leakage train/val: {overlap_train_val}"
    assert overlap_train_test == 0, f"Domain leakage train/test: {overlap_train_test}"
    assert overlap_val_test == 0, f"Domain leakage val/test: {overlap_val_test}"

    # Quantify domain leakage in the naive random split for the Evaluation tab.
    rand_train_groups = set(clean_df.loc[clean_df["random_split"] == "train", "group_key"])
    rand_test_df = clean_df[clean_df["random_split"] == "test"]
    rand_test_groups = set(rand_test_df["group_key"])
    rand_overlap_groups = len(rand_train_groups & rand_test_groups)
    rand_leaked_test_rows = int(rand_test_df["group_key"].isin(rand_train_groups).sum())
    rand_leaked_test_row_pct = (
        round(100.0 * rand_leaked_test_rows / len(rand_test_df), 2) if len(rand_test_df) else 0.0
    )

    def _split_breakdown(col: str) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for name in ("train", "val", "test"):
            sub = clean_df[clean_df[col] == name]
            pos = int((sub["label"] == 1).sum())
            neg = int((sub["label"] == 0).sum())
            out[name] = {
                "rows": int(len(sub)),
                "phishing": pos,
                "benign": neg,
                "phishing_rate": round(pos / len(sub), 6) if len(sub) else 0.0,
                "unique_groups": int(sub["group_key"].nunique()),
            }
        return out

    summary: dict[str, Any] = {
        "dataset_source": "sid321axn/malicious-urls-dataset",
        "dataset_license": "Kaggle Community / Public Research Dataset (CC0 / Public Domain per Kaggle card)",
        "input_filename": input_csv.name,
        "input_sha256": dataset_sha256,
        "seed": seed,
        "raw_total_rows": total_raw_rows,
        "raw_type_counts": raw_type_counts,
        "excluded_classes": ["defacement", "malware"],
        "post_filter_rows": post_filter_rows,
        "invalid_rows_dropped": int(sum(invalid_counts.values())),
        "invalid_reasons": invalid_counts,
        "valid_normalized_rows": valid_rows,
        "conflict_urls_dropped": conflict_urls_dropped,
        "conflict_rows_dropped": conflict_rows_dropped,
        "duplicate_rows_dropped": duplicate_rows_dropped,
        "final_unique_rows": int(len(clean_df)),
        "final_unique_groups": int(clean_df["group_key"].nunique()),
        "grouped_split_overlap_assertions": {
            "train_val_overlap_groups": overlap_train_val,
            "train_test_overlap_groups": overlap_train_test,
            "val_test_overlap_groups": overlap_val_test,
            "all_zero": True,
        },
        "random_split_leakage_stats": {
            "train_test_overlapping_groups": rand_overlap_groups,
            "leaked_test_rows": rand_leaked_test_rows,
            "leaked_test_row_pct": rand_leaked_test_row_pct,
        },
        "grouped_splits": _split_breakdown("group_split"),
        "random_splits": _split_breakdown("random_split"),
    }

    parquet_path = output_dir / "prepared.parquet"
    summary_path = output_dir / "prep_summary.json"
    clean_df.to_parquet(parquet_path, index=False)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare binary phishing dataset with eTLD+1 splits.")
    parser.add_argument("--input-csv", type=Path, required=True, help="Path to malicious_phish.csv")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed"),
        help="Output directory for prepared.parquet and prep_summary.json",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    args = parser.parse_args()

    summary = prepare_dataset(args.input_csv, args.output_dir, seed=args.seed)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
