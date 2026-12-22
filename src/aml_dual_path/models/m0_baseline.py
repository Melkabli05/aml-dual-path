"""M0 (Raw Tabular LightGBM) and M0-NoFormat (ACH Shortcut Audit) baselines."""

from __future__ import annotations

import gc
import time
from pathlib import Path

import numpy as np
import polars as pl

from aml_dual_path.models.lightgbm_common import (
    CATEGORICAL_M0_BASE,
    build_feature_matrix,
    evaluate_on_test,
    fit_and_calibrate,
    fit_category_maps,
)

NUMERIC_M0_FEATURES: tuple[str, ...] = (
    "amount_received",
    "amount_paid",
    "log1p_amount_received",
    "log1p_amount_paid",
    "amount_diff",
    "amount_ratio",
    "same_currency",
    "same_bank",
    "self_transfer",
    "hour_of_day",
    "day_of_week",
)


M0_FEATURES: tuple[str, ...] = NUMERIC_M0_FEATURES + CATEGORICAL_M0_BASE + ("payment_format",)
M0_NO_FORMAT_FEATURES: tuple[str, ...] = NUMERIC_M0_FEATURES + CATEGORICAL_M0_BASE


def train_and_evaluate_m0(
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    test_df: pl.DataFrame,
    include_payment_format: bool = True,
    num_boost_round: int = 300,
    early_stopping_rounds: int = 30,
    seed: int = 42,
) -> dict:
    """Train M0 (or M0-NoFormat) LightGBM on in-memory chronological DataFrames."""
    model_name = "M0" if include_payment_format else "M0-NoFormat"
    cat_cols = CATEGORICAL_M0_BASE + (("payment_format",) if include_payment_format else ())

    t_start = time.perf_counter()
    cat_maps = fit_category_maps(train_df, cat_cols)

    X_train, feature_names, cat_indices = build_feature_matrix(
        train_df, cat_maps, include_payment_format
    )
    y_train = train_df["is_laundering"].to_numpy().astype(np.int8)

    X_val, _, _ = build_feature_matrix(val_df, cat_maps, include_payment_format)
    y_val = val_df["is_laundering"].to_numpy().astype(np.int8)

    booster, val_metrics, f1_t, fpr1_t, fpr05_t, train_sec = fit_and_calibrate(
        X_train,
        y_train,
        X_val,
        y_val,
        feature_names,
        cat_indices,
        num_boost_round,
        early_stopping_rounds,
        seed,
    )

    X_test, _, _ = build_feature_matrix(test_df, cat_maps, include_payment_format)
    y_test = test_df["is_laundering"].to_numpy().astype(np.int8)
    test_buckets = test_df["pattern_bucket"].to_numpy()

    return evaluate_on_test(
        booster,
        model_name,
        include_payment_format,
        feature_names,
        val_metrics,
        f1_t,
        fpr1_t,
        fpr05_t,
        X_test,
        y_test,
        test_buckets,
        train_sec,
        t_start,
        seed=seed,
    )


def run_m0_from_parquet_dir(
    split_dir: str | Path,
    include_payment_format: bool = True,
    num_boost_round: int = 300,
    early_stopping_rounds: int = 30,
    seed: int = 42,
) -> dict:
    """Memory-lean runner that loads train/val/test Parquets sequentially for 32M+ edge scale."""
    split_dir = Path(split_dir)
    model_name = "M0" if include_payment_format else "M0-NoFormat"
    cat_cols = CATEGORICAL_M0_BASE + (("payment_format",) if include_payment_format else ())
    base_cols = [
        "timestamp_epoch",
        "from_bank",
        "from_account",
        "to_bank",
        "to_account",
        "amount_received",
        "receiving_currency",
        "amount_paid",
        "payment_currency",
        "is_laundering",
    ]
    if include_payment_format:
        base_cols.append("payment_format")

    t_start = time.perf_counter()

    train_df = pl.read_parquet(split_dir / "train.parquet", columns=base_cols)
    cat_maps = fit_category_maps(train_df, cat_cols)
    X_train, feature_names, cat_indices = build_feature_matrix(
        train_df, cat_maps, include_payment_format
    )
    y_train = train_df["is_laundering"].to_numpy().astype(np.int8)
    del train_df
    gc.collect()

    val_df = pl.read_parquet(split_dir / "val.parquet", columns=base_cols)
    X_val, _, _ = build_feature_matrix(val_df, cat_maps, include_payment_format)
    y_val = val_df["is_laundering"].to_numpy().astype(np.int8)
    del val_df
    gc.collect()

    booster, val_metrics, f1_t, fpr1_t, fpr05_t, train_sec = fit_and_calibrate(
        X_train,
        y_train,
        X_val,
        y_val,
        feature_names,
        cat_indices,
        num_boost_round,
        early_stopping_rounds,
        seed,
    )
    del X_train, y_train, X_val, y_val
    gc.collect()

    test_df = pl.read_parquet(split_dir / "test.parquet", columns=[*base_cols, "pattern_bucket"])
    X_test, _, _ = build_feature_matrix(test_df, cat_maps, include_payment_format)
    y_test = test_df["is_laundering"].to_numpy().astype(np.int8)
    test_buckets = test_df["pattern_bucket"].to_numpy()
    del test_df
    gc.collect()

    return evaluate_on_test(
        booster,
        model_name,
        include_payment_format,
        feature_names,
        val_metrics,
        f1_t,
        fpr1_t,
        fpr05_t,
        X_test,
        y_test,
        test_buckets,
        train_sec,
        t_start,
        seed=seed,
    )
