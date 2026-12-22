"""M1 (Fast-Path 1-Hop Streaming Windowed LightGBM) and M1-NoFormat models."""

from __future__ import annotations

import gc
import time
from pathlib import Path

import numpy as np
import polars as pl

from aml_dual_path.features.streaming_1hop import (
    STREAMING_1HOP_FEATURE_COLS,
    compute_causal_1hop_features,
)
from aml_dual_path.models.m0_baseline import (
    CATEGORICAL_M0_BASE,
    _build_feature_matrix,
    _evaluate_on_test,
    _fit_and_calibrate,
    _fit_category_maps,
)

REQUIRED_TX_COLS: list[str] = [
    "tx_id",
    "timestamp_epoch",
    "from_bank",
    "from_account",
    "to_bank",
    "to_account",
    "amount_received",
    "amount_paid",
]


def build_and_save_1hop_features(
    split_dir: str | Path,
    overwrite: bool = False,
) -> Path:
    """Compute strictly causal 1-hop features across train+val+test stream and cache as Parquet.

    Concatenating train -> val -> test chronologically warms rolling windows across split
    boundaries exactly as in production streaming, while strict `closed='left'` arrival-order
    windows guarantee zero future leakage.
    """
    split_dir = Path(split_dir)
    out_path = split_dir / "features_1hop.parquet"
    if out_path.exists() and not overwrite:
        return out_path

    full_stream = pl.concat(
        [
            pl.read_parquet(split_dir / "train.parquet", columns=REQUIRED_TX_COLS),
            pl.read_parquet(split_dir / "val.parquet", columns=REQUIRED_TX_COLS),
            pl.read_parquet(split_dir / "test.parquet", columns=REQUIRED_TX_COLS),
        ]
    )
    feats = compute_causal_1hop_features(full_stream)
    del full_stream
    gc.collect()

    feats.write_parquet(out_path, compression="zstd")
    return out_path


def _load_split_with_1hop(
    split_parquet: Path,
    feat_parquet: Path,
    base_cols: list[str],
    cat_maps: dict[str, dict[str, int]],
    include_payment_format: bool,
    extra_cols: list[str] | None = None,
) -> tuple[np.ndarray, list[str], list[int], np.ndarray, np.ndarray | None]:
    read_cols = list(dict.fromkeys(["tx_id", *base_cols, *(extra_cols or [])]))
    df = pl.read_parquet(split_parquet, columns=read_cols)

    tx_min = int(df["tx_id"].min())
    tx_max = int(df["tx_id"].max())

    # Lazy predicate pushdown on tx_id reads only the needed split's feature rows
    feat_slice = (
        pl.scan_parquet(feat_parquet)
        .filter((pl.col("tx_id") >= tx_min) & (pl.col("tx_id") <= tx_max))
        .collect()
    )
    joined = df.join(feat_slice, on="tx_id", how="left")
    del df, feat_slice

    X_base, base_names, cat_indices = _build_feature_matrix(
        joined, cat_maps, include_payment_format
    )
    X_1hop = (
        joined.select(list(STREAMING_1HOP_FEATURE_COLS))
        .to_numpy()
        .astype(np.float32, copy=False)
    )
    X = np.concatenate([X_base, X_1hop], axis=1)
    del X_base, X_1hop

    y = joined["is_laundering"].to_numpy().astype(np.int8)
    buckets = joined["pattern_bucket"].to_numpy() if extra_cols and "pattern_bucket" in extra_cols else None
    feature_names = base_names + list(STREAMING_1HOP_FEATURE_COLS)
    del joined
    gc.collect()
    return X, feature_names, cat_indices, y, buckets


def run_m1_from_parquet_dir(
    split_dir: str | Path,
    include_payment_format: bool = True,
    num_boost_round: int = 300,
    early_stopping_rounds: int = 30,
    seed: int = 42,
    save_test_scores_path: str | Path | None = None,
) -> dict:
    """Train and evaluate M1 (or M1-NoFormat) LightGBM using cached strictly causal 1-hop features."""
    split_dir = Path(split_dir)
    feat_parquet = build_and_save_1hop_features(split_dir, overwrite=False)

    model_name = "M1" if include_payment_format else "M1-NoFormat"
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

    # Fit categorical maps strictly on train split
    train_cats_df = pl.read_parquet(split_dir / "train.parquet", columns=list(cat_cols))
    cat_maps = _fit_category_maps(train_cats_df, cat_cols)
    del train_cats_df

    X_train, feature_names, cat_indices, y_train, _ = _load_split_with_1hop(
        split_dir / "train.parquet", feat_parquet, base_cols, cat_maps, include_payment_format
    )
    X_val, _, _, y_val, _ = _load_split_with_1hop(
        split_dir / "val.parquet", feat_parquet, base_cols, cat_maps, include_payment_format
    )

    booster, val_metrics, f1_t, fpr1_t, fpr05_t, train_sec = _fit_and_calibrate(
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

    X_test, _, _, y_test, test_buckets = _load_split_with_1hop(
        split_dir / "test.parquet",
        feat_parquet,
        base_cols,
        cat_maps,
        include_payment_format,
        extra_cols=["pattern_bucket"],
    )

    if save_test_scores_path is not None:
        scores = booster.predict(X_test, num_iteration=booster.best_iteration)
        Path(save_test_scores_path).parent.mkdir(parents=True, exist_ok=True)
        np.save(save_test_scores_path, scores.astype(np.float32))

    return _evaluate_on_test(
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
