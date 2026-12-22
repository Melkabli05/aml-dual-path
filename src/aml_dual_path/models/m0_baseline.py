"""M0 (Raw Tabular LightGBM) and M0-NoFormat (ACH Shortcut Audit) baselines."""

from __future__ import annotations

import gc
import resource
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from aml_dual_path.eval.metrics import (
    compute_aml_metrics,
    compute_typology_recall,
    find_best_f1_threshold,
    find_threshold_at_fpr,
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

CATEGORICAL_M0_BASE: tuple[str, ...] = (
    "receiving_currency",
    "payment_currency",
)

M0_FEATURES: tuple[str, ...] = NUMERIC_M0_FEATURES + CATEGORICAL_M0_BASE + ("payment_format",)
M0_NO_FORMAT_FEATURES: tuple[str, ...] = NUMERIC_M0_FEATURES + CATEGORICAL_M0_BASE


def _fit_category_maps(
    train_df: pl.DataFrame,
    cat_cols: tuple[str, ...],
) -> dict[str, dict[str, int]]:
    maps: dict[str, dict[str, int]] = {}
    for col in cat_cols:
        uniques = sorted(v for v in train_df[col].unique().to_list() if v is not None)
        maps[col] = {val: idx for idx, val in enumerate(uniques)}
    return maps


def _build_feature_matrix(
    df: pl.DataFrame,
    cat_maps: dict[str, dict[str, int]],
    include_payment_format: bool,
) -> tuple[np.ndarray, list[str], list[int]]:
    """Build purely transaction-level (0-hop) tabular features as a compact float32 matrix."""
    cat_cols = CATEGORICAL_M0_BASE + (("payment_format",) if include_payment_format else ())

    exprs = [
        pl.col("amount_received").cast(pl.Float32).alias("amount_received"),
        pl.col("amount_paid").cast(pl.Float32).alias("amount_paid"),
        pl.col("amount_received").clip(lower_bound=0.0).log1p().cast(pl.Float32).alias("log1p_amount_received"),
        pl.col("amount_paid").clip(lower_bound=0.0).log1p().cast(pl.Float32).alias("log1p_amount_paid"),
        (pl.col("amount_received") - pl.col("amount_paid")).cast(pl.Float32).alias("amount_diff"),
        (pl.col("amount_received") / (pl.col("amount_paid") + 1e-6)).cast(pl.Float32).alias("amount_ratio"),
        (pl.col("receiving_currency") == pl.col("payment_currency")).cast(pl.Float32).alias("same_currency"),
        (pl.col("from_bank") == pl.col("to_bank")).cast(pl.Float32).alias("same_bank"),
        (
            (pl.col("from_bank") == pl.col("to_bank"))
            & (pl.col("from_account") == pl.col("to_account"))
        )
        .cast(pl.Float32)
        .alias("self_transfer"),
        ((pl.col("timestamp_epoch") % 86400) // 3600).cast(pl.Float32).alias("hour_of_day"),
        (((pl.col("timestamp_epoch") // 86400) + 4) % 7).cast(pl.Float32).alias("day_of_week"),
    ]

    for col in cat_cols:
        mapping = cat_maps[col]
        exprs.append(
            pl.col(col)
            .replace_strict(mapping, default=-1, return_dtype=pl.Int32)
            .cast(pl.Float32)
            .alias(col)
        )

    feat_df = df.select(exprs)
    feature_names = feat_df.columns
    cat_indices = [feature_names.index(c) for c in cat_cols]
    X = feat_df.to_numpy().astype(np.float32, copy=False)
    return X, feature_names, cat_indices


def _default_lgb_params(seed: int, n_train: int) -> dict:
    """Calibrated binary log-loss hyperparameters avoiding probability saturation under 1:1000 imbalance."""
    return {
        "objective": "binary",
        "metric": "average_precision",
        "boosting_type": "gbdt",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": min(100, max(5, n_train // 50)),
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "max_delta_step": 2.0,
        "scale_pos_weight": 1.0,
        "force_col_wise": True,
        "seed": seed,
        "n_jobs": -1,
        "verbose": -1,
    }


def _fit_and_calibrate(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    feature_names: list[str],
    cat_indices: list[int],
    num_boost_round: int,
    early_stopping_rounds: int,
    seed: int,
) -> tuple[lgb.Booster, dict, float, float, float, float]:
    dtrain = lgb.Dataset(
        X_train,
        label=y_train,
        feature_name=feature_names,
        categorical_feature=cat_indices,
        free_raw_data=True,
    )
    dval = lgb.Dataset(
        X_val,
        label=y_val,
        reference=dtrain,
        feature_name=feature_names,
        categorical_feature=cat_indices,
        free_raw_data=True,
    )

    t_train0 = time.perf_counter()
    booster = lgb.train(
        _default_lgb_params(seed, len(y_train)),
        dtrain,
        num_boost_round=num_boost_round,
        valid_sets=[dval],
        valid_names=["val"],
        callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
    )
    train_seconds = time.perf_counter() - t_train0

    val_scores = booster.predict(X_val, num_iteration=booster.best_iteration)
    f1_thresh = find_best_f1_threshold(y_val, val_scores)
    fpr_1pct_thresh = find_threshold_at_fpr(y_val, val_scores, target_fpr=0.01)
    fpr_05pct_thresh = find_threshold_at_fpr(y_val, val_scores, target_fpr=0.005)
    val_metrics = compute_aml_metrics(
        y_val, val_scores, f1_thresh, fpr_1pct_thresh, fpr_05pct_thresh
    )
    return booster, val_metrics, f1_thresh, fpr_1pct_thresh, fpr_05pct_thresh, train_seconds


def _evaluate_on_test(
    booster: lgb.Booster,
    model_name: str,
    include_payment_format: bool,
    feature_names: list[str],
    val_metrics: dict,
    f1_thresh: float,
    fpr_1pct_thresh: float,
    fpr_05pct_thresh: float,
    X_test: np.ndarray,
    y_test: np.ndarray,
    test_buckets: np.ndarray,
    train_seconds: float,
    t_start: float,
    seed: int = 42,
    save_test_scores_path: str | Path | None = None,
) -> dict:
    from aml_dual_path.utils.provenance import collect_hardware_info

    t_pred0 = time.perf_counter()
    test_scores = booster.predict(X_test, num_iteration=booster.best_iteration)
    pred_seconds = time.perf_counter() - t_pred0
    throughput_tx_per_sec = float(len(y_test) / pred_seconds) if pred_seconds > 0 else 0.0

    if save_test_scores_path is not None:
        Path(save_test_scores_path).parent.mkdir(parents=True, exist_ok=True)
        np.save(save_test_scores_path, test_scores.astype(np.float32))

    sample_n = min(200, len(X_test))
    latencies_ms = []
    for i in range(sample_n):
        t0 = time.perf_counter()
        booster.predict(X_test[i : i + 1], num_iteration=booster.best_iteration)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    lat_arr = np.asarray(latencies_ms, dtype=np.float64)

    test_metrics = compute_aml_metrics(
        y_test, test_scores, f1_thresh, fpr_1pct_thresh, fpr_05pct_thresh
    )
    typology_at_f1 = compute_typology_recall(y_test, test_scores, test_buckets, f1_thresh)
    typology_at_1pct = compute_typology_recall(y_test, test_scores, test_buckets, fpr_1pct_thresh)

    importances = booster.feature_importance(importance_type="gain")
    feat_imp = sorted(
        [
            {"feature": name, "gain": float(val)}
            for name, val in zip(feature_names, importances)
        ],
        key=lambda x: x["gain"],
        reverse=True,
    )
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    return {
        "model_name": model_name,
        "include_payment_format": include_payment_format,
        "seed": int(seed),
        "hardware": collect_hardware_info(device="cpu"),
        "features": feature_names,
        "best_iteration": int(booster.best_iteration),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "test_typology_recall_at_f1": typology_at_f1,
        "test_typology_recall_at_1pct_fpr": typology_at_1pct,
        "feature_importance_gain": feat_imp,
        "systems": {
            "train_seconds": round(train_seconds, 2),
            "total_seconds": round(time.perf_counter() - t_start, 2),
            "batch_predict_seconds": round(pred_seconds, 3),
            "batch_throughput_tx_per_sec": round(throughput_tx_per_sec, 1),
            "single_event_latency_ms": {
                "p50": round(float(np.percentile(lat_arr, 50)), 3),
                "p95": round(float(np.percentile(lat_arr, 95)), 3),
                "p99": round(float(np.percentile(lat_arr, 99)), 3),
            },
            "peak_rss_mb": round(float(peak_rss_mb), 1),
        },
    }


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
    cat_maps = _fit_category_maps(train_df, cat_cols)

    X_train, feature_names, cat_indices = _build_feature_matrix(
        train_df, cat_maps, include_payment_format
    )
    y_train = train_df["is_laundering"].to_numpy().astype(np.int8)

    X_val, _, _ = _build_feature_matrix(val_df, cat_maps, include_payment_format)
    y_val = val_df["is_laundering"].to_numpy().astype(np.int8)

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

    X_test, _, _ = _build_feature_matrix(test_df, cat_maps, include_payment_format)
    y_test = test_df["is_laundering"].to_numpy().astype(np.int8)
    test_buckets = test_df["pattern_bucket"].to_numpy()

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
    cat_maps = _fit_category_maps(train_df, cat_cols)
    X_train, feature_names, cat_indices = _build_feature_matrix(
        train_df, cat_maps, include_payment_format
    )
    y_train = train_df["is_laundering"].to_numpy().astype(np.int8)
    del train_df
    gc.collect()

    val_df = pl.read_parquet(split_dir / "val.parquet", columns=base_cols)
    X_val, _, _ = _build_feature_matrix(val_df, cat_maps, include_payment_format)
    y_val = val_df["is_laundering"].to_numpy().astype(np.int8)
    del val_df
    gc.collect()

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

    test_df = pl.read_parquet(split_dir / "test.parquet", columns=base_cols + ["pattern_bucket"])
    X_test, _, _ = _build_feature_matrix(test_df, cat_maps, include_payment_format)
    y_test = test_df["is_laundering"].to_numpy().astype(np.int8)
    test_buckets = test_df["pattern_bucket"].to_numpy()
    del test_df
    gc.collect()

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
