"""M1 (Fast-Path 1-Hop Streaming Windowed LightGBM) and M1-NoFormat models."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
import pyarrow.parquet as pq

from aml_dual_path.eval.metrics import (
    compute_aml_metrics,
    find_best_f1_threshold,
    find_threshold_at_fpr,
)
from aml_dual_path.features.streaming_1hop import (
    STREAMING_1HOP_FEATURE_COLS,
    compute_causal_1hop_features_to_parquet,
)
from aml_dual_path.models.m0_baseline import (
    CATEGORICAL_M0_BASE,
    _build_feature_matrix,
    _default_lgb_params,
    _evaluate_on_test,
    _fit_category_maps,
)


def build_and_save_1hop_features(
    split_dir: str | Path,
    overwrite: bool = False,
) -> Path:
    """Compute strictly causal 1-hop features across train+val+test stream and cache as Parquet.

    Uses DuckDB out-of-core node encoding + O(N) C++17 sliding windows into a flat buffer
    + chunked ZSTD Parquet writer so 32M-row datasets fit cleanly inside 15 GB RAM.
    """
    split_dir = Path(split_dir)
    out_path = split_dir / "features_1hop.parquet"
    if out_path.exists() and not overwrite:
        return out_path

    return compute_causal_1hop_features_to_parquet(split_dir, out_path)


def _load_split_with_1hop(
    split_parquet: Path,
    feat_parquet: Path,
    base_cols: list[str],
    cat_maps: dict[str, dict[str, int]],
    include_payment_format: bool,
    extra_cols: list[str] | None = None,
    sort_by_tx_id: bool = False,
) -> tuple[np.ndarray, list[str], list[int], np.ndarray, np.ndarray | None]:
    """Load base + 47 causal 1-hop features directly into one pre-allocated float32 matrix.

    Uses Fortran-order layout so each feature column is contiguous in memory, avoiding
    strided cache misses when filling 47 columns across 19M+ rows. When `sort_by_tx_id=True`,
    contiguous splits fill via zero-scatter slice assignment.
    """
    read_cols = list(dict.fromkeys(["tx_id", *base_cols, *(extra_cols or [])]))
    df = pl.read_parquet(split_parquet, columns=read_cols)
    if sort_by_tx_id:
        df = df.sort("tx_id")
    n = df.height

    tx_ids = df["tx_id"].to_numpy().astype(np.int64, copy=False)
    y = df["is_laundering"].to_numpy().astype(np.int8, copy=True)
    buckets = (
        df["pattern_bucket"].to_numpy().copy()
        if extra_cols and "pattern_bucket" in extra_cols
        else None
    )
    X_base, base_names, cat_indices = _build_feature_matrix(
        df, cat_maps, include_payment_format
    )
    del df
    gc.collect()

    n_base = X_base.shape[1]
    feat_cols = list(STREAMING_1HOP_FEATURE_COLS)
    n_1hop = len(feat_cols)

    X = np.empty((n, n_base + n_1hop), dtype=np.float32, order="F")
    for j in range(n_base):
        X[:, j] = X_base[:, j]
    del X_base
    gc.collect()

    tx_min = int(tx_ids.min())
    tx_max = int(tx_ids.max())
    span = tx_max - tx_min + 1
    is_contiguous_sorted = (
        span == n
        and bool(np.all(tx_ids[1:] == tx_ids[:-1] + 1)) if n > 1 else True
    )
    use_direct_lut = (not is_contiguous_sorted) and (span <= max(2 * n, 1_000_000))

    if use_direct_lut:
        row_of_offset = np.full(span, -1, dtype=np.int32)
        row_of_offset[tx_ids - tx_min] = np.arange(n, dtype=np.int32)
    elif not is_contiguous_sorted:
        order = np.argsort(tx_ids)
        sorted_tx = tx_ids[order]

    pf = pq.ParquetFile(feat_parquet)
    filled = 0
    for rg_idx in range(pf.num_row_groups):
        tx_tbl = pf.read_row_group(rg_idx, columns=["tx_id"])
        rg_tx = tx_tbl.column(0).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        if len(rg_tx) == 0:
            continue
        rg_min = int(rg_tx[0])
        rg_max = int(rg_tx[-1])
        if rg_min <= rg_max and (rg_max < tx_min or rg_min > tx_max):
            if int(rg_tx.max()) < tx_min or int(rg_tx.min()) > tx_max:
                continue

        # Fast contiguous slice path when both split and feature row group are contiguous
        if (
            is_contiguous_sorted
            and rg_max - rg_min + 1 == len(rg_tx)
            and rg_tx[0] == rg_min
            and rg_tx[-1] == rg_max
        ):
            s_tx = max(tx_min, rg_min)
            e_tx = min(tx_max, rg_max)
            if s_tx > e_tx:
                continue
            src_s = s_tx - rg_min
            src_e = e_tx - rg_min + 1
            dst_s = s_tx - tx_min
            dst_e = e_tx - tx_min + 1
            rg_tbl = pf.read_row_group(rg_idx, columns=feat_cols)
            for j in range(n_1hop):
                col_arr = rg_tbl.column(j).to_numpy(zero_copy_only=False)
                X[dst_s:dst_e, n_base + j] = col_arr[src_s:src_e]
            filled += dst_e - dst_s
            continue

        in_range = (rg_tx >= tx_min) & (rg_tx <= tx_max)
        if not np.any(in_range):
            continue

        cand_idx = np.flatnonzero(in_range)
        cand_tx = rg_tx[cand_idx]
        if is_contiguous_sorted:
            src_idx = cand_idx
            dst_rows = (cand_tx - tx_min).astype(np.int32, copy=False)
        elif use_direct_lut:
            dst = row_of_offset[cand_tx - tx_min]
            valid = dst >= 0
            src_idx = cand_idx[valid]
            dst_rows = dst[valid]
        else:
            pos = np.searchsorted(sorted_tx, cand_tx)
            valid = (pos < n) & (sorted_tx[np.minimum(pos, n - 1)] == cand_tx)
            src_idx = cand_idx[valid]
            dst_rows = order[pos[valid]]

        if len(dst_rows) == 0:
            continue

        rg_tbl = pf.read_row_group(rg_idx, columns=feat_cols)
        full_match = len(src_idx) == len(rg_tx)
        for j in range(n_1hop):
            col_arr = rg_tbl.column(j).to_numpy(zero_copy_only=False)
            X[dst_rows, n_base + j] = col_arr if full_match else col_arr[src_idx]
        filled += len(dst_rows)

    if filled != n:
        raise ValueError(
            f"Feature alignment mismatch for {split_parquet}: matched {filled} of {n} tx_ids."
        )

    feature_names = base_names + feat_cols
    del tx_ids
    if use_direct_lut:
        del row_of_offset
    gc.collect()
    return X, feature_names, cat_indices, y, buckets


def run_m1_from_parquet_dir(
    split_dir: str | Path,
    include_payment_format: bool = True,
    num_boost_round: int = 300,
    early_stopping_rounds: int = 30,
    seed: int = 42,
    save_test_scores_path: str | Path | None = None,
    save_val_scores_path: str | Path | None = None,
    save_model_path: str | Path | None = None,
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

    # Construct binned LightGBM training dataset and immediately free raw float32 X_train
    X_train, feature_names, cat_indices, y_train, _ = _load_split_with_1hop(
        split_dir / "train.parquet",
        feat_parquet,
        base_cols,
        cat_maps,
        include_payment_format,
        sort_by_tx_id=True,
    )
    n_train = len(y_train)
    lgb_params = _default_lgb_params(seed, n_train)
    # On large validation splits (>2M rows), use O(N) calibrated binary_logloss for per-round
    # early stopping instead of O(N log N) sorting every round; full val/test PR-AUC is still
    # computed exactly after training.
    if n_train > 6_000_000:
        lgb_params["metric"] = "binary_logloss"

    dtrain = lgb.Dataset(
        X_train,
        label=y_train,
        feature_name=feature_names,
        categorical_feature=cat_indices,
        params=lgb_params,
        free_raw_data=True,
    ).construct()
    del X_train, y_train
    gc.collect()

    X_val, _, _, y_val, _ = _load_split_with_1hop(
        split_dir / "val.parquet", feat_parquet, base_cols, cat_maps, include_payment_format
    )
    dval = lgb.Dataset(
        X_val,
        label=y_val,
        reference=dtrain,
        feature_name=feature_names,
        categorical_feature=cat_indices,
        params=lgb_params,
        free_raw_data=True,
    ).construct()

    t_train0 = time.perf_counter()
    booster = lgb.train(
        lgb_params,
        dtrain,
        num_boost_round=num_boost_round,
        valid_sets=[dval],
        valid_names=["val"],
        callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
    )
    train_sec = time.perf_counter() - t_train0
    del dtrain, dval
    gc.collect()

    val_scores = booster.predict(X_val, num_iteration=booster.best_iteration)
    f1_t = find_best_f1_threshold(y_val, val_scores)
    fpr1_t = find_threshold_at_fpr(y_val, val_scores, target_fpr=0.01)
    fpr05_t = find_threshold_at_fpr(y_val, val_scores, target_fpr=0.005)
    val_metrics = compute_aml_metrics(y_val, val_scores, f1_t, fpr1_t, fpr05_t)

    if save_val_scores_path is not None:
        Path(save_val_scores_path).parent.mkdir(parents=True, exist_ok=True)
        np.save(save_val_scores_path, val_scores.astype(np.float32))
    if save_model_path is not None:
        model_path = Path(save_model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        booster.save_model(str(model_path), num_iteration=booster.best_iteration)
        meta_path = model_path.with_suffix(".meta.json")
        meta_path.write_text(
            json.dumps(
                {
                    "model_name": model_name,
                    "include_payment_format": include_payment_format,
                    "features": feature_names,
                    "cat_maps": cat_maps,
                    "best_iteration": int(booster.best_iteration),
                    "f1_threshold": float(f1_t),
                    "fpr_1pct_threshold": float(fpr1_t),
                    "fpr_05pct_threshold": float(fpr05_t),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    del X_val, y_val, val_scores
    gc.collect()

    X_test, _, _, y_test, test_buckets = _load_split_with_1hop(
        split_dir / "test.parquet",
        feat_parquet,
        base_cols,
        cat_maps,
        include_payment_format,
        extra_cols=["pattern_bucket"],
    )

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
        save_test_scores_path=save_test_scores_path,
    )
