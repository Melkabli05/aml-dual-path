from pathlib import Path

import numpy as np
import polars as pl

from aml_dual_path.features.streaming_1hop import STREAMING_1HOP_FEATURE_COLS
from aml_dual_path.models.m1_fast_path import (
    build_and_save_1hop_features,
    run_m1_from_parquet_dir,
)


def _write_synthetic_splits(split_dir: Path) -> None:
    split_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)
    n_total = 900
    base = 1_662_000_000

    # Create a strong 1-hop fan-out velocity signal for illicit transactions
    is_illicit = np.zeros(n_total, dtype=np.int8)
    src_accts = [f"S{i % 80}" for i in range(n_total)]
    dst_accts = [f"D{i % 80}" for i in range(n_total)]
    ts = np.arange(base, base + n_total * 30, 30, dtype=np.int64)
    amounts = rng.uniform(50, 500, size=n_total)
    p_fmt = rng.choice(["Cheque", "Credit Card", "ACH"], size=n_total)
    buckets = np.array(["BENIGN"] * n_total, dtype=object)

    # Inject 45 rapid burst fan-out illicit transactions from dedicated launderers
    for k in range(30, n_total, 20):
        src_accts[k - 2] = f"L{k // 100}"
        src_accts[k - 1] = f"L{k // 100}"
        src_accts[k] = f"L{k // 100}"
        dst_accts[k - 2] = f"M{k}_1"
        dst_accts[k - 1] = f"M{k}_2"
        dst_accts[k] = f"M{k}_3"
        is_illicit[k] = 1
        p_fmt[k] = "ACH"
        buckets[k] = "FAN-OUT"

    full = pl.DataFrame(
        {
            "tx_id": np.arange(n_total, dtype=np.int64),
            "timestamp_str": ["2022/09/01 00:00"] * n_total,
            "timestamp_epoch": ts,
            "from_bank": ["001"] * n_total,
            "from_account": src_accts,
            "to_bank": ["002"] * n_total,
            "to_account": dst_accts,
            "amount_received": amounts,
            "receiving_currency": ["US Dollar"] * n_total,
            "amount_paid": amounts,
            "payment_currency": ["US Dollar"] * n_total,
            "payment_format": p_fmt,
            "is_laundering": is_illicit,
            "pattern_bucket": buckets.tolist(),
            "attempt_id": np.where(is_illicit == 1, 1, -1).astype(np.int32),
        }
    )
    full.slice(0, 540).write_parquet(split_dir / "train.parquet")
    full.slice(540, 180).write_parquet(split_dir / "val.parquet")
    full.slice(720, 180).write_parquet(split_dir / "test.parquet")


def test_build_1hop_features_and_run_m1_with_and_without_format(tmp_path: Path):
    _write_synthetic_splits(tmp_path)

    feat_path = build_and_save_1hop_features(tmp_path)
    assert feat_path.exists()
    feat_df = pl.read_parquet(feat_path)
    assert feat_df.height == 900
    assert feat_df["tx_id"].to_list() == list(range(900))

    m1 = run_m1_from_parquet_dir(tmp_path, include_payment_format=True, num_boost_round=30)
    m1_nf = run_m1_from_parquet_dir(tmp_path, include_payment_format=False, num_boost_round=30)

    assert m1["model_name"] == "M1"
    assert m1_nf["model_name"] == "M1-NoFormat"
    assert "payment_format" in m1["features"]
    assert "payment_format" not in m1_nf["features"]
    for col in STREAMING_1HOP_FEATURE_COLS:
        assert col in m1["features"]
        assert col in m1_nf["features"]
    assert len(m1["test_typology_recall_at_1pct_fpr"]) == 9
    assert m1_nf["test_metrics"]["pr_auc"] > 0.3
    assert m1["seed"] == 42
    assert "cpu_model" in m1["hardware"] and "gpu" in m1["hardware"]
