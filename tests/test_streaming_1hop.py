import numpy as np
import polars as pl
import pytest

from aml_dual_path.features.streaming_1hop import (
    STREAMING_1HOP_FEATURE_COLS,
    compute_causal_1hop_features,
)


def _make_tx_df(rows: list[tuple]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={
            "tx_id": pl.Int64,
            "timestamp_epoch": pl.Int64,
            "from_bank": pl.Utf8,
            "from_account": pl.Utf8,
            "to_bank": pl.Utf8,
            "to_account": pl.Utf8,
            "amount_received": pl.Float64,
            "receiving_currency": pl.Utf8,
            "amount_paid": pl.Float64,
            "payment_currency": pl.Utf8,
            "payment_format": pl.Utf8,
            "is_laundering": pl.Int8,
        },
        orient="row",
    )


def test_strict_causality_and_window_expiration():
    base = 1_662_000_000
    rows = [
        # tx 0: A -> B at t=0 (100)
        (0, base, "001", "A", "002", "B", 100.0, "US Dollar", 100.0, "US Dollar", "ACH", 0),
        # tx 1: A -> C at exact same timestamp t=0 (200) -> must see tx 0, NOT vice versa
        (1, base, "001", "A", "003", "C", 200.0, "US Dollar", 200.0, "US Dollar", "ACH", 0),
        # tx 2: A -> B at t=+1800s (30m) -> inside 1h window; sees 2 prior out (B, C) -> 2 unique dst
        (2, base + 1800, "001", "A", "002", "B", 300.0, "US Dollar", 300.0, "US Dollar", "ACH", 0),
        # tx 3: A -> D at t=+4000s (66m) -> tx 0 & tx 1 expired from 1h, tx 2 still in 1h; all 3 in 6h
        (3, base + 4000, "001", "A", "004", "D", 400.0, "US Dollar", 400.0, "US Dollar", "ACH", 0),
    ]
    df = _make_tx_df(rows)
    feats = compute_causal_1hop_features(df)

    assert len(feats) == 4
    assert all(c in feats.columns for c in STREAMING_1HOP_FEATURE_COLS)

    # tx 0: zero prior history (even though tx 1 shares timestamp base!)
    assert feats["sender_out_tx_cnt_1h"][0] == 0
    assert feats["sender_out_uniq_dst_1h"][0] == 0

    # tx 1: sees only tx 0
    assert feats["sender_out_tx_cnt_1h"][1] == 1
    assert feats["sender_out_amt_sum_1h"][1] == pytest.approx(100.0)
    assert feats["sender_out_uniq_dst_1h"][1] == 1

    # tx 2: sees tx 0 (B) and tx 1 (C) -> 2 unique counterparties, mean=150 -> ratio=300/150=2.0
    assert feats["sender_out_tx_cnt_1h"][2] == 2
    assert feats["sender_out_uniq_dst_1h"][2] == 2
    assert feats["sender_out_amt_sum_1h"][2] == pytest.approx(300.0)
    assert feats["sender_amt_to_mean_ratio_1h"][2] == pytest.approx(2.0, rel=1e-4)

    # tx 3 at t+4000s: only tx 2 (t+1800) is within 1h; tx 0, 1, 2 are all within 6h (uniq dst = 2: B, C)
    assert feats["sender_out_tx_cnt_1h"][3] == 1
    assert feats["sender_out_amt_sum_1h"][3] == pytest.approx(300.0)
    assert feats["sender_out_tx_cnt_6h"][3] == 3
    assert feats["sender_out_uniq_dst_6h"][3] == 2


def test_reciprocal_pair_and_passthrough_inflow_features():
    base = 1_662_000_000
    rows = [
        # tx 0: X -> A (500) at t=0
        (0, base, "001", "X", "001", "A", 500.0, "US Dollar", 500.0, "US Dollar", "ACH", 1),
        # tx 1: A -> B (450) at t=600 -> A has prior inflow 500 from X!
        (1, base + 600, "001", "A", "002", "B", 450.0, "Euro", 450.0, "US Dollar", "ACH", 1),
        # tx 2: B -> A (440) at t=1200 -> reciprocal to tx 1 (A -> B)!
        (2, base + 1200, "002", "B", "001", "A", 440.0, "US Dollar", 440.0, "US Dollar", "ACH", 1),
        # tx 3: A -> B (430) at t=1800 -> sees 1 same-dir pair (tx 1) AND 1 reciprocal (tx 2)
        (3, base + 1800, "001", "A", "002", "B", 430.0, "US Dollar", 430.0, "US Dollar", "ACH", 1),
    ]
    df = _make_tx_df(rows)
    feats = compute_causal_1hop_features(df)

    # tx 1: A received 500 from X in last 24h before sending 450 to B
    assert feats["sender_in_tx_cnt_24h"][1] == 1
    assert feats["sender_in_amt_sum_24h"][1] == pytest.approx(500.0)
    assert feats["pair_tx_cnt_24h"][1] == 0
    assert feats["recip_tx_cnt_24h"][1] == 0

    # tx 2 (B -> A): reciprocal of tx 1 (A -> B)
    assert feats["recip_tx_cnt_24h"][2] == 1
    assert feats["recip_amt_sum_24h"][2] == pytest.approx(450.0)
    assert feats["has_recip_24h"][2] == 1
    assert feats["pair_tx_cnt_24h"][2] == 0

    # tx 3 (A -> B): sees prior A->B (tx 1) and prior B->A (tx 2)
    assert feats["pair_tx_cnt_24h"][3] == 1
    assert feats["pair_amt_sum_24h"][3] == pytest.approx(450.0)
    assert feats["recip_tx_cnt_24h"][3] == 1
    assert feats["recip_amt_sum_24h"][3] == pytest.approx(440.0)


def test_zero_future_leakage_invariant():
    base = 1_662_000_000
    prefix_rows = [
        (0, base, "001", "A", "002", "B", 100.0, "US Dollar", 100.0, "US Dollar", "ACH", 0),
        (1, base + 300, "002", "B", "001", "A", 95.0, "US Dollar", 95.0, "US Dollar", "ACH", 1),
        (2, base + 600, "001", "A", "003", "C", 90.0, "US Dollar", 90.0, "US Dollar", "ACH", 1),
    ]
    future_a = [
        *prefix_rows,
        (
            3,
            base + 900,
            "003",
            "C",
            "001",
            "A",
            99999.0,
            "US Dollar",
            99999.0,
            "US Dollar",
            "ACH",
            1,
        ),
        (
            4,
            base + 1200,
            "001",
            "A",
            "002",
            "B",
            88888.0,
            "US Dollar",
            88888.0,
            "US Dollar",
            "ACH",
            1,
        ),
    ]
    future_b = [
        *prefix_rows,
        (3, base + 900, "099", "Z", "099", "Y", 1.0, "Euro", 1.0, "Euro", "Cash", 0),
    ]

    f_a = compute_causal_1hop_features(_make_tx_df(future_a)).slice(0, 3)
    f_b = compute_causal_1hop_features(_make_tx_df(future_b)).slice(0, 3)

    for col in STREAMING_1HOP_FEATURE_COLS:
        np.testing.assert_allclose(
            f_a[col].to_numpy(),
            f_b[col].to_numpy(),
            err_msg=f"Future leakage detected in feature '{col}'",
        )
