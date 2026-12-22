"""Strictly causal 1-hop streaming sliding-window feature engine (Fast-Path M1).

Computes event-time sliding windows (1h, 6h, 24h, 7d) over account and account-pair
state in O(N) amortized time via a compiled C++17 stateful sliding-window core
(matching online PyFlink + Redis deque/hash-counter semantics), avoiding O(deg^2)
bottlenecks on 90K+ degree hub accounts.
"""

from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path

import numpy as np
import polars as pl

WINDOWS: dict[str, int] = {
    "1h": 3600,
    "6h": 21600,
    "24h": 86400,
    "7d": 604800,
}

PAIR_WINDOWS: dict[str, int] = {
    "24h": 86400,
    "7d": 604800,
}


def _build_feature_col_list() -> list[str]:
    cols: list[str] = []
    for w in WINDOWS:
        cols.extend(
            [
                f"sender_out_tx_cnt_{w}",
                f"sender_out_amt_sum_{w}",
                f"sender_out_uniq_dst_{w}",
                f"sender_amt_to_mean_ratio_{w}",
                f"receiver_in_tx_cnt_{w}",
                f"receiver_in_amt_sum_{w}",
                f"receiver_in_uniq_src_{w}",
                f"receiver_amt_to_mean_ratio_{w}",
            ]
        )
    cols.extend(
        [
            "sender_secs_since_prev_out",
            "receiver_secs_since_prev_in",
            "sender_in_tx_cnt_24h",
            "sender_in_amt_sum_24h",
            "sender_in_out_amt_ratio_24h",
            "receiver_out_tx_cnt_24h",
            "receiver_out_amt_sum_24h",
            "pair_tx_cnt_24h",
            "pair_amt_sum_24h",
            "pair_tx_cnt_7d",
            "recip_tx_cnt_24h",
            "recip_amt_sum_24h",
            "recip_tx_cnt_7d",
            "has_recip_24h",
            "has_recip_7d",
        ]
    )
    return cols


STREAMING_1HOP_FEATURE_COLS: tuple[str, ...] = tuple(_build_feature_col_list())

_LIB_CACHE: ctypes.CDLL | None = None


def _get_native_lib() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE

    src_path = Path(__file__).with_name("_streaming_1hop_core.cpp")
    so_path = Path(__file__).with_name("_streaming_1hop_core.so")
    if not so_path.exists() or so_path.stat().st_mtime < src_path.stat().st_mtime:
        subprocess.run(
            ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", str(src_path), "-o", str(so_path)],
            check=True,
        )

    lib = ctypes.CDLL(str(so_path))
    lib.compute_1hop_causal_core.argtypes = [
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.compute_1hop_causal_core.restype = None
    _LIB_CACHE = lib
    return lib


def compute_causal_1hop_features(df: pl.DataFrame) -> pl.DataFrame:
    """Compute strictly causal 1-hop streaming windowed features in O(N) amortized time."""
    if df.height == 0:
        schema = {"tx_id": pl.Int64, **{c: pl.Float32 for c in STREAMING_1HOP_FEATURE_COLS}}
        return pl.DataFrame(schema=schema)

    ordered = df.select(
        "tx_id",
        "timestamp_epoch",
        "from_bank",
        "from_account",
        "to_bank",
        "to_account",
        "amount_received",
        "amount_paid",
    ).sort("tx_id")

    with_keys = ordered.with_columns(
        (pl.col("from_bank") + pl.lit(":") + pl.col("from_account")).alias("_src_str"),
        (pl.col("to_bank") + pl.lit(":") + pl.col("to_account")).alias("_dst_str"),
    )

    all_nodes = (
        pl.concat(
            [
                with_keys.select(pl.col("_src_str").alias("_node_str")),
                with_keys.select(pl.col("_dst_str").alias("_node_str")),
            ]
        )
        .unique()
        .sort("_node_str")
        .with_row_index("node_id")
        .with_columns(pl.col("node_id").cast(pl.Int32))
    )
    num_nodes = all_nodes.height

    indexed = (
        with_keys.join(
            all_nodes.rename({"_node_str": "_src_str", "node_id": "src_id"}),
            on="_src_str",
            how="left",
        )
        .join(
            all_nodes.rename({"_node_str": "_dst_str", "node_id": "dst_id"}),
            on="_dst_str",
            how="left",
        )
    )

    n = indexed.height
    tx_id = np.ascontiguousarray(indexed["tx_id"].to_numpy(), dtype=np.int64)
    ts = np.ascontiguousarray(indexed["timestamp_epoch"].to_numpy(), dtype=np.int64)
    src = np.ascontiguousarray(indexed["src_id"].to_numpy(), dtype=np.int32)
    dst = np.ascontiguousarray(indexed["dst_id"].to_numpy(), dtype=np.int32)
    amt_recv = np.ascontiguousarray(indexed["amount_received"].to_numpy(), dtype=np.float64)
    amt_paid = np.ascontiguousarray(indexed["amount_paid"].to_numpy(), dtype=np.float64)
    del ordered, with_keys, all_nodes, indexed

    out = np.empty((n, len(STREAMING_1HOP_FEATURE_COLS)), dtype=np.float32)

    lib = _get_native_lib()
    lib.compute_1hop_causal_core(
        n,
        num_nodes,
        ts.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        src.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        dst.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        amt_recv.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        amt_paid.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )

    data: dict[str, np.ndarray] = {"tx_id": tx_id}
    for idx, col in enumerate(STREAMING_1HOP_FEATURE_COLS):
        data[col] = out[:, idx]
    return pl.DataFrame(data)
