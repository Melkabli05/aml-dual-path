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
    """Compute strictly causal 1-hop streaming windowed features.

    Complexity: O(N) amortized time (each edge enters and leaves each sliding window once),
    O(N + active window) space. Windows are arrival-ordered and left-closed, so no future
    transaction can influence a row.
    """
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

    indexed = with_keys.join(
        all_nodes.rename({"_node_str": "_src_str", "node_id": "src_id"}),
        on="_src_str",
        how="left",
    ).join(
        all_nodes.rename({"_node_str": "_dst_str", "node_id": "dst_id"}),
        on="_dst_str",
        how="left",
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


def compute_causal_1hop_features_to_parquet(
    split_dir: str | Path,
    out_path: str | Path,
    chunk_rows: int = 1_000_000,
) -> Path:
    """Compute strictly causal 1-hop features for 32M+ rows with bounded RAM via memmap + chunked Parquet."""
    import gc

    import duckdb
    import pyarrow as pa
    import pyarrow.parquet as pq

    split_dir = Path(split_dir)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Use DuckDB to map (bank:account) -> dense Int32 node_id out-of-core across train+val+test
    p_train = (split_dir / "train.parquet").as_posix()
    p_val = (split_dir / "val.parquet").as_posix()
    p_test = (split_dir / "test.parquet").as_posix()

    con = duckdb.connect()
    try:
        con.execute("SET memory_limit='8GB'")
        con.execute("SET preserve_insertion_order=false")
        con.execute(
            f"""
            CREATE TEMP VIEW all_tx AS
            SELECT tx_id, timestamp_epoch, from_bank, from_account, to_bank, to_account, amount_received, amount_paid
            FROM read_parquet(['{p_train}', '{p_val}', '{p_test}'])
            """
        )
        con.execute(
            """
            CREATE TEMP TABLE node_map AS
            SELECT acct, CAST(ROW_NUMBER() OVER (ORDER BY acct) - 1 AS INTEGER) AS node_id
            FROM (
                SELECT from_bank || ':' || from_account AS acct FROM all_tx
                UNION
                SELECT to_bank || ':' || to_account AS acct FROM all_tx
            )
            """
        )
        num_nodes = int(con.sql("SELECT COUNT(*) FROM node_map").fetchall()[0][0])
        tbl = con.sql(
            """
            SELECT
                t.tx_id::BIGINT AS tx_id,
                t.timestamp_epoch::BIGINT AS ts,
                s.node_id::INTEGER AS src_id,
                d.node_id::INTEGER AS dst_id,
                t.amount_received::DOUBLE AS amt_recv,
                t.amount_paid::DOUBLE AS amt_paid
            FROM all_tx t
            JOIN node_map s ON (t.from_bank || ':' || t.from_account) = s.acct
            JOIN node_map d ON (t.to_bank || ':' || t.to_account) = d.acct
            ORDER BY t.tx_id ASC
            """
        ).to_arrow_table()
    finally:
        con.close()

    n = tbl.num_rows
    tx_id = np.ascontiguousarray(tbl["tx_id"].to_numpy(zero_copy_only=False), dtype=np.int64)
    ts = np.ascontiguousarray(tbl["ts"].to_numpy(zero_copy_only=False), dtype=np.int64)
    src = np.ascontiguousarray(tbl["src_id"].to_numpy(zero_copy_only=False), dtype=np.int32)
    dst = np.ascontiguousarray(tbl["dst_id"].to_numpy(zero_copy_only=False), dtype=np.int32)
    amt_recv = np.ascontiguousarray(
        tbl["amt_recv"].to_numpy(zero_copy_only=False), dtype=np.float64
    )
    amt_paid = np.ascontiguousarray(
        tbl["amt_paid"].to_numpy(zero_copy_only=False), dtype=np.float64
    )
    del tbl
    gc.collect()

    n_feats = len(STREAMING_1HOP_FEATURE_COLS)
    out_arr = np.empty((n, n_feats), dtype=np.float32)
    lib = _get_native_lib()
    lib.compute_1hop_causal_core(
        n,
        num_nodes,
        ts.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        src.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        dst.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        amt_recv.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        amt_paid.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    del ts, src, dst, amt_recv, amt_paid
    gc.collect()

    schema = pa.schema(
        [("tx_id", pa.int64())] + [(col, pa.float32()) for col in STREAMING_1HOP_FEATURE_COLS]
    )
    with pq.ParquetWriter(out_path, schema=schema, compression="zstd") as writer:
        for start in range(0, n, chunk_rows):
            end = min(start + chunk_rows, n)
            chunk_mat = out_arr[start:end]
            arrays = [pa.array(tx_id[start:end], type=pa.int64())]
            for j in range(n_feats):
                arrays.append(pa.array(chunk_mat[:, j], type=pa.float32()))
            writer.write_batch(pa.RecordBatch.from_arrays(arrays, schema=schema))
    del out_arr
    gc.collect()

    return out_path
