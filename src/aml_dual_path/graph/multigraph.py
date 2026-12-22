"""Temporal Directed Multigraph CSR store with causal bidirectional port numbering."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl


def compute_causal_port_numbers(
    src: np.ndarray,
    dst: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Assign strictly causal bidirectional multigraph port IDs per distinct neighbor.

    For each node u, outgoing port IDs (0, 1, 2, ...) are assigned to distinct recipients v
    in order of first appearance (chronological arrival order). All parallel edges (u -> v)
    share the exact same out_port. Symmetrically, all parallel edges (u -> v) share the exact
    same in_port at recipient v. Appending future edges never changes earlier port numbers.
    """
    n_edges = len(src)
    if n_edges == 0:
        empty = np.empty(0, dtype=np.int32)
        return empty, empty

    df = pl.DataFrame(
        {
            "edge_idx": np.arange(n_edges, dtype=np.int32),
            "src": np.asarray(src, dtype=np.int32),
            "dst": np.asarray(dst, dtype=np.int32),
        }
    )

    out_map = (
        df.group_by(["src", "dst"])
        .agg(pl.col("edge_idx").min().alias("_first"))
        .sort(["src", "_first"])
        .with_columns(
            (pl.col("dst").cum_count().over("src") - 1).cast(pl.Int32).alias("out_port")
        )
        .select(["src", "dst", "out_port"])
    )

    in_map = (
        df.group_by(["dst", "src"])
        .agg(pl.col("edge_idx").min().alias("_first"))
        .sort(["dst", "_first"])
        .with_columns(
            (pl.col("src").cum_count().over("dst") - 1).cast(pl.Int32).alias("in_port")
        )
        .select(["dst", "src", "in_port"])
    )

    joined = (
        df.join(out_map, on=["src", "dst"], how="left")
        .join(in_map, on=["dst", "src"], how="left")
        .sort("edge_idx")
    )
    return (
        joined["out_port"].to_numpy().astype(np.int32, copy=False),
        joined["in_port"].to_numpy().astype(np.int32, copy=False),
    )


def _build_sorted_csr(
    num_nodes: int,
    node_ids: np.ndarray,
    ts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build CSR adjacency sorted by (node_id, ts, edge_id) for O(log deg) temporal lookups."""
    n_edges = len(node_ids)
    # Lexsort sorts by last key first: primary=node_ids, secondary=ts, tertiary=edge_id
    edge_ids = np.arange(n_edges, dtype=np.int32)
    order = np.lexsort((edge_ids, ts, node_ids))
    sorted_nodes = node_ids[order]
    sorted_edges = edge_ids[order]
    sorted_ts = ts[order]

    counts = np.bincount(sorted_nodes, minlength=num_nodes)
    indptr = np.zeros(num_nodes + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    return indptr, sorted_edges, sorted_ts


@dataclass
class TemporalMultigraph:
    """Compact CSR representation of a chronological directed financial multigraph."""

    num_nodes: int
    src: np.ndarray          # int32 [E]
    dst: np.ndarray          # int32 [E]
    ts: np.ndarray           # int64 [E]
    edge_feats: np.ndarray   # float32 [E, D]
    labels: np.ndarray       # int8 [E]
    out_ports: np.ndarray    # int32 [E]
    in_ports: np.ndarray     # int32 [E]
    out_indptr: np.ndarray   # int64 [N+1]
    out_edges: np.ndarray    # int32 [E]
    out_ts: np.ndarray       # int64 [E]
    in_indptr: np.ndarray    # int64 [N+1]
    in_edges: np.ndarray     # int32 [E]
    in_ts: np.ndarray        # int64 [E]

    @property
    def num_edges(self) -> int:
        return int(len(self.src))

    @property
    def edge_feat_dim(self) -> int:
        return int(self.edge_feats.shape[1])

    @classmethod
    def from_arrays(
        cls,
        num_nodes: int,
        src: np.ndarray,
        dst: np.ndarray,
        ts: np.ndarray,
        edge_feats: np.ndarray,
        labels: np.ndarray,
    ) -> "TemporalMultigraph":
        src = np.asarray(src, dtype=np.int32)
        dst = np.asarray(dst, dtype=np.int32)
        ts = np.asarray(ts, dtype=np.int64)
        edge_feats = np.asarray(edge_feats, dtype=np.float32)
        labels = np.asarray(labels, dtype=np.int8)

        out_ports, in_ports = compute_causal_port_numbers(src, dst)
        out_indptr, out_edges, out_ts = _build_sorted_csr(num_nodes, src, ts)
        in_indptr, in_edges, in_ts = _build_sorted_csr(num_nodes, dst, ts)

        return cls(
            num_nodes=num_nodes,
            src=src,
            dst=dst,
            ts=ts,
            edge_feats=edge_feats,
            labels=labels,
            out_ports=out_ports,
            in_ports=in_ports,
            out_indptr=out_indptr,
            out_edges=out_edges,
            out_ts=out_ts,
            in_indptr=in_indptr,
            in_edges=in_edges,
            in_ts=in_ts,
        )


def build_multigraph_from_parquet_dir(
    split_dir: str | Path,
    include_payment_format: bool = True,
) -> tuple[TemporalMultigraph, dict]:
    """Load chronological train/val/test Parquets into a TemporalMultigraph with train-fit scaling."""
    split_dir = Path(split_dir)
    cols = [
        "tx_id",
        "timestamp_epoch",
        "from_bank",
        "from_account",
        "to_bank",
        "to_account",
        "amount_received",
        "receiving_currency",
        "amount_paid",
        "payment_currency",
        "payment_format",
        "is_laundering",
        "pattern_bucket",
    ]
    train_df = pl.read_parquet(split_dir / "train.parquet", columns=cols)
    val_df = pl.read_parquet(split_dir / "val.parquet", columns=cols)
    test_df = pl.read_parquet(split_dir / "test.parquet", columns=cols)

    n_train = train_df.height
    n_val = val_df.height
    n_test = test_df.height

    full = pl.concat([train_df, val_df, test_df])
    del train_df, val_df, test_df

    # Map distinct bank:account strings to compact Int32 node IDs
    with_keys = full.with_columns(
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
    src = indexed["src_id"].to_numpy().astype(np.int32, copy=False)
    dst = indexed["dst_id"].to_numpy().astype(np.int32, copy=False)
    ts = indexed["timestamp_epoch"].to_numpy().astype(np.int64, copy=False)
    labels = indexed["is_laundering"].to_numpy().astype(np.int8, copy=False)
    test_buckets = indexed.slice(n_train + n_val, n_test)["pattern_bucket"].to_numpy()

    # Build clean numeric + one-hot categorical edge features (standardized strictly on train!)
    ts_np = full["timestamp_epoch"].to_numpy()
    hour_rad = 2.0 * np.pi * ((ts_np % 86400) / 86400.0)
    dow_rad = 2.0 * np.pi * ((((ts_np // 86400) + 4) % 7) / 7.0)

    num_df = full.select(
        pl.col("amount_received").clip(lower_bound=0.0).log1p().cast(pl.Float32).alias("log_amt_recv"),
        pl.col("amount_paid").clip(lower_bound=0.0).log1p().cast(pl.Float32).alias("log_amt_paid"),
        (pl.col("amount_received") / (pl.col("amount_paid") + 1e-6))
        .clip(0.0, 10.0)
        .cast(pl.Float32)
        .alias("amt_ratio"),
        (pl.col("receiving_currency") == pl.col("payment_currency")).cast(pl.Float32).alias("same_curr"),
        (pl.col("from_bank") == pl.col("to_bank")).cast(pl.Float32).alias("same_bank"),
        (
            (pl.col("from_bank") == pl.col("to_bank"))
            & (pl.col("from_account") == pl.col("to_account"))
        )
        .cast(pl.Float32)
        .alias("self_tx"),
        pl.Series("sin_hour", np.sin(hour_rad).astype(np.float32)),
        pl.Series("cos_hour", np.cos(hour_rad).astype(np.float32)),
        pl.Series("sin_dow", np.sin(dow_rad).astype(np.float32)),
        pl.Series("cos_dow", np.cos(dow_rad).astype(np.float32)),
    )
    X_num = num_df.to_numpy().astype(np.float32)
    # Z-score standardize numeric features using TRAIN statistics only
    mean = X_num[:n_train].mean(axis=0, keepdims=True)
    std = X_num[:n_train].std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    X_num = (X_num - mean) / std

    # One-hot encode currencies (and payment_format if enabled) using train vocabularies
    cat_cols = ["receiving_currency", "payment_currency"]
    if include_payment_format:
        cat_cols.append("payment_format")

    oh_parts = [X_num]
    for col in cat_cols:
        train_vals = sorted(v for v in full.slice(0, n_train)[col].unique().to_list() if v is not None)
        col_arr = full[col].to_numpy()
        mat = np.zeros((len(col_arr), len(train_vals)), dtype=np.float32)
        for j, v in enumerate(train_vals):
            mat[col_arr == v, j] = 1.0
        oh_parts.append(mat)

    edge_feats = np.concatenate(oh_parts, axis=1).astype(np.float32, copy=False)
    del full, with_keys, all_nodes, indexed, num_df, X_num, oh_parts

    graph = TemporalMultigraph.from_arrays(
        num_nodes=num_nodes,
        src=src,
        dst=dst,
        ts=ts,
        edge_feats=edge_feats,
        labels=labels,
    )

    meta = {
        "n_train": n_train,
        "n_val": n_val,
        "n_test": n_test,
        "train_edge_ids": np.arange(0, n_train, dtype=np.int32),
        "val_edge_ids": np.arange(n_train, n_train + n_val, dtype=np.int32),
        "test_edge_ids": np.arange(n_train + n_val, n_train + n_val + n_test, dtype=np.int32),
        "train_max_ts": int(ts[n_train - 1]),
        "val_max_ts": int(ts[n_train + n_val - 1]),
        "test_max_ts": int(ts[-1]),
        "test_buckets": test_buckets,
    }
    return graph, meta
