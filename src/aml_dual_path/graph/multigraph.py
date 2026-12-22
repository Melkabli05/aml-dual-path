"""Temporal Directed Multigraph container and in-memory builder."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from aml_dual_path.graph.ports import _build_sorted_csr, compute_causal_port_numbers


@dataclass
class TemporalMultigraph:
    """Compact CSR representation of a chronological directed financial multigraph."""

    num_nodes: int
    src: np.ndarray  # int32 [E]
    dst: np.ndarray  # int32 [E]
    ts: np.ndarray  # int64 [E]
    edge_feats: np.ndarray  # float32 [E, D]
    labels: np.ndarray  # int8 [E]
    out_ports: np.ndarray  # int32 [E]
    in_ports: np.ndarray  # int32 [E]
    out_indptr: np.ndarray  # int64 [N+1]
    out_edges: np.ndarray  # int32 [E]
    out_ts: np.ndarray  # int64 [E]
    in_indptr: np.ndarray  # int64 [N+1]
    in_edges: np.ndarray  # int32 [E]
    in_ts: np.ndarray  # int64 [E]

    @property
    def num_edges(self) -> int:
        return len(self.src)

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
    ) -> TemporalMultigraph:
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

    def save_mmap(self, out_dir: str | Path) -> Path:
        """Persist CSR and feature arrays as uncompressed .npy files for zero-copy mmap loading."""
        import json

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        array_fields = (
            "src",
            "dst",
            "ts",
            "edge_feats",
            "labels",
            "out_ports",
            "in_ports",
            "out_indptr",
            "out_edges",
            "out_ts",
            "in_indptr",
            "in_edges",
            "in_ts",
        )
        for field in array_fields:
            np.save(out_dir / f"{field}.npy", getattr(self, field))
        (out_dir / "graph_meta.json").write_text(
            json.dumps(
                {
                    "num_nodes": int(self.num_nodes),
                    "num_edges": int(self.num_edges),
                    "edge_feat_dim": int(self.edge_feat_dim),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return out_dir

    @classmethod
    def load_mmap(cls, mmap_dir: str | Path) -> TemporalMultigraph:
        """Load CSR and feature arrays via read-only OS memory mapping (np.load mmap_mode='r')."""
        import json

        mmap_dir = Path(mmap_dir)
        meta = json.loads((mmap_dir / "graph_meta.json").read_text(encoding="utf-8"))
        return cls(
            num_nodes=int(meta["num_nodes"]),
            src=np.load(mmap_dir / "src.npy", mmap_mode="r"),
            dst=np.load(mmap_dir / "dst.npy", mmap_mode="r"),
            ts=np.load(mmap_dir / "ts.npy", mmap_mode="r"),
            edge_feats=np.load(mmap_dir / "edge_feats.npy", mmap_mode="r"),
            labels=np.load(mmap_dir / "labels.npy", mmap_mode="r"),
            out_ports=np.load(mmap_dir / "out_ports.npy", mmap_mode="r"),
            in_ports=np.load(mmap_dir / "in_ports.npy", mmap_mode="r"),
            out_indptr=np.load(mmap_dir / "out_indptr.npy", mmap_mode="r"),
            out_edges=np.load(mmap_dir / "out_edges.npy", mmap_mode="r"),
            out_ts=np.load(mmap_dir / "out_ts.npy", mmap_mode="r"),
            in_indptr=np.load(mmap_dir / "in_indptr.npy", mmap_mode="r"),
            in_edges=np.load(mmap_dir / "in_edges.npy", mmap_mode="r"),
            in_ts=np.load(mmap_dir / "in_ts.npy", mmap_mode="r"),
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

    indexed = with_keys.join(
        all_nodes.rename({"_node_str": "_src_str", "node_id": "src_id"}),
        on="_src_str",
        how="left",
    ).join(
        all_nodes.rename({"_node_str": "_dst_str", "node_id": "dst_id"}),
        on="_dst_str",
        how="left",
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
        pl.col("amount_received")
        .clip(lower_bound=0.0)
        .log1p()
        .cast(pl.Float32)
        .alias("log_amt_recv"),
        pl.col("amount_paid").clip(lower_bound=0.0).log1p().cast(pl.Float32).alias("log_amt_paid"),
        (pl.col("amount_received") / (pl.col("amount_paid") + 1e-6))
        .clip(0.0, 10.0)
        .cast(pl.Float32)
        .alias("amt_ratio"),
        (pl.col("receiving_currency") == pl.col("payment_currency"))
        .cast(pl.Float32)
        .alias("same_curr"),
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
        train_vals = sorted(
            v for v in full.slice(0, n_train)[col].unique().to_list() if v is not None
        )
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
        "train_max_ts": int(ts[:n_train].max()),
        "val_max_ts": int(ts[n_train : n_train + n_val].max()),
        "test_max_ts": int(ts[n_train + n_val :].max()),
        "test_buckets": test_buckets,
    }
    return graph, meta
