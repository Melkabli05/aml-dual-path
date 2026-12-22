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
    def load_mmap(cls, mmap_dir: str | Path) -> "TemporalMultigraph":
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
        "train_max_ts": int(ts[:n_train].max()),
        "val_max_ts": int(ts[n_train : n_train + n_val].max()),
        "test_max_ts": int(ts[n_train + n_val :].max()),
        "test_buckets": test_buckets,
    }
    return graph, meta


def _compute_numeric_edge_block(df: pl.DataFrame) -> np.ndarray:
    ts_np = df["timestamp_epoch"].to_numpy()
    hour_rad = 2.0 * np.pi * ((ts_np % 86400) / 86400.0)
    dow_rad = 2.0 * np.pi * ((((ts_np // 86400) + 4) % 7) / 7.0)
    num_df = df.select(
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
    return num_df.to_numpy().astype(np.float32, copy=False)


def build_multigraph_mmap_from_parquet_dir(
    split_dir: str | Path,
    out_mmap_dir: str | Path,
    include_payment_format: bool = True,
    overwrite: bool = False,
) -> Path:
    """Out-of-core builder for 32M+ edge memory-mapped TemporalMultigraph CSR + split metadata.

    Uses DuckDB for bounded-RAM account-to-node encoding, C++17 O(E) CSR + strictly causal
    port construction, and streaming sequential open_memmap writes for float32 edge features.
    Edges are stored in strict chronological tx_id order (0..E-1), while `val_edge_ids.npy`
    and `test_edge_ids.npy` preserve exact parquet file row order for 1-to-1 M1/M4 alignment.
    """
    import ctypes
    import gc
    import json

    import duckdb

    from aml_dual_path.graph.sampler import _get_sampler_lib

    split_dir = Path(split_dir)
    out_mmap_dir = Path(out_mmap_dir)
    meta_file = out_mmap_dir / "split_meta.json"
    if meta_file.exists() and (out_mmap_dir / "graph_meta.json").exists() and not overwrite:
        return out_mmap_dir

    out_mmap_dir.mkdir(parents=True, exist_ok=True)
    p_train = (split_dir / "train.parquet").as_posix()
    p_val = (split_dir / "val.parquet").as_posix()
    p_test = (split_dir / "test.parquet").as_posix()

    # 1. Out-of-core DuckDB node encoding ordered by tx_id ASC
    con = duckdb.connect()
    try:
        con.execute("SET memory_limit='8GB'")
        con.execute("SET preserve_insertion_order=false")
        con.execute(
            f"""
            CREATE TEMP VIEW all_tx AS
            SELECT tx_id, timestamp_epoch, from_bank, from_account, to_bank, to_account, is_laundering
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
                s.node_id::INTEGER AS src_id,
                d.node_id::INTEGER AS dst_id,
                t.timestamp_epoch::BIGINT AS ts,
                t.is_laundering::TINYINT AS label
            FROM all_tx t
            JOIN node_map s ON (t.from_bank || ':' || t.from_account) = s.acct
            JOIN node_map d ON (t.to_bank || ':' || t.to_account) = d.acct
            ORDER BY t.tx_id ASC
            """
        ).to_arrow_table()
    finally:
        con.close()

    num_edges = int(tbl.num_rows)
    src = np.ascontiguousarray(tbl["src_id"].to_numpy(zero_copy_only=False), dtype=np.int32)
    dst = np.ascontiguousarray(tbl["dst_id"].to_numpy(zero_copy_only=False), dtype=np.int32)
    ts = np.ascontiguousarray(tbl["ts"].to_numpy(zero_copy_only=False), dtype=np.int64)
    labels = np.ascontiguousarray(tbl["label"].to_numpy(zero_copy_only=False), dtype=np.int8)
    del tbl
    gc.collect()

    np.save(out_mmap_dir / "src.npy", src)
    np.save(out_mmap_dir / "dst.npy", dst)
    np.save(out_mmap_dir / "ts.npy", ts)
    np.save(out_mmap_dir / "labels.npy", labels)
    del labels
    gc.collect()

    # 2. Build out-CSR + out_ports and in-CSR + in_ports one direction at a time in C++17
    lib = _get_sampler_lib()

    out_indptr = np.empty(num_nodes + 1, dtype=np.int64)
    out_edges = np.empty(num_edges, dtype=np.int32)
    out_ts = np.empty(num_edges, dtype=np.int64)
    out_ports = np.empty(num_edges, dtype=np.int32)
    lib.build_csr_and_ports_cpp(
        num_nodes,
        num_edges,
        src.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        dst.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ts.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        out_indptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        out_edges.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_ts.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        out_ports.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    np.save(out_mmap_dir / "out_indptr.npy", out_indptr)
    np.save(out_mmap_dir / "out_edges.npy", out_edges)
    np.save(out_mmap_dir / "out_ts.npy", out_ts)
    np.save(out_mmap_dir / "out_ports.npy", out_ports)
    del out_indptr, out_edges, out_ts, out_ports
    gc.collect()

    in_indptr = np.empty(num_nodes + 1, dtype=np.int64)
    in_edges = np.empty(num_edges, dtype=np.int32)
    in_ts = np.empty(num_edges, dtype=np.int64)
    in_ports = np.empty(num_edges, dtype=np.int32)
    lib.build_csr_and_ports_cpp(
        num_nodes,
        num_edges,
        dst.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        src.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ts.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        in_indptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        in_edges.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        in_ts.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        in_ports.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    np.save(out_mmap_dir / "in_indptr.npy", in_indptr)
    np.save(out_mmap_dir / "in_edges.npy", in_edges)
    np.save(out_mmap_dir / "in_ts.npy", in_ts)
    np.save(out_mmap_dir / "in_ports.npy", in_ports)
    del in_indptr, in_edges, in_ts, in_ports, src, dst
    gc.collect()

    # 3. Split index arrays & metadata (preserving parquet file order for val/test alignment)
    train_tx = pl.read_parquet(split_dir / "train.parquet", columns=["tx_id"])["tx_id"].to_numpy().astype(np.int32)
    val_tx = pl.read_parquet(split_dir / "val.parquet", columns=["tx_id"])["tx_id"].to_numpy().astype(np.int32)
    test_meta_df = pl.read_parquet(split_dir / "test.parquet", columns=["tx_id", "pattern_bucket"])
    test_tx = test_meta_df["tx_id"].to_numpy().astype(np.int32)
    test_buckets = test_meta_df["pattern_bucket"].to_numpy()
    del test_meta_df

    n_train = int(len(train_tx))
    n_val = int(len(val_tx))
    n_test = int(len(test_tx))
    train_max_ts = int(ts[train_tx].max())
    val_max_ts = int(ts[val_tx].max())
    test_max_ts = int(ts[test_tx].max())
    del ts
    gc.collect()

    np.save(out_mmap_dir / "train_edge_ids.npy", np.sort(train_tx))
    np.save(out_mmap_dir / "val_edge_ids.npy", val_tx)
    np.save(out_mmap_dir / "test_edge_ids.npy", test_tx)
    np.save(out_mmap_dir / "test_buckets.npy", test_buckets)
    del train_tx, val_tx, test_tx, test_buckets
    gc.collect()

    # 4. Build train-fit standardized float32 edge_feats.npy split-by-split into open_memmap
    feat_cols = [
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
    ]
    cat_cols = ["receiving_currency", "payment_currency"]
    if include_payment_format:
        feat_cols.append("payment_format")
        cat_cols.append("payment_format")

    train_df = pl.read_parquet(split_dir / "train.parquet", columns=feat_cols).sort("tx_id")
    X_train_num = _compute_numeric_edge_block(train_df)
    mean = X_train_num.mean(axis=0, keepdims=True)
    std = X_train_num.std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    X_train_num = (X_train_num - mean) / std

    cat_vocabs: dict[str, dict[str, int]] = {}
    for col in cat_cols:
        vals = sorted(v for v in train_df[col].unique().to_list() if v is not None)
        cat_vocabs[col] = {v: i for i, v in enumerate(vals)}

    edge_feat_dim = X_train_num.shape[1] + sum(len(v) for v in cat_vocabs.values())
    edge_feats_mm = np.lib.format.open_memmap(
        out_mmap_dir / "edge_feats.npy",
        mode="w+",
        dtype=np.float32,
        shape=(num_edges, edge_feat_dim),
    )

    def _write_split_features(df_sorted: pl.DataFrame, X_num_norm: np.ndarray, offset: int) -> None:
        m = df_sorted.height
        chunk = 1_000_000
        for s in range(0, m, chunk):
            e = min(s + chunk, m)
            sub_df = df_sorted.slice(s, e - s)
            block = np.zeros((e - s, edge_feat_dim), dtype=np.float32)
            block[:, : X_num_norm.shape[1]] = X_num_norm[s:e]
            col_off = X_num_norm.shape[1]
            for col in cat_cols:
                vocab = cat_vocabs[col]
                codes = (
                    sub_df[col]
                    .replace_strict(vocab, default=-1, return_dtype=pl.Int32)
                    .to_numpy()
                )
                valid = codes >= 0
                if np.any(valid):
                    block[np.flatnonzero(valid), col_off + codes[valid]] = 1.0
                col_off += len(vocab)
            edge_feats_mm[offset + s : offset + e] = block

    _write_split_features(train_df, X_train_num, 0)
    del train_df, X_train_num
    gc.collect()

    offset = n_train
    for sp_name in ("val.parquet", "test.parquet"):
        sp_df = pl.read_parquet(split_dir / sp_name, columns=feat_cols).sort("tx_id")
        X_sp_num = (_compute_numeric_edge_block(sp_df) - mean) / std
        _write_split_features(sp_df, X_sp_num, offset)
        offset += sp_df.height
        del sp_df, X_sp_num
        gc.collect()

    edge_feats_mm.flush()
    del edge_feats_mm
    gc.collect()

    (out_mmap_dir / "graph_meta.json").write_text(
        json.dumps(
            {
                "num_nodes": num_nodes,
                "num_edges": num_edges,
                "edge_feat_dim": edge_feat_dim,
                "include_payment_format": include_payment_format,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    meta_file.write_text(
        json.dumps(
            {
                "n_train": n_train,
                "n_val": n_val,
                "n_test": n_test,
                "train_max_ts": train_max_ts,
                "val_max_ts": val_max_ts,
                "test_max_ts": test_max_ts,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return out_mmap_dir


def load_multigraph_mmap_with_meta(mmap_dir: str | Path) -> tuple[TemporalMultigraph, dict]:
    """Load an out-of-core memmap TemporalMultigraph and its split metadata in <1s."""
    import json

    mmap_dir = Path(mmap_dir)
    graph = TemporalMultigraph.load_mmap(mmap_dir)
    smeta = json.loads((mmap_dir / "split_meta.json").read_text(encoding="utf-8"))
    meta = {
        "n_train": int(smeta["n_train"]),
        "n_val": int(smeta["n_val"]),
        "n_test": int(smeta["n_test"]),
        "train_edge_ids": np.load(mmap_dir / "train_edge_ids.npy"),
        "val_edge_ids": np.load(mmap_dir / "val_edge_ids.npy"),
        "test_edge_ids": np.load(mmap_dir / "test_edge_ids.npy"),
        "train_max_ts": int(smeta["train_max_ts"]),
        "val_max_ts": int(smeta["val_max_ts"]),
        "test_max_ts": int(smeta["test_max_ts"]),
        "test_buckets": np.load(mmap_dir / "test_buckets.npy", allow_pickle=True),
    }
    return graph, meta

