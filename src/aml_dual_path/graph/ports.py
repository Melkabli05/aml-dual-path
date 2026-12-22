"""Causal port numbering and time-sorted CSR construction (pure NumPy, no I/O)."""

from __future__ import annotations

import numpy as np
import polars as pl


def compute_causal_port_numbers(
    src: np.ndarray,
    dst: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Assign strictly causal bidirectional multigraph port IDs per distinct neighbor.

    Complexity: O(E log E) time (two group-by/sorts over E edges), O(E) space.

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
        .with_columns((pl.col("dst").cum_count().over("src") - 1).cast(pl.Int32).alias("out_port"))
        .select(["src", "dst", "out_port"])
    )

    in_map = (
        df.group_by(["dst", "src"])
        .agg(pl.col("edge_idx").min().alias("_first"))
        .sort(["dst", "_first"])
        .with_columns((pl.col("src").cum_count().over("dst") - 1).cast(pl.Int32).alias("in_port"))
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
    """Build CSR adjacency sorted by (node_id, ts, edge_id) for O(log deg) temporal lookups.

    Complexity: O(E log E) time (one lexsort), O(E + V) space.
    """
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
