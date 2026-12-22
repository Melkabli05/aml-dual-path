"""Leak-free temporal k-hop neighborhood sampler for directed multigraphs."""

from __future__ import annotations

import ctypes
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from aml_dual_path.graph.multigraph import TemporalMultigraph


class _CSampleResult(ctypes.Structure):
    _fields_ = [
        ("num_nodes", ctypes.c_int32),
        ("num_edges", ctypes.c_int32),
        ("global_node_ids", ctypes.POINTER(ctypes.c_int32)),
        ("ego_ids", ctypes.POINTER(ctypes.c_float)),
        ("sampled_edge_ids", ctypes.POINTER(ctypes.c_int32)),
        ("local_src", ctypes.POINTER(ctypes.c_int64)),
        ("local_dst", ctypes.POINTER(ctypes.c_int64)),
        ("target_local_src", ctypes.POINTER(ctypes.c_int64)),
        ("target_local_dst", ctypes.POINTER(ctypes.c_int64)),
    ]


_SAMPLER_LIB: ctypes.CDLL | None = None


def _get_sampler_lib() -> ctypes.CDLL:
    global _SAMPLER_LIB
    if _SAMPLER_LIB is not None:
        return _SAMPLER_LIB

    src_path = Path(__file__).with_name("_temporal_sampler_core.cpp")
    so_path = Path(__file__).with_name("_temporal_sampler_core.so")
    if not so_path.exists() or so_path.stat().st_mtime < src_path.stat().st_mtime:
        subprocess.run(
            ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", str(src_path), "-o", str(so_path)],
            check=True,
        )

    lib = ctypes.CDLL(str(so_path))
    lib.sample_temporal_khop_cpp.argtypes = [
        ctypes.POINTER(ctypes.c_int32),  # g_src
        ctypes.POINTER(ctypes.c_int32),  # g_dst
        ctypes.POINTER(ctypes.c_int64),  # g_ts
        ctypes.POINTER(ctypes.c_int64),  # out_indptr
        ctypes.POINTER(ctypes.c_int32),  # out_edges
        ctypes.POINTER(ctypes.c_int64),  # out_ts
        ctypes.POINTER(ctypes.c_int64),  # in_indptr
        ctypes.POINTER(ctypes.c_int32),  # in_edges
        ctypes.POINTER(ctypes.c_int64),  # in_ts
        ctypes.POINTER(ctypes.c_int32),  # target_edge_ids
        ctypes.c_int32,  # num_targets
        ctypes.c_int64,  # delta_t_seconds
        ctypes.c_int64,  # max_allowed_ts
        ctypes.c_int64,  # lookback_seconds
        ctypes.POINTER(ctypes.c_int32),  # fanouts
        ctypes.c_int32,  # num_hops
        ctypes.c_int32,  # include_reverse
    ]
    lib.sample_temporal_khop_cpp.restype = ctypes.POINTER(_CSampleResult)
    lib.free_sample_result.argtypes = [ctypes.POINTER(_CSampleResult)]
    lib.free_sample_result.restype = None
    lib.build_csr_and_ports_cpp.argtypes = [
        ctypes.c_int32,  # num_nodes
        ctypes.c_int64,  # num_edges
        ctypes.POINTER(ctypes.c_int32),  # node_ids
        ctypes.POINTER(ctypes.c_int32),  # neighbor_ids
        ctypes.POINTER(ctypes.c_int64),  # ts
        ctypes.POINTER(ctypes.c_int64),  # indptr_out
        ctypes.POINTER(ctypes.c_int32),  # edges_out
        ctypes.POINTER(ctypes.c_int64),  # ts_out
        ctypes.POINTER(ctypes.c_int32),  # ports_out
    ]
    lib.build_csr_and_ports_cpp.restype = None
    _SAMPLER_LIB = lib
    return lib


@dataclass
class TemporalSubgraphBatch:
    """Sampled k-hop temporal subgraph ready for M2/M3 message passing."""

    global_node_ids: np.ndarray  # int32 [N_sub]
    ego_ids: np.ndarray  # float32 [N_sub] (1.0 for seed endpoints, 0.0 for neighbors)
    sampled_edge_ids: np.ndarray  # int32 [E_sub]
    edge_index: np.ndarray  # int64 [2, E_sub] (local node indices)
    target_edge_ids: np.ndarray  # int32 [B]
    target_local_src: np.ndarray  # int64 [B]
    target_local_dst: np.ndarray  # int64 [B]

    def to_torch(
        self,
        graph: TemporalMultigraph,
        device: torch.device | str = "cpu",
    ) -> dict[str, torch.Tensor]:
        ref_ts = float(np.median(graph.ts[self.target_edge_ids]))
        rel_ts = np.clip(
            (graph.ts[self.sampled_edge_ids] - ref_ts) / SECONDS_PER_DAY, *REL_TS_CLIP_DAYS
        ).astype(np.float32)
        target_rel_ts = np.clip(
            (graph.ts[self.target_edge_ids] - ref_ts) / 86400.0, -7.0, 2.0
        ).astype(np.float32)
        return {
            "num_nodes": len(self.global_node_ids),
            "ego_ids": torch.from_numpy(self.ego_ids).to(device),
            "edge_index": torch.from_numpy(self.edge_index).to(device),
            "edge_attr": torch.from_numpy(graph.edge_feats[self.sampled_edge_ids]).to(device),
            "rel_ts": torch.from_numpy(rel_ts).to(device),
            "out_ports": torch.from_numpy(graph.out_ports[self.sampled_edge_ids]).to(device),
            "in_ports": torch.from_numpy(graph.in_ports[self.sampled_edge_ids]).to(device),
            "target_src": torch.from_numpy(self.target_local_src).to(device),
            "target_dst": torch.from_numpy(self.target_local_dst).to(device),
            "target_edge_attr": torch.from_numpy(graph.edge_feats[self.target_edge_ids]).to(device),
            "target_rel_ts": torch.from_numpy(target_rel_ts).to(device),
            "target_out_ports": torch.from_numpy(graph.out_ports[self.target_edge_ids]).to(device),
            "target_in_ports": torch.from_numpy(graph.in_ports[self.target_edge_ids]).to(device),
            "y": torch.from_numpy(graph.labels[self.target_edge_ids].astype(np.float32)).to(device),
        }


SECONDS_PER_DAY = 86400.0
REL_TS_CLIP_DAYS = (-7.0, 2.0)  # relative-time feature range, in days
DEFAULT_LOOKBACK_SECONDS = 7 * 86400


def sample_temporal_khop_batch(
    graph: TemporalMultigraph,
    target_edge_ids: np.ndarray,
    delta_t_seconds: int = 0,
    fanouts: tuple[int, ...] = (10, 10),
    max_allowed_ts: int | None = None,
    include_reverse: bool = True,
    lookback_seconds: int = DEFAULT_LOOKBACK_SECONDS,
) -> TemporalSubgraphBatch:
    """Sample a leak-free temporal k-hop neighborhood using compiled C++17 CSR binary search.

    Only edges with ``ts <= min(seed_ts + delta_t_seconds, max_allowed_ts)`` are visible, which
    enforces the stated observation delay Δt.

    Complexity: O(B * sum(fanouts) * log(deg_max)) time per batch of B seed edges (binary search
    in the time-sorted CSR row per sampled neighbour), O(B * prod(fanouts)) worst-case output space.
    """
    target_arr = np.ascontiguousarray(target_edge_ids, dtype=np.int32)
    fanout_arr = np.ascontiguousarray(fanouts, dtype=np.int32)
    cap_ts = int(max_allowed_ts) if max_allowed_ts is not None else (1 << 60)

    lib = _get_sampler_lib()
    res_ptr = lib.sample_temporal_khop_cpp(
        graph.src.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        graph.dst.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        graph.ts.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        graph.out_indptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        graph.out_edges.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        graph.out_ts.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        graph.in_indptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        graph.in_edges.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        graph.in_ts.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        target_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        len(target_arr),
        int(delta_t_seconds),
        cap_ts,
        int(lookback_seconds),
        fanout_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        len(fanout_arr),
        1 if include_reverse else 0,
    )

    try:
        res = res_ptr.contents
        n_nodes = int(res.num_nodes)
        n_edges = int(res.num_edges)
        n_targets = len(target_arr)

        global_node_ids = np.ctypeslib.as_array(res.global_node_ids, shape=(n_nodes,)).copy()
        ego_ids = np.ctypeslib.as_array(res.ego_ids, shape=(n_nodes,)).copy()
        sampled_edge_ids = np.ctypeslib.as_array(res.sampled_edge_ids, shape=(n_edges,)).copy()
        local_src = np.ctypeslib.as_array(res.local_src, shape=(n_edges,)).copy()
        local_dst = np.ctypeslib.as_array(res.local_dst, shape=(n_edges,)).copy()
        target_local_src = np.ctypeslib.as_array(res.target_local_src, shape=(n_targets,)).copy()
        target_local_dst = np.ctypeslib.as_array(res.target_local_dst, shape=(n_targets,)).copy()
    finally:
        lib.free_sample_result(res_ptr)

    return TemporalSubgraphBatch(
        global_node_ids=global_node_ids,
        ego_ids=ego_ids,
        sampled_edge_ids=sampled_edge_ids,
        edge_index=np.stack([local_src, local_dst], axis=0),
        target_edge_ids=target_arr,
        target_local_src=target_local_src,
        target_local_dst=target_local_dst,
    )
