import numpy as np
import polars as pl
import pytest

from aml_dual_path.data.splits import validate_temporal_neighbor_cutoff
from aml_dual_path.graph.multigraph import (
    TemporalMultigraph,
    compute_causal_port_numbers,
)
from aml_dual_path.graph.sampler import sample_temporal_khop_batch


def test_causal_bidirectional_port_numbering_parallel_vs_distinct():
    # A(0) -> B(1) twice, A(0) -> C(2) once, D(3) -> B(1) once
    src = np.array([0, 0, 0, 3], dtype=np.int32)
    dst = np.array([1, 2, 1, 1], dtype=np.int32)

    out_ports, in_ports = compute_causal_port_numbers(src, dst)

    # Parallel edges (0 -> 1) at idx 0 and idx 2 must share IDENTICAL out_port and in_port
    assert out_ports[0] == out_ports[2] == 0
    assert in_ports[0] == in_ports[2] == 0

    # Distinct outgoing neighbor (0 -> 2) gets out_port = 1
    assert out_ports[1] == 1
    assert in_ports[1] == 0

    # Distinct incoming neighbor (3 -> 1) gets in_port = 1 (since 0 -> 1 arrived first)
    assert out_ports[3] == 0
    assert in_ports[3] == 1

    # Strict causality: appending a future edge must NOT alter prior port numbers
    src_ext = np.append(src, np.int32(0))
    dst_ext = np.append(dst, np.int32(3))
    out_ext, in_ext = compute_causal_port_numbers(src_ext, dst_ext)
    np.testing.assert_array_equal(out_ext[:4], out_ports)
    np.testing.assert_array_equal(in_ext[:4], in_ports)
    assert out_ext[4] == 2


def test_temporal_sampler_enforces_delta_t_and_captures_delayed_cycle():
    # Directed 3-cycle: 0 -> 1 (t=1000), 1 -> 2 (t=2800), 2 -> 0 (t=4000)
    # Plus a later unrelated edge 0 -> 3 (t=10000)
    src = np.array([0, 1, 2, 0], dtype=np.int32)
    dst = np.array([1, 2, 0, 3], dtype=np.int32)
    ts = np.array([1000, 2800, 4000, 10000], dtype=np.int64)
    edge_feats = np.ones((4, 5), dtype=np.float32)
    labels = np.array([1, 1, 1, 0], dtype=np.int8)

    graph = TemporalMultigraph.from_arrays(
        num_nodes=4,
        src=src,
        dst=dst,
        ts=ts,
        edge_feats=edge_feats,
        labels=labels,
    )

    # 1. Strictly causal Δt = 0 scoring edge 0 (0 -> 1 at t=1000):
    # Future legs at t=2800, 4000, 10000 MUST NOT appear
    batch_causal = sample_temporal_khop_batch(
        graph=graph,
        target_edge_ids=np.array([0], dtype=np.int32),
        delta_t_seconds=0,
        fanouts=(10, 10),
        max_allowed_ts=10000,
        include_reverse=True,
    )
    sampled_ts = graph.ts[batch_causal.sampled_edge_ids]
    validate_temporal_neighbor_cutoff([1000], [sampled_ts.tolist()], delta_t_seconds=0)
    assert set(batch_causal.sampled_edge_ids.tolist()) == {0}

    # 2. Delayed Δt = 3600 (1h) scoring edge 0 (cutoff = 4600):
    # Edges 0 (1000), 1 (2800), and 2 (4000) MUST all be captured; edge 3 (10000) MUST NOT
    batch_1h = sample_temporal_khop_batch(
        graph=graph,
        target_edge_ids=np.array([0], dtype=np.int32),
        delta_t_seconds=3600,
        fanouts=(10, 10),
        max_allowed_ts=10000,
        include_reverse=True,
    )
    sampled_ts_1h = graph.ts[batch_1h.sampled_edge_ids]
    validate_temporal_neighbor_cutoff([1000], [sampled_ts_1h.tolist()], delta_t_seconds=3600)
    assert {0, 1, 2}.issubset(set(batch_1h.sampled_edge_ids.tolist()))
    assert 3 not in set(batch_1h.sampled_edge_ids.tolist())

    # Ego-IDs: seed endpoints (nodes 0 and 1) must have ego_id == 1.0, neighbor node 2 must have 0.0
    ego_map = {
        int(nid): float(eid)
        for nid, eid in zip(batch_1h.global_node_ids.tolist(), batch_1h.ego_ids.tolist())
    }
    assert ego_map[0] == 1.0
    assert ego_map[1] == 1.0
    assert ego_map[2] == 0.0


def test_m2_vanilla_gin_and_m3_multignn_forward_and_port_distinguishability():
    torch = pytest.importorskip("torch")
    from aml_dual_path.models.gnn_models import DirectedMultiGNN, VanillaGIN

    # Graph A: 2 parallel edges 0 -> 1 (identical features)
    g_parallel = TemporalMultigraph.from_arrays(
        num_nodes=3,
        src=np.array([0, 0], dtype=np.int32),
        dst=np.array([1, 1], dtype=np.int32),
        ts=np.array([100, 200], dtype=np.int64),
        edge_feats=np.ones((2, 4), dtype=np.float32),
        labels=np.array([0, 0], dtype=np.int8),
    )
    # Graph B: 2 distinct-neighbor edges 0 -> 1 and 0 -> 2 (identical features)
    g_fanout = TemporalMultigraph.from_arrays(
        num_nodes=3,
        src=np.array([0, 0], dtype=np.int32),
        dst=np.array([1, 2], dtype=np.int32),
        ts=np.array([100, 200], dtype=np.int64),
        edge_feats=np.ones((2, 4), dtype=np.float32),
        labels=np.array([1, 1], dtype=np.int8),
    )

    b_par = sample_temporal_khop_batch(g_parallel, np.array([1], dtype=np.int32), delta_t_seconds=0, fanouts=(5, 5), max_allowed_ts=200, include_reverse=True)
    b_fan = sample_temporal_khop_batch(g_fanout, np.array([1], dtype=np.int32), delta_t_seconds=0, fanouts=(5, 5), max_allowed_ts=200, include_reverse=True)

    torch.manual_seed(0)
    m2 = VanillaGIN(edge_in_dim=4, hidden_dim=16, num_layers=2)
    m3 = DirectedMultiGNN(edge_in_dim=4, hidden_dim=16, num_layers=2)
    m2.eval()
    m3.eval()

    with torch.no_grad():
        out_m2_par = m2(b_par.to_torch(g_parallel))
        out_m3_par = m3(b_par.to_torch(g_parallel))
        out_m3_fan = m3(b_fan.to_torch(g_fanout))

    assert out_m2_par.shape == (1,)
    assert out_m3_par.shape == (1,)
    # Because of bidirectional port numbering, M3 produces distinct logits on parallel vs fan-out!
    assert not torch.allclose(out_m3_par, out_m3_fan, atol=1e-6)
