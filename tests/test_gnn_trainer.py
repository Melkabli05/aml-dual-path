import numpy as np

from aml_dual_path.graph.multigraph import TemporalMultigraph
from aml_dual_path.models.gnn_trainer import train_and_evaluate_gnn


def _make_synthetic_cycle_multigraph(n_edges: int = 600) -> tuple[TemporalMultigraph, dict]:
    """Synthetic multigraph where directed 2-cycles / fan-outs carry illicit labels."""
    rng = np.random.default_rng(42)
    num_nodes = 120
    src = rng.integers(0, num_nodes, size=n_edges, dtype=np.int32)
    dst = rng.integers(0, num_nodes, size=n_edges, dtype=np.int32)
    ts = np.arange(1_662_000_000, 1_662_000_000 + n_edges * 60, 60, dtype=np.int64)
    edge_feats = rng.normal(0.0, 1.0, size=(n_edges, 6)).astype(np.float32)
    labels = np.zeros(n_edges, dtype=np.int8)
    buckets = np.array(["BENIGN"] * n_edges, dtype=object)

    # Inject 30 clean directed 3-hop cycles across train, val, and test
    for k in range(15, n_edges - 5, 20):
        a, b, c = (
            int((k * 3) % num_nodes),
            int((k * 3 + 1) % num_nodes),
            int((k * 3 + 2) % num_nodes),
        )
        src[k], dst[k] = a, b
        src[k + 1], dst[k + 1] = b, c
        src[k + 2], dst[k + 2] = c, a
        edge_feats[k : k + 3, 0] += 2.5
        labels[k : k + 3] = 1
        buckets[k : k + 3] = "CYCLE"

    graph = TemporalMultigraph.from_arrays(
        num_nodes=num_nodes,
        src=src,
        dst=dst,
        ts=ts,
        edge_feats=edge_feats,
        labels=labels,
    )
    n_train = int(n_edges * 0.6)
    n_val = int(n_edges * 0.2)
    meta = {
        "n_train": n_train,
        "n_val": n_val,
        "n_test": n_edges - n_train - n_val,
        "train_edge_ids": np.arange(0, n_train, dtype=np.int32),
        "val_edge_ids": np.arange(n_train, n_train + n_val, dtype=np.int32),
        "test_edge_ids": np.arange(n_train + n_val, n_edges, dtype=np.int32),
        "train_max_ts": int(ts[n_train - 1]),
        "val_max_ts": int(ts[n_train + n_val - 1]),
        "test_max_ts": int(ts[-1]),
        "test_buckets": buckets[n_train + n_val :],
    }
    return graph, meta


def test_gnn_trainer_runs_m2_and_m3_with_temporal_leakage_checks():
    graph, meta = _make_synthetic_cycle_multigraph(600)

    res_m2 = train_and_evaluate_gnn(
        graph=graph,
        meta=meta,
        model_type="M2",
        delta_t_seconds=0,
        epochs=3,
        batch_size=64,
        eval_batch_size=128,
        hidden_dim=16,
        fanouts=(5, 5),
        neg_ratio=5,
        seed=42,
    )
    res_m3 = train_and_evaluate_gnn(
        graph=graph,
        meta=meta,
        model_type="M3",
        delta_t_seconds=3600,
        epochs=3,
        batch_size=64,
        eval_batch_size=128,
        hidden_dim=16,
        fanouts=(5, 5),
        neg_ratio=5,
        seed=42,
    )

    assert res_m2["model_name"] == "M2-VanillaGIN"
    assert res_m3["model_name"] == "M3-MultiGNN-dt1h"
    assert res_m2["delta_t_seconds"] == 0
    assert res_m3["delta_t_seconds"] == 3600
    assert res_m2["temporal_invariant_batches_verified"] > 0
    assert res_m3["temporal_invariant_batches_verified"] > 0
    assert 0.0 <= res_m2["test_metrics"]["pr_auc"] <= 1.0
    assert 0.0 <= res_m3["test_metrics"]["pr_auc"] <= 1.0
    assert len(res_m3["test_typology_recall_at_1pct_fpr"]) == 9
    assert res_m3["test_metrics"]["pr_auc"] > 0.5
    assert res_m2["seed"] == 42 and res_m3["seed"] == 42
    assert "cpu_model" in res_m3["hardware"] and "gpu" in res_m3["hardware"]
