"""Training and leak-free chronological evaluation harness for M2 (VanillaGIN) and M3 (DirectedMultiGNN)."""

from __future__ import annotations

import copy
import resource
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from aml_dual_path.data.splits import validate_temporal_neighbor_cutoff
from aml_dual_path.eval.metrics import (
    compute_aml_metrics,
    compute_typology_recall,
    find_best_f1_threshold,
    find_threshold_at_fpr,
)
from aml_dual_path.graph.multigraph import TemporalMultigraph
from aml_dual_path.graph.sampler import sample_temporal_khop_batch
from aml_dual_path.models.gnn_models import DirectedMultiGNN, VanillaGIN
from aml_dual_path.utils.seeding import seed_everything


def _delta_t_label(delta_t_seconds: int) -> str:
    if delta_t_seconds == 0:
        return "0"
    if delta_t_seconds % 3600 == 0:
        return f"{delta_t_seconds // 3600}h"
    return f"{delta_t_seconds}s"


@torch.no_grad()
def score_edges_chronologically(
    model: nn.Module,
    graph: TemporalMultigraph,
    edge_ids: np.ndarray,
    delta_t_seconds: int,
    fanouts: tuple[int, ...],
    max_allowed_ts: int,
    include_reverse: bool,
    eval_batch_size: int = 4096,
    device: str = "cpu",
    verify_first_n_batches: int = 5,
    log_odds_shift: float = 0.0,
) -> tuple[np.ndarray, float, int]:
    """Score all target edges in chronological mini-batches with verified temporal cutoffs.

    Applies exact Bayes prior-shift (`logits - log_odds_shift`) in float64 before sigmoid
    so probabilities remain well-calibrated without float32 saturation near 1.0.
    """
    model.eval()
    edge_ids = np.asarray(edge_ids, dtype=np.int32)
    scores = np.empty(len(edge_ids), dtype=np.float64)
    verified = 0

    t0 = time.perf_counter()
    for batch_idx, start in enumerate(range(0, len(edge_ids), eval_batch_size)):
        end = min(start + eval_batch_size, len(edge_ids))
        batch_eids = edge_ids[start:end]
        sub = sample_temporal_khop_batch(
            graph=graph,
            target_edge_ids=batch_eids,
            delta_t_seconds=delta_t_seconds,
            fanouts=fanouts,
            max_allowed_ts=max_allowed_ts,
            include_reverse=include_reverse,
        )
        if batch_idx < verify_first_n_batches:
            max_target_ts = int(graph.ts[batch_eids].max())
            sampled_ts = graph.ts[sub.sampled_edge_ids].tolist()
            validate_temporal_neighbor_cutoff(
                [max_target_ts], [sampled_ts], delta_t_seconds=delta_t_seconds
            )
            if int(graph.ts[sub.sampled_edge_ids].max()) > max_allowed_ts:
                raise ValueError("Sampled edge exceeded split max_allowed_ts")
            verified += 1

        logits = model(sub.to_torch(graph, device=device)).double() - log_odds_shift
        scores[start:end] = torch.sigmoid(logits).cpu().numpy()

    elapsed = time.perf_counter() - t0
    return scores, elapsed, verified


def train_and_evaluate_gnn(
    graph: TemporalMultigraph,
    meta: dict,
    model_type: str = "M3",
    delta_t_seconds: int = 0,
    include_payment_format: bool = True,
    epochs: int = 16,
    batch_size: int = 1024,
    eval_batch_size: int = 4096,
    hidden_dim: int = 64,
    num_layers: int = 2,
    dropout: float = 0.1,
    fanouts: tuple[int, ...] = (10, 5),
    neg_ratio: int = 20,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    pos_weight: float = 0.5,
    val_monitor_neg_cap: int = 50000,
    seed: int = 42,
    device: str = "cpu",
    save_test_scores_path: str | Path | None = None,
    save_val_scores_path: str | Path | None = None,
    save_checkpoint_path: str | Path | None = None,
) -> dict:
    """Train M2 (VanillaGIN) or M3 (DirectedMultiGNN) and evaluate on full chronological val/test."""
    if model_type not in ("M2", "M3"):
        raise ValueError(f"Unsupported model_type '{model_type}', expected 'M2' or 'M3'")

    rng = seed_everything(seed)

    t_start = time.perf_counter()
    include_reverse = model_type == "M3"

    if model_type == "M2":
        model: nn.Module = VanillaGIN(
            edge_in_dim=graph.edge_feat_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        ).to(device)
        suffix = "" if delta_t_seconds == 0 else f"-dt{_delta_t_label(delta_t_seconds)}"
        model_name = f"M2-VanillaGIN{suffix}"
    else:
        model = DirectedMultiGNN(
            edge_in_dim=graph.edge_feat_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        ).to(device)
        fmt_tag = "" if include_payment_format else "-NoFormat"
        model_name = f"M3-MultiGNN{fmt_tag}-dt{_delta_t_label(delta_t_seconds)}"

    train_eids = meta["train_edge_ids"]
    val_eids = meta["val_edge_ids"]
    test_eids = meta["test_edge_ids"]
    train_max_ts = int(meta["train_max_ts"])
    val_max_ts = int(meta["val_max_ts"])
    test_max_ts = int(meta["test_max_ts"])

    train_pos = train_eids[graph.labels[train_eids] == 1]
    train_neg = train_eids[graph.labels[train_eids] == 0]

    # Fast stratified validation monitor for per-epoch checkpoint selection
    val_pos = val_eids[graph.labels[val_eids] == 1]
    val_neg = val_eids[graph.labels[val_eids] == 0]
    if len(val_neg) > val_monitor_neg_cap:
        val_mon_neg = rng.choice(val_neg, size=val_monitor_neg_cap, replace=False)
        val_mon_eids = np.sort(np.concatenate([val_pos, val_mon_neg])).astype(np.int32)
    else:
        val_mon_eids = val_eids
    y_val_mon = graph.labels[val_mon_eids]

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=device)
    )

    best_val_ap = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    verified_batches = 0
    epoch_history: list[dict] = []

    n_neg_sample = min(len(train_neg), max(len(train_pos) * neg_ratio, batch_size))
    true_neg_per_pos = max(len(train_neg), 1) / max(len(train_pos), 1)
    sampled_neg_per_pos = max(n_neg_sample, 1) / max(len(train_pos), 1)
    effective_pos_boost = pos_weight * (true_neg_per_pos / sampled_neg_per_pos)
    log_odds_shift = float(np.log(max(effective_pos_boost, 1e-9)))

    t_train0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        sampled_neg = rng.choice(train_neg, size=n_neg_sample, replace=False)
        epoch_eids = np.sort(np.concatenate([train_pos, sampled_neg])).astype(np.int32)

        # Chunk chronologically so edges within each batch have tight timestamps, then shuffle batch order
        batches = [epoch_eids[i : i + batch_size] for i in range(0, len(epoch_eids), batch_size)]
        batch_order = rng.permutation(len(batches))

        total_loss = 0.0
        for step_idx, b_idx in enumerate(batch_order):
            b_eids = batches[b_idx]
            sub = sample_temporal_khop_batch(
                graph=graph,
                target_edge_ids=b_eids,
                delta_t_seconds=delta_t_seconds,
                fanouts=fanouts,
                max_allowed_ts=train_max_ts,
                include_reverse=include_reverse,
            )
            if epoch == 1 and step_idx < 3:
                max_t = int(graph.ts[b_eids].max())
                sampled_ts = graph.ts[sub.sampled_edge_ids].tolist()
                validate_temporal_neighbor_cutoff(
                    [max_t], [sampled_ts], delta_t_seconds=delta_t_seconds
                )
                if int(graph.ts[sub.sampled_edge_ids].max()) > train_max_ts:
                    raise ValueError("Train batch leaked into validation timestamps!")
                verified_batches += 1

            t_batch = sub.to_torch(graph, device=device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(t_batch)
            loss = criterion(logits, t_batch["y"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total_loss += float(loss.item())

        scheduler.step()
        avg_loss = total_loss / max(1, len(batches))

        # Score validation monitor
        mon_scores, _, v_chk = score_edges_chronologically(
            model=model,
            graph=graph,
            edge_ids=val_mon_eids,
            delta_t_seconds=delta_t_seconds,
            fanouts=fanouts,
            max_allowed_ts=val_max_ts,
            include_reverse=include_reverse,
            eval_batch_size=eval_batch_size,
            device=device,
            verify_first_n_batches=1 if epoch == 1 else 0,
            log_odds_shift=log_odds_shift,
        )
        verified_batches += v_chk
        from sklearn.metrics import average_precision_score

        val_mon_ap = (
            float(average_precision_score(y_val_mon, mon_scores)) if np.any(y_val_mon == 1) else 0.0
        )
        epoch_history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_loss, 5),
                "val_monitor_pr_auc": round(val_mon_ap, 5),
            }
        )
        if val_mon_ap > best_val_ap:
            best_val_ap = val_mon_ap
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    train_seconds = time.perf_counter() - t_train0
    model.load_state_dict(best_state)

    # Full 100% validation split scoring for unbiased threshold calibration
    val_scores, _, v_chk = score_edges_chronologically(
        model=model,
        graph=graph,
        edge_ids=val_eids,
        delta_t_seconds=delta_t_seconds,
        fanouts=fanouts,
        max_allowed_ts=val_max_ts,
        include_reverse=include_reverse,
        eval_batch_size=eval_batch_size,
        device=device,
        verify_first_n_batches=3,
        log_odds_shift=log_odds_shift,
    )
    verified_batches += v_chk
    y_val = graph.labels[val_eids]
    f1_thresh = find_best_f1_threshold(y_val, val_scores)
    fpr_1pct_thresh = find_threshold_at_fpr(y_val, val_scores, target_fpr=0.01)
    fpr_05pct_thresh = find_threshold_at_fpr(y_val, val_scores, target_fpr=0.005)
    val_metrics = compute_aml_metrics(
        y_val, val_scores, f1_thresh, fpr_1pct_thresh, fpr_05pct_thresh
    )
    if save_val_scores_path is not None:
        Path(save_val_scores_path).parent.mkdir(parents=True, exist_ok=True)
        np.save(save_val_scores_path, val_scores.astype(np.float64))
    if save_checkpoint_path is not None:
        ckpt_path = Path(save_checkpoint_path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_type": model_type,
                "model_name": model_name,
                "edge_in_dim": graph.edge_feat_dim,
                "hidden_dim": hidden_dim,
                "num_layers": num_layers,
                "dropout": dropout,
                "delta_t_seconds": int(delta_t_seconds),
                "log_odds_shift": float(log_odds_shift),
                "f1_threshold": float(f1_thresh),
                "fpr_1pct_threshold": float(fpr_1pct_thresh),
                "state_dict": model.state_dict(),
            },
            ckpt_path,
        )

    # Full 100% test split scoring
    test_scores, test_pred_sec, t_chk = score_edges_chronologically(
        model=model,
        graph=graph,
        edge_ids=test_eids,
        delta_t_seconds=delta_t_seconds,
        fanouts=fanouts,
        max_allowed_ts=test_max_ts,
        include_reverse=include_reverse,
        eval_batch_size=eval_batch_size,
        device=device,
        verify_first_n_batches=5,
        log_odds_shift=log_odds_shift,
    )
    verified_batches += t_chk
    y_test = graph.labels[test_eids]
    test_buckets = meta["test_buckets"]

    if save_test_scores_path is not None:
        Path(save_test_scores_path).parent.mkdir(parents=True, exist_ok=True)
        np.save(save_test_scores_path, test_scores.astype(np.float64))

    # Measure single-event k-hop sampling + GNN forward pass latency (50 test samples)
    sample_n = min(50, len(test_eids))
    latencies_ms = []
    model.eval()
    with torch.no_grad():
        for i in range(sample_n):
            t0 = time.perf_counter()
            sub = sample_temporal_khop_batch(
                graph=graph,
                target_edge_ids=test_eids[i : i + 1],
                delta_t_seconds=delta_t_seconds,
                fanouts=fanouts,
                max_allowed_ts=test_max_ts,
                include_reverse=include_reverse,
            )
            _ = torch.sigmoid(model(sub.to_torch(graph, device=device)))
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    lat_arr = np.asarray(latencies_ms, dtype=np.float64)

    test_metrics = compute_aml_metrics(
        y_test, test_scores, f1_thresh, fpr_1pct_thresh, fpr_05pct_thresh
    )
    typology_at_f1 = compute_typology_recall(y_test, test_scores, test_buckets, f1_thresh)
    typology_at_1pct = compute_typology_recall(y_test, test_scores, test_buckets, fpr_1pct_thresh)
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    from aml_dual_path.utils.provenance import collect_hardware_info

    return {
        "model_name": model_name,
        "model_type": model_type,
        "include_payment_format": include_payment_format,
        "delta_t_seconds": int(delta_t_seconds),
        "seed": int(seed),
        "hardware": collect_hardware_info(device=device),
        "hyperparams": {
            "epochs": epochs,
            "best_epoch": best_epoch,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "fanouts": list(fanouts),
            "batch_size": batch_size,
            "neg_ratio": neg_ratio,
            "lr": lr,
            "pos_weight": pos_weight,
            "seed": int(seed),
        },
        "temporal_invariant_batches_verified": int(verified_batches),
        "epoch_history": epoch_history,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "test_typology_recall_at_f1": typology_at_f1,
        "test_typology_recall_at_1pct_fpr": typology_at_1pct,
        "systems": {
            "train_seconds": round(train_seconds, 2),
            "total_seconds": round(time.perf_counter() - t_start, 2),
            "test_predict_seconds": round(test_pred_sec, 2),
            "test_throughput_tx_per_sec": round(float(len(test_eids) / test_pred_sec), 1)
            if test_pred_sec > 0
            else 0.0,
            "single_event_latency_ms": {
                "p50": round(float(np.percentile(lat_arr, 50)), 3),
                "p95": round(float(np.percentile(lat_arr, 95)), 3),
                "p99": round(float(np.percentile(lat_arr, 99)), 3),
            },
            "peak_rss_mb": round(float(peak_rss_mb), 1),
        },
    }
