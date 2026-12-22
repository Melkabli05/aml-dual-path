"""Phase 2 CLI runner for M2 (Vanilla GIN) and M3 (Directed-Multigraph GNN across Δt ∈ {0, 1h, 24h})."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from aml_dual_path.graph.multigraph import build_multigraph_from_parquet_dir
from aml_dual_path.models.gnn_trainer import train_and_evaluate_gnn


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate M2 or M3 GNN on HI-Small.")
    parser.add_argument(
        "--dataset", default="HI-Small", choices=["HI-Small", "HI-Medium", "LI-Medium"]
    )
    parser.add_argument("--model", required=True, choices=["M2", "M3"])
    parser.add_argument(
        "--delta-t-seconds",
        type=int,
        default=0,
        help="Observation delay window Δt in seconds (0, 3600, 86400).",
    )
    parser.add_argument(
        "--no-format", action="store_true", help="Exclude Payment Format (ACH shortcut ablation)."
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--eval-batch-size", type=int, default=8192)
    parser.add_argument("--fanouts", type=int, nargs="+", default=[10, 5])
    parser.add_argument("--neg-ratio", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--run-tag",
        default="",
        help="Suffix for artifact names (e.g. 'eq12') so reruns never overwrite gate artifacts.",
    )
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports/phase2"))
    args = parser.parse_args()

    split_dir = args.processed_dir / args.dataset
    out_dir = args.reports_dir / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    include_payment_format = not args.no_format
    t0 = time.perf_counter()
    graph, meta = build_multigraph_from_parquet_dir(
        split_dir=split_dir,
        include_payment_format=include_payment_format,
    )
    print(
        f"[{args.dataset}] Built TemporalMultigraph in {time.perf_counter() - t0:.1f}s | "
        f"nodes={graph.num_nodes:,}, edges={graph.num_edges:,}, edge_dim={graph.edge_feat_dim}",
        flush=True,
    )

    dt_tag = (
        "0"
        if args.delta_t_seconds == 0
        else (
            f"{args.delta_t_seconds // 3600}h"
            if args.delta_t_seconds % 3600 == 0
            else f"{args.delta_t_seconds}s"
        )
    )
    fmt_tag = "" if include_payment_format else "_no_format"
    tag = f"_{args.run_tag}" if args.run_tag else ""
    slug = f"{args.model.lower()}{fmt_tag}_dt{dt_tag}{tag}"

    res = train_and_evaluate_gnn(
        graph=graph,
        meta=meta,
        model_type=args.model,
        delta_t_seconds=args.delta_t_seconds,
        include_payment_format=include_payment_format,
        epochs=args.epochs,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        hidden_dim=args.hidden_dim,
        fanouts=tuple(args.fanouts),
        neg_ratio=args.neg_ratio,
        seed=args.seed,
        device=args.device,
        save_val_scores_path=split_dir / f"{slug}_val_scores.npy",
        save_test_scores_path=split_dir / f"{slug}_test_scores.npy",
        save_checkpoint_path=split_dir / "models" / f"{slug}.pt",
    )

    out_path = out_dir / f"{slug}_results.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")

    tm = res["test_metrics"]
    print(
        f"[{args.dataset}] {res['model_name']} | BestEpoch={res['hyperparams']['best_epoch']}/{args.epochs} | "
        f"Test PR-AUC={tm['pr_auc']:.4f} | F1={tm['minority_f1']:.4f} | "
        f"Rec@1%FPR={tm['recall_at_1pct_fpr']:.4f} (oracle {tm['oracle_test_recall_at_1pct_fpr']:.4f}) | "
        f"Rec@0.5%FPR={tm['recall_at_05pct_fpr']:.4f} | "
        f"p95={res['systems']['single_event_latency_ms']['p95']}ms | "
        f"train={res['systems']['train_seconds']}s | total={res['systems']['total_seconds']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
