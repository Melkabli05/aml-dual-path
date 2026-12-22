"""GPU-ready Phase 3 runner for 32M-edge HI-Medium & LI-Medium M2/M3 GNNs and M4 Escalation Frontiers.

Designed for 1x 16-24 GB VRAM GPU + 32 GB host RAM (e.g. L4 / T4 / A10G / Colab Pro / Kaggle GPU).
Uses zero-copy memory-mapped CSR graphs (`build_multigraph_mmap_from_parquet_dir`), logs metrics
to machine-readable JSON under `reports/phase3/<dataset>/`, optionally logs to MLflow when
`--mlflow-tracking-uri` is provided (and `mlflow` is installed), and automatically evaluates the
M4 Dual-Path Escalation Frontier whenever M1 scores are present.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from aml_dual_path.graph.mmap_store import (
    build_multigraph_mmap_from_parquet_dir,
    load_multigraph_mmap_with_meta,
)
from aml_dual_path.models.gnn_trainer import train_and_evaluate_gnn
from aml_dual_path.models.m4_escalation import evaluate_m4_escalation_frontier


def _dt_tag(delta_t_seconds: int) -> str:
    if delta_t_seconds == 0:
        return "0"
    if delta_t_seconds % 3600 == 0:
        return f"{delta_t_seconds // 3600}h"
    return f"{delta_t_seconds}s"


def _maybe_log_mlflow(
    tracking_uri: str | None, experiment: str, run_name: str, report: dict
) -> None:
    if not tracking_uri:
        return
    try:
        import mlflow
    except ImportError:
        print("[MLflow] Package 'mlflow' not installed; skipping MLflow logging.", flush=True)
        return

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name):
        for k, v in report.get("hyperparams", {}).items():
            if isinstance(v, (int, float, str, bool)):
                mlflow.log_param(k, v)
        tm = report.get("test_metrics", {})
        for k in (
            "pr_auc",
            "minority_f1",
            "recall_at_1pct_fpr",
            "oracle_test_recall_at_1pct_fpr",
            "recall_at_05pct_fpr",
            "oracle_test_recall_at_05pct_fpr",
        ):
            if k in tm:
                mlflow.log_metric(f"test_{k}", float(tm[k]))
        sys_m = report.get("systems", {})
        if "train_seconds" in sys_m:
            mlflow.log_metric("train_seconds", float(sys_m["train_seconds"]))
        if "single_event_latency_ms" in sys_m:
            mlflow.log_metric("latency_p95_ms", float(sys_m["single_event_latency_ms"]["p95"]))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run 32M-edge Phase 3 M2/M3 GNNs and M4 frontiers on GPU."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["HI-Medium", "LI-Medium"],
        choices=["HI-Small", "HI-Medium", "LI-Medium"],
    )
    parser.add_argument("--models", nargs="+", default=["M2", "M3"], choices=["M2", "M3"])
    parser.add_argument("--delta-ts", type=int, nargs="+", default=[0, 3600, 86400])
    parser.add_argument(
        "--include-no-format", action="store_true", help="Also run M3-NoFormat at Δt=1h."
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--eval-batch-size", type=int, default=16384)
    parser.add_argument("--fanouts", type=int, nargs="+", default=[10, 5])
    parser.add_argument("--neg-ratio", type=int, default=20)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=["cpu", "cuda"]
    )
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports/phase3"))
    parser.add_argument(
        "--mlflow-tracking-uri",
        default=None,
        help="Optional MLflow tracking URI (e.g. file:./mlruns).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip configurations whose JSON report already exists.",
    )
    args = parser.parse_args()

    print(
        f"[Phase 3 GPU Runner] device={args.device} | cuda_available={torch.cuda.is_available()}",
        flush=True,
    )

    for dataset in args.datasets:
        split_dir = args.processed_dir / dataset
        out_dir = args.reports_dir / dataset
        out_dir.mkdir(parents=True, exist_ok=True)

        # Build / load memory-mapped CSR graph (with payment_format)
        mmap_dir = split_dir / "multigraph_mmap"
        t0 = time.perf_counter()
        build_multigraph_mmap_from_parquet_dir(
            split_dir, mmap_dir, include_payment_format=True, overwrite=False
        )
        graph, meta = load_multigraph_mmap_with_meta(mmap_dir)
        print(
            f"[{dataset}] Loaded mmap TemporalMultigraph in {time.perf_counter() - t0:.2f}s | "
            f"nodes={graph.num_nodes:,}, edges={graph.num_edges:,}, edge_dim={graph.edge_feat_dim}",
            flush=True,
        )

        # Build job list: M2 at Δt=0 only, M3 across all requested Δt
        jobs: list[tuple[str, int, bool]] = []
        if "M2" in args.models:
            jobs.append(("M2", 0, True))
        if "M3" in args.models:
            for dt in args.delta_ts:
                jobs.append(("M3", dt, True))
            if args.include_no_format:
                jobs.append(("M3", 3600, False))

        for model_type, dt_sec, inc_fmt in jobs:
            dt_label = _dt_tag(dt_sec)
            fmt_tag = "" if inc_fmt else "_no_format"
            slug = f"{model_type.lower()}{fmt_tag}_dt{dt_label}"
            out_json = out_dir / f"{slug}_results.json"

            if args.skip_existing and out_json.exists():
                print(f"[{dataset}] Skipping existing {out_json}", flush=True)
                continue

            if inc_fmt:
                g_use, m_use = graph, meta
            else:
                nf_mmap = split_dir / "multigraph_mmap_no_format"
                build_multigraph_mmap_from_parquet_dir(
                    split_dir, nf_mmap, include_payment_format=False, overwrite=False
                )
                g_use, m_use = load_multigraph_mmap_with_meta(nf_mmap)

            res = train_and_evaluate_gnn(
                graph=g_use,
                meta=m_use,
                model_type=model_type,
                delta_t_seconds=dt_sec,
                include_payment_format=inc_fmt,
                epochs=args.epochs,
                batch_size=args.batch_size,
                eval_batch_size=args.eval_batch_size,
                hidden_dim=args.hidden_dim,
                fanouts=tuple(args.fanouts),
                neg_ratio=args.neg_ratio,
                device=args.device,
                save_val_scores_path=split_dir / f"{slug}_val_scores.npy",
                save_test_scores_path=split_dir / f"{slug}_test_scores.npy",
                save_checkpoint_path=split_dir / "models" / f"{slug}.pt",
            )
            out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
            _maybe_log_mlflow(args.mlflow_tracking_uri, f"aml-dual-path-{dataset}", slug, res)

            tm = res["test_metrics"]
            print(
                f"[{dataset}] {res['model_name']} | PR-AUC={tm['pr_auc']:.4f} | F1={tm['minority_f1']:.4f} | "
                f"Rec@1%FPR={tm['recall_at_1pct_fpr']:.4f} (ora {tm['oracle_test_recall_at_1pct_fpr']:.4f}) | "
                f"p95={res['systems']['single_event_latency_ms']['p95']}ms | total={res['systems']['total_seconds']}s",
                flush=True,
            )

            # Automatically evaluate M4 escalation frontier when M3 (with format) + M1 scores exist
            if model_type == "M3" and inc_fmt and (split_dir / "m1_val_scores.npy").exists():
                from scripts.run_phase3_m4 import _load_split_struct_and_labels

                m1_val = np.load(split_dir / "m1_val_scores.npy")
                m1_test = np.load(split_dir / "m1_test_scores.npy")
                m3_val = np.load(split_dir / f"{slug}_val_scores.npy")
                m3_test = np.load(split_dir / f"{slug}_test_scores.npy")
                m1_rep_path = out_dir / "m1_results.json"
                if not m1_rep_path.exists():
                    m1_rep_path = Path("reports/phase2") / dataset / "m1_results.json"
                m1_rep = json.loads(m1_rep_path.read_text(encoding="utf-8"))
                feat_parquet = split_dir / "features_1hop.parquet"
                y_val, _, struct_val = _load_split_struct_and_labels(
                    split_dir / "val.parquet", feat_parquet
                )
                y_test, test_buckets, struct_test = _load_split_struct_and_labels(
                    split_dir / "test.parquet", feat_parquet
                )
                m4_rep = evaluate_m4_escalation_frontier(
                    y_val=y_val,
                    m1_val=m1_val,
                    m3_val=m3_val,
                    struct_val=struct_val,
                    y_test=y_test,
                    m1_test=m1_test,
                    m3_test=m3_test,
                    struct_test=struct_test,
                    test_buckets=test_buckets,
                    k_budgets=(0.01, 0.05, 0.10, 0.20),
                    fast_latency_p95_ms=float(m1_rep["systems"]["single_event_latency_ms"]["p95"]),
                    deep_latency_p95_ms=float(res["systems"]["single_event_latency_ms"]["p95"]),
                    delta_t_label=dt_label,
                )
                (out_dir / f"m4_frontier_dt{dt_label}.json").write_text(
                    json.dumps(m4_rep, indent=2), encoding="utf-8"
                )


if __name__ == "__main__":
    main()
