"""Phase 2 runner for M1 (1-hop streaming windowed LightGBM) and M1-NoFormat."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from aml_dual_path.models.m1_fast_path import (
    build_and_save_1hop_features,
    run_m1_from_parquet_dir,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 M1 and M1-NoFormat baselines.")
    parser.add_argument(
        "--dataset", default="HI-Small", choices=["HI-Small", "HI-Medium", "LI-Medium"]
    )
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports/phase2"))
    parser.add_argument(
        "--models", nargs="+", default=["M1", "M1-NoFormat"], choices=["M1", "M1-NoFormat"]
    )
    parser.add_argument("--num-boost-round", type=int, default=300)
    args = parser.parse_args()

    split_dir = args.processed_dir / args.dataset
    out_dir = args.reports_dir / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    feat_path = build_and_save_1hop_features(split_dir, overwrite=False)
    print(
        f"[{args.dataset}] 1-hop causal features ready at {feat_path} ({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )

    if "M1" in args.models:
        m1 = run_m1_from_parquet_dir(
            split_dir=split_dir,
            include_payment_format=True,
            num_boost_round=args.num_boost_round,
            save_val_scores_path=split_dir / "m1_val_scores.npy",
            save_test_scores_path=split_dir / "m1_test_scores.npy",
            save_model_path=split_dir / "models" / "m1_booster.txt",
        )
        (out_dir / "m1_results.json").write_text(json.dumps(m1, indent=2), encoding="utf-8")
        tm = m1["test_metrics"]
        print(
            f"[{args.dataset}] M1          | BestIter={m1['best_iteration']} | "
            f"Test PR-AUC={tm['pr_auc']:.4f} | F1={tm['minority_f1']:.4f} | "
            f"Rec@1%FPR={tm['recall_at_1pct_fpr']:.4f} (oracle {tm['oracle_test_recall_at_1pct_fpr']:.4f}) | "
            f"Rec@0.5%FPR={tm['recall_at_05pct_fpr']:.4f} | "
            f"p95={m1['systems']['single_event_latency_ms']['p95']}ms",
            flush=True,
        )

    if "M1-NoFormat" in args.models:
        m1_nf = run_m1_from_parquet_dir(
            split_dir=split_dir,
            include_payment_format=False,
            num_boost_round=args.num_boost_round,
            save_val_scores_path=split_dir / "m1_no_format_val_scores.npy",
            save_test_scores_path=split_dir / "m1_no_format_test_scores.npy",
            save_model_path=split_dir / "models" / "m1_no_format_booster.txt",
        )
        (out_dir / "m1_no_format_results.json").write_text(
            json.dumps(m1_nf, indent=2), encoding="utf-8"
        )
        tm = m1_nf["test_metrics"]
        print(
            f"[{args.dataset}] M1-NoFormat | BestIter={m1_nf['best_iteration']} | "
            f"Test PR-AUC={tm['pr_auc']:.4f} | F1={tm['minority_f1']:.4f} | "
            f"Rec@1%FPR={tm['recall_at_1pct_fpr']:.4f} (oracle {tm['oracle_test_recall_at_1pct_fpr']:.4f}) | "
            f"Rec@0.5%FPR={tm['recall_at_05pct_fpr']:.4f} | "
            f"p95={m1_nf['systems']['single_event_latency_ms']['p95']}ms",
            flush=True,
        )


if __name__ == "__main__":
    main()
