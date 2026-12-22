"""Reproducible Phase 1 runner: leakage-sanitized Parquet splits + 9-bucket audit + M0/M0-NoFormat baselines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from aml_dual_path.data.splits import build_sanitized_splits
from aml_dual_path.models.m0_baseline import run_m0_from_parquet_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Phase 1 data audit, splits, and M0 baselines."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["HI-Small"],
        choices=["HI-Small", "HI-Medium", "LI-Medium"],
        help="Dataset variants to process.",
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports/phase1"))
    parser.add_argument("--skip-splits", action="store_true", help="Reuse existing Parquet splits.")
    parser.add_argument("--skip-m0", action="store_true", help="Only build splits and audits.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["M0", "M0-NoFormat"],
        choices=["M0", "M0-NoFormat"],
        help="Baseline models to run.",
    )
    parser.add_argument("--num-boost-round", type=int, default=300)
    args = parser.parse_args()

    args.reports_dir.mkdir(parents=True, exist_ok=True)

    for ds in args.datasets:
        print(f"\n==================== {ds} ====================", flush=True)
        csv_path = args.raw_dir / f"{ds}_Trans.csv"
        patterns_path = args.raw_dir / f"{ds}_Patterns.txt"
        split_dir = args.processed_dir / ds
        ds_report_dir = args.reports_dir / ds
        ds_report_dir.mkdir(parents=True, exist_ok=True)

        if not args.skip_splits:
            audit = build_sanitized_splits(
                dataset_name=ds,
                csv_path=csv_path,
                patterns_path=patterns_path,
                output_dir=split_dir,
            )
            (ds_report_dir / "audit_report.json").write_text(
                json.dumps(audit, indent=2), encoding="utf-8"
            )
            print(
                f"[{ds}] Splits built in {audit['elapsed_seconds']}s | "
                f"raw={audit['raw_rows']:,} -> sanitized={audit['sanitized_rows']:,} "
                f"(dropped post-window={audit['dropped_post_window_rows']:,}, "
                f"dropped illicit rate={audit['dropped_post_window_illicit_rate'] * 100:.2f}%)",
                flush=True,
            )
            print(
                f"[{ds}] Sanitized illicit={audit['sanitized_illicit']:,} "
                f"({audit['sanitized_illicit_rate'] * 100:.4f}%) | "
                f"accounts={audit['unique_accounts_sanitized']:,}",
                flush=True,
            )
            print(f"[{ds}] 9-bucket reconciliation: {audit['overall_pattern_buckets']}", flush=True)

        if not args.skip_m0:
            if "M0" in args.models:
                m0 = run_m0_from_parquet_dir(
                    split_dir=split_dir,
                    include_payment_format=True,
                    num_boost_round=args.num_boost_round,
                )
                (ds_report_dir / "m0_results.json").write_text(
                    json.dumps(m0, indent=2), encoding="utf-8"
                )
                tm = m0["test_metrics"]
                print(
                    f"[{ds}] M0           | Test PR-AUC={tm['pr_auc']:.4f} | "
                    f"F1={tm['minority_f1']:.4f} | "
                    f"Rec@1%FPR={tm['recall_at_1pct_fpr']:.4f} (oracle {tm['oracle_test_recall_at_1pct_fpr']:.4f}) | "
                    f"Rec@0.5%FPR={tm['recall_at_05pct_fpr']:.4f} | "
                    f"p95={m0['systems']['single_event_latency_ms']['p95']}ms",
                    flush=True,
                )

            if "M0-NoFormat" in args.models:
                m0_nf = run_m0_from_parquet_dir(
                    split_dir=split_dir,
                    include_payment_format=False,
                    num_boost_round=args.num_boost_round,
                )
                (ds_report_dir / "m0_no_format_results.json").write_text(
                    json.dumps(m0_nf, indent=2), encoding="utf-8"
                )
                tm_nf = m0_nf["test_metrics"]
                print(
                    f"[{ds}] M0-NoFormat  | Test PR-AUC={tm_nf['pr_auc']:.4f} | "
                    f"F1={tm_nf['minority_f1']:.4f} | "
                    f"Rec@1%FPR={tm_nf['recall_at_1pct_fpr']:.4f} (oracle {tm_nf['oracle_test_recall_at_1pct_fpr']:.4f}) | "
                    f"Rec@0.5%FPR={tm_nf['recall_at_05pct_fpr']:.4f} | "
                    f"p95={m0_nf['systems']['single_event_latency_ms']['p95']}ms",
                    flush=True,
                )


if __name__ == "__main__":
    main()
