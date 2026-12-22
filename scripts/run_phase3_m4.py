"""Phase 3 runner for M4 Dual-Path Escalation Frontier (Top-K vs. Structural vs. Hybrid vs. Full Sweep)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from aml_dual_path.models.m4_escalation import evaluate_m4_escalation_frontier

STRUCT_FEATURE_COLS = [
    "pair_tx_cnt_7d",
    "sender_out_uniq_dst_24h",
    "receiver_in_uniq_src_24h",
    "sender_in_tx_cnt_24h",
    "sender_in_out_amt_ratio_24h",
    "has_recip_7d",
]


def _load_split_struct_and_labels(
    split_parquet: Path, feat_parquet: Path
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    df = pl.read_parquet(
        split_parquet,
        columns=["tx_id", "from_bank", "to_bank", "is_laundering", "pattern_bucket"],
    )
    tx_min = int(df["tx_id"].min())
    tx_max = int(df["tx_id"].max())
    f_slice = (
        pl.scan_parquet(feat_parquet)
        .filter((pl.col("tx_id") >= tx_min) & (pl.col("tx_id") <= tx_max))
        .select(["tx_id", *STRUCT_FEATURE_COLS])
        .collect()
    )
    joined = df.join(f_slice, on="tx_id", how="left")
    struct_dict: dict[str, np.ndarray] = {
        "same_bank": (joined["from_bank"] == joined["to_bank"]).cast(pl.Float32).to_numpy(),
    }
    for col in STRUCT_FEATURE_COLS:
        struct_dict[col] = joined[col].to_numpy().astype(np.float32, copy=False)
    y = joined["is_laundering"].to_numpy().astype(np.int8)
    buckets = joined["pattern_bucket"].to_numpy()
    return y, buckets, struct_dict


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate M4 Dual-Path Escalation Frontier.")
    parser.add_argument("--dataset", default="HI-Small")
    parser.add_argument("--delta-t-label", default="1h", choices=["0", "1h", "24h"])
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--phase2-reports-dir", type=Path, default=Path("reports/phase2"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports/phase3"))
    args = parser.parse_args()

    split_dir = args.processed_dir / args.dataset
    p2_dir = args.phase2_reports_dir / args.dataset
    out_dir = args.reports_dir / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    m1_val = np.load(split_dir / "m1_val_scores.npy")
    m1_test = np.load(split_dir / "m1_test_scores.npy")
    m3_val = np.load(split_dir / f"m3_dt{args.delta_t_label}_val_scores.npy")
    m3_test = np.load(split_dir / f"m3_dt{args.delta_t_label}_test_scores.npy")

    m1_rep = json.loads((p2_dir / "m1_results.json").read_text(encoding="utf-8"))
    m3_rep_path = out_dir / f"m3_dt{args.delta_t_label}_results.json"
    if not m3_rep_path.exists():
        m3_rep_path = p2_dir / f"m3_dt{args.delta_t_label}_results.json"
    m3_rep = json.loads(m3_rep_path.read_text(encoding="utf-8"))
    fast_p95 = float(m1_rep["systems"]["single_event_latency_ms"]["p95"])
    deep_p95 = float(m3_rep["systems"]["single_event_latency_ms"]["p95"])

    feat_parquet = split_dir / "features_1hop.parquet"
    y_val, _, struct_val = _load_split_struct_and_labels(split_dir / "val.parquet", feat_parquet)
    y_test, test_buckets, struct_test = _load_split_struct_and_labels(
        split_dir / "test.parquet", feat_parquet
    )

    report = evaluate_m4_escalation_frontier(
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
        fast_latency_p95_ms=fast_p95,
        deep_latency_p95_ms=deep_p95,
        delta_t_label=args.delta_t_label,
    )

    out_path = out_dir / f"m4_frontier_dt{args.delta_t_label}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"\n=== M4 Escalation Frontier ({args.dataset}, Δt={args.delta_t_label}, val alpha_M3={report['val_calibrated_alpha_m3']}) ===",
        flush=True,
    )
    for p in report["policies"]:
        tm = p["test_metrics"]
        lp = p["latency_profile"]
        print(
            f"{p['policy_name']:28s} | esc={p['actual_escalation_rate'] * 100:5.2f}% | "
            f"cap={p['escalation_capture_overall'] * 100:5.1f}% | "
            f"PR-AUC={tm['pr_auc']:.4f} | F1={tm['minority_f1']:.4f} | "
            f"Rec@1%FPR={tm['recall_at_1pct_fpr']:.4f} (ora {tm['oracle_test_recall_at_1pct_fpr']:.4f}) | "
            f"mean_ms={lp['effective_mean_compute_ms']:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
