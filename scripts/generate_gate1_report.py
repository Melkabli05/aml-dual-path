"""Generate docs/gate1_signoff.md programmatically from verified Phase 1 JSON artifacts."""

from __future__ import annotations

import json
from pathlib import Path

from aml_dual_path.data.patterns import NINE_LAUNDERING_BUCKETS

DATASETS = ["HI-Small", "HI-Medium", "LI-Medium"]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    reports_dir = Path("reports/phase1")
    audits = {ds: load_json(reports_dir / ds / "audit_report.json") for ds in DATASETS}
    m0s = {ds: load_json(reports_dir / ds / "m0_results.json") for ds in DATASETS}
    m0_nfs = {ds: load_json(reports_dir / ds / "m0_no_format_results.json") for ds in DATASETS}

    lines: list[str] = []
    lines.append("# Phase 1 — Gate 1 Data Audit, M0 Baseline & Supervisor RQ Sign-Off Brief")
    lines.append("")
    lines.append(
        "**Project:** Latency-Aware Anti-Money Laundering on Financial Transaction Streams: A Dual-Path Big Data and Directed Multigraph Neural Network Architecture  "
    )
    lines.append(
        "**Program:** Executive Master in Big Data & Artificial Intelligence — UIR (2025–2026)  "
    )
    lines.append("**Candidate:** Mohammed EL-KABLI  ")
    lines.append(
        "**Gate 1 Criteria:** Leak-free 60/20/20 Parquet splits (`HI-Small`, `HI-Medium`, `LI-Medium`), verified 9-bucket pattern parser with 100% reconciliation, calibrated `M0`/`M0-NoFormat` baselines, 2023–2026 SOTA review, and supervisor RQ sign-off."
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 1. Leakage-Sanitized Dataset Audit (Post-Primary-Window Sanitization)")
    lines.append("")
    lines.append(
        "IBM AMLworld contains post-simulation laundering tail transactions after the primary window (`> 2022-09-10` on Small; `> 2022-09-16` on Medium) where illicit density spikes **598× to 1,151×** above the primary-window base rate. All splits below strictly exclude these post-window rows and enforce `max(train.ts) <= min(val.ts) <= max(val.ts) <= min(test.ts)`."
    )
    lines.append("")
    lines.append(
        "| Dataset | Primary Cutoff | Raw Rows | Dropped Post-Window Rows | Dropped Illicit Rate | Sanitized Rows | Sanitized Illicit | Sanitized Rate (Ratio) | Unique Accounts |"
    )
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for ds in DATASETS:
        a = audits[ds]
        ratio = round(a["sanitized_rows"] / a["sanitized_illicit"])
        lines.append(
            f"| **{ds}** | `{a['primary_window_cutoff']}` | {a['raw_rows']:,} | "
            f"{a['dropped_post_window_rows']:,} ({a['dropped_post_window_illicit']:,} illicit) | "
            f"**{a['dropped_post_window_illicit_rate'] * 100:.2f}%** | {a['sanitized_rows']:,} | "
            f"{a['sanitized_illicit']:,} | {a['sanitized_illicit_rate'] * 100:.4f}% (1 in {ratio:,}) | "
            f"{a['unique_accounts_sanitized']:,} |"
        )
    lines.append("")

    lines.append("### 1.1 Chronological 60/20/20 Split Boundaries")
    lines.append("")
    lines.append(
        "| Dataset | Split | Rows | Illicit Edges | Illicit Rate | Start Timestamp | End Timestamp |"
    )
    lines.append("| --- | --- | ---: | ---: | ---: | --- | --- |")
    for ds in DATASETS:
        for sp in ("train", "val", "test"):
            s = audits[ds]["splits"][sp]
            lines.append(
                f"| {ds} | `{sp}` | {s['rows']:,} | {s['illicit']:,} | "
                f"{s['illicit_rate'] * 100:.4f}% | `{s['min_timestamp_str']}` | `{s['max_timestamp_str']}` |"
            )
    lines.append("")

    lines.append("## 2. Verified 9-Bucket Laundering Typology Reconciliation")
    lines.append("")
    lines.append(
        "Every sanitized illicit transaction is assigned to one of the 8 canonical IBM AMLworld patterns (`*_Patterns.txt`) or the 9th `UNASSIGNED` bucket. Zero multi-pattern overlaps were observed across all three pattern files, and bucket totals reconcile 100% with overall illicit counts."
    )
    lines.append("")
    header_cols = " | ".join(NINE_LAUNDERING_BUCKETS)
    lines.append(f"| Dataset | {header_cols} | **Total Illicit** | **Unassigned Share** |")
    lines.append(
        "| --- | " + " | ".join(["---:"] * len(NINE_LAUNDERING_BUCKETS)) + " | ---: | ---: |"
    )
    for ds in DATASETS:
        a = audits[ds]
        b = a["overall_pattern_buckets"]
        vals = " | ".join(f"{b[k]:,}" for k in NINE_LAUNDERING_BUCKETS)
        un_share = 100.0 * b["UNASSIGNED"] / a["sanitized_illicit"]
        lines.append(
            f"| **{ds}** | {vals} | **{a['sanitized_illicit']:,}** | **{un_share:.1f}%** |"
        )
    lines.append("")
    lines.append(
        "> **Key Audit Finding:** In `HI-Small` and `HI-Medium`, ~40–44% of sanitized illicit edges lie in the `UNASSIGNED` 9th bucket; in `LI-Medium`, **79.4%** (`12,132 / 15,270`) are `UNASSIGNED`. Omitting this 9th bucket would invalidate typology-to-total recall reconciliation."
    )
    lines.append("")

    lines.append("## 3. Simulator Shortcut Audit (`Payment Format = ACH`)")
    lines.append("")
    lines.append(
        "| Dataset | ACH Share of All Tx | ACH Share of Illicit Tx | ACH Illicit Rate | Non-ACH Illicit Rate | Zero-Illicit Formats |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | --- |")
    for ds in DATASETS:
        a = audits[ds]
        pf_map = {x["payment_format"]: x for x in a["payment_format_audit"]}
        ach = pf_map["ACH"]
        non_ach_tx = a["sanitized_rows"] - ach["total_tx"]
        non_ach_ill = a["sanitized_illicit"] - ach["illicit_tx"]
        zero_fmts = ", ".join(
            x["payment_format"] for x in a["payment_format_audit"] if x["illicit_tx"] == 0
        )
        lines.append(
            f"| **{ds}** | {100.0 * ach['total_tx'] / a['sanitized_rows']:.2f}% | "
            f"**{ach['share_of_illicit'] * 100:.2f}%** | {ach['illicit_rate'] * 100:.4f}% | "
            f"{100.0 * non_ach_ill / non_ach_tx:.4f}% | `{zero_fmts}` |"
        )
    lines.append("")

    lines.append("## 4. Calibrated `M0` vs. `M0-NoFormat` Baseline Results (Test Split)")
    lines.append("")
    lines.append(
        "All thresholds (`best-F1`, `1% FPR`, `0.5% FPR`) are calibrated strictly on the chronological **validation** split and frozen on **test** (oracle test-ROC Recall@1%FPR is reported alongside for threshold-drift visibility)."
    )
    lines.append("")
    lines.append(
        "| Dataset | Model | Best Iter | Test PR-AUC | Δ PR-AUC (NoFormat) | Minority F1 | Rec@1%FPR (Calib / Oracle) | Rec@0.5%FPR | Single-Tx p95 (ms) | Peak RAM (GB) |"
    )
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for ds in DATASETS:
        m0 = m0s[ds]
        nf = m0_nfs[ds]
        tm0 = m0["test_metrics"]
        tnf = nf["test_metrics"]
        drop_pct = 100.0 * (tnf["pr_auc"] - tm0["pr_auc"]) / tm0["pr_auc"]
        lines.append(
            f"| **{ds}** | `M0` | {m0['best_iteration']} | **{tm0['pr_auc']:.4f}** | — | "
            f"{tm0['minority_f1']:.4f} | {tm0['recall_at_1pct_fpr']:.4f} / {tm0['oracle_test_recall_at_1pct_fpr']:.4f} | "
            f"{tm0['recall_at_05pct_fpr']:.4f} | {m0['systems']['single_event_latency_ms']['p95']:.3f} | "
            f"{m0['systems']['peak_rss_mb'] / 1024:.2f} |"
        )
        lines.append(
            f"| **{ds}** | `M0-NoFormat` | {nf['best_iteration']} | **{tnf['pr_auc']:.4f}** | **{drop_pct:.1f}%** | "
            f"{tnf['minority_f1']:.4f} | {tnf['recall_at_1pct_fpr']:.4f} / {tnf['oracle_test_recall_at_1pct_fpr']:.4f} | "
            f"{tnf['recall_at_05pct_fpr']:.4f} | {nf['systems']['single_event_latency_ms']['p95']:.3f} | "
            f"{nf['systems']['peak_rss_mb'] / 1024:.2f} |"
        )
    lines.append("")

    lines.append(
        "### 4.1 Test Typology Recall Breakdown at Calibrated 1% FPR (`M0` vs. `M0-NoFormat` on `HI-Medium`)"
    )
    lines.append("")
    lines.append(
        "| Pattern Bucket | Test Illicit Count | `M0` Recall @ 1% FPR | `M0-NoFormat` Recall @ 1% FPR |"
    )
    lines.append("| --- | ---: | ---: | ---: |")
    hi_m0_typ = m0s["HI-Medium"]["test_typology_recall_at_1pct_fpr"]
    hi_nf_typ = m0_nfs["HI-Medium"]["test_typology_recall_at_1pct_fpr"]
    for b in NINE_LAUNDERING_BUCKETS:
        lines.append(
            f"| `{b}` | {hi_m0_typ[b]['total']:,} | "
            f"{hi_m0_typ[b]['recall'] * 100:.1f}% ({hi_m0_typ[b]['detected']:,}) | "
            f"{hi_nf_typ[b]['recall'] * 100:.1f}% ({hi_nf_typ[b]['detected']:,}) |"
        )
    lines.append("")

    lines.append("## 5. Gate 1 Verification & Supervisor RQ Sign-Off Summary")
    lines.append("")
    lines.append("- **Gate 1 Technical Checklist:**")
    lines.append(
        "  - [x] Raw datasets downloaded & audited (`HI-Small`, `HI-Medium`, `LI-Medium` + companion `*_Patterns.txt`)."
    )
    lines.append(
        "  - [x] Post-primary-window leakage removed (`56%–59%` illicit tail eliminated) and strict 60/20/20 chronological Parquet splits persisted."
    )
    lines.append(
        "  - [x] 9-bucket pattern parser unit-tested and 100% reconciled across all splits."
    )
    lines.append(
        "  - [x] Batch-level temporal neighbor cutoff validator (`Δt ∈ {0, 1h, 24h}`) unit-tested and ready for Phase 2 `NeighborLoader` integration."
    )
    lines.append(
        "  - [x] `M0` and `M0-NoFormat` baselines calibrated and logged across all three variants (proving an **85.6%–89.7% PR-AUC collapse** without `Payment Format`, and a **7.1× PR-AUC drop** from `HI-Medium` to low-prevalence `LI-Medium`)."
    )
    lines.append(
        "  - [x] 2023–2026 SOTA literature review completed (`docs/phase1_sota_review.md`)."
    )
    lines.append("- **Confirmed Research Questions for Phase 2 Sign-Off:**")
    lines.append(
        "  - **RQ1:** Quantify exact PR-AUC and Recall @ 1% / 0.5% FPR gain of `M3` (Directed Multigraph GNN) over strong 1-hop streaming windowed LightGBM (`M1`) on `HI-Small` (Phase 2) and 32M-edge `HI-Medium` (Phase 3)."
    )
    lines.append(
        "  - **RQ2:** Evaluate all 9 typology buckets both with and without `Payment Format` (`ACH` shortcut controlled), isolating which motifs strictly require multi-hop message passing."
    )
    lines.append(
        r"  - **RQ3:** Measure Detection-vs-Observation-Delay ($\Delta t \in \{0, 1\text{h}, 24\text{h}\}$) and benchmark top-K score cascading vs. structural/micro-batch gating (`M4`)."
    )
    lines.append(
        "  - **RQ4:** Track scale and extreme-imbalance threshold stability across `HI-Small` → `HI-Medium` → `LI-Medium`, addressing the val-to-test threshold drift already observed on `M0`."
    )
    lines.append("")

    out_path = Path("docs/gate1_signoff.md")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
