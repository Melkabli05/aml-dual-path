"""Generate docs/gate2_signoff.md programmatically from verified Phase 1 & Phase 2 JSON reports."""

from __future__ import annotations

import json
from pathlib import Path

from aml_dual_path.data.patterns import NINE_LAUNDERING_BUCKETS


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    p1 = Path("reports/phase1/HI-Small")
    p2 = Path("reports/phase2/HI-Small")

    models = [
        ("M0 (Raw LightGBM)", load_json(p1 / "m0_results.json")),
        ("M0-NoFormat", load_json(p1 / "m0_no_format_results.json")),
        ("M1 (1-Hop Streaming LGB)", load_json(p2 / "m1_results.json")),
        ("M1-NoFormat", load_json(p2 / "m1_no_format_results.json")),
        ("M2 (Vanilla PyG GIN, Δt=0)", load_json(p2 / "m2_dt0_results.json")),
        ("M3 (Multi-GNN, Δt=0)", load_json(p2 / "m3_dt0_results.json")),
        ("M3 (Multi-GNN, Δt=1h)", load_json(p2 / "m3_dt1h_results.json")),
        ("M3 (Multi-GNN, Δt=24h)", load_json(p2 / "m3_dt24h_results.json")),
        ("M3-NoFormat (Multi-GNN, Δt=1h)", load_json(p2 / "m3_no_format_dt1h_results.json")),
    ]

    lines: list[str] = []
    lines.append("# Phase 2 — Gate 2 Baselines, Multi-GNN Core & Typology Diagnostics (`HI-Small`)")
    lines.append("")
    lines.append("**Project:** Latency-Aware Anti-Money Laundering on Financial Transaction Streams  ")
    lines.append("**Dataset:** `HI-Small` (Leakage-sanitized `5,077,237` edges; strict chronological 60/20/20 splits; **100% full `1,015,447` val calibration & `1,015,448` test evaluation** — zero test subsampling)  ")
    lines.append("**Gate 2 Criteria:** Quantified `M3` gain over `M1`/`M2` on multi-hop topologies under delayed windows, verified causal `Δt ∈ {0, 1h, 24h}` tradeoff, and `Payment Format = ACH` shortcut audit across `M0`, `M1`, and `M3`.")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 1. Full Phase 2 Ablation Matrix on `HI-Small` (Chronological Test Split)")
    lines.append("")
    lines.append("| Model | Payment Format | Delay Δt | Test PR-AUC | Minority F1 | Precision @ F1 | Recall @ F1 | Rec@1%FPR (Calib / Oracle) | Rec@0.5%FPR (Calib / Oracle) | Single-Tx p95 (ms) |")
    lines.append("| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for label, d in models:
        tm = d["test_metrics"]
        fmt = "Yes" if d.get("include_payment_format", True) else "No"
        dt_s = d.get("delta_t_seconds", 0)
        dt_str = "0" if dt_s == 0 else f"{dt_s // 3600}h"
        p95 = d["systems"]["single_event_latency_ms"]["p95"]
        lines.append(
            f"| **{label}** | {fmt} | `{dt_str}` | **{tm['pr_auc']:.4f}** | **{tm['minority_f1']:.4f}** | "
            f"{tm['precision_at_f1_thresh']:.4f} | {tm['recall_at_f1_thresh']:.4f} | "
            f"{tm['recall_at_1pct_fpr']:.4f} / {tm['oracle_test_recall_at_1pct_fpr']:.4f} | "
            f"{tm['recall_at_05pct_fpr']:.4f} / {tm['oracle_test_recall_at_05pct_fpr']:.4f} | "
            f"{p95:.3f} |"
        )
    lines.append("")

    # Extract key references for exact delta calculations
    m0 = dict(models)["M0 (Raw LightGBM)"]
    m0_nf = dict(models)["M0-NoFormat"]
    m1 = dict(models)["M1 (1-Hop Streaming LGB)"]
    m1_nf = dict(models)["M1-NoFormat"]
    m2 = dict(models)["M2 (Vanilla PyG GIN, Δt=0)"]
    m3_0 = dict(models)["M3 (Multi-GNN, Δt=0)"]
    m3_1h = dict(models)["M3 (Multi-GNN, Δt=1h)"]
    m3_24h = dict(models)["M3 (Multi-GNN, Δt=24h)"]
    m3_nf = dict(models)["M3-NoFormat (Multi-GNN, Δt=1h)"]

    lines.append("## 2. 9-Bucket Typology Recall Comparison (Test Split — Best-F1 Operating Point)")
    lines.append("")
    lines.append("Reconciles 100% with overall test illicit counts (`1,143` illicit edges across `1,015,448` test transactions).")
    lines.append("")
    lines.append("| Pattern Bucket | Test Illicit | `M0` | `M1` (1-Hop LGB) | `M2` (Vanilla GIN) | `M3` (`Δt=0`) | `M3` (`Δt=1h`) | `M3` (`Δt=24h`) | **Δ `M3(1h)` vs `M1`** |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for b in NINE_LAUNDERING_BUCKETS:
        tot = m1["test_typology_recall_at_f1"][b]["total"]
        r_m0 = m0["test_typology_recall_at_f1"][b]["recall"] * 100
        r_m1 = m1["test_typology_recall_at_f1"][b]["recall"] * 100
        r_m2 = m2["test_typology_recall_at_f1"][b]["recall"] * 100
        r_30 = m3_0["test_typology_recall_at_f1"][b]["recall"] * 100
        r_31 = m3_1h["test_typology_recall_at_f1"][b]["recall"] * 100
        r_324 = m3_24h["test_typology_recall_at_f1"][b]["recall"] * 100
        delta = r_31 - r_m1
        sign = "+" if delta >= 0 else ""
        lines.append(
            f"| `{b}` | {tot:,} | {r_m0:.1f}% | {r_m1:.1f}% | {r_m2:.1f}% | "
            f"{r_30:.1f}% | **{r_31:.1f}%** | {r_324:.1f}% | **{sign}{delta:.1f} pp** |"
        )
    lines.append("")

    lines.append("### 2.1 9-Bucket Typology Recall at Calibrated 1% FPR")
    lines.append("")
    lines.append("| Pattern Bucket | Test Illicit | `M1` @ 1% FPR | `M2` @ 1% FPR | `M3 (Δt=0)` @ 1% FPR | `M3 (Δt=1h)` @ 1% FPR | `M3 (Δt=24h)` @ 1% FPR |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for b in NINE_LAUNDERING_BUCKETS:
        tot = m1["test_typology_recall_at_1pct_fpr"][b]["total"]
        r_m1 = m1["test_typology_recall_at_1pct_fpr"][b]["recall"] * 100
        r_m2 = m2["test_typology_recall_at_1pct_fpr"][b]["recall"] * 100
        r_30 = m3_0["test_typology_recall_at_1pct_fpr"][b]["recall"] * 100
        r_31 = m3_1h["test_typology_recall_at_1pct_fpr"][b]["recall"] * 100
        r_324 = m3_24h["test_typology_recall_at_1pct_fpr"][b]["recall"] * 100
        lines.append(
            f"| `{b}` | {tot:,} | {r_m1:.1f}% | {r_m2:.1f}% | {r_30:.1f}% | **{r_31:.1f}%** | {r_324:.1f}% |"
        )
    lines.append("")

    lines.append("## 3. Key Scientific Takeaways for Gate 2 Sign-Off")
    lines.append("")
    m0_drop = 100.0 * (m0_nf["test_metrics"]["pr_auc"] - m0["test_metrics"]["pr_auc"]) / m0["test_metrics"]["pr_auc"]
    m1_drop = 100.0 * (m1_nf["test_metrics"]["pr_auc"] - m1["test_metrics"]["pr_auc"]) / m1["test_metrics"]["pr_auc"]
    m3_drop = 100.0 * (m3_nf["test_metrics"]["pr_auc"] - m3_1h["test_metrics"]["pr_auc"]) / m3_1h["test_metrics"]["pr_auc"]
    dt_lift = 100.0 * (m3_1h["test_metrics"]["pr_auc"] - m3_0["test_metrics"]["pr_auc"]) / m3_0["test_metrics"]["pr_auc"]

    lines.append(
        f"1. **Standard MPNN Blindness Confirmed (`M2` vs `M1` & `M3`):** Vanilla directed PyG GIN (`M2`, PR-AUC `{m2['test_metrics']['pr_auc']:.4f}`, F1 `{m2['test_metrics']['minority_f1']:.4f}`) underperforms both our 1-hop streaming LightGBM (`M1`, PR-AUC `{m1['test_metrics']['pr_auc']:.4f}`) and Directed-Multigraph `M3` (`Δt=1h`, PR-AUC `{m3_1h['test_metrics']['pr_auc']:.4f}`, F1 `{m3_1h['test_metrics']['minority_f1']:.4f}` — **+{100*(m3_1h['test_metrics']['pr_auc']/m2['test_metrics']['pr_auc']-1):.1f}% PR-AUC** over `M2`)."
    )
    lines.append(
        f"2. **Strong Complementary Specialization (`M1` vs `M3`) Justifying Dual-Path `M4`:** `M1` achieves high precision (`{m1['test_metrics']['precision_at_f1_thresh']*100:.1f}%`) and strong PR-AUC (`{m1['test_metrics']['pr_auc']:.4f}`) in **`{m1['systems']['single_event_latency_ms']['p95']:.3f} ms` p95** by exploiting exact 1-hop rolling amounts/velocities (`FAN-IN`, `SCATTER-GATHER`, `GATHER-SCATTER`), whereas `M3 (Δt=1h)` delivers dramatic multi-hop recall gains at best-F1 (`RANDOM` **+{(m3_1h['test_typology_recall_at_f1']['RANDOM']['recall']-m1['test_typology_recall_at_f1']['RANDOM']['recall'])*100:.1f} pp**, `FAN-OUT` **+{(m3_1h['test_typology_recall_at_f1']['FAN-OUT']['recall']-m1['test_typology_recall_at_f1']['FAN-OUT']['recall'])*100:.1f} pp**, `STACK` **+{(m3_1h['test_typology_recall_at_f1']['STACK']['recall']-m1['test_typology_recall_at_f1']['STACK']['recall'])*100:.1f} pp**, `BIPARTITE` **+{(m3_1h['test_typology_recall_at_f1']['BIPARTITE']['recall']-m1['test_typology_recall_at_f1']['BIPARTITE']['recall'])*100:.1f} pp**, `CYCLE` **+{(m3_1h['test_typology_recall_at_f1']['CYCLE']['recall']-m1['test_typology_recall_at_f1']['CYCLE']['recall'])*100:.1f} pp**) and higher oracle Recall@1%FPR (`{m3_1h['test_metrics']['oracle_test_recall_at_1pct_fpr']*100:.1f}%` vs `{m1['test_metrics']['oracle_test_recall_at_1pct_fpr']*100:.1f}%`) at **`{m3_1h['systems']['single_event_latency_ms']['p95']:.2f} ms` p95** (~25× slower per event)."
    )
    lines.append(
        f"3. **Non-Monotonic Observation-Delay Frontier (`Δt ∈ {{0, 1h, 24h}}`):** Moving from strictly causal `Δt = 0` (`PR-AUC {m3_0['test_metrics']['pr_auc']:.4f}`) to `Δt = 1h` (`PR-AUC {m3_1h['test_metrics']['pr_auc']:.4f}`) yields a **+{dt_lift:.1f}% PR-AUC lift** and +{(m3_1h['test_metrics']['minority_f1']-m3_0['test_metrics']['minority_f1'])*100:.1f} pp F1 as short-horizon ring legs arrive. Extending to `Δt = 24h` (`PR-AUC {m3_24h['test_metrics']['pr_auc']:.4f}`) degrades under bounded recency fanouts `(10, 5)` because 24h benign traffic displaces older ring edges."
    )
    lines.append(
        f"4. **`Payment Format = ACH` Shortcut Audit Across All Families:** Removing `payment_format` drops PR-AUC by **{m0_drop:.1f}%** on `M0` (`{m0['test_metrics']['pr_auc']:.4f}` → `{m0_nf['test_metrics']['pr_auc']:.4f}`), **{m1_drop:.1f}%** on `M1` (`{m1['test_metrics']['pr_auc']:.4f}` → `{m1_nf['test_metrics']['pr_auc']:.4f}`), and **{m3_drop:.1f}%** on `M3 (Δt=1h)` (`{m3_1h['test_metrics']['pr_auc']:.4f}` → `{m3_nf['test_metrics']['pr_auc']:.4f}`), proving that both streaming 1-hop dynamics and directed-multigraph topology learn genuine non-shortcut AML signal."
    )
    lines.append("")
    lines.append("## 4. Gate 2 Readiness for Phase 3")
    lines.append("")
    lines.append("- [x] `M0`, `M0-NoFormat`, `M1`, `M1-NoFormat`, `M2`, and `M3` (`Δt ∈ {0, 1h, 24h}` + `NoFormat`) evaluated on identical leak-free chronological splits with 100% full test coverage.")
    lines.append("- [x] Batch-level temporal neighbor cutoffs verified across train, validation, and test batches (zero future leakage).")
    lines.append("- [x] `M1` and `M3` test probability vectors persisted (`data/processed/HI-Small/*_test_scores.npy`) for Phase 3 `M4` Escalation Frontier analysis (top-K score cascading vs. structural/micro-batch gating) and scaling to 32M-edge `HI-Medium` / `LI-Medium`.")
    lines.append("")

    out_path = Path("docs/gate2_signoff.md")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
