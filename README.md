# Latency-Aware Anti-Money Laundering on Financial Transaction Streams

**Dual-Path Big Data and Directed Multigraph Neural Network Architecture**  
*Executive Master in Big Data & Artificial Intelligence — Université Internationale de Rabat (UIR), 2025–2026*  
*Candidate: Mohammed EL-KABLI*

---

## Repository Structure

```text
aml-dual-path/
├── src/aml_dual_path/
│   ├── data/
│   │   ├── patterns.py          # 9-bucket IBM AMLworld *_Patterns.txt parser & reconciler
│   │   └── splits.py            # Out-of-core DuckDB leakage sanitization & 60/20/20 Parquet splits
│   ├── features/
│   │   ├── streaming_1hop.py    # Strictly causal 1-hop sliding windows (1h, 6h, 24h, 7d)
│   │   └── _streaming_1hop_core.cpp  # O(N) C++17 stateful sliding-window core
│   ├── graph/
│   │   ├── multigraph.py        # Temporal directed multigraph CSR & causal bidirectional ports
│   │   ├── sampler.py           # Leak-free temporal k-hop sampler with Ego-IDs & Δt cutoffs
│   │   └── _temporal_sampler_core.cpp # C++17 CSR temporal k-hop sampler
│   ├── eval/
│   │   └── metrics.py           # PR-AUC, Minority F1, Recall @ 1%/0.5% FPR, 9-bucket recall
│   └── models/
│       ├── m0_baseline.py       # M0 (raw tabular LightGBM) & M0-NoFormat (ACH shortcut audit)
│       ├── m1_fast_path.py      # M1 (1-hop windowed LightGBM) & M1-NoFormat
│       ├── gnn_models.py        # M2 (VanillaGIN) & M3 (DirectedMultiGNN: RevMP + Ports + Ego-IDs)
│       └── gnn_trainer.py       # Bayes prior-shift calibrated GNN training & full-split eval
├── scripts/
│   ├── run_phase1.py            # End-to-end Phase 1 data audit, split, and M0 runner
│   ├── run_phase2_m1.py         # Phase 2 M1 & M1-NoFormat Fast-Path runner
│   ├── run_phase2_gnn.py        # Phase 2 M2 & M3 GNN runner across Δt ∈ {0, 1h, 24h}
│   ├── generate_gate1_report.py # Programmatic Gate 1 report generator
│   └── generate_gate2_report.py # Programmatic Gate 2 report generator
├── tests/                       # 17 unit & invariant tests (causality, ports, Δt cutoffs, calibration)
├── docs/
│   ├── phase1_sota_review.md    # 2023–2026 SOTA literature review mapped to RQ1–RQ4
│   ├── gate1_signoff.md         # Gate 1 empirical audit & supervisor RQ sign-off brief
│   └── gate2_signoff.md         # Gate 2 ablation matrix, Δt curve & 9-bucket typology diagnostics
└── reports/                     # Reproducible JSON audit & baseline metric artifacts
```

## Quick Start

```bash
# Install environment
uv sync

# Run full unit & invariant test suite
uv run pytest

# Phase 1: Splits, 9-bucket reconciliation, and M0/M0-NoFormat baselines
uv run python scripts/run_phase1.py --datasets HI-Small HI-Medium LI-Medium

# Phase 2: M1 Fast Path, M2 Vanilla GIN, and M3 Directed-Multigraph GNN on HI-Small
uv run python scripts/run_phase2_m1.py --dataset HI-Small
uv run python scripts/run_phase2_gnn.py --dataset HI-Small --model M2 --delta-t-seconds 0
uv run python scripts/run_phase2_gnn.py --dataset HI-Small --model M3 --delta-t-seconds 3600
```

## Non-Negotiable Phase 1 Safeguards Implemented

1. **Post-Primary-Window Leakage Sanitization:** Filters out post-simulation laundering tail edges (`> 2022-09-10 23:59:59` on `HI-Small`; `> 2022-09-16 23:59:59` on `HI-Medium`/`LI-Medium`).
2. **Duplicate Header & Bank-ID Integrity:** Resolves the duplicate `Account` column in IBM AMLworld CSVs and preserves leading-zero bank codes (`"001"`, `"010"`) as strings for exact pattern matching.
3. **Strict Chronological 60/20/20 Splits & Temporal Cutoff Validator:** Enforces `max(train.ts) <= min(val.ts) <= max(val.ts) <= min(test.ts)` and provides unit-tested batch-level temporal neighbor cutoff verification (`nb_ts <= t + Δt`).
4. **9-Bucket Typology Reconciliation:** Maps all 8 canonical patterns (`FAN-IN`, `FAN-OUT`, `CYCLE`, `SCATTER-GATHER`, `GATHER-SCATTER`, `RANDOM`, `BIPARTITE`, `STACK`) plus a 9th `UNASSIGNED` bucket so pattern recall reconciles 100% with total illicit recall.
5. **Simulator Shortcut Audit (`M0` vs. `M0-NoFormat`):** Quantifies the `Payment Format = ACH` dependency before introducing streaming 1-hop (`M1`) or graph (`M2`/`M3`) models in Phase 2.
