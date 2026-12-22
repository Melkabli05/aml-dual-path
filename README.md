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
│   ├── eval/
│   │   └── metrics.py           # PR-AUC, Minority F1, Recall @ 1%/0.5% FPR, 9-bucket recall
│   └── models/
│       └── m0_baseline.py       # M0 (raw tabular LightGBM) & M0-NoFormat (ACH shortcut audit)
├── scripts/
│   └── run_phase1.py            # End-to-end Phase 1 data audit, split, and M0 runner
├── tests/
│   ├── test_patterns.py         # Pattern parser & reconciliation invariants
│   ├── test_splits.py           # Leakage sanitization, chronology, and Δt neighbor cutoff tests
│   └── test_metrics_and_m0.py   # Metrics reconciliation & M0/M0-NoFormat calibration tests
├── docs/
│   ├── phase1_sota_review.md    # 2023–2026 SOTA literature review mapped to RQ1–RQ4
│   └── gate1_signoff.md         # Gate 1 empirical audit & supervisor RQ sign-off brief
└── reports/phase1/              # Reproducible JSON audit & baseline metric artifacts
```

## Quick Start

```bash
# Install environment
uv sync

# Run unit & invariant test suite
uv run pytest

# Reproduce Phase 1 splits, 9-bucket reconciliation, and M0/M0-NoFormat baselines
uv run python scripts/run_phase1.py --datasets HI-Small HI-Medium LI-Medium
```

## Non-Negotiable Phase 1 Safeguards Implemented

1. **Post-Primary-Window Leakage Sanitization:** Filters out post-simulation laundering tail edges (`> 2022-09-10 23:59:59` on `HI-Small`; `> 2022-09-16 23:59:59` on `HI-Medium`/`LI-Medium`).
2. **Duplicate Header & Bank-ID Integrity:** Resolves the duplicate `Account` column in IBM AMLworld CSVs and preserves leading-zero bank codes (`"001"`, `"010"`) as strings for exact pattern matching.
3. **Strict Chronological 60/20/20 Splits & Temporal Cutoff Validator:** Enforces `max(train.ts) <= min(val.ts) <= max(val.ts) <= min(test.ts)` and provides unit-tested batch-level temporal neighbor cutoff verification (`nb_ts <= t + Δt`).
4. **9-Bucket Typology Reconciliation:** Maps all 8 canonical patterns (`FAN-IN`, `FAN-OUT`, `CYCLE`, `SCATTER-GATHER`, `GATHER-SCATTER`, `RANDOM`, `BIPARTITE`, `STACK`) plus a 9th `UNASSIGNED` bucket so pattern recall reconciles 100% with total illicit recall.
5. **Simulator Shortcut Audit (`M0` vs. `M0-NoFormat`):** Quantifies the `Payment Format = ACH` dependency before introducing streaming 1-hop (`M1`) or graph (`M2`/`M3`) models in Phase 2.
