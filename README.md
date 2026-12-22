# Latency-Aware Anti-Money Laundering on Financial Transaction Streams

**Dual-Path Big Data and Directed Multigraph Neural Network Architecture**  
*Executive Master in Big Data & Artificial Intelligence — Université Internationale de Rabat (UIR), 2025–2026*  
*Candidate: Mohammed EL-KABLI*

---

## Architecture

### Module map

| Package | Responsibility | Key modules |
|---|---|---|
| `data` | Leakage sanitization, chronological 60/20/20 splits, 9-bucket typology | `splits.py`, `patterns.py` |
| `features` | Strictly causal 1-hop sliding-window features (O(N), C++17 core) | `streaming_1hop.py` |
| `graph` | Temporal multigraph: ports → CSR → in-memory/mmap stores → Δt-safe sampler | `ports.py`, `multigraph.py`, `mmap_store.py`, `sampler.py` |
| `models` | M0/M1 LightGBM (`lightgbm_common.py` shared), M2/M3 GNNs, M4 escalation fusion | `m0_baseline.py`, `m1_fast_path.py`, `gnn_models.py`, `gnn_trainer.py`, `m4_escalation.py` |
| `eval` | PR-AUC, minority F1, Recall@1%/0.5% FPR, typology recall | `metrics.py` |
| `utils` | Provenance (hardware/seed/runtime), seeding, structured logging | `provenance.py`, `seeding.py`, `logging_utils.py` |

`scripts/` are thin experiment drivers (one per phase); all reusable logic lives in the package.
Phase 4 serving code will live in `aml_dual_path/serving/`.

### Data flow

```mermaid
flowchart LR
    RAW[Raw IBM AMLworld CSV] --> SAN[data.splits: sanitize + 60/20/20 chronological]
    SAN --> PAT[data.patterns: 9-bucket typology]
    SAN --> F1[features.streaming_1hop: causal windows]
    SAN --> G[graph: ports + time-sorted CSR]
    F1 --> M01[models: M0 / M1 LightGBM]
    G --> S[graph.sampler: Δt-safe k-hop]
    S --> M23[models: M2 GIN / M3 Multi-GNN]
    M01 --> M4[models.m4_escalation: top-K fusion]
    M23 --> M4
    M01 --> EV[eval.metrics + reports/*.json]
    M23 --> EV
    M4 --> EV
```

Conventions, commands and how to add a model: see [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md).
Profiling record: [docs/profiling.md](docs/profiling.md).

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
