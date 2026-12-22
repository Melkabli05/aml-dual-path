# Phase 1 — Gate 1 Data Audit, M0 Baseline & Supervisor RQ Sign-Off Brief

**Project:** Latency-Aware Anti-Money Laundering on Financial Transaction Streams: A Dual-Path Big Data and Directed Multigraph Neural Network Architecture  
**Program:** Executive Master in Big Data & Artificial Intelligence — UIR (2025–2026)  
**Candidate:** Mohammed EL-KABLI  
**Gate 1 Criteria:** Leak-free 60/20/20 Parquet splits (`HI-Small`, `HI-Medium`, `LI-Medium`), verified 9-bucket pattern parser with 100% reconciliation, calibrated `M0`/`M0-NoFormat` baselines, 2023–2026 SOTA review, and supervisor RQ sign-off.

---

## 1. Leakage-Sanitized Dataset Audit (Post-Primary-Window Sanitization)

IBM AMLworld contains post-simulation laundering tail transactions after the primary window (`> 2022-09-10` on Small; `> 2022-09-16` on Medium) where illicit density spikes **598× to 1,151×** above the primary-window base rate. All splits below strictly exclude these post-window rows and enforce `max(train.ts) <= min(val.ts) <= max(val.ts) <= min(test.ts)`.

| Dataset | Primary Cutoff | Raw Rows | Dropped Post-Window Rows | Dropped Illicit Rate | Sanitized Rows | Sanitized Illicit | Sanitized Rate (Ratio) | Unique Accounts |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **HI-Small** | `2022-09-10 23:59:59` | 5,078,345 | 1,108 (655 illicit) | **59.12%** | 5,077,237 | 4,522 | 0.0891% (1 in 1,123) | 515,078 |
| **HI-Medium** | `2022-09-16 23:59:59` | 31,898,238 | 6,987 (4,084 illicit) | **58.45%** | 31,891,251 | 31,146 | 0.0977% (1 in 1,024) | 2,076,983 |
| **LI-Medium** | `2022-09-16 23:59:59` | 31,251,483 | 1,370 (771 illicit) | **56.28%** | 31,250,113 | 15,270 | 0.0489% (1 in 2,047) | 2,032,083 |

### 1.1 Chronological 60/20/20 Split Boundaries

| Dataset | Split | Rows | Illicit Edges | Illicit Rate | Start Timestamp | End Timestamp |
| --- | --- | ---: | ---: | ---: | --- | --- |
| HI-Small | `train` | 3,046,342 | 2,296 | 0.0754% | `2022/09/01 00:00` | `2022/09/06 13:34` |
| HI-Small | `val` | 1,015,447 | 1,083 | 0.1067% | `2022/09/06 13:34` | `2022/09/08 16:09` |
| HI-Small | `test` | 1,015,448 | 1,143 | 0.1126% | `2022/09/08 16:09` | `2022/09/10 23:59` |
| HI-Medium | `train` | 19,134,750 | 15,531 | 0.0812% | `2022/09/01 00:00` | `2022/09/09 20:41` |
| HI-Medium | `val` | 6,378,250 | 9,056 | 0.1420% | `2022/09/09 20:41` | `2022/09/14 05:42` |
| HI-Medium | `test` | 6,378,251 | 6,559 | 0.1028% | `2022/09/14 05:42` | `2022/09/16 23:59` |
| LI-Medium | `train` | 18,750,067 | 8,137 | 0.0434% | `2022/09/01 00:00` | `2022/09/09 20:38` |
| LI-Medium | `val` | 6,250,023 | 4,120 | 0.0659% | `2022/09/09 20:38` | `2022/09/14 05:38` |
| LI-Medium | `test` | 6,250,023 | 3,013 | 0.0482% | `2022/09/14 05:38` | `2022/09/16 23:59` |

## 2. Verified 9-Bucket Laundering Typology Reconciliation

Every sanitized illicit transaction is assigned to one of the 8 canonical IBM AMLworld patterns (`*_Patterns.txt`) or the 9th `UNASSIGNED` bucket. Zero multi-pattern overlaps were observed across all three pattern files, and bucket totals reconcile 100% with overall illicit counts.

| Dataset | FAN-IN | FAN-OUT | CYCLE | SCATTER-GATHER | GATHER-SCATTER | RANDOM | BIPARTITE | STACK | UNASSIGNED | **Total Illicit** | **Unassigned Share** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **HI-Small** | 252 | 276 | 243 | 497 | 462 | 150 | 241 | 433 | 1,968 | **4,522** | **43.5%** |
| **HI-Medium** | 1,940 | 1,829 | 1,890 | 3,369 | 2,933 | 1,458 | 1,954 | 3,286 | 12,487 | **31,146** | **40.1%** |
| **LI-Medium** | 292 | 404 | 232 | 665 | 379 | 229 | 455 | 482 | 12,132 | **15,270** | **79.4%** |

> **Key Audit Finding:** In `HI-Small` and `HI-Medium`, ~40–44% of sanitized illicit edges lie in the `UNASSIGNED` 9th bucket; in `LI-Medium`, **79.4%** (`12,132 / 15,270`) are `UNASSIGNED`. Omitting this 9th bucket would invalidate typology-to-total recall reconciliation.

## 3. Simulator Shortcut Audit (`Payment Format = ACH`)

| Dataset | ACH Share of All Tx | ACH Share of Illicit Tx | ACH Illicit Rate | Non-ACH Illicit Rate | Zero-Illicit Formats |
| --- | ---: | ---: | ---: | ---: | --- |
| **HI-Small** | 11.81% | **84.65%** | 0.6383% | 0.0155% | `Reinvestment, Wire` |
| **HI-Medium** | 12.11% | **85.61%** | 0.6905% | 0.0160% | `Reinvestment, Wire` |
| **LI-Medium** | 12.07% | **71.43%** | 0.2892% | 0.0159% | `Reinvestment, Wire` |

## 4. Calibrated `M0` vs. `M0-NoFormat` Baseline Results (Test Split)

All thresholds (`best-F1`, `1% FPR`, `0.5% FPR`) are calibrated strictly on the chronological **validation** split and frozen on **test** (oracle test-ROC Recall@1%FPR is reported alongside for threshold-drift visibility).

| Dataset | Model | Best Iter | Test PR-AUC | Δ PR-AUC (NoFormat) | Minority F1 | Rec@1%FPR (Calib / Oracle) | Rec@0.5%FPR | Single-Tx p95 (ms) | Peak RAM (GB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **HI-Small** | `M0` | 92 | **0.0725** | — | 0.1394 | 0.4129 / 0.4208 | 0.2966 | 0.197 | 0.99 |
| **HI-Small** | `M0-NoFormat` | 93 | **0.0091** | **-87.4%** | 0.0379 | 0.1400 / 0.1409 | 0.1015 | 15.980 | 1.09 |
| **HI-Medium** | `M0` | 177 | **0.0641** | — | 0.1179 | 0.4339 / 0.5013 | 0.3130 | 0.138 | 4.72 |
| **HI-Medium** | `M0-NoFormat` | 122 | **0.0066** | **-89.7%** | 0.0159 | 0.0430 / 0.1246 | 0.0218 | 0.132 | 4.32 |
| **LI-Medium** | `M0` | 140 | **0.0090** | — | 0.0306 | 0.0846 / 0.2512 | 0.0591 | 0.136 | 4.69 |
| **LI-Medium** | `M0-NoFormat` | 107 | **0.0013** | **-85.4%** | 0.0047 | 0.0050 / 0.0511 | 0.0043 | 0.116 | 4.23 |

### 4.1 Test Typology Recall Breakdown at Calibrated 1% FPR (`M0` vs. `M0-NoFormat` on `HI-Medium`)

| Pattern Bucket | Test Illicit Count | `M0` Recall @ 1% FPR | `M0-NoFormat` Recall @ 1% FPR |
| --- | ---: | ---: | ---: |
| `FAN-IN` | 474 | 65.6% (311) | 7.2% (34) |
| `FAN-OUT` | 325 | 64.6% (210) | 6.2% (20) |
| `CYCLE` | 378 | 70.1% (265) | 6.6% (25) |
| `SCATTER-GATHER` | 677 | 67.1% (454) | 6.5% (44) |
| `GATHER-SCATTER` | 826 | 69.0% (570) | 8.1% (67) |
| `RANDOM` | 332 | 59.6% (198) | 5.7% (19) |
| `BIPARTITE` | 320 | 64.1% (205) | 8.1% (26) |
| `STACK` | 729 | 69.0% (503) | 4.8% (35) |
| `UNASSIGNED` | 2,498 | 5.2% (130) | 0.5% (12) |

## 5. Gate 1 Verification & Supervisor RQ Sign-Off Summary

- **Gate 1 Technical Checklist:**
  - [x] Raw datasets downloaded & audited (`HI-Small`, `HI-Medium`, `LI-Medium` + companion `*_Patterns.txt`).
  - [x] Post-primary-window leakage removed (`56%–59%` illicit tail eliminated) and strict 60/20/20 chronological Parquet splits persisted.
  - [x] 9-bucket pattern parser unit-tested and 100% reconciled across all splits.
  - [x] Batch-level temporal neighbor cutoff validator (`Δt ∈ {0, 1h, 24h}`) unit-tested and ready for Phase 2 `NeighborLoader` integration.
  - [x] `M0` and `M0-NoFormat` baselines calibrated and logged across all three variants (proving an **85.6%–89.7% PR-AUC collapse** without `Payment Format`, and a **7.1× PR-AUC drop** from `HI-Medium` to low-prevalence `LI-Medium`).
  - [x] 2023–2026 SOTA literature review completed (`docs/phase1_sota_review.md`).
- **Confirmed Research Questions for Phase 2 Sign-Off:**
  - **RQ1:** Quantify exact PR-AUC and Recall @ 1% / 0.5% FPR gain of `M3` (Directed Multigraph GNN) over strong 1-hop streaming windowed LightGBM (`M1`) on `HI-Small` (Phase 2) and 32M-edge `HI-Medium` (Phase 3).
  - **RQ2:** Evaluate all 9 typology buckets both with and without `Payment Format` (`ACH` shortcut controlled), isolating which motifs strictly require multi-hop message passing.
  - **RQ3:** Measure Detection-vs-Observation-Delay ($\Delta t \in \{0, 1\text{h}, 24\text{h}\}$) and benchmark top-K score cascading vs. structural/micro-batch gating (`M4`).
  - **RQ4:** Track scale and extreme-imbalance threshold stability across `HI-Small` → `HI-Medium` → `LI-Medium`, addressing the val-to-test threshold drift already observed on `M0`.
