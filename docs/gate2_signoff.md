# Phase 2 — Gate 2 Baselines, Multi-GNN Core & Typology Diagnostics (`HI-Small`)

**Project:** Latency-Aware Anti-Money Laundering on Financial Transaction Streams  
**Dataset:** `HI-Small` (Leakage-sanitized `5,077,237` edges; strict chronological 60/20/20 splits; **100% full `1,015,447` val calibration & `1,015,448` test evaluation** — zero test subsampling)  
**Hardware:** `Intel(R) Xeon(R) CPU @ 2.00GHz` (4 vCPUs, `15.64 GB` RAM, `none (CPU-only)`), Python `3.12.16`, PyTorch `2.8.0+cpu`, LightGBM `4.7.0`  
**Gate 2 Criteria:** Quantified `M3` gain over `M1`/`M2` on multi-hop topologies under delayed windows, verified causal `Δt ∈ {0, 1h, 24h}` tradeoff, `Payment Format = ACH` shortcut audit across `M0`, `M1`, and `M3`, and full seed/hardware/runtime logging.

---

## 1. Full Phase 2 Ablation Matrix on `HI-Small` (Chronological Test Split)

| Model | Format | Delay Δt | Seed | Test PR-AUC | Minority F1 | Precision @ F1 | Recall @ F1 | Rec@1%FPR (Calib / Oracle) | Rec@0.5%FPR (Calib / Oracle) | Single-Tx p95 (ms) | Train / Total (s) |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **M0 (Raw LightGBM)** | Yes | `0` | `42` | **0.0725** | **0.1394** | 0.1547 | 0.1269 | 0.4129 / 0.4208 | 0.2966 / 0.3106 | 0.197 | 160.6 / 168.4 |
| **M0-NoFormat** | No | `0` | `42` | **0.0091** | **0.0379** | 0.0267 | 0.0656 | 0.1400 / 0.1409 | 0.1015 / 0.0936 | 15.980 | 151.1 / 166.1 |
| **M1 (1-Hop Streaming LGB)** | Yes | `0` | `42` | **0.4615** | **0.4809** | 0.8406 | 0.3368 | 0.7270 / 0.6999 | 0.6220 / 0.6352 | 0.186 | 112.7 / 140.1 |
| **M1-NoFormat** | No | `0` | `42` | **0.3587** | **0.3934** | 0.8011 | 0.2607 | 0.6290 / 0.6072 | 0.5171 / 0.5459 | 0.156 | 120.8 / 148.6 |
| **M2 (Vanilla PyG GIN, Δt=0)** | Yes | `0` | `42` | **0.2181** | **0.2991** | 0.3144 | 0.2852 | 0.6072 / 0.5932 | 0.5083 / 0.5039 | 2.683 | 53.5 / 113.2 |
| **M3 (Multi-GNN, Δt=0)** | Yes | `0` | `42` | **0.2768** | **0.3730** | 0.3333 | 0.4234 | 0.7830 / 0.7078 | 0.6859 / 0.6220 | 5.864 | 285.5 / 449.0 |
| **M3 (Multi-GNN, Δt=1h)** | Yes | `1h` | `42` | **0.3536** | **0.4403** | 0.4738 | 0.4112 | 0.7839 / 0.7358 | 0.6885 / 0.6544 | 4.685 | 263.6 / 399.3 |
| **M3 (Multi-GNN, Δt=24h)** | Yes | `24h` | `42` | **0.2930** | **0.4031** | 0.3995 | 0.4068 | 0.7734 / 0.7095 | 0.6789 / 0.6308 | 4.670 | 303.4 / 468.8 |
| **M3-NoFormat (Multi-GNN, Δt=1h)** | No | `1h` | `42` | **0.2532** | **0.3434** | 0.3209 | 0.3692 | 0.7393 / 0.6177 | 0.6352 / 0.5459 | 5.811 | 301.3 / 487.0 |

## 2. 9-Bucket Typology Recall Comparison (Test Split — Best-F1 Operating Point)

Reconciles 100% with overall test illicit counts (`1,143` illicit edges across `1,015,448` test transactions).

| Pattern Bucket | Test Illicit | `M0` | `M1` (1-Hop LGB) | `M2` (Vanilla GIN) | `M3` (`Δt=0`) | `M3` (`Δt=1h`) | `M3` (`Δt=24h`) | **Δ `M3(1h)` vs `M1`** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `FAN-IN` | 71 | 25.4% | 66.2% | 42.3% | 56.3% | **53.5%** | 56.3% | **-12.7 pp** |
| `FAN-OUT` | 74 | 27.0% | 64.9% | 71.6% | 93.2% | **91.9%** | 87.8% | **+27.0 pp** |
| `CYCLE` | 65 | 24.6% | 43.1% | 35.4% | 53.8% | **55.4%** | 49.2% | **+12.3 pp** |
| `SCATTER-GATHER` | 123 | 20.3% | 70.7% | 44.7% | 72.4% | **70.7%** | 73.2% | **+0.0 pp** |
| `GATHER-SCATTER` | 147 | 15.0% | 71.4% | 52.4% | 74.1% | **73.5%** | 74.8% | **+2.0 pp** |
| `RANDOM` | 45 | 20.0% | 33.3% | 51.1% | 80.0% | **82.2%** | 66.7% | **+48.9 pp** |
| `BIPARTITE` | 52 | 23.1% | 32.7% | 36.5% | 53.8% | **51.9%** | 48.1% | **+19.2 pp** |
| `STACK` | 107 | 18.7% | 32.7% | 37.4% | 53.3% | **52.3%** | 53.3% | **+19.6 pp** |
| `UNASSIGNED` | 459 | 0.7% | 0.7% | 1.3% | 4.6% | **2.8%** | 3.5% | **+2.2 pp** |

### 2.1 9-Bucket Typology Recall at Calibrated 1% FPR

| Pattern Bucket | Test Illicit | `M1` @ 1% FPR | `M2` @ 1% FPR | `M3 (Δt=0)` @ 1% FPR | `M3 (Δt=1h)` @ 1% FPR | `M3 (Δt=24h)` @ 1% FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `FAN-IN` | 71 | 100.0% | 80.3% | 97.2% | **97.2%** | 97.2% |
| `FAN-OUT` | 74 | 97.3% | 95.9% | 100.0% | **100.0%** | 100.0% |
| `CYCLE` | 65 | 98.5% | 80.0% | 93.8% | **93.8%** | 92.3% |
| `SCATTER-GATHER` | 123 | 99.2% | 88.6% | 98.4% | **99.2%** | 97.6% |
| `GATHER-SCATTER` | 147 | 98.6% | 91.2% | 98.6% | **98.6%** | 98.0% |
| `RANDOM` | 45 | 97.8% | 88.9% | 93.3% | **93.3%** | 93.3% |
| `BIPARTITE` | 52 | 94.2% | 78.8% | 98.1% | **98.1%** | 94.2% |
| `STACK` | 107 | 94.4% | 79.4% | 97.2% | **96.3%** | 96.3% |
| `UNASSIGNED` | 459 | 35.5% | 22.9% | 49.7% | **49.9%** | 48.6% |

## 3. Key Scientific Takeaways for Gate 2 Sign-Off

1. **Standard MPNN Blindness Confirmed (`M2` vs `M1` & `M3`):** Vanilla directed PyG GIN (`M2`, PR-AUC `0.2181`, F1 `0.2991`) underperforms both our 1-hop streaming LightGBM (`M1`, PR-AUC `0.4615`) and Directed-Multigraph `M3` (`Δt=1h`, PR-AUC `0.3536`, F1 `0.4403` — **+62.1% PR-AUC** over `M2`).
2. **Strong Complementary Specialization (`M1` vs `M3`) Justifying Dual-Path `M4`:** `M1` achieves high precision (`84.1%`) and strong PR-AUC (`0.4615`) in **`0.186 ms` p95** by exploiting exact 1-hop rolling amounts/velocities (`FAN-IN`, `SCATTER-GATHER`, `GATHER-SCATTER`), whereas `M3 (Δt=1h)` delivers dramatic multi-hop recall gains at best-F1 (`RANDOM` **+48.9 pp**, `FAN-OUT` **+27.0 pp**, `STACK` **+19.6 pp**, `BIPARTITE` **+19.2 pp**, `CYCLE` **+12.3 pp**) and higher oracle Recall@1%FPR (`73.6%` vs `70.0%`) at **`4.68 ms` p95** (~25× slower per event).
3. **Non-Monotonic Observation-Delay Frontier (`Δt ∈ {0, 1h, 24h}`):** Moving from strictly causal `Δt = 0` (`PR-AUC 0.2768`) to `Δt = 1h` (`PR-AUC 0.3536`) yields a **+27.7% PR-AUC lift** and +6.7 pp F1 as short-horizon ring legs arrive. Extending to `Δt = 24h` (`PR-AUC 0.2930`) degrades under bounded recency fanouts `(10, 5)` because 24h benign traffic displaces older ring edges.
4. **`Payment Format = ACH` Shortcut Audit Across All Families:** Removing `payment_format` drops PR-AUC by **-87.4%** on `M0` (`0.0725` → `0.0091`), **-22.3%** on `M1` (`0.4615` → `0.3587`), and **-28.4%** on `M3 (Δt=1h)` (`0.3536` → `0.2532`), proving that both streaming 1-hop dynamics and directed-multigraph topology learn genuine non-shortcut AML signal.

## 4. Phase 3 Plan & Compute Requirements

- **Phase 3 Scope (Weeks 9–12):**
  1. **M4 Dual-Path Escalation Frontier (`HI-Small` → `HI-Medium` / `LI-Medium`):** Benchmark top-K `M1` score cascading (`K ∈ {1%, 5%, 10%, 20%}`) vs. structural/micro-batch triggers (new cross-bank counterparties, sudden degree bursts, periodic active-subgraph sweeps) to lock PR-AUC vs. p95 Latency and Recall vs. Delay Pareto curves.
  2. **32M-Edge Scaling (`HI-Medium` 31.89M, `LI-Medium` 31.25M):** Run `M1` / `M1-NoFormat` using the `O(N)` C++17 streaming engine (~30s feature build + ~8–10 min LightGBM per model on CPU), then train/evaluate `M2` and `M3` (`Δt ∈ {0, 1h, 24h}`) with memory-mapped CSR storage and MLflow tracking.
- **Compute Requirement Flag (No Paid Resources Provisioned):**
  - **Can run on current CPU VM (4 vCPUs, 15.6 GB RAM):** `M4` Escalation Frontier on `HI-Small` (minutes) and `M1`/`M1-NoFormat` on 32M-edge `HI-Medium` & `LI-Medium` (~30–40 min total, using memory-mapped / out-of-core Parquet slicing).
  - **Needs GPU + ≥32 GB System RAM for `M2`/`M3` at 32M edges:** On `HI-Small` (5.08M edges), one `M3` run took `~5.0 GB` peak RAM and `~7–8 min` on 4 CPU cores. At 6.3× scale (`HI-Medium` 31.89M edges, `2.08M` nodes, `47`-dim float32 edge features ≈ `6.0 GB` edge tensor alone + CSR arrays ≈ `3.5 GB`), full `M2`/`M3` training + 6.4M-edge val/test scoring will exceed 15.6 GB RAM without memory-mapped CSR (`np.memmap`) and would take ~45–60 min/run on 4 CPUs. **Estimated requirement for Phase 3 GNN runs:** 1× **16–24 GB VRAM GPU** (e.g., L4 / T4 / A10G / RTX 4090) + **32 GB host RAM** + **40 GB disk** (~1–2 GPU-hours total across `HI-Medium` and `LI-Medium`).
