# Profiling record

Measured on the 4 vCPU / 15.6 GB CPU host. Numbers are from the Gate 3 profiling runs.

| Hot path | Before | After | Change |
|---|---|---|---|
| 1-hop features, Polars rolling `n_unique` on hubs | O(deg²) per hub, impractical at 32M rows | O(N) C++17 streaming core | algorithmic |
| 32M M1: train matrix fill (strided C-order scatter) | ~130 s | contiguous slice copy into F-order matrix | `_as_slice` / `_TxRowIndex` |
| 32M M1: per-round AP early stopping on 6.38M val rows | ~175 s | `binary_logloss` early stopping (n_train > `LARGE_TRAIN_ROWS`) | metric swap; final PR-AUC still exact |
| 32M multigraph build | in-memory infeasible (>15 GB) | mmap CSR build 169.9 s, 7.24 GB on disk, 1.25 s load | out-of-core |
| HI-Small M1 end-to-end (`pytest -m slow`) | ~114 s | ~114 s (unchanged by refactor) | none |

Findings during the quality refactor
- The Phase 3 speed-up that sorts train rows by `tx_id` silently changed HI-Small M1 PR-AUC from 0.4615 to 0.4564 (LightGBM bin sampling depends on row order). It is now restricted to `n_train > LARGE_TRAIN_ROWS` (6M rows), so HI-Small reproduces Gate 2 exactly again; HI-Medium/LI-Medium results (train > 6M) are unaffected.
