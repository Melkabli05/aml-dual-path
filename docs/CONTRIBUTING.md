# Contributing / Conventions

## Workflow
```bash
uv sync --group dev
uv run ruff check . && uv run ruff format --check .   # enforced in CI and pre-commit
uv run pytest --cov                                    # fast suite (data-dependent tests skip without data)
uv run pytest -m slow                                  # end-to-end M1 retrain vs Gate 2 (needs data/processed/HI-Small)
uv run pre-commit install                              # ruff + fast tests on every commit
```

## Layout rules
- One responsibility per module; package order is `data → features → graph → models → eval`. Lower layers never import higher ones.
- `scripts/` only parse arguments, call package functions and write JSON under `reports/`. No experiment logic in scripts.
- I/O (paths, parquet, model files) stays at the edges: library functions take paths/arrays as parameters; no hidden globals.
- Hard-coded numbers become named module constants (e.g. `LARGE_TRAIN_ROWS`, `SECONDS_PER_DAY`).

## Code style
- Type hints everywhere; docstrings on all public functions/classes.
- Hot paths (streaming engine, sampler, port numbering, CSR build) state time/space complexity in their docstring.
- Early returns over nesting; cyclomatic complexity ≤ 15 (ruff `C901`).
- Comments explain *why*, not *what*.
- Seeds: always `utils.seeding.seed_everything(seed)`; default 42. Log with `utils.logging_utils` (key=value).

## Experiment integrity (non-negotiable)
- Strict chronological 60/20/20 splits; no future edges for the stated Δt; 100% val calibration and 100% test evaluation.
- Every result JSON records PR-AUC, minority F1, Recall@1%/0.5% FPR, seed, hardware, runtime.
- `reports/phase1` and `reports/phase2` are immutable gate artifacts; reruns write elsewhere.
- Refactors must keep `tests/test_regression_headline.py` green (M1 pinned at 1e-6 from saved scores and 1e-4 on full retrain; M3 within ±0.02 because multi-threaded CPU scatter-add is non-deterministic).

## Adding a model
1. Implement the model in `models/`, reusing `lightgbm_common` (tabular) or `gnn_trainer` (graph).
2. Return the standard metrics dict from `eval.metrics.compute_aml_metrics`.
3. Add a unit test on a tiny synthetic fixture, then a driver in `scripts/`.
