"""Regression pins for Gate 1/2 headline numbers (HI-Small).

Data-dependent: skipped when ``data/processed/HI-Small`` is absent (e.g. in CI).
M1 (LightGBM) is bit-reproducible, so it is pinned tightly. M3 is multi-threaded
CPU scatter-add and therefore only pinned within a loose band.
The ``slow`` tests retrain M1 end-to-end; run them with ``pytest -m slow``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from aml_dual_path.eval.metrics import compute_aml_metrics

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "HI-Small"
GATE2 = ROOT / "reports" / "phase2" / "HI-Small"

pytestmark = pytest.mark.skipif(not DATA.exists(), reason="HI-Small processed data not available")

M1_TOL = 1e-6
M3_TOL = 0.02
HEADLINE_KEYS = ("pr_auc", "minority_f1", "recall_at_1pct_fpr", "recall_at_05pct_fpr")


def _labels(split: str) -> np.ndarray:
    return pl.read_parquet(DATA / f"{split}.parquet", columns=["is_laundering"])[
        "is_laundering"
    ].to_numpy()


def test_split_sizes_pinned() -> None:
    sizes = [len(_labels(s)) for s in ("train", "val", "test")]
    total = sum(sizes)
    assert sizes[0] / total == pytest.approx(0.6, abs=0.01)
    assert sizes[1] / total == pytest.approx(0.2, abs=0.01)


def test_m1_headline_metrics_reproduce_from_saved_scores() -> None:
    ref = json.loads((GATE2 / "m1_results.json").read_text())["test_metrics"]
    val_scores = np.load(DATA / "m1_val_scores.npy")
    test_scores = np.load(DATA / "m1_test_scores.npy")
    got = compute_aml_metrics(
        _labels("test"),
        test_scores,
        ref["f1_threshold"],
        ref["fpr_1pct_threshold"],
        ref["fpr_05pct_threshold"],
    )
    for key in HEADLINE_KEYS:
        assert got[key] == pytest.approx(ref[key], abs=M1_TOL), key
    assert len(val_scores) == len(_labels("val"))
    assert got["pr_auc"] == pytest.approx(0.4615, abs=1e-3)


def test_m3_dt1h_headline_within_band() -> None:
    ref = json.loads((GATE2 / "m3_dt1h_results.json").read_text())["test_metrics"]
    scores = np.load(DATA / "m3_dt1h_test_scores.npy")
    got = compute_aml_metrics(
        _labels("test"),
        scores,
        ref["f1_threshold"],
        ref["fpr_1pct_threshold"],
        ref["fpr_05pct_threshold"],
    )
    assert got["pr_auc"] == pytest.approx(0.3536, abs=M3_TOL)


@pytest.mark.slow
def test_m1_full_retrain_reproduces_gate2(tmp_path: Path) -> None:
    from aml_dual_path.models.m1_fast_path import run_m1_from_parquet_dir

    ref = json.loads((GATE2 / "m1_results.json").read_text())["test_metrics"]
    res = run_m1_from_parquet_dir(DATA, include_payment_format=True, seed=42)
    for key in HEADLINE_KEYS:
        assert res["test_metrics"][key] == pytest.approx(ref[key], abs=1e-4), key
